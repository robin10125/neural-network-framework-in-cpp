/**
 * @file tensor.cpp
 * @brief Tensor implementation.
 */

#include "tensor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <unordered_set>
#include <random>


namespace nn {


/***********************************************
* GradMode determines if we should track gradients
***********************************************/

static thread_local bool g_grad_enabled = true;

/**
 * @brief Gets the gradient mode.
 * @return The gradient mode.
 */
bool& GradMode::enabled_ref() { return g_grad_enabled; }
/**
 * @brief Checks if the gradient mode is enabled.
 * @return True if the gradient mode is enabled, false otherwise.
 */
bool GradMode::enabled() { return enabled_ref(); }
/**
 * @brief Sets the gradient mode.
 * @param on Whether to enable the gradient mode.
 */
void GradMode::set_enabled(bool on) { enabled_ref() = on; }

/**
 * @brief Creates a no-grad guard.
 */
NoGradGuard::NoGradGuard() : prev(GradMode::enabled()) { GradMode::set_enabled(false); }
NoGradGuard::~NoGradGuard() { GradMode::set_enabled(prev); }

/***********************************************
* Storage helper functions 
***********************************************/

/**
 * @brief Constructs a new storage.
 * @param n The size of the storage.
 */
Storage::Storage(i64 n) : data(std::make_unique<float[]>(static_cast<size_t>(n))), size(n) {}

/***********************************************
* Internal stride helpers
***********************************************/


/**
 * @brief Computes the strides for a contiguous tensor.
 *
 * @param shape The shape of the tensor.
 * @return The strides of the tensor.
 */
static std::vector<i64> contiguous_strides(const std::vector<i64>& shape) {
  std::vector<i64> s(shape.size(), 0);
  if (shape.empty()) return s;
  i64 stride = 1;
  for (i64 i = static_cast<i64>(shape.size()) - 1; i >= 0; --i) {
    s[static_cast<size_t>(i)] = stride;
    stride *= shape[static_cast<size_t>(i)];
  }
  return s;
}


/**
 * @brief Checks if the strides match the contiguous strides.
 *
 * @param shape The shape of the tensor.
 * @param strides The strides of the tensor.
 * @return True if the strides match the contiguous strides, false otherwise.
 */
static bool strides_match_contiguous(const std::vector<i64>& shape,
                                     const std::vector<i64>& strides) {
  if (shape.size() != strides.size()) return false;
  return strides == contiguous_strides(shape);
}

/***********************************************
* Tensor class
***********************************************/

/**
 * @brief Constructs a new tensor.
 *
 * @param storage The storage for the tensor.
 * @param shape The shape of the tensor.
 * @param strides The strides of the tensor.
 * @param offset The offset of the tensor.
 * @param requires_grad Whether the tensor requires gradients.
 */
Tensor::Tensor(std::shared_ptr<Storage> storage,
               std::vector<i64> shape,
               std::vector<i64> strides,
               i64 offset,
               bool requires_grad)
  : storage_(std::move(storage)),
    shape_(std::move(shape)),
    strides_(std::move(strides)),
    offset_(offset),
    numel_(prod(shape_)),
    requires_grad_(requires_grad),
    is_leaf_(true),
    grad_slot_(std::make_shared<std::shared_ptr<Tensor>>(nullptr)),
    grad_fn_(nullptr) {}

/**
 * @brief Creates an empty tensor.
 *
 * @param shape The shape of the tensor.
 * @param requires_grad Whether the tensor requires gradients.
 * @return An empty tensor.
 */
Tensor Tensor::empty(std::vector<i64> shape, bool requires_grad) {
  if (shape.empty()) {
    // scalar
    auto st = std::make_shared<Storage>(1);
    return Tensor(st, {}, {}, 0, requires_grad);
  }
  i64 n = prod(shape);
  auto st = std::make_shared<Storage>(n);
  auto strides = contiguous_strides(shape);
  return Tensor(st, std::move(shape), std::move(strides), 0, requires_grad);
}

/*******************************************
* Tensor constructors
*******************************************/

/**
 * @brief Creates a tensor filled with zeros.
 *
 * @param shape The shape of the tensor.
 * @param requires_grad Whether the tensor requires gradients.
 * @return A tensor filled with zeros.
 */
Tensor Tensor::zeros(std::vector<i64> shape, bool requires_grad) {
  Tensor t = Tensor::empty(std::move(shape), requires_grad);
  std::fill(t.data(), t.data() + t.numel(), 0.0f);
  return t;
}

/**
 * @brief Creates a tensor filled with ones.
 *
 * @param shape The shape of the tensor.
 * @param requires_grad Whether the tensor requires gradients.
 * @return A tensor filled with ones.
 */
Tensor Tensor::ones(std::vector<i64> shape, bool requires_grad) {
  Tensor t = Tensor::empty(std::move(shape), requires_grad);
  std::fill(t.data(), t.data() + t.numel(), 1.0f);
  return t;
}

/**
 * @brief Creates a tensor filled with random numbers from a normal distribution.
 *
 * @param shape The shape of the tensor.
 * @param mean The mean of the normal distribution.
 * @param stddev The standard deviation of the normal distribution.
 * @param seed The seed for the random number generator.
 * @param requires_grad Whether the tensor requires gradients.
 * @return A tensor filled with random numbers from a normal distribution.
 */
Tensor Tensor::randn(std::vector<i64> shape,
                     float mean,
                     float stddev,
                     std::optional<std::uint64_t> seed,
                     bool requires_grad) {
  if (stddev < 0.0f) throw std::invalid_argument("randn: stddev must be >= 0");

  Tensor t = Tensor::empty(std::move(shape), requires_grad);

  // local engine to make determinism easy in tests if a seed is provided.
  std::mt19937_64 rng;
  if (seed.has_value()) rng.seed(*seed);
  else {
    std::random_device rd;
    // seed with multiple values to reduce correlation across runs.
    std::seed_seq seq{rd(), rd(), rd(), rd(), rd(), rd(), rd(), rd()};
    rng.seed(seq);
  }

  std::normal_distribution<float> dist(mean, stddev);

  float* p = t.data();
  for (i64 i = 0; i < t.numel(); ++i) p[i] = dist(rng);

  return t;
}

/**
 * @brief Creates a tensor from a vector.
 *
 * @param data The vector to create the tensor from.
 * @param shape The shape of the tensor.
 * @param requires_grad Whether the tensor requires gradients.
 * @return A tensor created from the vector.
 */
Tensor Tensor::from_vector(std::vector<float> data, std::vector<i64> shape, bool requires_grad) {
  i64 n = prod(shape);
  if (static_cast<i64>(data.size()) != n) {
    throw std::invalid_argument("from_vector: data.size() must match numel(shape)");
  }
  Tensor t = Tensor::empty(std::move(shape), requires_grad);
  std::memcpy(t.data(), data.data(), static_cast<size_t>(n) * sizeof(float));
  return t;
}

/**
 * @brief Creates a scalar tensor.
 *
 * @param v The value of the scalar.
 * @param requires_grad Whether the tensor requires gradients.
 * @return A scalar tensor.
 */
Tensor Tensor::scalar(float v, bool requires_grad) {
  auto st = std::make_shared<Storage>(1);
  st->data[0] = v;
  return Tensor(st, {}, {}, 0, requires_grad);
}

/**
 * @brief Ensures that the tensor has storage.
 *
 * @throws std::runtime_error if the tensor has no storage.
 */
void Tensor::ensure_has_storage() const {
  if (!storage_) throw std::runtime_error("Tensor has no storage");
}

/**
 * @brief Gets the data of the tensor.
 *
 * @return A pointer to the data of the tensor.
 */
const float* Tensor::data() const {
  ensure_has_storage();
  return storage_->ptr() + offset_;
}

/**
 * @brief Gets the data of the tensor.
 *
 * @return A pointer to the data of the tensor.
 */
float* Tensor::data() {
  ensure_has_storage();
  return storage_->ptr() + offset_;
}

/**
 * @brief Checks if the tensor is contiguous.
 *
 * @return True if the tensor is contiguous, false otherwise.
 */
bool Tensor::is_contiguous() const {
  if (shape_.empty()) return true; // scalar
  return strides_match_contiguous(shape_, strides_);
}

/**
 * @brief Ensures that the tensor is a scalar.
 *
 * @throws std::runtime_error if the tensor is not a scalar.
 */
void Tensor::ensure_scalar() const {
  if (!shape_.empty()) throw std::runtime_error("Tensor is not scalar");
}

/**
 * @brief Gets the scalar value of the tensor.
 *
 * @return The scalar value of the tensor.
 */
float Tensor::item() const {
  ensure_scalar();
  return data()[0];
}

/**
 * @brief Ensures that the tensor is contiguous.
 *
 * @param where The name of the function that requires a contiguous tensor.
 * @throws std::runtime_error if the tensor is not contiguous.
 */
void Tensor::ensure_contiguous_or_throw(const std::string& where) const {
  if (!is_contiguous()) {
    throw std::runtime_error(where + ": requires contiguous tensor (call contiguous())");
  }
}


/*******************************************
* view/layout
*******************************************/

/**
 * @brief Reshapes the tensor.
 *
 * @param new_shape The new shape of the tensor.
 * @return A new tensor with the specified shape.
 */
Tensor Tensor::reshape(std::vector<i64> new_shape) const {
  // MVP: only allow reshape if contiguous and numel matches.
  if (prod(new_shape) != numel_) throw std::invalid_argument("reshape: numel mismatch");
  if (!is_contiguous()) {
    // can choose auto-contiguous, but explicit is easier to debug
    throw std::runtime_error("reshape: non-contiguous tensor cannot be reshaped as a view");
  }
  auto new_strides = contiguous_strides(new_shape);
  return Tensor(storage_, std::move(new_shape), std::move(new_strides), offset_, requires_grad_);
}

/**
 * @brief Transposes the tensor.
 *
 * @param dim0 The first dimension to transpose.
 * @param dim1 The second dimension to transpose.
 * @return A new tensor with the specified dimensions transposed.
 */
Tensor Tensor::transpose(i64 dim0, i64 dim1) const {
  if (dim0 < 0 || dim1 < 0 || dim0 >= static_cast<i64>(shape_.size()) || dim1 >= static_cast<i64>(shape_.size())) {
    throw std::out_of_range("transpose: dim out of range");
  }
  Tensor out = *this; // copy view metadata + autograd fields
  std::swap(out.shape_[static_cast<size_t>(dim0)], out.shape_[static_cast<size_t>(dim1)]);
  std::swap(out.strides_[static_cast<size_t>(dim0)], out.strides_[static_cast<size_t>(dim1)]);
  // This is a view. Autograd history is shared
  return out;
}

/**
 * @brief Returns a contiguous copy of the tensor.
 *
 * @return A contiguous copy of the tensor.
 */
Tensor Tensor::contiguous() const {
  if (is_contiguous()) return *this;
  
  Tensor out = Tensor::empty(shape_, requires_grad_);
  const float* src = storage_->ptr();
  float* dst = out.data();
  std::vector<i64> idx(shape_.size(), 0);
  for (i64 linear = 0; linear < numel_; ++linear) {
    i64 src_offset = offset_;
    for (i64 d=0; d< ndim(); ++d){
      src_offset += idx[d] * strides_[static_cast<size_t>(d)];
    }
    dst[linear] = src[src_offset];
    // increment index in row-major order
    for (i64 d = ndim() - 1; d >= 0; --d) {
      idx[static_cast<size_t>(d)]++;
      if (idx[static_cast<size_t>(d)] < shape_[static_cast<size_t>(d)]) break;
      idx[static_cast<size_t>(d)] = 0;
    }
  }
  return out;
}

/**
 * @brief Detaches the tensor from the computation graph.
 *
 * @return A new tensor that is detached from the computation graph.
 */
Tensor Tensor::detach() const {
  Tensor out = *this;
  out.requires_grad_ = false;
  out.grad_fn_.reset();
  out.is_leaf_ = true;
  out.grad_slot_ = std::make_shared<std::shared_ptr<Tensor>>(nullptr);
  return out;
}

/*******************************************
* Autograd state
*******************************************/

/**
 * @brief Sets the gradient function of the tensor.
 *
 * @param fn The gradient function to set.
 */
void Tensor::set_grad_fn(std::shared_ptr<Node> fn) {
  grad_fn_ = std::move(fn);
  if (grad_fn_) is_leaf_ = false;
}

/**
 * @brief Accumulates gradients into the tensor.
 *
 * @param g The gradients to accumulate.
 */
void Tensor::accumulate_grad(const Tensor& g) {
  if (!requires_grad_) return;
  if (!grad_slot_) grad_slot_ = std::make_shared<std::shared_ptr<Tensor>>(nullptr);
  if (!*grad_slot_) {
    *grad_slot_ = std::make_shared<Tensor>(Tensor::zeros(shape_, false));
  }
  // MVP: grads are contiguous and same shape.
  (*grad_slot_)->ensure_contiguous_or_throw("accumulate_grad");
  g.ensure_contiguous_or_throw("accumulate_grad");
  if ((*grad_slot_)->shape() != g.shape()) throw std::runtime_error("accumulate_grad: shape mismatch");

  float* dst = (*grad_slot_)->data();
  const float* src = g.data();
  for (i64 i = 0; i < (*grad_slot_)->numel(); ++i) dst[i] += src[i];
}

/**
 * @brief Zeros out the gradients of the tensor.
 */
void Tensor::zero_grad() { if (grad_slot_) *grad_slot_ = nullptr; }

/**
 * @brief Adds gradients to the tensor.
 *
 * @param g The gradients to add.
 */
void Tensor::add_grad(const Tensor& g){
  accumulate_grad(g);
}

/*******************************************
* graph traversal for backward pass
*******************************************/

/**
 * @brief Builds the topological sort of the computation graph.
 *
 * @param t The tensor to start from.
 * @param topo The topological sort.
 * @param seen_nodes The set of seen nodes.
 */
void Tensor::dfs_build(const Tensor& t,
                      std::vector<Tensor>& topo,
                      std::unordered_set<const Node*>& seen_nodes) {
  if (!t.grad_fn_) {
    return;
  }
  const Node* node_ptr = t.grad_fn_.get();
  if (seen_nodes.count(node_ptr)) return;
  seen_nodes.insert(node_ptr);

  for (const Tensor& p : t.grad_fn_->parents) {
    dfs_build(p, topo, seen_nodes);
  }
  topo.push_back(t);
}

/**
 * @brief Performs the backward pass.
 */
void Tensor::backward() {
  // Scalar backward
  ensure_scalar();
  backward(Tensor::scalar(1.0f, false));
}

/**
 * @brief Performs the backward pass.
 *
 * @param grad_out The gradients to accumulate.
 */
void Tensor::backward(const Tensor& grad_out) {
  if (!requires_grad_) return;

  // accumulate grad
  add_grad(grad_out);

  // Build topo order
  std::vector<Tensor> topo;
  std::unordered_set<const Node*> seen;
  dfs_build(*this, topo, seen);

  // Reverse topo
  for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
    Tensor& cur = *it;
    if (!cur.grad_fn_) continue;
    if (!cur.grad_slot_ || !*cur.grad_slot_) continue;
    cur.grad_fn_->backward(**cur.grad_slot_);
  }
}


/*******************************************
* Broadcasting helpers
*******************************************/

/**
 * @brief Computes the broadcast shape of two tensors.
 *
 * @param a_shape The shape of the first tensor.
 * @param b_shape The shape of the second tensor.
 * @return The broadcast shape of the two tensors.
 */
std::vector<i64> broadcast_shape(const std::vector<i64>& a_shape,
                                const std::vector<i64>& b_shape) {
  // MVP: implement full numpy broadcasting rules
  // Skeleton:
  const i64 an = static_cast<i64>(a_shape.size());
  const i64 bn = static_cast<i64>(b_shape.size());
  const i64 n = std::max(an, bn);
  std::vector<i64> out(static_cast<size_t>(n), 1);

  for (i64 i = 0; i < n; ++i) {
    i64 ad = (i < n - an) ? 1 : a_shape[static_cast<size_t>(i - (n - an))];
    i64 bd = (i < n - bn) ? 1 : b_shape[static_cast<size_t>(i - (n - bn))];
    if (ad != bd && ad != 1 && bd != 1) throw std::invalid_argument("broadcast_shape: incompatible shapes");
    out[static_cast<size_t>(i)] = std::max(ad, bd);
  }
  return out;
}

/**
 * @brief Reduces the tensor to the target shape.
 *
 * @param grad The tensor to reduce.
 * @param target_shape The target shape.
 * @return The reduced tensor.
 */
Tensor reduce_to_shape(const Tensor& grad, const std::vector<i64>& target_shape) {
  
  if (grad.shape() == target_shape) {
    return grad;
  }
  //left pad target shape with 1s
  std::vector<i64> padded_target_shape = target_shape;
  while (padded_target_shape.size() < grad.shape().size()) {
    padded_target_shape.insert(padded_target_shape.begin(), 1);
  }
  //for each dimension, if the target dimension is 1 and grad shape is >1, sum the grad dimension
  Tensor result = grad.contiguous();
  for (i64 i = 0; i < padded_target_shape.size(); ++i) {
    if (padded_target_shape[i] == 1 && result.shape()[i] > 1) {
      result = sum(result, i, true);
    }
  }
  //reshape to target shape
  result = result.reshape(target_shape);  
  return result;
}

/*******************************************
* tensor operations
*******************************************/

/**
 * @brief Node for addition operation.
 */
struct AddNode : Node {
  std::vector<i64> a_shape, b_shape;
  AddNode(const Tensor& a, const Tensor& b) {
    parents = {a, b};
    a_shape = a.shape();
    b_shape = b.shape();
  }
  /**
   * @brief Performs the backward pass.
   *
   * @param grad_out The gradients to accumulate.
   */
  void backward(const Tensor& grad_out) override {
    Tensor ga = reduce_to_shape(grad_out, a_shape);
    Tensor gb = reduce_to_shape(grad_out, b_shape);
    parents[0].add_grad(ga);
    parents[1].add_grad(gb);
  }
};

/**
 * @brief Adds two tensors.
 *
 * @param a The first tensor.
 * @param b The second tensor.
 * @return The sum of the two tensors.
 */
Tensor add(const Tensor& a, const Tensor& b) {
  // MVP: require same shape & contiguous to start. Expand to broadcasting later.
  if (a.shape() != b.shape()) throw std::invalid_argument("add: shape mismatch (broadcasting not enabled yet)");
  a.ensure_contiguous_or_throw("add");
  b.ensure_contiguous_or_throw("add");

  bool req = GradMode::enabled() && (a.requires_grad() || b.requires_grad());
  Tensor out = Tensor::empty(a.shape(), req);

  const float* ap = a.data();
  const float* bp = b.data();
  float* op = out.data();
  for (i64 i = 0; i < out.numel(); ++i) op[i] = ap[i] + bp[i];

  if (req) out.set_grad_fn(std::make_shared<AddNode>(a, b));
  //attach AddNode

  return out;
}

/**
 * @brief Node for subtraction operation.
 */
struct SubNode : Node {
  std::vector<i64> a_shape, b_shape;
  SubNode(const Tensor& a, const Tensor& b) {
    parents = {a, b};
    a_shape = a.shape();
    b_shape = b.shape();
  }
  /**
   * @brief Performs the backward pass.
   *
   * @param grad_out The gradients to accumulate.
   */
  void backward(const Tensor& grad_out) override {
    Tensor ga = reduce_to_shape(grad_out, a_shape);
    Tensor gb = reduce_to_shape(grad_out, b_shape);
    parents[0].add_grad(ga);
    parents[1].add_grad(sub(Tensor::zeros(b_shape), gb));
  }
};

/**
 * @brief Subtracts two tensors.
 *
 * @param a The first tensor.
 * @param b The second tensor.
 * @return The difference of the two tensors.
 */
Tensor sub(const Tensor& a, const Tensor& b) { 
  if (a.shape() != b.shape()) {
    throw std::invalid_argument("sub: shape mismatch");
  }
  a.ensure_contiguous_or_throw("sub");
  b.ensure_contiguous_or_throw("sub");
  
  bool req = GradMode::enabled() && (a.requires_grad() || b.requires_grad());
  
  Tensor out = Tensor::empty(a.shape(), req);
  const float* ap = a.data();
  const float* bp = b.data();
  float* op = out.data();

  for (i64 i=0; i<out.numel(); ++i){
    op[i] = ap[i] - bp[i];
  }
  
  if (req) out.set_grad_fn(std::make_shared<SubNode>(a, b));
  return out; 
}

/**
 * @brief Node for multiplication operation.
 */
struct MulNode : Node {
  MulNode(const Tensor& a, const Tensor& b) {
    parents = {a, b};
  }
  /**
   * @brief Performs the backward pass.
   *
   * @param grad_out The gradients to accumulate.
   */
  void backward(const Tensor& grad_out) override {
    if (parents[0].requires_grad()){
      Tensor ga = reduce_to_shape(mul(grad_out, parents[1]), parents[0].shape());
      parents[0].add_grad(ga);
    }
    if (parents[1].requires_grad()){
      Tensor gb = reduce_to_shape(mul(grad_out, parents[0]), parents[1].shape());
      parents[1].add_grad(gb);
    }
  }
};

/**
 * @brief Multiplies two tensors.
 *
 * @param a The first tensor.
 * @param b The second tensor.
 * @return The product of the two tensors.
 */
Tensor mul(const Tensor& a, const Tensor& b) { 
  if (a.shape() != b.shape()) {
    throw std::invalid_argument("mul: shape mismatch");
  }
  a.ensure_contiguous_or_throw("mul");
  b.ensure_contiguous_or_throw("mul");
  
  bool req = GradMode::enabled() && (a.requires_grad() || b.requires_grad());
  
  Tensor out = Tensor::empty(a.shape(), req);
  const float* ap = a.data();
  const float* bp = b.data();
  float* op = out.data();

  for (i64 i=0; i<out.numel(); ++i){
    op[i] = ap[i] * bp[i];
  }
  
  if (req) out.set_grad_fn(std::make_shared<MulNode>(a, b));
  return out;
}

/**
 * @brief Node for division operation.
 */
struct DivNode : Node {
  DivNode(const Tensor& a, const Tensor& b) {
    parents = {a, b};
  }
  /**
   * @brief Performs the backward pass.
   *
   * @param grad_out The gradients to accumulate.
   */
  void backward(const Tensor& grad_out) override {
    if (parents[0].requires_grad()){
      Tensor ga = reduce_to_shape(div(grad_out, parents[1]), parents[0].shape());
      parents[0].add_grad(ga);
    }
    if (parents[1].requires_grad()){
      Tensor neg = sub(Tensor::zeros(parents[0].shape()), mul(grad_out, parents[0]));
      Tensor gb = reduce_to_shape(div(neg, mul(parents[1], parents[1])), parents[1].shape());
      parents[1].add_grad(gb);
    }
  }
};

/**
 * @brief Divides two tensors.
 *
 * @param a The first tensor.
 * @param b The second tensor.
 * @return The quotient of the two tensors.
 */
Tensor div(const Tensor& a, const Tensor& b) { 
  if (a.shape() != b.shape()) {
    throw std::invalid_argument("div: shape mismatch");
  }
  a.ensure_contiguous_or_throw("div");
  b.ensure_contiguous_or_throw("div");
  
  bool req = GradMode::enabled() && (a.requires_grad() || b.requires_grad());
  
  Tensor out = Tensor::empty(a.shape(), req);
  const float* ap = a.data();
  const float* bp = b.data();
  float* op = out.data();

  for (i64 i=0; i<out.numel(); ++i){
    op[i] = ap[i] / bp[i];
  }
  
  if (req) out.set_grad_fn(std::make_shared<DivNode>(a, b));
  return out; 
}

/**
 * @brief Node for exponential operation.
 */
struct ExpNode : Node {
  ExpNode(const Tensor& a) {
    parents = {a};
  }
  /**
   * @brief Performs the backward pass.
   *
   * @param grad_out The gradients to accumulate.
   */
  void backward(const Tensor& grad_out) override {
    if (parents[0].requires_grad()){
      Tensor ga = reduce_to_shape(mul(grad_out, exp(parents[0])), parents[0].shape());
      parents[0].add_grad(ga);
    }
  }
};

/**
 * @brief Computes the exponential of a tensor.
 *
 * @param x The tensor to exponentiate.
 * @return The exponential of the tensor.
 */
Tensor exp(const Tensor& x) { 
  
  x.ensure_contiguous_or_throw("exp");
  
  bool req = GradMode::enabled() && (x.requires_grad());
  
  Tensor out = Tensor::empty(x.shape(), req);
  const float* xp = x.data();
  float* op = out.data();

  for (i64 i=0; i<out.numel(); ++i){
    op[i] = std::exp(xp[i]);
  }
  
  if (req) out.set_grad_fn(std::make_shared<ExpNode>(x));
  return out; 
}

/**
 * @brief Node for logarithm operation.
 */
struct LogNode : Node {
  LogNode(const Tensor& a) {
    parents = {a};
  }
  /**
   * @brief Performs the backward pass.
   *
   * @param grad_out The gradients to accumulate.
   */
  void backward(const Tensor& grad_out) override {
    if (parents[0].requires_grad()){
      Tensor ga = reduce_to_shape(div(grad_out, parents[0]), parents[0].shape());
      parents[0].add_grad(ga);
    }
  }
};

/**
 * @brief Computes the natural logarithm of a tensor.
 *
 * @param x The tensor to take the logarithm of.
 * @return The natural logarithm of the tensor.
 */
Tensor log(const Tensor& x) { 
  
  x.ensure_contiguous_or_throw("log");
  
  bool req = GradMode::enabled() && (x.requires_grad());

  Tensor out = Tensor::empty(x.shape(), req);
  const float* xp = x.data();
  float* op = out.data();

  for (i64 i=0; i<out.numel(); ++i){
    op[i] = std::log(xp[i]);
  }
  
  if (req) out.set_grad_fn(std::make_shared<LogNode>(x));
  return out; 
}

/**
 * @brief Node for sum operation.
 */
struct SumNode : Node {
  std::vector<i64> a_shape;
  std::optional<i64> axis;
  SumNode(const Tensor& a, std::optional<i64> axis) {
    parents = {a};
    a_shape=a.shape();
    this->axis=axis;
  }
  /**
   * @brief Performs the backward pass.
   *
   * @param grad_out The gradients to accumulate.
   */
  void backward(const Tensor& grad_out) override {
    Tensor g = Tensor::empty(a_shape, false);
    float* gp = g.data();
    if (!axis.has_value()) {
      //global sum
      float val = grad_out.item();
      for (i64 i=0; i<g.numel(); ++i){
        gp[i] = val;
      }
  } else { //sum along axis
    i64 ax = *axis;
    i64 reduce_dim = a_shape[static_cast<size_t>(ax)];
    i64 outer = 1, inner = 1;
    for (i64 i=0; i<ax; ++i) outer *= a_shape[static_cast<size_t>(i)];
    for (i64 i=ax+1; i<(i64)a_shape.size(); ++i) inner *= a_shape[static_cast<size_t>(i)];
    
    const float* src = grad_out.data();
    for (i64 i=0; i<outer; ++i){
      for (i64 j=0; j<reduce_dim; ++j){
        for (i64 k=0; k<inner; ++k){
          gp[(i * reduce_dim + j) * inner + k] += src[i * inner + k];
        }
      }
    }

  }
  parents[0].add_grad(g);
  }
};

/**
 * @brief Computes the sum of a tensor.
 *
 * @param x The tensor to sum.
 * @param axis The axis to sum along.
 * @param keepdim Whether to keep the reduced dimension.
 * @return The sum of the tensor.
 */
Tensor sum(const Tensor& x, std::optional<i64> axis, bool keepdim) {
  
  x.ensure_contiguous_or_throw("sum");
  
  bool req = GradMode::enabled() && x.requires_grad();
  //if no axis, sum all elements
  if (!axis.has_value()) {  
    Tensor out = Tensor::scalar(0.0f, req);
    const float* xp = x.data();
    for (i64 i=0; i<x.numel(); ++i){
      out.data()[0] += xp[i];
    }
    if (req) out.set_grad_fn(std::make_shared<SumNode>(x, axis));
    return out;
  }
  
  //if axis is specified, sum along that axis
  i64 ax = *axis;
  if (ax <  0) ax += x.ndim();
  if (ax < 0 || ax >= x.ndim()) throw std::invalid_argument("sum: axis out of bounds");
  
  //remove (or keep 1) the summed axis for output
  std::vector<i64> out_shape = x.shape();
  if (keepdim) out_shape[static_cast<size_t>(ax)] = 1;
  else out_shape.erase(out_shape.begin() + ax);
  
  Tensor out = Tensor::zeros(out_shape, req);
  
  i64 outer = 1, reduce_dim = x.shape()[static_cast<size_t>(ax)], inner = 1;
  for (i64 i=0; i<ax; ++i) outer *= x.shape()[static_cast<size_t>(i)];
  for (i64 i=ax+1; i<x.ndim(); ++i) inner *= x.shape()[static_cast<size_t>(i)];
  
  const float* xp = x.data();
  float* op = out.data();
  
  for (i64 i=0; i<outer; ++i){
    for (i64 j=0; j<reduce_dim; ++j){
      for (i64 k=0; k<inner; ++k){
        op[i * inner  + k] += xp[(i * reduce_dim + j) * inner + k];
      }
    }
  }

  if (req) out.set_grad_fn(std::make_shared<SumNode>(x, ax));
  return out;
}

/**
 * @brief Node for mean operation.
 */
struct MeanNode : Node {
  std::vector<i64> a_shape;
  std::optional<i64> axis;
  bool keepdim;
  MeanNode(const Tensor& a, std::optional<i64> axis, bool keepdim) {
    parents = {a};
    a_shape=a.shape();
    this->axis=axis;
    this->keepdim=keepdim;
    
  }
  /**
   * @brief Performs the backward pass.
   *
   * @param grad_out The gradients to accumulate.
   */
  void backward(const Tensor& grad_out) override {
    Tensor g = Tensor::empty(a_shape, false);
    float* gp = g.data();
    if (!axis.has_value()) {
      //global mean
      float val = grad_out.item() / prod(a_shape);
      for (i64 i=0; i<g.numel(); ++i){
        gp[i] = val;
      }
  } else { //mean along axis
    i64 ax = *axis;
    i64 reduce_dim = a_shape[static_cast<size_t>(ax)];
    i64 outer = 1, inner = 1;
    for (i64 i=0; i<ax; ++i) outer *= a_shape[static_cast<size_t>(i)];
    for (i64 i=ax+1; i<(i64)a_shape.size(); ++i) inner *= a_shape[static_cast<size_t>(i)];
    
    const float* src = grad_out.data();
    for (i64 i=0; i<outer; ++i){
      for (i64 j=0; j<reduce_dim; ++j){
        for (i64 k=0; k<inner; ++k){
          gp[(i * reduce_dim + j) * inner + k] += src[i * inner + k] / reduce_dim;
        }
      }
    }

  }
  parents[0].add_grad(g);
  }
};

/**
 * @brief Computes the mean of a tensor.
 *
 * @param x The tensor to take the mean of.
 * @param axis The axis to take the mean along.
 * @param keepdim Whether to keep the reduced dimension.
 * @return The mean of the tensor.
 */
Tensor mean(const Tensor& x, std::optional<i64> axis, bool keepdim) {
  
  x.ensure_contiguous_or_throw("mean");

  bool req = GradMode::enabled() && x.requires_grad();
  if (x.numel() == 0) {
    throw std::runtime_error("mean: cannot take mean of empty tensor");
  }

  if (axis.has_value()){
    i64 ax = *axis;
    if (ax < 0) ax += x.ndim();
    if (ax < 0 || ax >= x.ndim()) throw std::invalid_argument("mean: axis out of bounds");
    
    i64 reduce_dim = x.shape()[static_cast<size_t>(ax)];
    
    Tensor s = sum(x, ax, keepdim);

    //divide elements by reduce_dim
    float scale = 1.0f / static_cast<float>(reduce_dim);
    float* sp = s.data();
    for (i64 i = 0; i < s.numel(); ++i) {
      sp[i] *= scale;
    }
    if (req) s.set_grad_fn(std::make_shared<MeanNode>(x, ax, keepdim));
    return s;
  }

  Tensor out = Tensor::scalar(0.0f, req);
  const float* xp = x.data();
  for (i64 i = 0; i < x.numel(); ++i) {
    out.data()[0] += xp[i];
  }
  out.data()[0] /= x.numel();
  if (req) out.set_grad_fn(std::make_shared<MeanNode>(x, axis, keepdim));
  return out;
}

/**
 * @brief Node for matrix multiplication operation.
 */
struct MatMulNode : Node {
  std::vector<i64> a, b;
  MatMulNode(const Tensor& a, const Tensor& b){
    parents = {a, b};
  }
  /**
   * @brief Performs the backward pass.
   *
   * @param grad_out The gradients to accumulate.
   */
  void backward(const Tensor& grad_out) override {
    //dL/dA = g @ B^T
    //dL/dB = A^T @ g
    Tensor g = grad_out;
    Tensor aT = parents[0].transpose(0, 1);
    Tensor bT = parents[1].transpose(0, 1);
    Tensor ga = matmul(g, bT.contiguous());
    Tensor gb = matmul(aT.contiguous(), g);
    parents[0].add_grad(ga);
    parents[1].add_grad(gb);
  }
};

/**
 * @brief Performs matrix multiplication of two tensors.
 *
 * @param a The first tensor.
 * @param b The second tensor.
 * @return The product of the two tensors.
 */
Tensor matmul(const Tensor& a, const Tensor& b) {
  
  //only 2D x 2D supported for now
  if (a.ndim() != 2 || b.ndim() != 2) {
    throw std::invalid_argument("matmul: only 2D x 2D supported");
  }

  a.ensure_contiguous_or_throw("matmul");
  b.ensure_contiguous_or_throw("matmul");
  //check inner dimensions match
  i64 m = a.shape()[0];
  i64 k1 = a.shape()[1];
  i64 k2 = b.shape()[0];
  i64 n = b.shape()[1];

  if (k1 != k2) {
    throw std::invalid_argument("matmul: inner dimensions do not match");
  }

  bool req = GradMode::enabled() && (a.requires_grad() || b.requires_grad());
  
  //create output tensor
  Tensor out = Tensor::empty({m, n}, req);
  
  //perform matmul
  const float* ap = a.data();
  const float* bp = b.data();
  float* op = out.data();
  for (i64 i = 0; i < m; ++i) {
    for (i64 j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (i64 k = 0; k < k1; ++k) {
        sum += ap[i * k1 + k] * bp[k * n + j];
      }
      op[i * n + j] = sum;
    }
  }
  
  if (req) out.set_grad_fn(std::make_shared<MatMulNode>(a, b));

  return out;
}

/**
 * @brief Node for ReLU activation function.
 */
struct ReluNode : Node {
  ReluNode(const Tensor& x) { parents = {x}; }
  /**
   * @brief Performs the backward pass.
   *
   * @param grad_out The gradients to accumulate.
   */
  void backward(const Tensor& grad_out) override {
    Tensor g = Tensor::empty(grad_out.shape(), false);
    std::memcpy(g.data(), grad_out.data(), static_cast<size_t>(grad_out.numel()) * sizeof(float)); 
    Tensor x = parents[0];
    for (i64 i = 0; i < x.numel(); ++i) {
      if (x.data()[i] <= 0.0f) g.data()[i] = 0.0f;
    }
    parents[0].add_grad(g);
  }
};

/**
 * @brief Applies the ReLU activation function to a tensor.
 *
 * @param x The input tensor.
 * @return The tensor with ReLU applied.
 */
Tensor relu(const Tensor& x) { 
  x.ensure_contiguous_or_throw("relu");

  bool req = GradMode::enabled() && x.requires_grad();
  
  Tensor out = Tensor::empty(x.shape(), req);

  const float* xp = x.data();
  float* op = out.data();

  for (i64 i = 0; i < x.numel(); ++i) {
    op[i] = (xp[i] < 0.0f) ? 0.0f : xp[i];
  }

  if (req) out.set_grad_fn(std::make_shared<ReluNode>(x));
  return out;
}

/**
 * @brief Node for sigmoid activation function.
 */
struct SigmoidNode : Node {
  Tensor out_saved;
  SigmoidNode(const Tensor& x, const Tensor& out) { 
    parents = {x}; 
    out_saved = out;
  }
  /**
   * @brief Performs the backward pass.
   *
   * @param grad_out The gradients to accumulate.
   */
  void backward(const Tensor& grad_out) override {
    Tensor ones = Tensor::ones(out_saved.shape());
    Tensor gx = mul(grad_out, mul(out_saved, sub(ones, out_saved)));
    parents[0].add_grad(gx);   
  }
};

/**
 * @brief Applies the sigmoid activation function to a tensor.
 *
 * @param x The input tensor.
 * @return The tensor with sigmoid applied.
 */
Tensor sigmoid(const Tensor& x) { 
  x.ensure_contiguous_or_throw("sigmoid");

  bool req = GradMode::enabled() && x.requires_grad();
  
  Tensor out = Tensor::empty(x.shape(), req);

  const float* xp = x.data();
  float* op = out.data();

  for (i64 i = 0; i < x.numel(); ++i) {
    op[i] = 1.0f / (1.0f + std::exp(-xp[i]));
  }

  if (req) out.set_grad_fn(std::make_shared<SigmoidNode>(x, out));
  return out;
}

}// namespace nn
