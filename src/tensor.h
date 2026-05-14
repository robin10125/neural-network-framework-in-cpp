/**
 * @file tensor.h
 * @brief Tensor API for numerical operations and autograd.
 */

#pragma once

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unordered_set>

namespace nn {

using i64 = std::int64_t;

/**
 * @brief Computes the product of all elements in a vector.
 * @param xs The vector of integers.
 * @return The product of all elements in the vector.
 */
inline i64 prod(const std::vector<i64>& xs) {
  i64 p = 1;
  for (i64 v : xs) p *= v;
  return p;
}

/**
 * @brief Manages the global gradient tracking mode.
 */
struct GradMode {
  /**
   * @brief Return a mutable reference to the thread-local grad-mode flag.
   * @return Reference to the internal enabled flag.
   */
  static bool& enabled_ref();

  /**
   * @brief Check whether gradient tracking is enabled.
   * @return True if autograd is enabled for the current thread.
   */
  static bool enabled();

  /**
   * @brief Enable or disable gradient tracking.
   * @param on New gradient-tracking state.
   */
  static void set_enabled(bool on);
};

/**
 * @brief RAII guard to temporarily disable gradient tracking.
 */
struct NoGradGuard {
  bool prev;

  /**
   * @brief Construct the guard and disable gradient tracking.
   */
  NoGradGuard();

  /**
   * @brief Destroy the guard and restore the previous grad-mode state.
   */
  ~NoGradGuard();
};

/**
 * @brief Shared owning buffer for tensor data.
 */
struct Storage {
  std::unique_ptr<float[]> data;
  i64 size = 0; // number of float elements

  /**
   * @brief Construct an empty storage object.
   */
  Storage() = default;

  /**
   * @brief Allocate storage for a fixed number of float elements.
   * @param n Number of float elements to allocate.
   */
  explicit Storage(i64 n);

  /**
   * @brief Return a mutable pointer to the storage buffer.
   * @return Pointer to the first stored element.
   */
  float* ptr() { return data.get(); }

  /**
   * @brief Return a const pointer to the storage buffer.
   * @return Const pointer to the first stored element.
   */
  const float* ptr() const { return data.get(); }
};

// Forward decl
struct Node;


/**
 * @class Tensor
 * @brief Multi-dimensional tensor with autograd support.
 *
 * Tensor stores floating-point data with shape and stride metadata and
 * provides tensor arithmetic, reductions, matrix multiplication, views, and
 * automatic differentiation support.
 */
class Tensor {
public:
  /**
   * @brief Create an uninitialized tensor with the given shape.
   * @param shape Tensor shape.
   * @param requires_grad Whether the tensor should track gradients.
   * @return Newly allocated tensor.
   */
  static Tensor empty(std::vector<i64> shape, bool requires_grad = false);
  /**
   * @brief Create a tensor filled with zeros.
   * @param shape Tensor shape.
   * @param requires_grad Whether the tensor should track gradients.
   * @return Zero-initialized tensor.
   */
  static Tensor zeros(std::vector<i64> shape, bool requires_grad = false);
  /**
   * @brief Create a tensor filled with ones.
   * @param shape Tensor shape.
   * @param requires_grad Whether the tensor should track gradients.
   * @return One-initialized tensor.
   */
  static Tensor ones (std::vector<i64> shape, bool requires_grad = false);
  /**
   * @brief Create a tensor initialized from a normal distribution.
   * @param shape Tensor shape.
   * @param mean Distribution mean.
   * @param stddev Distribution standard deviation.
   * @param seed Optional random seed.
   * @param requires_grad Whether the tensor should track gradients.
   * @return Randomly initialized tensor.
   */
  static Tensor randn(std::vector<i64> shape,
                    float mean = 0.0f,
                    float stddev = 1.0f,
                    std::optional<std::uint64_t> seed = std::nullopt,
                    bool requires_grad = false);
                

  /**
   * @brief Create a tensor from a flat vector of values.
   * @param data Flat tensor data in row-major order.
   * @param shape Tensor shape.
   * @param requires_grad Whether the tensor should track gradients.
   * @return Tensor containing the provided values.
   */
  static Tensor from_vector(std::vector<float> data,
                            std::vector<i64> shape,
                            bool requires_grad = false);

  /**
   * @brief Create a scalar tensor.
   * @param v Scalar value.
   * @param requires_grad Whether the tensor should track gradients.
   * @return Scalar tensor containing @p v.
   */
  static Tensor scalar(float v, bool requires_grad = false);

  /**
   * @brief Construct an empty tensor handle.
   */
  Tensor() = default;

  /**
   * @brief Return the tensor shape.
   * @return Shape vector.
   */
  const std::vector<i64>& shape() const { return shape_; }
  /**
   * @brief Return the tensor strides.
   * @return Stride vector.
   */
  const std::vector<i64>& strides() const { return strides_; }
  /**
   * @brief Return the tensor rank.
   * @return Number of dimensions.
   */
  i64 ndim() const { return static_cast<i64>(shape_.size()); }
  /**
   * @brief Return the total number of elements.
   * @return Element count.
   */
  i64 numel() const { return numel_; }
  /**
   * @brief Check whether the tensor is contiguous in memory.
   * @return True if the tensor uses contiguous storage.
   */
  bool is_contiguous() const;

  /**
   * @brief Check whether the tensor requires gradients.
   * @return True if gradients should be tracked.
   */
  bool requires_grad() const { return requires_grad_; }
  /**
   * @brief Set whether gradients should be tracked.
   * @param on New gradient-tracking state.
   */
  void set_requires_grad(bool on) { requires_grad_ = on; }
  
  /**
   * @brief Check whether the tensor is a leaf in the autograd graph.
   * @return True if the tensor has no producing grad function.
   */
  bool is_leaf() const { return is_leaf_; }

  /**
   * @brief Return a const pointer to the underlying storage buffer.
   * @return Pointer to the first visible tensor element.
   */
  const float* data() const;
  /**
   * @brief Return a mutable pointer to the underlying storage buffer.
   * @return Pointer to the first visible tensor element.
   */
  float* data();

  /**
   * @brief Return the scalar value of the tensor.
   * @return Scalar tensor value.
   * @throws std::runtime_error if the tensor is not scalar.
   */
  float item() const;

  /**
   * @brief Return a reshaped view of the tensor.
   * @param new_shape Requested output shape.
   * @return Reshaped tensor view.
   */
  Tensor reshape(std::vector<i64> new_shape) const;       // view if contiguous
  /**
   * @brief Return a view with two dimensions swapped.
   * @param dim0 First dimension index.
   * @param dim1 Second dimension index.
   * @return Transposed tensor view.
   */
  Tensor transpose(i64 dim0, i64 dim1) const;             // view
  /**
   * @brief Return a contiguous version of the tensor.
   * @return Contiguous tensor, copying data only when needed.
   */
  Tensor contiguous() const;                              // returns contiguous copy if needed
  /**
   * @brief Return a tensor detached from autograd history.
   * @return Detached tensor sharing the same storage.
   */
  Tensor detach() const;                                  // shares storage, drops autograd history
  /**
   * @brief Run backward on a scalar tensor using an implicit gradient of 1.
   */
  void backward();                                        // only for scalar
  /**
   * @brief Run backward with an explicit upstream gradient.
   * @param grad_out Upstream gradient tensor.
   */
  void backward(const Tensor& grad_out);                  // general
  /**
   * @brief Clear any accumulated gradient.
   */
  void zero_grad();                                       // clears accumulated grad
  /**
   * @brief Return the accumulated gradient tensor, if present.
   * @return Shared pointer to the gradient tensor, or nullptr if unset.
   */
  std::shared_ptr<Tensor> grad() const { return (grad_slot_ && *grad_slot_) ? *grad_slot_ : nullptr; }
  /**
   * @brief Adds two tensors.
   * @param a The first tensor.
   * @param b The second tensor.
   * @return The sum of the two tensors.
   */
  friend Tensor add(const Tensor& a, const Tensor& b);
  /**
   * @brief Subtracts two tensors.
   * @param a The first tensor.
   * @param b The second tensor.
   * @return The difference of the two tensors.
   */
  friend Tensor sub(const Tensor& a, const Tensor& b);
  /**
   * @brief Multiplies two tensors.
   * @param a The first tensor.
   * @param b The second tensor.
   * @return The product of the two tensors.
   */
  friend Tensor mul(const Tensor& a, const Tensor& b);
  /**
   * @brief Divides two tensors.
   * @param a The first tensor.
   * @param b The second tensor.
   * @return The quotient of the two tensors.
   */
  friend Tensor div(const Tensor& a, const Tensor& b);

  /**
   * @brief Computes the exponential of a tensor.
   * @param x The tensor.
   * @return The exponential of the tensor.
   */
  friend Tensor exp(const Tensor& x);
  /**
   * @brief Computes the natural logarithm of a tensor.
   * @param x The tensor.
   * @return The natural logarithm of the tensor.
   */
  friend Tensor log(const Tensor& x);

  /**************************************
   * Reductions
   **************************************/  
  
  /**
   * @brief Computes the sum of a tensor.
   * @param x The tensor.
   * @param axis The axis to sum over.
   * @param keepdim Whether to keep the reduced dimension.
   * @return The sum of the tensor.
   */
  friend Tensor sum(const Tensor& x, std::optional<i64> axis, bool keepdim);
  /**
   * @brief Computes the mean of a tensor.
   * @param x The tensor.
   * @param axis The axis to compute the mean over.
   * @param keepdim Whether to keep the reduced dimension.
   * @return The mean of the tensor.
   */
  friend Tensor mean(const Tensor& x, std::optional<i64> axis, bool keepdim);

  /**
   * @brief Multiplies two tensors.
   * @param a The first tensor.
   * @param b The second tensor.
   * @return The product of the two tensors.
   */
  friend Tensor matmul(const Tensor& a, const Tensor& b);

  /**
   * @brief Computes the ReLU activation of a tensor.
   * @param x The tensor.
   * @return The ReLU activation of the tensor.
   */
  friend Tensor relu(const Tensor& x);
  /**
   * @brief Computes the sigmoid activation of a tensor.
   * @param x The tensor.
   * @return The sigmoid activation of the tensor.
   */
  friend Tensor sigmoid(const Tensor& x);

  /**************************************
   * Convenience Operators
   **************************************/  
  /**
   * @brief Adds two tensors.
   * @param other The other tensor.
   * @return The sum of the two tensors.
   */
  Tensor operator+(const Tensor& other) const { return add(*this, other); }
  /**
   * @brief Subtracts two tensors.
   * @param other The other tensor.
   * @return The difference of the two tensors.
   */
  Tensor operator-(const Tensor& other) const { return sub(*this, other); }
  /**
   * @brief Multiplies two tensors.
   * @param other The other tensor.
   * @return The product of the two tensors.
   */
  Tensor operator*(const Tensor& other) const { return mul(*this, other); }
  /**
   * @brief Divides two tensors.
   * @param other The other tensor.
   * @return The quotient of the two tensors.
   */
  Tensor operator/(const Tensor& other) const { return div(*this, other); }
  
  /**
   * @brief Ensures the tensor is contiguous.
   * @param where The location where the tensor is being used.
   */
  void ensure_contiguous_or_throw(const std::string& where) const;
  /**
   * @brief Sets the gradient function of the tensor.
   * @param fn The gradient function.
   */
  void set_grad_fn(std::shared_ptr<Node> fn);
  /**
   * @brief Adds a gradient to the tensor.
   * @param g The gradient to add.
   */
  void add_grad(const Tensor& g);


private:
  /**************************************
   * Core State (View)
   **************************************/
   
  /**
   * @brief The storage of the tensor.
   */
  std::shared_ptr<Storage> storage_;
  /**
   * @brief The shape of the tensor.
   */
  std::vector<i64> shape_;
  /**
   * @brief The strides of the tensor.
   */
  std::vector<i64> strides_;
  /**
   * @brief The offset of the tensor.
   */
  i64 offset_ = 0; // in elements
  /**
   * @brief The number of elements in the tensor.
   */
  i64 numel_ = 0;

  /**************************************
   * Autograd State
   **************************************/  
  /**
   * @brief Whether the tensor requires a gradient.
   */
  bool requires_grad_ = false;
  /**
   * @brief Whether the tensor is a leaf.
   */
  bool is_leaf_ = true;                      // leaf if created by user/Parameter and not result of op
  /**
   * @brief The gradient slot of the tensor.
   */
  std::shared_ptr<std::shared_ptr<Tensor>> grad_slot_;
  /**
   * @brief The gradient function of the tensor.
   */
  std::shared_ptr<Node> grad_fn_ = nullptr;  // nullptr for leaf or no_grad results

private:
  /**************************************
   * Private Constructor
   **************************************/ 
  
   /**
   * @brief Private constructor for internal use (views/ops).
   * @param storage The storage of the tensor.
   * @param shape The shape of the tensor.
   * @param strides The strides of the tensor.
   * @param offset The offset of the tensor.
   * @param requires_grad Whether the tensor requires a gradient.
   */
  Tensor(std::shared_ptr<Storage> storage,
         std::vector<i64> shape,
         std::vector<i64> strides,
         i64 offset,
         bool requires_grad);

  /**************************************
   * Helpers
   **************************************/
  /**
   * @brief Ensures the tensor has storage.
   */
  void ensure_has_storage() const;
  /**
   * @brief Ensures the tensor is a scalar.
   */
  void ensure_scalar() const;

  /**************************************
   * Autograd Internals
   **************************************/
  /**
   * @brief Temporarily moved to public for demo
   */
  //void set_grad_fn(std::shared_ptr<Node> fn); // marks non-leaf if fn != nullptr
  /**
   * @brief Accumulates the gradient to the tensor.
   * @param g The gradient to accumulate.
   */
  void accumulate_grad(const Tensor& g);      // grad_ += g (allocates if needed)

  /**
   * @brief Builds the topological sort of the tensor.
   * @param t The tensor.
   * @param topo The topological sort.
   * @param seen_nodes The set of seen nodes.
   */
  static void dfs_build(const Tensor& t,
                        std::vector<Tensor>& topo,
                        std::unordered_set<const Node*>& seen_nodes);
};

/*******************************************
* Autograd Node interface
*******************************************/

/**
 * @brief The autograd node interface.
 */
struct Node {
  // Keep parents alive for backward. 
  // (For memory optimization later we may use weak_ptr or intrusive graph.)
  /**
   * @brief The parents of the node.
   */
  std::vector<Tensor> parents;

  /**
   * @brief Virtual destructor.
   */
  virtual ~Node() = default;

  /**
   * @brief Computes the backward pass of the node.
   * @param grad_out The gradient of the output.
   */
  virtual void backward(const Tensor& grad_out) = 0;
};

/*******************************************
* Broadcasting helpers (used by ops)
*******************************************/

/**
 * @brief Computes the broadcasted output shape of two tensors.
 * @param a_shape The shape of the first tensor.
 * @param b_shape The shape of the second tensor.
 * @return The broadcasted output shape.
 */
std::vector<i64> broadcast_shape(const std::vector<i64>& a_shape,
                                const std::vector<i64>& b_shape);

/**
 * @brief Reduces the gradient to the target shape.
 * @param grad The gradient to reduce.
 * @param target_shape The target shape.
 * @return The reduced gradient.
 */
Tensor reduce_to_shape(const Tensor& grad,
                       const std::vector<i64>& target_shape);

/*******************************************
* Top-level ops declarations
*******************************************/

/**
 * @brief Adds two tensors.
 * @param a The first tensor.
 * @param b The second tensor.
 * @return The sum of the two tensors.
 */
Tensor add(const Tensor& a, const Tensor& b);
/**
 * @brief Subtracts two tensors.
 * @param a The first tensor.
 * @param b The second tensor.
 * @return The difference of the two tensors.
 */
Tensor sub(const Tensor& a, const Tensor& b);
/**
 * @brief Multiplies two tensors.
 * @param a The first tensor.
 * @param b The second tensor.
 * @return The product of the two tensors.
 */
Tensor mul(const Tensor& a, const Tensor& b);
/**
 * @brief Divides two tensors.
 * @param a The first tensor.
 * @param b The second tensor.
 * @return The quotient of the two tensors.
 */
Tensor div(const Tensor& a, const Tensor& b);

/**
 * @brief Computes the exponential of a tensor.
 * @param x The tensor.
 * @return The exponential of the tensor.
 */
Tensor exp(const Tensor& x);
/**
 * @brief Computes the natural logarithm of a tensor.
 * @param x The tensor.
 * @return The natural logarithm of the tensor.
 */
Tensor log(const Tensor& x);

/**
 * @brief Computes the sum of a tensor.
 * @param x The tensor.
 * @param axis The axis to sum over.
 * @param keepdim Whether to keep the dimension.
 * @return The sum of the tensor.
 */
Tensor sum(const Tensor& x, std::optional<i64> axis, bool keepdim);
/**
 * @brief Computes the mean of a tensor.
 * @param x The tensor.
 * @param axis The axis to compute the mean over.
 * @param keepdim Whether to keep the dimension.
 * @return The mean of the tensor.
 */
Tensor mean(const Tensor& x, std::optional<i64> axis, bool keepdim);

/**
 * @brief Computes the matrix multiplication of two tensors.
 * @param a The first tensor.
 * @param b The second tensor.
 * @return The matrix product of the two tensors.
 */
Tensor matmul(const Tensor& a, const Tensor& b);

/**
 * @brief Computes the rectified linear unit of a tensor.
 * @param x The tensor.
 * @return The rectified linear unit of the tensor.
 */
Tensor relu(const Tensor& x);
/**
 * @brief Computes the sigmoid of a tensor.
 * @param x The tensor.
 * @return The sigmoid of the tensor.
 */
Tensor sigmoid(const Tensor& x);

} // namespace nn
