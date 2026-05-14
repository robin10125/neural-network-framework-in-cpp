/**
 * @file parameter.cpp
 * @brief Parameter implementation.
 */

#include "parameter.h"

#include <stdexcept>

namespace nn {

Parameter::Parameter(Tensor value, std::string name, bool trainable)
  : value_(std::move(value)), name_(std::move(name)), trainable_(trainable) {
  // normalize
  value_ = value_.detach();
  value_.set_requires_grad(trainable_);
  value_.zero_grad();
}

/**
 * @brief Creates a parameter filled with zeros.
 *
 * @param shape The shape of the parameter.
 * @param name The name of the parameter.
 * @param trainable Whether the parameter is trainable.
 * @return A parameter filled with zeros.
 */
Parameter Parameter::zeros(std::vector<i64> shape, std::string name, bool trainable) {
  // Create a plain tensor (no history). It's fine if requires_grad is false.
  // the Parameter constructor will force requires_grad = trainable.
  Tensor t = Tensor::zeros(std::move(shape), /*requires_grad=*/false);

  // Wrap as Parameter; constructor will detach (leaf), set_requires_grad(trainable), zero_grad, etc.
  return Parameter(std::move(t), std::move(name), trainable);
}

/**
 * @brief Creates a parameter filled with ones.
 *
 * @param shape The shape of the parameter.
 * @param name The name of the parameter.
 * @param trainable Whether the parameter is trainable.
 * @return A parameter filled with ones.
 */
Parameter Parameter::ones(std::vector<i64> shape, std::string name, bool trainable) {
  // Create a plain tensor (no history). It's fine if requires_grad is false.
  // the Parameter constructor will force requires_grad = trainable.
  Tensor t = Tensor::ones(std::move(shape), /*requires_grad=*/false);

  // Wrap as Parameter; constructor will detach (leaf), set_requires_grad(trainable), zero_grad, etc.
  return Parameter(std::move(t), std::move(name), trainable);
}

/**
 * @brief Creates a parameter filled with random numbers from a normal distribution.
 *
 * @param shape The shape of the parameter.
 * @param mean The mean of the normal distribution.
 * @param stddev The standard deviation of the normal distribution.
 * @param seed The seed for the random number generator.
 * @param name The name of the parameter.
 * @param trainable Whether the parameter is trainable.
 * @return A parameter filled with random numbers from a normal distribution.
 */
Parameter Parameter::randn(std::vector<i64> shape,
                           float mean,
                           float stddev,
                           std::optional<std::uint64_t> seed,
                           std::string name,
                           bool trainable) {
  // Create a plain tensor (no history). It's fine if requires_grad is false.
  // the Parameter constructor will force requires_grad = trainable.
  Tensor t = Tensor::randn(std::move(shape), mean, stddev, seed, /*requires_grad=*/false);

  // Wrap as Parameter; constructor will detach (leaf), set_requires_grad(trainable), zero_grad, etc.
  return Parameter(std::move(t), std::move(name), trainable);
}

/**
 * @brief Returns a reference to the tensor.
 *
 * @return A reference to the tensor.
 */
Tensor& Parameter::tensor() { return value_; }
const Tensor& Parameter::tensor() const { return value_; }

/**
 * @brief Returns a reference to the tensor.
 *
 * @return A reference to the tensor.
 */
Tensor& Parameter::data() { return value_; }
const Tensor& Parameter::data() const { return value_; }

/**
 * @brief Returns a shared pointer to the gradient.
 *
 * @return A shared pointer to the gradient.
 */
std::shared_ptr<Tensor> Parameter::grad() const {
  return value_.grad();
}

/**
 * @brief Returns whether the parameter is trainable.
 *
 * @return Whether the parameter is trainable.
 */
bool Parameter::trainable() const { return trainable_; }

/**
 * @brief Sets whether the parameter is trainable.
 *
 * @param on Whether the parameter is trainable.
 */
void Parameter::set_trainable(bool on) {
  trainable_ = on;
  //TODO: enforce invariants
  value_.set_requires_grad(on);
  if (!on) {
    value_.zero_grad();
  }
}

/**
 * @brief Zeros the gradient.
 */
void Parameter::zero_grad() {
  value_.zero_grad();
}

/**
 * @brief Detaches the tensor.
 */
void Parameter::detach_() {
  value_ = value_.detach();
  //TODO: enforce invariants
  value_.set_requires_grad(trainable_);
  value_.zero_grad();
}

/**
 * @brief Returns the name of the parameter.
 *
 * @return The name of the parameter.
 */
const std::string& Parameter::name() const { return name_; }

/**
 * @brief Sets the name of the parameter.
 *
 * @param n The name of the parameter.
 */
void Parameter::set_name(std::string n) { name_ = std::move(n); }

/**
 * @brief Enforces the invariants of the parameter.
 */
void Parameter::enforce_invariants_() {
  /*
  TODO: enforce invariants, define defined()
  if (!value_.defined()) {
    throw std::invalid_argument("Parameter: undefined tensor");
  }
  */
  if (value_.numel() == 0) {
    throw std::invalid_argument("Parameter: zero-sized tensor");
  }

  value_ = value_.detach(); // Ensure parameter is a leaf
  //TODO: enforce invariants
  value_.set_requires_grad(trainable_); // Ensure requires_grad matches trainable flag
  value_.zero_grad(); // Clear grad
}

} // namespace nn
