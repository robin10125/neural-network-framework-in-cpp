/**
 * @file parameter.h
 * @brief Parameter wrapper API for trainable tensors.
 */

#pragma once

#include <memory>
#include <string>
#include <utility>

#include "tensor.h"

namespace nn {
/**
 * @class Parameter
 * @brief Wrapper around a Tensor used for trainable model state.
 *
 * Parameter stores a tensor value together with metadata such as a name and
 * whether the value should participate in gradient-based optimization.
 */
class Parameter {
public:
  /**
   * @brief Deleted default constructor.
   */
  Parameter() = delete; // empty/uninitialized parameter (optional convenience)

  /**
   * @brief Construct a parameter from a tensor value.
   * @param value Tensor to wrap.
   * @param name Optional parameter name.
   * @param trainable Whether gradients should be tracked for this parameter.
   */
  explicit Parameter(Tensor value, std::string name = "", bool trainable = true);

  /**
   * @brief Create a parameter initialized to zeros.
   * @param shape Parameter tensor shape.
   * @param name Optional parameter name.
   * @param trainable Whether gradients should be tracked for this parameter.
   * @return Zero-initialized parameter.
   */
  static Parameter zeros(std::vector<i64> shape, std::string name = "", bool trainable = true);

  /**
   * @brief Create a parameter initialized to ones.
   * @param shape Parameter tensor shape.
   * @param name Optional parameter name.
   * @param trainable Whether gradients should be tracked for this parameter.
   * @return One-initialized parameter.
   */
  static Parameter ones (std::vector<i64> shape, std::string name = "", bool trainable = true);

  /**
   * @brief Create a parameter initialized from a normal distribution.
   * @param shape Parameter tensor shape.
   * @param mean Distribution mean.
   * @param stddev Distribution standard deviation.
   * @param seed Optional random seed for reproducible initialization.
   * @param name Optional parameter name.
   * @param trainable Whether gradients should be tracked for this parameter.
   * @return Randomly initialized parameter.
   */
  static Parameter randn(std::vector<i64> shape,
                         float mean = 0.0f,
                         float stddev = 1.0f,
                         std::optional<std::uint64_t> seed = std::nullopt,
                         std::string name = "",
                         bool trainable = true);

  /**
   * @brief Return the wrapped tensor.
   * @return Mutable reference to the underlying tensor.
   */
  Tensor& tensor();  // underlying tensor

  /**
   * @brief Return the wrapped tensor.
   * @return Const reference to the underlying tensor.
   */
  const Tensor& tensor() const;

  /**
   * @brief Return the parameter value tensor.
   * @return Mutable reference to the underlying tensor.
   */
  Tensor& data();

  /**
   * @brief Return the parameter value tensor.
   * @return Const reference to the underlying tensor.
   */
  const Tensor& data() const;

  /**
   * @brief Return the accumulated gradient tensor, if any.
   * @return Shared pointer to the gradient tensor, or nullptr if no gradient is stored.
   */
  std::shared_ptr<Tensor> grad() const;

  /**
   * @brief Check whether this parameter is trainable.
   * @return True if gradients should be tracked for this parameter.
   */
  bool trainable() const;

  /**
   * @brief Enable or disable training for this parameter.
   * @param on True to enable gradient tracking, false to freeze the parameter.
   */
  void set_trainable(bool on);  // freeze/unfreeze; implementation may toggle requires_grad

  /**
   * @brief Clear any stored gradient.
   */
  void zero_grad();

  /**
   * @brief Detach the underlying tensor from any autograd history.
   */
  void detach_(); // in-place detach. Clears history and grad_fn. Keeps value

  /**
   * @brief Return the parameter name.
   * @return Parameter name string.
   */
  const std::string& name() const;

  /**
   * @brief Set the parameter name.
   * @param n New parameter name.
   */
  void set_name(std::string n);

private:

  Tensor value_;

  std::string name_;

  bool trainable_ = true;

private:

  /**
   * @brief Re-establish internal invariants after state changes.
   */
  void enforce_invariants_();
};

} // namespace nn
