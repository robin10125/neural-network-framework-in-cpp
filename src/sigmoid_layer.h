// sigmoid_layer.h
#pragma once

#include "tensor.h"
#include "parameter.h"

#include <vector>

namespace nn {

/**
 * @class SigmoidLayer
 * @brief Element-wise sigmoid activation layer.
 *
 * Applies the sigmoid function σ(x) = 1 / (1 + exp(-x)) to every element
 * of the input tensor. Outputs are in the open range (0, 1), making this
 * layer suitable as the final activation for binary classification.
 *
 * This layer has NO learnable parameters. It is stateless between calls
 * and behaves identically during training and inference (gradient flow
 * is controlled by GradMode / InferenceMode at the op level).
 *
 * Autograd:
 *   dL/dx_i = dL/dy_i * σ(x_i) * (1 − σ(x_i))
 *
 * Typical usage:
 * @code
 *   nn::SigmoidLayer act;
 *
 *   nn::Tensor logits = ...; // shape {N} or {N, 1}
 *   nn::Tensor probs  = act.forward(logits);  // values in (0, 1)
 *   loss.backward();
 * @endcode
 */
class SigmoidLayer {
public:
    SigmoidLayer() = default;

    /**
     * @brief Apply sigmoid element-wise to the input.
     *
     * When GradMode is enabled and the input requires_grad, a SigmoidNode
     * is attached so gradients flow back through this layer automatically.
     *
     * @param x  Input tensor of any shape (must be contiguous).
     * @return   Tensor of identical shape with values in (0, 1).
     * @throws std::runtime_error if x is not contiguous.
     */
    Tensor forward(const Tensor& x) const;

    /**
     * @brief Convenience call operator — delegates to forward().
     */
    Tensor operator()(const Tensor& x) const { return forward(x); }

    /**
     * @brief Returns an empty parameter list (sigmoid has no learnable weights).
     */
    std::vector<Parameter*> parameters() { return {}; }
};

} // namespace nn
