// relu_layer.h
#pragma once

#include "tensor.h"
#include "parameter.h"

#include <vector>

namespace nn {

/**
 * @class ReLULayer
 * @brief Element-wise ReLU activation layer.
 *
 * Applies ReLU(x) = max(0, x) element-wise to the input tensor.
 *
 * This layer has NO learnable parameters. Behavior is identical during
 * training and inference — gradient flow is controlled by GradMode /
 * InferenceMode at the op level.
 *
 * Autograd:
 *   dL/dx_i = dL/dy_i  if x_i > 0
 *           = 0         if x_i <= 0
 *
 * Typical usage:
 * @code
 *   nn::ReLULayer act;
 *
 *   nn::Tensor x   = ...; // any shape
 *   nn::Tensor out = act.forward(x);
 *   loss.backward();
 * @endcode
 */
class ReLULayer {
public:
    ReLULayer() = default;

    /**
     * @brief Apply ReLU element-wise to the input.
     *
     * When GradMode is enabled and the input requires_grad, a ReLUNode
     * is attached so gradients flow back through this layer automatically.
     *
     * @param x  Input tensor of any shape (must be contiguous).
     * @return   Tensor of identical shape with negative values zeroed out.
     * @throws std::runtime_error if x is not contiguous.
     */
    Tensor forward(const Tensor& x) const;

    /**
     * @brief Convenience call operator — delegates to forward().
     */
    Tensor operator()(const Tensor& x) const { return forward(x); }

    /**
     * @brief Returns an empty parameter list (ReLU has no learnable weights).
     */
    std::vector<Parameter*> parameters() { return {}; }
};

} // namespace nn
