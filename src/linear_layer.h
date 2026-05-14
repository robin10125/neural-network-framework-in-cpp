// linear_layer.h
#pragma once

#include "tensor.h"
#include "parameter.h"

#include <vector>
#include <string>

namespace nn {

/**
 * @class LinearLayer
 * @brief Fully-connected (affine) layer: y = x * W^T + b
 *
 * Applies a learned linear transformation to the input:
 *   y = x W^T + b
 *
 * where:
 *   x — input  of shape {N, in_features}
 *   W — weight of shape {out_features, in_features}  (stored transposed for matmul)
 *   b — bias   of shape {out_features}
 *   y — output of shape {N, out_features}
 *
 * Parameters:
 *   weight_  — shape {out_features, in_features}, initialised with randn
 *              scaled by 1/sqrt(in_features) (Kaiming-uniform approximation)
 *   bias_    — shape {out_features}, initialised to zeros
 *
 * Autograd:
 *   dL/dW   = dL/dy^T * x          shape {out_features, in_features}
 *   dL/db   = sum over N of dL/dy  shape {out_features}
 *   dL/dx   = dL/dy * W            shape {N, in_features}
 *
 * Typical usage:
 * @code
 *   nn::LinearLayer fc(128, 64);
 *
 *   nn::Tensor x   = ...; // shape {N, 128}
 *   nn::Tensor out = fc.forward(x); // shape {N, 64}
 *   loss.backward();
 * @endcode
 */
class LinearLayer {
public:
    /**
     * @brief Construct a LinearLayer.
     * @param in_features   Number of input features.
     * @param out_features  Number of output features.
     * @param use_bias      Whether to include a bias term (default: true).
     * @throws std::invalid_argument if in_features or out_features <= 0.
     */
    LinearLayer(i64 in_features, i64 out_features, bool use_bias = true);

    /**
     * @brief Forward pass: compute y = x * W^T + b
     *
     * @param x  Input tensor of shape {N, in_features} (must be contiguous).
     * @return   Output tensor of shape {N, out_features}.
     * @throws std::invalid_argument if x is not 2-D or inner dim mismatches.
     * @throws std::runtime_error    if x is not contiguous.
     */
    Tensor forward(const Tensor& x) const;

    /**
     * @brief Convenience call operator — delegates to forward().
     */
    Tensor operator()(const Tensor& x) const { return forward(x); }

    /**
     * @brief Returns pointers to all trainable parameters {weight, [bias]}.
     */
    std::vector<Parameter*> parameters();

    // ── Accessors ─────────────────────────────────────────────────────────────
    const Parameter& weight() const { return weight_; }
    const Parameter& bias()   const { return bias_;   }
    i64 in_features()  const { return in_features_;  }
    i64 out_features() const { return out_features_; }

private:
    i64 in_features_;
    i64 out_features_;
    bool use_bias_;

    Parameter weight_;  // shape {out_features, in_features}
    Parameter bias_;    // shape {out_features}
};

} // namespace nn
