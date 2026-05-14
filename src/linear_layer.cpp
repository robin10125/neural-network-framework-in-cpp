// linear_layer.cpp
#include "linear_layer.h"
#include "tensor.h"

#include <cmath>
#include <stdexcept>

namespace nn {

/**
 * @brief Node for linear transformation.
 * 
 * LinearNode — autograd node for the affine transformation y = x W^T + b
 *
 * Shapes:
 *   x  — {N, in_features}
 *   W  — {out_features, in_features}
 *   b  — {out_features}
 *   y  — {N, out_features}
 *
 * Gradients:
 *   dL/dW = dL/dy^T  *  x      matmul {out_features,N} x {N,in_features}
 *   dL/db = row-wise sum of dL/dy over N
 *   dL/dx = dL/dy    *  W      matmul {N,out_features}  x {out_features,in_features}
 */
struct LinearNode : Node {
    i64 N, in_f, out_f;
    bool use_bias;

    // parents[0] = x, parents[1] = W, parents[2] = b (if use_bias)
    LinearNode(const Tensor& x,
               const Tensor& W,
               const Tensor& b,
               i64 N_, i64 in_f_, i64 out_f_,
               bool use_bias_)
        : N(N_), in_f(in_f_), out_f(out_f_), use_bias(use_bias_) {
        parents = {x, W};
        if (use_bias) parents.push_back(b);
    }

    void backward(const Tensor& grad_out) override {
        // grad_out shape: {N, out_f}
        grad_out.ensure_contiguous_or_throw("LinearNode::backward");

        const float* go  = grad_out.data();   // {N, out_f}
        const float* xp  = parents[0].data(); // {N, in_f}
        const float* wp  = parents[1].data(); // {out_f, in_f}

        // ── dL/dW = go^T * x  →  {out_f, in_f} ──────────────────────────────
        if (parents[1].requires_grad()) {
            Tensor gW = Tensor::zeros({out_f, in_f}, false);
            float* gWp = gW.data();
            for (i64 o = 0; o < out_f; ++o)
                for (i64 i = 0; i < in_f; ++i)
                    for (i64 n = 0; n < N; ++n)
                        gWp[o * in_f + i] += go[n * out_f + o] * xp[n * in_f + i];
            parents[1].add_grad(gW);
        }

        // ── dL/db = sum over N of go  →  {out_f} ─────────────────────────────
        if (use_bias && parents[2].requires_grad()) {
            Tensor gb = Tensor::zeros({out_f}, false);
            float* gbp = gb.data();
            for (i64 n = 0; n < N; ++n)
                for (i64 o = 0; o < out_f; ++o)
                    gbp[o] += go[n * out_f + o];
            parents[2].add_grad(gb);
        }

        // ── dL/dx = go * W  →  {N, in_f} ─────────────────────────────────────
        if (parents[0].requires_grad()) {
            Tensor gx = Tensor::zeros({N, in_f}, false);
            float* gxp = gx.data();
            for (i64 n = 0; n < N; ++n)
                for (i64 i = 0; i < in_f; ++i)
                    for (i64 o = 0; o < out_f; ++o)
                        gxp[n * in_f + i] += go[n * out_f + o] * wp[o * in_f + i];
            parents[0].add_grad(gx);
        }
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Construction
// ─────────────────────────────────────────────────────────────────────────────

LinearLayer::LinearLayer(i64 in_features, i64 out_features, bool use_bias)
    : in_features_(in_features),
      out_features_(out_features),
      use_bias_(use_bias),
      // Kaiming uniform approximation: stddev = 1 / sqrt(in_features)
      weight_(Parameter::randn({out_features, in_features},
                               /*mean=*/0.0f,
                               /*stddev=*/1.0f / std::sqrt(static_cast<float>(in_features)),
                               /*seed=*/std::nullopt,
                               /*name=*/"weight",
                               /*trainable=*/true)),
      bias_(Parameter::zeros({out_features},
                             /*name=*/"bias",
                             /*trainable=*/use_bias)) {
    if (in_features <= 0 || out_features <= 0) {
        throw std::invalid_argument(
            "LinearLayer: in_features and out_features must be > 0");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// forward — y = x * W^T + b
// ─────────────────────────────────────────────────────────────────────────────

Tensor LinearLayer::forward(const Tensor& x) const {
    // ── Validate input ────────────────────────────────────────────────────────
    if (x.ndim() != 2) {
        throw std::invalid_argument(
            "LinearLayer::forward: input must be 2-D {N, in_features}, got rank " +
            std::to_string(x.ndim()));
    }
    if (x.shape()[1] != in_features_) {
        throw std::invalid_argument(
            "LinearLayer::forward: input in_features mismatch — expected " +
            std::to_string(in_features_) + ", got " +
            std::to_string(x.shape()[1]));
    }
    x.ensure_contiguous_or_throw("LinearLayer::forward");

    const i64 N    = x.shape()[0];
    const i64 in_f = in_features_;
    const i64 out_f = out_features_;

    const float* xp = x.data();
    const float* wp = weight_.data().data(); // {out_f, in_f}

    const bool req = GradMode::enabled() &&
                     (x.requires_grad()              ||
                      weight_.data().requires_grad() ||
                      (use_bias_ && bias_.data().requires_grad()));

    Tensor out = Tensor::zeros({N, out_f}, req);
    float* op  = out.data();

    // ── y = x * W^T ───────────────────────────────────────────────────────────
    // out[n, o] = sum_i  x[n, i] * W[o, i]
    for (i64 n = 0; n < N; ++n)
        for (i64 o = 0; o < out_f; ++o)
            for (i64 i = 0; i < in_f; ++i)
                op[n * out_f + o] += xp[n * in_f + i] * wp[o * in_f + i];

    // ── + b ───────────────────────────────────────────────────────────────────
    if (use_bias_) {
        const float* bp = bias_.data().data(); // {out_f}
        for (i64 n = 0; n < N; ++n)
            for (i64 o = 0; o < out_f; ++o)
                op[n * out_f + o] += bp[o];
    }

    // ── attach grad_fn ────────────────────────────────────────────────────────
    if (req) {
        out.set_grad_fn(std::make_shared<LinearNode>(
            x,
            weight_.data(),
            bias_.data(),
            N, in_f, out_f,
            use_bias_));
    }

    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// parameters
// ─────────────────────────────────────────────────────────────────────────────

std::vector<Parameter*> LinearLayer::parameters() {
    if (use_bias_) return {&weight_, &bias_};
    return {&weight_};
}

} // namespace nn
