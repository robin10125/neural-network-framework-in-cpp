// loss.cpp
#include "loss.h"
#include "tensor.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace nn {

// ─────────────────────────────────────────────────────────────────────────────
// Helper
// ─────────────────────────────────────────────────────────────────────────────

static void check_same_shape(const Tensor& a, const Tensor& b,
                              const std::string& ctx) {
    if (a.shape() != b.shape())
        throw std::invalid_argument(
            ctx + ": prediction and target must have the same shape");
}

// ─────────────────────────────────────────────────────────────────────────────
// MSELoss
//
// Why self-contained backward rather than Node + add_grad:
//
//   Tensor copies share storage_ (raw float data) but each copy has its own
//   grad_ field. A Node stores parents by value (copy), so add_grad on
//   parents[0] writes into that copy's grad_, not into the caller's variable.
//   Until grad_ is also reference-counted (a future refactor), we store the
//   gradient in Loss::input_grad_ and expose it via get_input_grad().
// ─────────────────────────────────────────────────────────────────────────────

Tensor MSELoss::compute(const Tensor& prediction, const Tensor& target) {
    check_same_shape(prediction, target, "MSELoss::compute");

    // Snapshot values needed for backward
    i64 N = prediction.numel();
    pred_vals_.assign(prediction.data(), prediction.data() + N);
    target_vals_.assign(target.data(),   target.data()   + N);
    pred_shape_ = prediction.shape();
    input_grad_.reset();
    computed_ = true;

    // Forward via implemented primitives
    Tensor diff    = sub(prediction, target.detach());
    Tensor squared = mul(diff, diff);
    Tensor loss    = mean(squared, std::nullopt, false);

    last_loss_ = std::make_shared<Tensor>(loss);
    return loss;
}

void MSELoss::backward() {
    if (!computed_)
        throw std::runtime_error(
            "MSELoss::backward: must call compute() before backward()");

    // dL/d(pred_i) = 2*(pred_i - target_i) / N
    i64 N = static_cast<i64>(pred_vals_.size());
    Tensor g = Tensor::zeros(pred_shape_, false);
    float* gp = g.data();
    float scale = 2.0f / static_cast<float>(N);
    for (i64 i = 0; i < N; ++i)
        gp[i] = scale * (pred_vals_[static_cast<size_t>(i)] -
                         target_vals_[static_cast<size_t>(i)]);

    input_grad_ = std::make_shared<Tensor>(g);
}

// ─────────────────────────────────────────────────────────────────────────────
// CrossEntropyLoss
// ─────────────────────────────────────────────────────────────────────────────

Tensor CrossEntropyLoss::compute(const Tensor& prediction, const Tensor& target) {
    const auto& ps = prediction.shape();
    const auto& ts = target.shape();

    if (ps.size() != 2)
        throw std::invalid_argument(
            "CrossEntropyLoss::compute: prediction must be 2-D [N, C], got rank " +
            std::to_string(ps.size()));

    N_ = ps[0];
    C_ = ps[1];

    if (ts.size() != 1 || ts[0] != N_)
        throw std::invalid_argument(
            "CrossEntropyLoss::compute: target must be 1-D [N] "
            "matching prediction batch size");

    const float* target_raw = target.data();
    target_cache_.resize(static_cast<size_t>(N_));
    for (i64 n = 0; n < N_; ++n) {
        auto cls = static_cast<i64>(target_raw[static_cast<size_t>(n)]);
        if (cls < 0 || cls >= C_)
            throw std::invalid_argument(
                "CrossEntropyLoss::compute: target index " +
                std::to_string(cls) + " out of range for C=" +
                std::to_string(C_));
        target_cache_[static_cast<size_t>(n)] = cls;
    }

    // Numerically-stable log-sum-exp NLL + build softmax cache for backward
    const float* logits = prediction.data();
    softmax_cache_.resize(static_cast<size_t>(N_ * C_));
    float total_nll = 0.0f;

    for (i64 n = 0; n < N_; ++n) {
        const float* row = logits + n * C_;
        float row_max = *std::max_element(row, row + C_);
        float sum_exp = 0.0f;
        for (i64 c = 0; c < C_; ++c) {
            float e = std::exp(row[c] - row_max);
            softmax_cache_[static_cast<size_t>(n * C_ + c)] = e;
            sum_exp += e;
        }
        float log_sum_exp = std::log(sum_exp) + row_max;
        for (i64 c = 0; c < C_; ++c)
            softmax_cache_[static_cast<size_t>(n * C_ + c)] /= sum_exp;

        i64 cls = target_cache_[static_cast<size_t>(n)];
        total_nll += -(row[cls] - log_sum_exp);
    }

    pred_shape_ = {N_, C_};
    input_grad_.reset();
    computed_ = true;

    float loss_val = total_nll / static_cast<float>(N_);
    Tensor loss = Tensor::scalar(loss_val, false);
    last_loss_ = std::make_shared<Tensor>(loss);
    return loss;
}

void CrossEntropyLoss::backward() {
    if (!computed_)
        throw std::runtime_error(
            "CrossEntropyLoss::backward: must call compute() before backward()");

    // dL/d(logit_{n,c}) = (softmax_{n,c} - 1{c == target_n}) / N
    Tensor g = Tensor::zeros({N_, C_}, false);
    float* gp = g.data();
    float inv_N = 1.0f / static_cast<float>(N_);

    for (i64 n = 0; n < N_; ++n) {
        i64 cls = target_cache_[static_cast<size_t>(n)];
        for (i64 c = 0; c < C_; ++c) {
            float s         = softmax_cache_[static_cast<size_t>(n * C_ + c)];
            float indicator = (c == cls) ? 1.0f : 0.0f;
            gp[n * C_ + c] = (s - indicator) * inv_N;
        }
    }

    input_grad_ = std::make_shared<Tensor>(g);
}

} // namespace nn