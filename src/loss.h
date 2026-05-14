// loss.h
#pragma once

#include "tensor.h"

#include <memory>
#include <stdexcept>

namespace nn {

/**
 * @class Loss
 * @brief Loss — abstract base
 * Loss is a virtual class that is used to compute the loss of the model.
 */
class Loss {
public:
    virtual ~Loss() = default;

    /**
     * @brief Compute scalar loss and return it.
     * @param prediction  Model output (requires_grad=true for training).
     * @param target      Ground-truth tensor.
     * @return            Scalar Tensor holding the loss value.
     */
    virtual Tensor compute(const Tensor& prediction, const Tensor& target) = 0;

    /**
     * @brief Backpropagate gradients from the last compute() call.
     *        Gradients are accessible via get_input_grad() after this call.
     * @throws std::runtime_error if called before compute().
     */
    virtual void backward() = 0;

    /**
     * @brief Return the gradient with respect to prediction from the last
     *        backward() call, or nullptr if backward has not been called.
     *
     * Because Tensor copies do not share their grad_ field (only storage_
     * is shared), we expose the gradient here rather than expecting callers
     * to read it from their local pred variable.
     */
    std::shared_ptr<Tensor> get_input_grad() const { return input_grad_; }

protected:
    std::shared_ptr<Tensor> last_loss_;  ///< scalar loss from last compute()
    std::shared_ptr<Tensor> input_grad_; ///< gradient w.r.t. prediction
};


/**
 * @class MSELoss
 * @brief MSELoss is a class that is used to compute the loss of the model.
 * 
 * Forward : L = mean( (pred - target)^2 )
 * Backward: dL/d(pred_i) = 2*(pred_i - target_i) / N
 */

class MSELoss : public Loss {
public:
    /**
     * @param prediction  Any-shape Tensor.
     * @param target      Same shape as prediction.
     * @throws std::invalid_argument if shapes differ.
     */
    Tensor compute(const Tensor& prediction, const Tensor& target) override;

    /**
     * @brief Compute and store the MSE gradient in get_input_grad().
     * @throws std::runtime_error if compute() has not been called yet.
     */
    void backward() override;

private:
    // Raw value snapshots for manual gradient computation
    std::vector<float> pred_vals_;
    std::vector<float> target_vals_;
    std::vector<i64>   pred_shape_;
    bool computed_ = false;
};


/**
 * @class CrossEntropyLoss
 * @brief CrossEntropyLoss is a class that is used to compute the loss of the model.
 * 
 * prediction — shape [N, C]  raw logits (pre-softmax)
 * target     — shape [N]     float-encoded integer class indices (0-based)
 */

class CrossEntropyLoss : public Loss {
public:
    /**
     * @param prediction  Tensor of shape [N, C].
     * @param target      Tensor of shape [N] with float-encoded class indices.
     * @throws std::invalid_argument on shape errors or out-of-range indices.
     */
    Tensor compute(const Tensor& prediction, const Tensor& target) override;

    /**
     * @brief Compute and store the CE gradient in get_input_grad().
     * @throws std::runtime_error if compute() has not been called yet.
     */
    void backward() override;

private:
    std::vector<float> softmax_cache_; // [N*C] cached from forward
    std::vector<i64>   target_cache_;  // [N]   class indices
    std::vector<i64>   pred_shape_;    // [N, C]
    i64 N_ = 0, C_ = 0;
    bool computed_ = false;
};

} // namespace nn