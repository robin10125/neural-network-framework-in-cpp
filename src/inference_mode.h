/**
 * @file inference_mode.h
 * @brief RAII guard that disables gradient tracking for the duration of an
 *        inference (prediction) pass.
 *
 * During training, the framework builds an autograd computation graph so that
 * gradients can be propagated back through the network.  That bookkeeping is
 * unnecessary -- and wasteful -- when the model is simply being used to make
 * predictions.  InferenceMode provides a scoped, exception-safe mechanism
 * for temporarily switching gradient tracking off and then restoring the
 * previous state when the guard goes out of scope.
 *
 * Typical usage:
 * @code
 *   {
 *       nn::InferenceMode guard;           // gradient tracking is now OFF
 *       nn::Tensor out = model.forward(input);
 *       // ... read predictions from out ...
 *   }                                      // guard destroyed: tracking restored
 * @endcode
 *
 * @note InferenceMode is intentionally non-copyable and non-movable; it should
 *       always be used as a stack-local variable.
 *
 * @see GradMode, NoGradGuard (tensor.h)
 *
 * @author Group 37
 */

#pragma once
#include "tensor.h"

namespace nn {

/**
 * @class InferenceMode
 * @brief RAII guard that disables gradient tracking during inference.
 *
 * Constructs by saving the current GradMode state and setting it to
 * false.  Destructs by restoring the saved state, regardless of how
 * the enclosing scope is exited (normal return, exception, etc.).
 *
 * Because inference mode is implemented via GradMode::set_enabled(), it
 * cooperates correctly with all layer forward passes: layers such as
 * LinearLayer, ReLULayer, and SigmoidLayer gate autograd-graph
 * construction on GradMode::enabled(), so no Node objects or gradient
 * buffers are allocated while an InferenceMode guard is alive.
 *
 *
 */
class InferenceMode {

public:

    /**
     * @brief Construct the guard and disable gradient tracking.
     *
     * Reads the current value of GradMode::enabled() and stores it in
     * previous_state_, then calls GradMode::set_enabled(false) to
     * suppress autograd-graph construction for any operations that follow.
     *
     * @post GradMode::enabled() == false
     */
    InferenceMode();

    /**
     * @brief Destroy the guard and restore the previous gradient-tracking state.
     *
     * Calls GradMode::set_enabled(previous_state_) so that the state is
     * returned to exactly what it was before this guard was constructed,
     * even when the scope is exited via an exception.
     *
     * @post GradMode::enabled() == value it held before construction
     */
    ~InferenceMode();

private:

    /**
     * @brief The gradient-tracking state captured at construction time.
     *
     * Saved so the destructor can restore it faithfully, whether it was
     * true (grad tracking on -- the normal training default) or false
     * (already inside another guard).
     */
    bool previous_state_;

};

} // namespace nn