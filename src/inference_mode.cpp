/**
 * @file inference_mode.cpp
 * @brief Implementation of the InferenceMode RAII guard.
 *
 * Contains the constructor and destructor bodies for nn::InferenceMode.
 * All logic delegates directly to nn::GradMode, which manages a
 * thread-local boolean flag that every op's forward pass queries before
 * building autograd graph nodes.
 *
 * 
 */

#include "inference_mode.h"

namespace nn {

// -----------------------------------------------------------------------------
// InferenceMode::InferenceMode
//
// Save the current gradient-tracking state, then disable it.
// Saving first ensures that nested guards (e.g. NoGradGuard inside
// InferenceMode) restore the correct state when they are destroyed.
// -----------------------------------------------------------------------------

/**
 * @brief Save the current GradMode state and disable gradient tracking.
 *
 * The saved value is stored in previous_state_ so the destructor can
 * restore it unconditionally, whether the enclosing scope exits normally
 * or via an exception.
 */
InferenceMode::InferenceMode() {
    previous_state_ = GradMode::enabled(); // capture current state before changing it
    GradMode::set_enabled(false);          // disable autograd graph construction
}

// -----------------------------------------------------------------------------
// InferenceMode::~InferenceMode
//
// Restore the gradient-tracking state that was active before this guard
// was constructed.  Using the saved value (rather than unconditionally
// setting true) handles the case where inference mode was already off
// when this guard was created -- we do not accidentally re-enable it.
// -----------------------------------------------------------------------------

/**
 * @brief Restore the gradient-tracking state saved at construction time.
 *
 * Restoring the saved value (rather than unconditionally setting true)
 * is important for correct nesting: if gradient tracking was already
 * disabled when this guard was constructed, it remains disabled after the
 * guard is destroyed.
 */
InferenceMode::~InferenceMode() {
    GradMode::set_enabled(previous_state_); // restore whatever state was active before
}

} // namespace nn