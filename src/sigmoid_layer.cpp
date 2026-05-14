// sigmoid_layer.cpp
#include "sigmoid_layer.h"

namespace nn {

Tensor SigmoidLayer::forward(const Tensor& x) const {
    return sigmoid(x);
}

} // namespace nn
