// relu_layer.cpp
#include "relu_layer.h"

namespace nn {

Tensor ReLULayer::forward(const Tensor& x) const {
    return relu(x);
}

} // namespace nn
