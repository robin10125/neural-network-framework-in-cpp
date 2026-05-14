// parameter_and_tensor_acceptance.cpp
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/tensor.h"
#include "../src/parameter.h"

using namespace nn;

//helper functions

//checks if two floats are approximately equal
static bool approx_equal(float a, float b, float eps = 1e-6f) {
    return std::fabs(a - b) <= eps;
}

//checks if a tensor has the expected shape
static bool same_shape(const Tensor& t, const std::vector<i64>& expected) {
    return t.shape() == expected;
}

//checks if the values in a tensor are approximately equal to the expected values
static bool tensor_values_equal(const Tensor& t,
                                const std::vector<float>& expected,
                                float eps = 1e-6f) {
    if (t.numel() != static_cast<i64>(expected.size())) return false;
    const float* p = t.data();
    for (i64 i = 0; i < t.numel(); ++i) {
        if (!approx_equal(p[i], expected[static_cast<std::size_t>(i)], eps)) {
            return false;
        }
    }
    return true;
}

//reports the result of a test
static void report(const std::string& name, bool ok) {
    std::cout << (ok ? "Passed: " : "Failed: ") << name << '\n';
}

int main() {
    
    //track failures
    int failures = 0;

    try {
        // Tensor acceptance tests (sans-autograd)

        //test zeros
        Tensor t0 = Tensor::zeros({2, 3}, false);
        bool ok_t0 = same_shape(t0, {2, 3}) &&
                     t0.numel() == 6 &&
                     t0.ndim() == 2 &&
                     t0.is_contiguous() &&
                     !t0.requires_grad();
        report("Tensor::zeros creates tensor with correct shape/numel", ok_t0);
        if (!ok_t0) ++failures;

        //test ones
        Tensor t1 = Tensor::ones({2, 2}, false);
        bool ok_t1 = tensor_values_equal(t1, {1.f, 1.f, 1.f, 1.f});
        report("Tensor::ones initializes all values to 1", ok_t1);
        if (!ok_t1) ++failures;

        //test from_vector
        Tensor t2 = Tensor::from_vector({1.f, 2.f, 3.f, 4.f}, {2, 2}, false);
        bool ok_t2 = same_shape(t2, {2, 2}) &&
                     tensor_values_equal(t2, {1.f, 2.f, 3.f, 4.f});
        report("Tensor::from_vector stores provided values correctly", ok_t2);
        if (!ok_t2) ++failures;

        //test scalar   
        Tensor s = Tensor::scalar(3.5f, false);
        bool ok_s = s.ndim() == 0 &&
                    s.numel() == 1 &&
                    approx_equal(s.item(), 3.5f);
        report("Tensor::scalar creates scalar tensor with correct item()", ok_s);
        if (!ok_s) ++failures;

        //test reshape
        Tensor r = t2.reshape({4, 1});
        bool ok_r = same_shape(r, {4, 1}) &&
                    r.numel() == 4 &&
                    r.is_contiguous() &&
                    tensor_values_equal(r, {1.f, 2.f, 3.f, 4.f});
        report("Tensor::reshape works on contiguous tensor", ok_r);
        if (!ok_r) ++failures;

        //test detach
        Tensor d = t2.detach();
        bool ok_d = same_shape(d, {2, 2}) &&
                    d.numel() == 4 &&
                    tensor_values_equal(d, {1.f, 2.f, 3.f, 4.f});
        report("Tensor::detach preserves value/shape for forward use", ok_d);
        if (!ok_d) ++failures;

        // Parameter acceptance tests (minus autograd-dependent behavior)
        //test parameter constructor
        Tensor base = Tensor::from_vector({10.f, 20.f, 30.f, 40.f}, {2, 2}, false);
        Parameter p(base, "W", true);

        //test parameter wrapping and storing metadata
        bool ok_p0 = same_shape(p.data(), {2, 2}) &&
                     tensor_values_equal(p.data(), {10.f, 20.f, 30.f, 40.f}) &&
                     p.name() == "W" &&
                     p.trainable() == true;
        report("Parameter wraps tensor and stores metadata", ok_p0);
        if (!ok_p0) ++failures;

        //test parameter provides access to underlying value tensor
        bool ok_p1 = (&p.tensor() == &p.data()) &&
                     same_shape(p.tensor(), {2, 2});
        report("Parameter provides access to underlying value tensor", ok_p1);
        if (!ok_p1) ++failures;

        //test parameter gradient handle
        bool ok_p2 = (p.grad() == nullptr);
        report("Parameter gradient handle is initially empty/null", ok_p2);
        if (!ok_p2) ++failures;

        //test parameter metadata setters
        p.set_name("weights");
        p.set_trainable(false);
        bool ok_p3 = (p.name() == "weights") && (p.trainable() == false);
        report("Parameter metadata setters update name/trainable flag", ok_p3);
        if (!ok_p3) ++failures;

        //test zero_grad
        p.zero_grad();
        bool ok_p4 = (p.grad() == nullptr);
        report("Parameter::zero_grad safely clears gradient state", ok_p4);
        if (!ok_p4) ++failures;

        // detach_ should preserve values and clear gradient/history state
        p.detach_();
        bool ok_p5 = same_shape(p.data(), {2, 2}) &&
                     tensor_values_equal(p.data(), {10.f, 20.f, 30.f, 40.f}) &&
                     (p.grad() == nullptr);
        report("Parameter::detach_ preserves value and clears gradient state", ok_p5);
        if (!ok_p5) ++failures;

    } catch (const std::exception& e) {
        std::cerr << "ERROR: Exception during acceptance test: " << e.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}