// test_autograd.cpp
// Compile: g++ -std=c++17 -O2 tests/test_autograd.cpp src/tensor.cpp -o test_autograd && ./test_autograd

#include "../src/tensor.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <string>

using namespace nn;

static int tests_run    = 0;
static int tests_passed = 0;

static void pass(const std::string& name) {
    ++tests_run; ++tests_passed;
    std::cout << "PASS " << name << "\n";
}
static void fail(const std::string& name, const std::string& reason) {
    ++tests_run;
    std::cout << "FAIL " << name << " — " << reason << "\n";
}
static bool approx(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) < tol;
}
static bool grad_approx(const Tensor& t, const std::vector<float>& expected, float tol = 1e-5f) {
    auto g = t.grad();
    if (!g) return false;
    if (g->numel() != static_cast<i64>(expected.size())) return false;
    const float* p = g->data();
    for (i64 i = 0; i < g->numel(); ++i)
        if (!approx(p[i], expected[static_cast<size_t>(i)], tol)) return false;
    return true;
}

int main() {
    std::cout << "Autograd Tests\n";

    // add backward
    // z = a + b, loss = sum(z)
    // da = [1,1], db = [1,1]
    {
        Tensor a = Tensor::from_vector({2.f, 3.f}, {2}, true);
        Tensor b = Tensor::from_vector({4.f, 5.f}, {2}, true);
        Tensor z = add(a, b);
        Tensor loss = sum(z, std::nullopt, false);
        loss.backward();
        bool ok = grad_approx(a, {1.f, 1.f}) && grad_approx(b, {1.f, 1.f});
        ok ? pass("add backward") : fail("add backward", "incorrect gradients");
    }

    // sub backward
    // z = a - b, loss = sum(z)
    // da = [1,1], db = [-1,-1]
    {
        Tensor a = Tensor::from_vector({5.f, 7.f}, {2}, true);
        Tensor b = Tensor::from_vector({2.f, 3.f}, {2}, true);
        Tensor z = sub(a, b);
        Tensor loss = sum(z, std::nullopt, false);
        loss.backward();
        bool ok = grad_approx(a, {1.f, 1.f}) && grad_approx(b, {-1.f, -1.f});
        ok ? pass("sub backward") : fail("sub backward", "incorrect gradients");
    }

    // mul backward
    // z = a * b, loss = sum(z)
    // da = b = [4,5], db = a = [2,3]
    {
        Tensor a = Tensor::from_vector({2.f, 3.f}, {2}, true);
        Tensor b = Tensor::from_vector({4.f, 5.f}, {2}, true);
        Tensor z = mul(a, b);
        Tensor loss = sum(z, std::nullopt, false);
        loss.backward();
        bool ok = grad_approx(a, {4.f, 5.f}) && grad_approx(b, {2.f, 3.f});
        ok ? pass("mul backward") : fail("mul backward", "incorrect gradients");
    }

    // div backward
    // z = a / b, loss = sum(z)
    // da = 1/b = [0.5, 1/3], db = -a/b^2 = [-1,-1]
    {
        Tensor a = Tensor::from_vector({4.f, 9.f}, {2}, true);
        Tensor b = Tensor::from_vector({2.f, 3.f}, {2}, true);
        Tensor z = div(a, b);
        Tensor loss = sum(z, std::nullopt, false);
        loss.backward();
        bool ok = grad_approx(a, {0.5f, 1.f/3.f}) && grad_approx(b, {-1.f, -1.f});
        ok ? pass("div backward") : fail("div backward", "incorrect gradients");
    }

    // exp backward
    // y = exp(x), loss = sum(y)
    // dx = exp(x) = [1, e]
    {
        Tensor x = Tensor::from_vector({0.f, 1.f}, {2}, true);
        Tensor y = exp(x);
        Tensor loss = sum(y, std::nullopt, false);
        loss.backward();
        float e = std::exp(1.f);
        bool ok = grad_approx(x, {1.f, e});
        ok ? pass("exp backward") : fail("exp backward", "incorrect gradients");
    }

    // log backward
    // y = log(x), loss = sum(y)
    // dx = 1/x = [1.0, 0.5]
    {
        Tensor x = Tensor::from_vector({1.f, 2.f}, {2}, true);
        Tensor y = log(x);
        Tensor loss = sum(y, std::nullopt, false);
        loss.backward();
        bool ok = grad_approx(x, {1.f, 0.5f});
        ok ? pass("log backward") : fail("log backward", "incorrect gradients");
    }

    // matmul backward
    // A = [[1,2],[3,4]], B = I, C = A @ B = A
    // loss = sum(C) = 10
    // dA = ones @ B^T = ones @ I = [[1,1],[1,1]]
    // dB = A^T @ ones = [[1,3],[2,4]] @ [[1,1],[1,1]] = [[4,4],[6,6]]
    {
        Tensor A = Tensor::from_vector({1.f,2.f,3.f,4.f}, {2,2}, true);
        Tensor B = Tensor::from_vector({1.f,0.f,0.f,1.f}, {2,2}, true);
        Tensor C = matmul(A, B);
        Tensor loss = sum(C, std::nullopt, false);
        loss.backward();
        bool ok = grad_approx(A, {1.f,1.f,1.f,1.f}) &&
                  grad_approx(B, {4.f,4.f,6.f,6.f});
        ok ? pass("matmul backward") : fail("matmul backward", "incorrect gradients");
    }

    // relu backward
    // x = [-2,-1,0,1,2], y = relu(x) = [0,0,0,1,2]
    // loss = sum(y) = 3
    // dx = [0,0,1,1,1]  (current impl: x=0 passes gradient through)
    {
        Tensor x = Tensor::from_vector({-2.f,-1.f,0.f,1.f,2.f}, {5}, true);
        Tensor y = relu(x);
        Tensor loss = sum(y, std::nullopt, false);
        loss.backward();
        bool ok = grad_approx(x, {0.f,0.f,0.f,1.f,1.f});
        ok ? pass("relu backward") : fail("relu backward", "incorrect gradients");
    }

    // sigmoid backward
    // x = [0], y = sigmoid(0) = 0.5
    // loss = sum(y) = 0.5
    // dx = 0.5 * 0.5 = 0.25
    {
        Tensor x = Tensor::from_vector({0.f}, {1}, true);
        Tensor y = sigmoid(x);
        Tensor loss = sum(y, std::nullopt, false);
        loss.backward();
        bool ok = grad_approx(x, {0.25f});
        ok ? pass("sigmoid backward") : fail("sigmoid backward", "incorrect gradients");
    }

    // chained ops: mean(x*x)
    // x = [1,2,3,4], z = x*x = [1,4,9,16], loss = mean(z) = 7.5
    // dz = [0.25, 0.25, 0.25, 0.25]
    // dx = 2 * x * dz = [0.5, 1.0, 1.5, 2.0]
    {
        Tensor x = Tensor::from_vector({1.f,2.f,3.f,4.f}, {4}, true);
        Tensor z = mul(x, x);
        Tensor loss = mean(z, std::nullopt, false);
        loss.backward();
        bool ok = grad_approx(x, {0.5f,1.f,1.5f,2.f});
        ok ? pass("chained: mean(x*x) backward") : fail("chained: mean(x*x) backward", "incorrect gradients");
    }

    // chained ops: sum(exp(log(x))) = sum(x)
    // x = [1,2,3], exp(log(x)) = x, loss = sum = 6
    // dx = [1,1,1]
    {
        Tensor x = Tensor::from_vector({1.f,2.f,3.f}, {3}, true);
        Tensor y = exp(log(x));
        Tensor loss = sum(y, std::nullopt, false);
        loss.backward();
        bool ok = grad_approx(x, {1.f,1.f,1.f});
        ok ? pass("chained: sum(exp(log(x))) backward") : fail("chained: sum(exp(log(x))) backward", "incorrect gradients");
    }

    std::cout << "\nResults: " << tests_passed << "/" << tests_run << " passed\n";
    return (tests_passed == tests_run) ? 0 : 1;
}
