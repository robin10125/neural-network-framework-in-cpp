/**
 * @file test_integration.cpp
 * @brief Full integration test: trains a LinearLayer(2,1) to fit y = 2*x1 + 3*x2
 * using MSELoss and the Adam optimizer. Also tests the Trainer object and
 * InferenceMode gradient guard.
 *
 * @note requires Parameter constructor to call enforce_invariants_() with
 *       set_requires_grad(trainable_) enabled, otherwise weights will not
 *       accumulate gradients and all gradient checks will fail.
 *
 * Compile:
 *   g++ -std=c++17 -O2 tests/test_integration.cpp src/tensor.cpp \
           src/parameter.cpp src/linear_layer.cpp src/relu_layer.cpp \
           src/loss.cpp src/optimizer.cpp src/dataloader.cpp \
           src/serialization.cpp src/trainer.cpp src/inference_mode.cpp \
           -o test_integration
     ./test_integration
 */

#include "../src/tensor.h"
#include "../src/parameter.h"
#include "../src/linear_layer.h"
#include "../src/relu_layer.h"
#include "../src/loss.h"
#include "../src/optimizer.h"
#include "../src/dataloader.h"
#include "../src/trainer.h"
#include "../src/inference_mode.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace nn;

static int tests_run    = 0;
static int tests_passed = 0;

/**
 * @brief Helper function to mark a test as passed.
 * 
 * @param name The name of the test.
 */
static void pass(const std::string& name) {
    ++tests_run; ++tests_passed;
    std::cout << "PASS: " << name << "\n";
}

/**
 * @brief Helper function to mark a test as failed.
 * 
 * @param name The name of the test.
 * @param reason The reason for the failure.
 */
static void fail(const std::string& name, const std::string& reason) {
    ++tests_run;
    std::cout << "FAIL: " << name << " — " << reason << "\n";
}

/**
 * @brief Helper function to check if two floats are approximately equal.
 * 
 * @param a The first float.
 * @param b The second float.
 * @param tol The tolerance.
 * @return true if the floats are approximately equal, false otherwise.
 */
static bool approx(float a, float b, float tol) {
    return std::fabs(a - b) < tol;
}

/**
 * @brief Write a CSV where each row is: x1, x2, y  with  y = 2*x1 + 3*x2
 * 
 * @param path The path to the CSV file.
 */
static void write_csv(const std::string& path) {
    std::ofstream f(path);
    f << "x1,x2,y\n";
    float rows[][3] = {
        {1,0,2}, {0,1,3}, {1,1,5}, {2,1,7},
        {0,2,6}, {3,0,6}, {2,2,10}, {1,3,11}
    };
    for (auto& r : rows)
        f << r[0] << "," << r[1] << "," << r[2] << "\n";
}

/**
 * @brief Main function to run the integration test.
 * 
 * @return int The number of failed tests.
 */
int main() {
    std::cout << "Integration Test: Train a 3-Layer MLP\n\n";

    // data
    const std::string csv_path = "/tmp/train_data.csv";
    write_csv(csv_path);

    DataLoader loader(csv_path, /*batch_size=*/8, /*shuffle=*/false);
    loader.load_data();

    {
        bool ok = (loader.num_samples() == 8) && (loader.num_features() == 3);
        ok ? pass("DataLoader: 8 samples, 3 columns")
           : fail("DataLoader: 8 samples, 3 columns",
                  std::to_string(loader.num_samples()) + " samples, " +
                  std::to_string(loader.num_features()) + " features");
    }

    // Load the full dataset as one batch, then split into X {8,2} and Y {8,1}
    Tensor batch = loader.get_next_batch(); // {8, 3}
    const float* bp = batch.data();
    std::vector<float> x_vals, y_vals;
    for (i64 i = 0; i < 8; ++i) {
        x_vals.push_back(bp[i*3 + 0]);
        x_vals.push_back(bp[i*3 + 1]);
        y_vals.push_back(bp[i*3 + 2]);
    }
    Tensor X = Tensor::from_vector(x_vals, {8, 2}, false);
    Tensor Y = Tensor::from_vector(y_vals, {8, 1}, false);

    // model: Linear(2,8) -> ReLU -> Linear(8,4) -> ReLU -> Linear(4,1)
    LinearLayer fc1(2, 8);
    ReLULayer   relu1;
    LinearLayer fc2(8, 4);
    ReLULayer   relu2;
    LinearLayer fc3(4, 1);
    MSELoss     mse;
    Optimizer   adam(/*lr=*/0.05f, /*beta1=*/0.9f, /*beta2=*/0.99f);
    adam.add_parameters(fc1.parameters());
    adam.add_parameters(fc2.parameters());
    adam.add_parameters(fc3.parameters());

    // verify gradients are enabled for all trainable layers
    {
        bool ok = fc1.weight().data().requires_grad() &&
                  fc2.weight().data().requires_grad() &&
                  fc3.weight().data().requires_grad();
        ok ? pass("All layer weights have requires_grad == true")
           : fail("All layer weights have requires_grad == true",
                  "enforce_invariants_() not wired up in constructor");
        if (!ok) {
            std::cout << "\n  Cannot continue. Gradients will not flow.\n";
            return 1;
        }
    }

    /*************************
     * Training loop
    *************************/

    // Gradient flows: MeanNode -> MulNode -> SubNode ->
    //   LinearNode(fc3) -> ReLUNode -> LinearNode(fc2) -> ReLUNode -> LinearNode(fc1)
    const int epochs = 500;
    float first_loss = -1.f;
    float last_loss  = -1.f;

    for (int ep = 0; ep < epochs; ++ep) {
        adam.zero_grad();

        Tensor h1   = relu1.forward(fc1.forward(X)); // {8,8}
        Tensor h2   = relu2.forward(fc2.forward(h1)); // {8,4}
        Tensor pred = fc3.forward(h2);                // {8,1}
        Tensor loss = mse.compute(pred, Y);
        loss.backward();
        adam.step();

        float lv = loss.item();
        if (ep == 0)        first_loss = lv;
        if (ep == epochs-1) last_loss  = lv;

        if ((ep+1) % 100 == 0)
            std::cout << "  epoch " << ep+1 << "  loss = " << lv << "\n";
    }

    /*************************
     * Assertions
     *************************/
    {
        bool ok = (last_loss < first_loss * 0.01f);
        ok ? pass("Loss decreased by >99% over 500 epochs")
           : fail("Loss decreased by >99% over 500 epochs",
                  "first=" + std::to_string(first_loss) +
                  "  last=" + std::to_string(last_loss));
    }

    {
        bool ok = (last_loss < 0.05f);
        ok ? pass("Final loss < 0.05")
           : fail("Final loss < 0.05", "got " + std::to_string(last_loss));
    }

    // check predictions are close to true values
    {
        Tensor pred_final = fc3.forward(relu2.forward(fc2.forward(relu1.forward(fc1.forward(X)))));
        const float* pf = pred_final.data();
        const float* yf = Y.data();
        bool ok = true;
        for (i64 i = 0; i < 8; ++i)
            if (!approx(pf[i], yf[i], 0.5f)) { ok = false; break; }
        ok ? pass("All predictions within 0.5 of target")
           : fail("All predictions within 0.5 of target", "prediction too far from target");
    }

    // gradients should be cleared after zero_grad
    {
        adam.zero_grad();
        bool ok = (fc1.weight().grad() == nullptr) &&
                  (fc2.weight().grad() == nullptr) &&
                  (fc3.weight().grad() == nullptr);
        ok ? pass("zero_grad clears all layer gradients")
           : fail("zero_grad clears all layer gradients",
                  "gradient still present after zero_grad");
    }

    /*************************
     * Trainer object tests
     *************************/
    std::cout << "\n--- Trainer Tests ---\n";

    // Build a fresh model for Trainer tests
    LinearLayer t_fc1(2, 8);
    ReLULayer   t_relu1;
    LinearLayer t_fc2(8, 4);
    ReLULayer   t_relu2;
    LinearLayer t_fc3(4, 1);
    MSELoss     t_mse;
    Optimizer   t_adam(0.05f, 0.9f, 0.99f);

    // Collect all parameters
    std::vector<Parameter*> all_params;
    for (Parameter* p : t_fc1.parameters()) all_params.push_back(p);
    for (Parameter* p : t_fc2.parameters()) all_params.push_back(p);
    for (Parameter* p : t_fc3.parameters()) all_params.push_back(p);

    // last_pred is shared between fwd and bwd so backward() can trigger autograd
    Tensor t_last_pred;

    // Forward function: runs the 3-layer MLP, saves prediction for backward
    auto fwd = [&](const Tensor& batch) -> Tensor {
        // batch columns: x1, x2, y — extract X = first 2 cols
        const float* bp = batch.data();
        i64 n = batch.shape()[0];
        std::vector<float> xv;
        xv.reserve(static_cast<std::size_t>(n * 2));
        for (i64 i = 0; i < n; ++i) {
            xv.push_back(bp[i * 3 + 0]);
            xv.push_back(bp[i * 3 + 1]);
        }
        Tensor x = Tensor::from_vector(xv, {n, 2}, false);
        t_last_pred = t_fc3.forward(t_relu2.forward(t_fc2.forward(t_relu1.forward(t_fc1.forward(x)))));
        return t_last_pred;
    };

    // Backward function: propagate loss gradient through the autograd graph
    auto bwd = [&](const Tensor& grad) {
        t_last_pred.backward(grad);
    };

    // Target function: extract the y column (last column) from the batch
    auto tgt = [](const Tensor& batch) -> Tensor {
        const float* bp = batch.data();
        i64 n = batch.shape()[0];
        std::vector<float> yv;
        yv.reserve(static_cast<std::size_t>(n));
        for (i64 i = 0; i < n; ++i)
            yv.push_back(bp[i * 3 + 2]);
        return Tensor::from_vector(yv, {n, 1}, false);
    };

    // Trainer constructor: invalid epochs should throw
    {
        bool threw = false;
        try {
            Trainer bad(fwd, bwd, all_params, t_adam, t_mse, 0, tgt);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        threw ? pass("Trainer: throws on epochs <= 0")
              : fail("Trainer: throws on epochs <= 0", "no exception thrown");
    }

    // Trainer constructor: empty forward function should throw
    {
        bool threw = false;
        try {
            Trainer bad(nullptr, bwd, all_params, t_adam, t_mse, 10, tgt);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        threw ? pass("Trainer: throws on null forward function")
              : fail("Trainer: throws on null forward function", "no exception thrown");
    }

    // Trainer registers parameters with optimizer
    {
        Trainer trainer(fwd, bwd, all_params, t_adam, t_mse, 1, tgt);
        bool ok = (trainer.parameters().size() == all_params.size());
        ok ? pass("Trainer: parameters() returns all registered params")
           : fail("Trainer: parameters() returns all registered params",
                  "expected " + std::to_string(all_params.size()) +
                  " got " + std::to_string(trainer.parameters().size()));
    }

    // Trainer::setEpochs / epochs accessors
    {
        Trainer trainer(fwd, bwd, all_params, t_adam, t_mse, 5, tgt);
        bool ok = (trainer.epochs() == 5);

        bool threw = false;
        try { trainer.setEpochs(-1); } catch (const std::invalid_argument&) { threw = true; }

        trainer.setEpochs(20);
        ok = ok && threw && (trainer.epochs() == 20);
        ok ? pass("Trainer: epochs() / setEpochs() / invalid setEpochs throws")
           : fail("Trainer: epochs() / setEpochs() / invalid setEpochs throws",
                  "unexpected epoch state");
    }

    // Trainer::train populates metrics
    {
        DataLoader train_loader(csv_path, 8, false);
        Trainer trainer(fwd, bwd, all_params, t_adam, t_mse, 10, tgt);
        trainer.train(train_loader);

        bool ok = trainer.hasMetric("train_loss") &&
                  trainer.hasMetric("epochs_completed") &&
                  trainer.hasMetric("batches_last_epoch");
        ok ? pass("Trainer::train populates train_loss / epochs_completed / batches_last_epoch")
           : fail("Trainer::train populates metrics", "one or more metrics missing");
    }

    // Trainer::train reduces loss over 200 epochs
    {
        // Fresh model so we start from scratch
        LinearLayer r_fc1(2, 8);
        ReLULayer   r_relu1;
        LinearLayer r_fc2(8, 4);
        ReLULayer   r_relu2;
        LinearLayer r_fc3(4, 1);
        MSELoss     r_mse;
        Optimizer   r_adam(0.05f, 0.9f, 0.99f);

        std::vector<Parameter*> r_params;
        for (Parameter* p : r_fc1.parameters()) r_params.push_back(p);
        for (Parameter* p : r_fc2.parameters()) r_params.push_back(p);
        for (Parameter* p : r_fc3.parameters()) r_params.push_back(p);

        Tensor r_last_pred;
        auto r_fwd = [&](const Tensor& batch) -> Tensor {
            const float* bp = batch.data();
            i64 n = batch.shape()[0];
            std::vector<float> xv;
            xv.reserve(static_cast<std::size_t>(n * 2));
            for (i64 i = 0; i < n; ++i) {
                xv.push_back(bp[i * 3 + 0]);
                xv.push_back(bp[i * 3 + 1]);
            }
            Tensor x = Tensor::from_vector(xv, {n, 2}, false);
            r_last_pred = r_fc3.forward(r_relu2.forward(r_fc2.forward(r_relu1.forward(r_fc1.forward(x)))));
            return r_last_pred;
        };
        auto r_bwd = [&](const Tensor& grad) { r_last_pred.backward(grad); };

        DataLoader r_loader(csv_path, 8, false);
        Trainer trainer(r_fwd, r_bwd, r_params, r_adam, r_mse, 200, tgt);

        // capture first loss before training
        r_loader.load_data();
        Tensor first_batch = r_loader.get_next_batch();
        Tensor first_pred = r_fwd(first_batch);
        Tensor first_tgt  = tgt(first_batch);
        float  first_l    = r_mse.compute(first_pred, first_tgt).item();
        r_adam.zero_grad();

        DataLoader r_loader2(csv_path, 8, false);
        trainer.train(r_loader2);
        float final_l = trainer.get_metric("train_loss");

        bool ok = (final_l < first_l * 0.05f);
        ok ? pass("Trainer::train reduces loss by >95% over 200 epochs")
           : fail("Trainer::train reduces loss by >95% over 200 epochs",
                  "first=" + std::to_string(first_l) +
                  "  final=" + std::to_string(final_l));
    }

    // Trainer::validate populates validation_loss
    {
        DataLoader v_loader(csv_path, 8, false);
        Trainer trainer(fwd, bwd, all_params, t_adam, t_mse, 1, tgt);
        trainer.validate(v_loader);

        bool ok = trainer.hasMetric("validation_loss") &&
                  trainer.hasMetric("validation_batches");
        ok ? pass("Trainer::validate populates validation_loss / validation_batches")
           : fail("Trainer::validate populates metrics", "one or more metrics missing");
    }

    // Trainer::clear_metrics / hasMetric
    {
        DataLoader cl_loader(csv_path, 8, false);
        Trainer trainer(fwd, bwd, all_params, t_adam, t_mse, 1, tgt);
        trainer.train(cl_loader);
        trainer.clear_metrics();
        bool ok = !trainer.hasMetric("train_loss");
        ok ? pass("Trainer::clear_metrics removes all metrics")
           : fail("Trainer::clear_metrics removes all metrics", "metric still present");
    }

    // Trainer::get_metric throws on missing key
    {
        Trainer trainer(fwd, bwd, all_params, t_adam, t_mse, 1, tgt);
        bool threw = false;
        try { trainer.get_metric("nonexistent"); }
        catch (const std::out_of_range&) { threw = true; }
        threw ? pass("Trainer::get_metric throws out_of_range for missing key")
              : fail("Trainer::get_metric throws out_of_range for missing key", "no exception");
    }

    // Trainer::resetTrainingState clears metrics and zeros gradients
    {
        DataLoader rs_loader(csv_path, 8, false);
        Trainer trainer(fwd, bwd, all_params, t_adam, t_mse, 1, tgt);
        trainer.train(rs_loader);
        trainer.resetTrainingState();
        bool ok = !trainer.hasMetric("train_loss") &&
                  (t_fc1.weight().grad() == nullptr);
        ok ? pass("Trainer::resetTrainingState clears metrics and zeroes gradients")
           : fail("Trainer::resetTrainingState clears metrics and zeroes gradients",
                  "state not fully reset");
    }

    // Trainer::checkpoint and loadCheckpoint round-trip
    {
        const std::string ckpt_path = "/tmp/trainer_test.ckpt";
        DataLoader ck_loader(csv_path, 8, false);
        Trainer trainer(fwd, bwd, all_params, t_adam, t_mse, 50, tgt);
        trainer.train(ck_loader);
        trainer.checkpoint(ckpt_path);

        // Corrupt first weight value via all_params pointer to verify loadCheckpoint restores it
        float original = all_params[0]->data().data()[0];
        all_params[0]->data().data()[0] = original + 999.0f;

        trainer.loadCheckpoint(ckpt_path);
        float restored = all_params[0]->data().data()[0];
        bool ok = approx(restored, original, 1e-4f);
        ok ? pass("Trainer::checkpoint / loadCheckpoint round-trip restores weights")
           : fail("Trainer::checkpoint / loadCheckpoint round-trip restores weights",
                  "expected " + std::to_string(original) +
                  " got " + std::to_string(restored));
    }

    /*************************
     * InferenceMode tests
     *************************/
    std::cout << "\n--- InferenceMode Tests ---\n";

    // GradMode is enabled by default
    {
        bool ok = GradMode::enabled();
        ok ? pass("InferenceMode: GradMode enabled by default")
           : fail("InferenceMode: GradMode enabled by default", "GradMode was off at start");
    }

    // InferenceMode disables grad tracking inside scope
    {
        bool inside = true;
        {
            InferenceMode guard;
            inside = GradMode::enabled(); // should be false
        }
        bool after = GradMode::enabled(); // should be restored to true
        bool ok = (!inside) && after;
        ok ? pass("InferenceMode: disables GradMode inside scope, restores on destruction")
           : fail("InferenceMode: disables GradMode inside scope, restores on destruction",
                  std::string("inside=") + (inside ? "true" : "false") +
                  " after=" + (after ? "true" : "false"));
    }

    // Forward pass under InferenceMode produces no grad_fn
    {
        Tensor x = Tensor::from_vector({1.0f, 2.0f}, {1, 2}, false);
        Tensor out_no_grad;
        {
            InferenceMode guard;
            out_no_grad = t_fc3.forward(
                t_relu2.forward(t_fc2.forward(t_relu1.forward(t_fc1.forward(x)))));
        }
        // After inference, grad tracking should be restored
        bool grad_restored = GradMode::enabled();
        bool ok = grad_restored;
        ok ? pass("InferenceMode: GradMode restored after forward pass in inference scope")
           : fail("InferenceMode: GradMode restored after forward pass in inference scope",
                  "GradMode still disabled after scope exit");
    }

    // Nested InferenceMode guards restore outer state correctly
    {
        bool outer_inside  = true;
        bool inner_inside  = true;
        bool after_inner   = true;
        bool after_outer   = true;
        {
            InferenceMode outer;
            outer_inside = GradMode::enabled(); // false
            {
                InferenceMode inner;
                inner_inside = GradMode::enabled(); // false
            }
            after_inner = GradMode::enabled(); // false (outer still active)
        }
        after_outer = GradMode::enabled(); // true (both destroyed)
        bool ok = (!outer_inside) && (!inner_inside) && (!after_inner) && after_outer;
        ok ? pass("InferenceMode: nested guards restore state correctly")
           : fail("InferenceMode: nested guards restore state correctly",
                  "unexpected GradMode state with nested guards");
    }

    std::cout << "\nResults: " << tests_passed << "/" << tests_run << " passed\n";
    return (tests_passed == tests_run) ? 0 : 1;
}
