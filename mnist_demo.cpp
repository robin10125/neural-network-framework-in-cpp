// mnist_demo.cpp
/**
* @brief Basic MNIST digit-classification demo using the framework in this repo.
* @details The demo reads the bundled IDX files from ./MNIST, converts a subset to CSV
* for the existing DataLoader, trains a small MLP, and reports held-out
* accuracy on test digits. You can find the MNIST dataset at https://www.kaggle.com/datasets/hojjatk/mnist-dataset?resource=download
* @author Robin
*
* @note Compile:
*   g++ -std=c++17 -O2 \
*       mnist_demo.cpp src/tensor.cpp src/parameter.cpp \
*       src/linear_layer.cpp src/relu_layer.cpp src/loss.cpp \
*       src/optimizer.cpp src/dataloader.cpp src/serialization.cpp \
*       src/trainer.cpp src/inference_mode.cpp \
*       -I src -o mnist_demo
*   ./mnist_demo
*/
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dataloader.h"
#include "inference_mode.h"
#include "linear_layer.h"
#include "loss.h"
#include "optimizer.h"
#include "parameter.h"
#include "relu_layer.h"
#include "tensor.h"
#include "trainer.h"

using namespace nn;

namespace {

/**
* @brief A struct to hold the MNIST dataset.
* @details Contains the images, labels, and dimensions of the dataset.
*/
struct MnistDataset {
    std::vector<std::vector<float>> images;
    std::vector<std::uint8_t> labels;
    int rows = 0;
    int cols = 0;
};

/**
* @brief Reads a big-endian unsigned 32-bit integer from a file.
* @param file The file to read from.
* @return The big-endian unsigned 32-bit integer.
*/
static std::uint32_t read_be_u32(std::ifstream& file) {
    unsigned char bytes[4] = {0, 0, 0, 0};
    file.read(reinterpret_cast<char*>(bytes), 4);
    if (!file) throw std::runtime_error("Failed to read IDX header");

    return (static_cast<std::uint32_t>(bytes[0]) << 24) |
           (static_cast<std::uint32_t>(bytes[1]) << 16) |
           (static_cast<std::uint32_t>(bytes[2]) << 8) |
           static_cast<std::uint32_t>(bytes[3]);
}

/**
* @brief Loads a subset of the MNIST dataset from IDX files.
* @param image_path The path to the image file.
* @param label_path The path to the label file.
* @param limit The number of samples to load.
* @return The loaded MNIST dataset.
*/
static MnistDataset load_mnist_subset(const std::string& image_path,
                                      const std::string& label_path,
                                      int limit) {
    // open the image and label files
    std::ifstream image_file(image_path, std::ios::binary);
    std::ifstream label_file(label_path, std::ios::binary);
    // check if the files were opened successfully
    if (!image_file) throw std::runtime_error("Cannot open image file: " + image_path);
    if (!label_file) throw std::runtime_error("Cannot open label file: " + label_path);

    // read the image file header, get magic number, number of images, rows, and columns
    const std::uint32_t image_magic = read_be_u32(image_file);
    const std::uint32_t image_count = read_be_u32(image_file);
    const std::uint32_t rows = read_be_u32(image_file);
    const std::uint32_t cols = read_be_u32(image_file);

    // read the label file header, get magic number, number of labels
    const std::uint32_t label_magic = read_be_u32(label_file);
    const std::uint32_t label_count = read_be_u32(label_file);

    // check if the magic numbers are correct
    if (image_magic != 2051) {
        throw std::runtime_error("Unexpected MNIST image magic number");
    }
    if (label_magic != 2049) {
        throw std::runtime_error("Unexpected MNIST label magic number");
    }
    // check if the number of images and labels match
    if (image_count != label_count) {
        throw std::runtime_error("MNIST image/label count mismatch");
    }

    // determine the number of images to load, limited by the user input
    const std::uint32_t count = std::min<std::uint32_t>(
        image_count, static_cast<std::uint32_t>(std::max(limit, 0)));
    const std::size_t pixels_per_image = static_cast<std::size_t>(rows * cols);

    // create a new dataset to store the loaded images and labels
    MnistDataset dataset;
    dataset.rows = static_cast<int>(rows);
    dataset.cols = static_cast<int>(cols);
    dataset.images.reserve(count);
    dataset.labels.reserve(count);
    
    // read the image and label bytes
    std::vector<unsigned char> raw_image(pixels_per_image);
    for (std::uint32_t i = 0; i < count; ++i) {
        
        // read the image bytes
        image_file.read(reinterpret_cast<char*>(raw_image.data()),
                        static_cast<std::streamsize>(pixels_per_image));
        if (!image_file) throw std::runtime_error("Failed to read MNIST image bytes"); // check if the image file was read successfully

        unsigned char label = 0;
        label_file.read(reinterpret_cast<char*>(&label), 1);
        if (!label_file) throw std::runtime_error("Failed to read MNIST label byte"); // check if the label file was read successfully

        std::vector<float> image;
        image.reserve(pixels_per_image);
        for (unsigned char px : raw_image) {
            image.push_back(static_cast<float>(px) / 255.0f); // normalize the pixel values to be between 0 and 1
        }

        dataset.images.push_back(std::move(image)); // move the image to the dataset
        dataset.labels.push_back(label); // move the label to the dataset
    }

    return dataset;
}

/**
* @brief Writes a subset of the MNIST dataset to a CSV file for the dataloader to use.
* @param path The path to the CSV file.
* @param dataset The MNIST dataset to write.
*/
static void write_dataset_csv(const std::string& path, const MnistDataset& dataset) {
    
    // open the CSV file
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write CSV dataset: " + path); 
    out << "label";
    const int pixel_count = dataset.rows * dataset.cols;
    for (int i = 0; i < pixel_count; ++i) {
        out << ",p" << i;
    }
    out << "\n";

    out << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < dataset.images.size(); ++i) {
        out << static_cast<int>(dataset.labels[i]);
        for (float px : dataset.images[i]) {
            out << "," << px;
        }
        out << "\n";
    }
}

/**
* @brief Extracts the input features from a batch of data.
* @param batch The batch of data to extract features from.
* @return The extracted input features.
*/
static Tensor extract_inputs(const Tensor& batch) {
    
    // get the number of samples and features
    const i64 n = batch.shape()[0];
    const i64 feature_count = batch.shape()[1] - 1;
    const float* bp = batch.data();

    // create a vector to store the input features
    std::vector<float> x;
    x.reserve(static_cast<std::size_t>(n * feature_count));
    for (i64 i = 0; i < n; ++i) {
        for (i64 j = 0; j < feature_count; ++j) {
            x.push_back(bp[i * (feature_count + 1) + 1 + j]);
        }
    }

    // create a tensor from the input features
    return Tensor::from_vector(std::move(x), {n, feature_count}, false);
}

/**
* @brief Extracts the target labels from a batch of data.
* @param batch The batch of data to extract labels from.
* @return The extracted target labels.
*/
static Tensor extract_targets(const Tensor& batch) {
    
    //get the number of samples and stride
    const i64 n = batch.shape()[0];
    const i64 stride = batch.shape()[1];
    const float* bp = batch.data();

    // create a vector to store the target labels
    std::vector<float> y;
    y.reserve(static_cast<std::size_t>(n));
    for (i64 i = 0; i < n; ++i) {
        y.push_back(bp[i * stride]);
    }

    // create a tensor from the target labels
    return Tensor::from_vector(std::move(y), {n}, false);
}

/**
* @brief Finds the index of the maximum value in a row.
* @param row The row to find the maximum value in.
* @param classes The number of classes.
* @return The index of the maximum value.
*/
static int argmax_row(const float* row, int classes) {
    
    int best = 0;
    for (int c = 1; c < classes; ++c) {
        if (row[c] > row[best]) best = c;
    }
    return best;
}

/**
* @brief Calculates the softmax confidence of a prediction.
* @param row The row to calculate the softmax confidence for.
* @param classes The number of classes.
* @param pred The predicted class.
* @return The softmax confidence of the prediction.
*/
static float softmax_confidence(const float* row, int classes, int pred) {
    float row_max = row[0];
    for (int c = 1; c < classes; ++c) row_max = std::max(row_max, row[c]);

    float sum_exp = 0.0f;
    for (int c = 0; c < classes; ++c) sum_exp += std::exp(row[c] - row_max);
    return std::exp(row[pred] - row_max) / sum_exp;
}

} // namespace

/**
* @brief Main function to demonstrate the MNIST digit-classification demo.
* @return 0 if the demo was successful, 1 otherwise.
*/
int main() {
    try {
        const std::string train_images = "MNIST/train-images.idx3-ubyte";
        const std::string train_labels = "MNIST/train-labels.idx1-ubyte";
        const std::string test_images = "MNIST/t10k-images.idx3-ubyte";
        const std::string test_labels = "MNIST/t10k-labels.idx1-ubyte";

        const int train_limit = 4000;
        const int test_limit = 1000;
        const std::string train_csv = "/tmp/mnist_train_subset.csv";
        const std::string test_csv = "/tmp/mnist_test_subset.csv";

        std::cout << "MNIST Classification Demo\n";
        std::cout << "Loading bundled MNIST IDX files from ./MNIST\n";

        const MnistDataset train_data = load_mnist_subset(train_images, train_labels, train_limit);
        const MnistDataset test_data = load_mnist_subset(test_images, test_labels, test_limit);
        write_dataset_csv(train_csv, train_data);
        write_dataset_csv(test_csv, test_data);

        std::cout << "Training subset: " << train_data.images.size() << " images\n";
        std::cout << "Test subset:     " << test_data.images.size() << " images\n";
        std::cout << "Image size:      " << train_data.rows << "x" << train_data.cols << "\n\n";

        //define model
        LinearLayer fc1(784, 128);
        ReLULayer relu1;
        LinearLayer fc2(128, 64);
        ReLULayer relu2;
        LinearLayer fc3(64, 10);
        CrossEntropyLoss loss;
        Optimizer adam(0.003f, 0.9f, 0.999f);

        // store parameters
        std::vector<Parameter*> params;
        for (Parameter* p : fc1.parameters()) params.push_back(p);
        for (Parameter* p : fc2.parameters()) params.push_back(p);
        for (Parameter* p : fc3.parameters()) params.push_back(p);

        // construct forward and backward passes
        Tensor last_logits;
        auto fwd = [&](const Tensor& batch) -> Tensor {
            Tensor x = extract_inputs(batch);
            last_logits = fc3.forward(relu2.forward(fc2.forward(relu1.forward(fc1.forward(x)))));
            return last_logits;
        };

        auto bwd = [&](const Tensor& grad) {
            last_logits.backward(grad);
        };
        
        //set up trainer
        const int epochs_per_block = 1;
        const int num_epochs = 6;
        Trainer trainer(fwd, bwd, params, adam, loss, epochs_per_block, extract_targets);

        // load test data for preview
        DataLoader preview_loader(test_csv, 8, false);
        preview_loader.load_data();

        std::cout << "Sample Predictions Before Training\n";
        std::cout << std::string(34, '-') << "\n";
        std::cout << std::setw(8) << "Index"
                  << std::setw(8) << "True"
                  << std::setw(8) << "Pred"
                  << std::setw(10) << "Conf." << "\n";
        std::cout << std::string(34, '-') << "\n";

        /***********************************
        *test the model before training
        ***********************************/
        {
            InferenceMode guard;
            Tensor batch = preview_loader.get_next_batch();
            Tensor x = extract_inputs(batch);
            Tensor logits = fc3.forward(relu2.forward(fc2.forward(relu1.forward(fc1.forward(x)))));
            const float* lp = logits.data();
            const float* bp = batch.data();
            const int batch_size = static_cast<int>(batch.shape()[0]);
            for (int i = 0; i < batch_size; ++i) {
                const float* row = lp + i * 10;
                const int pred = argmax_row(row, 10);
                const int truth = static_cast<int>(bp[i * 785]);
                const float confidence = softmax_confidence(row, 10, pred);

                std::cout << std::setw(8) << i
                          << std::setw(8) << truth
                          << std::setw(8) << pred
                          << std::setw(10) << std::fixed << std::setprecision(4)
                          << confidence << "\n";
            }
        }
        std::cout << std::string(34, '-') << "\n\n";

        /***********************************
        *train the model
        ***********************************/
        std::cout << "Training: " << num_epochs << " epochs, batch size 64, Adam lr=0.003\n";
        std::cout << std::string(42, '-') << "\n";
        std::cout << std::setw(8) << "Epoch"
                  << std::setw(18) << "Train Loss (CE)" << "\n";
        std::cout << std::string(42, '-') << "\n";

        for (int epoch = 0; epoch < num_epochs; ++epoch) {
            DataLoader loader(train_csv, 64, true);
            loader.set_seed(1234 + epoch);
            trainer.train(loader);

            std::cout << std::setw(8) << (epoch + 1)
                      << std::setw(18) << std::fixed << std::setprecision(4)
                      << trainer.get_metric("train_loss") << "\n";
        }
        std::cout << std::string(42, '-') << "\n\n";

        /***********************************
        *test the model after training
        ***********************************/
        DataLoader eval_loader(test_csv, 128, false);
        eval_loader.load_data();

        int total = 0;
        int correct = 0;
        float avg_confidence = 0.0f;

        std::cout << "Sample Predictions\n";
        std::cout << std::string(34, '-') << "\n";
        std::cout << std::setw(8) << "Index"
                  << std::setw(8) << "True"
                  << std::setw(8) << "Pred"
                  << std::setw(10) << "Conf." << "\n";
        std::cout << std::string(34, '-') << "\n";

        {
            InferenceMode guard;
            while (!eval_loader.epoch_done()) {
                Tensor batch = eval_loader.get_next_batch();
                Tensor x = extract_inputs(batch);
                Tensor logits = fc3.forward(relu2.forward(fc2.forward(relu1.forward(fc1.forward(x)))));
                const float* lp = logits.data();
                const float* bp = batch.data();
                const int batch_size = static_cast<int>(batch.shape()[0]);

                for (int i = 0; i < batch_size; ++i) {
                    const float* row = lp + i * 10;
                    const int pred = argmax_row(row, 10);
                    const int truth = static_cast<int>(bp[i * 785]);
                    const float confidence = softmax_confidence(row, 10, pred);

                    correct += (pred == truth) ? 1 : 0;
                    avg_confidence += confidence;

                    if (total < 12) {
                        std::cout << std::setw(8) << total
                                  << std::setw(8) << truth
                                  << std::setw(8) << pred
                                  << std::setw(10) << std::fixed << std::setprecision(4)
                                  << confidence << "\n";
                    }
                    ++total;
                }
            }
        }

        const float accuracy = (total > 0)
            ? static_cast<float>(correct) / static_cast<float>(total)
            : 0.0f;
        avg_confidence = (total > 0) ? (avg_confidence / static_cast<float>(total)) : 0.0f;

        std::cout << std::string(34, '-') << "\n";
        std::cout << "Test accuracy:   " << std::fixed << std::setprecision(4) << accuracy << "\n";
        std::cout << "Avg confidence:  " << avg_confidence << "\n";
        std::cout << "GradMode after inference: "
                  << (GradMode::enabled() ? "enabled" : "disabled") << "\n";

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "MNIST demo failed: " << e.what() << "\n";
        return 1;
    }
}
