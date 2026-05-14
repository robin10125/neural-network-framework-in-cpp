// dataloader.cpp
#include "dataloader.h"
#include "tensor.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

namespace nn {

/********************************************************************************
* Construction
*********************************************************************************/

DataLoader::DataLoader(const std::string& dataset_path,
                       int                batch_size,
                       bool               shuffle)
    : dataset_path_(dataset_path),
      batch_size_(batch_size),
      shuffle_(shuffle) {
    if (batch_size_ <= 0) {
        throw std::invalid_argument(
            "DataLoader: batch_size must be > 0, got " +
            std::to_string(batch_size_));
    }
}

/********************************************************************************
* load_data — dispatch on file extension
*********************************************************************************/

void DataLoader::load_data() {
    samples_.clear();
    indices_.clear();
    current_index_ = 0;
    data_loaded_   = false;
    num_features_  = 0;

    const auto ext_pos = dataset_path_.rfind('.');
    if (ext_pos == std::string::npos) {
        throw std::runtime_error(
            "DataLoader::load_data: cannot determine format — no extension: " +
            dataset_path_);
    }

    std::string ext = dataset_path_.substr(ext_pos);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

    if (ext == ".csv") {
        load_csv();
    } else if (ext == ".bin") {
        load_binary();
    } else {
        throw std::runtime_error(
            "DataLoader::load_data: unsupported format '" + ext +
            "'. Supported: .csv, .bin");
    }

    if (samples_.empty()) {
        throw std::runtime_error(
            "DataLoader::load_data: dataset is empty: " + dataset_path_);
    }

    num_features_ = static_cast<i64>(samples_[0].size());
    init_indices();
    data_loaded_ = true;
}

/********************************************************************************
* CSV loader
*********************************************************************************/

void DataLoader::load_csv() {
    std::ifstream file(dataset_path_);
    if (!file.is_open()) {
        throw std::runtime_error(
            "DataLoader: failed to open: " + dataset_path_);
    }

    std::string    line;
    std::size_t    expected_cols = 0;
    std::size_t    line_num      = 0;

    while (std::getline(file, line)) {
        ++line_num;

        // Skip blank lines and comments
        if (line.empty() || line[0] == '#') continue;

        std::stringstream  ss(line);
        std::string        token;
        std::vector<float> row;
        bool               skip = false;

        while (std::getline(ss, token, ',')) {
            // Trim ASCII whitespace
            const auto first = token.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) continue;
            token = token.substr(first, token.find_last_not_of(" \t\r\n") - first + 1);

            try {
                row.push_back(std::stof(token));
            } catch (...) {
                if (row.empty()) {
                    // Non-numeric first token → header row; skip silently
                    skip = true;
                    break;
                }
                throw std::runtime_error(
                    "DataLoader: parse error at line " +
                    std::to_string(line_num) +
                    ", token '" + token + "'");
            }
        }

        if (skip || row.empty()) continue;

        if (expected_cols == 0) {
            expected_cols = row.size();
        } else if (row.size() != expected_cols) {
            throw std::runtime_error(
                "DataLoader: inconsistent column count at line " +
                std::to_string(line_num) + ": expected " +
                std::to_string(expected_cols) + ", got " +
                std::to_string(row.size()));
        }

        samples_.push_back(std::move(row));
    }
}

/********************************************************************************
* Binary loader
* Format: [uint64 N][uint64 F][float32 × N × F]  (all little-endian)
*********************************************************************************/

void DataLoader::load_binary() {
    std::ifstream file(dataset_path_, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error(
            "DataLoader: failed to open: " + dataset_path_);
    }

    std::uint64_t N = 0, F = 0;
    file.read(reinterpret_cast<char*>(&N), sizeof(N));
    file.read(reinterpret_cast<char*>(&F), sizeof(F));

    if (file.fail()) {
        throw std::runtime_error(
            "DataLoader: failed to read binary header: " + dataset_path_);
    }

    const std::size_t total = static_cast<std::size_t>(N * F);
    std::vector<float> flat(total);
    file.read(reinterpret_cast<char*>(flat.data()),
              static_cast<std::streamsize>(total * sizeof(float)));

    if (file.fail()) {
        throw std::runtime_error(
            "DataLoader: failed to read binary data: " + dataset_path_);
    }

    samples_.reserve(static_cast<std::size_t>(N));
    for (std::size_t n = 0; n < static_cast<std::size_t>(N); ++n) {
        samples_.emplace_back(flat.begin() + static_cast<std::ptrdiff_t>(n * F),
                              flat.begin() + static_cast<std::ptrdiff_t>((n + 1) * F));
    }
}

/********************************************************************************
* Index helpers
*********************************************************************************/

void DataLoader::init_indices() {
    indices_.resize(samples_.size());
    std::iota(indices_.begin(), indices_.end(), std::size_t{0});
    if (shuffle_) shuffle_data();
}

void DataLoader::shuffle_data() {
    std::shuffle(indices_.begin(), indices_.end(), rng_);
}

void DataLoader::set_seed(int seed) {
    rng_.seed(static_cast<std::mt19937::result_type>(seed));
}

/********************************************************************************
* get_next_batch — returns nn::Tensor of shape {B, F}
*********************************************************************************/

Tensor DataLoader::get_next_batch() {
    if (!data_loaded_) {
        throw std::runtime_error(
            "DataLoader::get_next_batch: call load_data() before iterating");
    }
    if (epoch_done()) {
        throw std::out_of_range(
            "DataLoader::get_next_batch: epoch exhausted — call reset()");
    }

    const std::size_t total = samples_.size();
    const std::size_t start = static_cast<std::size_t>(current_index_);
    const std::size_t end   = std::min(start + static_cast<std::size_t>(batch_size_), total);
    const std::size_t B     = end - start;
    const std::size_t F     = static_cast<std::size_t>(num_features_);

    // Flatten batch row-major into a single vector then hand to Tensor::from_vector
    std::vector<float> flat;
    flat.reserve(B * F);
    for (std::size_t i = start; i < end; ++i) {
        const auto& row = samples_[indices_[i]];
        flat.insert(flat.end(), row.begin(), row.end());
    }

    current_index_ = static_cast<int>(end);

    // Tensor::from_vector copies the data; requires_grad = false for raw data
    return Tensor::from_vector(std::move(flat),
                               {static_cast<i64>(B), static_cast<i64>(F)},
                               /*requires_grad=*/false);
}

/********************************************************************************
* epoch_done / reset
*********************************************************************************/

bool DataLoader::epoch_done() const {
    return static_cast<std::size_t>(current_index_) >= samples_.size();
}

void DataLoader::reset() {
    current_index_ = 0;
    if (shuffle_) shuffle_data();
}

} // namespace nn