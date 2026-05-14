// dataloader.h
#pragma once

#include "tensor.h"

#include <random>
#include <string>
#include <vector>

namespace nn {

/**
 * @class DataLoader
 * @brief Loads datasets from disk, batches samples, and optionally shuffles
 *        them between epochs to eliminate ordering bias during training.
 *
 * Supported file formats:
 *   .csv  — comma-separated floats, one sample per line. A single non-numeric
 *            header line and lines beginning with '#' are skipped automatically.
 *   .bin  — raw binary: [uint64 N][uint64 F][float32 × N × F] little-endian.
 *
 * Typical training loop:
 * @code
 *   nn::DataLoader loader("data/train.csv", 32, true);
 *   loader.set_seed(42);
 *   loader.load_data();
 *
 *   for (int epoch = 0; epoch < num_epochs; ++epoch) {
 *       while (!loader.epoch_done()) {
 *           nn::Tensor batch = loader.get_next_batch(); // shape {B, F}
 *           // ... forward / backward / step ...
 *       }
 *       loader.reset(); // re-shuffle and restart
 *   }
 * @endcode
 */
class DataLoader {
public:
    // ── Construction ──────────────────────────────────────────────────────────

    /**
     * @brief Construct a DataLoader.
     * @param dataset_path  Path to the dataset file.
     * @param batch_size    Samples per mini-batch (must be > 0).
     * @param shuffle       Randomise sample order at each epoch start.
     * @throws std::invalid_argument if batch_size ≤ 0.
     */
    DataLoader(const std::string& dataset_path,
               int                batch_size,
               bool               shuffle = true);

    // ── Loading ───────────────────────────────────────────────────────────────

    /**
     * @brief Parse the dataset file and load all samples into memory.
     *
     * Must be called before get_next_batch(). Detects format from the file
     * extension, parses accordingly, and resets the iteration state.
     *
     * @throws std::runtime_error  if the path is invalid or cannot be opened.
     * @throws std::runtime_error  if the file format is unsupported.
     * @throws std::runtime_error  if the resulting dataset is empty.
     */
    void load_data();

    // ── Iteration ─────────────────────────────────────────────────────────────

    /**
     * @brief Return the next mini-batch as an nn::Tensor of shape {B, F}.
     *
     * B ≤ batch_size; the final batch of an epoch may be smaller than
     * batch_size if the dataset size is not evenly divisible.
     *
     * @throws std::runtime_error if load_data() has not been called.
     * @throws std::out_of_range  if the epoch is already exhausted — check
     *                            epoch_done() first.
     */
    Tensor get_next_batch();

    /** @brief True when every sample in the current epoch has been yielded. */
    bool epoch_done() const;

    /**
     * @brief Prepare a new epoch: reset index to 0, optionally re-shuffle.
     */
    void reset();

    // ── Shuffle & reproducibility ─────────────────────────────────────────────

    /**
     * @brief Randomly permute the internal sample-index array.
     *
     * Called automatically by reset() when shuffle is enabled. May also be
     * called manually.
     */
    void shuffle_data();

    /**
     * @brief Seed the internal Mersenne-Twister RNG for reproducibility.
     * @param seed  Any non-negative integer.
     */
    void set_seed(int seed);

    // ── Accessors ─────────────────────────────────────────────────────────────

    /** @brief Total number of samples held in memory (0 before load_data()). */
    i64 num_samples()  const { return static_cast<i64>(samples_.size()); }

    /** @brief Number of features per sample (0 before load_data()). */
    i64 num_features() const { return num_features_; }

    /** @brief Configured batch size. */
    int batch_size()   const { return batch_size_; }

    /** @brief Whether shuffling is enabled. */
    bool is_shuffle()  const { return shuffle_; }

private:
    // ── Configuration (matches UML fields) ───────────────────────────────────
    std::string dataset_path_;
    int         batch_size_;
    bool        shuffle_;

    // ── Iteration state ───────────────────────────────────────────────────────
    int  current_index_ = 0;      ///< Points into indices_; advances per batch
    bool data_loaded_   = false;
    i64  num_features_  = 0;

    // ── In-memory dataset ─────────────────────────────────────────────────────
    /// All samples stored as contiguous rows: samples_[i] is one sample.
    std::vector<std::vector<float>> samples_;
    /// Permutable index array; indirection lets shuffle avoid moving data.
    std::vector<std::size_t>        indices_;

    // ── RNG ───────────────────────────────────────────────────────────────────
    std::mt19937 rng_{std::random_device{}()};

    // ── Private helpers ───────────────────────────────────────────────────────
    void load_csv();
    void load_binary();
    void init_indices();
};

} // namespace nn