#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::community_models::earshot2_vad {

// Native port of Earshot 2.0.0 (https://github.com/pykeio/earshot, MIT OR Apache-2.0).
// The port of Earshot 1.2.2, a different network, is the earshot_vad family.
inline constexpr int kSampleRate = 16000;
inline constexpr int64_t kFrameSize = 256;  // 16 ms
inline constexpr int64_t kContextFrames = 3;
inline constexpr int64_t kWindowSize = kFrameSize * kContextFrames;  // also the FFT size
inline constexpr int64_t kPacked = kWindowSize / 2;  // complex FFT size: (even, odd) sample pairs
inline constexpr int64_t kBins = kPacked + 1;
inline constexpr int64_t kMels = 40;
inline constexpr int64_t kMelPadded = 48;                    // kMels rounded up to whole vectors
inline constexpr int64_t kMelBatches = (kMels + 1 + 3) / 4;  // the 41 mel segments, four at a time
inline constexpr int64_t kMelSums = 4 * kMelBatches + 8;     // segment sums, padded for whole-vector loads
inline constexpr int64_t kConvChannels = 16;
inline constexpr int64_t kRnnInput = 80;   // 5 columns of 16 channels
inline constexpr int64_t kHidden = 64;
inline constexpr int64_t kGates = kHidden / 2;
inline constexpr int64_t kRnnRows = kGates + kHidden;  // gate rows, then candidate rows
inline constexpr int64_t kHeadHidden = 32;
inline constexpr int64_t kSigmoidSize = 177;
inline constexpr const char * kWeightFile = "earshot2_vad.safetensors";

/**
 * One recurrent (HRU) layer. Matrix weights are stored as "pairs": for input
 * pair p (inputs 2p and 2p + 1) and output row r, the int16 pair
 * (W[r][2p], W[r][2p + 1]) sits at pairs[(p * rows + r) * 2], so one
 * multiply-add of a broadcast input pair gives a whole vector of outputs.
 */
template <int64_t InDim>
struct EarshotRnnLayer {
    alignas(64) std::array<int16_t, InDim * kRnnRows> pairs{};  // Q7; rows are 32 gates, then 64 candidates
    alignas(64) std::array<int16_t, kHidden> u{};               // Q7 recurrent gate weights
    alignas(64) std::array<int32_t, kGates> rate{};             // Q15, in the low half of each lane
    alignas(64) std::array<int16_t, kHidden> h0{};              // Q15 initial state
};

struct EarshotWeights {
    // Front end. Tables are padded so whole-vector loads stay inside them.
    alignas(64) std::array<float, kWindowSize> hann{};  // window for even samples, then for odd samples
    alignas(64) std::array<float, 7 * 48> radix8_re{};
    alignas(64) std::array<float, 7 * 48> radix8_im{};
    alignas(64) std::array<float, 3 * 12> radix4_48_re{};
    alignas(64) std::array<float, 3 * 12> radix4_48_im{};
    alignas(64) std::array<float, 3 * 3> radix4_12_re{};
    alignas(64) std::array<float, 3 * 3> radix4_12_im{};
    alignas(64) std::array<float, kPacked + 16> unpack_re{};
    alignas(64) std::array<float, kPacked + 16> unpack_im{};
    // Mel segments, four at a time ("batches"). Each step of a batch adds one
    // group of four bins per segment: mel_offsets has the first bin of each
    // group and mel_coeffs eight factors per group, 1 (or 0 past the segment's
    // end) for the plain sum and the rising slope (or 0) for the weighted sum.
    std::array<int32_t, kMelBatches> mel_batch_groups{};
    std::vector<int32_t> mel_offsets;  // [steps, 4]
    std::vector<float> mel_coeffs;     // [steps, 4, 8]
    // Feature normalisation, padded to whole vectors.
    alignas(64) std::array<int32_t, kMelPadded> norm_weight{};  // Q15, in the low half of each lane
    alignas(64) std::array<int32_t, kMelPadded> norm_round{};   // weight * 2^15 + 2^15
    alignas(64) std::array<int32_t, kMelPadded> norm_bias{};    // Q15
    // The normalised all-zero feature row that fills the context before the first frame.
    std::array<int16_t, kMels> norm_zero{};

    // Convolutions, Q7. Kernels are [tap, channel]; pointwise weights are pairs, like the RNN.
    std::array<int32_t, 3> layer1_k01{};  // taps 0 and 1 of each kernel row as an int16 pair
    std::array<int32_t, 3> layer1_k2{};   // tap 2 and a zero
    alignas(64) std::array<int32_t, kConvChannels> layer1_weight{};  // (positive part, negative part) pairs
    alignas(64) std::array<int32_t, kConvChannels> layer1_bias{};    // << 15
    alignas(64) std::array<int16_t, 3 * kConvChannels> layer2_kernel{};
    alignas(64) std::array<int16_t, kConvChannels * kConvChannels> layer2_pairs{};
    alignas(64) std::array<int16_t, kConvChannels> layer2_bias{};    // << 8
    alignas(64) std::array<int16_t, 3 * kConvChannels> layer3_kernel{};
    alignas(64) std::array<int16_t, kConvChannels * kConvChannels> layer3_pairs{};

    EarshotRnnLayer<kRnnInput> rnn1;
    EarshotRnnLayer<kHidden> rnn2;

    // Output head: 128 states (layer 1, then layer 2) -> 32 -> 1.
    alignas(64) std::array<int16_t, 2 * kHidden * kHeadHidden> head1_pairs{};
    alignas(64) std::array<int32_t, kHeadHidden> head1_bias{};    // << 15
    alignas(64) std::array<int32_t, kHeadHidden> head2_weight{};  // in the low half of each lane
    int32_t head2_bias = 0;                                       // << 15
    std::array<int32_t, kSigmoidSize> sigmoid{};                  // sigmoid(i / 16) in Q15
};

struct EarshotAssetPaths {
    std::filesystem::path model_root;
    std::filesystem::path checkpoint_path;
};

EarshotAssetPaths resolve_earshot_assets(const std::filesystem::path & model_path);
std::shared_ptr<const EarshotWeights> load_earshot_weights_cached(const std::filesystem::path & checkpoint_path);

/** Segmenter settings in 16 ms frames. Defaults match upstream SegmenterOptions. */
struct EarshotSegmenterConfig {
    float threshold = 0.6f;          // attack threshold
    float neg_threshold = 0.5f;      // decay threshold; the segmenter caps it at threshold
    float smoothing_factor = 0.4f;   // EMA factor on raw scores, [0, 1)
    int preroll_frames = 5;
    int min_duration_frames = 6;
    int start_delay_frames = 2;
    int end_delay_frames = 4;
    // Like upstream, report a segment that is still open at the end of the audio.
    bool keep_trailing_segment = true;
};

EarshotSegmenterConfig earshot_config_from_options(
    const std::unordered_map<std::string, std::string> & options,
    const EarshotSegmenterConfig * fallback = nullptr);

/** Kernel set for the detector. Auto picks the widest one this build and CPU support. */
enum class EarshotIsa { Auto, Baseline, Avx2, Avx512 };

/**
 * Resolve Auto to the widest supported kernel set. An explicit set this build
 * or CPU cannot run throws.
 */
EarshotIsa resolve_earshot_isa(EarshotIsa requested);

/** "auto", "baseline", "avx2" or "avx512". */
const char * earshot_isa_name(EarshotIsa isa);

/**
 * Name of the kernel table that runs for `isa`: "baseline", "avx2" or "avx512".
 * Throws like resolve_earshot_isa() for a set this build or CPU cannot run.
 */
const char * earshot_kernel_name(EarshotIsa isa);

/**
 * Parse earshot2_vad.exec_plan, e.g.
 * {"detector": {"impl": "native", "backend": "cpu", "params": {"isa": "avx2"}}},
 * and return the resolved kernel set.
 */
EarshotIsa earshot_isa_from_options(const std::unordered_map<std::string, std::string> & options);

/** Streaming per-frame detector; mirrors upstream earshot::Detector. */
class EarshotDetector {
public:
    explicit EarshotDetector(std::shared_ptr<const EarshotWeights> weights, EarshotIsa isa = EarshotIsa::Auto);
    ~EarshotDetector();
    EarshotDetector(EarshotDetector &&) noexcept;
    EarshotDetector & operator=(EarshotDetector &&) noexcept;

    void reset();
    /** Score one frame of kFrameSize samples in [-1, 1]. */
    float predict(const float * frame);
    /** Name of the kernel table this detector runs. */
    const char * kernel_name() const;

private:
    struct State;
    std::shared_ptr<const EarshotWeights> weights_;
    EarshotIsa isa_;
    std::unique_ptr<State> state_;
};

/**
 * Score every complete 256-sample frame of 16 kHz mono audio in [-1, 1].
 * Equivalent to feeding the frames to a fresh EarshotDetector, with the front
 * end, the convolutions and the matrix products batched and spread over
 * `threads`. Scores are Q15 values divided by 32768, so they are exact.
 */
std::vector<float> score_earshot_frames(
    const std::shared_ptr<const EarshotWeights> & weights,
    const float * samples,
    int64_t sample_count,
    int threads,
    EarshotIsa isa = EarshotIsa::Auto);

struct EarshotFrameSegment {
    int64_t start_frame = 0;
    int64_t end_frame = 0;
    float confidence = 0.0f;
};

/** Port of upstream segments.rs, fed one raw frame score at a time. */
class EarshotSegmenter {
public:
    struct Update {
        std::optional<int64_t> started_frame;  // segment became reportable; start frame
        std::optional<EarshotFrameSegment> finished;
    };

    explicit EarshotSegmenter(EarshotSegmenterConfig config);
    Update push(float raw_score);
    /** Flush at end of input; returns the open segment when keep_trailing_segment is set. */
    std::optional<EarshotFrameSegment> finish();

private:
    enum class State { Silence, PendingStart, Voice };
    EarshotSegmenterConfig config_;
    State state_ = State::Silence;
    float smoothed_ = 0.0f;
    int64_t n_frames_ = 0;
    int voice_frames_ = 0;
    int silence_frames_ = 0;
    int64_t start_ = 0;
    int64_t last_end_ = 0;  // end of the last reported segment
    bool start_reported_ = false;
    double score_sum_ = 0.0;
    int64_t score_count_ = 0;
};

std::vector<EarshotFrameSegment> segment_earshot_scores(
    const std::vector<float> & scores,
    const EarshotSegmenterConfig & config);

}  // namespace engine::community_models::earshot2_vad