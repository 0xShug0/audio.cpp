#pragma once

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/json.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/recurrent_modules.h"

#include <memory>
#include <string>
#include <vector>

namespace engine::modules {

struct StyleTts2Config {
    bool load_pooler = false;
    bool native_bias_f32 = false;
    int64_t n_token = 178;
    int64_t hidden_dim = 512;
    int64_t style_dim = 128;
    int64_t n_layer = 3;
    int64_t max_dur = 50;
    int64_t plbert_hidden_size = 768;
    int64_t plbert_num_attention_heads = 12;
    int64_t plbert_intermediate_size = 2048;
    int64_t plbert_max_position_embeddings = 512;
    int64_t plbert_num_hidden_layers = 12;
    int64_t gen_istft_n_fft = 20;
    int64_t gen_istft_hop_size = 5;
    std::vector<int64_t> resblock_kernel_sizes = {3, 7, 11};
    std::vector<std::vector<int64_t>> resblock_dilation_sizes = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
};

struct StyleTts2Weights {
    // The CPU im2col callbacks retain this descriptor with the graph.
    struct Conv1d : Conv1dWeights {
        int64_t in_channels = 0;
        int64_t out_channels = 0;
        int64_t kernel = 0;
        int stride = 1;
        int padding = 0;
        int dilation = 1;
        bool use_bias = false;
        int64_t groups = 1;

        Conv1dConfig config() const { return {in_channels, out_channels, kernel, stride, padding, dilation, use_bias}; }
    };

    struct Upsample {
        ConvTranspose1dConfig config;
        ConvTranspose1dWeights weights;
        // The graph trims the unpadded output explicitly.
        int64_t padding = 0;
        int64_t output_padding = 0;
        int64_t groups = 1;
        core::TensorValue depthwise_weight;
        std::shared_ptr<Conv1d> phase_shuffle_conv;
    };

    struct StyleAffine {
        LinearWeights fc;
        float eps = 1.0e-5f;
    };

    struct AlbertEmbeddingsWeights {
        static constexpr int64_t width = 128;
        core::TensorValue word_embeddings;
        core::TensorValue position_embeddings;
        core::TensorValue token_type_embeddings;
        NormWeights layer_norm;
    };

    struct AlbertAttentionWeights {
        LinearWeights query;
        LinearWeights key;
        LinearWeights value;
        LinearWeights dense;
        NormWeights layer_norm;
    };

    struct AlbertLayerWeights {
        AlbertAttentionWeights attention;
        LinearWeights ffn;
        LinearWeights ffn_output;
        NormWeights full_layer_layer_norm;
    };

    struct AlbertWeights {
        static constexpr float norm_eps = 1.0e-12f;
        AlbertEmbeddingsWeights embeddings;
        LinearWeights embedding_hidden_mapping_in;
        AlbertLayerWeights shared_layer;
        LinearWeights pooler;
        int64_t hidden_size = 768;
        int64_t intermediate_size = 2048;
        int64_t num_hidden_layers = 12;
        int64_t num_attention_heads = 12;
    };

    struct TextEncoderBlockWeights {
        Conv1d conv;
        NormWeights layer_norm;
    };

    struct TextEncoderWeights {
        core::TensorValue embedding;
        std::vector<TextEncoderBlockWeights> cnn;
        CombinedBiasLSTMWeights lstm;
    };

    struct DurationEncoderWeights {
        std::vector<CombinedBiasLSTMWeights> lstms;
        std::vector<StyleAffine> ada_layer_norms;
    };

    struct AdainResBlock1dWeights {
        Conv1d conv1;
        Conv1d conv2;
        Conv1d conv1x1;
        Upsample pool;
        StyleAffine norm1;
        StyleAffine norm2;
        bool learned_sc = false;
        bool upsample = false;
    };

    struct GeneratorResBlockWeights {
        std::vector<Conv1d> convs1;
        std::vector<Conv1d> convs2;
        std::vector<StyleAffine> adain1;
        std::vector<StyleAffine> adain2;
        std::vector<core::TensorValue> alpha1;
        std::vector<core::TensorValue> alpha2;
    };

    struct GeneratorWeights {
        std::vector<Upsample> ups;
        std::vector<Conv1d> noise_convs;
        std::vector<GeneratorResBlockWeights> noise_res;
        std::vector<GeneratorResBlockWeights> resblocks;
        Conv1d conv_post;
        std::vector<float> harmonic_weights;
        float harmonic_bias = 0.0f;
        int64_t harmonic_num = 8;
        int64_t sampling_rate = 24000;
        float sine_amp = 0.1f;
        float noise_std = 0.003f;
        float voiced_threshold = 10.0f;
        int64_t gen_istft_n_fft = 20;
        int64_t gen_istft_hop_size = 5;
    };

    struct ProsodyPredictorWeights {
        DurationEncoderWeights duration_encoder;
        CombinedBiasLSTMWeights lstm;
        LinearWeights duration_proj;
        CombinedBiasLSTMWeights shared;
        std::vector<AdainResBlock1dWeights> f0_blocks;
        std::vector<AdainResBlock1dWeights> n_blocks;
        Conv1d f0_proj;
        Conv1d n_proj;
    };

    struct DecoderWeights {
        AdainResBlock1dWeights encode;
        std::vector<AdainResBlock1dWeights> decode;
        Conv1d f0_conv;
        Conv1d n_conv;
        Conv1d asr_res;
        GeneratorWeights generator;
    };

    AlbertWeights bert;
    LinearWeights bert_encoder;
    ProsodyPredictorWeights predictor;
    TextEncoderWeights text_encoder;
    DecoderWeights decoder;

    int64_t n_token = 178;
    int64_t hidden_dim = 512;
    int64_t style_dim = 128;
    int64_t n_layer = 3;
    int64_t max_dur = 50;
    int64_t context_length = 512;
    int64_t max_output_tokens = 512 * 50;

    std::shared_ptr<core::BackendWeightStore> store;
};

StyleTts2Config parse_styletts2_config(const io::json::Value & root);

// Bind once into fresh weights with a model-owned store. The caller releases
// the checkpoint storage after the upload completes.
void bind_styletts2_weights(StyleTts2Weights & weights, const StyleTts2Config & config,
                            const assets::TensorSource & source, assets::TensorStorageType matmul_storage_type,
                            assets::TensorStorageType conv_storage_type);

struct StyleTts2PredictorOutput {
    std::vector<int32_t> durations;
    std::vector<float> f0_curve;
    std::vector<float> decoder_x;
    int64_t decoder_x_rows = 0;
    int64_t decoder_x_cols = 0;
    // Borrowed until the predictor runs again or is released.
    const ggml_tensor * decoder_x_tensor = nullptr;
    bool decoder_x_on_backend = false;

    void validate() const;
};

struct StyleTts2Conditioning {
    std::vector<float> features;
    int64_t feature_rows = 0;
    int64_t feature_cols = 0;
};

struct StyleTts2GeneratorConfig {
    enum class Normalization { ExplicitMoments, GgmlNorm };
    std::string log_prefix;
    Normalization normalization;
    ggml_custom3_op_t adain;
    ggml_custom2_op_t snake;
    ggml_custom_op_t im2col;
    bool phase_shuffle_on_cpu;
    enum class InitialPhase { Zero, RandomOvertones };
    InitialPhase initial_phase;
    enum class Synthesis { Exp, Softplus, ExpWithoutOverlapNormalization };
    Synthesis synthesis;
    bool reuse_workspace = false;
};

struct StyleTts2PlbertModule {
    enum class Gelu { ExplicitTanh, FusedTanh };
    core::TensorValue build(core::ModuleBuildContext & ctx, int64_t capacity, const StyleTts2Weights & weights,
                            bool project_hidden, Gelu gelu);
    void initialize_inputs() const;
    void set_tokens(const std::vector<int32_t> & tokens, const char * timing_prefix = nullptr) const;

  private:
    core::TensorValue ids_, positions_, token_types_, mask_;
};

// One instance per graph build. Initialize its persistent zero states after allocation.
class StyleTts2PredictorModule {
  public:
    explicit StyleTts2PredictorModule(LSTMConcatOrder assembly) : assembly_(assembly) {}
    void prepare_mask(core::ModuleBuildContext & ctx, int64_t capacity);
    void set_valid_tokens(int64_t count) const;
    void initialize_states() const;
    core::TensorValue bidirectional(core::ModuleBuildContext & ctx, const core::TensorValue & input,
                                    const CombinedBiasLSTMWeights & weights, const core::TensorValue * mask);
    struct Durations {
        core::TensorValue features;
        core::TensorValue scaled;
    };
    Durations duration(core::ModuleBuildContext & ctx, const StyleTts2Weights & weights,
                       const core::TensorValue & hidden, const core::TensorValue & style,
                       const core::TensorValue & speed);
    core::TensorValue text(core::ModuleBuildContext & ctx, const StyleTts2Weights::TextEncoderWeights & weights,
                           const core::TensorValue & ids);

  private:
    core::TensorValue valid_mask_{};
    LSTMConcatOrder assembly_;
    std::vector<ggml_tensor *> states_;
};

struct StyleTts2PredictorTailModule {
    StyleTts2GeneratorConfig::Normalization normalization;
    ggml_custom3_op_t cpu_adain;
    struct Outputs {
        ggml_tensor * f0;
        ggml_tensor * decoder;
        double prosody_ms;
        double decoder_ms;
    };
    Outputs build(core::ModuleBuildContext & ctx, const StyleTts2Weights & weights, ggml_tensor * shared,
                  ggml_tensor * asr, const core::TensorValue & predictor_style,
                  const core::TensorValue & decoder_style) const;
};

// Session-owned. The execution context and bound weights must outlive the generator.
class StyleTts2GeneratorRuntime {
  public:
    StyleTts2GeneratorRuntime(const core::ExecutionContext & execution, const StyleTts2Weights & weights,
                              StyleTts2GeneratorConfig config);
    ~StyleTts2GeneratorRuntime();
    std::vector<float> decode(const StyleTts2PredictorOutput & predictor, const std::vector<float> & reference_style,
                              uint64_t seed);
    void prepare(int64_t decoder_frames);
    void release();
    bool prepared() const noexcept { return graph_ != nullptr; }

    std::vector<float> synthesize(const std::vector<float> & spectrum, int64_t generated_frames, int64_t frames) const;
    // External generators can share excitation and waveform synthesis.
    // Features expire on shape change, release(), or the next condition().
    const StyleTts2Conditioning & condition(const std::vector<float> & f0, uint64_t seed);
    std::vector<float> generate_spectrum(const StyleTts2PredictorOutput & predictor,
                                         const StyleTts2Conditioning & conditioning, const std::vector<float> & style);

  private:
    struct Graph;
    struct Conditioner;
    const core::ExecutionContext & execution_;
    const StyleTts2Weights::GeneratorWeights & weights_;
    const int64_t style_dim_;
    StyleTts2GeneratorConfig config_;
    std::unique_ptr<Conditioner> conditioner_;
    std::unique_ptr<Graph> graph_;
};

} // namespace engine::modules
