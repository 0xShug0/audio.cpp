#include "engine/models/neutts_mini/assets.h"
#include "engine/models/neutts_mini/codec.h"
#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/binary.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/structural_modules.h"
#include <cstring>
#include <ggml-cpp.h>

namespace engine::models::neutts_mini {

namespace binding = modules::binding;
using core::TensorShape;
BackboneWeights::BackboneWeights(const core::ExecutionContext & e, const assets::TensorSource & s)
    : store(e.backend(), e.backend_type(), "mini.backbone", 1 << 20) {
    constexpr auto native = assets::TensorStorageType::Native;
    core::BackendWeightStore::MatmulWeights matmuls;
    embedding = store.load_f32_tensor(s, "emb.weight", {4183, 512});
    frame = binding::linear_from_source(store, s, "inp", native, 512, 96, false, matmuls);
    projection = binding::linear_from_source(store, s, "zproj", native, 128, 512, false, matmuls);
    norm = binding::norm_from_source(store, s, "ln", 512);
    bos = s.require_f32("bos", {512});
    event_matrix = s.require_f32("ev.weight", {111, 128});
    event_bias = s.require_f32("ev.bias", {111});
    gate = s.require_f32("loop_gate", {2}).front();
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto p = "blocks." + std::to_string(i) + ".";
        layers[i] = {binding::norm_from_source(store, s, p + "ln1", 512),
                     binding::norm_from_source(store, s, p + "ln2", 512),
                     binding::linear_from_source(store, s, p + "qkv", native, 1536, 512, false, matmuls),
                     binding::linear_from_source(store, s, p + "o", native, 512, 512, false, matmuls),
                     binding::feed_forward_from_source(store, s, p + "w1", p + "w2", native, 512, 2048, false, matmuls)};
    }
    store.upload(matmuls);
}

DecoderInput::DecoderInput(core::BackendWeightStore & store, const assets::TensorSource & source)
    : projection{store.load_f32_tensor(source, "latent.w_rvq", {512, 512}), std::nullopt,
                 store.load_f32_tensor(source, "latent.winv", {512, 512})},
      mean(store.load_f32_tensor(source, "norm.mean", {512})),
      stddev(store.load_f32_tensor(source, "norm.std", {512})) {}

FlowWeights::FlowWeights(const core::ExecutionContext & e, const assets::TensorSource & source)
    : store(e.backend(), e.backend_type(), "mini.flow", 1 << 20) {
    core::BackendWeightStore::MatmulWeights matmuls;
    auto linear = [&](const std::string & name, int out, int in) {
        return binding::linear_from_source(store, source, "head." + name, assets::TensorStorageType::Native, out, in,
                                           true, matmuls);
    };
    time = {store.load_f32_tensor(source, "head.times.0.freq", {128}), linear("times.0.mlp.0", 512, 256),
            linear("times.0.mlp.2", 512, 512), store.load_f32_tensor(source, "head.times.0.mlp.3.alpha", {512})};
    times = store.make_f32(TensorShape::from_dims({4, 1}), {0.f, .25f, .5f, .75f});
    input = linear("inp", 512, 96);
    condition = linear("cond", 512, 128);

    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto p = "blocks." + std::to_string(i) + ".";
        blocks[i] = {binding::norm_from_source(store, source, "head." + p + "ln", 512),
                     {linear(p + "ada.1", 1536, 512)},
                     linear(p + "mlp.0", 512, 512),
                     linear(p + "mlp.2", 512, 512)};
    }
    output = {{linear("fada.1", 1024, 512)}, linear("out", 96, 512)};

    store.upload(matmuls);
}

DecoderWeights::DecoderWeights(const core::ExecutionContext & e, const assets::TensorSource & source, const FrameSpace & space)
    : store(e.backend(), e.backend_type(), "mini.decoder", 1 << 20), latent(store, source) {
    constexpr auto native = assets::TensorStorageType::Native;
    core::BackendWeightStore::MatmulWeights matmuls;
    input = binding::linear_from_source(store, source, "inp", native, 512, 512, true, matmuls);
    {
        // Generated 96-D frames need no intermediate 512-D host projection.
        // Compose the fixed affine bridge into the decoder's input projection
        // once at load time; reference frames retain the original 512-D path.
        // Reassociation removes intermediate activation quantization here.
        core::BackendWeightStore constants(e.backend(), e.backend_type(), "mini.decoder.affine", 1 << 20);
        DecoderInput conversion(constants, source);
        auto affine = binding::linear_from_source(constants, source, "inp", assets::TensorStorageType::F32,
            512, 512, true);
        auto frame_weight = constants.make_f32(TensorShape::from_dims({512, 96}), space.decode_weight_);
        auto frame_bias = constants.make_f32(TensorShape::from_dims({1, 512}), space.decode_bias_);
        constants.upload();
        core::PreparedGraph composition(e, {"mini.decoder.affine", 1 << 20, 128});
        auto & ctx = composition.build_context();
        auto columns = modules::TransposeModule({{1, 0}, 2}).build(ctx, frame_weight);
        columns = modules::LinearModule({512, 512, false, GGML_PREC_F32})
            .build(ctx, columns, conversion.projection);
        columns.tensor = ggml_div(ctx.ggml, columns.tensor, conversion.stddev.tensor);
        columns = modules::LinearModule({512, 512, false, GGML_PREC_F32})
            .build(ctx, columns, {affine.weight, std::nullopt});
        auto matrix = modules::TransposeModule({{1, 0}, 2}).build(ctx, columns);
        matrix = core::ensure_backend_addressable_layout(ctx, matrix);
        auto offset = modules::LinearModule({512, 512, true, GGML_PREC_F32})
            .build(ctx, conversion.build(ctx, frame_bias), affine);
        ggml_set_output(matrix.tensor);
        ggml_set_output(offset.tensor);
        ggml_build_forward_expand(composition.graph(), matrix.tensor);
        ggml_build_forward_expand(composition.graph(), offset.tensor);
        composition.allocate();
        composition.compute();
        generated_input = {store.make_f32(TensorShape::from_dims({512, 96}), core::read_tensor_f32(matrix.tensor)),
            store.make_f32(TensorShape::from_dims({512}), core::read_tensor_f32(offset.tensor))};
    }
    up = store.load_f32_tensor(source, "up.weight", {4, 512});
    bias = store.load_f32_tensor(source, "up.bias", {512});
    norm = store.load_f32_tensor(source, "tf.norm", {512});
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto p = "tf." + std::to_string(i) + ".";
        auto vector = [&](const char * name) { return store.load_f32_tensor(source, p + name, {512}); };
        auto matrix = [&](const char * name, int rows, int cols) {
            auto weight = store.load_tensor(source, p + name, native, {rows, cols});
            matmuls.push_back(weight.tensor);
            return modules::LinearWeights{weight, std::nullopt};
        };
        auto & layer = layers[i];
        layer.n1 = vector("n1");
        layer.n2 = vector("n2");
        layer.ls1 = vector("ls1");
        layer.ls2 = vector("ls2");
        layer.qkv = matrix("qkv", 1536, 512);
        layer.output = matrix("o", 512, 512);
        layer.ffn.gate_proj = matrix("w1g", 1280, 512);
        layer.ffn.up_proj = matrix("w1u", 1280, 512);
        layer.ffn.down_proj = matrix("w2", 512, 1280);
    }
    auto snake = [&](const std::string & p, int width) {
        return modules::Snake1dWeights{store.load_f32_tensor(source, p + ".alpha", {width}),
                                       store.load_f32_tensor(source, p + ".inv", {width})};
    };
    auto taps = [&](const std::string & p, int kernel, int out, int in) {
        return modules::Conv1dWeights{store.load_f32_tensor(source, p + ".weight", {kernel, out, in}),
                                      store.load_f32_tensor(source, p + ".bias", {out})};
    };
    initial = taps("conv0", 3, 512, 512);
    constexpr int strides[] = {8, 6, 5, 4};
    for (size_t i = 0; i < stages.size(); ++i) {
        auto & stage = stages[i];
        const auto p = "st" + std::to_string(i) + ".";
        const int channels = 256 >> i;
        stage.stride = strides[i];
        stage.activation = snake(p + "act", channels * 2);
        stage.projection = binding::linear_from_source(store, source, p + "up", native, 2 * channels * stage.stride,
                                                       channels * 2, false, matmuls);
        stage.bias = store.load_f32_tensor(source, p + "up.bias", {channels});
        for (size_t j = 0; j < stage.residuals.size(); ++j) {
            const auto r = p + "res" + std::to_string(j) + ".";
            stage.residuals[j] = {
                snake(r + "a1", channels), snake(r + "a2", channels / 2), taps(r + "conv1", 3, channels / 2, channels),
                binding::linear_from_source(store, source, r + "conv2", native, channels, channels / 2, true, matmuls)};
        }
    }
    activation = snake("out.act", 32);
    final = taps("out.conv", 7, 1, 32);
    store.upload(matmuls);
}

Vocabulary Vocabulary::load(const std::filesystem::path & path, const gguf_context * metadata) {
    using io::json::Value;
    assets::GgufMetadata meta(path);
    auto pieces = meta.require_string_array("minitts.spm.pieces");
    auto languages = meta.require_string_array("minitts.languages");
    const auto scores = gguf_find_key(metadata, "minitts.spm.scores");
    const auto rates = gguf_find_key(metadata, "minitts.settings.r50");
    if (scores < 0 || rates < 0 || gguf_get_arr_type(metadata, scores) != GGUF_TYPE_FLOAT32 ||
        gguf_get_arr_type(metadata, rates) != GGUF_TYPE_FLOAT64 || gguf_get_arr_n(metadata, scores) != pieces.size() ||
        gguf_get_arr_n(metadata, rates) != languages.size())
        throw std::runtime_error("Invalid Mini tokenizer metadata");
    const auto * values = static_cast<const float *>(gguf_get_arr_data(metadata, scores));
    const auto * frames = static_cast<const double *>(gguf_get_arr_data(metadata, rates));
    Value::Array vocab;
    for (size_t i = 0; i < pieces.size(); ++i)
        vocab.push_back(Value::make_array({Value::make_string(std::move(pieces[i])), Value::make_number(values[i])}));
    auto model =
        Value::make_object({{"type", Value::make_string("Unigram")},
                            {"unk_id", Value::make_number(meta.require_int("minitts.spm.unk_id"))},
                            {"byte_fallback", Value::make_bool(meta.require_bool("minitts.spm.byte_fallback"))},
                            {"vocab", Value::make_array(std::move(vocab))}});
    tokenizers::LlamaBpeTokenizerSpec spec;
    spec.pre_type = tokenizers::LlamaBpePreTokenizer::Qwen2;
    auto & bpe = spec.gguf_vocabulary.emplace();
    bpe.tokens = meta.require_string_array("minitts.qwen.tokens");
    bpe.merges = meta.require_string_array("minitts.qwen.merges");
    auto types = meta.require_int_array("minitts.qwen.token_type");
    bpe.token_types.assign(types.begin(), types.end());
    return {tokenizers::HuggingFaceUnigramTokenizer(Value::make_object({{"model", std::move(model)}})),
            tokenizers::LlamaBpeTokenizer(std::move(spec)),
            languages,
            {frames, frames + languages.size()}};
}

Model::Model(const std::filesystem::path & path)
    : resources(model_spec::load_resource_bundle_for_family(path, "neutts_mini")),
      backbone(resources.open_tensor_source("backbone")), decoder(resources.open_tensor_source("decoder")) {
    const auto & file = resources.require_file("metadata");
    gguf_context_ptr metadata(gguf_init_from_file(file.string().c_str(), {true, nullptr}));
    if (!metadata)
        throw std::runtime_error("Cannot read NeuTTS Mini backbone metadata");
    space = std::make_unique<FrameSpace>(*backbone, metadata.get());
    vocabulary = std::make_unique<Vocabulary>(Vocabulary::load(file, metadata.get()));
    const auto catalog = resources.parse_json("voices");
    const auto directory = resources.require_file("voices").parent_path();
    for (const auto & [id, entry] : catalog.as_object()) {
        speakers.emplace(id, Speaker{io::json::require_string(entry, "language"),
                                     io::json::require_string(entry, "transcript"),
                                     VoicePrompt::load(directory / (id + ".mtv"))});
    }
}

EncoderWeights::EncoderWeights(const core::ExecutionContext & execution, const assets::TensorSource & source)
    : store(execution.backend(), execution.backend_type(), "neutts_mini.encoder", 1 << 20) {
    constexpr auto native = assets::TensorStorageType::Native;
    input = binding::linear_from_source(store, source, "conv0", native, 64, 7, true);
    constexpr int strides[] = {4, 5, 6, 8};
    int channels = 64;
    for (size_t i = 0; i < stages.size(); ++i) {
        const auto prefix = "st" + std::to_string(i);
        stages[i] = {
            strides[i],
            binding::linear_from_source(store, source, prefix + ".res1", native, channels / 2, channels * 3, true),
            binding::linear_from_source(store, source, prefix + ".res2", native, channels, channels / 2, true),
            binding::linear_from_source(store, source, prefix + ".down", native, channels * 2,
                                        channels * 2 * strides[i], true)};
        channels *= 2;
    }
    final = binding::linear_from_source(store, source, "last", native, 512, 3072, true);
    downsample = binding::linear_from_source(store, source, "down", native, 512, 2048, false);
    transformer.layers.resize(8);
    for (size_t i = 0; i < transformer.layers.size(); ++i) {
        auto & layer = transformer.layers[i];
        const auto p = "tf." + std::to_string(i) + ".";
        auto vector = [&](const char * name) { return store.load_f32_tensor(source, p + name, {512}); };
        layer.norm1 = {vector("n1"), vector("n1b")};
        layer.norm2 = {vector("n2"), vector("n2b")};
        layer.layer_scale1 = modules::LayerScaleWeights{vector("ls1")};
        layer.layer_scale2 = modules::LayerScaleWeights{vector("ls2")};
        layer.feed_forward.fc1_weight = store.load_tensor(source, p + "fc1", native, {2048, 512});
        layer.feed_forward.fc2_weight = store.load_tensor(source, p + "fc2", native, {512, 2048});
        auto & a = layer.self_attention;
        a.out_weight = store.load_tensor(source, p + "o", native, {512, 512});
        // Convert half-split RoPE pairs to the adjacent pairs used by the shared stack.
        // Moving whole quantized rows leaves their scales and sample values intact.
        const auto packed = source.require_tensor(p + "qkv", native, {1536, 512});
        const auto row = ggml_row_size(packed.type, 512);
        const auto shape = TensorShape::from_dims({512, 512});
        std::vector<std::byte> paired(512 * row);
        for (auto * part : {&a.q_weight, &a.k_weight}) {
            const auto * data = packed.bytes.data() + (part == &a.q_weight ? 0 : 512 * row);
            for (size_t j = 0; j < 512; ++j) {
                const size_t src = j / 64 * 64 + (j % 2) * 32 + (j % 64) / 2;
                std::copy_n(data + src * row, row, paired.data() + j * row);
            }
            *part = store.make_tensor(shape, packed.type, paired.data(), paired.size());
        }
        a.v_weight = store.make_tensor(shape, packed.type, packed.bytes.data() + 1024 * row, 512 * row);
    }
    store.upload();
}

Model::~Model() = default;

FrameSpace::FrameSpace(const assets::TensorSource & source, const gguf_context * metadata)
    : mean_(source.require_f32("frames.mean", {512})), down_(source.require_f32("frames.down_t", {96, 512})) {
    const auto up = source.require_f32("frames.up_t", {512, 96});
    const auto scale = gguf_find_key(metadata, "minitts.frames.scale");
    if (scale < 0 || gguf_get_kv_type(metadata, scale) != GGUF_TYPE_FLOAT32)
        throw std::runtime_error("Missing Mini 1 frame scale");
    scale_ = gguf_get_val_f32(metadata, scale);
    const auto coefficients = [&](const char * key) {
        const auto id = gguf_find_key(metadata, key);
        if (id < 0 || gguf_get_kv_type(metadata, id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(metadata, id) != GGUF_TYPE_FLOAT64 || gguf_get_arr_n(metadata, id) != 96)
            throw std::runtime_error(std::string("Invalid Mini 1 affine coefficients: ") + key);
        const auto * data = static_cast<const double *>(gguf_get_arr_data(metadata, id));
        return std::vector<double>(data, data + 96);
    };
    const auto gain = coefficients("minitts.post.a");
    const auto offset = coefficients("minitts.post.b");
    // y = mean + U*s*x; y += U*((gain-1)*D*(y-mean)+bias).
    // All coefficients are fixed. Compose the three projections once instead
    // of evaluating them for every generated frame. Intermediate FP32 rounding
    // is intentionally not retained.
    std::vector<double> down_up(96 * 96);
    for (int row = 0; row < 96; ++row)
        for (int col = 0; col < 96; ++col) {
            double value = 0;
            for (int k = 0; k < 512; ++k)
                value += double(down_[row * 512 + k]) * up[k * 96 + col];
            down_up[row * 96 + col] = value;
        }
    decode_weight_.resize(512 * 96);
    decode_bias_.resize(512);
    for (int row = 0; row < 512; ++row) {
        double bias = mean_[row];
        for (int k = 0; k < 96; ++k) bias += double(up[row * 96 + k]) * offset[k];
        decode_bias_[row] = static_cast<float>(bias);
        for (int col = 0; col < 96; ++col) {
            double value = up[row * 96 + col];
            for (int k = 0; k < 96; ++k)
                value += double(up[row * 96 + k]) * (gain[k] - 1.) * down_up[k * 96 + col];
            decode_weight_[row * 96 + col] = static_cast<float>(value * scale_);
        }
    }
}

VoicePrompt VoicePrompt::load(const std::filesystem::path & path) {
    const auto data = io::read_binary_file(path);
    constexpr size_t header = 16;
    if (data.size() < header || std::memcmp(data.data(), "MTV1", 4) != 0)
        throw std::runtime_error("Invalid NeuTTS Mini voice header: " + path.string());

    uint32_t shape[3];
    std::memcpy(shape, data.data() + 4, sizeof(shape));
    const auto [count, width, events] = shape;
    const uint64_t elements = uint64_t(count) * width;
    if (!count || events < count || width != 512 ||
        header + elements * sizeof(float) + uint64_t(events) * sizeof(int32_t) != data.size())
        throw std::runtime_error("Invalid NeuTTS Mini voice dimensions: " + path.string());

    VoicePrompt voice;
    voice.frames.resize(elements);
    voice.events.resize(events);
    const auto * frames = data.data() + header;
    std::memcpy(voice.frames.data(), frames, elements * sizeof(float));
    std::memcpy(voice.events.data(), frames + elements * sizeof(float), events * sizeof(int32_t));
    if (std::count(voice.events.begin(), voice.events.end(), -1) != count)
        throw std::runtime_error("NeuTTS Mini voice frame and event counts disagree: " + path.string());
    return voice;
}

} // namespace engine::models::neutts_mini
