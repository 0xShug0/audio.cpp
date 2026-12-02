#include "codec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>

namespace engine::community_models::libra_tts {
namespace {

using Shape = std::vector<int64_t>;
using Values = std::vector<float>;
using Transform = std::function<Values(const assets::TensorSource &)>;

class CodecSource final : public assets::TensorSource {
public:
    explicit CodecSource(std::shared_ptr<const TensorSource> source) : source_(std::move(source)) {}

    void add(std::string name, Shape shape, Transform transform) {
        entries_.emplace(std::move(name), Entry{std::move(shape), std::move(transform)});
    }

    // PyTorch expects OIK for convolution and OI for linear weights.
    void map(const std::string & output, const std::string & input, Shape input_shape,
             std::initializer_list<size_t> axes = {}) {
        Shape output_shape = input_shape;
        if (axes.size()) {
            output_shape.clear();
            for (const auto axis : axes) output_shape.push_back(input_shape.at(axis));
        }
        add(output, output_shape, [input, input_shape, output_shape, order = std::vector<size_t>(axes)]
            (const auto & source) {
            if (input_shape.size() == 1 && order.empty()) {
                auto values = source.require_f32(input);
                if (values.size() != static_cast<size_t>(input_shape[0])) {
                    throw std::runtime_error("Invalid Libra-TTS codec vector " + input);
                }
                return values;
            }
            auto values = source.require_f32(input, input_shape);
            if (order.empty()) return values;
            Values result(values.size());
            Shape strides(input_shape.size(), 1);
            for (size_t d = strides.size() - 1; d > 0; --d) strides[d - 1] = strides[d] * input_shape[d];
            for (size_t i = 0; i < result.size(); ++i) {
                size_t remaining = i;
                size_t offset = 0;
                for (size_t d = order.size(); d-- > 0;) {
                    offset += (remaining % output_shape[d]) * strides[order[d]];
                    remaining /= output_shape[d];
                }
                result[i] = values[offset];
            }
            return result;
        });
    }

    const std::filesystem::path & source_path() const noexcept override { return source_->source_path(); }
    bool has_tensor(std::string_view name) const noexcept override { return entries_.find(name) != entries_.end(); }
    assets::TensorMetadata require_metadata(std::string_view name) const override {
        return {std::string(name), "F32", find(name).shape};
    }
    std::vector<assets::TensorMetadata> tensors() const override {
        std::vector<assets::TensorMetadata> result;
        for (const auto & [name, entry] : entries_) result.push_back({name, "F32", entry.shape});
        return result;
    }
    assets::RawTensorData require_tensor_data(std::string_view name) const override {
        auto values = require_f32(name, std::nullopt);
        assets::RawTensorData result{require_metadata(name), std::vector<std::byte>(values.size() * sizeof(float))};
        std::memcpy(result.bytes.data(), values.data(), result.bytes.size());
        return result;
    }
    Values require_f32(std::string_view name, const std::optional<Shape> & shape) const override {
        const auto & entry = find(name);
        if (shape && *shape != entry.shape) throw std::runtime_error("Libra-TTS codec shape mismatch for " + std::string(name));
        return entry.transform(*source_);
    }
    std::optional<Values> optional_f32(std::string_view name, const std::optional<Shape> & shape) const override {
        if (!has_tensor(name)) return std::nullopt;
        return require_f32(name, shape);
    }
    int64_t require_i64_scalar(std::string_view name) const override {
        throw std::runtime_error("Libra-TTS codec has no scalar tensor " + std::string(name));
    }

private:
    struct Entry { Shape shape; Transform transform; };
    const Entry & find(std::string_view name) const {
        const auto found = entries_.find(name);
        if (found == entries_.end()) throw std::runtime_error("Unknown Libra-TTS codec tensor " + std::string(name));
        return found->second;
    }

    std::shared_ptr<const TensorSource> source_;
    std::map<std::string, Entry, std::less<>> entries_;
};

void map_linear(CodecSource & out, const std::string & dest, const std::string & weight,
                int64_t in, int64_t width, const std::string & bias = {}) {
    out.map(dest + ".weight", weight, {in, width}, {1, 0});
    if (!bias.empty()) out.map(dest + ".bias", bias, {width});
}

void map_conv(CodecSource & out, const std::string & dest, const std::string & src,
              int64_t in, int64_t width, int64_t kernel, bool head) {
    if (head) out.map(dest + ".weight", src + ".w", {width, kernel, in}, {0, 2, 1});
    else out.map(dest + ".weight", src + ".w", {kernel, in, width}, {2, 1, 0});
    out.map(dest + ".bias", src + ".b", {width});
}

// Libra adds the bias before flattening the time phases. The same channel
// bias must be repeated in each phase of a transposed convolution.
void map_transpose_bias(CodecSource & out, const std::string & dest, const std::string & src,
                        int64_t width, int64_t phases) {
    out.add(dest + ".bias", {width}, [=](const auto & source) {
        const auto values = source.require_f32(src);
        if (values.size() == static_cast<size_t>(width)) return values;
        if (values.size() != static_cast<size_t>(width * phases))
            throw std::runtime_error("Invalid Libra-TTS transposed convolution bias " + src);
        for (int64_t i = width; i < width * phases; ++i) {
            if (values[i] != values[i % width])
                throw std::runtime_error("Inconsistent Libra-TTS transposed convolution bias " + src);
        }
        return Values(values.begin(), values.begin() + width);
    });
}

void map_snake(CodecSource & out, const std::string & dest, const std::string & src, int64_t width) {
    out.add(dest + ".alpha", {width}, [=](const auto & source) {
        auto values = source.require_f32(src + ".a");
        if (values.size() != static_cast<size_t>(width)) throw std::runtime_error("Invalid Libra-TTS Snake alpha " + src);
        for (auto & v : values) v = std::log(v);
        return values;
    });
    out.add(dest + ".beta", {width}, [=](const auto & source) {
        auto values = source.require_f32(src + ".ib");
        if (values.size() != static_cast<size_t>(width)) throw std::runtime_error("Invalid Libra-TTS Snake beta " + src);
        for (auto & v : values) v = std::log(std::max(0.0F, 1.0F / v - 1.0e-9F));
        return values;
    });
}

void map_codebooks(CodecSource & out, const codecs::Qwen3AudioTokenizerDecoderConfig & c) {
    const auto groups = c.num_quantizers - 1;
    const auto size = c.codebook_size;
    const auto dim = c.codebook_dim / 2;
    for (int64_t i = 0; i <= groups; ++i) {
        const std::string side = i == 0 ? "first" : "rest";
        const auto dest = "decoder.quantizer.rvq_" + side;
        const auto book = dest + ".vq.layers." + std::to_string(i ? i - 1 : 0) + "._codebook.";
        out.add(book + "cluster_usage", {size}, [=](const auto &) { return Values(size, 1.0F); });
        out.add(book + "embedding_sum", {size, dim}, [=](const auto & source) {
            if (i == 0) return source.require_f32("head.cb_first", {size, dim});
            auto tables = source.require_f32("head.cb_rest", {groups * size, dim});
            const auto first = tables.begin() + (i - 1) * size * dim;
            return Values(first, first + size * dim);
        });
        if (i <= 1) {
            const auto width = c.hidden_size;
            out.add(dest + ".output_proj.weight", {width, dim, 1}, [=](const auto & source) {
                auto matrix = source.require_f32("head.proj_" + side, {dim, width});
                Values result(matrix.size());
                for (int64_t j = 0; j < width; ++j)
                    for (int64_t k = 0; k < dim; ++k) result[j * dim + k] = matrix[k * width + j];
                return result;
            });
        }
    }
}

void map_transformer(CodecSource & out, const codecs::Qwen3AudioTokenizerDecoderConfig & c) {
    const auto hidden = c.hidden_size;
    const auto attention = c.num_heads * c.head_dim;
    const auto inter = c.intermediate_size;
    const std::string dest = "decoder.pre_transformer.";
    map_linear(out, dest + "input_proj", "head.tr.in_w", c.latent_dim, hidden, "head.tr.in_b");
    map_linear(out, dest + "output_proj", "head.tr.out_w", hidden, c.latent_dim, "head.tr.out_b");
    out.map(dest + "norm.weight", "head.tr.norm", {hidden});
    for (int64_t i = 0; i < c.num_layers; ++i) {
        const auto src = "head.tr.layers." + std::to_string(i) + ".";
        const auto layer = dest + "layers." + std::to_string(i) + ".";
        out.map(layer + "input_layernorm.weight", src + "ln1", {hidden});
        out.map(layer + "post_attention_layernorm.weight", src + "ln2", {hidden});
        out.map(layer + "self_attn_layer_scale.scale", src + "ls1", {hidden});
        out.map(layer + "mlp_layer_scale.scale", src + "ls2", {hidden});
        map_linear(out, layer + "self_attn.o_proj", src + "wo", attention, hidden);
        map_linear(out, layer + "mlp.down_proj", src + "wd", inter, hidden);
        const auto split = [&](const std::string & weight, const std::vector<std::string> & names, int64_t width) {
            const int64_t total = width * static_cast<int64_t>(names.size());
            for (size_t index = 0; index < names.size(); ++index) {
                out.add(layer + names[index] + ".weight", {width, hidden}, [=](const auto & source) {
                    auto packed = source.require_f32(src + weight, {hidden, total});
                    Values result(width * hidden);
                    for (int64_t j = 0; j < width; ++j)
                        for (int64_t k = 0; k < hidden; ++k)
                            result[j * hidden + k] = packed[k * total + index * width + j];
                    return result;
                });
            }
        };
        split("wqkv", {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"}, attention);
        split("wgu", {"mlp.gate_proj", "mlp.up_proj"}, inter);
    }
}

void map_upsampling(CodecSource & out, const codecs::Qwen3AudioTokenizerDecoderConfig & c) {
    const auto latent = c.latent_dim;
    for (size_t i = 0; i < c.upsampling_ratios.size(); ++i) {
        const auto src = "head.up." + std::to_string(i) + ".";
        const auto dest = "decoder.upsample." + std::to_string(i);
        const auto stride = c.upsampling_ratios[i];
        out.add(dest + ".0.conv.weight", {latent, latent, stride}, [=](const auto & source) {
            auto packed = source.require_f32(src + "tw", {latent, stride * latent});
            Values result(packed.size());
            for (int64_t in = 0; in < latent; ++in)
                for (int64_t channel = 0; channel < latent; ++channel)
                    for (int64_t tap = 0; tap < stride; ++tap)
                        result[(in * latent + channel) * stride + tap] = packed[(in * stride + tap) * latent + channel];
            return result;
        });
        map_transpose_bias(out, dest + ".0.conv", src + "tb", latent, stride);
        out.add(dest + ".1.dwconv.conv.weight", {latent, 1, 7}, [=](const auto & source) {
            auto packed = source.require_f32(src + "dw_w", {7, latent});
            Values result(packed.size());
            for (int64_t i = 0; i < latent; ++i)
                for (int64_t tap = 0; tap < 7; ++tap) result[i * 7 + tap] = packed[tap * latent + i];
            return result;
        });
        out.map(dest + ".1.dwconv.conv.bias", src + "dw_b", {latent});
        out.map(dest + ".1.norm.weight", src + "ln_w", {latent});
        out.map(dest + ".1.norm.bias", src + "ln_b", {latent});
        out.map(dest + ".1.gamma", src + "gamma", {latent});
        map_linear(out, dest + ".1.pwconv1", src + "w1", latent, latent * 4, src + "b1");
        map_linear(out, dest + ".1.pwconv2", src + "w2", latent * 4, latent, src + "b2");
    }
}

void map_body(CodecSource & out, const codecs::Qwen3AudioTokenizerDecoderConfig & c) {
    auto in = c.decoder_dim;
    for (size_t i = 0; i < c.upsample_rates.size(); ++i) {
        const auto src = "body.blocks." + std::to_string(i) + ".";
        const auto dest = "decoder.decoder." + std::to_string(i + 1) + ".block.";
        const auto channels = in / 2;
        const auto rate = c.upsample_rates[i];
        map_snake(out, dest + "0", src + "snake", in);
        out.add(dest + "1.conv.weight", {in, channels, rate * 2}, [=](const auto & source) {
            const auto a = source.require_f32(src + "tw_a", {in, rate * channels});
            const auto b = source.require_f32(src + "tw_b", {in, rate * channels});
            Values result(a.size() * 2);
            for (int64_t j = 0; j < in; ++j) {
                for (int64_t k = 0; k < channels; ++k) {
                    for (int64_t tap = 0; tap < rate; ++tap) {
                        const auto offset = (j * channels + k) * rate * 2 + tap;
                        const auto index = (j * rate + tap) * channels + k;
                        result[offset] = a[index];
                        result[offset + rate] = b[index];
                    }
                }
            }
            return result;
        });
        map_transpose_bias(out, dest + "1.conv", src + "tb", channels, rate);
        for (int j = 0; j < 3; ++j) {
            const auto r = src + "res." + std::to_string(j) + ".";
            const auto unit = dest + std::to_string(j + 2) + ".";
            map_snake(out, unit + "act1", r + "s1", channels);
            map_snake(out, unit + "act2", r + "s2", channels);
            map_conv(out, unit + "conv1.conv", r + "c1", channels, channels, 7, false);
            out.add(unit + "conv2.conv.weight", {channels, channels, 1}, [=](const auto & source) {
                auto matrix = source.require_f32(r + "w2", {channels, channels});
                for (int64_t j = 0; j < channels; ++j)
                    for (int64_t k = 0; k < j; ++k) std::swap(matrix[j * channels + k], matrix[k * channels + j]);
                return matrix;
            });
            out.map(unit + "conv2.conv.bias", r + "b2", {channels});
        }
        in = channels;
    }
    map_snake(out, "decoder.decoder.5", "body.snake_out", in);
    out.add("decoder.decoder.6.conv.weight", {1, in, 7}, [=](const auto & source) {
        return source.require_f32("body.conv_out.w", {in, 7});
    });
    out.add("decoder.decoder.6.conv.bias", {1}, [](const auto & source) {
        auto bias = source.require_f32("body.conv_out.b");
        if (bias.size() != 1) throw std::runtime_error("Invalid Libra-TTS codec output bias");
        return bias;
    });
}

}  // namespace

CodecAssets bind_codec(std::shared_ptr<const assets::TensorSource> source, const io::json::Value & json) {
    codecs::Qwen3AudioTokenizerDecoderConfig c;
    c.codebook_size = json.require("codebook_size").as_i64();
    c.hidden_size = json.require("hidden_size").as_i64();
    c.num_layers = json.require("num_hidden_layers").as_i64();
    c.num_heads = c.num_kv_heads = json.require("num_attention_heads").as_i64();
    c.head_dim = json.require("head_dim").as_i64();
    c.intermediate_size = json.require("intermediate_size").as_i64();
    c.num_quantizers = json.require("num_quantizers").as_i64();
    c.sliding_window = json.require("sliding_window").as_i64();
    c.rms_norm_eps = json.require("rms_norm_eps").as_f32();
    c.rope_theta = json.require("rope_theta").as_f32();
    for (const auto & v : json.require("upsample_rates").as_array()) c.upsample_rates.push_back(v.as_i64());
    for (const auto & v : json.require("upsampling_ratios").as_array()) c.upsampling_ratios.push_back(v.as_i64());
    if (c.upsample_rates != Shape{8, 5, 4, 3} || c.upsampling_ratios != Shape{2, 2} ||
        c.num_quantizers < 2 || c.codebook_size <= 0 || c.hidden_size <= 0 || c.num_layers <= 0 ||
        c.num_heads <= 0 || c.head_dim <= 0 || c.intermediate_size <= 0 || c.sliding_window <= 0) {
        throw std::runtime_error("Unsupported Libra-TTS codec configuration");
    }
    c.codebook_dim = source->require_metadata("head.proj_first").shape.at(0) * 2;
    c.latent_dim = source->require_metadata("head.pre_conv.w").shape.at(0);
    c.decoder_dim = source->require_metadata("head.conv0.w").shape.at(0);
    if (c.codebook_dim <= 0 || c.latent_dim <= 0 || c.decoder_dim < 16 || c.decoder_dim % 16 != 0) {
        throw std::runtime_error("Invalid Libra-TTS codec dimensions");
    }
    auto out = std::make_shared<CodecSource>(std::move(source));
    map_codebooks(*out, c);
    map_conv(*out, "decoder.pre_conv.conv", "head.pre_conv", c.hidden_size, c.latent_dim, 3, true);
    map_transformer(*out, c);
    map_upsampling(*out, c);
    map_conv(*out, "decoder.decoder.0.conv", "head.conv0", c.latent_dim, c.decoder_dim, 7, true);
    map_body(*out, c);
    return {std::move(out), std::move(c)};
}

}  // namespace engine::community_models::libra_tts
