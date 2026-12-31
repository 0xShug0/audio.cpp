#include "engine/models/ace_music/decoder.h"

#include "engine/framework/audio/dsp.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#ifdef ENGINE_ACE_MUSIC_ANE
#include "ane/decoder.h"
#endif

#include <algorithm>
#include <array>
#include <stdexcept>

namespace engine::models::ace_music {
namespace {

using core::TensorShape;
using core::TensorValue;

constexpr std::array<std::array<int, 2>, 8> strides{{
    {1, 1}, {2, 2}, {2, 2}, {1, 2}, {1, 2}, {1, 4}, {1, 2}, {1, 2}}};

struct Block {
    TensorValue alpha, inverse_beta, bias;
    modules::Conv2dWeights conv, upsample, shortcut;
};

} // namespace

class Decoder::Impl {
public:
    core::ExecutionContext & execution;
    std::shared_ptr<const Assets> assets;
    DecoderImpl implementation;
    bool direct_output_conv;
    bool implicit_gemm;
    bool stage_release;
    core::BackendWeightStore store;
    modules::LinearWeights bottleneck_first, bottleneck_second, bottleneck_shortcut;
    TensorValue alpha, inverse_beta, second_alpha, second_inverse_beta;
    std::array<Block, 8> blocks;
    modules::Conv2dWeights output;
    std::unique_ptr<core::PreparedGraph> graph;
    TensorValue input;
    std::array<TensorValue, 2> spectrum;
    int64_t graph_frames = 0;
    int64_t tile_frames;
#ifdef ENGINE_ACE_MUSIC_ANE
    std::unique_ptr<AneDecoder> ane_decoder;
#endif
    audio::STFTConfig stft;
    std::vector<float> window;

    Impl(core::ExecutionContext & e, std::shared_ptr<const Assets> a, DecoderImpl selected, int64_t requested_frames,
         bool selected_direct_output_conv, assets::TensorStorageType storage, bool selected_implicit_gemm, bool staged)
        : execution(e), assets(std::move(a)), implementation(selected), direct_output_conv(selected_direct_output_conv),
          implicit_gemm(selected == DecoderImpl::Ggml && selected_implicit_gemm), stage_release(staged),
          store(e.backend(), e.backend_type(), "ace_music.decoder.weights", 2 * 1024 * 1024) {
        if (direct_output_conv && (e.backend_type() != core::BackendType::Cuda || selected != DecoderImpl::Ggml))
            throw std::invalid_argument("ACE Music vae_direct_output_conv=true requires CUDA and exec_plan.vae.impl=ggml");
        tile_frames = requested_frames ? requested_frames : assets->decoder_chunk_frames;
        if (tile_frames <= assets->decoder_chunk_overlap || tile_frames > assets->decoder_chunk_frames)
            throw std::invalid_argument("ACE Music vae_tile_frames must exceed the decoder overlap and not exceed its checkpoint chunk_frames");
        if (implementation == DecoderImpl::Cudnn) {
            if (e.backend_type() != core::BackendType::Cuda)
                throw std::invalid_argument("ACE Music decoder=cudnn requires the CUDA backend");
#ifndef GGML_CUDA_CUDNN_CONV2D
            throw std::runtime_error("ACE Music decoder=cudnn requires a build with GGML_CUDA_CUDNN_CONV2D=ON");
#endif
        }
        if (storage != assets::TensorStorageType::Native && storage != assets::TensorStorageType::F16 &&
            storage != assets::TensorStorageType::F32)
            throw std::invalid_argument("ACE Music vae_weight_type must be native, f16 or f32");
        if (implementation == DecoderImpl::Cudnn && assets::resolve_tensor_storage_type(
                *assets->decoder, "output.weight", storage) != assets::TensorStorageType::F16)
            throw std::invalid_argument("ACE Music cuDNN decoder requires vae_weight_type=f16 or native F16 weights; use exec_plan.vae.impl=ggml for F32");
        if (implementation == DecoderImpl::Ane && storage == assets::TensorStorageType::F32)
            throw std::invalid_argument("ACE Music ANE decoder requires FP16 weights; use exec_plan.vae.impl=ggml for vae_weight_type=f32");
        stft.n_fft = stft.win_length = assets->fft_size;
        stft.hop_length = assets->hop_size;
        stft.center = true;
        stft.family = audio::STFTFamily::PeriodicF32;
        window = audio::get_cached_stft_window(stft);
#ifdef ENGINE_ACE_MUSIC_ANE
        if (implementation == DecoderImpl::Ane) {
            if (e.backend_type() != core::BackendType::Metal)
                throw std::invalid_argument("ACE Music decoder=ane requires Metal");
            ane_decoder = std::make_unique<AneDecoder>(*assets);
            return;
        }
#else
        if (implementation == DecoderImpl::Ane)
            throw std::invalid_argument("ACE Music decoder=ane requires a build with ANE support");
#endif
        const auto & source = *assets->decoder;
        const auto tensor = [&](const std::string & name) {
            return store.load_tensor(source, name, assets::TensorStorageType::Native,
                                     source.require_metadata(name).shape);
        };
        const auto linear = [&](const std::string & name) {
            const auto shape = source.require_metadata(name + ".weight").shape;
            return modules::binding::linear_from_source(store, source, name, storage,
                                                        shape[0], shape[1], true);
        };
        const auto convolution = [&](const std::string & name, bool bias) {
            modules::Conv2dWeights weights;
            weights.weight = store.load_tensor(source, name + ".weight", storage,
                                               source.require_metadata(name + ".weight").shape);
            if (bias)
                weights.bias = tensor(name + ".bias");
            return weights;
        };
        alpha = tensor("bottleneck.act.alpha");
        inverse_beta = tensor("bottleneck.act.inverse_beta");
        second_alpha = tensor("bottleneck.act2.alpha");
        second_inverse_beta = tensor("bottleneck.act2.inverse_beta");
        bottleneck_first = linear("bottleneck.conv1");
        bottleneck_second = linear("bottleneck.conv2");
        bottleneck_shortcut = linear("bottleneck.shortcut");
        for (size_t i = 0; i < blocks.size(); ++i) {
            auto & block = blocks[i];
            const auto prefix = "block." + std::to_string(i);
            block.alpha = tensor(prefix + ".alpha");
            block.inverse_beta = tensor(prefix + ".inverse_beta");
            block.bias = tensor(prefix + ".bias");
            block.conv = convolution(prefix + ".conv1", true);
            block.upsample = convolution(prefix + ".upsample", false);
            block.shortcut = convolution(prefix + ".shortcut", false);
        }
        output = convolution("output", true);
        store.upload();
    }

    TensorValue convolve(core::ModuleBuildContext & ctx, TensorValue x,
                         const modules::Conv2dWeights & weights, int padding) {
        modules::Conv2dConfig config;
        const auto & shape = weights.weight.shape;
        config.out_channels = shape.dims[0];
        config.in_channels = shape.dims[1];
        config.kernel_height = shape.dims[2];
        config.kernel_width = shape.dims[3];
        config.padding_height = config.padding_width = padding;
        config.use_bias = weights.bias.has_value();
        config.cuda_cudnn = implementation == DecoderImpl::Cudnn;
        config.implicit_gemm = implicit_gemm;
        if (direct_output_conv && weights.weight.tensor == output.weight.tensor) {
            config.impl = modules::Conv2dImpl::Direct;
            // Match the standard im2col path's activation rounding to weight precision.
            x = core::wrap_tensor(ggml_cast(ctx.ggml, ggml_cast(ctx.ggml, x.tensor,
                weights.weight.type), GGML_TYPE_F32), x.shape, GGML_TYPE_F32);
            return modules::Conv2dModule(config).build(ctx, x, weights);
        }
        const modules::Conv2dModule convolution(config);
        const bool webgpu = ctx.backend_type == core::BackendType::WebGPU;
        if (!config.cuda_cudnn && !convolution.uses_implicit_gemm(ctx.backend_type, x.type, weights.weight.type) &&
            config.stride_height == 1 && config.dilation_height == 1 &&
            (core::uses_ggml_cuda_or_hip_backend(ctx.backend_type) || ctx.backend_type == core::BackendType::Vulkan ||
             ctx.backend_type == core::BackendType::Metal || ctx.backend_type == core::BackendType::Sycl || webgpu)) {
            // Bound im2col storage without changing the decoder's audio windows. WebGPU rejects
            // bindings above maxStorageBufferBindingSize, and the late decoder blocks otherwise
            // ask for multi-gigabyte columns tensors.
            const int64_t column_budget = webgpu ? 512LL * 1024 * 1024 : 256LL * 1024 * 1024;
            const auto row_bytes = x.shape.dims[3] * config.in_channels *
                config.kernel_height * config.kernel_width * ggml_type_size(weights.weight.type);
            const auto rows = std::max<int64_t>(1, column_budget / row_bytes);
            if (rows < x.shape.dims[2]) {
                const auto frames = x.shape.dims[2];
                const auto kernel_height = config.kernel_height;
                config.padding_height = 0;
                const modules::Conv2dModule tiled(config);
                TensorValue result;
                for (int64_t start = 0; start < frames; start += rows) {
                    const auto end = std::min(start + rows, frames);
                    const auto first = std::max<int64_t>(0, start - padding);
                    const auto last = std::min(frames, end + kernel_height - 1 - padding);
                    auto tile = modules::SliceModule({2, first, last - first}).build(ctx, x);
                    const auto before = std::max<int64_t>(0, padding - start);
                    const auto after = std::max<int64_t>(0, end + kernel_height - 1 - padding - frames);
                    if (before || after) {
                        tile.shape.dims[2] += before + after;
                        tile = core::wrap_tensor(ggml_pad_ext(ctx.ggml, tile.tensor, 0, 0,
                            before, after, 0, 0, 0, 0), tile.shape, tile.type);
                    }
                    tile = tiled.build(ctx, tile, weights);
                    result = result.valid() ? modules::ConcatModule({2}).build(ctx, result, tile) : tile;
                }
                return result;
            }
        }
        return convolution.build(ctx, x, weights);
    }

    // The release stores the already-folded Snake factors, including inverse
    // beta. Applying them directly avoids undoing and repeating that transform.
    ggml_tensor * snake(ggml_context * ctx, ggml_tensor * x, ggml_tensor * a, ggml_tensor * b) {
        auto * wave = ggml_sin(ctx, ggml_mul(ctx, x, a));
        return ggml_add(ctx, x, ggml_mul(ctx, ggml_sqr(ctx, wave), b));
    }

    TensorValue block(core::ModuleBuildContext & ctx, TensorValue x, size_t index) {
        const auto & weights = blocks[index];
        const auto time_stride = strides[index][0], frequency_stride = strides[index][1];
        const auto time = x.tensor->ne[1] * time_stride, frequency = x.tensor->ne[0] * frequency_stride;
        auto shortcut = convolve(ctx, x, weights.shortcut, 0);
        if (time_stride > 1 || frequency_stride > 1)
            shortcut = core::wrap_tensor(ggml_interpolate(ctx.ggml, shortcut.tensor, frequency, time,
                shortcut.tensor->ne[2], 1, GGML_SCALE_MODE_NEAREST),
                TensorShape::from_dims({1, shortcut.tensor->ne[2], time, frequency}), GGML_TYPE_F32);
        x = core::wrap_tensor(snake(ctx.ggml, x.tensor, weights.alpha.tensor, weights.inverse_beta.tensor),
                              x.shape, GGML_TYPE_F32);
        x = convolve(ctx, x, weights.conv, 1);
        x = core::wrap_tensor(snake(ctx.ggml, x.tensor, weights.alpha.tensor, weights.inverse_beta.tensor),
                              x.shape, GGML_TYPE_F32);
        x = convolve(ctx, x, weights.upsample, 1);
        auto * y = x.tensor;
        // Phase-packed transposed convolution: interleave frequency, then time.
        if (frequency_stride > 1) {
            y = ggml_reshape_4d(ctx.ggml, y, y->ne[0], y->ne[1], frequency_stride,
                                y->ne[2] / frequency_stride);
            y = ggml_cont(ctx.ggml, ggml_permute(ctx.ggml, y, 1, 2, 0, 3));
            y = ggml_reshape_3d(ctx.ggml, y, y->ne[0] * y->ne[1], y->ne[2], y->ne[3]);
        }
        if (time_stride > 1) {
            y = ggml_reshape_4d(ctx.ggml, y, y->ne[0], y->ne[1], time_stride, y->ne[2] / time_stride);
            y = ggml_cont(ctx.ggml, ggml_permute(ctx.ggml, y, 0, 2, 1, 3));
            y = ggml_reshape_3d(ctx.ggml, y, y->ne[0], y->ne[1] * y->ne[2], y->ne[3]);
        }
        const auto channels = y->ne[2];
        if (time_stride > 1 || frequency_stride > 1) {
            const size_t offset = (frequency_stride > 1 ? frequency_stride / 2 : 0) * y->nb[0] +
                                  (time_stride > 1 ? time_stride / 2 : 0) * y->nb[1];
            y = ggml_view_4d(ctx.ggml, y, frequency, time, channels, 1,
                            y->nb[1], y->nb[2], y->nb[3], offset);
        }
        y = ggml_add(ctx.ggml, y, shortcut.tensor);
        y = ggml_add(ctx.ggml, y, ggml_reshape_4d(ctx.ggml, weights.bias.tensor, 1, 1, channels, 1));
        return core::wrap_tensor(y, TensorShape::from_dims({1, channels, time, frequency}), GGML_TYPE_F32);
    }

    void prepare(int64_t frames) {
        if (graph && graph_frames == frames) {
            if (!graph->allocated()) graph->allocate_releasable();
            return;
        }
        graph.reset();
        graph_frames = frames;
        graph = std::make_unique<core::PreparedGraph>(execution,
            core::PreparedGraphConfig{"ace_music.decoder", 8 * 1024 * 1024, 8192});
        auto & ctx = graph->build_context();
        input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({frames, assets->latent_channels}));
        ggml_set_input(input.tensor);
        const auto project = [&](TensorValue x, const modules::LinearWeights & weights) {
            return modules::LinearModule({weights.weight.shape.dims[1], weights.weight.shape.dims[0], true})
                .build(ctx, x, weights);
        };
        const auto shortcut = project(input, bottleneck_shortcut);
        auto x = core::wrap_tensor(snake(ctx.ggml, input.tensor, alpha.tensor, inverse_beta.tensor),
                                  input.shape, GGML_TYPE_F32);
        x = project(x, bottleneck_first);
        x = core::wrap_tensor(snake(ctx.ggml, x.tensor, second_alpha.tensor, second_inverse_beta.tensor),
                              x.shape, GGML_TYPE_F32);
        x = project(x, bottleneck_second);
        auto * z = ggml_add(ctx.ggml, x.tensor, shortcut.tensor);
        z = ggml_reshape_3d(ctx.ggml, z, 8, z->ne[0] / 8, frames);
        z = ggml_cont(ctx.ggml, ggml_permute(ctx.ggml, z, 0, 2, 1, 3));
        x = block(ctx, core::wrap_tensor(z, TensorShape::from_dims({1, z->ne[2], frames, 8}), GGML_TYPE_F32), 0);
        const auto half = x.tensor->ne[2] / 2;
        for (size_t side = 0; side < spectrum.size(); ++side) {
            auto * y = ggml_cont(ctx.ggml, ggml_view_4d(ctx.ggml, x.tensor, x.tensor->ne[0], x.tensor->ne[1],
                half, 1, x.tensor->nb[1], x.tensor->nb[2], x.tensor->nb[3], side * half * x.tensor->nb[2]));
            auto stream = core::wrap_tensor(y, TensorShape::from_dims({1, half, frames, 8}), GGML_TYPE_F32);
            for (size_t i = 1; i < blocks.size(); ++i)
                stream = block(ctx, stream, i);
            spectrum[side] = convolve(ctx, stream, output, 3);
            ggml_set_output(spectrum[side].tensor);
            ggml_build_forward_expand(graph->graph(), spectrum[side].tensor);
        }
        if (stage_release) graph->allocate_releasable();
        else graph->allocate();
    }

    std::vector<float> decode_chunk(const float * latent, int64_t frames) {
        std::array<std::vector<float>, 2> ane_spectra;
#ifdef ENGINE_ACE_MUSIC_ANE
        if (ane_decoder) {
            ane_spectra = ane_decoder->spectrum(latent, frames);
        } else
#endif
        {
            prepare(frames);
            core::write_tensor_f32(input, latent, static_cast<size_t>(frames * assets->latent_channels));
            graph->compute();
        }
        const auto bins = assets->fft_size / 2;
        const auto steps = ane_spectra[0].empty() ? spectrum[0].tensor->ne[1] :
            static_cast<int64_t>(ane_spectra[0].size()) / (2 * bins);
        const auto samples = frames * assets->samples_per_latent;
        std::vector<float> stereo(static_cast<size_t>(2 * samples));
        std::vector<float> complex(static_cast<size_t>(2 * (bins + 1) * steps), 0);
        for (size_t side = 0; side < spectrum.size(); ++side) {
            const auto values = ane_spectra[side].empty() ? core::read_tensor_f32(spectrum[side].tensor) :
                std::move(ane_spectra[side]);
            for (int64_t f = 0; f < bins; ++f)
                for (int64_t t = 0; t < steps; ++t) {
                    const auto destination = static_cast<size_t>(2 * (f * steps + t));
                    complex[destination] = values[static_cast<size_t>(t * bins + f)];
                    complex[destination + 1] = values[static_cast<size_t>((steps + t) * bins + f)];
                }
            const auto waveform = audio::ISTFT().compute(complex, window, 1, bins + 1, steps,
                samples + assets->hop_size / 2, stft, execution.config().threads);
            for (int64_t i = 0; i < samples; ++i)
                stereo[static_cast<size_t>(2 * i + side)] = waveform.values[static_cast<size_t>(i)];
        }
        return stereo;
    }

    void decode(const std::vector<float> & latent, int64_t start_sample,
                const std::function<void(const std::vector<float> &)> & emit) {
        if (latent.size() % static_cast<size_t>(assets->latent_channels))
            throw std::invalid_argument("ACE Music decoder latent size is not frame-aligned");
        const auto total = static_cast<int64_t>(latent.size()) / assets->latent_channels;
        const auto spl = assets->samples_per_latent;
        if (start_sample < 0 || start_sample > total * spl)
            throw std::invalid_argument("ACE Music decoder start_sample is outside the latent window");
        if (start_sample == total * spl)
            return;
        const auto last = std::max<int64_t>(0, total - tile_frames);
        const auto stride = tile_frames - assets->decoder_chunk_overlap;
        int64_t position = start_sample;
        for (int64_t start = 0;; start = std::min(last, start + stride)) {
            const auto end = std::min(total, start + tile_frames);
            const auto stable_end = start == last ? end : end - assets->decoder_chunk_overlap / 2;
            if (stable_end * spl > position) {
                const auto pcm = decode_chunk(latent.data() + start * assets->latent_channels, end - start);
                const auto begin = 2 * (position - start * spl), finish = 2 * (stable_end - start) * spl;
                emit(std::vector<float>(pcm.begin() + begin, pcm.begin() + finish));
                position = stable_end * spl;
            }
            if (start == last)
                break;
        }
    }
};

Decoder::Decoder(core::ExecutionContext & execution, std::shared_ptr<const Assets> assets, DecoderImpl implementation,
                 int64_t tile_frames, bool direct_output_conv, assets::TensorStorageType storage, bool implicit_gemm, bool stage_release)
    : impl_(std::make_unique<Impl>(execution, std::move(assets), implementation, tile_frames, direct_output_conv, storage, implicit_gemm, stage_release)) {}
Decoder::~Decoder() = default;
void Decoder::release_buffers() {
    if (!impl_->stage_release) throw std::logic_error("ACE Music stage release was not enabled");
    if (impl_->graph && impl_->graph->allocated()) impl_->graph->release_buffers();
}
void Decoder::decode(const std::vector<float> & latent, int64_t start_sample,
                     const std::function<void(const std::vector<float> &)> & emit) {
    impl_->decode(latent, start_sample, emit);
}

} // namespace engine::models::ace_music
