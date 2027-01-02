#include "engine/community_models/kartoffel_tinyvoca/vocoder.h"
#include "engine/framework/audio/fft.h"
#include "engine/framework/audio/istft_graph.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/graph_workspace.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <unordered_map>

namespace engine::community_models::kartoffel_tinyvoca {
namespace {

ggml_tensor * fast_snake_beta(
    ggml_context * ctx,
    ggml_tensor * x,      // [T, C]
    ggml_tensor * alpha,  // [1, C]
    ggml_tensor * beta) { // [1, C]
    ggml_tensor * a = ggml_exp(ctx, ggml_clamp(ctx, alpha, -4.0f, 4.0f));
    ggml_tensor * b_inv = ggml_exp(ctx, ggml_neg(ctx, ggml_clamp(ctx, beta, -4.0f, 4.0f)));
    ggml_tensor * s = ggml_sin(ctx, ggml_mul(ctx, x, a));
    return ggml_add(ctx, x, ggml_mul(ctx, ggml_sqr(ctx, s), b_inv));
}

std::vector<float> hann_window(int32_t n_fft) {
    std::vector<float> w(n_fft);
    for (int32_t i = 0; i < n_fft; ++i) {
        w[i] = 0.5f * (1.0f - std::cos(2.0f * static_cast<float>(M_PI) * static_cast<float>(i) / static_cast<float>(n_fft)));
    }
    return w;
}

} // namespace

class Vocoder::Impl {
public:
    Impl(const ModelAssets & assets, core::ExecutionContext & ctx)
        : assets_(assets),
          ctx_(ctx),
          weights_(ctx.backend(), ctx.backend_type(), "kartoffel_tinyvoca_vocoder", 64 * 1024 * 1024) {
        for (const auto & info : assets_.weights->tensors()) {
            if (info.name.rfind("vocoder.", 0) != 0) {
                continue;
            }
            const bool force_f32 = info.name.rfind("vocoder.ups.", 0) == 0 ||
                                   info.name.find(".alpha") != std::string::npos ||
                                   info.name.find(".beta") != std::string::npos ||
                                   info.name.find(".bias") != std::string::npos;
            const auto stype = force_f32 ? assets::TensorStorageType::F32 : assets::TensorStorageType::Native;
            ggml_tensor * t = weights_.load_tensor(*assets_.weights, info.name, stype, info.shape).tensor;
            w_.emplace(info.name, t);
        }
        weights_.upload();
        // Cache tiny merge weights on host for FastSineGen
        const auto & vc = assets_.config.vocoder;
        merge_w_.resize(vc.harmonics + 1, 0.0f);
        if (auto it = w_.find("vocoder.sine.merge.weight"); it != w_.end()) {
            ggml_backend_tensor_get(it->second, merge_w_.data(), 0, merge_w_.size() * sizeof(float));
        }
        if (auto it = w_.find("vocoder.sine.merge.bias"); it != w_.end()) {
            ggml_backend_tensor_get(it->second, &merge_b_, 0, sizeof(float));
        }
    }

    std::vector<float> run(
        const std::vector<float> & mel,
        const std::vector<float> & f0,
        const std::vector<float> & uv_soft,
        int32_t num_frames,
        uint32_t seed,
        bool normalize) {
        const auto & cfg = assets_.config;
        const auto & vc = cfg.vocoder;
        const int32_t S = num_frames * cfg.hop;
        const int32_t T_har = S / vc.hop_istft;
        const int32_t n_bins = vc.n_fft / 2 + 1;
        const int32_t har_dim = vc.n_fft + 2;

        // 1. FastSineGen on CPU (float64 phase accumulation for drift-free pitch)
        std::vector<float> har(S, 0.0f);
        {
            std::vector<float> eg(num_frames, 0.0f);
            for (int32_t t = 0; t < num_frames; ++t) {
                float m_sum = 0.0f;
                for (int32_t c = 0; c < 80; ++c) m_sum += mel[static_cast<size_t>(t) * 80 + c];
                float m_mean = m_sum / 80.0f;
                eg[t] = 1.0f / (1.0f + std::exp(-((m_mean + 9.5f) * 1.5f)));
            }

            auto upsample_lin = [&](const std::vector<float> & src, float lo, float hi) {
                std::vector<float> dst(S);
                for (int32_t s = 0; s < S; ++s) {
                    float pos = static_cast<float>(s) / static_cast<float>(cfg.hop);
                    int32_t i0 = std::min(static_cast<int32_t>(pos), num_frames - 1);
                    int32_t i1 = std::min(i0 + 1, num_frames - 1);
                    float w = pos - static_cast<float>(i0);
                    float v = src[i0] * (1.0f - w) + src[i1] * w;
                    dst[s] = std::clamp(v, lo, hi);
                }
                return dst;
            };

            auto f0_up = upsample_lin(f0, 40.0f, 800.0f);
            auto uv_up = upsample_lin(uv_soft, 0.0f, 1.0f);
            auto eg_up = upsample_lin(eg, 0.0f, 1.0f);

            std::mt19937 rng(seed + 1);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            double phase_acc = 0.0;
            const double sr = static_cast<double>(cfg.sample_rate);
            const double two_pi = 2.0 * M_PI;
            const int32_t H = vc.harmonics + 1;

            for (int32_t s = 0; s < S; ++s) {
                double inc = std::fmod(static_cast<double>(f0_up[s]) / sr, 1.0);
                phase_acc += inc;
                float sum_sines = merge_b_;
                for (int32_t h = 1; h <= H; ++h) {
                    if (static_cast<double>(f0_up[s]) * h < 0.48 * sr) {
                        double p = std::fmod(phase_acc * h, 1.0);
                        float sine_val = static_cast<float>(std::sin(two_pi * p)) * vc.sine_amp * uv_up[s];
                        sum_sines += sine_val * merge_w_[h - 1];
                    }
                }
                float noise_amp = uv_up[s] * vc.noise_std + (1.0f - uv_up[s]) * (vc.sine_amp / 3.0f);
                float n1 = nd(rng) * noise_amp;
                har[s] = std::tanh(sum_sines + n1) * eg_up[s];
            }
        }

        // 2. STFT of har -> har_feat [T_har, har_dim]
        std::vector<float> har_feat(static_cast<size_t>(T_har) * har_dim, 0.0f);
        {
            const auto win = hann_window(vc.n_fft);
            const int32_t pad = vc.n_fft / 2;
            audio::RealFFTPlan fft_plan(vc.n_fft);
            std::vector<float> frame_buf(vc.n_fft, 0.0f);
            std::vector<std::complex<float>> fft_out(n_bins);
            for (int32_t t = 0; t < T_har; ++t) {
                int32_t center = t * vc.hop_istft;
                for (int32_t k = 0; k < vc.n_fft; ++k) {
                    int32_t idx = center - pad + k;
                    float val = (idx >= 0 && idx < S) ? har[idx] : 0.0f;
                    frame_buf[k] = val * win[k];
                }
                fft_plan.forward({static_cast<size_t>(vc.n_fft)}, {sizeof(float)}, {sizeof(std::complex<float>)}, 0,
                                 frame_buf.data(), fft_out.data());
                for (int32_t b = 0; b < n_bins; ++b) {
                    har_feat[static_cast<size_t>(b) * T_har + t] = fft_out[b].real();
                    har_feat[static_cast<size_t>(n_bins + b) * T_har + t] = fft_out[b].imag();
                }
            }
        }

        // 3. Neural Vocoder Graph on HIP / CPU
        std::vector<float> mel_norm_t(static_cast<size_t>(num_frames) * 80);
        for (int32_t t = 0; t < num_frames; ++t) {
            for (int32_t c = 0; c < 80; ++c) {
                mel_norm_t[static_cast<size_t>(c) * num_frames + t] = (mel[static_cast<size_t>(t) * 80 + c] + 5.0f) / 5.0f;
            }
        }

        std::vector<float> conv_post_out(static_cast<size_t>(T_har) * 3 * n_bins);
        {
            std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx_guard(
                ggml_init({ggml_tensor_overhead() * 4096 + ggml_graph_overhead(), nullptr, true}), ggml_free);
            ggml_context * gctx = gctx_guard.get();
            core::GraphWorkspace ws(ctx_.backend());

            ggml_tensor * t_mel = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, num_frames, 80);
            ggml_tensor * t_har = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, T_har, har_dim);

            auto conv1d_b = [&](ggml_tensor * x, const std::string & pfx, int32_t stride, int32_t pad, int32_t dil, int64_t out_ch) {
                ggml_tensor * y = ggml_conv_1d(gctx, w_.at(pfx + ".weight"), x, stride, pad, dil);
                if (auto it = w_.find(pfx + ".bias"); it != w_.end()) {
                    y = ggml_add(gctx, y, ggml_reshape_2d(gctx, it->second, 1, out_ch));
                }
                return y;
            };

            ggml_tensor * x = conv1d_b(t_mel, "vocoder.conv_pre", 1, 3, 1, vc.ch);
            int64_t cur_ch = vc.ch;
            for (size_t i = 0; i < vc.ups.size(); ++i) {
                int32_t u = vc.ups[i];
                int64_t nxt_ch = cur_ch / 2;
                x = ggml_leaky_relu(gctx, x, 0.1f, false);
                x = ggml_conv_transpose_1d(gctx, w_.at("vocoder.ups." + std::to_string(i) + ".weight"), x, u, 0, 1);
                x = ggml_cont(gctx, ggml_view_2d(gctx, x, x->ne[0] - u, nxt_ch, x->nb[1], static_cast<size_t>(u / 2) * x->nb[0]));
                if (auto it = w_.find("vocoder.ups." + std::to_string(i) + ".bias"); it != w_.end()) {
                    x = ggml_add(gctx, x, ggml_reshape_2d(gctx, it->second, 1, nxt_ch));
                }
                int32_t stride = 1;
                for (size_t j = i + 1; j < vc.ups.size(); ++j) stride *= vc.ups[j];
                ggml_tensor * nc = conv1d_b(t_har, "vocoder.noise_convs." + std::to_string(i),
                                            stride, stride > 1 ? stride / 2 : 0, 1, nxt_ch);
                x = ggml_add(gctx, x, nc);

                ggml_tensor * rb_sum = nullptr;
                for (size_t r = 0; r < vc.kernels.size(); ++r) {
                    int32_t k = vc.kernels[r];
                    ggml_tensor * xr = x;
                    const std::string rp = "vocoder.resblocks." + std::to_string(i) + "." + std::to_string(r);
                    for (size_t d_idx = 0; d_idx < vc.dilations.size(); ++d_idx) {
                        int32_t d = vc.dilations[d_idx];
                        std::string ds = std::to_string(d_idx);
                        ggml_tensor * h = fast_snake_beta(gctx, xr,
                            ggml_reshape_2d(gctx, w_.at(rp + ".acts1." + ds + ".alpha"), 1, nxt_ch),
                            ggml_reshape_2d(gctx, w_.at(rp + ".acts1." + ds + ".beta"), 1, nxt_ch));
                        h = conv1d_b(h, rp + ".convs1." + ds, 1, (k * d - d) / 2, d, nxt_ch);
                        h = fast_snake_beta(gctx, h,
                            ggml_reshape_2d(gctx, w_.at(rp + ".acts2." + ds + ".alpha"), 1, nxt_ch),
                            ggml_reshape_2d(gctx, w_.at(rp + ".acts2." + ds + ".beta"), 1, nxt_ch));
                        h = conv1d_b(h, rp + ".convs2." + ds, 1, (k - 1) / 2, 1, nxt_ch);
                        xr = ggml_add(gctx, xr, h);
                    }
                    rb_sum = rb_sum ? ggml_add(gctx, rb_sum, xr) : xr;
                }
                x = ggml_scale(gctx, rb_sum, 1.0f / static_cast<float>(vc.kernels.size()));
                cur_ch = nxt_ch;
            }

            x = fast_snake_beta(gctx, x,
                ggml_reshape_2d(gctx, w_.at("vocoder.act_post.alpha"), 1, cur_ch),
                ggml_reshape_2d(gctx, w_.at("vocoder.act_post.beta"), 1, cur_ch));
            x = conv1d_b(x, "vocoder.conv_post", 1, 3, 1, 3 * n_bins);

            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 8192, false);
            ggml_build_forward_expand(gf, x);
            ws.add(gf);
            ws.prepare();
            ggml_backend_tensor_set(t_mel, mel_norm_t.data(), 0, mel_norm_t.size() * sizeof(float));
            ggml_backend_tensor_set(t_har, har_feat.data(), 0, har_feat.size() * sizeof(float));
            ggml_backend_graph_compute(ctx_.backend(), gf);
            ggml_backend_tensor_get(x, conv_post_out.data(), 0, conv_post_out.size() * sizeof(float));
        }

        // 4. Magnitude/Phase reconstruction + iSTFT via HostLogMagnitudePhaseISTFT
        // Replicate-pad last frame by 1 to match F.pad(..., (0, 1), mode="replicate")
        const int32_t T_istft = T_har + 1;
        std::vector<float> lmp(static_cast<size_t>(T_istft) * 2 * n_bins, 0.0f);
        for (int32_t t = 0; t < T_istft; ++t) {
            int32_t src_t = std::min(t, T_har - 1);
            for (int32_t b = 0; b < n_bins; ++b) {
                float lm = std::clamp(conv_post_out[static_cast<size_t>(b) * T_har + src_t], -10.0f, 6.0f);
                float re = conv_post_out[static_cast<size_t>(n_bins + b) * T_har + src_t];
                float im = conv_post_out[static_cast<size_t>(2 * n_bins + b) * T_har + src_t];
                float phase = std::atan2(im, re);
                lmp[static_cast<size_t>(t) * 2 * n_bins + b] = lm;
                lmp[static_cast<size_t>(t) * 2 * n_bins + n_bins + b] = phase;
            }
        }

        audio::HostLogMagnitudePhaseISTFTConfig icfg;
        icfg.frames = T_istft;
        icfg.n_fft = vc.n_fft;
        icfg.hop_length = vc.hop_istft;
        icfg.out_dim = 2 * n_bins;
        audio::HostLogMagnitudePhaseISTFT istft(icfg);
        auto res = istft.compute(lmp, hann_window(vc.n_fft));

        if (normalize) {
            float peak = 0.0f;
            for (float v : res.audio) peak = std::max(peak, std::abs(v));
            if (peak > 1e-6f) {
                float scale = 0.92f / peak;
                for (float & v : res.audio) v *= scale;
            }
        }
        return res.audio;
    }

private:
    const ModelAssets & assets_;
    core::ExecutionContext & ctx_;
    core::BackendWeightStore weights_;
    std::unordered_map<std::string, ggml_tensor *> w_;
    std::vector<float> merge_w_;
    float merge_b_ = 0.0f;
};

Vocoder::Vocoder(const ModelAssets & assets, core::ExecutionContext & ctx)
    : impl_(std::make_unique<Impl>(assets, ctx)) {}

Vocoder::~Vocoder() = default;

std::vector<float> Vocoder::run(
    const std::vector<float> & mel,
    const std::vector<float> & f0,
    const std::vector<float> & uv_soft,
    int32_t num_frames,
    uint32_t seed,
    bool normalize) {
    return impl_->run(mel, f0, uv_soft, num_frames, seed, normalize);
}

} // namespace engine::community_models::kartoffel_tinyvoca
