#include "engine/community_models/kartoffel_tinyvoca/acoustic.h"
#include "engine/community_models/kartoffel_tinyvoca/frontend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/graph_workspace.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <unordered_map>

namespace engine::community_models::kartoffel_tinyvoca {
namespace {

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps = 1e-6f) {
    ggml_tensor * n = ggml_rms_norm(ctx, x, eps);
    return ggml_mul(ctx, n, w);
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b = nullptr) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) {
        y = ggml_add(ctx, y, b);
    }
    return y;
}

ggml_tensor * rope_attention(
    ggml_context * ctx,
    ggml_tensor * x,       // [C, T]
    ggml_tensor * w_qkv,   // [C, 3*C]
    ggml_tensor * w_out,   // [C, C]
    ggml_tensor * pos,     // [T] int32
    int32_t heads,
    int32_t head_dim) {
    const int64_t C = x->ne[0];
    const int64_t T = x->ne[1];

    ggml_tensor * qkv = ggml_mul_mat(ctx, w_qkv, x); // [3*C, T]
    ggml_tensor * q = ggml_cont(ctx, ggml_view_2d(ctx, qkv, C, T, qkv->nb[1], 0));
    ggml_tensor * k = ggml_cont(ctx, ggml_view_2d(ctx, qkv, C, T, qkv->nb[1], static_cast<size_t>(C) * qkv->nb[0]));
    ggml_tensor * v = ggml_cont(ctx, ggml_view_2d(ctx, qkv, C, T, qkv->nb[1], static_cast<size_t>(2 * C) * qkv->nb[0]));

    q = ggml_reshape_3d(ctx, q, head_dim, heads, T);
    k = ggml_reshape_3d(ctx, k, head_dim, heads, T);
    v = ggml_reshape_3d(ctx, v, head_dim, heads, T);

    // NEOX half-split RoPE (mode 2)
    q = ggml_rope_ext(ctx, q, pos, nullptr, head_dim, 2, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, pos, nullptr, head_dim, 2, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    // [head_dim, T, heads]
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));
    k = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
    // [T, head_dim, heads] for V
    v = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));

    ggml_tensor * kq = ggml_mul_mat(ctx, k, q); // [T, T, heads]
    kq = ggml_scale(ctx, kq, 1.0f / std::sqrt(static_cast<float>(head_dim)));
    ggml_tensor * probs = ggml_soft_max(ctx, kq);
    ggml_tensor * attn = ggml_mul_mat(ctx, v, probs); // [head_dim, T, heads]
    attn = ggml_cont(ctx, ggml_permute(ctx, attn, 0, 2, 1, 3)); // [head_dim, heads, T]
    attn = ggml_reshape_2d(ctx, attn, C, T);
    return ggml_mul_mat(ctx, w_out, attn);
}

} // namespace

class AcousticEngine::Impl {
public:
    Impl(const ModelAssets & assets, core::ExecutionContext & ctx)
        : assets_(assets),
          ctx_(ctx),
          weights_(ctx.backend(), ctx.backend_type(), "kartoffel_tinyvoca_acoustic", 64 * 1024 * 1024) {
        for (const auto & info : assets_.weights->tensors()) {
            // Load all non-vocoder tensors onto the target backend (HIP or CPU)
            if (info.name.rfind("vocoder.", 0) == 0) {
                continue;
            }
            ggml_tensor * t = weights_.load_tensor(*assets_.weights, info.name, assets::TensorStorageType::Native, info.shape).tensor;
            w_.emplace(info.name, t);
        }
        weights_.upload();
    }

    AcousticOutput run(
        const std::vector<int32_t> & tokens,
        const std::vector<int32_t> & stress,
        int32_t speaker_id,
        int32_t emotion_id,
        float emotion_scale,
        int32_t flow_steps,
        uint32_t seed) {
        const auto & cfg = assets_.config;
        const int32_t T_tok = static_cast<int32_t>(tokens.size());
        const int32_t dim = cfg.dim;
        const int32_t head_dim = dim / cfg.heads;

        // 1. Run Stage A: Style + Encoder + Duration Predictor
        std::vector<float> style_vec(dim);
        std::vector<float> enc_hidden(static_cast<size_t>(dim) * T_tok);
        std::vector<float> dur_logits(static_cast<size_t>(2) * T_tok);

        {
            std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx_guard(
                ggml_init({ggml_tensor_overhead() * 4096 + ggml_graph_overhead(), nullptr, true}), ggml_free);
            ggml_context * gctx = gctx_guard.get();
            core::GraphWorkspace ws(ctx_.backend());

            ggml_tensor * t_tok = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T_tok);
            ggml_tensor * t_str = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T_tok);
            ggml_tensor * t_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T_tok);
            ggml_tensor * t_sp  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
            ggml_tensor * t_emo = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
            ggml_tensor * t_emo0 = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
            ggml_tensor * t_ones = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);

            auto add_one = [&](ggml_tensor * v) {
                return ggml_add(gctx, v, t_ones);
            };

            // Style: style_mlp(voices(sp)) + emotion_scale * (emotion_mlp(emotion_emb(emo)) - emotion_mlp(emotion_emb(0)))
            ggml_tensor * sp_emb = ggml_get_rows(gctx, w_.at("voices.weight"), t_sp);
            ggml_tensor * base_style = linear(gctx,
                ggml_silu(gctx, linear(gctx, sp_emb, w_.at("style_mlp.0.weight"), w_.at("style_mlp.0.bias"))),
                w_.at("style_mlp.2.weight"), w_.at("style_mlp.2.bias"));

            ggml_tensor * emo_e = ggml_get_rows(gctx, w_.at("emotion_emb.weight"), t_emo);
            ggml_tensor * emo_0 = ggml_get_rows(gctx, w_.at("emotion_emb.weight"), t_emo0);
            ggml_tensor * emo_h = linear(gctx,
                ggml_silu(gctx, linear(gctx, emo_e, w_.at("emotion_mlp.0.weight"), w_.at("emotion_mlp.0.bias"))),
                w_.at("emotion_mlp.2.weight"), w_.at("emotion_mlp.2.bias"));
            ggml_tensor * emo_h0 = linear(gctx,
                ggml_silu(gctx, linear(gctx, emo_0, w_.at("emotion_mlp.0.weight"), w_.at("emotion_mlp.0.bias"))),
                w_.at("emotion_mlp.2.weight"), w_.at("emotion_mlp.2.bias"));
            ggml_tensor * delta = ggml_scale(gctx, ggml_sub(gctx, emo_h, emo_h0), emotion_scale);
            ggml_tensor * style = ggml_add(gctx, base_style, delta); // [dim, 1]

            // Token + Stress embeddings
            ggml_tensor * h = ggml_add(gctx,
                ggml_get_rows(gctx, w_.at("tokens.weight"), t_tok),
                ggml_get_rows(gctx, w_.at("stress.weight"), t_str)); // [dim, T_tok]

            // Helper for ConformerRoPEBlock
            auto run_conformer = [&](ggml_tensor * x, ggml_tensor * pos, const std::string & pfx) -> ggml_tensor * {
                ggml_tensor * ada = linear(gctx, style, w_.at(pfx + ".ada.weight"), w_.at(pfx + ".ada.bias"));
                auto sl = [&](int idx) {
                    return ggml_view_2d(gctx, ada, dim, 1, ada->nb[1], static_cast<size_t>(idx * dim) * ada->nb[0]);
                };
                ggml_tensor * h1 = ggml_add(gctx, ggml_mul(gctx, rms_norm(gctx, x, w_.at(pfx + ".norm1.weight")), add_one(sl(0))), sl(1));
                ggml_tensor * attn = rope_attention(gctx, h1, w_.at(pfx + ".attn.qkv.weight"), w_.at(pfx + ".attn.out.weight"), pos, cfg.heads, head_dim);
                x = ggml_add(gctx, x, ggml_mul(gctx, attn, add_one(sl(2))));

                // Depthwise Conv1d (k=7, pad=3) + SiLU + Pointwise Conv1d (k=1)
                ggml_tensor * n2 = ggml_cont(gctx, ggml_transpose(gctx, rms_norm(gctx, x, w_.at(pfx + ".norm2.weight")))); // [T, dim]
                ggml_tensor * dw = ggml_conv_1d_dw(gctx, w_.at(pfx + ".dw.weight"), n2, 1, 3, 1);
                if (auto it = w_.find(pfx + ".dw.bias"); it != w_.end()) {
                    dw = ggml_add(gctx, dw, ggml_reshape_2d(gctx, it->second, 1, dim));
                }
                dw = ggml_silu(gctx, dw);
                ggml_tensor * pw = ggml_conv_1d(gctx, w_.at(pfx + ".pw_c.weight"), dw, 1, 0, 1);
                if (auto it = w_.find(pfx + ".pw_c.bias"); it != w_.end()) {
                    pw = ggml_add(gctx, pw, ggml_reshape_2d(gctx, it->second, 1, dim));
                }
                x = ggml_add(gctx, x, ggml_cont(gctx, ggml_transpose(gctx, pw)));

                // SwiGLU FFN
                ggml_tensor * hf = ggml_add(gctx, ggml_mul(gctx, rms_norm(gctx, x, w_.at(pfx + ".norm3.weight")), add_one(sl(3))), sl(4));
                ggml_tensor * ab = ggml_mul_mat(gctx, w_.at(pfx + ".w12.weight"), hf); // [2*hidden, T]
                const int64_t hid = ab->ne[0] / 2;
                ggml_tensor * a = ggml_cont(gctx, ggml_view_2d(gctx, ab, hid, ab->ne[1], ab->nb[1], 0));
                ggml_tensor * b = ggml_cont(gctx, ggml_view_2d(gctx, ab, hid, ab->ne[1], ab->nb[1], static_cast<size_t>(hid) * ab->nb[0]));
                ggml_tensor * ffn = ggml_mul_mat(gctx, w_.at(pfx + ".w3.weight"), ggml_mul(gctx, ggml_silu(gctx, a), b));
                return ggml_add(gctx, x, ggml_mul(gctx, ffn, add_one(sl(5))));
            };

            for (int l = 0; l < cfg.enc_layers; ++l) {
                h = run_conformer(h, t_pos, "encoder." + std::to_string(l));
            }

            // ConvNeXtV2AdaBlock helper (x is [T, C] in Conv1d layout)
            auto run_convnext = [&](ggml_tensor * xc, int64_t c_dim, int32_t k, const std::string & pfx) -> ggml_tensor * {
                ggml_tensor * dw = ggml_conv_1d_dw(gctx, w_.at(pfx + ".dw.weight"), xc, 1, k / 2, 1);
                if (auto it = w_.find(pfx + ".dw.bias"); it != w_.end()) {
                    dw = ggml_add(gctx, dw, ggml_reshape_2d(gctx, it->second, 1, c_dim));
                }
                ggml_tensor * ada = linear(gctx, style, w_.at(pfx + ".ada.weight"), w_.at(pfx + ".ada.bias")); // [3*c_dim, 1]
                ggml_tensor * sc = ggml_view_2d(gctx, ada, c_dim, 1, ada->nb[1], 0);
                ggml_tensor * sh = ggml_view_2d(gctx, ada, c_dim, 1, ada->nb[1], static_cast<size_t>(c_dim) * ada->nb[0]);
                ggml_tensor * ga = ggml_view_2d(gctx, ada, c_dim, 1, ada->nb[1], static_cast<size_t>(2 * c_dim) * ada->nb[0]);

                ggml_tensor * xt = ggml_cont(gctx, ggml_transpose(gctx, dw)); // [c_dim, T]
                xt = rms_norm(gctx, xt, w_.at(pfx + ".norm.weight"));
                xt = ggml_add(gctx, ggml_mul(gctx, xt, add_one(sc)), sh);
                xt = ggml_gelu(gctx, linear(gctx, xt, w_.at(pfx + ".pw1.weight"), w_.at(pfx + ".pw1.bias"))); // [2*c_dim, T]

                // GRN1d in native GGML ops:
                // gx = sqrt(sum_T(x^2) + 1e-12) -> [1, 2*c_dim]
                ggml_tensor * xt_tc = ggml_cont(gctx, ggml_transpose(gctx, xt)); // [T, 2*c_dim]
                ggml_tensor * gx = ggml_sqrt(gctx, ggml_add(gctx, ggml_sum_rows(gctx, ggml_sqr(gctx, xt_tc)),
                                                            ggml_scale(gctx, t_ones, 1e-12f))); // [1, 2*c_dim]
                ggml_tensor * gx_c1 = ggml_cont(gctx, ggml_transpose(gctx, gx)); // [2*c_dim, 1]
                ggml_tensor * gx_mean = ggml_mean(gctx, gx_c1); // [1, 1]
                ggml_tensor * nx = ggml_div(gctx, gx_c1, ggml_add(gctx, gx_mean, ggml_scale(gctx, t_ones, 1e-6f))); // [2*c_dim, 1]
                ggml_tensor * grn_gamma = ggml_reshape_2d(gctx, w_.at(pfx + ".grn.gamma"), 2 * c_dim, 1);
                ggml_tensor * grn_beta  = ggml_reshape_2d(gctx, w_.at(pfx + ".grn.beta"), 2 * c_dim, 1);
                xt = ggml_add(gctx, ggml_add(gctx, ggml_mul(gctx, ggml_mul(gctx, xt, nx), grn_gamma), grn_beta), xt);

                xt = ggml_mul(gctx, linear(gctx, xt, w_.at(pfx + ".pw2.weight"), w_.at(pfx + ".pw2.bias")), add_one(ga)); // [c_dim, T]
                return ggml_add(gctx, xc, ggml_cont(gctx, ggml_transpose(gctx, xt)));
            };

            ggml_tensor * dx = ggml_cont(gctx, ggml_transpose(gctx, h)); // [T_tok, dim]
            for (int l = 0; l < cfg.dur_layers; ++l) {
                dx = run_convnext(dx, dim, 5, "dur_blocks." + std::to_string(l));
            }
            ggml_tensor * dout = linear(gctx, ggml_cont(gctx, ggml_transpose(gctx, dx)),
                                        w_.at("dur_head.weight"), w_.at("dur_head.bias")); // [2, T_tok]

            ggml_set_output(style);
            ggml_set_output(h);
            ggml_set_output(dout);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 4096, false);
            ggml_build_forward_expand(gf, style);
            ggml_build_forward_expand(gf, h);
            ggml_build_forward_expand(gf, dout);

            ws.add(gf);
            ws.prepare();
            ggml_backend_tensor_set(t_tok, tokens.data(), 0, tokens.size() * sizeof(int32_t));
            ggml_backend_tensor_set(t_str, stress.data(), 0, stress.size() * sizeof(int32_t));
            std::vector<int32_t> pos_idx(T_tok);
            for (int32_t i = 0; i < T_tok; ++i) pos_idx[i] = i;
            ggml_backend_tensor_set(t_pos, pos_idx.data(), 0, pos_idx.size() * sizeof(int32_t));
            ggml_backend_tensor_set(t_sp, &speaker_id, 0, sizeof(int32_t));
            ggml_backend_tensor_set(t_emo, &emotion_id, 0, sizeof(int32_t));
            int32_t emo0 = 0;
            ggml_backend_tensor_set(t_emo0, &emo0, 0, sizeof(int32_t));
            float one_val = 1.0f;
            ggml_backend_tensor_set(t_ones, &one_val, 0, sizeof(float));

            ggml_backend_graph_compute(ctx_.backend(), gf);
            ggml_backend_tensor_get(style, style_vec.data(), 0, style_vec.size() * sizeof(float));
            ggml_backend_tensor_get(h, enc_hidden.data(), 0, enc_hidden.size() * sizeof(float));
            ggml_backend_tensor_get(dout, dur_logits.data(), 0, dur_logits.size() * sizeof(float));
        }

        // 2. Duration & Length Regulation on CPU
        std::vector<int32_t> dur(T_tok, 0);
        int32_t num_frames = 0;
        for (int32_t i = 0; i < T_tok; ++i) {
            float d0 = std::clamp(dur_logits[i * 2 + 0], 0.0f, 5.5f);
            float raw = std::expm1(d0);
            float sig = 1.0f / (1.0f + std::exp(-dur_logits[i * 2 + 1]));
            bool present = is_phone_token(tokens[i]) || (sig > 0.5f);
            int32_t d = present ? std::max<int32_t>(1, static_cast<int32_t>(std::llround(raw))) : 0;
            dur[i] = d;
            num_frames += d;
        }
        num_frames = std::max<int32_t>(1, num_frames);

        std::vector<float> fr_expanded(static_cast<size_t>(dim) * num_frames, 0.0f);
        std::vector<float> pos_feats(static_cast<size_t>(4) * num_frames, 0.0f);
        int32_t f_idx = 0;
        for (int32_t i = 0; i < T_tok; ++i) {
            int32_t d = dur[i];
            if (d <= 0) continue;
            float fd = static_cast<float>(d);
            float log_d = std::log1p(fd) / 4.0f;
            for (int32_t k = 0; k < d; ++k) {
                std::memcpy(&fr_expanded[static_cast<size_t>(f_idx) * dim],
                            &enc_hidden[static_cast<size_t>(i) * dim],
                            static_cast<size_t>(dim) * sizeof(float));
                float rel = static_cast<float>(k) / fd;
                pos_feats[f_idx * 4 + 0] = rel;
                pos_feats[f_idx * 4 + 1] = 1.0f - rel;
                pos_feats[f_idx * 4 + 2] = std::sin(static_cast<float>(M_PI) * rel);
                pos_feats[f_idx * 4 + 3] = log_d;
                ++f_idx;
            }
        }

        // 3. Stage B: Prosody + Acoustic Decoder + 1-Step MeanFlow
        AcousticOutput out;
        out.style = std::move(style_vec);
        out.dur = std::move(dur);
        out.num_frames = num_frames;
        out.mel.resize(static_cast<size_t>(80) * num_frames);
        out.f0.resize(num_frames);
        out.uv_soft.resize(num_frames);

        {
            std::unique_ptr<ggml_context, decltype(&ggml_free)> gctx_guard(
                ggml_init({ggml_tensor_overhead() * 8192 + ggml_graph_overhead(), nullptr, true}), ggml_free);
            ggml_context * gctx = gctx_guard.get();
            core::GraphWorkspace ws(ctx_.backend());

            ggml_tensor * t_fr    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, dim, num_frames);
            ggml_tensor * t_pf    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 4, num_frames);
            ggml_tensor * t_style = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, dim, 1);
            ggml_tensor * t_pos   = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, num_frames);
            ggml_tensor * t_ones  = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
            ggml_tensor * t_noise = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 80, num_frames);

            auto add_one = [&](ggml_tensor * v) { return ggml_add(gctx, v, t_ones); };

            auto run_conformer = [&](ggml_tensor * x, const std::string & pfx) -> ggml_tensor * {
                ggml_tensor * ada = linear(gctx, t_style, w_.at(pfx + ".ada.weight"), w_.at(pfx + ".ada.bias"));
                auto sl = [&](int idx) {
                    return ggml_view_2d(gctx, ada, dim, 1, ada->nb[1], static_cast<size_t>(idx * dim) * ada->nb[0]);
                };
                ggml_tensor * h1 = ggml_add(gctx, ggml_mul(gctx, rms_norm(gctx, x, w_.at(pfx + ".norm1.weight")), add_one(sl(0))), sl(1));
                ggml_tensor * attn = rope_attention(gctx, h1, w_.at(pfx + ".attn.qkv.weight"), w_.at(pfx + ".attn.out.weight"), t_pos, cfg.heads, head_dim);
                x = ggml_add(gctx, x, ggml_mul(gctx, attn, add_one(sl(2))));

                ggml_tensor * n2 = ggml_cont(gctx, ggml_transpose(gctx, rms_norm(gctx, x, w_.at(pfx + ".norm2.weight"))));
                ggml_tensor * dw = ggml_conv_1d_dw(gctx, w_.at(pfx + ".dw.weight"), n2, 1, 3, 1);
                if (auto it = w_.find(pfx + ".dw.bias"); it != w_.end()) {
                    dw = ggml_add(gctx, dw, ggml_reshape_2d(gctx, it->second, 1, dim));
                }
                dw = ggml_silu(gctx, dw);
                ggml_tensor * pw = ggml_conv_1d(gctx, w_.at(pfx + ".pw_c.weight"), dw, 1, 0, 1);
                if (auto it = w_.find(pfx + ".pw_c.bias"); it != w_.end()) {
                    pw = ggml_add(gctx, pw, ggml_reshape_2d(gctx, it->second, 1, dim));
                }
                x = ggml_add(gctx, x, ggml_cont(gctx, ggml_transpose(gctx, pw)));

                ggml_tensor * hf = ggml_add(gctx, ggml_mul(gctx, rms_norm(gctx, x, w_.at(pfx + ".norm3.weight")), add_one(sl(3))), sl(4));
                ggml_tensor * ab = ggml_mul_mat(gctx, w_.at(pfx + ".w12.weight"), hf);
                const int64_t hid = ab->ne[0] / 2;
                ggml_tensor * a = ggml_cont(gctx, ggml_view_2d(gctx, ab, hid, ab->ne[1], ab->nb[1], 0));
                ggml_tensor * b = ggml_cont(gctx, ggml_view_2d(gctx, ab, hid, ab->ne[1], ab->nb[1], static_cast<size_t>(hid) * ab->nb[0]));
                ggml_tensor * ffn = ggml_mul_mat(gctx, w_.at(pfx + ".w3.weight"), ggml_mul(gctx, ggml_silu(gctx, a), b));
                return ggml_add(gctx, x, ggml_mul(gctx, ffn, add_one(sl(5))));
            };

            ggml_tensor * ph_h = ggml_add(gctx, t_fr, linear(gctx, t_pf, w_.at("pos_proj.weight"), w_.at("pos_proj.bias")));
            for (int l = 0; l < cfg.pros_layers; ++l) {
                ph_h = run_conformer(ph_h, "prosody_blocks." + std::to_string(l));
            }
            ggml_tensor * prosody = linear(gctx, ph_h, w_.at("prosody_head.weight"), w_.at("prosody_head.bias")); // [3, num_frames]

            // Build cond [3, num_frames]: clamp(p0, -2.0, 1.5), sigmoid(p1), clamp(p2, -4.5, 3.0)
            ggml_tensor * p0 = ggml_cont(gctx, ggml_view_2d(gctx, prosody, 1, num_frames, prosody->nb[1], 0));
            ggml_tensor * p1 = ggml_cont(gctx, ggml_view_2d(gctx, prosody, 1, num_frames, prosody->nb[1], prosody->nb[0]));
            ggml_tensor * p2 = ggml_cont(gctx, ggml_view_2d(gctx, prosody, 1, num_frames, prosody->nb[1], 2 * prosody->nb[0]));
            ggml_tensor * uv_soft = ggml_sigmoid(gctx, p1);
            ggml_tensor * cond = ggml_concat(gctx,
                ggml_concat(gctx, ggml_clamp(gctx, p0, -2.0f, 1.5f), uv_soft, 0),
                ggml_clamp(gctx, p2, -4.5f, 3.0f), 0); // [3, num_frames]

            ggml_tensor * ac = ggml_add(gctx, ph_h, linear(gctx, cond, w_.at("prosody_proj.weight"), w_.at("prosody_proj.bias")));
            for (int l = 0; l < cfg.dec_layers; ++l) {
                ac = run_conformer(ac, "decoder." + std::to_string(l));
            }
            ggml_tensor * x_base = linear(gctx, ac, w_.at("mel_head.weight"), w_.at("mel_head.bias")); // [80, num_frames]
            ggml_tensor * x_t = ggml_add(gctx, x_base, ggml_scale(gctx, t_noise, cfg.default_noise_scale));

            // 1-Step MeanFlow (t=0, dt=1.0)
            const int32_t fdim = cfg.flow_dim;
            ggml_tensor * t_time = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, dim, 1); // precomputed sin/cos time emb
            ggml_tensor * cvec = ggml_add(gctx, t_style,
                linear(gctx, ggml_silu(gctx, linear(gctx, t_time, w_.at("flow.t_mlp.0.weight"), w_.at("flow.t_mlp.0.bias"))),
                       w_.at("flow.t_mlp.2.weight"), w_.at("flow.t_mlp.2.bias")));

            ggml_tensor * cat_in = ggml_cont(gctx, ggml_transpose(gctx, ggml_concat(gctx, x_t, ac, 0))); // [num_frames, 80+dim]
            ggml_tensor * fh = ggml_conv_1d(gctx, w_.at("flow.in_proj.weight"), cat_in, 1, 1, 1);
            if (auto it = w_.find("flow.in_proj.bias"); it != w_.end()) {
                fh = ggml_add(gctx, fh, ggml_reshape_2d(gctx, it->second, 1, fdim));
            }

            for (int l = 0; l < cfg.flow_layers; ++l) {
                const std::string pfx = "flow.blocks." + std::to_string(l);
                ggml_tensor * dw = ggml_conv_1d_dw(gctx, w_.at(pfx + ".dw.weight"), fh, 1, 3, 1);
                if (auto it = w_.find(pfx + ".dw.bias"); it != w_.end()) {
                    dw = ggml_add(gctx, dw, ggml_reshape_2d(gctx, it->second, 1, fdim));
                }
                ggml_tensor * ada = linear(gctx, cvec, w_.at(pfx + ".ada.weight"), w_.at(pfx + ".ada.bias"));
                ggml_tensor * sc = ggml_view_2d(gctx, ada, fdim, 1, ada->nb[1], 0);
                ggml_tensor * sh = ggml_view_2d(gctx, ada, fdim, 1, ada->nb[1], static_cast<size_t>(fdim) * ada->nb[0]);
                ggml_tensor * ga = ggml_view_2d(gctx, ada, fdim, 1, ada->nb[1], static_cast<size_t>(2 * fdim) * ada->nb[0]);
                ggml_tensor * xt = rms_norm(gctx, ggml_cont(gctx, ggml_transpose(gctx, dw)), w_.at(pfx + ".norm.weight"));
                xt = ggml_add(gctx, ggml_mul(gctx, xt, add_one(sc)), sh);
                xt = ggml_gelu(gctx, linear(gctx, xt, w_.at(pfx + ".pw1.weight"), w_.at(pfx + ".pw1.bias")));
                ggml_tensor * xt_tc = ggml_cont(gctx, ggml_transpose(gctx, xt));
                ggml_tensor * gx = ggml_sqrt(gctx, ggml_add(gctx, ggml_sum_rows(gctx, ggml_sqr(gctx, xt_tc)),
                                                            ggml_scale(gctx, t_ones, 1e-12f)));
                ggml_tensor * gx_c1 = ggml_cont(gctx, ggml_transpose(gctx, gx));
                ggml_tensor * nx = ggml_div(gctx, gx_c1, ggml_add(gctx, ggml_mean(gctx, gx_c1), ggml_scale(gctx, t_ones, 1e-6f)));
                ggml_tensor * grn_gamma = ggml_reshape_2d(gctx, w_.at(pfx + ".grn.gamma"), 2 * fdim, 1);
                ggml_tensor * grn_beta  = ggml_reshape_2d(gctx, w_.at(pfx + ".grn.beta"), 2 * fdim, 1);
                xt = ggml_add(gctx, ggml_add(gctx, ggml_mul(gctx, ggml_mul(gctx, xt, nx), grn_gamma), grn_beta), xt);
                xt = ggml_mul(gctx, linear(gctx, xt, w_.at(pfx + ".pw2.weight"), w_.at(pfx + ".pw2.bias")), add_one(ga));
                fh = ggml_add(gctx, fh, ggml_cont(gctx, ggml_transpose(gctx, xt)));
            }

            ggml_tensor * vel = linear(gctx, rms_norm(gctx, ggml_cont(gctx, ggml_transpose(gctx, fh)), w_.at("flow.out_norm.weight")),
                                       w_.at("flow.out_proj.weight"), w_.at("flow.out_proj.bias"));
            ggml_tensor * mel_norm = ggml_add(gctx, x_t, ggml_scale(gctx, vel, 1.0f / static_cast<float>(std::max(1, flow_steps))));
            // Denormalize: mel * 5.0 - 5.0
            ggml_tensor * mel_out = ggml_sub(gctx, ggml_scale(gctx, mel_norm, 5.0f), ggml_scale(gctx, t_ones, 5.0f));

            ggml_set_output(mel_out);
            ggml_set_output(p0);
            ggml_set_output(uv_soft);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 8192, false);
            ggml_build_forward_expand(gf, mel_out);
            ggml_build_forward_expand(gf, p0);
            ggml_build_forward_expand(gf, uv_soft);

            ws.add(gf);
            ws.prepare();
            ggml_backend_tensor_set(t_fr, fr_expanded.data(), 0, fr_expanded.size() * sizeof(float));
            ggml_backend_tensor_set(t_pf, pos_feats.data(), 0, pos_feats.size() * sizeof(float));
            ggml_backend_tensor_set(t_style, out.style.data(), 0, out.style.size() * sizeof(float));
            std::vector<int32_t> pos_idx(num_frames);
            for (int32_t i = 0; i < num_frames; ++i) pos_idx[i] = i;
            ggml_backend_tensor_set(t_pos, pos_idx.data(), 0, pos_idx.size() * sizeof(int32_t));
            float one_val = 1.0f;
            ggml_backend_tensor_set(t_ones, &one_val, 0, sizeof(float));

            std::mt19937 rng(seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> noise_buf(static_cast<size_t>(80) * num_frames);
            for (float & v : noise_buf) v = nd(rng);
            ggml_backend_tensor_set(t_noise, noise_buf.data(), 0, noise_buf.size() * sizeof(float));

            // Time embedding for t=0 -> sin(0)=0, cos(0)=1
            std::vector<float> time_emb(dim, 0.0f);
            for (int32_t i = dim / 2; i < dim; ++i) time_emb[i] = 1.0f;
            ggml_backend_tensor_set(t_time, time_emb.data(), 0, time_emb.size() * sizeof(float));

            ggml_backend_graph_compute(ctx_.backend(), gf);
            ggml_backend_tensor_get(mel_out, out.mel.data(), 0, out.mel.size() * sizeof(float));

            std::vector<float> p0_buf(num_frames);
            ggml_backend_tensor_get(p0, p0_buf.data(), 0, p0_buf.size() * sizeof(float));
            ggml_backend_tensor_get(uv_soft, out.uv_soft.data(), 0, out.uv_soft.size() * sizeof(float));
            for (int32_t i = 0; i < num_frames; ++i) {
                float f0_hz = cfg.pitch_reference_hz * std::exp(p0_buf[i]);
                out.f0[i] = std::clamp(f0_hz, cfg.f0_min, cfg.f0_max);
            }
        }

        return out;
    }

private:
    const ModelAssets & assets_;
    core::ExecutionContext & ctx_;
    core::BackendWeightStore weights_;
    std::unordered_map<std::string, ggml_tensor *> w_;
};

AcousticEngine::AcousticEngine(const ModelAssets & assets, core::ExecutionContext & ctx)
    : impl_(std::make_unique<Impl>(assets, ctx)) {}

AcousticEngine::~AcousticEngine() = default;

AcousticOutput AcousticEngine::run(
    const std::vector<int32_t> & tokens,
    const std::vector<int32_t> & stress,
    int32_t speaker_id,
    int32_t emotion_id,
    float emotion_scale,
    int32_t flow_steps,
    uint32_t seed) {
    return impl_->run(tokens, stress, speaker_id, emotion_id, emotion_scale, flow_steps, seed);
}

} // namespace engine::community_models::kartoffel_tinyvoca
