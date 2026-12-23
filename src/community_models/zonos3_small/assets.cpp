#include "engine/community_models/zonos3_small/assets.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/model_spec/package.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace engine::models::zonos3::small {
namespace {

[[noreturn]] void fail(const std::string & file, const std::string & key, const std::string & message) {
    throw std::runtime_error("zonos3_small: " + file + ": " + key + " " + message);
}

class Reader {
public:
    Reader(const std::filesystem::path & path, std::string file, std::string prefix)
        : meta_(path), file_(std::move(file)), prefix_(std::move(prefix)) {}

    int u32(const std::string & key) const { return static_cast<int>(meta_.require_int((prefix_ + key).c_str(), 0, 0xFFFFFFFFll)); }

    float f32(const std::string & key) const {
        const float value = meta_.require_f32((prefix_ + key).c_str());
        if (!std::isfinite(value) || value <= 0.0f) fail(file_, prefix_ + key, "must be finite and positive");
        return value;
    }

    std::string str(const std::string & key) const { return meta_.require_string((prefix_ + key).c_str()); }

    void equal(const std::string & key, int expected) const {
        const int actual = u32(key);
        if (actual != expected) {
            fail(file_, prefix_ + key, "must be " + std::to_string(expected) + " (got " + std::to_string(actual) + ")");
        }
    }

    void equal(const std::string & key, const std::string & expected) const {
        if (str(key) != expected) fail(file_, prefix_ + key, "must be '" + expected + "'");
    }

    void architecture(const std::string & expected) const {
        if (meta_.require_string("general.architecture") != expected) {
            fail(file_, "general.architecture", "must be '" + expected + "'");
        }
    }

private:
    assets::GgufMetadata meta_;
    std::string file_;
    std::string prefix_;
};

void load_backbone_hparams(const std::filesystem::path & path, Hparams & hp, std::string & tokenizer_json) {
    const Reader r(path, "backbone GGUF", "zonos3_small.");
    r.architecture("zonos3_small");
    r.equal("attention.pattern", "gdn3_global1");
    r.equal("residual.type", "block_attnres");
    r.equal("chat_format", 1);
    r.equal("tokenizer.offset", 4);
    r.equal("tokenizer.bos", 2);
    r.equal("tokenizer.eos", 3);
    hp.n_layer = r.u32("block_count");
    hp.n_embd = r.u32("embedding_length");
    hp.head_dim = r.u32("head_dim");
    hp.n_head = r.u32("attention.head_count");
    hp.n_head_kv = r.u32("attention.head_count_kv");
    hp.n_ff = r.u32("feed_forward_length");
    hp.n_expert = r.u32("expert_count");
    hp.n_expert_used = r.u32("expert_used_count");
    hp.expert_ff = r.u32("expert_feed_forward_length");
    hp.expert_latent = r.u32("expert_latent_length");
    hp.moe_start_layer = r.u32("moe.start_layer");
    hp.n_ctx_train = r.u32("context_length");
    hp.attnres_block_layers = r.u32("attnres.block_layers");
    hp.rope_freq_base = r.f32("rope.freq_base");
    hp.rms_eps = r.f32("attention.layer_norm_rms_epsilon");
    hp.qk_norm_eps = r.f32("attention.qk_norm_epsilon");
    hp.logit_softcap = r.f32("logit_softcap");
    hp.n_codebooks = r.u32("n_codebooks");
    hp.codebook_size = r.u32("codebook_size");
    hp.audio_vocab = r.u32("audio_vocab");
    hp.eoa_id = r.u32("eoa_id");
    hp.audio_pad_id = r.u32("audio_pad_id");
    hp.text_vocab = r.u32("text_vocab");
    hp.context_codebooks = r.u32("context_codebooks");
    hp.gdn_k_heads = r.u32("gdn.head_count_k");
    hp.gdn_v_heads = r.u32("gdn.head_count");
    hp.gdn_head_dim = r.u32("gdn.head_dim");
    hp.gdn_conv_kernel = r.u32("gdn.conv_kernel");

    // The chat-format ids, codec layout and sampler are fixed by chat format v1.
    const std::string file = "backbone GGUF";
    auto expect = [&](const char * key, int actual, int expected) {
        if (actual != expected) {
            fail(file, std::string("zonos3_small.") + key, "must be " + std::to_string(expected) + " (got " +
                 std::to_string(actual) + ")");
        }
    };
    expect("n_codebooks", hp.n_codebooks, 10);
    expect("codebook_size", hp.codebook_size, 4096);
    expect("audio_vocab", hp.audio_vocab, 4098);
    expect("eoa_id", hp.eoa_id, 4096);
    expect("audio_pad_id", hp.audio_pad_id, 4097);
    expect("text_vocab", hp.text_vocab, 41088);
    expect("gdn.conv_kernel", hp.gdn_conv_kernel, 4);
    if (hp.n_layer <= 0 || hp.n_layer > 128) fail(file, "zonos3_small.block_count", "must be 1..128");
    if (hp.n_embd <= 0 || hp.n_ff <= 0 || hp.expert_ff <= 0 || hp.expert_latent <= 0) {
        fail(file, "zonos3_small.embedding_length", "and the feed-forward widths must be positive");
    }
    if (hp.n_ctx_train <= 0 || hp.n_ctx_train > 65536) fail(file, "zonos3_small.context_length", "must be 1..65536");
    if (hp.n_head <= 0 || hp.n_head_kv <= 0 || hp.n_head % hp.n_head_kv != 0) {
        fail(file, "zonos3_small.attention.head_count", "must be a positive multiple of head_count_kv");
    }
    if (hp.head_dim <= 0 || hp.head_dim % 2 != 0) fail(file, "zonos3_small.head_dim", "must be positive and even");
    if (hp.gdn_k_heads <= 0 || hp.gdn_v_heads <= 0 || hp.gdn_v_heads % hp.gdn_k_heads != 0 || hp.gdn_head_dim <= 0) {
        fail(file, "zonos3_small.gdn.head_count", "must be a positive multiple of gdn.head_count_k");
    }
    if (hp.n_expert <= 0 || hp.n_expert_used <= 0 || hp.n_expert_used > hp.n_expert) {
        fail(file, "zonos3_small.expert_used_count", "must be 1..expert_count");
    }
    if (hp.attnres_block_layers <= 0) fail(file, "zonos3_small.attnres.block_layers", "must be positive");
    if (hp.context_codebooks <= 0 || hp.context_codebooks > hp.n_codebooks) {
        fail(file, "zonos3_small.context_codebooks", "must be 1..n_codebooks");
    }
    if (hp.moe_start_layer < 0 || hp.moe_start_layer > hp.n_layer) fail(file, "zonos3_small.moe.start_layer", "is out of range");
    tokenizer_json = r.str("tokenizer.json");
}

}  // namespace

RefcompHparams load_refcomp_hparams(const std::filesystem::path & path) {
    RefcompHparams hp;
    const Reader r(path, "refcomp GGUF", "zonos3_refcomp.");
    r.architecture("zonos3_refcomp");
    hp.latent_dim = r.u32("latent_dim");
    hp.enc_dim = r.u32("enc.dim");
    hp.enc_layers = r.u32("enc.layers");
    hp.enc_head_dim = r.u32("enc.head_dim");
    hp.enc_ff = r.u32("enc.ff");
    hp.max_x = r.u32("x");
    hp.x_tts = r.u32("x_tts");
    hp.x_user = r.u32("x_user");
    hp.out_dim = r.u32("out_dim");
    hp.norm_eps = r.f32("norm_eps");
    hp.qk_norm_eps = r.f32("qk_norm_eps");
    hp.rope_freq_base = r.f32("rope.freq_base");
    const std::string file = "refcomp GGUF";
    if (hp.max_x < 1 || hp.x_tts < 1 || hp.x_user < 1 || hp.max_x < std::max(hp.x_tts, hp.x_user)) {
        fail(file, "zonos3_refcomp.x_tts", "and x_user must be 1..x");
    }
    if (hp.enc_head_dim <= 0 || hp.enc_head_dim % 2 != 0 || hp.enc_dim % hp.enc_head_dim != 0) {
        fail(file, "zonos3_refcomp.enc.head_dim", "must be even and divide enc.dim");
    }
    return hp;
}

WaveEncoderHparams load_wave_encoder_hparams(const std::filesystem::path & path) {
    WaveEncoderHparams hp;
    const Reader r(path, "wave-encoder GGUF", "zonos3_wave_encoder.");
    r.architecture("zonos3_wave_encoder");
    hp.sample_rate = r.u32("sample_rate");
    hp.internal_sample_rate = r.u32("internal_sample_rate");
    hp.frame_samples = r.u32("frame_samples");
    hp.internal_frame_samples = r.u32("internal_frame_samples");
    hp.patch_samples = r.u32("patch_samples");
    hp.lookahead = r.u32("lookahead");
    hp.latent_dim = r.u32("latent_dim");
    hp.norm_eps = r.f32("layer_norm_epsilon");
    hp.rope_freq_base = r.f32("rope.freq_base");
    const int count = r.u32("stage_count");
    const std::string file = "wave-encoder GGUF";
    if (count < 1 || count > 16) fail(file, "zonos3_wave_encoder.stage_count", "must be 1..16");
    int merged = 1;
    for (int i = 0; i < count; ++i) {
        const std::string p = "stage." + std::to_string(i) + ".";
        WaveEncoderStage stage{r.u32(p + "heads"), r.u32(p + "context"), r.u32(p + "merge"), r.u32(p + "layers")};
        if (stage.heads < 1 || stage.context < 1 || stage.merge < 1 || stage.layers < 1) {
            fail(file, "zonos3_wave_encoder." + p + "heads", "context, merge and layers must be positive");
        }
        merged *= stage.merge;
        hp.stages.push_back(stage);
    }
    // The session hands the encoder 44.1 kHz audio; 15 Hz frames are whole patches, merged down to one latent each.
    if (hp.sample_rate != 44100 || hp.internal_sample_rate <= 0 || hp.frame_samples <= 0 || hp.patch_samples <= 0 ||
        static_cast<int64_t>(hp.frame_samples) * hp.internal_sample_rate !=
            static_cast<int64_t>(hp.internal_frame_samples) * hp.sample_rate ||
        hp.internal_frame_samples % hp.patch_samples != 0 || hp.internal_frame_samples / hp.patch_samples != merged) {
        fail(file, "zonos3_wave_encoder.sample_rate", "and the frame, patch and merge sizes are inconsistent");
    }
    if (hp.latent_dim <= 0) fail(file, "zonos3_wave_encoder.latent_dim", "must be positive");
    return hp;
}

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & model_path) {
    auto out = std::make_shared<Assets>();
    out->resources = model_spec::load_resource_bundle_for_family(model_path, "zonos3_small");
    out->backbone = out->resources.open_tensor_source("backbone");
    out->refcomp = out->resources.open_tensor_source("refcomp");
    out->wave_encoder = out->resources.open_tensor_source("wave_encoder");
    out->decoder = out->resources.open_tensor_source("decoder");
    load_backbone_hparams(out->backbone->source_path(), out->hparams, out->tokenizer_json);
    out->refcomp_hparams = load_refcomp_hparams(out->refcomp->source_path());
    if (out->refcomp_hparams.out_dim != out->hparams.n_embd) {
        fail("refcomp GGUF", "zonos3_refcomp.out_dim", "must equal the backbone width");
    }
    out->wave_encoder_hparams = load_wave_encoder_hparams(out->wave_encoder->source_path());
    if (out->wave_encoder_hparams.latent_dim != out->refcomp_hparams.latent_dim) {
        fail("wave-encoder GGUF", "zonos3_wave_encoder.latent_dim", "must equal the refcomp latent_dim");
    }
    return out;
}

std::shared_ptr<const Assets> load_backbone_assets(const std::filesystem::path & backbone_gguf) {
    auto out = std::make_shared<Assets>();
    out->backbone = assets::open_tensor_source(backbone_gguf);
    load_backbone_hparams(out->backbone->source_path(), out->hparams, out->tokenizer_json);
    return out;
}

}  // namespace engine::models::zonos3::small
