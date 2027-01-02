#include "engine/community_models/kartoffel_tinyvoca/acoustic.h"
#include "engine/community_models/kartoffel_tinyvoca/assets.h"
#include "engine/community_models/kartoffel_tinyvoca/frontend.h"
#include "engine/community_models/kartoffel_tinyvoca/session.h"
#include "engine/community_models/kartoffel_tinyvoca/vocoder.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/registry.h"
#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace engine;
using namespace engine::community_models::kartoffel_tinyvoca;

static void test_frontend() {
    const auto ph = phonemize_german("Das ist ja der absolute Wahnsinn!");
    assert(!ph.ids.empty());
    assert(ph.ids.size() == ph.stress.size());
    assert(ph.ids.front() == 1); // <bos>
    assert(ph.ids.back() == 2);  // <eos>
    for (size_t i = 0; i < ph.ids.size(); ++i) {
        assert(ph.ids[i] >= 0 && ph.ids[i] < 73);
        assert(ph.stress[i] >= 0 && ph.stress[i] <= 2);
    }
    std::cout << "[PASS] test_frontend (tokens=" << ph.ids.size() << ")\n";
}

static void test_backend_lifecycle(core::BackendType backend_type, const char * label) {
    const std::filesystem::path gguf_path = "/home/user/kartoffel-local/kartoffel-tinyvoca-small-f16.gguf";
    if (!std::filesystem::exists(gguf_path)) {
        std::cout << "[SKIP] test_backend_lifecycle (" << label << "): local GGUF not present\n";
        return;
    }

    auto loader = make_kartoffel_tinyvoca_loader();
    runtime::ModelLoadRequest load_req;
    load_req.model_path = gguf_path;
    const std::filesystem::path spec_path = "/home/user/audio.cpp/model_specs/kartoffel_tinyvoca.json";
    if (std::filesystem::exists(spec_path)) {
        load_req.model_spec_override = spec_path;
    }
    auto model = loader->load(load_req);

    runtime::SessionOptions opts;
    opts.backend.type = backend_type;
    auto base_session = model->create_task_session({runtime::VoiceTaskKind::Tts, runtime::RunMode::Offline}, opts);
    auto * session = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(base_session.get());
    assert(session != nullptr);
    session->prepare({});

    auto make_req = [](const std::string & text, const std::string & voice, const std::string & emo) {
        runtime::TaskRequest req;
        req.text_input = decltype(req.text_input)::value_type{text, "de"};
        req.options["voice_id"] = voice;
        req.options["emotion"] = emo;
        req.options["seed"] = "1234";
        req.options["flow_steps"] = "1";
        return req;
    };

    // Warmup
    auto warm = session->run(make_req("Hallo Welt.", "m10", "neutral"));
    assert(warm.audio_output && !warm.audio_output->samples.empty());

    // A -> B -> A lifecycle test
    const auto t0 = std::chrono::steady_clock::now();
    auto res_a1 = session->run(make_req("Das ist ja der absolute Wahnsinn!", "m10", "happy"));
    const auto t1 = std::chrono::steady_clock::now();
    auto res_b  = session->run(make_req("Dies ist ein deutlich längerer deutscher Test-Satz mit vielen Wörtern, um die Speicherallokation zu prüfen.", "f01", "angry"));
    auto res_a2 = session->run(make_req("Das ist ja der absolute Wahnsinn!", "m10", "happy"));

    assert(res_a1.audio_output && !res_a1.audio_output->samples.empty());
    assert(res_b.audio_output && res_b.audio_output->samples.size() > res_a1.audio_output->samples.size());
    assert(res_a2.audio_output && res_a2.audio_output->samples.size() == res_a1.audio_output->samples.size());

    float max_diff = 0.0f;
    for (size_t i = 0; i < res_a1.audio_output->samples.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(res_a1.audio_output->samples[i] - res_a2.audio_output->samples[i]));
    }
    assert(max_diff < 1e-4f);

    const double wall_s = std::chrono::duration<double>(t1 - t0).count();
    const double audio_s = static_cast<double>(res_a1.audio_output->samples.size()) / 24000.0;
    const double rtf = wall_s / audio_s;
    std::cout << "[PASS] test_backend_lifecycle (" << label << "): samples=" << res_a1.audio_output->samples.size()
              << " audio=" << audio_s << "s wall=" << wall_s << "s RTF=" << rtf << " max_diff_ABA=" << max_diff << "\n";
}

template <typename T>
static std::vector<T> read_bin(const std::filesystem::path & p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    assert(f.is_open());
    const size_t bytes = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<T> v(bytes / sizeof(T));
    f.read(reinterpret_cast<char *>(v.data()), bytes);
    return v;
}

static double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    assert(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

static void test_pytorch_parity() {
    const std::filesystem::path gguf_path = "/home/user/kartoffel-local/kartoffel-tinyvoca-small-f32.gguf";
    const std::filesystem::path ref_tok_path = "/home/user/kartoffel-local/ref_tokens.bin";
    if (!std::filesystem::exists(gguf_path) || !std::filesystem::exists(ref_tok_path)) {
        std::cout << "[SKIP] test_pytorch_parity: local F32 GGUF or ref_*.bin not present\n";
        return;
    }

    auto assets = load_assets(gguf_path);
    core::ExecutionContext ctx(core::BackendConfig{});
    AcousticEngine acoustic(*assets, ctx);

    auto tokens = read_bin<int32_t>("/home/user/kartoffel-local/ref_tokens.bin");
    auto stress = read_bin<int32_t>("/home/user/kartoffel-local/ref_stress.bin");
    auto ref_style = read_bin<float>("/home/user/kartoffel-local/ref_style.bin");
    auto ref_dur = read_bin<int32_t>("/home/user/kartoffel-local/ref_dur.bin");
    auto ref_f0 = read_bin<float>("/home/user/kartoffel-local/ref_f0.bin");
    auto ref_uv = read_bin<float>("/home/user/kartoffel-local/ref_uv_soft.bin");
    auto ref_mel = read_bin<float>("/home/user/kartoffel-local/ref_mel.bin");

    int32_t sp_id = assets->speaker_to_id.at("m10");
    int32_t emo_id = assets->emotion_to_id.at("happy");
    auto out = acoustic.run(tokens, stress, sp_id, emo_id, 1.0f, 1, 1234);

    double style_cos = cosine_sim(out.style, ref_style);
    int dur_mismatches = 0;
    for (size_t i = 0; i < ref_dur.size(); ++i) {
        if (out.dur[i] != ref_dur[i]) ++dur_mismatches;
    }
    std::cout << "[PARITY] style_cos=" << style_cos << " dur_mismatches=" << dur_mismatches
              << " frames=" << out.num_frames << "/" << ref_f0.size() << "\n";
    std::cout << "  C++ style[0..3]: " << out.style[0] << " " << out.style[1] << " " << out.style[2] << " " << out.style[3] << "\n";
    std::cout << "  Ref style[0..3]: " << ref_style[0] << " " << ref_style[1] << " " << ref_style[2] << " " << ref_style[3] << "\n";
    assert(style_cos > 0.9999);
    assert(dur_mismatches == 0);

    double f0_cos = cosine_sim(out.f0, ref_f0);
    double uv_cos = cosine_sim(out.uv_soft, ref_uv);
    double mel_cos = cosine_sim(out.mel, ref_mel);
    std::cout << "[PARITY] f0_cos=" << f0_cos << " uv_cos=" << uv_cos << " mel_cos=" << mel_cos << "\n";
    assert(f0_cos > 0.999);
    assert(uv_cos > 0.999);
    assert(mel_cos > 0.99);
    std::cout << "[PASS] test_pytorch_parity\n";
}

int main() {
    test_frontend();
    test_pytorch_parity();
    test_backend_lifecycle(core::BackendType::Cpu, "CPU");
#ifdef GGML_USE_HIP
    test_backend_lifecycle(core::BackendType::Hip, "HIP/RX9070XT");
#endif
    return 0;
}
