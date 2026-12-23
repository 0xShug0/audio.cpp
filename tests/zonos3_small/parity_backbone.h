#pragma once

// zonos3_small_parity backbone <backbone.gguf> <goldens dir> [--threads N] [--case tts|asr] [--disk-experts]
//                              [--cpu-layers N] [--prompt-rows N] [--warmup] [--device NAME]
//
// Feeds each case's prompt rows (refcomp rows as overrides), compares the head logits of the last prompt row with the
// first golden row, then teacher-forces the remaining rows one at a time and compares every step. --disk-experts
// (staged experts, 16-slot cache) and --cpu-layers N (the first N MoE layers on the CPU expert path) also run the
// resident backbone and must reproduce its logits bit for bit (the same kernels run in another schedule).
// --prompt-rows N feeds the prompt in pieces of N rows (prefill continuing from a non-zero position).
// --warmup prefills once before the timed run. --device selects the compute device by ggml name (CPU, CUDA0, ...).

#include "engine/community_models/zonos3/shared/npy.h"
#include "engine/community_models/zonos3_small/assets.h"
#include "engine/community_models/zonos3_small/backbone.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/host_memory.h"
#include "engine/framework/io/json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace zonos3_small_test {
namespace backbone_parity {

namespace zonos3 = engine::models::zonos3;
namespace small = engine::models::zonos3::small;

// Tolerances against the float32 reference, sized for Q8_0 weights. Every compared logit vector (one codebook of one
// step, or one text step) keeps cosine >= kMinCosine and their mean stays >= kMeanCosine. At step 307900 the 48-layer
// model reaches 0.99976 / 0.999997 with F16 weights, and with Q8_0 weights 0.980 / 0.9992 on the CPU and 0.960 /
// 0.9992 on CUDA, its flattest audio distribution being the most sensitive; a NEOX instead of NORMAL RoPE in the
// 8-layer model already drops to 0.92 / 0.990. Vectors with a clear reference argmax (see kDecidedMargin) keep it in
// at least kDecidedArgmax of the cases; near-ties of the flat audio distributions are free to flip, so the plain
// argmax agreement is only reported.
constexpr double kMinCosine = 0.95;
constexpr double kMeanCosine = 0.998;
constexpr double kDecidedArgmax = 0.95;

struct Settings {
    bool warmup = false;
    int prompt_rows = 0;  // 0 = the whole prompt in one feed
};

struct Case {
    std::string name;
    small::Head head = small::Head::None;
    int prompt_len = 0;
    int steps = 0;    // golden logit rows: the last prompt row and every teacher-forced row
    int vectors = 0;  // compared vectors per step (10 codebooks or 1 text distribution)
    int vocab = 0;
    zonos3::Zonos3NpyF32 tokens;  // [N, 11]
    std::vector<uint8_t> mask;    // [N]
    std::vector<float> overrides; // [N, n_embd], zero outside override rows
    zonos3::Zonos3NpyF32 golden;  // [steps, vectors * vocab]
};

struct Run {
    std::vector<float> logits;  // [steps, vectors * vocab]
    double prefill_ms = 0.0;
    double decode_ms = 0.0;     // per teacher-forced step
};

inline Case load_case(const small::Hparams & hp, const std::filesystem::path & dir,
                      const engine::io::json::Value & meta, const std::string & name) {
    Case out;
    out.name = name;
    const bool audio = name == "tts";
    out.head = audio ? small::Head::Audio : small::Head::Text;
    out.vectors = audio ? hp.n_codebooks : 1;
    out.vocab = audio ? hp.audio_vocab : hp.text_vocab;
    out.prompt_len = static_cast<int>(engine::io::json::require_i64(meta, name + "_prompt_len"));
    out.tokens = zonos3::read_f32_npy(dir / (name + "_tokens.npy"));
    const auto rows = zonos3::read_f32_npy(dir / (name + "_override_rows.npy"));
    const auto ref = zonos3::read_f32_npy(dir / (name + "_override.npy"));
    out.golden = zonos3::read_f32_npy(dir / (name + (audio ? "_audio_logits.npy" : "_text_logits.npy")));
    const int width = hp.n_codebooks + 1;
    if (out.tokens.shape.size() != 2 || out.tokens.shape[1] != width) throw std::runtime_error(name + "_tokens.npy must be [N, 11]");
    const int n = static_cast<int>(out.tokens.shape[0]);
    out.steps = static_cast<int>(out.golden.shape.at(0));
    const size_t per_step = static_cast<size_t>(out.vectors) * static_cast<size_t>(out.vocab);
    if (out.prompt_len <= 0 || out.steps <= 0 || out.prompt_len + out.steps - 1 > n ||
        out.golden.data.size() != per_step * static_cast<size_t>(out.steps)) {
        throw std::runtime_error(name + ": golden logits do not match the prompt and token rows");
    }
    const size_t D = static_cast<size_t>(hp.n_embd);
    if (ref.data.size() != rows.data.size() * D) throw std::runtime_error(name + "_override.npy must be [G, n_embd]");
    out.mask.assign(static_cast<size_t>(n), 0);
    out.overrides.assign(static_cast<size_t>(n) * D, 0.0f);
    for (size_t g = 0; g < rows.data.size(); ++g) {
        const int row = static_cast<int>(rows.data[g]);
        if (row < 0 || row >= n) throw std::runtime_error(name + "_override_rows.npy holds a row out of range");
        out.mask[static_cast<size_t>(row)] = 1;
        std::copy_n(ref.data.begin() + static_cast<std::ptrdiff_t>(g * D), D,
                    out.overrides.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(row) * D));
    }
    return out;
}

inline Run run_case(small::Backbone & backbone, const Case & c, const Settings & settings) {
    using clock = std::chrono::steady_clock;
    const int width = static_cast<int>(c.tokens.shape[1]);
    const size_t D = c.overrides.size() / c.mask.size();
    std::vector<int32_t> ids(c.tokens.data.size());
    std::transform(c.tokens.data.begin(), c.tokens.data.end(), ids.begin(), [](float v) { return static_cast<int32_t>(std::lrint(v)); });
    auto feed = [&](int first, int n, std::vector<float> & logits) {
        backbone.feed(ids.data() + static_cast<size_t>(first) * width, n, c.overrides.data() + static_cast<size_t>(first) * D,
                      c.mask.data() + first, c.head, logits);
    };
    auto prefill = [&](std::vector<float> & logits) {
        const int piece = settings.prompt_rows > 0 ? settings.prompt_rows : c.prompt_len;
        for (int first = 0; first < c.prompt_len; first += piece) feed(first, std::min(piece, c.prompt_len - first), logits);
    };
    Run out;
    std::vector<float> logits;
    if (settings.warmup) {
        backbone.begin(c.prompt_len + c.steps);
        prefill(logits);
        if (c.steps > 1) feed(c.prompt_len, 1, logits);
    }
    backbone.begin(c.prompt_len + c.steps);
    auto start = clock::now();
    prefill(logits);
    out.prefill_ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
    out.logits = logits;
    start = clock::now();
    for (int step = 1; step < c.steps; ++step) {
        feed(c.prompt_len + step - 1, 1, logits);
        out.logits.insert(out.logits.end(), logits.begin(), logits.end());
    }
    if (c.steps > 1) out.decode_ms = std::chrono::duration<double, std::milli>(clock::now() - start).count() / (c.steps - 1);
    return out;
}

// Vectors whose reference top-1 leads its top-2 by at least this many (soft-capped) logits have a clear argmax.
constexpr double kDecidedMargin = 1.0;

struct Metrics {
    double cos_min = 1.0, cos_mean = 0.0, max_diff = 0.0, argmax = 0.0;
    double tv_max = 0.0, tv_mean = 0.0;  // total variation distance of the softmax distributions
    double decided_argmax = 1.0;         // argmax agreement over the vectors with a clear reference argmax
    size_t decided = 0;
    std::vector<double> argmax_per_vector;  // per codebook (audio)
};

inline Metrics compare(const std::vector<float> & ours, const std::vector<float> & theirs, const Case & c) {
    Metrics m;
    m.argmax_per_vector.assign(static_cast<size_t>(c.vectors), 0.0);
    const size_t V = static_cast<size_t>(c.vocab);
    const size_t count = static_cast<size_t>(c.steps) * static_cast<size_t>(c.vectors);
    size_t agree = 0;
    size_t decided_agree = 0;
    std::vector<double> pa(V), pb(V);
    for (size_t i = 0; i < count; ++i) {
        const float * a = ours.data() + i * V;
        const float * b = theirs.data() + i * V;
        const size_t top_a = static_cast<size_t>(std::max_element(a, a + V) - a);
        const size_t top_b = static_cast<size_t>(std::max_element(b, b + V) - b);
        double ab = 0, aa = 0, bb = 0, za = 0, zb = 0, second_b = -1e30;
        for (size_t j = 0; j < V; ++j) {
            ab += static_cast<double>(a[j]) * b[j];
            aa += static_cast<double>(a[j]) * a[j];
            bb += static_cast<double>(b[j]) * b[j];
            m.max_diff = std::max(m.max_diff, static_cast<double>(std::fabs(a[j] - b[j])));
            pa[j] = std::exp(static_cast<double>(a[j]) - a[top_a]);
            pb[j] = std::exp(static_cast<double>(b[j]) - b[top_b]);
            za += pa[j];
            zb += pb[j];
            if (j != top_b) second_b = std::max(second_b, static_cast<double>(b[j]));
        }
        double tv = 0;
        for (size_t j = 0; j < V; ++j) tv += 0.5 * std::fabs(pa[j] / za - pb[j] / zb);
        m.tv_max = std::max(m.tv_max, tv);
        m.tv_mean += tv / static_cast<double>(count);
        const double cos = ab / std::sqrt(std::max(aa * bb, 1e-300));
        m.cos_min = std::min(m.cos_min, cos);
        m.cos_mean += cos / static_cast<double>(count);
        const bool same = top_a == top_b;
        agree += same;
        if (b[top_b] - second_b >= kDecidedMargin) {
            ++m.decided;
            decided_agree += same;
        }
        m.argmax_per_vector[i % static_cast<size_t>(c.vectors)] += same ? 1.0 / c.steps : 0.0;
    }
    m.argmax = static_cast<double>(agree) / static_cast<double>(count);
    if (m.decided) m.decided_argmax = static_cast<double>(decided_agree) / static_cast<double>(m.decided);
    return m;
}

inline void print_metrics(const char * label, const Case & c, const Metrics & m) {
    std::printf("  %-12s cos_min=%.6f cos_mean=%.6f max_abs_diff=%.4g tv_max=%.4f tv_mean=%.4f argmax=%.4f "
                "decided_argmax=%.4f (%zu/%d)", label, m.cos_min, m.cos_mean, m.max_diff, m.tv_max, m.tv_mean, m.argmax,
                m.decided_argmax, m.decided, c.steps * c.vectors);
    if (c.vectors > 1) {
        std::printf(" per_codebook=[");
        for (size_t i = 0; i < m.argmax_per_vector.size(); ++i) std::printf("%s%.3f", i ? " " : "", m.argmax_per_vector[i]);
        std::printf("]");
    }
    std::printf("\n");
}

}  // namespace backbone_parity

inline int run_backbone_parity(int argc, char ** argv) {
    namespace bp = backbone_parity;
    namespace small = engine::models::zonos3::small;
    if (argc < 2) throw std::runtime_error("backbone parity needs <backbone.gguf> <goldens dir>");
    const std::filesystem::path model = argv[0];
    const std::filesystem::path goldens = argv[1];
    int threads = 8;
    int cpu_layers = 0;
    bool disk_experts = false;
    bp::Settings settings;
    std::vector<std::string> cases{"tts", "asr"};
    engine::core::BackendConfig backend;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (arg == "--device" && i + 1 < argc) {
            const auto resolved = engine::core::resolve_backend_device(argv[++i]);
            backend.type = resolved.type;
            backend.device = resolved.device;
        } else if (arg == "--case" && i + 1 < argc) {
            cases = {argv[++i]};
            if (cases[0] != "tts" && cases[0] != "asr") throw std::runtime_error("--case must be tts or asr");
        } else if (arg == "--cpu-layers" && i + 1 < argc) {
            cpu_layers = std::atoi(argv[++i]);
        } else if (arg == "--disk-experts") {
            disk_experts = true;
        } else if (arg == "--prompt-rows" && i + 1 < argc) {
            settings.prompt_rows = std::atoi(argv[++i]);
        } else if (arg == "--warmup") {
            settings.warmup = true;
        } else {
            throw std::runtime_error("unknown backbone parity option " + arg);
        }
    }
    const auto assets = small::load_backbone_assets(model);
    const auto & hp = assets->hparams;
    const auto meta = engine::io::json::parse_file(goldens / "meta.json");
    if (engine::io::json::require_i64(meta, "layers") != hp.n_layer) {
        throw std::runtime_error("goldens and backbone differ in layer count");
    }
    std::vector<bp::Case> loaded;
    for (const auto & name : cases) loaded.push_back(bp::load_case(hp, goldens, meta, name));

    backend.threads = threads;
    engine::core::ExecutionContext execution(backend);
    std::printf("device: %s\n", engine::core::backend_option_label(backend.type));
    const bool variant = disk_experts || cpu_layers > 0;
    auto run_all = [&](const small::BackboneOptions & options) {
        const auto start = std::chrono::steady_clock::now();
        small::Backbone backbone(assets, execution, options);
        std::printf("backbone loaded in %.1f s\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        std::vector<bp::Run> runs;
        for (const auto & c : loaded) runs.push_back(bp::run_case(backbone, c, settings));
        return runs;
    };
    small::BackboneOptions options;
    if (disk_experts) options.moe.residency = engine::moe::Residency::Staged;
    for (int i = 0; i < cpu_layers; ++i) options.moe.cpu_layers.push_back(static_cast<size_t>(i));
    const auto runs = run_all(options);
    std::vector<bp::Run> resident;
    if (variant) {
        // Staged expert banks cannot live in the repacked buffers; compare with resident banks in the same layout.
        small::BackboneOptions plain;
        plain.repack_experts = !disk_experts;
        resident = run_all(plain);
    }
    bool pass = true;
    for (size_t i = 0; i < loaded.size(); ++i) {
        const auto & c = loaded[i];
        const auto & r = runs[i];
        const auto m = bp::compare(r.logits, c.golden.data, c);
        const bool ok = m.cos_min >= bp::kMinCosine && m.cos_mean >= bp::kMeanCosine && m.decided_argmax >= bp::kDecidedArgmax;
        std::printf("%s: %s rows=%d prompt=%d steps=%d prefill=%.1f ms (%.1f rows/s) decode=%.1f ms/step\n", c.name.c_str(),
                    ok ? "PASS" : "FAIL", c.prompt_len + c.steps - 1, c.prompt_len, c.steps, r.prefill_ms,
                    1000.0 * c.prompt_len / r.prefill_ms, r.decode_ms);
        bp::print_metrics("vs golden", c, m);
        pass = pass && ok;
        if (variant) {
            const auto v = bp::compare(r.logits, resident[i].logits, c);
            const bool same = v.max_diff == 0.0;
            std::printf("  %s vs resident: %s\n", disk_experts ? "disk experts" : "cpu layers", same ? "PASS" : "FAIL");
            bp::print_metrics("vs resident", c, v);
            pass = pass && same;
        }
    }
    const auto peak = engine::core::process_memory_peak();
    std::printf("threads=%d peak_rss=%.2f GiB\n", threads, peak.rss_bytes / (1024.0 * 1024.0 * 1024.0));
    std::printf("zonos3_small backbone parity: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace zonos3_small_test
