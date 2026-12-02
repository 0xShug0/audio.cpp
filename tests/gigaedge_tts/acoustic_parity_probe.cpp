// Manual parity probe of the GigaEdge TTS acoustic chain against reference dumps (not registered with CTest).
//
// The reference directory holds, per phrase <i> and sentence <k>, what the reference backend and an ONNX Runtime
// replica of its acoustic model wrote (see docs/models/gigaedge_tts.md): <i>.json with the symbol ids, the BERT token
// ids and the prosody labels of every sentence, and raw float32 files <i>.s<k>.<stage>.f32 (bert, text_emb, qf0_ort,
// pause, m_p, logs_p, w_ceil, y_lengths, z_p, flow_out, audio), computed with both noise scales at 0.
// Every stage runs on the reference input of that stage, so a difference does not carry over to the next one.
//
// usage: gigaedge_tts_acoustic_parity_probe <model.gguf> <reference dir> [threads] [phrase,phrase...]
#include "engine/community_models/gigaedge_tts/acoustic.h"
#include "engine/community_models/gigaedge_tts/assets.h"
#include "engine/framework/io/json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace json = engine::io::json;
using engine::models::gigaedge_tts::GigaEdgeAcoustic;

namespace {

std::vector<float> read_f32(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("missing reference file " + path.string());
    }
    in.seekg(0, std::ios::end);
    std::vector<float> out(static_cast<size_t>(in.tellg()) / sizeof(float));
    in.seekg(0);
    in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    return out;
}

struct Compare {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

Compare compare(const std::vector<float> & got, const std::vector<float> & want) {
    if (got.size() != want.size()) {
        throw std::runtime_error("size " + std::to_string(got.size()) + " != reference " + std::to_string(want.size()));
    }
    double diff = 0.0;
    double norm = 0.0;
    Compare out;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - want[i];
        out.max_abs = std::max(out.max_abs, std::abs(d));
        diff += d * d;
        norm += static_cast<double>(want[i]) * want[i];
    }
    out.rel_l2 = norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff);
    return out;
}

void report(const std::string & label, const Compare & c) {
    std::printf("  %-10s max|d| %.3e  relL2 %.3e\n", label.c_str(), c.max_abs, c.rel_l2);
}

std::vector<int32_t> ints(const json::Value & value) {
    std::vector<int32_t> out;
    for (const auto & item : value.as_array()) {
        out.push_back(static_cast<int32_t>(item.as_i64()));
    }
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::cerr << "usage: gigaedge_tts_acoustic_parity_probe <model.gguf> <reference dir> [threads] [phrases]\n";
        return 64;
    }
    const fs::path model = argv[1];
    const fs::path dir = argv[2];
    const int threads = argc > 3 ? std::stoi(argv[3]) : 4;
    std::vector<std::string> only;
    if (argc > 4) {
        std::stringstream list(argv[4]);
        for (std::string item; std::getline(list, item, ',');) {
            only.push_back(item);
        }
    }
    auto assets = engine::models::gigaedge_tts::load_gigaedge_tts_assets(model);
    engine::core::BackendConfig backend;
    backend.threads = threads;
    GigaEdgeAcoustic acoustic(assets, backend);
    const auto & voice = assets->voice;
    const float gain = std::pow(10.0F, (voice.gain_db - 20.0F) / 20.0F);
    for (int index = 0;; ++index) {
        const auto json_path = dir / (std::to_string(index) + ".json");
        if (!fs::exists(json_path)) {
            break;
        }
        if (!only.empty() && std::find(only.begin(), only.end(), std::to_string(index)) == only.end()) {
            continue;
        }
        const auto root = json::parse_file(json_path);
        const int64_t speaker = root.require("speaker").as_i64();
        const auto & sentences = root.require("sentences").as_array();
        for (size_t k = 0; k < sentences.size(); ++k) {
            const auto & sentence = sentences[k];
            if (sentence.find("silent") != nullptr) {
                continue;
            }
            const auto base = (dir / (std::to_string(index) + ".s" + std::to_string(k))).string();
            std::printf("phrase %d sentence %zu\n", index, k);
            const auto bert_ids = ints(sentence.require("bert_ids"));
            const auto symbols = ints(sentence.require("symbol_ids"));
            const auto labels = ints(sentence.require("labels"));
            const auto tokens = static_cast<int64_t>(bert_ids.size());
            const auto ref_bert = read_f32(base + ".bert.f32");
            report("bert", compare(acoustic.bert(bert_ids), ref_bert));
            report("pause", compare(acoustic.pause_logits(ref_bert, tokens), read_f32(base + ".pause.f32")));
            const auto text = acoustic.text_qf0(symbols, ref_bert, tokens, speaker);
            const auto ref_text = read_f32(base + ".text_emb.f32");
            report("text_emb", compare(text.text_emb, ref_text));
            report("qf0", compare(text.qf0, read_f32(base + ".qf0_ort.f32")));
            std::vector<float> length_scale;
            for (const auto id : symbols) {
                const bool letter = voice.alphabet.at(static_cast<size_t>(id)) >= 0x400;
                length_scale.push_back(letter ? voice.length_scale : 1.0F);
            }
            const auto prior = acoustic.full_text(ref_text, labels, ref_bert, tokens, speaker, length_scale, 0.0F, 0);
            report("m_p", compare(prior.m_p, read_f32(base + ".m_p.f32")));
            report("logs_p", compare(prior.logs_p, read_f32(base + ".logs_p.f32")));
            const auto ref_w = read_f32(base + ".w_ceil.f32");
            const auto wc = compare(prior.w_ceil, ref_w);
            int64_t differing = 0;
            for (size_t i = 0; i < ref_w.size(); ++i) {
                differing += prior.w_ceil[i] != ref_w[i] ? 1 : 0;
            }
            std::printf("  %-10s max|d| %.3e  durations differing %lld of %zu, frames %lld vs %.0f\n", "w_ceil",
                        wc.max_abs, static_cast<long long>(differing), ref_w.size(),
                        static_cast<long long>(prior.spec_frames), read_f32(base + ".y_lengths.f32").at(0));
            // The chain on its own outputs: the durations of the prior from our text encoder.
            const auto chained = acoustic.full_text(text.text_emb, labels, acoustic.bert(bert_ids), tokens, speaker,
                                                    length_scale, 0.0F, 0);
            int64_t chained_differing = 0;
            for (size_t i = 0; i < ref_w.size(); ++i) {
                chained_differing += chained.w_ceil[i] != ref_w[i] ? 1 : 0;
            }
            std::printf("  %-10s durations differing %lld, frames %lld\n", "chained", static_cast<long long>(chained_differing),
                        static_cast<long long>(chained.spec_frames));
            GigaEdgeAcoustic::PriorOutput ref_prior;
            ref_prior.m_p = read_f32(base + ".m_p.f32");
            ref_prior.logs_p = read_f32(base + ".logs_p.f32");
            ref_prior.w_ceil = ref_w;
            ref_prior.spec_frames = static_cast<int64_t>(read_f32(base + ".y_lengths.f32").at(0));
            acoustic.start(ref_prior, speaker, 0.0F, 0, gain);
            report("z_p", compare(acoustic.latent(), read_f32(base + ".z_p.f32")));
            std::vector<float> audio;
            while (!acoustic.finished()) {
                const auto chunk = acoustic.next_chunk();
                audio.insert(audio.end(), chunk.begin(), chunk.end());
            }
            // flow_out of the reference is [192, frames of all windows]; ours is window after window [192][W].
            const auto ref_flow = read_f32(base + ".flow_out.f32");
            const auto & flow = acoustic.flow_outputs();
            if (flow.size() == ref_flow.size()) {
                const int64_t total = static_cast<int64_t>(flow.size()) / 192;
                std::vector<float> joined(flow.size());
                int64_t offset = 0;
                const int64_t first = voice.num_frames + voice.flow_overlap;
                const int64_t next = voice.num_frames - voice.decoder_overlap + voice.flow_overlap;
                size_t at = 0;
                for (int64_t w = 0; offset < total; ++w) {
                    const int64_t W = w == 0 ? first : next;
                    for (int64_t c = 0; c < 192; ++c) {
                        std::copy_n(flow.data() + at + c * W, W, joined.data() + c * total + offset);
                    }
                    at += static_cast<size_t>(192 * W);
                    offset += W;
                }
                report("flow_out", compare(joined, ref_flow));
            } else {
                std::printf("  flow_out size %zu vs %zu\n", flow.size(), ref_flow.size());
            }
            report("audio", compare(audio, read_f32(base + ".audio.f32")));
        }
    }
    return 0;
}
