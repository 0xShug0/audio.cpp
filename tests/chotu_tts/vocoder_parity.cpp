// Native vocoder and full predictor/vocoder streaming parity. No ORT/Python linkage.
#include "engine/community_models/chotu_tts/encoder.h"
#include "engine/community_models/chotu_tts/decoder.h"
#include "engine/community_models/chotu_tts/vocoder.h"
#include "probe_common.h"
#include <iostream>
#include <limits>

namespace {
int reject_inputs(Vocoder & vocoder, const VocoderInput & good) {
    std::vector<VocoderInput> bad(12,good);
    bad[0].features.clear(); bad[1].features.pop_back(); bad[2].voice.pop_back();
    bad[3].commit = 0; bad[4].commit = good.features.size() / 88 + 1;
    bad[5].state.stem.pop_back(); bad[6].state.conv.pop_back(); bad[7].state.tail.pop_back();
    bad[8].state.phase = std::numeric_limits<float>::quiet_NaN();
    bad[9].features[0] = std::numeric_limits<float>::infinity();
    bad[10].state.noise_position = -1; bad[11].features.resize(2049 * 88);
    for (const auto & input : bad) {
        bool rejected = false;
        try { (void)vocoder.run(input); } catch (const std::invalid_argument &) { rejected = true; }
        require(rejected,"vocoder accepted invalid input");
    }
    return static_cast<int>(bad.size());
}
}
int main(int argc, char ** argv) {
    if (argc != 4) { std::cerr << "Usage: chotu_vocoder_parity WEIGHTS.gguf FIXTURES OUTPUT\n"; return 2; }
    try {
        const auto fixtures = fs::u8path(argv[2]), output = fs::u8path(argv[3]);
        require(!fs::exists(output),"choose a fresh output directory"); fs::create_directories(output);
        auto source = engine::assets::open_tensor_source(fs::u8path(argv[1])); inventory(*source,output);
        engine::core::ExecutionContext execution({engine::core::BackendType::Cpu,0,1});
        Encoder encoder(*source,execution); Decoder decoder(*source,execution); Vocoder vocoder(*source,execution);
        const auto manifest = json::parse_file(fixtures / "cases.json");
        const auto & cases = manifest.require("cases").as_array(); require(!cases.empty(),"empty fixtures");
        std::set<std::string> seen;
        Value::Array reports;
        EncoderResult previous_encoder; DecoderResult previous_decoder; VocoderResult previous_vocoder;
        int rejected = 0;
        for (const auto & item : cases) {
            const auto id = item.require("id").as_string();
            require(!id.empty() && id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos &&
                seen.insert(id).second,"unsafe/duplicate case ID");
            const bool chain = item.require("chain").as_bool(), continuation = item.require("continuation").as_bool();
            if (item.require("reset_graph").as_bool()) { encoder.reset(); decoder.reset(); vocoder.reset(); }
            VocoderInput input;
            const auto count = integer(item.require("frames")); require(count > 0 && count <= 2048,"invalid frames");
            input.features = read(fixtures / (id + ".raw.f32"),count * 88);
            input.voice = read(fixtures / (id + ".voice.f32"),224);
            input.commit = integer(item.require("committed_frames"));
            input.state.stem = read(fixtures / (id + ".input_stem.f32"),264);
            input.state.conv = read(fixtures / (id + ".input_conv.f32"),10800);
            input.state.tail = read(fixtures / (id + ".input_tail.f32"),212);
            input.state.phase = read(fixtures / (id + ".input_phase.f32"),1)[0];
            input.state.noise_position = integer(item.require("noise_position"));
            if (continuation) {
                require(!previous_vocoder.audio.empty() && previous_vocoder.state.noise_position == input.state.noise_position,
                    "invalid vocoder continuation"); input.state = previous_vocoder.state;
            }
            std::vector<int64_t> durations;
            if (chain) {
                EncoderInput enc;
                for (const auto & v : item.require("ids").as_array()) enc.ids.push_back(static_cast<int32_t>(integer(v)));
                enc.voice = input.voice; enc.position = integer(item.require("encoder_position"));
                enc.commit = integer(item.require("commit"));
                enc.kv = read(fixtures / (id + ".encoder_input_kv.f32"),4 * 2 * 4 * 60 * 24);
                if (continuation) {
                    require(previous_encoder.position == enc.position,"invalid encoder position");
                    enc.kv = previous_encoder.tensors.at("new_kv");
                }
                previous_encoder = encoder.run(enc);
                DecoderInput dec;
                dec.hidden = previous_encoder.tensors.at("output"); dec.durations = previous_encoder.durations;
                dec.voice = input.voice; dec.position = integer(item.require("position")); dec.commit = enc.commit;
                dec.kv = read(fixtures / (id + ".kv.f32"),4 * 2 * 4 * 122 * 40);
                if (continuation) {
                    require(previous_decoder.position == dec.position,"invalid decoder position");
                    dec.kv = previous_decoder.tensors.at("new_kv");
                }
                previous_decoder = decoder.run(dec);
                input.features = previous_decoder.tensors.at("output"); input.commit = previous_decoder.committed_frames;
                durations = previous_encoder.durations;
            }
            auto result = vocoder.run(input);
            if (reports.empty()) rejected = reject_inputs(vocoder,input);
            const auto replay = vocoder.run(input);
            require(result.tensors == replay.tensors && result.state.noise_position == replay.state.noise_position,
                "vocoder replay differs");
            if (chain) {
                result.tensors["raw"] = input.features;
                result.tensors["encoder_kv"] = previous_encoder.tensors.at("new_kv");
                result.tensors["decoder_kv"] = previous_decoder.tensors.at("new_kv");
                write(output / (id + ".durations.i64"),durations.data(),durations.size() * sizeof(int64_t));
            }
            for (const auto & t : result.tensors) write(output / (id + "." + t.first + ".f32"),t.second.data(),t.second.size() * sizeof(float));
            reports.push_back(Value::make_object({{"id",string(id)},{"frames",number(input.features.size() / 88)},
                {"committed_frames",number(input.commit)},{"noise_position",number(result.state.noise_position)},
                {"encoder_position",number(chain ? previous_encoder.position : 0)},
                {"decoder_position",number(chain ? previous_decoder.position : 0)},
                {"graph_builds",number(vocoder.graph_builds())}}));
            previous_vocoder = std::move(result);
        }
        write_json(output / "native.json",Value::make_object({{"cases",Value::make_array(std::move(reports))},
            {"rejected_inputs",number(rejected)}}));
        std::cout << "Native vocoder/full pipeline cases: " << cases.size() << "; graphs: " << vocoder.graph_builds() << '\n';
        return 0;
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
