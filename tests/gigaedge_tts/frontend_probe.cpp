// Manual probe of the GigaEdge TTS text stage (not registered with CTest): for every line of a text file, one JSON
// line with its sentences as the reference backend's dumps describe them (normalized, stressed, plain, marked, the
// marked text after the pause model, symbol ids, BERT token ids, prosody labels), to compare with those dumps.
//
// usage: gigaedge_tts_frontend_probe <model.gguf> <text file> <output.jsonl> [text data dir|-] [model|rules] [voice]
#include "engine/community_models/gigaedge_tts/acoustic.h"
#include "engine/community_models/gigaedge_tts/frontend.h"
#include "engine/community_models/gigaedge_tts/sdk/acoustic/prosody.h"
#include "engine/community_models/gigaedge_tts/sdk/utf8.h"
#include "engine/community_models/gigaedge_tts/text_models.h"
#include "engine/framework/io/json.h"

#include <fstream>
#include <iostream>
#include <sstream>

using namespace engine::models::gigaedge_tts;
namespace vits = sdk::vits;

namespace {

std::string q(const std::string & text) {
    return engine::io::json::stringify_string(text);
}

template<typename T>
std::string list(const std::vector<T> & values) {
    std::ostringstream out;
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        out << (i ? "," : "") << values[i];
    }
    out << ']';
    return out.str();
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::cerr << "usage: gigaedge_tts_frontend_probe <model.gguf> <text file> <output.jsonl> [text data dir|-] "
                     "[model|rules] [voice_1|voice_2]\n";
        return 64;
    }
    const auto assets = load_gigaedge_tts_assets(argv[1]);
    if (std::string(argv[2]) == "--model") {
        // A text model on raw int64 inputs: --model <file> <rows> <tokens> <ids.i64> [<starts.i64> <ends.i64>];
        // prints the logits, one row per line.
        engine::core::BackendConfig model_backend;
        GigaEdgeTextModels text_models(assets, model_backend);
        auto model = text_models.make(argv[3]);
        const int rows = std::stoi(argv[4]);
        const int tokens = std::stoi(argv[5]);
        auto load = [](const char * path, std::shared_ptr<sdk::Tensor> tensor) {
            std::ifstream file(path, std::ios::binary);
            file.read(reinterpret_cast<char *>(tensor->Int64Data()), tensor->Size());
        };
        const int shape[2] = {rows, tokens};
        for (const auto & name : model->InputNames()) {
            if (name == "homo_start_ids" || name == "homo_end_ids") {
                model->ResizeInput(name, shape, 1);
            } else {
                model->ResizeInput(name, shape, 2);
            }
        }
        load(argv[6], model->Input("input_ids"));
        for (const auto & name : model->InputNames()) {
            if (name == "attention_mask") {
                std::fill_n(model->Input(name)->Int64Data(), rows * tokens, int64_t{1});
            } else if (name == "homo_start_ids") {
                load(argv[7], model->Input(name));
            } else if (name == "homo_end_ids") {
                load(argv[8], model->Input(name));
            }
        }
        model->Invoke();
        const auto logits = model->Output("logits");
        const int per_row = logits->NumElements() / rows;
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < per_row; ++k) {
                std::cout << (k ? " " : "") << logits->FloatData()[r * per_row + k];
            }
            std::cout << "\n";
        }
        return 0;
    }
    engine::core::BackendConfig backend;
    backend.threads = 4;
    GigaEdgeAcoustic acoustic(assets, backend);
    GigaEdgeTextModels models(assets, backend);
    FrontendOptions options;
    if (argc > 4 && std::string(argv[4]) != "-") {
        options.text_data_path = argv[4];
    }
    options.homograph_models = argc <= 5 || std::string(argv[5]) == "model";
    options.models = models.files();
    options.make_model = [&models](const std::string & name) { return models.make(name); };
    GigaEdgeFrontend frontend(*assets, options);
    const std::string voice_name = argc > 6 ? argv[6] : "voice_1";
    int64_t speaker = 0;
    for (const auto & [name, row] : assets->voices) {
        if (name == voice_name) {
            speaker = row;
        }
    }
    const auto & voice = frontend.voice();
    std::vector<std::string> homographs;
    frontend.set_homograph_log([&homographs](const std::string & line) { homographs.push_back(line); });
    std::ifstream in(argv[2]);
    std::ofstream out(argv[3]);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        homographs.clear();
        out << "{\"text\":" << q(line) << ",\"sentences\":[";
        const auto sentences = frontend.normalize(line);
        for (size_t k = 0; k < sentences.size(); ++k) {
            const auto prepared = frontend.prepare(sentences[k].text);
            out << (k ? "," : "") << "{\"normalized\":" << q(sentences[k].text)
                << ",\"pause_after_ms\":" << sentences[k].pause_after_ms << ",\"stressed\":" << q(prepared.stressed)
                << ",\"plain\":" << q(prepared.sentence.plain) << ",\"marked\":" << q(prepared.sentence.marked);
            const auto symbols = vits::EncodeText(prepared.sentence.marked, voice, 800);
            bool letters = false;
            for (size_t i = 1; i < symbols.size(); i += 2) {
                letters = letters || vits::IsLetter(voice.alphabet[static_cast<size_t>(symbols[i])]);
            }
            const auto tokens = frontend.wordpiece().Tokenize(prepared.sentence.plain);
            if (!letters || tokens.empty()) {
                out << ",\"silent\":true}";
                continue;
            }
            std::vector<int32_t> ids;
            for (const auto & token : tokens) {
                ids.push_back(static_cast<int32_t>(token.id));
            }
            const auto T = static_cast<int64_t>(ids.size());
            const auto bert = acoustic.bert(ids);
            const auto paused = prepared.sentence.words.size() < 2
                ? prepared.sentence
                : frontend.add_pauses(prepared.sentence, tokens, acoustic.pause_logits(bert, T));
            const auto paused_symbols = vits::EncodeText(paused.marked, voice, 800);
            std::vector<int32_t> symbol_ids(paused_symbols.begin(), paused_symbols.end());
            const auto text = acoustic.text_qf0(symbol_ids, bert, T, speaker);
            const auto labels = vits::MakeProsodyLabels(paused, tokens, text.qf0.data(), {1, static_cast<int>(T), 6, 5},
                                                        voice, frontend.question_rules());
            out << ",\"paused_marked\":" << q(paused.marked) << ",\"symbol_ids\":" << list(paused_symbols)
                << ",\"bert_ids\":" << list(ids) << ",\"labels\":" << list(labels) << "}";
        }
        out << "],\"homographs\":[";
        for (size_t i = 0; i < homographs.size(); ++i) {
            out << (i ? "," : "") << q(homographs[i]);
        }
        out << "]}\n";
    }
    return 0;
}
