#include "engine/community_models/chotu_tts/session.h"
#include "engine/community_models/chotu_tts/assets.h"
#include "engine/community_models/chotu_tts/encoder.h"
#include "engine/community_models/chotu_tts/decoder.h"
#include "engine/community_models/chotu_tts/vocoder.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/streaming_tts_session.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/text/chunking.h"
#include <algorithm>
#include <chrono>

namespace engine::community_models::chotu_tts {
namespace {
bool english(std::string value) {
    for (auto & c : value) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c == '_') c = '-';
    }
    return value.empty() || value == "en" || value == "en-us" || value == "en-gb" || value == "english";
}
class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession,
                      public runtime::StreamingTtsSessionBase {
public:
    Session(runtime::TaskSpec task, const runtime::SessionOptions & options,
        std::shared_ptr<const ModelAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options,*contract_,"chotu_tts","Chotu");
        if (execution_context().backend_type() != core::BackendType::Cpu)
            throw std::invalid_argument("Chotu currently supports the CPU backend only");
        encoder_ = std::make_unique<Encoder>(*assets_->weights,execution_context(),false);
        decoder_ = std::make_unique<Decoder>(*assets_->weights,execution_context(),false);
        vocoder_ = std::make_unique<Vocoder>(*assets_->weights,execution_context(),false);
    }
    std::string family() const override { return "chotu_tts"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        prepared_voice_ = request.voice; mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override { return synthesize(request,false); }
private:
    runtime::TaskResult generate_stream(const runtime::TaskRequest & request) override { return synthesize(request,true); }
    void reset_stream_state() override {} // Every request owns fresh state; weights/graphs are retained.
    runtime::TaskResult synthesize(const runtime::TaskRequest & request, bool streaming) {
        require_prepared("Chotu run");
        const auto started = std::chrono::steady_clock::now();
        runtime::validate_spec_backed_request_options(request.options,request.option_arrays,*contract_,"Chotu");
        if (!request.option_arrays.empty()) throw runtime::InvalidRequestError("Chotu options are scalar");
        if (!request.text_input || request.text_input->text.empty() || request.audio_input)
            throw runtime::InvalidRequestError("Chotu requires nonempty text and does not accept audio input");
        if (!english(request.text_input->language) || !english(runtime::find_option(request.options,{"language"}).value_or("en")))
            throw runtime::InvalidRequestError("Chotu currently supports English only");
        auto voice_id = runtime::find_option(request.options,{"voice_id"}).value_or("af_heart");
        const auto voice = request.voice ? request.voice : prepared_voice_;
        if (voice) {
            if (voice->speaker) {
                if (voice->speaker->audio) throw runtime::InvalidRequestError("Chotu does not support voice cloning");
                if (voice->speaker->cached_voice_id) voice_id = *voice->speaker->cached_voice_id;
            }
            if (voice->style) throw runtime::InvalidRequestError("Chotu does not support style, speed or pitch overrides");
        }
        const auto speaker = assets_->voices.find(voice_id);
        if (speaker == assets_->voices.end()) throw runtime::InvalidRequestError("unknown Chotu voice: " + voice_id);
        const auto input_type = runtime::find_option(request.options,{"input_type"}).value_or("text");
        if (input_type != "text" && input_type != "phonemes") throw runtime::InvalidRequestError("Chotu input_type must be text or phonemes");
        int64_t chunk_size;
        text::TextChunkMode chunk_mode;
        try {
            chunk_size = text::parse_text_chunk_size_override(request.options).value_or(400);
            chunk_mode = text::parse_text_chunk_mode_override(request.options).value_or(text::TextChunkMode::Default);
        } catch (const std::exception & e) { throw runtime::InvalidRequestError(e.what()); }
        const auto chunks = input_type == "phonemes" ? std::vector<runtime::TaskRequest>{request} :
            runtime::chunk_text_request(request,chunk_size,chunk_mode);
        runtime::AudioBuffer audio{24000,1,{}};
        int64_t blocks = 0;
        for (const auto & chunk : chunks) {
            const auto phones = input_type == "phonemes" ? chunk.text_input->text : phonemize(chunk.text_input->text,voice_id[0] == 'b');
            std::vector<int32_t> ids;
            try { ids = phoneme_ids(phones,*assets_); }
            catch (const std::invalid_argument & e) { throw runtime::InvalidRequestError(e.what()); }
            EncoderInput enc;
            enc.voice = speaker->second; enc.kv.resize(4 * 2 * 4 * 60 * 24);
            DecoderInput dec;
            dec.voice = speaker->second; dec.kv.resize(4 * 2 * 4 * 122 * 40);
            VocoderInput voc;
            voc.voice = speaker->second;
            for (size_t pos = 0; pos < ids.size(); pos += 8) {
                const auto commit = std::min<size_t>(8,ids.size() - pos);
                enc.ids.assign(ids.begin() + pos,ids.begin() + std::min(ids.size(),pos + commit + 8));
                enc.commit = commit;
                auto encoded = encoder_->run(enc);
                dec.hidden = std::move(encoded.tensors.at("output")); dec.durations = std::move(encoded.durations); dec.commit = commit;
                enc.kv = std::move(encoded.tensors.at("new_kv")); enc.position = encoded.position;
                auto decoded = decoder_->run(dec);
                dec.kv = std::move(decoded.tensors.at("new_kv")); dec.position = decoded.position;
                voc.features = std::move(decoded.tensors.at("output")); voc.commit = decoded.committed_frames;
                auto output = vocoder_->run(voc);
                voc.state = std::move(output.state);
                audio.samples.insert(audio.samples.end(),output.audio.begin(),output.audio.end());
                if (streaming && stream_event_sink()) {
                    runtime::StreamEvent event;
                    event.audio_output = runtime::AudioBuffer{24000,1,std::move(output.audio)};
                    stream_event_sink()(event);
                }
                ++blocks;
            }
        }
        if (audio.samples.empty()) throw runtime::InvalidRequestError("Chotu text produced no speech");
        debug::trace_log_scalar("chotu_tts.text_chunks",static_cast<int64_t>(chunks.size()));
        debug::trace_log_scalar("chotu_tts.audio_blocks",blocks);
        debug::trace_log_scalar("chotu_tts.encoder_graph_builds",static_cast<int64_t>(encoder_->graph_builds()));
        debug::trace_log_scalar("chotu_tts.decoder_graph_builds",static_cast<int64_t>(decoder_->graph_builds()));
        debug::trace_log_scalar("chotu_tts.vocoder_graph_builds",static_cast<int64_t>(vocoder_->graph_builds()));
        debug::timing_log_scalar("session.wall_ms",debug::elapsed_ms(started));
        runtime::TaskResult result; result.audio_output = std::move(audio); return result;
    }
    runtime::TaskSpec task_;
    std::shared_ptr<const ModelAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<Encoder> encoder_;
    std::unique_ptr<Decoder> decoder_;
    std::unique_ptr<Vocoder> vocoder_;
    std::optional<runtime::VoiceCondition> prepared_voice_;
};
}
std::shared_ptr<runtime::IVoiceModelLoader> make_chotu_tts_loader() {
    runtime::SpecBackedVoiceModelConfig<ModelAssets> config;
    config.family = "chotu_tts"; config.load_assets = load_assets;
    config.create_session = [](const auto & task,const auto & options,auto assets,auto contract) {
        if (task.task != runtime::VoiceTaskKind::Tts || (task.mode != runtime::RunMode::Offline && task.mode != runtime::RunMode::Streaming))
            throw runtime::InvalidRequestError("Chotu supports offline/streaming TTS only");
        return std::make_unique<Session>(task,options,std::move(assets),std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
}
