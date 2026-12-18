#include "engine/community_models/chotu_tts/assets.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/chunking.h"
#include "probe_common.h"
#include <chrono>
#include <iostream>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif
namespace rt = engine::runtime;
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) { return std::chrono::duration<double,std::milli>(Clock::now() - start).count(); }
Value memory() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX info{};
    require(GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&info),sizeof(info)),"memory query failed");
    return Value::make_object({{"working_set_bytes",number(info.WorkingSetSize)},
        {"private_bytes",number(info.PrivateUsage)},{"peak_working_set_bytes",number(info.PeakWorkingSetSize)}});
#else
    return Value::make_object({});
#endif
}
}
int main(int argc,char ** argv) {
    if (argc != 4) { std::cerr << "Usage: chotu_session_probe MODEL.gguf CASES.json OUTPUT\n"; return 2; }
    try {
        const auto output = fs::u8path(argv[3]); require(!fs::exists(output),"choose a fresh output directory"); fs::create_directories(output);
        const auto registry = rt::make_default_registry(); require(registry.supports_family("chotu_tts"),"missing registered loader");
        const auto load_start = Clock::now();
        auto model = registry.load(fs::u8path(argv[1]));
        auto offline = model->create_task_session({rt::VoiceTaskKind::Tts,rt::RunMode::Offline},{});
        auto streaming = model->create_task_session({rt::VoiceTaskKind::Tts,rt::RunMode::Streaming},{});
        auto * run = dynamic_cast<rt::IOfflineVoiceTaskSession *>(offline.get());
        auto * stream = dynamic_cast<rt::IStreamingVoiceTaskSession *>(streaming.get());
        require(run && stream,"missing session interfaces");
        offline->prepare({}); streaming->prepare({});
        const double load_ms = elapsed(load_start);
        const auto manifest = json::parse_file(fs::u8path(argv[2]));
        const auto & cases = manifest.require("cases").as_array(); require(!cases.empty(),"empty session cases");
        std::set<std::string> seen;
        Value::Array reports;
        std::vector<float> first_audio;
        rt::TaskRequest first_request;
        int rejected = 0;
        for (const auto & item : cases) {
            const auto id = item.require("id").as_string();
            require(!id.empty() && id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos && seen.insert(id).second,"unsafe/duplicate case ID");
            rt::TaskRequest request;
            request.text_input = rt::Transcript{item.require("text").as_string(),"en"};
            for (const auto & option : item.require("options").as_object()) request.options[option.first] = option.second.as_string();
            if (const auto * arrays = item.find("option_arrays"))
                for (const auto & option : arrays->as_object())
                    for (const auto & value : option.second.as_array()) request.option_arrays[option.first].push_back(value.as_string());
            if (const auto * expected = item.find("expected_phonemes")) {
                const auto actual = phonemize(request.text_input->text,request.options.at("voice_id")[0] == 'b');
                if (actual != expected->as_string()) throw std::runtime_error("frontend mismatch " + id + "\nactual: " + actual + "\nreference: " + expected->as_string());
            }
            const auto phones = request.option_arrays.find("phonemes");
            const auto chunk_count = phones != request.option_arrays.end() ? phones->second.size() :
                rt::chunk_text_request(request,400,engine::text::TextChunkMode::Default).size();
            size_t samples = 0, events = 0;
            double wall_ms = 0;
            {
                const auto started = Clock::now();
                auto result = run->run(request); wall_ms = elapsed(started);
                require(result.audio_output && result.audio_output->sample_rate == 24000 && result.audio_output->channels == 1,"invalid session audio");
                const auto & audio = result.audio_output->samples; samples = audio.size(); require(samples > 0,"empty session audio");
                for (auto sample : audio) require(std::isfinite(sample) && std::abs(sample) <= .99F,"invalid PCM");
                write(output / (id + ".f32"),audio.data(),audio.size() * sizeof(float));
                if (reports.empty()) { first_request = request; first_audio = audio; }
                if (const auto * repeat = item.find("same_as_first"); repeat && repeat->as_bool()) require(audio == first_audio,"request state leaked across reuse");
                std::vector<float> emitted;
                stream->set_stream_event_sink([&](const rt::StreamEvent & event) {
                    require(event.audio_output && event.audio_output->sample_rate == 24000 && event.audio_output->channels == 1,"invalid event audio");
                    const auto & data = event.audio_output->samples; require(!data.empty(),"empty audio event");
                    emitted.insert(emitted.end(),data.begin(),data.end()); ++events;
                });
                stream->start_stream(request);
                const auto completed = stream->finish_stream();
                stream->set_stream_event_sink({});
                require(completed.audio_output && completed.audio_output->samples == audio && emitted == audio,"stream/offline/concatenation mismatch");
                require(events > 0,"stream emitted no audio");
                if (reports.empty() || id == "shared_longform") require(events > 1,"long stream never emitted multiple blocks");
            }
            reports.push_back(Value::make_object({{"id",string(id)},{"samples",number(samples)},{"wall_ms",number(wall_ms)},
                {"rtf",number(wall_ms / (samples / 24.0))},{"events",number(events)},
                {"text_chunks",number(chunk_count)},{"memory_after_release",memory()}}));
        }
        auto invalid = [&](rt::TaskRequest request) {
            bool failed = false;
            try { (void)run->run(request); } catch (const rt::InvalidRequestError &) { failed = true; }
            if (!failed) throw std::runtime_error("invalid request accepted at index " + std::to_string(rejected));
            ++rejected;
        };
        auto bad = first_request; bad.options["voice_id"] = "missing"; invalid(bad);
        bad = first_request; bad.text_input->language = "es"; invalid(bad);
        bad = first_request; bad.options["speed"] = "2"; invalid(bad);
        bad = first_request; bad.options["input_type"] = "invalid"; invalid(bad);
        bad = first_request; bad.option_arrays.clear(); bad.text_input->text.clear(); invalid(bad);
        bad = first_request; bad.options["text_chunk_size"] = "0"; invalid(bad);
        bad = first_request; bad.audio_input = rt::AudioBuffer{}; invalid(bad);
        bad = first_request; bad.option_arrays["voice_id"] = {"af_heart"}; invalid(bad);
        bad = first_request; bad.option_arrays["phonemes"] = {}; invalid(bad);
        bad = first_request; bad.option_arrays["phonemes"] = {""}; invalid(bad);
        bad = first_request; bad.option_arrays["phonemes"] = {"\x01"}; invalid(bad);
        bad = first_request; bad.option_arrays.clear(); bad.options["phonemes"] = "hello"; invalid(bad);
        bad = first_request; bad.options["language"] = "es"; invalid(bad);
        require(first_request.option_arrays.count("phonemes"),"first case must supply phonemes");
        auto explicit_phones = first_request;
        explicit_phones.text_input->text = "This text must be ignored.";
        explicit_phones.options["text_chunk_size"] = "1";
        require(run->run(explicit_phones).audio_output->samples == first_audio,"phonemes did not override text/chunking");
        explicit_phones.text_input.reset();
        require(run->run(explicit_phones).audio_output->samples == first_audio,"phonemes-only request failed");
        for (const auto & language : {"EN_us","en-GB","English","en"}) {
            explicit_phones.options["language"] = language;
            require(run->run(explicit_phones).audio_output->samples == first_audio,"English alias changed audio");
        }
        explicit_phones.option_arrays["phonemes"].push_back(first_request.option_arrays.at("phonemes").front());
        auto doubled = first_audio; doubled.insert(doubled.end(),first_audio.begin(),first_audio.end());
        require(run->run(explicit_phones).audio_output->samples == doubled,"phoneme sentences leaked state");
        std::vector<float> listed_events;
        stream->set_stream_event_sink([&](const rt::StreamEvent & event) {
            const auto & pcm = event.audio_output->samples;
            listed_events.insert(listed_events.end(),pcm.begin(),pcm.end());
        });
        stream->start_stream(explicit_phones);
        require(stream->finish_stream().audio_output->samples == doubled && listed_events == doubled,"phoneme-list streaming mismatch");
        listed_events.clear();
        explicit_phones.option_arrays["phonemes"].push_back("\x01");
        bool invalid_list = false;
        try { stream->start_stream(explicit_phones); } catch (const rt::InvalidRequestError &) { invalid_list = true; }
        require(invalid_list && listed_events.empty(),"invalid phoneme list emitted partial audio");
        stream->set_stream_event_sink({});
        require(run->run(first_request).audio_output->samples == first_audio,"failed request changed next audio");
        stream->set_stream_event_sink([](const rt::StreamEvent &) { throw std::runtime_error("intentional sink failure"); });
        bool interrupted = false;
        try { stream->start_stream(first_request); } catch (const std::runtime_error &) { interrupted = true; }
        require(interrupted,"sink failure not propagated"); stream->set_stream_event_sink({});
        stream->start_stream(first_request);
        require(stream->finish_stream().audio_output->samples == first_audio,"failed stream changed next audio");
        write_json(output / "report.json",Value::make_object({{"cases",Value::make_array(std::move(reports))},
            {"load_two_sessions_ms",number(load_ms)},{"invalid_requests_rejected",number(rejected)},
            {"sink_recovery",Value::make_bool(true)},{"phoneme_contract",Value::make_bool(true)}}));
        std::cout << "Passed " << cases.size() << " session cases; rejected " << rejected << " invalid requests\n";
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
    return 0;
}
