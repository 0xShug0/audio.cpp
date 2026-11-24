#include "engine/framework/runtime/registry.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/debug/profiler.h"
#include <algorithm>
#include <iostream>

using namespace engine;

int main(int argc,char ** argv) {
    const auto started=std::chrono::steady_clock::now();
    try {
        if (argc!=8 || std::string(argv[7])!="--log")
            throw std::runtime_error("Usage: ditto_session_test MODEL PORTRAIT AUDIO BACKEND smoke|lifecycle LOG --log");
        debug::configure_logging({true,argv[6]});
        const bool smoke=std::string(argv[5])=="smoke";
        if (!smoke && std::string(argv[5])!="lifecycle") throw std::invalid_argument("Unknown test mode");
        runtime::SessionOptions options;
        const std::string backend=argv[4];
        if (backend=="cuda") options.backend.type=core::BackendType::Cuda;
        else if (backend=="vulkan") options.backend.type=core::BackendType::Vulkan;
        else if (backend=="cpu") options.backend.type=core::BackendType::Cpu;
        else throw std::invalid_argument("Unknown backend");
        options.backend.threads=8;
        const auto wav=audio::read_wav_f32(std::filesystem::path(argv[3]));
        const size_t samples=smoke?1920:64000;
        if (wav.sample_rate!=16000 || wav.channels!=1 || wav.samples.size()<samples)
            throw std::runtime_error("Test requires mono 16 kHz audio of sufficient duration");
        auto registry=runtime::make_default_registry();
        runtime::ModelLoadRequest load;load.model_path=argv[1];load.family_hint="ditto";
        auto model=registry.load(load);
        auto owner=model->create_task_session({runtime::VoiceTaskKind::AudioGeneration,runtime::RunMode::Offline},options);
        owner->prepare({});
        auto * offline=dynamic_cast<runtime::IOfflineVoiceTaskSession *>(owner.get());
        if (!offline) throw std::runtime_error("Missing offline interface");
        runtime::TaskRequest request;
        // Blink scheduling depends on the known final duration. Disable eye
        // driving to isolate chunk/overlap equivalence for an unknown-length stream.
        request.options={{"reference_image_file",argv[2]},{"paste_back","false"},
            {"drive_eyes","false"},{"seed","42"},{"num_inference_steps",smoke?"1":"50"}};
        request.audio_input=runtime::AudioBuffer{16000,1,{wav.samples.begin(),wav.samples.begin()+samples}};
        const auto validate=[&](const auto & frames,size_t count) {
            if (frames.size()!=count) throw std::runtime_error("Missing or duplicate video frames");
            for (const auto & frame:frames) {
                if (frame.payload.size()!=512ull*512*3) throw std::runtime_error("Invalid RGB frame size");
                const auto bounds=std::minmax_element(frame.payload.begin(),frame.payload.end());
                if (*bounds.first==*bounds.second) throw std::runtime_error("Constant video frame");
            }
        };
        const auto equal=[&](const auto & expected,const auto & actual) {
            validate(actual,expected.size());
            for (size_t i=0;i<expected.size();++i)
                if (expected[i].payload!=actual[i].payload)
                    throw std::runtime_error("Request reuse or streaming changed frame "+std::to_string(i));
        };
        const auto first=offline->run(request).output_artifacts;
        validate(first,(samples+639)/640);
        if (!smoke) {
            request.audio_input->samples.resize(16000);
            validate(offline->run(request).output_artifacts,25);
            request.audio_input->samples.assign(wav.samples.begin(),wav.samples.begin()+samples);
            equal(first,offline->run(request).output_artifacts);
            auto * resettable=dynamic_cast<runtime::IStreamingVoiceTaskSession *>(owner.get());
            if (!resettable) throw std::runtime_error("Missing reset interface");
            resettable->reset();owner->prepare({});
            equal(first,offline->run(request).output_artifacts);
            owner.reset();
            owner=model->create_task_session({runtime::VoiceTaskKind::AudioGeneration,runtime::RunMode::Streaming},options);
            owner->prepare({});
            auto * stream=dynamic_cast<runtime::IStreamingVoiceTaskSession *>(owner.get());
            if (!stream) throw std::runtime_error("Missing streaming interface");
            for (const size_t block:{size_t(3200),size_t(2003)}) {
                std::vector<runtime::VoiceArtifact> frames;
                stream->set_stream_event_sink(block==3200?runtime::StreamEventCallback([&](const auto & event) {
                    frames.insert(frames.end(),event.output_artifacts.begin(),event.output_artifacts.end());
                }):runtime::StreamEventCallback{});
                stream->start_stream(request);
                for (size_t offset=0;offset<samples;offset+=block) {
                    const auto end=std::min(samples,offset+block);
                    auto event=stream->process_audio_chunk({16000,1,static_cast<int64_t>(offset),
                        {wav.samples.begin()+offset,wav.samples.begin()+end}});
                    frames.insert(frames.end(),event.output_artifacts.begin(),event.output_artifacts.end());
                }
                auto result=stream->finalize();
                frames.insert(frames.end(),result.output_artifacts.begin(),result.output_artifacts.end());
                equal(first,frames);
            }
        }
        debug::timing_log_scalar("session.wall_ms",debug::elapsed_ms(started));
        std::cout<<"PASS: "<<(smoke?"complete model smoke":"long/short/long, reset/reprepare, offline/streaming, callback/pull and fragmented audio")<<'\n';
        return 0;
    } catch (const std::exception & error) {
        debug::timing_log_scalar("session.wall_ms",debug::elapsed_ms(started));
        std::cerr<<error.what()<<'\n';return 1;
    }
}
