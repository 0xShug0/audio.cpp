#include "engine/community_models/ditto/lmdm.h"
#include "engine/community_models/ditto/pipeline.h"
#include "engine/framework/modules/speech_encoders/wav2vec2_encoder.h"
#include "engine/framework/vision/runtimes/liveportrait_runtime.h"
#include "engine/framework/debug/profiler.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>

int main(int argc,char ** argv) {
    const auto start=std::chrono::steady_clock::now();
    try {
        std::map<std::string,std::string> options;
        for (int i=1;i<argc;++i) {
            const std::string key=argv[i];if (key=="--log") continue;
            if (i+1==argc) throw std::invalid_argument("Missing option value");
            options[key]=argv[++i];
        }
        engine::debug::configure_logging({true,options.at("--log-file")});
        const auto assets=engine::community_models::ditto::load_assets(options.at("--model"));
        const auto fixture=engine::assets::open_tensor_source(options.at("--reference"));
        const auto backend=options.at("--backend");
        engine::core::ExecutionContext execution({backend=="cuda"?engine::core::BackendType::Cuda:
            backend=="vulkan"?engine::core::BackendType::Vulkan:engine::core::BackendType::Cpu,0,8});
        const auto check=[&](const std::string & key,const std::vector<float> & actual) {
            const auto expected=fixture->require_f32(key);
            if (actual.size()!=expected.size()) throw std::runtime_error(key+": shape mismatch");
            double dot=0,aa=0,bb=0,max_error=0;
            for (size_t i=0;i<actual.size();++i) {
                if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) throw std::runtime_error(key+": nonfinite value");
                dot+=double(actual[i])*expected[i];aa+=double(actual[i])*actual[i];bb+=double(expected[i])*expected[i];
                max_error=std::max(max_error,std::abs(double(actual[i])-expected[i]));
            }
            const double cosine=dot/std::sqrt(aa*bb);
            engine::debug::timing_log_scalar("ditto."+key+".cosine",cosine);
            engine::debug::timing_log_scalar("ditto."+key+".max_abs",max_error);
            if (!std::isfinite(cosine) || cosine<.99999) {
                engine::debug::trace_log_f32(key+".actual",{static_cast<int64_t>(actual.size())},actual);
                engine::debug::trace_log_f32(key+".expected",{static_cast<int64_t>(expected.size())},expected);
                throw std::runtime_error(key+": parity gate failed");
            }
        };
        if (options.at("--mode")=="hubert") {
            engine::modules::Wav2Vec2EncoderConfig config;
            config.attention_prefix_tokens=assets->hubert->require_metadata("encoder.layers.0.attention.prefix_key").shape[2];
            auto encoder=engine::modules::Wav2Vec2EncoderRuntime::load_from_tensor_source(assets->hubert,execution.config(),config);
            auto input=fixture->require_f32("hubert_input");
            const float mean=assets->hubert->require_f32("input.mean")[0],sd=assets->hubert->require_f32("input.std")[0];
            for (auto & x:input) x=(x-mean)/sd;
            const auto actual=encoder.encode(input,1,static_cast<int64_t>(input.size())).hidden_states;
            check("hubert_features",actual);
            auto changed=input;for (auto & x:changed) x*=.8f;
            (void)encoder.encode(changed,1,static_cast<int64_t>(changed.size()));
            if (encoder.encode(input,1,static_cast<int64_t>(input.size())).hidden_states!=actual)
                throw std::runtime_error("HuBERT A/B/A changed output");
            encoder.release_runtime_graph();
            if (encoder.encode(input,1,static_cast<int64_t>(input.size())).hidden_states!=actual)
                throw std::runtime_error("HuBERT release/reprepare changed output");
        } else if (options.at("--mode")=="lmdm") {
            engine::community_models::ditto::LmdmRuntime motion(*assets->lmdm,execution,
                engine::community_models::ditto::LmdmConfig::from_json(assets->config));
            const auto input=fixture->require_f32("motion_noise"),initial=fixture->require_f32("motion_initial"),audio=fixture->require_f32("motion_audio");
            const auto actual=motion.predict(input,initial,audio,700.f,2.f);check("motion_prediction",actual);
            auto changed=audio;for (auto & x:changed) x*=.8f;
            if (motion.predict(input,initial,changed,500.f,1.f)==actual) throw std::runtime_error("LMDM ignored conditioning");
            if (motion.predict(input,initial,audio,700.f,2.f)!=actual) throw std::runtime_error("LMDM A/B/A changed output");
            for (const int steps:{4,50}) {
                const auto suffix=std::to_string(steps);
                const auto noise=fixture->require_f32("ddim_initial_"+suffix),step_noise=fixture->require_f32("ddim_noise_"+suffix);
                const auto sample=motion.sample_ddim(noise,initial,audio,step_noise,steps,2.f);
                check("ddim_sample_"+suffix,sample);
                if (motion.sample_ddim(noise,initial,audio,step_noise,steps,2.f)!=sample)
                    throw std::runtime_error("DDIM reuse changed output");
            }
        } else if (options.at("--mode")=="eyes") {
            engine::community_models::ditto::EyeLandmarkRuntime eyes(*assets->eye,
                assets->resources.parse_json("eye_config"),execution);
            const auto landmarks=eyes.extract(fixture->require_f32("eye_input"),512);
            check("eye_landmarks",landmarks);
            const auto attributes=engine::community_models::ditto::eye_attributes(landmarks);
            check("eye_attributes",std::vector<float>(attributes.begin(),attributes.end()));
        } else if (options.at("--mode")=="composite") {
            engine::community_models::ditto::SourceComposition source;
            const auto shape=fixture->require_metadata("source_background").shape;
            source.height=static_cast<int>(shape.at(0));source.width=static_cast<int>(shape.at(1));
            const auto background=fixture->require_f32("source_background");
            source.background.resize(background.size());
            std::transform(background.begin(),background.end(),source.background.begin(),[](float x){return static_cast<uint8_t>(x);});
            source.mask=fixture->require_f32("source_mask");
            const auto matrix=fixture->require_f32("source_transform");
            std::copy(matrix.begin(),matrix.end(),source.crop_to_source.begin());
            const auto pixels=fixture->require_f32("rendered");
            const auto serial=engine::community_models::ditto::composite_frame(pixels,source,1);
            std::vector<float> planar(serial.size());
            const size_t count=static_cast<size_t>(source.height)*source.width;
            for (size_t i=0;i<count;++i) for (size_t c=0;c<3;++c)
                planar[c*count+i]=std::to_integer<uint8_t>(serial[i*3+c])/255.f;
            check("composited",planar);
            if (engine::community_models::ditto::composite_frame(pixels,source,8)!=serial)
                throw std::runtime_error("Parallel compositor changed pixels");
        } else if (options.at("--mode")=="transform") {
            const auto flat=fixture->require_f32("motion");
            engine::community_models::ditto::PortraitMotion motion;
            const size_t widths[]={66,66,66,3,63,1,63};
            size_t offset=0;
            for (size_t i=0;i<motion.size();++i) {
                motion[i].assign(flat.begin()+offset,flat.begin()+offset+widths[i]);
                offset+=widths[i];
            }
            check("source_keypoints",engine::community_models::ditto::transform_keypoints(motion));
        } else {
            engine::modules::LivePortraitRuntimeConfig config;
            if (options.count("--precision") && options.at("--precision")=="f16") {
                config.cudnn=true;config.f16_activations=true;config.weight_type=engine::assets::TensorStorageType::F16;
            }
            engine::modules::LivePortraitRuntime portrait(*assets->renderer,execution,config);
            const auto mode=options.at("--mode");
            if (mode=="source") {
                engine::community_models::ditto::PortraitPreparationRuntime source(execution,assets,portrait);
                check("source_portrait",source.prepare(options.at("--portrait"),true));
            } else if (mode=="appearance") {
                const auto input=fixture->require_f32("image");
                const auto output=portrait.extract_appearance(input);check("appearance",output);
                if (portrait.extract_appearance(input)!=output) throw std::runtime_error("Appearance reuse changed output");
            } else if (mode=="motion") {
                const auto output=portrait.extract_motion(fixture->require_f32("image"));
                std::vector<float> flat;for (const auto & values:output) flat.insert(flat.end(),values.begin(),values.end());
                check("motion",flat);
            } else if (mode=="warp") {
                check("warped",portrait.warp_features(fixture->require_f32("appearance"),
                    fixture->require_f32("source_keypoints"),fixture->require_f32("driving_keypoints")));
            } else if (mode=="stitch") {
                check("stitched",portrait.stitch_keypoints(fixture->require_f32("source_keypoints"),fixture->require_f32("driving_keypoints")));
            } else if (mode=="decode") {
                check("decoded",portrait.decode_features(fixture->require_f32("warped")));
            } else if (mode=="render") {
                const auto appearance=fixture->require_f32("appearance"),source=fixture->require_f32("source_keypoints"),driving=fixture->require_f32("driving_keypoints");
                portrait.set_source(appearance,source);
                const auto output=portrait.render_frame(driving);check("rendered",output);
                auto changed=driving;for (auto & x:changed) x+=.001f;
                (void)portrait.render_frame(changed);
                if (portrait.render_frame(driving)!=output) throw std::runtime_error("Renderer A/B/A changed output");
                portrait.release_graphs();portrait.set_source(appearance,source);
                if (portrait.render_frame(driving)!=output) throw std::runtime_error("Renderer release/reprepare changed output");
            } else throw std::invalid_argument("Unknown DITTO component mode");
        }
        engine::debug::timing_log_scalar("session.wall_ms",engine::debug::elapsed_ms(start));
        return 0;
    } catch (const std::exception & error) {
        engine::debug::timing_log_scalar("session.wall_ms",engine::debug::elapsed_ms(start));
        std::cerr<<error.what()<<'\n';return 1;
    }
}
