# Model-specific component tests, checkpoint tests and manual parity probes.
# Included only when ENGINE_BUILD_MODEL_TESTS is enabled.

# mesm-tts frontend checks run without a checkpoint or espeak-ng.
add_engine_test(mesm_tts_frontend_test tests/unittests/test_mesm_tts_frontend.cpp)
if (NOT mesm_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    target_sources(mesm_tts_frontend_test PRIVATE
        src/community_models/mesm_tts/frontend.cpp
        src/community_models/mesm_tts/assets.cpp)
endif()

# Manual parity checks require a GGUF and reference fixtures.
foreach(component text_side decoder vocoder voice_decoder voice_vocoder)
    add_engine_test_target(mesm_tts_${component}_parity tests/mesm_tts/${component}_parity.cpp)
    if (NOT mesm_tts IN_LIST AUDIOCPP_LINKED_MODELS)
        string(REGEX REPLACE "^voice_" "" implementation "${component}")
        target_sources(mesm_tts_${component}_parity PRIVATE
            src/community_models/mesm_tts/assets.cpp
            src/community_models/mesm_tts/${implementation}.cpp)
        if (NOT implementation STREQUAL "vocoder")
            target_sources(mesm_tts_${component}_parity PRIVATE src/community_models/mesm_tts/weights.cpp)
        endif()
    endif()
endforeach()

# Experimental native encoder/duration parity; no ONNX Runtime linkage.
add_engine_test_target(chotu_encoder_parity tests/chotu_tts/encoder_parity.cpp)
add_engine_test_target(chotu_decoder_parity tests/chotu_tts/encoder_parity.cpp)
target_compile_definitions(chotu_decoder_parity PRIVATE CHOTU_DECODER_PROBE)
add_engine_test_target(chotu_vocoder_parity tests/chotu_tts/vocoder_parity.cpp)
if (NOT chotu_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    target_sources(chotu_encoder_parity PRIVATE src/community_models/chotu_tts/encoder.cpp)
    target_sources(chotu_decoder_parity PRIVATE src/community_models/chotu_tts/encoder.cpp src/community_models/chotu_tts/decoder.cpp)
    target_sources(chotu_vocoder_parity PRIVATE src/community_models/chotu_tts/encoder.cpp src/community_models/chotu_tts/decoder.cpp src/community_models/chotu_tts/vocoder.cpp)
endif()
if (chotu_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(chotu_session_probe tests/chotu_tts/session_probe.cpp)
    if (WIN32)
        target_link_libraries(chotu_session_probe PRIVATE psapi)
    endif()
endif()

# Optional Chotu ONNX reference probe. This is not a registered model family.
set(AUDIOCPP_CHOTU_ORT_ROOT "" CACHE PATH "ONNX Runtime SDK for the Chotu C++ reference probe")
if (AUDIOCPP_CHOTU_ORT_ROOT)
    # Re-resolve when switching SDK roots instead of retaining a previous SDK.
    unset(CHOTU_ORT_INCLUDE CACHE)
    unset(CHOTU_ORT_LIBRARY CACHE)
    find_path(CHOTU_ORT_INCLUDE onnxruntime_cxx_api.h PATHS "${AUDIOCPP_CHOTU_ORT_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
    find_library(CHOTU_ORT_LIBRARY onnxruntime PATHS "${AUDIOCPP_CHOTU_ORT_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
    add_engine_test_target(chotu_ort_probe tests/chotu_tts/onnx_probe.cpp)
    target_sources(chotu_ort_probe PRIVATE src/models/kokoro_tts/g2p_multilingual.cpp)
    target_include_directories(chotu_ort_probe PRIVATE "${CHOTU_ORT_INCLUDE}")
    target_link_libraries(chotu_ort_probe PRIVATE "${CHOTU_ORT_LIBRARY}")
    if (WIN32)
        target_link_libraries(chotu_ort_probe PRIVATE psapi)
        add_custom_command(TARGET chotu_ort_probe POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${AUDIOCPP_CHOTU_ORT_ROOT}/lib/onnxruntime.dll" "$<TARGET_FILE_DIR:chotu_ort_probe>")
    endif()
endif()

if (neutts_mini IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(neutts_mini_voice_test tests/neutts_mini/test_voice.cpp)
    target_sources(neutts_mini_voice_test PRIVATE
        src/models/neutts_mini/assets.cpp
        src/models/neutts_mini/codec.cpp
        src/models/neutts_mini/frontend.cpp
        src/models/neutts_mini/generator.cpp)
endif()

if (voxtream3 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(voxtream3_test tests/voxtream3/test_voxtream3.cpp)
    target_include_directories(voxtream3_test PRIVATE external/utf8proc)
    target_sources(voxtream3_test PRIVATE
        src/community_models/voxtream3/phonemes.cpp
        src/community_models/voxtream3/llama3_decoder.cpp
        src/community_models/voxtream3/codec.cpp
        src/community_models/voxtream3/speaker.cpp)
endif()

# Haru checkpoint-level parity and conversation probes use the normal model objects.
if (haru IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(haru_meanflow_parity tests/haru/meanflow_parity.cpp)
    add_engine_test_target(haru_backbone_parity tests/haru/backbone_parity.cpp)
    add_engine_test_target(haru_codec_parity tests/haru/codec_parity.cpp)
    add_engine_test_target(haru_conversation_probe tests/haru/conversation_probe.cpp)
    add_engine_test_target(haru_iq_ffn_parity tests/haru/iq_ffn_parity.cpp)
    target_include_directories(haru_iq_ffn_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/community_models/haru)
endif()

# Checkpoint-dependent framework runtimes; invokes no model session.
add_engine_test_target(framework_encoder_lifecycle_test tests/runtimes/runtime_lifecycle.cpp)
target_sources(framework_encoder_lifecycle_test PRIVATE app/cli/args.cpp)
target_include_directories(framework_encoder_lifecycle_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
foreach(adapter IN ITEMS piper_tts inflect_v2 vibevoice neutts irodori_tts pocket_tts_small longcat_audiodit2 voxcpm1 voxcpm2 mira_tts)
    if (adapter IN_LIST AUDIOCPP_LINKED_MODELS)
        string(TOUPPER "${adapter}" adapter_name)
        target_compile_definitions(framework_encoder_lifecycle_test PRIVATE "LIFECYCLE_${adapter_name}")
    endif()
endforeach()

# qwen_audio_jev
if (qwen_audio_jev IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(qwen_audio_jev_reference tests/qwen_audio_jev/reference.cpp)
    target_sources(qwen_audio_jev_reference PRIVATE app/cli/args.cpp)
    target_include_directories(qwen_audio_jev_reference PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_engine_test_target(qwen_audio_jev_session_lifecycle tests/qwen_audio_jev/session_lifecycle.cpp)
    target_sources(qwen_audio_jev_session_lifecycle PRIVATE app/cli/args.cpp)
    target_include_directories(qwen_audio_jev_session_lifecycle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# talkinghead
if (talkinghead IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(talkinghead_components tests/talkinghead/components.cpp)
    add_engine_test_target(talkinghead_gestures_test tests/talkinghead/gestures.cpp)
endif()

# ace_step
if (ace_step IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(ace_step_reference_audio_test tests/ace_step/reference_audio.cpp --log)
    add_engine_test_target(ace_step_timbre_cache_probe tests/ace_step/timbre_cache_probe.cpp)
endif()

# ASR timestamp clock contract; explicit checkpoint-dependent invocation.
add_engine_test_target(asr_timestamp_sample_rate_test tests/audio/asr_timestamp_sample_rate.cpp)
target_sources(asr_timestamp_sample_rate_test PRIVATE app/cli/args.cpp)
target_include_directories(asr_timestamp_sample_rate_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# asr_standalone_gguf
if (hviske_asr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(asr_standalone_gguf_test tests/unittests/test_asr_standalone_gguf.cpp)
    target_sources(asr_standalone_gguf_test PRIVATE src/models/hviske_asr/assets.cpp)
    target_compile_definitions(asr_standalone_gguf_test PRIVATE
        ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}"
    )
endif()

# audio8_asr
if (audio8_asr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(test_audio8_asr_golden_transcription
        tests/audio8_asr/test_audio8_asr_golden_transcription.cpp
    )
    target_compile_definitions(test_audio8_asr_golden_transcription PRIVATE
        ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(test_audio8_asr_golden_transcription PRIVATE engine_runtime ggml)
    target_include_directories(test_audio8_asr_golden_transcription PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_audio8_asr_golden_transcription PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_executable(test_audio8_asr_units
        tests/audio8_asr/test_audio8_asr_units.cpp
    )
    target_link_libraries(test_audio8_asr_units PRIVATE engine_runtime ggml)
    target_include_directories(test_audio8_asr_units PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_audio8_asr_units PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(
        NAME test_audio8_asr_units
        COMMAND test_audio8_asr_units
    )
endif()

# audio8_tts
if (audio8_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(audio8_tts_falcon_kv_cache_test tests/unittests/test_audio8_tts_falcon_kv_cache.cpp)
    target_include_directories(audio8_tts_falcon_kv_cache_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/community_models/audio8_tts)
    set(AUDIOCPP_AUDIO8_TTS_TEST_MODEL
        "${CMAKE_CURRENT_SOURCE_DIR}/models/Audio8-TTS-Realistic-0.6B-GGUF/audio8-tts-realistic-0.6b-q8_0.gguf"
        CACHE FILEPATH "Local Audio8 TTS Realistic-Air GGUF for model tests")
    add_engine_test(audio8_tts_decode_regressions_test
        tests/audio8_tts/test_decode_regressions.cpp "${AUDIOCPP_AUDIO8_TTS_TEST_MODEL}")
    set_tests_properties(audio8_tts_decode_regressions_test PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 300)
    add_engine_test(audio8_tts_streaming_session_test
        tests/audio8_tts/test_streaming_session.cpp "${AUDIOCPP_AUDIO8_TTS_TEST_MODEL}")
    set_tests_properties(audio8_tts_streaming_session_test PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 300)
    set(AUDIOCPP_AUDIO8_TTS_FALCON_TEST_MODEL "" CACHE FILEPATH "Optional Audio8 TTS Preview 0.1B Falcon GGUF")
    if(AUDIOCPP_AUDIO8_TTS_FALCON_TEST_MODEL)
        add_test(NAME audio8_tts_falcon_streaming_session_test
            COMMAND audio8_tts_streaming_session_test "${AUDIOCPP_AUDIO8_TTS_FALCON_TEST_MODEL}")
        set_tests_properties(audio8_tts_falcon_streaming_session_test PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 300)
    endif()
endif()

# auk
if (auk IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(auk_conditioning_test tests/auk/conditioning_test.cpp)
    target_sources(auk_conditioning_test PRIVATE
        src/community_models/auk/audio_conditioning.cpp
        src/community_models/auk/conditioning.cpp)
    add_engine_test_target(auk_flow_test tests/auk/flow_test.cpp)
    target_sources(auk_flow_test PRIVATE
        src/community_models/auk/audio_conditioning.cpp
        src/community_models/auk/conditioning.cpp
        src/community_models/auk/flow.cpp
        src/community_models/auk/session.cpp
        src/community_models/auk/vae.cpp)
    target_link_libraries(auk_flow_test PRIVATE yaml_vendor)
    add_engine_test_target(auk_vae_test tests/auk/vae_test.cpp)
    target_sources(auk_vae_test PRIVATE src/community_models/auk/vae.cpp)
endif()

# beat_this
if (beat_this IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(beat_this_probe tests/beat_this/probe.cpp)
endif()

# tinyasr
if (tinyasr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(tinyasr_encoder_test tests/tinyasr/encoder.cpp)
    add_engine_test(tinyasr_encoder_kernels_test tests/tinyasr/encoder_kernels.cpp)
    add_engine_test_target(tinyasr_probe tests/tinyasr/probe.cpp)
endif()

# campplus_shared_default_probe
add_engine_test_target(campplus_shared_default_probe tests/glm_tts/campplus_shared_default_probe.cpp)
set_target_properties(campplus_shared_default_probe PROPERTIES EXCLUDE_FROM_ALL TRUE)
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(campplus_shared_default_probe PRIVATE OpenMP::OpenMP_CXX)
endif()

# c_api
if (AUDIOCPP_BUILD_C_API)
    if (GGML_BACKEND_DL)
        set(AUDIOCPP_C_API_LAYOUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/capi-library-layout")
        set(AUDIOCPP_C_API_LAYOUT_ENV
            "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:audiocpp>:$ENV{LD_LIBRARY_PATH}")
        if (WIN32)
            set(AUDIOCPP_C_API_LAYOUT_ENV "PATH=$<TARGET_FILE_DIR:audiocpp>;$ENV{PATH}")
        endif()
        if ((APPLE) AND NOT ((WIN32)))
            set(AUDIOCPP_C_API_LAYOUT_ENV
                "DYLD_LIBRARY_PATH=$<TARGET_FILE_DIR:audiocpp>:$ENV{DYLD_LIBRARY_PATH}")
        endif()
    endif()
    include(ProcessorCount)
    ProcessorCount(AUDIOCPP_C_API_TEST_THREADS)
    if (AUDIOCPP_C_API_TEST_THREADS EQUAL 0)
        set(AUDIOCPP_C_API_TEST_THREADS 4)
    endif()
    if (GGML_BACKEND_DL)
        add_test(NAME audiocpp_c_api_library_layout
            COMMAND ${CMAKE_COMMAND} -E env
            "${AUDIOCPP_C_API_LAYOUT_ENV}"
            "${AUDIOCPP_C_API_LAYOUT_DIR}/$<TARGET_FILE_NAME:audiocpp_c_api_path_test>"
            "${CMAKE_CURRENT_SOURCE_DIR}/assets/framework/models/silero_vad"
            "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav")
        set_tests_properties(audiocpp_c_api_library_layout PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    if (Python3_Interpreter_FOUND)
        add_test(NAME audiocpp_c_api_parity
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/capi/parity.py"
            --build-dir "${CMAKE_BINARY_DIR}"
            --models-root "${AUDIOCPP_C_API_MODEL_ROOT}"
            --audio "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav"
            --threads "${AUDIOCPP_C_API_TEST_THREADS}")
        set_tests_properties(audiocpp_c_api_parity PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_executable(audiocpp_c_api_model_test tests/capi/model_test.c)
    target_link_libraries(audiocpp_c_api_model_test PRIVATE audiocpp)
    set_target_properties(audiocpp_c_api_model_test PROPERTIES C_STANDARD 99)
    add_test(NAME audiocpp_c_api_model
        COMMAND audiocpp_c_api_model_test
        "${AUDIOCPP_C_API_MODEL_ROOT}"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav"
        "cpu"
        ""
        "${AUDIOCPP_C_API_TEST_THREADS}")
    set_tests_properties(audiocpp_c_api_model PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(audiocpp_c_api_path_test tests/capi/path_test.c)
    target_link_libraries(audiocpp_c_api_path_test PRIVATE audiocpp)
    set_target_properties(audiocpp_c_api_path_test PROPERTIES C_STANDARD 99)
    add_test(NAME audiocpp_c_api_path
        COMMAND audiocpp_c_api_path_test
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/framework/models/silero_vad"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav")
    if (GGML_BACKEND_DL)
        add_custom_command(TARGET audiocpp_c_api_path_test POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "${AUDIOCPP_C_API_LAYOUT_DIR}"
            COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:audiocpp_c_api_path_test>"
            "${AUDIOCPP_C_API_LAYOUT_DIR}/$<TARGET_FILE_NAME:audiocpp_c_api_path_test>")
    endif()
    find_package(Threads REQUIRED)
    add_executable(audiocpp_c_api_cancel_test tests/capi/cancel_test.c)
    target_link_libraries(audiocpp_c_api_cancel_test PRIVATE audiocpp Threads::Threads)
    set_target_properties(audiocpp_c_api_cancel_test PROPERTIES C_STANDARD 99)
    add_test(NAME audiocpp_c_api_cancel
        COMMAND audiocpp_c_api_cancel_test
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/framework/models/marblenet_vad"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav"
        "cpu" "1" "150" "100")
    add_test(NAME audiocpp_c_api_cancel_silero
        COMMAND audiocpp_c_api_cancel_test
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/framework/models/silero_vad"
        "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav"
        "cpu" "1" "150" "100")
endif()

# causal_decoder_chunked_prefill
add_engine_test(causal_decoder_chunked_prefill_test tests/unittests/test_causal_decoder_chunked_prefill.cpp)

# chatterbox
if (chatterbox IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(chatterbox_text_tokenizer_test tests/unittests/test_chatterbox_text_tokenizer.cpp)
    # Manual parity probe: reference ids from tests/chatterbox/chatterbox_reference_ids.py.
    add_executable(chatterbox_cjk_tokens tests/chatterbox/chatterbox_cjk_tokens_main.cpp)
    target_link_libraries(chatterbox_cjk_tokens PRIVATE engine_runtime)
endif()

# confucius4_tts
if (confucius4_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(confucius4_tokenizer_codepoints_test tests/confucius4_tts/tokenizer_codepoints.cpp)
endif()

# confucius4_r2t2
if (confucius4_r2t2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(test_confucius4_r2t2_graph_reuse tests/confucius4_r2t2/test_graph_reuse.cpp)
    target_compile_definitions(test_confucius4_r2t2_graph_reuse PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_confucius4_r2t2_graph_reuse PRIVATE engine_runtime ggml)
    add_executable(test_confucius4_r2t2_transcription
        tests/confucius4_r2t2/test_confucius4_r2t2_transcription.cpp
    )
    target_compile_definitions(test_confucius4_r2t2_transcription PRIVATE
        ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(test_confucius4_r2t2_transcription PRIVATE engine_runtime ggml)
    target_include_directories(test_confucius4_r2t2_transcription PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_confucius4_r2t2_transcription PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

# crisperwhisper
if (crisperwhisper IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(crisperwhisper_prompt_test tests/unittests/test_crisperwhisper_prompt.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/model_specs/crisperwhisper.json)
    add_engine_test(crisperwhisper_transcript_alignment_test
        tests/unittests/test_crisperwhisper_transcript_alignment.cpp)
    add_engine_test(crisperwhisper_longform_test
        tests/unittests/test_crisperwhisper_longform.cpp)
endif()

# decoder_packed_projection
add_engine_test(decoder_packed_projection_test tests/unittests/test_decoder_packed_projections.cpp)

# dettato
if (dettato IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(dettato_gru_test tests/dettato/gru_test.cpp --log)
    add_engine_test_target(dettato_components tests/dettato/components.cpp)
endif()

# ditto
if (ditto IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(ditto_components tests/ditto/components.cpp)
    add_engine_test_target(ditto_session_test tests/ditto/session_test.cpp)
endif()

# dots_tts
if (dots_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(dots_tts_flow_parity tests/dots_tts/dots_tts_flow_parity.cpp)
    add_engine_test_target(dots_tts_vocoder_parity tests/dots_tts/dots_tts_vocoder_parity.cpp)
endif()

# earshot_vad
if (earshot_vad IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(earshot_vad_probe tests/earshot_vad/probe.cpp)
    target_link_libraries(earshot_vad_probe PRIVATE engine_runtime ggml)
    add_engine_test(earshot_vad_test tests/unittests/test_earshot_vad.cpp)
    target_compile_definitions(earshot_vad_test PRIVATE
        ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
        ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}"
    )
    # earshot2_vad is built with earshot_vad
    add_executable(earshot2_vad_probe tests/earshot2_vad/probe.cpp)
    target_link_libraries(earshot2_vad_probe PRIVATE engine_runtime ggml)
    add_engine_test(earshot2_vad_test tests/earshot2_vad/earshot2_vad_test.cpp)
    target_compile_definitions(earshot2_vad_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
endif()

# echo_tts
if (echo_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(echo_tts_dit_parity tests/echo_tts/echo_tts_dit_parity.cpp)
    add_engine_test(echo_tts_host_units tests/echo_tts/echo_tts_host_units.cpp)
    target_sources(echo_tts_host_units PRIVATE
        src/community_models/echo_tts/latent_post.cpp
        src/community_models/echo_tts/tokenizer.cpp)
endif()

# espeak
if (sanotts IN_LIST AUDIOCPP_LINKED_MODELS AND inflect_v2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(espeak_frontend_probe tests/unittests/espeak_frontend_probe.cpp)
    if (AUDIOCPP_STATIC_ESPEAK)
        audiocpp_stage_espeak(espeak_frontend_probe)
        add_test(NAME espeak_static_frontend_test COMMAND espeak_frontend_probe - - concurrent)
    endif()
    if (MSVC)
        target_compile_options(espeak_frontend_probe PRIVATE /utf-8)
    endif()
endif()

# f5_tts
if (f5_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    target_compile_definitions(engine_model_f5_tts PRIVATE F5_MEL_TEST=1)
    add_executable(f5_cfg_parity tests/f5_tts/f5_cfg_parity_main.cpp)
    target_compile_definitions(f5_cfg_parity PRIVATE F5_MEL_TEST=1)
    target_link_libraries(f5_cfg_parity PRIVATE engine_runtime ggml)
    target_include_directories(f5_cfg_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(f5_cfg_parity PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_executable(f5_parity tests/f5_tts/f5_parity_main.cpp)
    target_compile_definitions(f5_parity PRIVATE F5_MEL_TEST=1)
    target_link_libraries(f5_parity PRIVATE engine_runtime ggml)
    target_include_directories(f5_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(f5_parity PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_executable(f5_tokenizer tests/f5_tts/f5_tokenizer_main.cpp)
    target_compile_definitions(f5_tokenizer PRIVATE F5_MEL_TEST=1)
    target_link_libraries(f5_tokenizer PRIVATE engine_runtime ggml)
    target_include_directories(f5_tokenizer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(f5_tokenizer PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

# firered_vad
if (firered_vad IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(firered_vad_rules_test tests/firered_vad/test_rules.cpp)
    target_link_libraries(firered_vad_rules_test PRIVATE engine_runtime ggml)
    add_test(NAME firered_vad_rules_test COMMAND firered_vad_rules_test)
    add_executable(firered_vad_probe tests/firered_vad/probe.cpp)
    target_link_libraries(firered_vad_probe PRIVATE engine_runtime ggml)
endif()

# fish_audio
if (fish_audio IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(fish_audio_text_chunk_mode_test tests/fish_audio/text_chunk_mode_test.cpp)
    add_engine_test_target(fish_codes_parity_probe tests/fish_audio/fish_codes_parity_probe.cpp)
    set(AUDIOCPP_FISH_AUDIO_TEST_MODEL "" CACHE FILEPATH "Local Fish Audio S2 GGUF for the native batching test")
    add_engine_test_target(fish_audio_batch_test tests/fish_audio/batch_test.cpp)
    add_engine_test_target(fish_dac_metal_parity_test tests/fish_audio/codec_metal_parity_test.cpp)
    # Wraps cudaMalloc/cudaFree at link time, so it needs GNU-style --wrap and ggml-cuda linked into the test.
    set(AUDIOCPP_FISH_BATCH_ALLOC_TEST OFF)
    if (ENGINE_ENABLE_CUDA AND NOT BUILD_SHARED_LIBS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(AUDIOCPP_FISH_BATCH_ALLOC_TEST ON)
        add_engine_test_target(fish_audio_batch_alloc_failure_test tests/fish_audio/batch_alloc_failure_test.cpp)
        target_link_options(fish_audio_batch_alloc_failure_test PRIVATE
            "LINKER:--wrap=cudaMalloc" "LINKER:--wrap=cudaFree")
    endif()
    if (AUDIOCPP_FISH_AUDIO_TEST_MODEL)
        add_test(NAME fish_audio_batch COMMAND fish_audio_batch_test
            --model "${AUDIOCPP_FISH_AUDIO_TEST_MODEL}"
            --voice-ref "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/b.wav"
            --reference-text "Some call me nature. Others call me Mother Nature. I have been here for over four and a half billion years.")
        if (AUDIOCPP_FISH_BATCH_ALLOC_TEST)
            add_test(NAME fish_audio_batch_alloc_failure COMMAND fish_audio_batch_alloc_failure_test
                --model "${AUDIOCPP_FISH_AUDIO_TEST_MODEL}"
                --voice-ref "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/b.wav"
                --reference-text "Some call me nature. Others call me Mother Nature. I have been here for over four and a half billion years.")
        endif()
        add_test(NAME fish_dac_metal_parity COMMAND fish_dac_metal_parity_test
            --model "${AUDIOCPP_FISH_AUDIO_TEST_MODEL}"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(fish_dac_metal_parity PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 300)
    endif()
endif()

# fish_drama3
if (fish_drama3 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(fish_drama3_reference_cache_test tests/fish_drama3/reference_cache_test.cpp)
    add_engine_test(fish_drama3_sampler_test tests/fish_drama3/sampler_test.cpp --log)
    set(AUDIOCPP_DRAMA3_TOKENIZER_DIR "" CACHE PATH "Optional Drama 3 tokenizer sidecars for reference tests")
    add_engine_test(fish_drama3_backbone_allocation_test
        tests/fish_drama3/backbone_allocation_test.cpp)
    target_include_directories(fish_drama3_backbone_allocation_test PRIVATE external/ggml/src)
    add_engine_test(fish_drama3_codec_source_test tests/fish_drama3/codec_source_test.cpp)
    add_engine_test_target(fish_drama3_tokenizer_test tests/fish_drama3/tokenizer_test.cpp)
    if (AUDIOCPP_DRAMA3_TOKENIZER_DIR)
        add_test(NAME fish_drama3_tokenizer_test COMMAND fish_drama3_tokenizer_test
            "${AUDIOCPP_DRAMA3_TOKENIZER_DIR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/fish_drama3/tokenizer_vectors.json")
    endif()
endif()

# fish_realtime
if (fish_realtime IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(fish_realtime_turn_decoder_test tests/fish_realtime/turn_decoder.cpp)
    target_include_directories(fish_realtime_turn_decoder_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/community_models/fish_realtime)
endif()

# flashsr_utility
add_engine_test(flashsr_utility_test tests/unittests/test_flashsr_utility.cpp)
target_compile_definitions(flashsr_utility_test PRIVATE
    ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}"
)

# fun_asr_nano
set(
    AUDIOCPP_FUN_ASR_NANO_TEST_MODEL
    ""
    CACHE PATH
    "Optional local Fun-ASR-Nano model directory for full runtime parity tests"
)
set(
    AUDIOCPP_FUN_ASR_NANO_TEST_GGUF
    ""
    CACHE FILEPATH
    "Optional standalone Fun-ASR-Nano GGUF for full CLI transcript tests"
)
if (AUDIOCPP_FUN_ASR_NANO_TEST_GGUF)
    add_test(
        NAME fun_asr_nano_gguf_cli_cpu
        COMMAND audiocpp_cli
        --task asr
        --family fun_asr_nano
        --model ${AUDIOCPP_FUN_ASR_NANO_TEST_GGUF}
        --backend cpu
        --audio ${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav
    )
    set_tests_properties(
        fun_asr_nano_gguf_cli_cpu
        PROPERTIES PASS_REGULAR_EXPRESSION
        "text_output=Some call me nature, others call me mother nature"
    )
    if (GGML_CUDA)
        add_test(
            NAME fun_asr_nano_gguf_cli_cuda
            COMMAND audiocpp_cli
            --task asr
            --family fun_asr_nano
            --model ${AUDIOCPP_FUN_ASR_NANO_TEST_GGUF}
            --backend cuda
            --audio ${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav
        )
        set_tests_properties(
            fun_asr_nano_gguf_cli_cuda
            PROPERTIES PASS_REGULAR_EXPRESSION
            "text_output=Some call me nature, others call me mother nature"
        )
        add_test(
            NAME fun_asr_nano_gguf_cli_cuda_shared_q8
            COMMAND audiocpp_cli
            --task asr
            --family fun_asr_nano
            --model ${AUDIOCPP_FUN_ASR_NANO_TEST_GGUF}
            --backend cuda
            --session-option fun_asr_nano.weight_type=q8_0
            --audio ${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav
        )
        set_tests_properties(
            fun_asr_nano_gguf_cli_cuda_shared_q8
            PROPERTIES PASS_REGULAR_EXPRESSION
            "text_output=Some call me nature, others call me mother nature"
        )
        add_test(
            NAME fun_asr_nano_gguf_cli_best_shared_q8
            COMMAND audiocpp_cli
            --task asr
            --family fun_asr_nano
            --model ${AUDIOCPP_FUN_ASR_NANO_TEST_GGUF}
            --backend best
            --session-option fun_asr_nano.weight_type=q8_0
            --audio ${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav
        )
        set_tests_properties(
            fun_asr_nano_gguf_cli_best_shared_q8
            PROPERTIES PASS_REGULAR_EXPRESSION
            "text_output=Some call me nature, others call me mother nature"
        )
    endif()
endif()
add_engine_test_target(fun_asr_nano_adaptor_probe tests/fun_asr_nano/fun_asr_nano_adaptor_probe.cpp)
target_sources(
    fun_asr_nano_adaptor_probe
    PRIVATE
    src/models/fun_asr_nano/assets.cpp
    src/models/fun_asr_nano/adaptor.cpp
)
if (AUDIOCPP_FUN_ASR_NANO_TEST_MODEL)
    add_test(
        NAME fun_asr_nano_adaptor_probe_cpu
        COMMAND fun_asr_nano_adaptor_probe
        --backend cpu
        --model ${AUDIOCPP_FUN_ASR_NANO_TEST_MODEL}
        --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/adaptor_reference.json
        --data ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/adaptor_reference.bin
    )
    if (GGML_CUDA)
        add_test(
            NAME fun_asr_nano_adaptor_probe_cuda
            COMMAND fun_asr_nano_adaptor_probe
            --backend cuda
            --model ${AUDIOCPP_FUN_ASR_NANO_TEST_MODEL}
            --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/adaptor_reference.json
            --data ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/adaptor_reference.bin
        )
    endif()
endif()
add_engine_test(fun_asr_nano_assets_test tests/unittests/test_fun_asr_nano_assets.cpp)
target_sources(fun_asr_nano_assets_test PRIVATE src/models/fun_asr_nano/assets.cpp)
add_engine_test_target(fun_asr_nano_decoder_probe tests/fun_asr_nano/fun_asr_nano_decoder_probe.cpp)
target_sources(
    fun_asr_nano_decoder_probe
    PRIVATE
    src/models/fun_asr_nano/assets.cpp
    src/models/fun_asr_nano/tokenizer_text.cpp
    src/models/fun_asr_nano/prompt.cpp
    src/models/fun_asr_nano/decoder.cpp
)
if (AUDIOCPP_FUN_ASR_NANO_TEST_MODEL)
    add_test(
        NAME fun_asr_nano_decoder_probe_cpu
        COMMAND fun_asr_nano_decoder_probe
        --backend cpu
        --model ${AUDIOCPP_FUN_ASR_NANO_TEST_MODEL}
        --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/decoder_reference.json
        --data ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/decoder_reference.bin
    )
    if (GGML_CUDA)
        add_test(
            NAME fun_asr_nano_decoder_probe_cuda
            COMMAND fun_asr_nano_decoder_probe
            --backend cuda
            --model ${AUDIOCPP_FUN_ASR_NANO_TEST_MODEL}
            --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/decoder_reference.json
            --data ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/decoder_reference.bin
        )
    endif()
endif()
add_engine_test_target(fun_asr_nano_encoder_probe tests/fun_asr_nano/fun_asr_nano_encoder_probe.cpp)
target_sources(
    fun_asr_nano_encoder_probe
    PRIVATE
    src/models/fun_asr_nano/assets.cpp
    src/models/fun_asr_nano/frontend.cpp
    src/models/fun_asr_nano/encoder.cpp
)
if (AUDIOCPP_FUN_ASR_NANO_TEST_MODEL)
    add_test(
        NAME fun_asr_nano_encoder_probe_cpu
        COMMAND fun_asr_nano_encoder_probe
        --backend cpu
        --model ${AUDIOCPP_FUN_ASR_NANO_TEST_MODEL}
        --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/encoder_reference.json
        --data ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/encoder_reference.bin
    )
    if (GGML_CUDA)
        add_test(
            NAME fun_asr_nano_encoder_probe_cuda
            COMMAND fun_asr_nano_encoder_probe
            --backend cuda
            --model ${AUDIOCPP_FUN_ASR_NANO_TEST_MODEL}
            --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/encoder_reference.json
            --data ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/encoder_reference.bin
        )
    endif()
endif()
add_engine_test(fun_asr_nano_frontend_probe
    tests/fun_asr_nano/fun_asr_nano_frontend_probe.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/frontend_reference.json ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/frontend_reference.bin ${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav)
add_engine_test(fun_asr_nano_sanm_probe
    tests/fun_asr_nano/sanm_probe.cpp
    --backend cpu --reference ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/sanm_reference.json --data ${CMAKE_CURRENT_SOURCE_DIR}/tests/fun_asr_nano/sanm_reference.bin)
if (AUDIOCPP_FUN_ASR_NANO_TEST_MODEL)
    add_engine_test_target(fun_asr_nano_session_probe tests/fun_asr_nano/fun_asr_nano_session_probe.cpp)
    add_test(
        NAME fun_asr_nano_session_probe_cpu
        COMMAND fun_asr_nano_session_probe
        --backend cpu
        --model ${AUDIOCPP_FUN_ASR_NANO_TEST_MODEL}
        --audio ${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav
    )
    if (GGML_CUDA)
        add_test(
            NAME fun_asr_nano_session_probe_cuda
            COMMAND fun_asr_nano_session_probe
            --backend cuda
            --model ${AUDIOCPP_FUN_ASR_NANO_TEST_MODEL}
            --audio ${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav
        )
    endif()
endif()

# glm_tts
if (glm_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    foreach(probe IN ITEMS
        glm_tts_tokenizer_probe glm_tts_assets_probe glm_tts_prompt_probe
        glm_tts_speech_tokenizer_probe glm_tts_flow_probe glm_tts_flow_conditioned_probe
        glm_tts_frontend_probe glm_tts_campplus_probe glm_tts_llama_probe)
        add_engine_test_target(${probe} tests/glm_tts/${probe}.cpp)
        set_target_properties(${probe} PROPERTIES EXCLUDE_FROM_ALL TRUE)
        if (ENGINE_ENABLE_OPENMP)
            target_link_libraries(${probe} PRIVATE OpenMP::OpenMP_CXX)
        endif()
    endforeach()
endif()

# granite5asr
if (granite5asr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(granite5asr_ctc_timestamps_test tests/granite5asr/test_ctc_timestamps.cpp)
endif()
add_executable(test_granite5asr_golden_transcription
    tests/granite5asr/test_granite5asr_golden_transcription.cpp
)
target_compile_definitions(test_granite5asr_golden_transcription PRIVATE
    ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(test_granite5asr_golden_transcription PRIVATE engine_runtime ggml)
target_include_directories(test_granite5asr_golden_transcription PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(test_granite5asr_golden_transcription PRIVATE OpenMP::OpenMP_CXX)
endif()

# granite_speech5
if (granite_speech5 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(granite_speech5_b1_units_test
        tests/granite_speech5/test_granite_speech5_b1_units.cpp)
    target_link_libraries(granite_speech5_b1_units_test PRIVATE granite_speech5_test_impl)
    target_include_directories(granite_speech5_b1_units_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
    target_compile_definitions(granite_speech5_b1_units_test PRIVATE AUDIOCPP_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME granite_speech5_b1_units_test COMMAND granite_speech5_b1_units_test)
    add_executable(granite_speech5_b2_units_test
        tests/granite_speech5/test_granite_speech5_b2_units.cpp)
    target_link_libraries(granite_speech5_b2_units_test PRIVATE granite_speech5_test_impl)
    target_include_directories(granite_speech5_b2_units_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
    target_compile_definitions(granite_speech5_b2_units_test PRIVATE AUDIOCPP_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME granite_speech5_b2_units_test COMMAND granite_speech5_b2_units_test)
    add_executable(granite_speech5_c1_units_test
        tests/granite_speech5/test_granite_speech5_c1_units.cpp)
    target_link_libraries(granite_speech5_c1_units_test PRIVATE granite_speech5_test_impl)
    target_include_directories(granite_speech5_c1_units_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
    target_compile_definitions(granite_speech5_c1_units_test PRIVATE AUDIOCPP_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME granite_speech5_c1_units_test COMMAND granite_speech5_c1_units_test)
    add_executable(granite_speech5_c2_units_test
        tests/granite_speech5/test_granite_speech5_c2_units.cpp)
    target_link_libraries(granite_speech5_c2_units_test PRIVATE granite_speech5_test_impl)
    target_include_directories(granite_speech5_c2_units_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
    target_compile_definitions(granite_speech5_c2_units_test PRIVATE AUDIOCPP_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME granite_speech5_c2_units_test COMMAND granite_speech5_c2_units_test)
    add_executable(granite_speech5_d_units_test
        tests/granite_speech5/test_granite_speech5_d_units.cpp)
    target_link_libraries(granite_speech5_d_units_test PRIVATE granite_speech5_test_impl)
    target_include_directories(granite_speech5_d_units_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
    target_compile_definitions(granite_speech5_d_units_test PRIVATE AUDIOCPP_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME granite_speech5_d_units_test COMMAND granite_speech5_d_units_test)
    add_executable(granite_speech5_f_units_test
        tests/granite_speech5/test_granite_speech5_f_units.cpp)
    target_link_libraries(granite_speech5_f_units_test PRIVATE granite_speech5_test_impl)
    target_include_directories(granite_speech5_f_units_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
    target_compile_definitions(granite_speech5_f_units_test PRIVATE AUDIOCPP_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME granite_speech5_f_units_test COMMAND granite_speech5_f_units_test)
    add_executable(granite_speech5_parity_probe
        tests/granite_speech5/granite_speech5_parity_probe.cpp)
    target_link_libraries(granite_speech5_parity_probe PRIVATE granite_speech5_test_impl)
endif()

# gtcrn_utility
add_engine_test(gtcrn_utility_test tests/unittests/test_gtcrn_utility.cpp)
target_compile_definitions(gtcrn_utility_test PRIVATE
    ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}"
)

# heartmula
if (heartmula IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(heartmula_codec_lifecycle tests/heartmula/codec_lifecycle.cpp)
    target_link_libraries(heartmula_codec_lifecycle PRIVATE engine_runtime ggml)
endif()

# hifigan_vocoder_variant_parity
add_executable(hifigan_vocoder_variant_parity
    tests/unittests/test_hifigan_vocoder_variants.cpp
)
target_link_libraries(hifigan_vocoder_variant_parity PRIVATE engine_runtime ggml)
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(hifigan_vocoder_variant_parity PRIVATE OpenMP::OpenMP_CXX)
endif()

# higgs_audio_tts
if (higgs_audio_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(higgs_audio_tts_sampler_test tests/higgs_audio_tts/test_sampler.cpp --log)
endif()

# index_tts2
if (index_tts2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(index_tts2_request_test tests/index_tts2/request_test.cpp)
    add_engine_test_target(index_tts2_text_controls_probe tests/index_tts2/text_controls_probe.cpp)
endif()

# index_tts_tn_corpus
add_engine_test(index_tts_tn_corpus_test tests/unittests/test_index_tts_tn_corpus.cpp)
target_compile_definitions(index_tts_tn_corpus_test PRIVATE
    ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}"
)

# Manual codepoint probes contain multilingual input literals.
if (MSVC)
    set_source_files_properties(tests/text/codepoint_frontends.cpp PROPERTIES COMPILE_OPTIONS /utf-8)
endif()

# inflect_v2
if (inflect_v2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(inflect_v2_frontend_test tests/unittests/test_inflect_v2_frontend.cpp)
endif()

# irodori_tts
if (irodori_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(irodori_text_tokenizer_test tests/irodori_tts/test_text_tokenizer.cpp)
    add_engine_test_target(irodori_codepoint_frontend_probe tests/irodori_tts/codepoint_frontend.cpp)
    target_link_libraries(irodori_codepoint_frontend_probe PRIVATE utf8proc_vendor)
    audiocpp_use_utf8_codepage(irodori_codepoint_frontend_probe)
    add_executable(irodori_schedule_test tests/irodori_tts/test_schedule.cpp)
    target_link_libraries(irodori_schedule_test PRIVATE engine_runtime ggml)
    add_test(NAME irodori_schedule_test COMMAND irodori_schedule_test --log)
endif()

# irodori_tts_v5
if (irodori_tts_v5 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(irodori_tts_v5_text_test tests/irodori_tts_v5/test_text.cpp)
    add_engine_test(irodori_tts_v5_duration_test tests/irodori_tts_v5/test_duration.cpp)
    add_engine_test(irodori_tts_v5_guidance_test tests/irodori_tts_v5/test_guidance.cpp)
    add_engine_test(irodori_tts_v5_lora_test tests/irodori_tts_v5/test_lora.cpp)
    add_engine_test_target(irodori_tts_v5_session_test tests/irodori_tts_v5/session_test.cpp)
endif()

# kitten_tts
if ("kitten_tts" IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(kitten_tts_mini_parity_test tests/kitten_tts/test_tts2_mini_parity.cpp)
    target_link_libraries(kitten_tts_mini_parity_test PRIVATE engine_runtime)
    audiocpp_use_utf8_codepage(kitten_tts_mini_parity_test)
endif()

# kitten_tts2
if ("kitten_tts2" IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(audiocpp_kitten_tts2_prepare_voices EXCLUDE_FROM_ALL
        tools/gguf/kitten_tts2/kitten_tts2_voices_prepare.cpp)
    audiocpp_use_utf8_codepage(audiocpp_kitten_tts2_prepare_voices)
    target_link_libraries(audiocpp_kitten_tts2_prepare_voices PRIVATE engine_runtime)
    add_executable(kitten_tts2_components_probe tests/kitten_tts2/components_probe.cpp)
    audiocpp_use_utf8_codepage(kitten_tts2_components_probe)
    target_link_libraries(kitten_tts2_components_probe PRIVATE engine_runtime)
    add_executable(kitten_tts2_session_probe tests/kitten_tts2/session_probe.cpp)
    audiocpp_use_utf8_codepage(kitten_tts2_session_probe)
    target_link_libraries(kitten_tts2_session_probe PRIVATE engine_runtime)
    if (ENGINE_ENABLE_HIP)
        set(AUDIOCPP_KITTEN_TTS2_Q4_TEST_MODEL
            "${CMAKE_CURRENT_SOURCE_DIR}/models/KittenTTS2-GGUF/kitten-tts2-20261021-q4_0.gguf"
            CACHE FILEPATH "Local Kitten TTS 2 Q4_0 GGUF for the HIP decode test")
        add_engine_test(kitten_tts2_hip_q4_test
            tests/kitten_tts2/hip_q4_test.cpp "${AUDIOCPP_KITTEN_TTS2_Q4_TEST_MODEL}")
        set_tests_properties(kitten_tts2_hip_q4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
endif()

# kale_tts
if (kale_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(kale_tts_codepoint_frontend_probe tests/text/codepoint_frontends.cpp)
    target_compile_definitions(kale_tts_codepoint_frontend_probe PRIVATE TEXT_CODEPOINT_MODEL_KALE=1)
endif()

# kokoro_tts
if (kokoro_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(kokoro_phoneme_rules_test tests/unittests/test_kokoro_phoneme_rules.cpp --log)
    add_engine_test(kokoro_voice_blending_test tests/unittests/test_kokoro_voice_blending.cpp)
    add_engine_test(kokoro_word_timings_test tests/unittests/test_kokoro_word_timings.cpp)
    target_link_libraries(kokoro_word_timings_test PRIVATE engine_model_kokoro_tts)
    add_engine_test_target(kokoro_codepoint_frontend_probe tests/text/codepoint_frontends.cpp)
    target_compile_definitions(kokoro_codepoint_frontend_probe PRIVATE TEXT_CODEPOINT_MODEL_KOKORO=1
        ENGINE_KOKORO_CASES="${CMAKE_CURRENT_SOURCE_DIR}/tests/kokoro_tts/multilingual_cases.json")
    audiocpp_use_utf8_codepage(kokoro_codepoint_frontend_probe)
    if (AUDIOCPP_STATIC_ESPEAK)
        audiocpp_stage_espeak(kokoro_codepoint_frontend_probe)
    endif()
    add_engine_test(kokoro_cpu_kernel_test tests/kokoro_tts/kokoro_cpu_kernel_test.cpp)
    add_engine_test_target(kokoro_g2p_probe tests/kokoro_tts/kokoro_g2p_probe.cpp)
    if (AUDIOCPP_STATIC_ESPEAK)
        audiocpp_stage_espeak(kokoro_g2p_probe)
    endif()
endif()

# kroko_asr
if (kroko_asr IN_LIST AUDIOCPP_LINKED_MODELS)
    foreach(probe IN ITEMS
        kroko_asr_encoder_probe kroko_asr_frontend_probe
        kroko_asr_streaming_probe kroko_asr_zipformer_probe)
        add_engine_test_target(${probe} tests/kroko_asr/${probe}.cpp)
        set_target_properties(${probe} PROPERTIES EXCLUDE_FROM_ALL TRUE)
        if (ENGINE_ENABLE_OPENMP)
            target_link_libraries(${probe} PRIVATE OpenMP::OpenMP_CXX)
        endif()
    endforeach()
endif()

# kugelaudio
if (kugelaudio IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(kugelaudio_reference_audio_test tests/kugelaudio/test_reference_audio.cpp)
    add_engine_test_target(kugelaudio_cloning_session_probe tests/kugelaudio/cloning_session_probe.cpp)
    add_engine_test_target(kugelaudio_reference_encoder_probe tests/kugelaudio/reference_encoder_probe.cpp)
endif()

# latentsync
if (latentsync IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(latentsync_component_parity tests/latentsync/component_parity.cpp)
    target_link_libraries(latentsync_component_parity PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(latentsync_component_parity PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_executable(latentsync_graph_ops_test tests/latentsync/graph_ops.cpp)
    target_link_libraries(latentsync_graph_ops_test PRIVATE engine_runtime ggml)
    add_test(NAME latentsync_graph_ops_cpu COMMAND latentsync_graph_ops_test cpu)
    if (GGML_METAL)
        add_test(NAME latentsync_graph_ops_metal COMMAND latentsync_graph_ops_test metal)
    endif()
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(latentsync_graph_ops_test PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

# lfm2_audio
if (lfm2_audio IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(lfm2_audio_asr_inputs_test tests/lfm2_audio/lfm2_audio_asr_inputs_test.cpp)
    target_compile_definitions(lfm2_audio_asr_inputs_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    add_engine_test(lfm2_audio_assets_test tests/lfm2_audio/lfm2_audio_assets_test.cpp)
    target_compile_definitions(lfm2_audio_assets_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    add_engine_test(lfm2_audio_features_test tests/lfm2_audio/lfm2_audio_features_test.cpp)
    target_compile_definitions(lfm2_audio_features_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    add_engine_test(lfm2_audio_tokenizer_test tests/lfm2_audio/lfm2_audio_tokenizer_test.cpp)
    target_compile_definitions(lfm2_audio_tokenizer_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    add_engine_test(lfm2_audio_tts_test tests/lfm2_audio/lfm2_audio_tts_test.cpp)
    target_compile_definitions(lfm2_audio_tts_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    add_engine_test(lfm2_audio_backbone_test tests/lfm2_audio/lfm2_audio_backbone_test.cpp)
    target_compile_definitions(lfm2_audio_backbone_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    add_engine_test(lfm2_audio_chat_test tests/lfm2_audio/lfm2_audio_chat_test.cpp)
    target_compile_definitions(lfm2_audio_chat_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    if (ENGINE_ENABLE_CUDA)
        add_engine_test(lfm2_audio_cuda_test tests/lfm2_audio/lfm2_audio_cuda_test.cpp)
        set_tests_properties(lfm2_audio_cuda_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_engine_test(lfm2_audio_encoder_test tests/lfm2_audio/lfm2_audio_encoder_test.cpp)
    target_compile_definitions(lfm2_audio_encoder_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME lfm2_audio_encoder_cpu_repack_test
        COMMAND lfm2_audio_encoder_test --cpu-repack-only)
    add_engine_test(lfm2_audio_session_test tests/lfm2_audio/lfm2_audio_session_test.cpp)
    target_compile_definitions(lfm2_audio_session_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    add_executable(test_lfm2_audio_asr tests/lfm2_audio/test_lfm2_audio_asr.cpp)
    target_compile_definitions(test_lfm2_audio_asr PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_lfm2_audio_asr PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_lfm2_audio_asr PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME test_lfm2_audio_asr COMMAND test_lfm2_audio_asr)
    set_tests_properties(test_lfm2_audio_asr PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 600
    )
    add_executable(test_lfm2_audio_s2s tests/lfm2_audio/test_lfm2_audio_s2s.cpp)
    target_compile_definitions(test_lfm2_audio_s2s PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_lfm2_audio_s2s PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_lfm2_audio_s2s PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME test_lfm2_audio_s2s COMMAND test_lfm2_audio_s2s)
    set_tests_properties(test_lfm2_audio_s2s PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 900
    )
    add_executable(test_lfm2_audio_tts tests/lfm2_audio/test_lfm2_audio_tts.cpp)
    target_compile_definitions(test_lfm2_audio_tts PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_lfm2_audio_tts PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_lfm2_audio_tts PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME test_lfm2_audio_tts COMMAND test_lfm2_audio_tts)
    set_tests_properties(test_lfm2_audio_tts PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 900
    )
endif()

# lfm3_audio
if (lfm3_audio IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(lfm3_audio_assets_test tests/lfm3_audio/lfm3_audio_assets_test.cpp)
    target_compile_definitions(lfm3_audio_assets_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_assets_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_chat_test tests/lfm3_audio/lfm3_audio_chat_test.cpp)
    target_compile_definitions(lfm3_audio_chat_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_chat_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_features_test tests/lfm3_audio/lfm3_audio_features_test.cpp)
    target_compile_definitions(lfm3_audio_features_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_features_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_prompt_test tests/lfm3_audio/lfm3_audio_prompt_test.cpp)
    target_compile_definitions(lfm3_audio_prompt_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_prompt_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_sampling_test tests/lfm3_audio/lfm3_audio_sampling_test.cpp)
    target_compile_definitions(lfm3_audio_sampling_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_sampling_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_backbone_test tests/lfm3_audio/lfm3_audio_backbone_test.cpp)
    target_compile_definitions(lfm3_audio_backbone_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_backbone_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_blocks_test tests/lfm3_audio/lfm3_audio_blocks_test.cpp)
    target_compile_definitions(lfm3_audio_blocks_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_blocks_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_codec_test tests/lfm3_audio/lfm3_audio_codec_test.cpp)
    target_compile_definitions(lfm3_audio_codec_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_codec_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_depth_test tests/lfm3_audio/lfm3_audio_depth_test.cpp)
    target_compile_definitions(lfm3_audio_depth_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_depth_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_encoder_test tests/lfm3_audio/lfm3_audio_encoder_test.cpp)
    target_compile_definitions(lfm3_audio_encoder_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_encoder_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_generator_test tests/lfm3_audio/lfm3_audio_generator_test.cpp)
    target_compile_definitions(lfm3_audio_generator_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_generator_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_session_test tests/lfm3_audio/lfm3_audio_session_test.cpp)
    target_compile_definitions(lfm3_audio_session_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_session_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(lfm3_audio_tokenizer_test tests/lfm3_audio/lfm3_audio_tokenizer_test.cpp)
    target_compile_definitions(lfm3_audio_tokenizer_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(lfm3_audio_tokenizer_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(test_lfm3_audio_asr tests/lfm3_audio/test_lfm3_audio_asr.cpp)
    target_compile_definitions(test_lfm3_audio_asr PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_lfm3_audio_asr PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_lfm3_audio_asr PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME test_lfm3_audio_asr COMMAND test_lfm3_audio_asr)
    set_tests_properties(test_lfm3_audio_asr PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 900
    )
    add_executable(test_lfm3_audio_parity tests/lfm3_audio/test_lfm3_audio_parity.cpp)
    target_compile_definitions(test_lfm3_audio_parity PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_lfm3_audio_parity PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_lfm3_audio_parity PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME test_lfm3_audio_parity COMMAND test_lfm3_audio_parity --skip-long)
    set_tests_properties(test_lfm3_audio_parity PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 900
    )
    add_executable(test_lfm3_audio_s2s tests/lfm3_audio/test_lfm3_audio_s2s.cpp)
    target_compile_definitions(test_lfm3_audio_s2s PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_lfm3_audio_s2s PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_lfm3_audio_s2s PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME test_lfm3_audio_s2s COMMAND test_lfm3_audio_s2s)
    set_tests_properties(test_lfm3_audio_s2s PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 900
    )
    add_executable(test_lfm3_audio_tts tests/lfm3_audio/test_lfm3_audio_tts.cpp)
    target_compile_definitions(test_lfm3_audio_tts PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_lfm3_audio_tts PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_lfm3_audio_tts PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME test_lfm3_audio_tts COMMAND test_lfm3_audio_tts)
    set_tests_properties(test_lfm3_audio_tts PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 900
    )
endif()

# lfm_decoder
add_engine_test(lfm_decoder_test
    tests/unittests/test_lfm_decoder.cpp
    --backend cpu --log "${CMAKE_CURRENT_BINARY_DIR}/lfm_decoder_test.log")

# libra_tts
if (libra_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(libra_tts_english_pronunciation_test tests/libra_tts/test_english_pronunciation.cpp)
    set(AUDIOCPP_LIBRA_TTS_TEST_MODEL
        "${CMAKE_CURRENT_SOURCE_DIR}/models/Libra-TTS-GGUF/libra-tts-q8_0.gguf"
        CACHE FILEPATH "Libra-TTS checkpoint with a streaming model spec")
    add_engine_test(libra_tts_streaming_session_test
        tests/libra_tts/test_streaming_session.cpp "${AUDIOCPP_LIBRA_TTS_TEST_MODEL}")
    set_tests_properties(libra_tts_streaming_session_test PROPERTIES SKIP_RETURN_CODE 125 TIMEOUT 300)
endif()

# m5_tts
if (m5_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(m5_tts_components tests/m5_tts/components.cpp app/cli/args.cpp)
    target_link_libraries(m5_tts_components PRIVATE engine_runtime ggml)
    target_include_directories(m5_tts_components PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# magpie_tts
if (magpie_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(magpie_codepoints_test tests/magpie_tts/codepoints_test.cpp)
endif()

# magenta_realtime_3
if (magenta_realtime_3 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(magenta_realtime_3_lifecycle tests/magenta_realtime_3/lifecycle.cpp)
    target_link_libraries(magenta_realtime_3_lifecycle PRIVATE engine_runtime ggml)
endif()

# magenta_realtime_2 / magenta_realtime_3 shared codec and session checks
if (magenta_realtime_2 IN_LIST AUDIOCPP_LINKED_MODELS OR magenta_realtime_3 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(magenta_codec_parity tests/magenta_realtime_2/codec_parity.cpp)
    target_link_libraries(magenta_codec_parity PRIVATE engine_runtime ggml)
    add_executable(magenta_validation tests/magenta_realtime_2/validation.cpp)
    target_link_libraries(magenta_validation PRIVATE engine_runtime ggml)
endif()

# magenta_realtime_2
if (magenta_realtime_2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(magenta_greedy_parity tests/magenta_realtime_2/greedy_parity.cpp)
    target_link_libraries(magenta_greedy_parity PRIVATE engine_runtime ggml)
    add_executable(magenta_musiccoca_parity tests/magenta_realtime_2/musiccoca_parity.cpp)
    target_link_libraries(magenta_musiccoca_parity PRIVATE engine_runtime ggml)
endif()

# ming3_audio
if ("ming3_audio" IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(ming3_audio_waveform_trim_test
        tests/ming3_audio/test_ming3_audio_waveform_trim.cpp)
    target_include_directories(ming3_audio_waveform_trim_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/models/ming3_audio)
    target_link_libraries(ming3_audio_waveform_trim_test PRIVATE engine_runtime ggml)
    add_test(NAME ming3_audio_waveform_trim_test COMMAND ming3_audio_waveform_trim_test)
    add_executable(ming3_audio_talker_parity EXCLUDE_FROM_ALL tests/ming3_audio/talker_parity.cpp)
    target_link_libraries(ming3_audio_talker_parity PRIVATE engine_runtime ggml)
    add_executable(ming3_audio_thinker_parity EXCLUDE_FROM_ALL tests/ming3_audio/thinker_parity.cpp)
    target_link_libraries(ming3_audio_thinker_parity PRIVATE engine_runtime ggml)
endif()

# ming3_tts
if ("ming3_tts" IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(ming3_tts_codepoint_session_probe tests/text/codepoint_sessions.cpp)
    target_compile_definitions(ming3_tts_codepoint_session_probe PRIVATE TEXT_CODEPOINT_SESSION_MING=1)
    audiocpp_use_utf8_codepage(ming3_tts_codepoint_session_probe)
    add_executable(ming3_tts_component_parity EXCLUDE_FROM_ALL tests/ming3_tts/component_parity.cpp)
    target_link_libraries(ming3_tts_component_parity PRIVATE engine_runtime ggml)
endif()

# minimax_music3
add_engine_test(minimax_music3_graph_release_policy_test
    tests/unittests/test_minimax_music3_graph_release_policy.cpp)
if (minimax_music3 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(minimax_music3_lm_head_test tests/unittests/test_minimax_music3_lm_head.cpp)
    target_sources(minimax_music3_lm_head_test PRIVATE src/community_models/minimax_music3/global_lm.cpp)
    add_engine_test(minimax_music3_pipeline_buffers_test tests/unittests/test_minimax_music3_pipeline_buffers.cpp)
endif()

# miocodec
add_executable(miocodec_wavlm_parity EXCLUDE_FROM_ALL
    tests/miocodec/miocodec_wavlm_parity.cpp
)
target_link_libraries(miocodec_wavlm_parity PRIVATE engine_runtime ggml)

# mms_forced_aligner
add_engine_test(mms_ctc_alignment_test tests/unittests/test_mms_ctc_alignment.cpp)
target_sources(mms_ctc_alignment_test PRIVATE src/community_models/mms_forced_aligner/ctc_alignment.cpp)
add_engine_test(mms_emissions_test tests/unittests/test_mms_emissions.cpp)
target_sources(mms_emissions_test PRIVATE src/community_models/mms_forced_aligner/emissions.cpp)
add_engine_test(mms_forced_aligner_assets_test tests/unittests/test_mms_forced_aligner_assets.cpp)
target_sources(mms_forced_aligner_assets_test PRIVATE src/community_models/mms_forced_aligner/assets.cpp)
if (mms_forced_aligner IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(mms_forced_aligner_session_test tests/unittests/test_mms_forced_aligner_session.cpp)
    target_sources(mms_forced_aligner_session_test PRIVATE
        src/community_models/mms_forced_aligner/assets.cpp
        src/community_models/mms_forced_aligner/ctc_alignment.cpp
        src/community_models/mms_forced_aligner/emissions.cpp
        src/community_models/mms_forced_aligner/session.cpp
        src/community_models/mms_forced_aligner/text_processor.cpp)
    target_include_directories(mms_forced_aligner_session_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests
        ${CMAKE_CURRENT_SOURCE_DIR}/external/llama_tokenizer)
endif()
add_engine_test(mms_text_processor_test tests/unittests/test_mms_text_processor.cpp)
target_sources(mms_text_processor_test PRIVATE src/community_models/mms_forced_aligner/text_processor.cpp)
target_include_directories(mms_text_processor_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests
    ${CMAKE_CURRENT_SOURCE_DIR}/external/llama_tokenizer)
add_engine_test(mms_wav2vec2_positional_conv_test tests/unittests/test_mms_wav2vec2_positional_conv.cpp)

# pokka_tts (stage parity against tests/pokka_tts/reference.py dumps; checkpoint-dependent, run manually)
if (pokka_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(pokka_tts_parity_probe tests/pokka_tts/parity_probe.cpp)
endif()

# musicgen (greedy parity probe; checkpoint-dependent, run manually with a GGUF)
if (musicgen IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(musicgen_parity_probe tests/musicgen/parity_probe.cpp)
endif()

# moonshine_asr
if (ENGINE_ENABLE_NEON AND moonshine_asr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(moonshine_neon_decoder_test tests/unittests/test_moonshine_neon_decoder.cpp
        src/models/moonshine_asr/neon_decoder.cpp)
    target_include_directories(moonshine_neon_decoder_test PRIVATE include tests/unittests)
    target_link_libraries(moonshine_neon_decoder_test PRIVATE engine_neon)
    add_test(NAME moonshine_neon_decoder_test COMMAND moonshine_neon_decoder_test)
endif()

# moss
add_executable(moss_codec_decode_length_sweep
    tests/moss_tts_delay/codec_decode_length_sweep.cpp
)
target_link_libraries(moss_codec_decode_length_sweep PRIVATE engine_runtime ggml)
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(moss_codec_decode_length_sweep PRIVATE OpenMP::OpenMP_CXX)
endif()

# moss_soundeffect
if (moss_soundeffect IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(moss_soundeffect_parity tests/moss_soundeffect/validate_reference.cpp)
    target_link_libraries(moss_soundeffect_parity PRIVATE engine_runtime ggml)
endif()

# moss_tts_delay
add_executable(moss_tts_delay_backbone_parity
    tests/moss_tts_delay/backbone_parity.cpp
)
target_link_libraries(moss_tts_delay_backbone_parity PRIVATE engine_runtime ggml)
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(moss_tts_delay_backbone_parity PRIVATE OpenMP::OpenMP_CXX)
endif()

# moss_tts_local
if (moss IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(moss_tts_local_codec_decode_parity tests/moss_tts_local/codec_decode_parity.cpp)
    add_engine_test_target(moss_tts_local_codec_encode_parity tests/moss_tts_local/codec_encode_parity.cpp)
    add_engine_test_target(moss_tts_local_prompt_probe tests/moss_tts_local/prompt_probe.cpp)
endif()

# moss_tts_nano
if (moss IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(moss_tts_nano_text_chunking_test
        tests/moss_tts_nano/test_moss_tts_nano_text_chunking.cpp)
    target_include_directories(moss_tts_nano_text_chunking_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/models/moss/moss_tts_nano)
    target_link_libraries(moss_tts_nano_text_chunking_test PRIVATE engine_runtime ggml)
    add_test(NAME moss_tts_nano_text_chunking_test COMMAND moss_tts_nano_text_chunking_test)
    add_executable(moss_tts_nano_kv_cache_parity
        tests/moss_tts_nano/kv_cache_parity.cpp
    )
    target_link_libraries(moss_tts_nano_kv_cache_parity PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(moss_tts_nano_kv_cache_parity PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_executable(moss_tts_nano_reference_cache_test
        tests/moss_tts_nano/reference_cache_test.cpp
    )
    target_link_libraries(moss_tts_nano_reference_cache_test PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(moss_tts_nano_reference_cache_test PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME moss_tts_nano_reference_cache_test COMMAND moss_tts_nano_reference_cache_test)
endif()

# moss_tts_v15
add_executable(moss_tts_v15_text_normalization_test
    tests/moss_tts_v15/text_normalization_test.cpp
    src/community_models/moss_tts_v15/text_normalization.cpp
)
target_link_libraries(moss_tts_v15_text_normalization_test PRIVATE engine_runtime ggml)
add_test(NAME moss_tts_v15_text_normalization
    COMMAND moss_tts_v15_text_normalization_test --vectors
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/moss_tts_v15/reference/text_normalization_vectors.json")
add_test(NAME moss_tts_v15_text_normalization_regressions
    COMMAND moss_tts_v15_text_normalization_test --vectors
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/moss_tts_v15/reference/text_normalization_regressions.json")

add_executable(moss_tts_v15_prompt_parity
    tests/moss_tts_v15/prompt_parity.cpp
    src/community_models/moss_tts_v15/prompt.cpp
    src/community_models/moss_tts_v15/text_normalization.cpp
)
target_link_libraries(moss_tts_v15_prompt_parity PRIVATE engine_runtime ggml)
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(moss_tts_v15_prompt_parity PRIVATE OpenMP::OpenMP_CXX)
endif()

# moss_ttsd
if (moss_ttsd IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(moss_ttsd_speakers_test tests/unittests/test_moss_ttsd_speakers.cpp)
    target_link_libraries(moss_ttsd_speakers_test PRIVATE engine_model_moss_ttsd)
endif()
add_executable(moss_ttsd_prompt_parity
    tests/moss_ttsd/prompt_parity.cpp
    src/community_models/moss_ttsd/prompt.cpp
)
target_link_libraries(moss_ttsd_prompt_parity PRIVATE engine_runtime ggml)
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(moss_ttsd_prompt_parity PRIVATE OpenMP::OpenMP_CXX)
endif()

# moss_voicegen
if (moss_voicegen IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(moss_voicegen_backbone_parity
        tests/moss_voicegen/backbone_parity.cpp
    )
    target_link_libraries(moss_voicegen_backbone_parity PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(moss_voicegen_backbone_parity PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
add_executable(moss_voicegen_codec_encode_parity
    tests/moss_voicegen/codec_encode_parity.cpp
)
target_link_libraries(moss_voicegen_codec_encode_parity PRIVATE engine_runtime ggml)
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(moss_voicegen_codec_encode_parity PRIVATE OpenMP::OpenMP_CXX)
endif()
if (moss_voicegen IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(moss_voicegen_codec_parity
        tests/moss_voicegen/codec_decode_parity.cpp
    )
    target_link_libraries(moss_voicegen_codec_parity PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(moss_voicegen_codec_parity PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_executable(moss_voicegen_generation_parity
        tests/moss_voicegen/generation_parity.cpp
    )
    target_link_libraries(moss_voicegen_generation_parity PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(moss_voicegen_generation_parity PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_executable(moss_voicegen_prompt_parity
        tests/moss_voicegen/prompt_parity.cpp
    )
    target_link_libraries(moss_voicegen_prompt_parity PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(moss_voicegen_prompt_parity PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

# mossformer2
if (mossformer2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(mossformer2_validation tests/mossformer2/validation.cpp)
    target_link_libraries(mossformer2_validation PRIVATE engine_runtime ggml)
endif()

# mulacover
if (mulacover IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(mulacover_codec tests/mulacover/codec.cpp)
    target_link_libraries(mulacover_codec PRIVATE engine_runtime ggml)
    add_executable(mulacover_components tests/mulacover/components.cpp)
    target_link_libraries(mulacover_components PRIVATE engine_runtime ggml)
    add_executable(mulacover_waveform tests/mulacover/waveform.cpp)
    target_link_libraries(mulacover_waveform PRIVATE engine_runtime ggml)
endif()

# cohere_asr2
if (cohere_asr2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(cohere_asr2_batch_test tests/cohere_asr2/batch_test.cpp)
    target_include_directories(cohere_asr2_batch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
    target_sources(cohere_asr2_batch_test PRIVATE app/cli/args.cpp)
    if(MSVC)
        target_compile_options(cohere_asr2_batch_test PRIVATE /utf-8)
    endif()
    add_engine_test_target(cohere_asr2_reference_test tests/cohere_asr2/reference_test.cpp)
    target_include_directories(cohere_asr2_reference_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_sources(cohere_asr2_reference_test PRIVATE app/cli/args.cpp)
    add_engine_test(cohere_asr2_hotwords_test tests/cohere_asr2/test_hotwords.cpp)
    target_link_libraries(cohere_asr2_hotwords_test PRIVATE utf8proc_vendor)
    audiocpp_use_utf8_codepage(cohere_asr2_hotwords_test)
endif()

# nemo_mel_migration_probe
if (cohere_asr IN_LIST AUDIOCPP_LINKED_MODELS AND canary_asr IN_LIST AUDIOCPP_LINKED_MODELS AND citrinet_asr IN_LIST AUDIOCPP_LINKED_MODELS AND parakeet_tdt IN_LIST AUDIOCPP_LINKED_MODELS AND sortformer_diar IN_LIST AUDIOCPP_LINKED_MODELS AND sortformer_diar_v2 IN_LIST AUDIOCPP_LINKED_MODELS AND hviske_asr IN_LIST AUDIOCPP_LINKED_MODELS AND nemotron_asr IN_LIST AUDIOCPP_LINKED_MODELS AND granite5asr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(nemo_mel_migration_probe tests/nemo_mel_migration/probe.cpp)
    target_link_libraries(nemo_mel_migration_probe PRIVATE engine_runtime ggml)
endif()

# nemotron_3_diar
if (nemotron_3_diar IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(nemotron_3_diar_streaming_test tests/nemotron_3_diar/streaming_schedule_test.cpp)
    add_engine_test(nemotron_3_diar_embedding_artifact_test tests/nemotron_3_diar/embedding_artifact_test.cpp)
    add_engine_test(nemotron_3_diar_offline_feature_block_test
        tests/nemotron_3_diar/offline_feature_block_test.cpp)
endif()

# nemotron_asr
if (nemotron_asr IN_LIST AUDIOCPP_LINKED_MODELS AND nemotron_3_diar IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(nemotron_asr_speaker_tagging_test tests/nemotron_asr/speaker_tagging_test.cpp)
endif()
if (ENGINE_ENABLE_WEBGPU AND nemotron_asr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(nemotron_asr_webgpu_rnnt_test tests/nemotron_asr/webgpu_rnnt_test.cpp)
    target_include_directories(nemotron_asr_webgpu_rnnt_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
endif()

# nemotron_transcribe
if (nemotron_transcribe IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(nemotron_transcribe_alignment_safety_test
        tests/nemotron_transcribe/alignment_safety_test.cpp)
    add_engine_test(nemotron_transcribe_policy_test tests/nemotron_transcribe/policy_test.cpp)
    add_engine_test(nemotron_transcribe_decoder_padding_test
        tests/nemotron_transcribe/decoder_padding_test.cpp)
    add_engine_test(nemotron_transcribe_decoder_safety_test
        tests/nemotron_transcribe/decoder_safety_test.cpp)
    target_include_directories(nemotron_transcribe_decoder_safety_test PRIVATE external/ggml/src)
    add_engine_test(nemotron_transcribe_encoder_bounds_test
        tests/nemotron_transcribe/encoder_bounds_test.cpp)
    target_include_directories(nemotron_transcribe_encoder_bounds_test PRIVATE external/ggml/src)
endif()

# omnivoice
if (omnivoice IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(omnivoice_codepoint_frontend_probe tests/text/codepoint_frontends.cpp)
    target_compile_definitions(omnivoice_codepoint_frontend_probe PRIVATE TEXT_CODEPOINT_MODEL_OMNIVOICE=1)
    audiocpp_use_utf8_codepage(omnivoice_codepoint_frontend_probe)
    set(AUDIOCPP_OMNIVOICE_TEST_MODEL "" CACHE PATH "Local OmniVoice model directory for integration tests")
    add_engine_test_target(omnivoice_batch_parity_test tests/omnivoice/batch_parity_test.cpp)
    if (AUDIOCPP_OMNIVOICE_TEST_MODEL)
        add_test(NAME omnivoice_batch_parity COMMAND omnivoice_batch_parity_test
            --model "${AUDIOCPP_OMNIVOICE_TEST_MODEL}"
            --clone-audio "${CMAKE_CURRENT_SOURCE_DIR}/assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0001.wav"
            --reference-text-file "${CMAKE_CURRENT_SOURCE_DIR}/assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0001.txt")
    endif()
endif()

# open_wake_word
if (open_wake_word IN_LIST AUDIOCPP_LINKED_MODELS)
    set(AUDIOCPP_OPEN_WAKE_WORD_TRACE "" CACHE FILEPATH "Official OpenWakeWord parity trace GGUF")
    add_engine_test_target(open_wake_word_frontend_test tests/open_wake_word/test_frontend.cpp)
    if (AUDIOCPP_OPEN_WAKE_WORD_TRACE)
        add_test(NAME open_wake_word_frontend_parity COMMAND open_wake_word_frontend_test
            "${AUDIOCPP_OPEN_WAKE_WORD_TRACE}")
    endif()
    add_engine_test_target(open_wake_word_runtime_test tests/open_wake_word/test_runtime_parity.cpp)
    if (AUDIOCPP_OPEN_WAKE_WORD_TRACE)
        add_test(NAME open_wake_word_runtime_parity COMMAND open_wake_word_runtime_test
            "${AUDIOCPP_OPEN_WAKE_WORD_TRACE}" 4)
    endif()
endif()

# outetts
if (outetts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(outetts_generation_budget_test tests/unittests/test_outetts_generation_budget.cpp)
    target_sources(outetts_generation_budget_test PRIVATE src/community_models/outetts/tokenizer.cpp)
endif()

# gigaam_asr
if (gigaam_asr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(gigaam_asr_streaming_session_test tests/gigaam_asr/test_streaming_session.cpp)
    target_compile_definitions(gigaam_asr_streaming_session_test PRIVATE
        ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(gigaam_asr_streaming_session_test PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 300
    )
    add_engine_test(gigaam_asr_offline_vad_session_test tests/gigaam_asr/test_offline_vad_session.cpp)
    target_compile_definitions(gigaam_asr_offline_vad_session_test PRIVATE
        ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(gigaam_asr_offline_vad_session_test PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 300
    )
    add_engine_test(gigaam_asr_multilingual_v2_session_test tests/gigaam_asr/test_multilingual_v2_session.cpp)
    target_compile_definitions(gigaam_asr_multilingual_v2_session_test PRIVATE
        ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(gigaam_asr_multilingual_v2_session_test PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 300
    )
endif()

# gigaam_vad
if (gigaam_vad IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(gigaam_vad_segments_test tests/gigaam_vad/test_segments.cpp)
    target_link_libraries(gigaam_vad_segments_test PRIVATE engine_runtime ggml)
    add_test(NAME gigaam_vad_segments_test COMMAND gigaam_vad_segments_test)
    add_engine_test(gigaam_vad_session_test tests/gigaam_vad/test_session.cpp)
    target_compile_definitions(gigaam_vad_session_test PRIVATE
        ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(gigaam_vad_session_test PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 300
    )
endif()

# parakeet_tdt
add_engine_test(phonon_hotwords_test tests/parakeet_tdt/test_hotwords.cpp)
target_link_libraries(phonon_hotwords_test PRIVATE utf8proc_vendor)
audiocpp_use_utf8_codepage(phonon_hotwords_test)

add_engine_test(parakeet_golden_transcription_test tests/parakeet_tdt/test_golden_transcription.cpp)
target_compile_definitions(parakeet_golden_transcription_test PRIVATE
    ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)
set_tests_properties(parakeet_golden_transcription_test PROPERTIES
    SKIP_RETURN_CODE 125
    TIMEOUT 120
)
if (parakeet_tdt IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(parakeet_bark3_session_test tests/parakeet_tdt/test_bark3_session.cpp)
    add_engine_test(parakeet_variant_config_test tests/parakeet_tdt/test_variant_config.cpp)
    target_compile_definitions(parakeet_variant_config_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    add_executable(parakeet_parity_dump
        tests/parakeet_tdt/parity/dump_cpp_reference.cpp
    )
    target_include_directories(parakeet_parity_dump PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/parakeet_tdt/parity)
    target_link_libraries(parakeet_parity_dump PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(parakeet_parity_dump PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
add_engine_test(parakeet_streaming_transcription_test tests/parakeet_tdt/test_streaming_transcription.cpp)
target_compile_definitions(parakeet_streaming_transcription_test PRIVATE
    ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
)
set_tests_properties(parakeet_streaming_transcription_test PROPERTIES
    SKIP_RETURN_CODE 125
    TIMEOUT 180
)
if (parakeet_tdt IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(phonon_features_probe tests/parakeet_tdt/phonon_features_probe.cpp)
endif()

# personaplex
add_executable(personaplex_ring_kv_cache_parity
    tests/personaplex/personaplex_ring_kv_cache_parity.cpp
)
target_link_libraries(personaplex_ring_kv_cache_parity PRIVATE engine_runtime ggml)
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(personaplex_ring_kv_cache_parity PRIVATE OpenMP::OpenMP_CXX)
endif()

# plapre
if ("plapre" IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(plapre_codec_parity EXCLUDE_FROM_ALL tests/plapre/codec_parity.cpp)
    target_link_libraries(plapre_codec_parity PRIVATE engine_runtime ggml)
endif()

# piper_tts
if (piper_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(piper_tts_codepoint_frontend_probe tests/text/codepoint_frontends.cpp)
    target_compile_definitions(piper_tts_codepoint_frontend_probe PRIVATE TEXT_CODEPOINT_MODEL_PIPER=1)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if (Python3_Interpreter_FOUND)
        add_test(NAME piper_tts_conversion_test
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/piper_tts/test_conversion.py")
        set_tests_properties(piper_tts_conversion_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

# pocket_tts
if (pocket_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(pocket_tts_text_chunking_test tests/pocket_tts/test_text_chunking.cpp)
    target_compile_definitions(pocket_tts_text_chunking_test PRIVATE
        ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}"
    )
    add_engine_test(pocket_tts_text_prompt_test tests/unittests/test_pocket_tts_text_prompt.cpp)
    add_executable(pocket_tts_mimi_lifecycle tests/pocket_tts/mimi_lifecycle.cpp app/cli/args.cpp)
    target_link_libraries(pocket_tts_mimi_lifecycle PRIVATE engine_runtime ggml)
    target_include_directories(pocket_tts_mimi_lifecycle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# pocket_tts_small
if (pocket_tts_small IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(pocket_tts_small_text_chunking_test tests/pocket_tts_small/test_text_chunking.cpp)
    target_compile_definitions(pocket_tts_small_text_chunking_test PRIVATE
        ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}"
    )
    add_executable(pocket_tts_small_batch tests/pocket_tts_small/batch.cpp app/cli/args.cpp app/streaming/streaming.cpp)
    target_link_libraries(pocket_tts_small_batch PRIVATE engine_runtime ggml)
    target_include_directories(pocket_tts_small_batch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_executable(pocket_tts_small_reference tests/pocket_tts_small/reference.cpp app/cli/args.cpp)
    target_link_libraries(pocket_tts_small_reference PRIVATE engine_runtime ggml)
    target_include_directories(pocket_tts_small_reference PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# qwen3_forced_aligner
if (qwen3_forced_aligner IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(qwen3_forced_aligner_processor_test tests/unittests/test_qwen3_forced_aligner_processor.cpp)
    target_sources(qwen3_forced_aligner_processor_test PRIVATE
        src/models/qwen3_asr/postprocess.cpp
        src/models/qwen3_asr/tokenizer_text.cpp
        src/models/qwen3_forced_aligner/nagisa_segmenter.cpp
        src/models/qwen3_forced_aligner/processor.cpp)
    target_link_libraries(qwen3_forced_aligner_processor_test PRIVATE utf8proc_vendor)
endif()

# qwen3_tts
if (qwen3_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(qwen3_tts_decoder_streaming_test tests/qwen3_tts/test_speech_decoder_streaming.cpp)
endif()

# realtime_reuse
if (realtime_reuse IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(test_realtime_reuse_reference tests/realtime_reuse/test_reference.cpp app/cli/args.cpp)
    target_link_libraries(test_realtime_reuse_reference PRIVATE engine_runtime ggml)
    target_include_directories(test_realtime_reuse_reference PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_executable(test_realtime_reuse_streaming tests/realtime_reuse/test_streaming.cpp app/cli/args.cpp)
    target_link_libraries(test_realtime_reuse_streaming PRIVATE engine_runtime ggml)
    target_include_directories(test_realtime_reuse_streaming PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# reuse
if (reuse IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(test_reuse_scan tests/reuse/test_scan.cpp app/cli/args.cpp)
    target_link_libraries(test_reuse_scan PRIVATE engine_runtime ggml)
    target_include_directories(test_reuse_scan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# reverb
if (reverb IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(reverb_rules_test tests/reverb/test_rules.cpp)
    audiocpp_use_utf8_codepage(reverb_rules_test)
    # Frontend parity against reverb_tts.text/audio; driven by tests/reverb/check_frontend.py.
    add_engine_test_target(reverb_frontend_probe tests/reverb/frontend_probe.cpp)
    audiocpp_use_utf8_codepage(reverb_frontend_probe)
endif()

# rknn_sidecar
if (ENGINE_ENABLE_RKNN)
    add_executable(rknn_sidecar_test tests/unittests/test_rknn_sidecar.cpp)
    target_compile_definitions(rknn_sidecar_test PRIVATE ENGINE_HAVE_RKNN=1)
    foreach(model IN LISTS AUDIOCPP_LINKED_MODELS)
        string(TOUPPER "${model}" model_upper)
        target_compile_definitions(rknn_sidecar_test PRIVATE
            "AUDIOCPP_TEST_HAS_MODEL_${model_upper}=1")
    endforeach()
    if (ENGINE_RKNN_INCLUDE_DIR)
        target_include_directories(rknn_sidecar_test PRIVATE ${ENGINE_RKNN_INCLUDE_DIR})
    endif()
    target_link_libraries(rknn_sidecar_test PRIVATE engine_runtime ggml)
    add_test(NAME rknn_sidecar_test COMMAND rknn_sidecar_test "${AUDIOCPP_RKNN_TEST_ENGINE}")
    set_tests_properties(rknn_sidecar_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# rnnoise_utility
add_engine_test(rnnoise_utility_test tests/unittests/test_rnnoise_utility.cpp)
target_compile_definitions(rnnoise_utility_test PRIVATE
    ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}"
)

# rosvot
if (rosvot IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(rosvot_components tests/rosvot/components.cpp)
endif()

# sam_audio
if (sam_audio IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(sam_audio_vision_embedding_test tests/sam_audio/test_vision_embedding.cpp)
endif()

# sanotts
if (sanotts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(sanotts_neon_istft_test tests/unittests/test_sanotts_neon_istft.cpp)
    add_engine_test(sanotts_frontend_test tests/unittests/test_sanotts_frontend.cpp)
    target_sources(sanotts_frontend_test PRIVATE
        src/community_models/sanotts/frontend.cpp
        ${AUDIOCPP_SANOTTS_NEON_SOURCES}
        src/community_models/sanotts/runtime.cpp)
    add_engine_test(sanotts_neon_decoder_test tests/unittests/test_sanotts_neon_decoder.cpp)
    target_include_directories(sanotts_neon_decoder_test PRIVATE tests/unittests src/community_models/sanotts)
    add_engine_test(sanotts_word_timestamps_test tests/unittests/test_sanotts_word_timestamps.cpp)
    target_sources(sanotts_word_timestamps_test PRIVATE src/community_models/sanotts/word_timestamps.cpp)
    target_include_directories(sanotts_word_timestamps_test PRIVATE tests/unittests src/community_models/sanotts)
endif()

# sense_asr
if (sense_asr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(sense_asr_word_timestamps_test tests/sense_asr/test_word_timestamps.cpp)
endif()

# shared_mel_migration_probe
if (index_tts2 IN_LIST AUDIOCPP_LINKED_MODELS AND confucius4_tts IN_LIST AUDIOCPP_LINKED_MODELS AND seed_vc IN_LIST AUDIOCPP_LINKED_MODELS AND glm_tts IN_LIST AUDIOCPP_LINKED_MODELS AND niagara_asr IN_LIST AUDIOCPP_LINKED_MODELS AND qwen3_tts IN_LIST AUDIOCPP_LINKED_MODELS AND vieneu_v3_turbo IN_LIST AUDIOCPP_LINKED_MODELS AND dramabox IN_LIST AUDIOCPP_LINKED_MODELS AND mira_tts IN_LIST AUDIOCPP_LINKED_MODELS AND chatterbox IN_LIST AUDIOCPP_LINKED_MODELS AND dots_tts IN_LIST AUDIOCPP_LINKED_MODELS AND kroko_asr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(shared_mel_migration_probe tests/shared_mel_migration/probe.cpp)
    target_link_libraries(shared_mel_migration_probe PRIVATE engine_runtime ggml)
    target_include_directories(shared_mel_migration_probe PRIVATE src/models/chatterbox)
endif()

# sheetsage
if (sheetsage2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(sheetsage_audio_frontend_test tests/unittests/test_sheetsage_audio_frontend.cpp --log)
    add_engine_test(sheetsage_processing_test tests/unittests/test_sheetsage_processing.cpp --log)
endif()
add_executable(sheetsage2_decoder_parity_probe
    src/models/sheetsage/runtime.cpp
    tests/yue2/sheetsage2_decoder_parity_probe.cpp
)
target_link_libraries(sheetsage2_decoder_parity_probe PRIVATE engine_runtime ggml)
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(sheetsage2_decoder_parity_probe PRIVATE OpenMP::OpenMP_CXX)
endif()

# silero_vad (offline input at other sample rates; in-repo weights)
add_engine_test(silero_vad_resample_test tests/silero_vad/resample_test.cpp
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/framework/models/silero_vad"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav")
# silero_vad (the bundled weights reproduce silero-vad 6.2's segments)
add_engine_test(silero_vad_reference_segments_test tests/silero_vad/reference_segments_test.cpp
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/framework/models/silero_vad"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav")
# silero_vad (streaming input of any length, in chunks of any size; in-repo weights)
add_engine_test(silero_vad_streaming_test tests/silero_vad/streaming_test.cpp
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/framework/models/silero_vad"
    "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav")
target_sources(silero_vad_streaming_test PRIVATE app/streaming/streaming.cpp)

# soprano_text_cleaning
add_engine_test(soprano_text_cleaning_test tests/unittests/test_soprano_text_cleaning.cpp)
target_sources(soprano_text_cleaning_test PRIVATE
    src/community_models/soprano_tts/text_normalizer.cpp
    src/community_models/soprano_tts/tokenizer_text.cpp)

# sopro_tts
if (sopro_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(sopro_probe tests/sopro_tts/sopro_probe.cpp)
    set_target_properties(sopro_probe PROPERTIES EXCLUDE_FROM_ALL TRUE)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(sopro_probe PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_executable(test_sopro_tts_audio_ops
        tests/sopro_tts/test_sopro_tts_audio_ops.cpp
    )
    target_link_libraries(test_sopro_tts_audio_ops PRIVATE engine_runtime ggml)
    target_include_directories(test_sopro_tts_audio_ops PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_sopro_tts_audio_ops PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(
        NAME test_sopro_tts_audio_ops
        COMMAND test_sopro_tts_audio_ops
    )
endif()

# sortformer_diar_v2
if (sortformer_diar_v2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(sortformer_v2_aosc_test tests/sortformer_diar/sortformer_v2_aosc_test.cpp)
    target_sources(sortformer_v2_aosc_test PRIVATE src/community_models/sortformer_diar/aosc_state.cpp)
    add_engine_test(sortformer_v2_schedule_test
        tests/sortformer_diar/sortformer_v2_schedule_test.cpp)
    target_sources(sortformer_v2_schedule_test PRIVATE
        src/community_models/sortformer_diar/frontend.cpp
        src/community_models/sortformer_diar/stream_schedule.cpp)
endif()

# soulx_singer
if (soulx_singer IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(soulx_singer_components tests/soulx_singer/components.cpp app/cli/args.cpp)
    target_link_libraries(soulx_singer_components PRIVATE engine_runtime ggml)
    target_include_directories(soulx_singer_components PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# streaming_asr_session
add_engine_test(streaming_asr_session_test tests/unittests/test_streaming_asr_session.cpp)

# supertonic
if (supertonic IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(supertonic_tokenizer_test tests/supertonic/tokenizer_test.cpp)
    target_sources(supertonic_tokenizer_test PRIVATE src/models/supertonic/tokenizer_text.cpp)
    add_engine_test_target(supertonic_codepoint_frontend_probe tests/text/codepoint_frontends.cpp)
    target_compile_definitions(supertonic_codepoint_frontend_probe PRIVATE TEXT_CODEPOINT_MODEL_SUPERTONIC=1)
endif()
add_engine_test(supertonic_vector_convnext_exp_test tests/unittests/test_supertonic_vector_convnext_exp.cpp)

# tdt_decoder_duration_loop
add_engine_test(tdt_decoder_duration_loop_test tests/unittests/test_tdt_decoder_duration_loop.cpp)

# tiny_voca
if (tiny_voca IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(tiny_voca_unit_test tests/tiny_voca/unit_test.cpp)
    target_include_directories(tiny_voca_unit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/community_models/tiny_voca)
    if (MSVC)
        target_compile_options(tiny_voca_unit_test PRIVATE /utf-8)
    endif()
    add_executable(tiny_voca_dizione_probe tests/tiny_voca/dizione_probe.cpp)
    target_include_directories(tiny_voca_dizione_probe PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/community_models/tiny_voca/dizione)
    target_link_libraries(tiny_voca_dizione_probe PRIVATE engine_runtime ggml)
    add_executable(tiny_voca_synth_probe tests/tiny_voca/synth_probe.cpp)
    target_link_libraries(tiny_voca_synth_probe PRIVATE engine_runtime ggml)
endif()

# vibeasr
if (vibeasr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(test_vibeasr_asr
        tests/vibeasr/test_vibeasr_asr.cpp
    )
    target_compile_definitions(test_vibeasr_asr PRIVATE
        ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(test_vibeasr_asr PRIVATE engine_runtime ggml)
    target_include_directories(test_vibeasr_asr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_vibeasr_asr PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(
        NAME test_vibeasr_asr
        COMMAND test_vibeasr_asr --threads 8
    )
    set_tests_properties(test_vibeasr_asr PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 600
    )
    add_executable(test_vibeasr_vae_encoder
        tests/vibeasr/test_vibeasr_vae_encoder.cpp
    )
    target_compile_definitions(test_vibeasr_vae_encoder PRIVATE
        ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(test_vibeasr_vae_encoder PRIVATE engine_runtime ggml)
    target_include_directories(test_vibeasr_vae_encoder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(test_vibeasr_vae_encoder PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(
        NAME test_vibeasr_vae_encoder_sanity
        COMMAND test_vibeasr_vae_encoder --mode sanity
        --model ${CMAKE_CURRENT_SOURCE_DIR}/models/vibeasr/vibeasr-vae-encoder-i8_s.gguf
        --audio ${CMAKE_CURRENT_SOURCE_DIR}/assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav
    )
    set_tests_properties(test_vibeasr_vae_encoder_sanity PROPERTIES
        SKIP_RETURN_CODE 125
        TIMEOUT 300
    )
endif()

# vibevoice
if (vibevoice IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(vibevoice_finetune_overlay_check
        tests/vibevoice/finetune_overlay_check.cpp
    )
    target_link_libraries(vibevoice_finetune_overlay_check PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(vibevoice_finetune_overlay_check PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

# vieneu_v3_turbo
if (vieneu_v3_turbo IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(vieneu_v3_turbo_streaming_test
        tests/vieneu_v3_turbo/test_streaming.cpp)
    target_link_libraries(vieneu_v3_turbo_streaming_test PRIVATE engine_model_vieneu_v3_turbo)
endif()

# deformer
# PyTorch parity of the whole separation path. Needs a facebook/DeFormer release checkpoint, the
# GGUF converted from it, a facebookresearch/DeFormer checkout and a Python with torch,
# torchaudio, soundfile and numpy. The test is skipped (77) until those paths are configured.
if (deformer IN_LIST AUDIOCPP_LINKED_MODELS AND TARGET audiocpp_cli)
    set(AUDIOCPP_DEFORMER_TEST_CHECKPOINT "" CACHE FILEPATH "facebook/DeFormer release checkpoint for the parity test")
    set(AUDIOCPP_DEFORMER_TEST_MODEL "" CACHE FILEPATH "DeFormer GGUF converted from AUDIOCPP_DEFORMER_TEST_CHECKPOINT")
    set(AUDIOCPP_DEFORMER_TEST_SOURCE "" CACHE PATH "facebookresearch/DeFormer checkout for the parity test")
    set(AUDIOCPP_DEFORMER_TEST_BACKENDS "cpu" CACHE STRING "Comma-separated backends compared with PyTorch, e.g. cpu,metal")
    set(AUDIOCPP_DEFORMER_TEST_PYTHON "" CACHE FILEPATH "Python with torch and torchaudio for the parity test")
    set(deformer_test_python "${AUDIOCPP_DEFORMER_TEST_PYTHON}")
    if (NOT deformer_test_python)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        set(deformer_test_python "${Python3_EXECUTABLE}")
    endif()
    if (deformer_test_python)
        add_test(NAME deformer_pytorch_parity
            COMMAND "${deformer_test_python}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/deformer/parity.py"
            --cli "$<TARGET_FILE:audiocpp_cli>"
            --checkpoint "${AUDIOCPP_DEFORMER_TEST_CHECKPOINT}"
            --model "${AUDIOCPP_DEFORMER_TEST_MODEL}"
            --deformer-src "${AUDIOCPP_DEFORMER_TEST_SOURCE}"
            --backends "${AUDIOCPP_DEFORMER_TEST_BACKENDS}"
            --work-dir "${CMAKE_BINARY_DIR}/deformer_parity")
        set_tests_properties(deformer_pytorch_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 7200)
    endif()
endif()

# voice_isolator
if (voice_isolator IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(test_voice_isolator_reference tests/voice_isolator/test_reference.cpp app/cli/args.cpp)
    target_link_libraries(test_voice_isolator_reference PRIVATE engine_runtime ggml)
    target_include_directories(test_voice_isolator_reference PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
    add_engine_test(voice_isolator_domain_test tests/voice_isolator/test_domain.cpp)
endif()

# overtone
if (overtone IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(overtone_domain_test tests/overtone/test_domain.cpp)
    add_executable(test_overtone_reference tests/overtone/test_reference.cpp app/cli/args.cpp)
    target_link_libraries(test_overtone_reference PRIVATE engine_runtime ggml)
    target_include_directories(test_overtone_reference PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
endif()

# Shared VoxCPM tokenizer/codepoint parity probe.
if (voxcpm1 IN_LIST AUDIOCPP_LINKED_MODELS AND voxcpm2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(voxcpm_tokenizer_codepoints_test tests/voxcpm/tokenizer_codepoints.cpp)
endif()

# voxcpm2
if (voxcpm2 IN_LIST AUDIOCPP_LINKED_MODELS)
    set(AUDIOCPP_VOXCPM2_TEST_MODEL "" CACHE FILEPATH "Local VoxCPM2 GGUF for the step-input test")
    add_engine_test_target(voxcpm2_step_inputs_test tests/voxcpm2/step_inputs_test.cpp)
    if (AUDIOCPP_VOXCPM2_TEST_MODEL)
        add_test(NAME voxcpm2_step_inputs COMMAND voxcpm2_step_inputs_test
            --model "${AUDIOCPP_VOXCPM2_TEST_MODEL}")
    endif()
endif()

# voxmel_tts
if (voxmel_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(voxmel_tts_components tests/voxmel_tts/components.cpp app/cli/args.cpp)
    target_link_libraries(voxmel_tts_components PRIVATE engine_runtime ggml)
    target_include_directories(voxmel_tts_components PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# voxtral_realtime
if (voxtral_realtime IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(voxtral_realtime_stream_chunking_test
        tests/unittests/test_voxtral_realtime_stream_chunking.cpp)
    target_sources(voxtral_realtime_stream_chunking_test PRIVATE src/models/voxtral_realtime/frontend.cpp)
endif()

# whistle_asr
if (whistle_asr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(whistle_frontend_test
        tests/whistle_asr/test_frontend.cpp
        src/community_models/whistle_asr/frontend.cpp)
    target_link_libraries(whistle_frontend_test PRIVATE engine_runtime ggml)
    add_test(NAME whistle_frontend_test COMMAND whistle_frontend_test)
    add_executable(whistle_tokenizer_test
        tests/whistle_asr/test_tokenizer.cpp
        src/community_models/whistle_asr/assets.cpp)
    target_link_libraries(whistle_tokenizer_test PRIVATE engine_runtime ggml)
    add_test(NAME whistle_tokenizer_test COMMAND whistle_tokenizer_test)
    set(AUDIOCPP_WHISTLE_TEST_MODEL "" CACHE FILEPATH "Locally converted Whistle GGUF for integration tests")
    add_executable(whistle_assets_test
        tests/whistle_asr/test_assets.cpp
        src/community_models/whistle_asr/assets.cpp
        src/community_models/whistle_asr/decoder.cpp
        src/community_models/whistle_asr/encoder.cpp
        src/community_models/whistle_asr/frontend.cpp
        src/community_models/whistle_asr/graph.cpp
        src/community_models/whistle_asr/runtime.cpp)
    target_link_libraries(whistle_assets_test PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(whistle_assets_test PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if (AUDIOCPP_WHISTLE_TEST_MODEL)
        add_test(NAME whistle_asr_integration COMMAND whistle_assets_test
            "${AUDIOCPP_WHISTLE_TEST_MODEL}"
            "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav"
            "Some call me Nature.")
        add_test(NAME whistle_asr_full_integration COMMAND whistle_assets_test
            "${AUDIOCPP_WHISTLE_TEST_MODEL}"
            "${CMAKE_CURRENT_SOURCE_DIR}/assets/resources/sample_16k.wav"
            "Some call me Nature. Others call me Mother Nature. I've been here for over 4.5 billion years, twenty two thousand five hundred times longer than you."
            --full)
    endif()
endif()

# yue2
if ("yue2" IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(yue2_attention_layout_test tests/yue2/attention_layout_test.cpp)
    add_engine_test(yue2_nar_conditioning_test tests/yue2/nar_conditioning_test.cpp)
    add_engine_test(yue2_nar_windowing_test tests/yue2/nar_windowing_test.cpp)
    add_engine_test(yue2_request_test tests/yue2/request_test.cpp)
    add_executable(yue2_nar_parity_probe
        tests/yue2/yue2_nar_parity_probe.cpp
    )
    target_link_libraries(yue2_nar_parity_probe PRIVATE engine_runtime ggml)
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(yue2_nar_parity_probe PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
add_executable(yue2_vae_parity_probe
    tests/yue2/yue2_vae_parity_probe.cpp
)
target_link_libraries(yue2_vae_parity_probe PRIVATE engine_runtime ggml)
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(yue2_vae_parity_probe PRIVATE OpenMP::OpenMP_CXX)
endif()

# zipenhancer_utility
add_engine_test(zipenhancer_utility_test tests/unittests/test_zipenhancer_utility.cpp)
target_compile_definitions(zipenhancer_utility_test PRIVATE
    ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}"
    ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}"
)

# zipvoice
if (zipvoice IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(zipvoice_codepoints_test tests/zipvoice/codepoints_test.cpp)
    add_executable(zipvoice_parity tests/zipvoice/zipvoice_parity_main.cpp)
    target_link_libraries(zipvoice_parity PRIVATE engine_runtime ggml)
    target_include_directories(zipvoice_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if (ENGINE_ENABLE_OPENMP)
        target_link_libraries(zipvoice_parity PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_executable(zipvoice_zh_tokens tests/zipvoice/zipvoice_zh_tokens_main.cpp)
    target_link_libraries(zipvoice_zh_tokens PRIVATE engine_runtime)
endif()

# zonos2
if (zonos2 IN_LIST AUDIOCPP_LINKED_MODELS)
    set(AUDIOCPP_ZONOS2_MODEL_DIR "" CACHE PATH "ZONOS2 GGUF directory for the zonos2 parity tests")
    set(AUDIOCPP_ZONOS2_PARITY_DIR "" CACHE PATH "ZONOS2 oracle directory (tests/zonos2/make_oracle.sh)")
    add_engine_test_target(zonos2_parity tests/zonos2/parity.cpp)
    if (AUDIOCPP_ZONOS2_MODEL_DIR AND AUDIOCPP_ZONOS2_PARITY_DIR)
        add_test(NAME zonos2_parity_backbone COMMAND zonos2_parity backbone
            "${AUDIOCPP_ZONOS2_MODEL_DIR}/zonos2-q8_0.gguf" "${AUDIOCPP_ZONOS2_PARITY_DIR}")
        add_test(NAME zonos2_parity_backbone_speaker COMMAND zonos2_parity backbone_speaker
            "${AUDIOCPP_ZONOS2_MODEL_DIR}/zonos2-q8_0.gguf" "${AUDIOCPP_ZONOS2_PARITY_DIR}")
        add_test(NAME zonos2_parity_backbone_disk COMMAND zonos2_parity backbone
            "${AUDIOCPP_ZONOS2_MODEL_DIR}/zonos2-q8_0.gguf" "${AUDIOCPP_ZONOS2_PARITY_DIR}" --disk-experts)
        add_test(NAME zonos2_parity_decoder COMMAND zonos2_parity decoder
            "${AUDIOCPP_ZONOS2_MODEL_DIR}/dac.gguf" "${AUDIOCPP_ZONOS2_PARITY_DIR}")
        add_test(NAME zonos2_parity_speaker COMMAND zonos2_parity speaker
            "${AUDIOCPP_ZONOS2_MODEL_DIR}/spk-encoder.gguf" "${AUDIOCPP_ZONOS2_PARITY_DIR}")
    endif()
    add_engine_test_target(zonos2_prompt_test tests/zonos2/prompt_test.cpp)
    if (AUDIOCPP_ZONOS2_PARITY_DIR)
        add_test(NAME zonos2_prompt_test COMMAND zonos2_prompt_test "${AUDIOCPP_ZONOS2_PARITY_DIR}")
    endif()
    if (NOT AUDIOCPP_ZONOS2_PARITY_DIR)
        add_test(NAME zonos2_prompt_test COMMAND zonos2_prompt_test)
    endif()
    if (AUDIOCPP_ZONOS2_MODEL_DIR AND AUDIOCPP_ZONOS2_PARITY_DIR)
        set_tests_properties(zonos2_parity_backbone zonos2_parity_backbone_speaker zonos2_parity_backbone_disk
            PROPERTIES
            PASS_REGULAR_EXPRESSION "PASS"
            TIMEOUT 1800
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(zonos2_parity_decoder zonos2_parity_speaker PROPERTIES
            PASS_REGULAR_EXPRESSION "PASS"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
endif()

# zonos3
if (zonos3 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(zonos3_text_test tests/zonos3/text_test.cpp)
    set(AUDIOCPP_ZONOS3_BACKBONE "" CACHE FILEPATH "backbone-ptq.gguf for ZONOS3 tokenizer vectors")
    set(AUDIOCPP_ZONOS3_MODEL_DIR "" CACHE PATH "ZONOS3-Mini GGUF directory for the zonos3 parity tests")
    set(AUDIOCPP_ZONOS3_PARITY_DIR "" CACHE PATH "ZONOS3 oracle directory (tests/zonos3/make_oracle.sh)")
    add_engine_test_target(zonos3_parity tests/zonos3/parity.cpp)
    if (AUDIOCPP_ZONOS3_MODEL_DIR AND AUDIOCPP_ZONOS3_PARITY_DIR)
        add_test(NAME zonos3_parity_backbone COMMAND zonos3_parity backbone
            "${AUDIOCPP_ZONOS3_MODEL_DIR}/backbone-ptq.gguf" "${AUDIOCPP_ZONOS3_PARITY_DIR}")
        add_test(NAME zonos3_parity_backbone_disk COMMAND zonos3_parity backbone
            "${AUDIOCPP_ZONOS3_MODEL_DIR}/backbone-ptq.gguf" "${AUDIOCPP_ZONOS3_PARITY_DIR}" --disk-experts)
        add_test(NAME zonos3_parity_speaker COMMAND zonos3_parity speaker
            "${AUDIOCPP_ZONOS3_MODEL_DIR}/spk-encoder.gguf" "${AUDIOCPP_ZONOS3_PARITY_DIR}/voice.wav" "${AUDIOCPP_ZONOS3_PARITY_DIR}")
        add_test(NAME zonos3_parity_decoder COMMAND zonos3_parity decoder
            "${AUDIOCPP_ZONOS3_MODEL_DIR}/zac-keep2.gguf" "${AUDIOCPP_ZONOS3_PARITY_DIR}")
        add_test(NAME zonos3_parity_reference COMMAND zonos3_parity reference
            "${AUDIOCPP_ZONOS3_MODEL_DIR}" "${AUDIOCPP_ZONOS3_PARITY_DIR}/voice.wav" "${AUDIOCPP_ZONOS3_PARITY_DIR}")
        set_tests_properties(zonos3_parity_reference PROPERTIES
            PASS_REGULAR_EXPRESSION "PASS"
            TIMEOUT 3600
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    add_engine_test_target(zonos3_tokenizer_test tests/zonos3/tokenizer_test.cpp)
    if (AUDIOCPP_ZONOS3_BACKBONE)
        add_test(NAME zonos3_tokenizer_test COMMAND zonos3_tokenizer_test
            "${AUDIOCPP_ZONOS3_BACKBONE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/zonos3/tokenizer_vectors.json")
    endif()
    if (AUDIOCPP_ZONOS3_MODEL_DIR AND AUDIOCPP_ZONOS3_PARITY_DIR)
        set_tests_properties(zonos3_parity_backbone zonos3_parity_backbone_disk zonos3_parity_speaker
            zonos3_parity_decoder PROPERTIES
            PASS_REGULAR_EXPRESSION "PASS"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
endif()

# zonos3_small (a second loader in the zonos3 target)
if (zonos3 IN_LIST AUDIOCPP_LINKED_MODELS)
    # Refcomp rows and teacher-forced backbone logits against the Python reference (tests/zonos3_small/make_goldens.py).
    # The parity binary prints one line per case and exits non-zero when any case fails.
    set(AUDIOCPP_ZONOS3_SMALL_MODEL_DIR "" CACHE PATH "ZONOS3-Small GGUF directory for the zonos3_small parity tests")
    set(AUDIOCPP_ZONOS3_SMALL_BACKBONE "backbone-q8_0.gguf" CACHE STRING "Backbone GGUF in AUDIOCPP_ZONOS3_SMALL_MODEL_DIR")
    set(AUDIOCPP_ZONOS3_SMALL_GOLDENS "" CACHE PATH "Golden directory written by tests/zonos3_small/make_goldens.py")
    add_engine_test_target(zonos3_small_parity tests/zonos3_small/parity.cpp)
    if (AUDIOCPP_ZONOS3_SMALL_MODEL_DIR AND AUDIOCPP_ZONOS3_SMALL_GOLDENS)
        add_test(NAME zonos3_small_parity_wave COMMAND zonos3_small_parity wave
            "${AUDIOCPP_ZONOS3_SMALL_MODEL_DIR}/wave-encoder.gguf" "${AUDIOCPP_ZONOS3_SMALL_GOLDENS}")
        add_test(NAME zonos3_small_parity_refcomp COMMAND zonos3_small_parity refcomp
            "${AUDIOCPP_ZONOS3_SMALL_MODEL_DIR}/refcomp.gguf" "${AUDIOCPP_ZONOS3_SMALL_GOLDENS}")
        add_test(NAME zonos3_small_parity_backbone COMMAND zonos3_small_parity backbone
            "${AUDIOCPP_ZONOS3_SMALL_MODEL_DIR}/${AUDIOCPP_ZONOS3_SMALL_BACKBONE}" "${AUDIOCPP_ZONOS3_SMALL_GOLDENS}")
        add_test(NAME zonos3_small_parity_backbone_disk COMMAND zonos3_small_parity backbone
            "${AUDIOCPP_ZONOS3_SMALL_MODEL_DIR}/${AUDIOCPP_ZONOS3_SMALL_BACKBONE}" "${AUDIOCPP_ZONOS3_SMALL_GOLDENS}"
            --disk-experts)
        set_tests_properties(zonos3_small_parity_wave zonos3_small_parity_refcomp zonos3_small_parity_backbone
                             zonos3_small_parity_backbone_disk
            PROPERTIES
            TIMEOUT 3600
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    # Prompts with the checkpoint tokenizer (cases from tests/zonos3_small/make_prompt_cases.py).
    add_engine_test_target(zonos3_small_chat_test tests/zonos3_small/chat_test.cpp)
    if (AUDIOCPP_ZONOS3_SMALL_MODEL_DIR)
        add_test(NAME zonos3_small_chat_test COMMAND zonos3_small_chat_test
            "${AUDIOCPP_ZONOS3_SMALL_MODEL_DIR}/${AUDIOCPP_ZONOS3_SMALL_BACKBONE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/zonos3_small/prompt_cases.json")
    endif()
endif()

# gigaedge_tts
if (gigaedge_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    # Manual probe: the acoustic chain stage by stage against reference dumps (docs/models/gigaedge_tts.md).
    add_engine_test_target(gigaedge_tts_acoustic_parity_probe tests/gigaedge_tts/acoustic_parity_probe.cpp)
    # Manual probe: the text stage (normalized, stressed, plain and marked text) of every line of a file.
    add_engine_test_target(gigaedge_tts_frontend_probe tests/gigaedge_tts/frontend_probe.cpp)
endif()

# gigaedge_enhance
if (gigaedge_enhance IN_LIST AUDIOCPP_LINKED_MODELS AND TARGET audiocpp_cli)
    add_engine_test_target(gigaedge_enhance_concurrent_sessions_test
        tests/gigaedge_enhance/test_concurrent_sessions.cpp)
    set(AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE "" CACHE PATH
        "Local ai-sage/GigaEdge-Enhance checkout with quality48, hybrid48 and fast8 ONNX directories for parity tests")
    set(AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_GGUF "" CACHE FILEPATH
        "quality48 GGUF for the GigaEdge Enhance parity test")
    set(AUDIOCPP_GIGAEDGE_ENHANCE_HYBRID48_GGUF "" CACHE FILEPATH
        "hybrid48 GGUF for the GigaEdge Enhance parity test")
    set(AUDIOCPP_GIGAEDGE_ENHANCE_FAST8_GGUF "" CACHE FILEPATH
        "fast8 GGUF for the GigaEdge Enhance parity test")
    set(AUDIOCPP_GIGAEDGE_ENHANCE_TEST_PYTHON "" CACHE FILEPATH
        "Python with numpy, onnx, onnxruntime and PyYAML for the GigaEdge Enhance parity tests")
    set(AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_RKNN_ENGINE "" CACHE FILEPATH
        "Optional RK3588 RKNN engine for the quality48 board parity test")
    set(AUDIOCPP_GIGAEDGE_ENHANCE_TFLITE_PYTHON "" CACHE FILEPATH
        "Python with ai_edge_litert for the optional GigaEdge Enhance TFLite parity test")
    set(AUDIOCPP_GIGAEDGE_ENHANCE_TFLITE_PYTHONPATH "" CACHE PATH
        "Optional PYTHONPATH directory containing ai_edge_litert for the TFLite parity test")
    if (AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_GGUF)
        add_test(NAME gigaedge_enhance_concurrent_sessions_test
            COMMAND gigaedge_enhance_concurrent_sessions_test "${AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_GGUF}")
        set_tests_properties(gigaedge_enhance_concurrent_sessions_test PROPERTIES TIMEOUT 600)
    endif()
    if (AUDIOCPP_GIGAEDGE_ENHANCE_FAST8_GGUF)
        add_test(NAME gigaedge_enhance_fast8_concurrent_sessions_test
            COMMAND gigaedge_enhance_concurrent_sessions_test
                "${AUDIOCPP_GIGAEDGE_ENHANCE_FAST8_GGUF}" 8000 1600)
        set_tests_properties(gigaedge_enhance_fast8_concurrent_sessions_test PROPERTIES TIMEOUT 600)
    endif()
    if (AUDIOCPP_GIGAEDGE_ENHANCE_HYBRID48_GGUF)
        add_test(NAME gigaedge_enhance_hybrid48_concurrent_sessions_test
            COMMAND gigaedge_enhance_concurrent_sessions_test
                "${AUDIOCPP_GIGAEDGE_ENHANCE_HYBRID48_GGUF}")
        set_tests_properties(gigaedge_enhance_hybrid48_concurrent_sessions_test PROPERTIES TIMEOUT 600)
    endif()
    set(gigaedge_enhance_test_python "${AUDIOCPP_GIGAEDGE_ENHANCE_TEST_PYTHON}")
    if (NOT gigaedge_enhance_test_python)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        set(gigaedge_enhance_test_python "${Python3_EXECUTABLE}")
    endif()
    if (gigaedge_enhance_test_python AND AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE)
        add_test(NAME gigaedge_enhance_converter_guards
            COMMAND "${gigaedge_enhance_test_python}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/gigaedge_enhance/check_converter_guards.py"
                "${AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE}")
        set_tests_properties(gigaedge_enhance_converter_guards PROPERTIES TIMEOUT 600)
        if (AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_GGUF)
            add_test(NAME gigaedge_enhance_quality48_parity
                COMMAND "${gigaedge_enhance_test_python}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/gigaedge_enhance/check_native_parity.py"
                    --model "${AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE}/quality48/onnx/model.onnx"
                    --gguf "${AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_GGUF}"
                    --cli "$<TARGET_FILE:audiocpp_cli>"
                    --synthetic 4800 --mode both)
            set_tests_properties(gigaedge_enhance_quality48_parity PROPERTIES TIMEOUT 600)
        endif()
        if (ENGINE_ENABLE_RKNN AND AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_GGUF AND
            AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_RKNN_ENGINE)
            add_test(NAME gigaedge_enhance_quality48_rknn_parity
                COMMAND "${gigaedge_enhance_test_python}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/gigaedge_enhance/check_native_parity.py"
                    --model "${AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE}/quality48/onnx/model.onnx"
                    --gguf "${AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_GGUF}"
                    --cli "$<TARGET_FILE:audiocpp_cli>"
                    --backend cpu --synthetic 4800 --mode both --tolerance 1e-2
                    --session-option "gigaedge_enhance.exec_plan={\"network\":{\"impl\":\"rknn\",\"artifacts\":{\"main\":\"${AUDIOCPP_GIGAEDGE_ENHANCE_QUALITY48_RKNN_ENGINE}\"}}}")
            set_tests_properties(gigaedge_enhance_quality48_rknn_parity PROPERTIES TIMEOUT 600)
        endif()
        if (AUDIOCPP_GIGAEDGE_ENHANCE_HYBRID48_GGUF)
            add_test(NAME gigaedge_enhance_hybrid48_parity
                COMMAND "${gigaedge_enhance_test_python}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/gigaedge_enhance/check_native_parity.py"
                    --model "${AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE}/hybrid48/onnx/model.onnx"
                    --gguf "${AUDIOCPP_GIGAEDGE_ENHANCE_HYBRID48_GGUF}"
                    --cli "$<TARGET_FILE:audiocpp_cli>"
                    --synthetic 4800 --mode both)
            set_tests_properties(gigaedge_enhance_hybrid48_parity PROPERTIES TIMEOUT 600)
        endif()
        if (AUDIOCPP_GIGAEDGE_ENHANCE_FAST8_GGUF)
            add_test(NAME gigaedge_enhance_fast8_parity
                COMMAND "${gigaedge_enhance_test_python}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/gigaedge_enhance/check_native_parity.py"
                    --model "${AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE}/fast8/onnx/model.onnx"
                    --gguf "${AUDIOCPP_GIGAEDGE_ENHANCE_FAST8_GGUF}"
                    --cli "$<TARGET_FILE:audiocpp_cli>"
                    --synthetic 8000 --mode both --zero-gap-hops 2 --tolerance 0.02)
            set_tests_properties(gigaedge_enhance_fast8_parity PROPERTIES TIMEOUT 600)
        endif()
    endif()
    if (AUDIOCPP_GIGAEDGE_ENHANCE_TFLITE_PYTHON AND AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE AND
        EXISTS "${AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE}/quality48/tflite/model.tflite" AND
        EXISTS "${AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE}/hybrid48/tflite/model.tflite")
        add_test(NAME gigaedge_enhance_tflite_parity
            COMMAND "${AUDIOCPP_GIGAEDGE_ENHANCE_TFLITE_PYTHON}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/gigaedge_enhance/check_tflite_parity.py"
                --source "${AUDIOCPP_GIGAEDGE_ENHANCE_TEST_SOURCE}"
                --samples 4800 --tolerance 1e-5)
        set_tests_properties(gigaedge_enhance_tflite_parity PROPERTIES TIMEOUT 600)
        if (AUDIOCPP_GIGAEDGE_ENHANCE_TFLITE_PYTHONPATH)
            set_tests_properties(gigaedge_enhance_tflite_parity PROPERTIES
                ENVIRONMENT "PYTHONPATH=${AUDIOCPP_GIGAEDGE_ENHANCE_TFLITE_PYTHONPATH}")
        endif()
    endif()
endif()

# yingmusic_singer_plus
if (yingmusic_singer_plus IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(yingmusic_singer_plus_components
        tests/yingmusic_singer_plus/components.cpp app/cli/args.cpp)
    target_link_libraries(yingmusic_singer_plus_components PRIVATE engine_runtime ggml)
    target_include_directories(yingmusic_singer_plus_components PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

if(groovamusic IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(groovamusic_lifecycle tests/groovamusic/lifecycle.cpp)
    target_sources(groovamusic_lifecycle PRIVATE app/cli/args.cpp)
    target_include_directories(groovamusic_lifecycle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

if(ace_music IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(ace_music_reference tests/ace_music/reference.cpp)
    target_sources(ace_music_reference PRIVATE app/cli/args.cpp)
    target_include_directories(ace_music_reference PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_engine_test_target(ace_music_lifecycle tests/ace_music/lifecycle.cpp)
    target_sources(ace_music_lifecycle PRIVATE app/cli/args.cpp)
    target_include_directories(ace_music_lifecycle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

if(longcat_audiodit2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(longcat_audiodit2_reference tests/longcat_audiodit2/reference.cpp)
    target_sources(longcat_audiodit2_reference PRIVATE app/cli/args.cpp)
    target_include_directories(longcat_audiodit2_reference PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# Shared codepoint migration checks, using both models' installed resources.
if (audio8_tts IN_LIST AUDIOCPP_LINKED_MODELS AND chatterbox IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(text_codepoint_models_test tests/text/codepoint_models.cpp)
endif()

# miotts
if ("miotts" IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(miotts_codepoint_session_probe tests/text/codepoint_sessions.cpp)
    target_compile_definitions(miotts_codepoint_session_probe PRIVATE TEXT_CODEPOINT_SESSION_MIO=1)
    audiocpp_use_utf8_codepage(miotts_codepoint_session_probe)
endif()

if (pocket_tts IN_LIST AUDIOCPP_LINKED_MODELS AND pocket_tts_small IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(pocket_codepoint_frontend_probe tests/text/codepoint_sessions.cpp)
    target_compile_definitions(pocket_codepoint_frontend_probe PRIVATE TEXT_CODEPOINT_SESSION_POCKET=1
        ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}")
    target_include_directories(pocket_codepoint_frontend_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external/llama_tokenizer)
    audiocpp_use_utf8_codepage(pocket_codepoint_frontend_probe)
endif()

if (fireredtts3 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(fireredtts3_codepoint_session_probe tests/text/codepoint_sessions.cpp)
    target_compile_definitions(fireredtts3_codepoint_session_probe PRIVATE TEXT_CODEPOINT_SESSION_FIRERED=1)
    audiocpp_use_utf8_codepage(fireredtts3_codepoint_session_probe)
endif()

foreach(model IN ITEMS sanotts sopro_tts f5_tts inflect_v2 kitten_tts vieneu_v3_turbo reverb soprano_tts zonos3 fish_drama3)
    if (model IN_LIST AUDIOCPP_LINKED_MODELS)
        string(TOUPPER "${model}" model_macro)
        add_engine_test_target(${model}_codepoint_frontend_probe tests/text/codepoint_frontends.cpp)
        target_compile_definitions(${model}_codepoint_frontend_probe PRIVATE TEXT_CODEPOINT_MODEL_${model_macro}=1)
    endif()
endforeach()
if (TARGET f5_tts_codepoint_frontend_probe)
    target_compile_definitions(f5_tts_codepoint_frontend_probe PRIVATE F5_MEL_TEST=1)
endif()
if (TARGET fish_drama3_codepoint_frontend_probe)
    target_include_directories(fish_drama3_codepoint_frontend_probe PRIVATE external/utf8proc)
    target_compile_definitions(fish_drama3_codepoint_frontend_probe PRIVATE UTF8PROC_STATIC)
endif()

# dialogue_sidon2
if (dialogue_sidon2 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_executable(dialogue_sidon2_lifecycle tests/dialogue_sidon2/lifecycle.cpp app/cli/args.cpp)
    target_link_libraries(dialogue_sidon2_lifecycle PRIVATE engine_runtime ggml)
    target_include_directories(dialogue_sidon2_lifecycle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tests/unittests)
endif()

if (speaker_encoders IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test_target(speaker_encoders_probe tests/speaker_encoders/probe.cpp)
endif()
