# Self-contained unit/component tests and existing application contract checks.
# Keep shared framework and cross-model coverage here. Model-only tests belong in models.cmake.
# No pretrained checkpoints, full-model inference, or model benchmarks.
# Put those tests in models.cmake under ENGINE_BUILD_MODEL_TESTS.
# Included only when ENGINE_BUILD_TESTS is enabled.

# asr_chunk_progress_log
add_engine_test(asr_chunk_progress_log_test tests/unittests/test_asr_chunk_progress_log.cpp)

# asr_graph_capacity
add_engine_test(asr_graph_capacity_test tests/unittests/test_asr_graph_capacity.cpp)

# MT-Sidon activity masks
if (mt_sidon IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(mt_sidon_activity_test tests/mt_sidon/activity.cpp)
endif()

# attention_fallback
add_engine_test(attention_fallback_test tests/unittests/test_attention_fallback.cpp)

# audio_chunking
add_engine_test(audio_chunking_test tests/unittests/test_audio_chunking.cpp)

# audio_dsp
add_engine_test(audio_dsp_test tests/unittests/test_audio_dsp.cpp)

# audio_time_stretch
add_engine_test(audio_time_stretch_test tests/unittests/test_audio_time_stretch.cpp)

# audiotools_loudness
add_engine_test(audiotools_loudness_test tests/unittests/test_audiotools_loudness.cpp)

# backend_device_resolution
add_engine_test(backend_device_resolution_test tests/unittests/test_backend_device_resolution.cpp)

# Beat This! log-mel extraction, chunk aggregation and peak picking
if (beat_this IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(beat_this_processing_test tests/beat_this/processing.cpp)
endif()

# TinyASR input checks, text cleanup, segmentation and decoder searches
if (tinyasr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(tinyasr_processing_test tests/tinyasr/processing.cpp)
    # A search that does not end is one of the failures checked there.
    set_tests_properties(tinyasr_processing_test PROPERTIES TIMEOUT 60)
endif()

# cancellation state
add_engine_test(cancel_state_test tests/unittests/test_cancel_state.cpp)

# graph executor
add_engine_test(graph_executor_test tests/unittests/test_graph_executor.cpp)

# Bundled asset paths beside the module (default VAD model)
add_engine_test(bundled_assets_test tests/unittests/test_bundled_assets.cpp $<TARGET_FILE_DIR:bundled_assets_test>)

# C ABI export contract
if (AUDIOCPP_BUILD_C_API)
    if (Python3_Interpreter_FOUND)
        set(AUDIOCPP_EXPORT_TOOL_ARGS "")
        if (MSVC)
            get_filename_component(AUDIOCPP_MSVC_BIN "${CMAKE_CXX_COMPILER}" DIRECTORY)
            find_program(AUDIOCPP_DUMPBIN dumpbin HINTS "${AUDIOCPP_MSVC_BIN}" NO_DEFAULT_PATH)
            if (AUDIOCPP_DUMPBIN)
                list(APPEND AUDIOCPP_EXPORT_TOOL_ARGS --symbol-tool "${AUDIOCPP_DUMPBIN}")
            endif()
            list(APPEND AUDIOCPP_EXPORT_TOOL_ARGS --require-tool)
        endif()
        add_test(NAME audiocpp_c_api_exports
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/capi/export_surface.py"
            --build-dir "${CMAKE_BINARY_DIR}"
            --header "${CMAKE_CURRENT_SOURCE_DIR}/include/audiocpp.h"
            ${AUDIOCPP_EXPORT_TOOL_ARGS})
        set_tests_properties(audiocpp_c_api_exports PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_engine_test(capi_session_backend_test tests/unittests/test_capi_session_backend.cpp)
    add_engine_test(capi_session_batch_test tests/unittests/test_capi_session_batch.cpp)
    add_engine_test(capi_stream_callback_test tests/unittests/test_capi_stream_callback.cpp)
endif()

# cache_key
add_engine_test(cache_key_test tests/unittests/test_cache_key.cpp --log)

# chat_session
add_engine_test(chat_session_test tests/unittests/test_chat_session.cpp --log)

# chinese_normalization
add_engine_test(chinese_normalization_test tests/unittests/test_chinese_normalization.cpp)

# Dictionary lookup and phrase matching, without model packages.
add_engine_test(ascii_transliteration_test tests/unittests/test_ascii_transliteration.cpp --log)
audiocpp_use_utf8_codepage(ascii_transliteration_test)

add_engine_test(japanese_text_test tests/unittests/test_japanese_text.cpp --log)
audiocpp_use_utf8_codepage(japanese_text_test)

add_engine_test(mandarin_pinyin_test tests/unittests/test_mandarin_pinyin.cpp --log)
audiocpp_use_utf8_codepage(mandarin_pinyin_test)
target_link_libraries(mandarin_pinyin_test PRIVATE Threads::Threads)

# chinese_variant
add_engine_test(chinese_variant_test tests/unittests/test_chinese_variant.cpp)

# io_text
add_engine_test(io_text_test tests/unittests/test_io_text.cpp)

# citrinet_tokenizer_decode
add_engine_test(citrinet_tokenizer_decode_test tests/unittests/test_citrinet_tokenizer_decode.cpp)
target_compile_definitions(citrinet_tokenizer_decode_test PRIVATE
    ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}"
)

# conv1d_pertap_fast_path
add_engine_test(conv1d_pertap_fast_path_test tests/unittests/test_conv1d_pertap_fast_path.cpp)

# col2im_channel_fast (Metal only)
if (ENGINE_ENABLE_METAL)
    add_engine_test(col2im_channel_fast_test tests/unittests/test_col2im_channel_fast.cpp)
    set_tests_properties(col2im_channel_fast_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# metal_q8_pair_matvec (Metal only): opt-in Q8_0 two-row matvec lowering
if (ENGINE_ENABLE_METAL)
    add_engine_test(metal_q8_pair_matvec_test tests/unittests/test_metal_q8_pair_matvec.cpp)
    set_tests_properties(metal_q8_pair_matvec_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# fish_fast_sample_metal (Metal only): Fish Audio model-local fast-AR Metal sampler
if (ENGINE_ENABLE_METAL AND APPLE AND TARGET engine_fish_audio_metal_sampler)
    add_engine_test(fish_fast_sample_metal_test tests/unittests/test_fish_fast_sample_metal.cpp)
    target_include_directories(fish_fast_sample_metal_test PRIVATE "${CMAKE_SOURCE_DIR}/src/models/fish_audio")
    target_link_libraries(fish_fast_sample_metal_test PRIVATE engine_fish_audio_metal_sampler)
    set_tests_properties(fish_fast_sample_metal_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# convnext_modules
add_engine_test(convnext_modules_test
    tests/unittests/test_convnext_modules.cpp
    --log ${CMAKE_CURRENT_BINARY_DIR}/convnext_modules_test.log)

# cpu_extra_buffers
add_engine_test(cpu_extra_buffers_test tests/unittests/test_cpu_extra_buffers.cpp)

# Filesystem byte cache (no model checkpoints).
add_engine_test(disk_cache_test tests/unittests/test_disk_cache.cpp --log)

if (crisperwhisper IN_LIST AUDIOCPP_LINKED_MODELS)
    # Encoder flash attention: option resolution and the same output as explicit attention
    add_engine_test(crisperwhisper_encoder_attention_test
        tests/unittests/test_crisperwhisper_encoder_attention.cpp)
endif()

# ctc_host_decoder
add_engine_test(ctc_host_decoder_test tests/unittests/test_ctc_host_decoder.cpp)
add_engine_test(hotword_decoder_test tests/unittests/test_hotword_decoder.cpp)
audiocpp_use_utf8_codepage(hotword_decoder_test)

# Synthetic CUDA operator and random-generator checks
if (ENGINE_ENABLE_CUDA)
    add_engine_test(cuda_bias_fusion_test tests/unittests/test_cuda_bias_fusion.cpp)
    set_tests_properties(cuda_bias_fusion_test PROPERTIES SKIP_RETURN_CODE 77)
    if (NOT GGML_BACKEND_DL)
        add_engine_test(cuda_head_convert_test tests/unittests/test_cuda_head_convert.cpp)
        target_link_libraries(cuda_head_convert_test PRIVATE CUDA::cudart_static)
        set_tests_properties(cuda_head_convert_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_engine_test(cuda_rope_rows_test tests/unittests/test_cuda_rope_rows.cpp)
    set_tests_properties(cuda_rope_rows_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(cuda_round_bf16_fusion_test tests/unittests/test_cuda_round_bf16_fusion.cpp)
    set_tests_properties(cuda_round_bf16_fusion_test PROPERTIES SKIP_RETURN_CODE 77)
    add_engine_test(torch_random_cuda_multi_device_test tests/unittests/test_torch_random_cuda_multi_device.cu)
    target_include_directories(torch_random_cuda_multi_device_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(torch_random_cuda_multi_device_test PRIVATE CUDA::cudart)
    set_tests_properties(torch_random_cuda_multi_device_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# discrete_sampling
add_engine_test(discrete_sampling_test tests/unittests/test_discrete_sampling.cpp)

# decoder_write_only_cache
add_engine_test(decoder_write_only_cache_test tests/unittests/test_decoder_write_only_cache.cpp)

# snake1d_metal: Snake1dModule numerical/dispatch parity and Metal GGML_OP_SNAKE_1D kernel
add_engine_test(snake1d_metal_test tests/unittests/test_snake1d_metal.cpp)
if (ENGINE_ENABLE_METAL)
    target_compile_definitions(snake1d_metal_test PRIVATE ENGINE_TEST_EXPECT_METAL=1)
    set_tests_properties(snake1d_metal_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# semantic_dac_vae_runtime: toggle topology, parity, and graph allocation diagnostics
add_engine_test(semantic_dac_vae_runtime_test tests/unittests/test_semantic_dac_vae_runtime.cpp)

# device_denoiser_runtime
add_engine_test(device_denoiser_runtime_test
    tests/unittests/test_device_denoiser_runtime.cpp
    --log ${CMAKE_CURRENT_BINARY_DIR}/device_denoiser_runtime_test.log)

# diffusion_math
add_engine_test(diffusion_math_test tests/unittests/test_diffusion_math.cpp)

# dit_runtime
add_engine_test(dit_runtime_test
    tests/unittests/test_dit_runtime.cpp
    --log ${CMAKE_CURRENT_BINARY_DIR}/dit_runtime_test.log)

add_engine_test(unet_test tests/unittests/test_unet.cpp
    --log ${CMAKE_CURRENT_BINARY_DIR}/unet_test.log)

# encoder_module

add_engine_test(encoder_module_test tests/unittests/test_encoder_modules.cpp)
target_include_directories(encoder_module_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external/ggml/src/ggml-vulkan)

# espeak
add_engine_test(espeak_data_test tests/unittests/test_espeak_data.cpp)
target_link_libraries(espeak_data_test PRIVATE Threads::Threads)
add_engine_test(espeak_phonemizer_test
    tests/unittests/test_espeak_phonemizer.cpp
    $<TARGET_FILE:espeak_test_library> $<TARGET_FILE:espeak_test_missing_symbol>)
target_link_libraries(espeak_phonemizer_test PRIVATE Threads::Threads)
add_dependencies(espeak_phonemizer_test espeak_test_library espeak_test_missing_symbol)
add_library(espeak_test_library SHARED tests/unittests/espeak_test_library.cpp)
target_link_libraries(espeak_test_library PRIVATE Threads::Threads)
add_library(espeak_test_missing_symbol SHARED tests/unittests/espeak_test_library.cpp)
target_link_libraries(espeak_test_missing_symbol PRIVATE Threads::Threads)
target_compile_definitions(espeak_test_missing_symbol PRIVATE ESPEAK_TEST_MISSING_SYMBOL=1)

# Vocabulary file and prompt assembly (F5-TTS)
if (f5_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(f5_tts_prompt_test tests/f5_tts/prompt.cpp)
endif()

# Prompt chunking, expert quantization and LoRA switching (Drama3)
if (fish_drama3 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(fish_drama3_chunk_speaker_test tests/fish_drama3/chunk_speaker_test.cpp)
    add_engine_test(fish_drama3_expert_quantization_test
        tests/fish_drama3/expert_quantization_test.cpp)
    add_engine_test(fish_drama3_lora_test tests/fish_drama3/lora_test.cpp)
endif()

# gated_delta_net_module
add_engine_test(gated_delta_net_module_test tests/unittests/test_gated_delta_net_module.cpp cpu --log)

# gguf_tensor_source
add_engine_test(gguf_tensor_source_test tests/unittests/test_gguf_tensor_source.cpp)

# hf_sampler
add_engine_test(hf_sampler_test tests/unittests/test_hf_sampler.cpp)

# hf_tokenizer_sequence_decode
add_engine_test(hf_tokenizer_sequence_decode_test tests/unittests/test_hf_tokenizer_sequence_decode.cpp)

# hf_tokenizer_vocab_bounds
add_engine_test(hf_tokenizer_vocab_bounds_test tests/unittests/test_hf_tokenizer_vocab_bounds.cpp)

# hf_unigram_tokenizer
add_engine_test(hf_unigram_tokenizer_test tests/unittests/test_hf_unigram_tokenizer.cpp)

if (higgs_audio_stt IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(higgs_audio_stt_attention_mask_test tests/higgs_audio_stt/attention_mask.cpp)
endif()

# Duration and Torch noise parity (Irodori-TTS)
if (irodori_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(irodori_duration_noise_test tests/irodori_tts/test_duration_noise.cpp)
endif()

# kaldi_fbank_sparse
add_engine_test(kaldi_fbank_sparse_test tests/unittests/test_kaldi_fbank_sparse.cpp)

# llama_bpe_pretokenizer_hook
add_engine_test(llama_bpe_pretokenizer_hook_test tests/unittests/test_llama_bpe_pretokenizer_hook.cpp)

# lstm_sequence
add_engine_test(lstm_sequence_test tests/unittests/test_lstm_sequence.cpp --log)

# mel_spectrogram_frontend
add_engine_test(mel_spectrogram_frontend_test tests/unittests/test_mel_spectrogram_frontend.cpp)

# midi_file
add_engine_test(midi_file_test tests/unittests/test_midi_file.cpp)

# pokka_tts frame noise, English text, config validation and chunking (no checkpoint)
if (pokka_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(pokka_tts_frontend_test tests/pokka_tts/test_frontend.cpp)
    add_engine_test(pokka_tts_assets_test tests/pokka_tts/test_assets.cpp)
    add_engine_test(pokka_tts_chunking_test tests/pokka_tts/test_chunking.cpp)
endif()

# musicgen delay pattern, sinusoidal positions and sampling (header-only components)
if (musicgen IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(musicgen_pattern_test tests/musicgen/test_pattern.cpp)
endif()

# Framework model-family routing contracts
add_engine_test(model_routing_test
    tests/unittests/test_model_routing.cpp
    --log ${CMAKE_CURRENT_BINARY_DIR}/model_routing_test.log)

# Model-spec schema and contract validation
add_engine_test(model_spec_system_test tests/unittests/test_model_spec_system.cpp)
target_compile_definitions(model_spec_system_test
    PRIVATE AUDIOCPP_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

# Apple positional reads on synthetic GGUF expert banks
if (APPLE)
    add_engine_test(apple_expert_reader_test tests/unittests/test_apple_expert_reader.cpp)
endif()

# moe_engine
add_engine_test(moe_engine_test tests/unittests/test_moe_engine.cpp --log)
target_sources(moe_engine_test PRIVATE tests/unittests/test_allocation_failure.cpp)

# moe_engine_composition
add_engine_test(moe_engine_composition_test tests/unittests/test_moe_engine_composition.cpp --log)

# moe_engine_math
add_engine_test(moe_engine_math_test tests/unittests/test_moe_engine_math.cpp --log)

# moe_policy
add_engine_test(moe_policy_test tests/unittests/test_moe_policy.cpp --log)

# moe_prepared_graph
add_engine_test(moe_prepared_graph_test tests/unittests/test_moe_prepared_graph.cpp --log)
target_include_directories(moe_prepared_graph_test PRIVATE external/ggml/src)

# Synthetic frontend, tokenizer, runtime and session checks (NeMo Conformer-CTC)
if (nemo_conformer_ctc IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(nemo_conformer_ctc_test tests/nemo_conformer_ctc/test_nemo_conformer_ctc.cpp)
    target_compile_definitions(nemo_conformer_ctc_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
endif()

# Nemotron 3 Diarization CPU extra-buffer weight loading and graph validation
if (nemotron_3_diar IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(nemotron_3_diar_cpu_repack_test tests/nemotron_3_diar/cpu_repack_test.cpp)
endif()

# NEON tensor, block and vocoder component checks
if (ENGINE_ENABLE_NEON)
    add_engine_test(neon_blocks_test tests/unittests/test_neon_blocks.cpp)
    target_include_directories(neon_blocks_test PRIVATE src/framework/neon)
    add_executable(neon_library_test tests/unittests/test_neon_library.cpp)
    target_include_directories(neon_library_test PRIVATE tests/unittests)
    target_link_libraries(neon_library_test PRIVATE engine_neon)
    add_test(NAME neon_library_test COMMAND neon_library_test)
    add_executable(neon_tensor_ops_test tests/unittests/test_neon_tensor_ops.cpp)
    target_link_libraries(neon_tensor_ops_test PRIVATE engine_neon)
    add_test(NAME neon_tensor_ops_test COMMAND neon_tensor_ops_test)
    add_executable(neon_vocoder_test tests/unittests/test_neon_vocoder.cpp)
    target_link_libraries(neon_vocoder_test PRIVATE engine_neon)
    add_test(NAME neon_vocoder_test COMMAND neon_vocoder_test)
    set_tests_properties(neon_vocoder_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# partial_text
add_engine_test(partial_text_test tests/unittests/test_partial_text.cpp)

# partial_text_render
add_engine_test(partial_text_render_test tests/unittests/test_partial_text_render.cpp)

# prepared_graph
add_engine_test(prepared_graph_test
    tests/unittests/test_prepared_graph.cpp
    --log ${CMAKE_CURRENT_BINARY_DIR}/prepared_graph_test.log)
target_sources(prepared_graph_test PRIVATE tests/unittests/test_allocation_failure.cpp)
target_include_directories(prepared_graph_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external/ggml/src)

# quantize_chunking
add_engine_test(quantize_chunking_test tests/unittests/test_quantize_chunking.cpp)

if (qwen3_asr IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(qwen3_asr_cpu_repack_test tests/qwen3_asr/cpu_repack_test.cpp)
endif()

# Voice-clone speaker mel and reference-audio resampling (Qwen3-TTS)
if (qwen3_tts IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(qwen3_tts_clone_frontend_test tests/qwen3_tts/test_clone_frontend.cpp mel)
    target_include_directories(qwen3_tts_clone_frontend_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/models/qwen3_tts)
    add_test(NAME qwen3_tts_reference_resample_test COMMAND qwen3_tts_clone_frontend_test resample)
    set_tests_properties(qwen3_tts_reference_resample_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# recipe
add_engine_test(recipe_test tests/unittests/test_recipe.cpp)
target_sources(recipe_test PRIVATE ${AUDIOCPP_RECIPE_SOURCES})
target_include_directories(recipe_test PRIVATE app/recipe)

# rknn_engine
add_engine_test(rknn_engine_test tests/unittests/test_rknn_engine.cpp)
if (ENGINE_ENABLE_RKNN)
    target_compile_definitions(rknn_engine_test PRIVATE ENGINE_HAVE_RKNN=1)
    if (ENGINE_RKNN_INCLUDE_DIR)
        target_include_directories(rknn_engine_test PRIVATE ${ENGINE_RKNN_INCLUDE_DIR})
    endif()
endif()

# rope_transformer_encoder
add_engine_test(rope_transformer_encoder_test tests/unittests/test_rope_transformer_encoder.cpp)

# safetensors_metadata_depth
add_engine_test(safetensors_metadata_depth_test tests/unittests/test_safetensors_metadata_depth.cpp)

# safetensors_offsets
add_engine_test(safetensors_offsets_test tests/unittests/test_safetensors_offsets.cpp)

# sentencepiece_tokenizer1
add_executable(sentencepiece_tokenizer1_test
    tests/unittests/test_sentencepiece_tokenizer1.cpp
)
target_link_libraries(sentencepiece_tokenizer1_test PRIVATE engine_runtime ggml)
target_compile_definitions(sentencepiece_tokenizer1_test PRIVATE
    ENGINE_TEST_ASSET_ROOT="${ENGINE_UNITTEST_ASSET_ROOT}"
)
add_test(
    NAME sentencepiece_tokenizer1_test
    COMMAND sentencepiece_tokenizer1_test
)

# Server selection, configuration and lifecycle contracts
set(AUDIOCPP_SERVER_TEST_GENERATED_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/generated/server_runtime_tests")
file(MAKE_DIRECTORY "${AUDIOCPP_SERVER_TEST_GENERATED_DIR}")
file(WRITE "${AUDIOCPP_SERVER_TEST_GENERATED_DIR}/server_frontend_module_declarations.inc" "")
file(WRITE "${AUDIOCPP_SERVER_TEST_GENERATED_DIR}/server_frontend_module_registrations.inc" "")
# Share the test-only server build, keeping serial and parallel runtimes independent.
get_target_property(server_test_sources audiocpp_server SOURCES)
list(FILTER server_test_sources EXCLUDE REGEX "app/server/(main|model_installer|frontend|runtime|parallel_runtime)\\.cpp$")
list(FILTER server_test_sources EXCLUDE REGEX "audiocpp_server_frontends")
add_library(server_test_common OBJECT ${server_test_sources})
add_library(server_test_frontend OBJECT app/server/frontend.cpp)
add_library(server_test_serial OBJECT app/server/runtime.cpp)
add_library(server_test_parallel OBJECT app/server/parallel_runtime.cpp)
foreach(target IN ITEMS server_test_common server_test_frontend server_test_serial server_test_parallel)
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/app/server
        "${AUDIOCPP_SERVER_TEST_GENERATED_DIR}"
        "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(${target} PRIVATE engine_runtime ggml Threads::Threads)
endforeach()

add_executable(server_model_slots_test tests/unittests/test_server_model_slots.cpp)
target_include_directories(server_model_slots_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/app/server ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(server_model_slots_test PRIVATE Threads::Threads)
add_test(NAME server_model_slots_test COMMAND server_model_slots_test)
set_tests_properties(server_model_slots_test PROPERTIES TIMEOUT 60)
add_executable(server_parallel_lifecycle_test tests/unittests/test_server_parallel_lifecycle.cpp)
add_executable(server_multipart_detail_options_test tests/unittests/test_server_multipart_detail_options.cpp)
add_executable(server_voices_test tests/unittests/test_server_voices.cpp)
add_executable(server_client_disconnect_test tests/unittests/test_server_client_disconnect.cpp)
add_executable(server_runtime_selection_test tests/unittests/test_server_runtime_selection.cpp)
add_executable(server_voice_preset_test tests/unittests/test_server_voice_preset.cpp)
add_executable(server_request_errors_test tests/unittests/test_server_request_errors.cpp)
foreach(target IN ITEMS server_parallel_lifecycle_test server_multipart_detail_options_test
        server_voices_test server_runtime_selection_test server_voice_preset_test server_request_errors_test
        server_client_disconnect_test)
    add_test(NAME ${target} COMMAND ${target})
endforeach()
set_tests_properties(server_parallel_lifecycle_test PROPERTIES TIMEOUT 90)
set_tests_properties(server_multipart_detail_options_test server_voices_test server_runtime_selection_test
    server_client_disconnect_test
    PROPERTIES TIMEOUT 60)

add_engine_test(server_pcm16_encode_test tests/unittests/test_server_pcm16_encode.cpp)
add_engine_test(server_detail_stream_test tests/unittests/test_server_detail_stream.cpp)
add_engine_test(server_cors_test tests/unittests/test_server_cors.cpp)
foreach(target IN ITEMS server_pcm16_encode_test server_detail_stream_test server_cors_test
        server_parallel_lifecycle_test server_multipart_detail_options_test server_voices_test
        server_runtime_selection_test server_voice_preset_test server_request_errors_test
        server_client_disconnect_test)
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/app/server
        "${AUDIOCPP_SERVER_TEST_GENERATED_DIR}"
        "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(${target} PRIVATE server_test_common server_test_frontend engine_runtime ggml Threads::Threads)
    if (WIN32)
        target_link_libraries(${target} PRIVATE ws2_32)
    endif()
endforeach()
foreach(target IN ITEMS server_pcm16_encode_test server_detail_stream_test server_cors_test
        server_runtime_selection_test server_voice_preset_test server_request_errors_test
        server_multipart_detail_options_test server_voices_test server_client_disconnect_test)
    target_link_libraries(${target} PRIVATE server_test_serial)
endforeach()
foreach(target IN ITEMS server_parallel_lifecycle_test server_multipart_detail_options_test server_voices_test)
    target_link_libraries(${target} PRIVATE server_test_parallel)
endforeach()

# The OpenMP probe needs its own frontend registration and OpenMP-enabled runtime.
set(AUDIOCPP_SERVER_OMP_TEST_GENERATED_DIR
    "${CMAKE_CURRENT_BINARY_DIR}/generated/server_omp_threads_test")
file(MAKE_DIRECTORY "${AUDIOCPP_SERVER_OMP_TEST_GENERATED_DIR}")
file(WRITE "${AUDIOCPP_SERVER_OMP_TEST_GENERATED_DIR}/server_frontend_module_declarations.inc"
    "std::unique_ptr<ServerFrontendModule> make_omp_threads_probe_frontend();\n")
file(WRITE "${AUDIOCPP_SERVER_OMP_TEST_GENERATED_DIR}/server_frontend_module_registrations.inc"
    "registry.add(&make_omp_threads_probe_frontend);\n")
add_engine_test(server_omp_threads_test tests/unittests/test_server_omp_threads.cpp)
target_sources(server_omp_threads_test PRIVATE app/server/frontend.cpp app/server/runtime.cpp)
target_link_libraries(server_omp_threads_test PRIVATE server_test_common)
target_include_directories(server_omp_threads_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/app/server
    "${AUDIOCPP_SERVER_OMP_TEST_GENERATED_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(server_omp_threads_test PRIVATE Threads::Threads)
if (WIN32)
    target_link_libraries(server_omp_threads_test PRIVATE ws2_32)
endif()
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(server_omp_threads_test PRIVATE OpenMP::OpenMP_CXX)
endif()
add_executable(server_speech_option_exceptions_test
    tests/unittests/test_server_speech_option_exceptions.cpp)
target_include_directories(server_speech_option_exceptions_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/app/server)
add_test(NAME server_speech_option_exceptions_test COMMAND server_speech_option_exceptions_test)
add_executable(session_pool_test tests/unittests/test_session_pool.cpp)
target_include_directories(session_pool_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/app/server)
target_link_libraries(session_pool_test PRIVATE engine_runtime ggml-base Threads::Threads)
add_test(NAME session_pool_test COMMAND session_pool_test)
set_tests_properties(session_pool_test PROPERTIES TIMEOUT 60)

# shared_weight_cache
add_engine_test(shared_weight_cache_test tests/unittests/test_shared_weight_cache.cpp)

# snake_beta
add_engine_test(snake_beta_test tests/unittests/test_snake_beta.cpp --log)

# streaming_audio
add_engine_test(streaming_audio_test tests/unittests/test_streaming_audio.cpp)

# streaming_linear_resampler
add_engine_test(streaming_linear_resampler_test tests/unittests/test_streaming_linear_resampler.cpp)

# subtitle_formatter
add_engine_test(subtitle_formatter_test tests/unittests/test_subtitle_formatter.cpp)

add_engine_test(text_codepoints_test tests/unittests/test_text_codepoints.cpp --log)
audiocpp_use_utf8_codepage(text_codepoints_test)

# text_chunking
add_engine_test(text_chunking_test tests/unittests/test_text_chunking.cpp)

# text_normalization
add_engine_test(text_normalization_test tests/unittests/test_text_normalization.cpp)
add_engine_test(text_normalization_frontend_test tests/unittests/test_text_normalization_frontend.cpp --log)
add_engine_test(language_normalizer_test tests/unittests/test_language_normalizer.cpp)
add_engine_test(text_language_test tests/unittests/test_text_language.cpp --log)
if (confucius4_r2t2 IN_LIST AUDIOCPP_LINKED_MODELS AND kitten_tts IN_LIST AUDIOCPP_LINKED_MODELS AND mms_forced_aligner IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(model_language_mapping_test tests/unittests/test_model_language_mapping.cpp --log)
    foreach(family IN ITEMS ming3_tts ming3_audio owsm owsm_ctc magpie_tts xtts_v2)
        if (family IN_LIST AUDIOCPP_LINKED_MODELS)
            string(TOUPPER "${family}" family_define)
            target_compile_definitions(model_language_mapping_test PRIVATE "TEST_${family_define}")
        endif()
    endforeach()
endif()
audiocpp_use_utf8_codepage(text_language_test)
add_engine_test(text_preparation_test tests/unittests/test_text_preparation.cpp --log)
audiocpp_use_utf8_codepage(text_preparation_test)

# torch_bin_storage_offset
add_engine_test(torch_bin_storage_offset_test tests/unittests/test_torch_bin_storage_offset.cpp)

# Shared T5 encoder execution and resource lifecycle (synthetic weights only).
add_engine_test(t5_encoder_runtime_test tests/unittests/test_t5_encoder_runtime.cpp
    --log ${CMAKE_CURRENT_BINARY_DIR}/t5_encoder_runtime_test.log)

# torch_random
add_engine_test(torch_random_test tests/unittests/test_torch_random.cpp)

# torch_cpu_random
add_engine_test(torch_cpu_random_test tests/unittests/test_torch_cpu_random.cpp)

# fp8_e4m3
add_engine_test(fp8_e4m3_test tests/unittests/test_fp8_e4m3.cpp)
target_include_directories(fp8_e4m3_test PRIVATE external/ggml/src)

# tq2_1
add_engine_test(tq2_1_test tests/unittests/test_tq2_1.cpp)
target_include_directories(tq2_1_test PRIVATE external/ggml/src)

# transformer_kv_ring
add_engine_test(transformer_kv_ring_test tests/unittests/test_transformer_kv_ring.cpp)

# transpose_module
add_engine_test(transpose_module_test tests/unittests/test_transpose_module.cpp)

# unicode_normalization
add_engine_test(unicode_normalization_test tests/unittests/test_unicode_normalization.cpp)

# vad_loader
add_engine_test(vad_loader_test tests/unittests/test_vad_loader.cpp)
target_compile_definitions(vad_loader_test PRIVATE ENGINE_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")

# video_processing
add_engine_test(video_processing_test tests/unittests/test_video_processing.cpp --log)
if (ENGINE_ENABLE_OPENMP)
    target_link_libraries(video_processing_test PRIVATE OpenMP::OpenMP_CXX)
endif()

# vulkan_shared_weight_cache
if (ENGINE_ENABLE_VULKAN)
    add_engine_test(vulkan_shared_weight_cache_test tests/unittests/test_vulkan_shared_weight_cache.cpp)
    set_tests_properties(vulkan_shared_weight_cache_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# wav_reader
add_engine_test(wav_reader_test tests/unittests/test_wav_reader.cpp)

# wav_reader_chunk_bounds
add_engine_test(wav_reader_chunk_bounds_test tests/unittests/test_wav_reader_chunk_bounds.cpp)

# wav_writer_formats
add_engine_test(wav_writer_formats_test tests/unittests/test_wav_writer_formats.cpp)

# weight_adapter
add_engine_test(weight_adapter_test tests/unittests/test_weight_adapter.cpp --log)

# weight_adapter_source
add_engine_test(weight_adapter_source_test tests/unittests/test_weight_adapter_source.cpp --log)

# zipformer_modules
add_engine_test(zipformer_modules_test tests/unittests/test_zipformer_modules.cpp)

# zonos3_small: chat-format rows, generation programs, tag normalization and host sampling
if (zonos3 IN_LIST AUDIOCPP_LINKED_MODELS)
    add_engine_test(zonos3_small_prompt_test tests/zonos3_small/prompt_test.cpp
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/zonos3_small/prompt_cases.json")
endif()

# conv1d_direct: the direct Conv1d / ConvTranspose1d custom op against the ggml im2col path
add_engine_test(conv1d_direct_test tests/unittests/test_conv1d_direct.cpp)

# hift_vocoder: the vocoder's conv1d_direct path against its ggml_conv_1d graphs (generated weights)
add_engine_test(hift_vocoder_direct_test tests/unittests/test_hift_vocoder_direct.cpp)

# Stateless Korean Unicode decomposition and academic transliteration
add_engine_test(korean_hangul_test tests/unittests/test_korean_hangul.cpp --log)
target_include_directories(korean_hangul_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external/utf8proc)
target_compile_definitions(korean_hangul_test PRIVATE UTF8PROC_STATIC)
if(MSVC)
    target_compile_options(korean_hangul_test PRIVATE /utf-8)
endif()
