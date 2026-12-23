// ZONOS3-Small parity against goldens written by tests/zonos3_small/make_goldens.py.
//
//   zonos3_small_parity wave     <wave-encoder.gguf> <goldens dir> [--threads N] [--device NAME]
//   zonos3_small_parity refcomp  <refcomp.gguf>  <goldens dir> [--threads N] [--device NAME]
//   zonos3_small_parity backbone <backbone.gguf> <goldens dir> [--threads N] [--case tts|asr] [--disk-experts] ...
//
// Prints PASS and exits 0 when every checked case meets its tolerance; exits 1 otherwise.

#include "parity_backbone.h"
#include "parity_refcomp.h"
#include "parity_wave.h"

#include <cstdio>
#include <exception>
#include <string>

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s wave|refcomp|backbone <gguf> <goldens dir> [options]\n", argv[0]);
        return 2;
    }
    try {
        const std::string command = argv[1];
        if (command == "wave") return zonos3_small_test::run_wave_parity(argc - 2, argv + 2);
        if (command == "refcomp") return zonos3_small_test::run_refcomp_parity(argc - 2, argv + 2);
        if (command == "backbone") return zonos3_small_test::run_backbone_parity(argc - 2, argv + 2);
        std::fprintf(stderr, "unknown command %s\n", command.c_str());
        return 2;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
