#include "engine/framework/debug/trace.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct CapturedLog {
    engine::debug::LogLevel level;
    std::string text;
};

void capture_callback(engine::debug::LogLevel level, const char * text, void * user_data) {
    auto * logs = static_cast<std::vector<CapturedLog> *>(user_data);
    logs->push_back({level, text != nullptr ? std::string(text) : std::string()});
}

}  // namespace

int main() {
    try {
        std::vector<CapturedLog> logs;

        // With logging disabled and no callback, emitting is a no-op.
        engine::debug::reset_logging();
        require(!engine::debug::log_enabled(), "logging should be disabled after reset_logging()");
        engine::debug::log_asr_chunk_progress("cohere_asr2", 0, 2, 0, 160000, 320000, 16000);
        require(logs.empty(), "no logs should be emitted while logging is disabled");

        // With callback registered, log_enabled() is true and exact markers are emitted.
        engine::debug::set_log_callback(&capture_callback, &logs);
        require(engine::debug::log_enabled(), "logging should be enabled with callback");

        engine::debug::log_asr_chunk_progress("cohere_asr2", 0, 3, 0, 480000, 1440000, 16000);
        engine::debug::log_asr_chunk_progress("granite5asr", 2, 3, 960000, 1440000, 1440000, 48000);

        engine::debug::reset_logging();

        require(logs.size() == 2, "expected two captured chunk progress lines");
        require(logs[0].level == engine::debug::LogLevel::Info, "cohere_asr2 marker should be Info");
        require(
            logs[0].text ==
                "[info][cohere_asr2] cohere_asr2.words_chunk index=0 count=3 source_start=0 source_end=480000 source_samples=1440000 source_sample_rate=16000\n",
            "unexpected cohere_asr2 marker: " + logs[0].text);
        require(logs[1].level == engine::debug::LogLevel::Info, "granite5asr marker should be Info");
        require(
            logs[1].text ==
                "[info][granite5asr] granite5asr.words_chunk index=2 count=3 source_start=960000 source_end=1440000 source_samples=1440000 source_sample_rate=48000\n",
            "unexpected granite5asr marker: " + logs[1].text);

        std::cout << "asr_chunk_progress_log_test passed\n";
        return 0;
    } catch (const std::exception & ex) {
        engine::debug::reset_logging();
        std::cerr << "asr_chunk_progress_log_test failed: " << ex.what() << "\n";
        return 1;
    }
}
