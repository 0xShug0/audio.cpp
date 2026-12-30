#include "engine/community_models/pokka_tts/assets.h"
#include "engine/framework/io/json.h"
#include "../unittests/test_assert.h"

#include <functional>
#include <iostream>
#include <map>
#include <string>

namespace {
using namespace engine::community_models::pokka_tts;
namespace json = engine::io::json;
using engine::test::require;
using engine::test::require_eq;

using Fields = std::map<std::string, std::string>;

// Pokka Mini's config.json values, with two ConvNeXt blocks.
Fields vocos_fields() {
    return {{"in_dim", "32"}, {"dim", "640"}, {"num_layers", "2"}, {"mult", "3"}, {"pre_kernel_size", "3"},
            {"kernel_size", "7"}, {"upsample_factor", "8"}, {"hop_length", "240"}, {"n_fft", "960"},
            {"sample_rate", "24000"}, {"log_mag_min", "-12.0"}, {"log_mag_max", "6.0"}, {"pre_right_pad", "1"},
            {"block_right_pads", "[1, 0]"}, {"istft_lookahead_hops", "2"}};
}

Fields arch_fields() {
    return {{"d_model", "640"}, {"num_layers", "12"}, {"num_heads", "10"}, {"num_kv_heads", "2"},
            {"head_dim", "64"}, {"dim_feedforward", "1920"}, {"vocab_rows", "12161"}, {"latent_dim", "32"},
            {"flow_dim", "768"}, {"flow_depth", "6"}};
}

json::Value config(const std::string & name, const Fields & fields) {
    std::string text = "{\"" + name + "\": {";
    for (const auto & [key, value] : fields) text += (text.back() == '{' ? "\"" : ", \"") + key + "\": " + value;
    return json::parse(text + "}}");
}

bool rejected(const std::function<void()> & parse) {
    try {
        parse();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

void expect_vocos(const std::string & key, const std::string & value, bool accepted) {
    auto fields = vocos_fields();
    if (value.empty()) fields.erase(key);
    else fields[key] = value;
    const auto root = config("vocos", fields);
    require(rejected([&] { parse_vocos_config(root); }) != accepted,
            "vocos." + key + "=" + (value.empty() ? "<missing>" : value) + (accepted ? " accepted" : " rejected"));
}

void expect_arch_rejected(const std::string & key, const std::string & value) {
    auto fields = arch_fields();
    fields[key] = value;
    const auto root = config("arch", fields);
    require(rejected([&] { parse_arch_config(root); }), "arch." + key + "=" + value + " rejected");
}

void test_valid_configs() {
    const auto vocos = parse_vocos_config(config("vocos", vocos_fields()));
    require_eq(vocos.n_fft, 960, "n_fft");
    require_eq(vocos.istft_lookahead_hops, 2, "lookahead");
    require_eq(vocos.block_right_pads.size(), size_t{2}, "block pads");
    const auto arch = parse_arch_config(config("arch", arch_fields()));
    require_eq(arch.head_dim, 64, "head_dim");
    require_eq(arch.rope_theta, 10000.0F, "default rope_theta");
}

// Malformed Vocos metadata that would divide by zero, index past the
// overlap-add buffer or misread the head is rejected at load.
void test_malformed_vocos() {
    expect_vocos("hop_length", "0", false);
    expect_vocos("hop_length", "-240", false);
    expect_vocos("hop_length", "", false);
    expect_vocos("n_fft", "0", false);
    expect_vocos("n_fft", "961", false);
    expect_vocos("n_fft", "1000", false);          // not a multiple of hop
    expect_vocos("n_fft", "480", false);           // two hops: no constant envelope
    expect_vocos("istft_lookahead_hops", "-1", false);
    expect_vocos("istft_lookahead_hops", "4", false);  // (4 + 1) * 240 > 960
    expect_vocos("istft_lookahead_hops", "3", true);   // (3 + 1) * 240 == 960
    expect_vocos("istft_lookahead_hops", "0", true);
    expect_vocos("block_right_pads", "[1]", false);
    expect_vocos("block_right_pads", "[7, 0]", false);
    expect_vocos("block_right_pads", "[-1, 0]", false);
    expect_vocos("pre_right_pad", "3", false);
    expect_vocos("kernel_size", "0", false);
    expect_vocos("pre_kernel_size", "0", false);
    expect_vocos("upsample_factor", "0", false);
    expect_vocos("num_layers", "0", false);
    expect_vocos("sample_rate", "0", false);
    expect_vocos("log_mag_min", "6.0", false);
}

void test_malformed_arch() {
    expect_arch_rejected("num_kv_heads", "3");   // 10 heads do not group into 3
    expect_arch_rejected("num_kv_heads", "0");
    expect_arch_rejected("head_dim", "60");      // 10 * 60 != 640
    expect_arch_rejected("num_heads", "0");
    expect_arch_rejected("vocab_rows", "0");
    auto odd = arch_fields();
    odd["d_model"] = "630";
    odd["head_dim"] = "63";
    require(rejected([&] { parse_arch_config(config("arch", odd)); }), "odd head_dim rejected");
}

}  // namespace

int main() {
    try {
        test_valid_configs();
        test_malformed_vocos();
        test_malformed_arch();
        std::cout << "pokka_tts config validation: passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
