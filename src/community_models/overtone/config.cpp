#include "engine/community_models/overtone/config.h"

#include <stdexcept>

namespace engine::models::overtone {
namespace json = engine::io::json;

Config parse_config(const std::string & text) {
    const auto root = json::parse(text);
    const auto arch = json::optional_string(root, "arch", "base");
    Config config;
    if (arch == "base") {
        config.arch = Config::Arch::Base;
        config.c1 = json::optional_i64(root, "c1", config.c1);
        config.c2 = json::optional_i64(root, "c2", config.c2);
        config.dim = json::optional_i64(root, "dim", config.dim);
        config.depth = json::optional_i64(root, "depth", config.depth);
        config.num_heads = json::optional_i64(root, "num_heads", config.num_heads);
        config.ffn_dim = json::optional_i64(root, "ffn_dim", config.ffn_dim);
        config.t_emb_dim = json::optional_i64(root, "t_emb_dim", config.t_emb_dim);
        config.in_channels = json::optional_i64(root, "in_channels", config.in_channels);
        config.low_split_256 = json::optional_i64(root, "low_split_256", config.low_split_256);
        config.use_gate = json::optional_bool(root, "use_gate", config.use_gate);
    } else if (arch == "small") {
        config.arch = Config::Arch::Small;
        config.base_ch = json::optional_i64(root, "base_ch", config.base_ch);
        config.dim = json::optional_i64(root, "dim", config.dim);
        config.depth = json::optional_i64(root, "depth", config.depth);
        config.num_heads = json::optional_i64(root, "num_heads", config.num_heads);
        config.ffn_dim = json::optional_i64(root, "ffn_dim", config.ffn_dim);
        config.t_emb_dim = json::optional_i64(root, "t_emb_dim", config.t_emb_dim);
        config.in_channels = json::optional_i64(root, "in_channels", config.in_channels);
        config.use_gate = false;
    } else {
        throw std::runtime_error("Overtone config arch must be \"base\" or \"small\", got " + arch);
    }
    if (config.dim % config.num_heads != 0) {
        throw std::runtime_error("Overtone dim must be divisible by num_heads");
    }
    if (config.arch == Config::Arch::Base &&
        (config.low_split_256 % 2 != 0 || (config.kFoldedBins - config.low_split_256) % 8 != 0)) {
        throw std::runtime_error("Overtone base low_split_256 must be even and its complement a multiple of 8");
    }
    return config;
}

}  // namespace engine::models::overtone