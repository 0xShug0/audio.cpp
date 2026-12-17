#pragma once
#include "engine/framework/assets/resource_bundle.h"
#include <map>

namespace engine::community_models::chotu_tts {
struct ModelAssets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> weights;
    std::map<char32_t,int32_t> vocabulary;
    std::map<std::string,std::vector<float>> voices;
};
std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path);
std::vector<int32_t> phoneme_ids(const std::string & phonemes, const ModelAssets & assets);
std::string phonemize(const std::string & text, bool british);
}
