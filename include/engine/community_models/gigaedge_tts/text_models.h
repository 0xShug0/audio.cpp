#pragma once

#include "engine/community_models/gigaedge_tts/assets.h"
#include "engine/community_models/gigaedge_tts/sdk/shim.h"
#include "engine/framework/core/backend.h"

#include <memory>
#include <string>
#include <vector>

namespace engine::models::gigaedge_tts {

// The neural models of the text stage on ggml, behind the model interface the stage calls: the stress of unknown
// words (stress.onnx of the package, RUAccent) and the homograph models (homographs.onnx, Silero Stress;
// homographs2.onnx, RUAccent). Only the models whose weights the GGUF carries are served.
class GigaEdgeTextModels {
public:
    GigaEdgeTextModels(std::shared_ptr<const GigaEdgeTtsAssets> assets, core::BackendConfig backend);
    ~GigaEdgeTextModels();

    std::vector<std::string> files() const; // package file names, e.g. "stress.onnx"
    sdk::InterpreterPtr make(const std::string & file) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace engine::models::gigaedge_tts
