#pragma once

#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/recurrent_modules.h"

namespace engine::models::dbs {
enum class LstmAlgorithm { Standard, SmallHidden };
// Optional library execution of the exact FP32 bidirectional LSTM region.
// Graph allocation and its surrounding operators remain PreparedGraph-owned.
void bind_cudnn_lstm(core::PreparedGraph & owner, core::GraphRegion region,
    core::TensorValue input, modules::BidirectionalLSTMOutputs output,
    modules::BidirectionalLSTMWeights weights, LstmAlgorithm algorithm);
}
