#pragma once
#include "engine/models/dbs/assets.h"
#include "engine/framework/core/execution_context.h"
#include <memory>
namespace engine::models::dbs {
class Runtime {
public:
    Runtime(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution, bool cudnn_lstm);
    ~Runtime();
    std::vector<float> separate(const std::vector<float> & mono);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
