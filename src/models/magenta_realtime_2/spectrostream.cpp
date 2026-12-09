#include "engine/models/magenta_realtime_2/spectrostream.h"
#include "engine/framework/codecs/spectrostream_codec_runtime.h"

namespace engine::models::magenta_realtime_2 {
class SpectroStreamRuntime::Impl {
public:
    Impl(core::ExecutionContext & execution, std::shared_ptr<const MagentaAssets> assets)
        : codec(execution, assets->weights) {}
    codecs::SpectroStreamCodecRuntime codec;
};
SpectroStreamRuntime::SpectroStreamRuntime(core::ExecutionContext & execution,
                                         std::shared_ptr<const MagentaAssets> assets)
    : impl_(std::make_unique<Impl>(execution, std::move(assets))) {}
SpectroStreamRuntime::~SpectroStreamRuntime() = default;
void SpectroStreamRuntime::reset() { impl_->codec.reset(); }
std::vector<float> SpectroStreamRuntime::decode(const std::vector<std::array<int32_t, 12>> & codes) {
    return impl_->codec.decode(codes);
}
}  // namespace engine::models::magenta_realtime_2
