#pragma once
#include <ggml-backend.h>
#include <functional>
#include <memory>
#include <vector>

namespace engine::models::fish_audio::detail {

// One sampler per FastGraph. Graphs and tensors are borrowed until reset.
class FastFrameSampler {
public:
    struct Bindings {
        ggml_backend_t backend;
        ggml_cgraph * initial;
        ggml_cgraph * step;
        ggml_tensor * input;
        ggml_tensor * position;
        ggml_tensor * mask;
        ggml_tensor * logits;
        ggml_tensor * pair_input;
        ggml_tensor * pair_logits;
    };
    FastFrameSampler();
    ~FastFrameSampler();
    static bool supports(int top_k, float temperature, float top_p);
    bool prepare(Bindings bindings, int vocab, int dim, int steps,
                 const std::function<void(int, float *)> & copy_row);
    // The final step completes all queued work and writes this frame's codes.
    void sample(int step, const std::vector<float> & hidden, int semantic,
                int top_k, float temperature, float top_p, double uniform, int32_t * output);
    void reset() noexcept;
private:
    struct State;
    std::unique_ptr<State> state_;
    bool attempted_ = false;
};

} // namespace engine::models::fish_audio::detail
