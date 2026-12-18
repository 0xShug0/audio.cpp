#include "engine/community_models/chotu_tts/vocoder.h"
#include "engine/framework/audio/fft.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "looped_transformer.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace engine::community_models::chotu_tts {
namespace {
constexpr int hop = 300;
constexpr float tau = 6.2831854820251465F;
void finite(const std::vector<float> & v) {
    if (!std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("Chotu vocoder received nonfinite tensor data");
}
float sigmoid(float x) { return 1.0F / (1.0F + std::exp(-x)); }
float wrap_phase(float x) { return x - std::floor(x / tau) * tau; }
}
class Vocoder::Impl {
public:
    Impl(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces)
        : weights_(execution.backend(), execution.backend_type(), "chotu.vocoder.weights", 128 * 1024),
          graph_(execution, {"chotu.vocoder", 2 * 1024 * 1024, 4096}), fft_(audio::get_real_fft_plan(512)) {
        retain_traces_ = retain_traces;
        stem_ = detail::load_linear(weights_, source, "voc.stem.0", 440, 120);
        film0_ = detail::load_linear(weights_, source, "voc.voc_film.0", 128, 16);
        film2_ = detail::load_linear(weights_, source, "voc.voc_film.2", 16, 960);
        head0_ = detail::load_linear(weights_, source, "voc.head0", 120, 48);
        head2_ = detail::load_linear(weights_, source, "voc.head2", 48, 771);
        tilt_ = detail::load_linear(weights_, source, "voc.tilt_head", 120, 1);
        creak_ = detail::load_linear(weights_, source, "voc.creak_head", 48, 1);
        for (int i = 0; i < 6; ++i) {
            const auto prefix = i == 0 ? "voc.stem.1" : i == 5 ? "voc.out_norm" : "voc.blocks." + std::to_string(i - 1) + ".norm";
            const std::vector<int64_t> shape = i == 0 || i == 5 ? std::vector<int64_t>{1,1,120} : std::vector<int64_t>{1,120,1};
            nw_[i] = weights_.load_f32_tensor(source, prefix + ".weight", shape).tensor;
            nb_[i] = weights_.load_f32_tensor(source, prefix + ".bias", shape).tensor;
        }
        for (int i = 0; i < 4; ++i) {
            const auto prefix = "voc.blocks." + std::to_string(i);
            dw_[i] = {weights_.load_f32_tensor(source, prefix + ".dwconv.weight", {120,1,7}),
                      weights_.load_f32_tensor(source, prefix + ".dwconv.bias", {120})};
            pw1_[i] = detail::load_linear(weights_, source, prefix + ".pw1", 120, 240);
            pw2_[i] = detail::load_linear(weights_, source, prefix + ".pw2", 240, 120);
        }
        // Bias-free spectral projections use the checkpoint's [input,output] layout.
        phi_ = weights_.load_f32_tensor(source, "voc.phi_fused", {48,514}).tensor;
        bap_ = weights_.load_f32_tensor(source, "voc.bap_mat", {5,257}).tensor;
        lf0_mean_ = source.require_f32("pred.lf0_mean", {})[0];
        lf0_std_ = source.require_f32("pred.lf0_std", {})[0];
        mcep_mean_ = source.require_f32("pred.mcep_mean", {48});
        mcep_std_ = source.require_f32("pred.mcep_std", {48});
        phase_scale_ = source.require_f32("voc.min_phase_scale", {})[0];
        window_ = source.require_f32("onnx::Mul_3979", {1,1,512});
        noise_re_ = source.require_f32("voc.noise_re", {64,257});
        noise_im_ = source.require_f32("voc.noise_im", {64,257});
        creak_re_ = source.require_f32("voc.creak_re", {32,257});
        creak_im_ = source.require_f32("voc.creak_im", {32,257});
        weights_.upload();
    }
    void reset() { graph_.reset(); length_ = 0; trace_.clear(); }
    size_t graph_builds() const { return builds_; }
    void build(int64_t length) {
        reset();
        auto context = graph_.build_context();
        auto * g = context.ggml;
        auto input = [&](int64_t width, int64_t rows = 1) {
            auto * t = ggml_new_tensor_2d(g, GGML_TYPE_F32, width, rows);
            ggml_set_input(t); return t;
        };
        taps_ = input(440, length); voice_ = input(128);
        mcep_ = input(48, length); aperiodicity_ = input(5, length);
        auto norm = [&](ggml_tensor * x, int i) {
            return modules::LayerNormModule({120, 1e-5F}).build(context,
                detail::wrap(x,{1,length,120}),
                {detail::wrap(ggml_reshape_1d(g,nw_[i],120),{120}),
                 detail::wrap(ggml_reshape_1d(g,nb_[i],120),{120})}).tensor;
        };
        auto * film = ggml_cont(g, detail::project(context,
            ggml_silu(g, detail::project(context, voice_, film0_, 128,16,1)), film2_,16,960,1));
        trace_["film"] = film;
        auto * x = norm(detail::project(context, taps_, stem_,440,120,length),0);
        trace_["stem"] = x;
        for (int i = 0; i < 4; ++i) {
            const int history = 6 * (1 << i);
            old_[i] = input(120, history);
            auto * combined = ggml_concat(g, old_[i], x, 1);
            trace_["history" + std::to_string(i)] = ggml_cont(g, ggml_view_2d(g, combined,120,history,
                combined->nb[1], length * combined->nb[1]));
            auto * bct = ggml_cont(g, ggml_transpose(g, combined));
            auto dw = modules::DepthwiseConv1dModule({120,7,1,0,1 << i,true}).build(context,
                detail::wrap(bct,{1,120,length + history}), dw_[i]);
            auto * y = ggml_cont(g, ggml_transpose(g, dw.tensor));
            trace_["dw" + std::to_string(i)] = y;
            y = norm(y,i + 1);
            auto * scale = ggml_view_1d(g, film,120,i * 240 * sizeof(float));
            auto * bias = ggml_view_1d(g, film,120,(i * 240 + 120) * sizeof(float));
            y = modules::AdaptiveLayerNormModule({120,1e-5F,modules::AdaptiveLayerNormMode::Affine})
                .build(context,detail::wrap(y,{1,length,120}),
                    modules::AdaptiveLayerNormParameters{detail::wrap(bias,{1,1,120}),
                        detail::wrap(scale,{1,1,120})}).tensor;
            modules::FeedForwardConfig config;
            config.hidden_size = 120; config.intermediate_size = 240;
            config.activation = modules::FeedForwardActivation::Silu;
            config.projection_precision = GGML_PREC_F32;
            auto ffn = modules::FeedForwardModule(config).build(context,detail::wrap(y,{1,length,120}),
                {pw1_[i].weight,pw1_[i].bias,pw2_[i].weight,pw2_[i].bias});
            x = ggml_add(g,x,ffn.tensor);
            trace_["block" + std::to_string(i)] = x;
        }
        x = norm(x,5);
        trace_["normalized"] = x;
        trace_["tilt"] = detail::project(context,x,tilt_,120,1,length);
        auto * hidden = ggml_gelu_erf(g, detail::project(context,x,head0_,120,48,length));
        trace_["head_hidden"] = hidden;
        trace_["head"] = detail::project(context,hidden,head2_,48,771,length);
        trace_["creak"] = detail::project(context,hidden,creak_,48,1,length);
        trace_["spectral"] = ggml_mul_mat(g,ggml_cont(g,ggml_transpose(g,phi_)),mcep_);
        trace_["bap"] = ggml_mul_mat(g,ggml_cont(g,ggml_transpose(g,bap_)),aperiodicity_);
        if (!retain_traces_) {
            for (auto it = trace_.begin(); it != trace_.end();) {
                const auto & name = it->first;
                if (name != "head" && name != "tilt" && name != "creak" && name != "spectral" && name != "bap" && name.rfind("history",0) != 0)
                    it = trace_.erase(it);
                else ++it;
            }
        }
        for (const auto & t : trace_) {
            ggml_set_output(t.second); ggml_build_forward_expand(graph_.graph(),t.second);
        }
        graph_.allocate(); length_ = length; ++builds_;
    }
    VocoderResult run(const VocoderInput & in) {
        if (in.features.empty() || in.features.size() % 88 || in.features.size() > 2048 * 88 ||
            in.commit <= 0 || in.commit > static_cast<int64_t>(in.features.size() / 88) || in.voice.size() != 224 ||
            in.state.stem.size() != 264 || in.state.conv.size() != 10800 || in.state.tail.size() != 212 ||
            !std::isfinite(in.state.phase) || in.state.phase < 0 || in.state.phase >= tau ||
            in.state.noise_position < 0 || in.state.noise_position > 10000000)
            throw std::invalid_argument("invalid Chotu vocoder shape, commit or state");
        finite(in.features); finite(in.voice); finite(in.state.stem); finite(in.state.conv); finite(in.state.tail);
        const auto n = in.commit, frames = static_cast<int64_t>(in.features.size() / 88);
        if (length_ != n) build(n);
        VocoderResult out;
        auto & features = out.tensors["features"];
        features.resize(n * 88);
        std::vector<float> joined((n + 4) * 88,0), mcep(n * 48), bap(n * 5), lf0(n);
        for (int c = 0; c < 88; ++c) for (int t = 0; t < 3; ++t) joined[t * 88 + c] = in.state.stem[c * 3 + t];
        // Exactly one lookahead frame is consumed; at EOS it is a zero feature vector.
        for (int64_t t = 0; t < std::min(frames,n + 1); ++t) {
            const auto * raw = in.features.data() + t * 88;
            auto * f = joined.data() + (t + 3) * 88;
            const auto pitch = std::clamp(raw[0] * lf0_std_ + lf0_mean_,3.85F,6.2F);
            f[0] = (pitch - 5.2F) * 2.5F; f[1] = sigmoid(raw[1]);
            for (int j = 0; j < 48; ++j) f[2 + j] = (raw[2 + j] * mcep_std_[j] + mcep_mean_[j]) * .25F;
            for (int j = 50; j < 55; ++j) f[j] = sigmoid(raw[j]) * .97F + .03F;
            std::copy_n(raw + 55,33,f + 55);
            if (t < n) {
                lf0[t] = pitch;
                for (int j = 0; j < 48; ++j) mcep[t * 48 + j] = raw[2 + j] * mcep_std_[j] + mcep_mean_[j];
                std::copy_n(f + 50,5,bap.data() + t * 5);
                std::copy_n(f,88,features.data() + t * 88);
            }
        }
        std::vector<float> taps(n * 440);
        for (int64_t t = 0; t < n; ++t) std::copy_n(joined.data() + t * 88,440,taps.data() + t * 440);
        for (int c = 0; c < 88; ++c) for (int t = 0; t < 3; ++t) out.state.stem[c * 3 + t] = joined[(n + t) * 88 + c];
        const auto upload = [](ggml_tensor * t, const float * values) { ggml_backend_tensor_set(t,values,0,ggml_nbytes(t)); };
        upload(taps_,taps.data()); upload(voice_,in.voice.data() + 96);
        upload(mcep_,mcep.data()); upload(aperiodicity_,bap.data());
        int offset = 0;
        for (int i = 0; i < 4; ++i) {
            const int h = 6 * (1 << i);
            std::vector<float> history(h * 120);
            for (int t = 0; t < h; ++t) for (int c = 0; c < 120; ++c) history[t * 120 + c] = in.state.conv[c * 90 + offset + t];
            upload(old_[i],history.data()); offset += h;
        }
        graph_.compute();
        for (const auto & t : trace_) {
            auto & values = out.tensors[t.first]; values.resize(ggml_nelements(t.second));
            ggml_backend_tensor_get(t.second,values.data(),0,ggml_nbytes(t.second)); finite(values);
        }
        offset = 0;
        for (int i = 0; i < 4; ++i) {
            const int h = 6 * (1 << i); const auto & history = out.tensors.at("history" + std::to_string(i));
            for (int t = 0; t < h; ++t) for (int c = 0; c < 120; ++c) out.state.conv[c * 90 + offset + t] = history[t * 120 + c];
            offset += h;
        }
        synthesize(in,lf0,mcep,out);
        if (!retain_traces_) out.tensors.clear();
        return out;
    }
    void synthesize(const VocoderInput & in, const std::vector<float> & lf0,
                    const std::vector<float> & mcep, VocoderResult & out) {
        const auto n = in.commit;
        out.tensors["lf0"] = lf0;
        out.tensors["mcep"] = mcep;
        const auto stored = retain_traces_ ? n : 1;
        auto & excitation = out.tensors["excitation"]; excitation.resize(stored * 512);
        auto & spectrum_re = out.tensors["spectrum_re"]; spectrum_re.resize(stored * 257);
        auto & spectrum_im = out.tensors["spectrum_im"]; spectrum_im.resize(stored * 257);
        auto & windowed = out.tensors["windowed"]; windowed.resize(stored * 512);
        auto & phases = out.tensors["phase"]; phases.resize(stored);
        out.audio.resize(n * hop);
        out.state.tail = in.state.tail;
        float accumulated = 0;
        for (int64_t t = 0; t < n; ++t) {
            const auto row = retain_traces_ ? t : 0;
            const float phase = wrap_phase(in.state.phase + accumulated); phases[row] = phase;
            const float f0 = std::exp(lf0[t]), omega = f0 * 0.0002617993741296232F;
            accumulated += wrap_phase(omega * 300.0F);
            const float tilt = sigmoid(out.tensors.at("tilt")[t] + 1.5F) * .435F + .55F;
            const float tilt2 = tilt * tilt, harmonics = std::max(std::floor((1.0F / f0) * 10800.0F),1.0F);
            const float power = std::pow(tilt,harmonics);
            const float rms = std::sqrt((tilt2 * .5F * (1 - power * power)) / (1 - tilt2) + 1e-8F);
            const float voiced = out.tensors.at("features")[t * 88 + 1];
            auto * e = excitation.data() + row * 512;
            for (int j = 0; j < 512; ++j) {
                const float angle = phase + omega * static_cast<float>(j), cosine = std::cos(angle);
                const float numerator = ((tilt * cosine - tilt2) - (power * tilt) * std::cos((harmonics + 1) * angle))
                    + (power * tilt2) * std::cos(harmonics * angle);
                e[j] = (numerator / ((1 - (tilt * 2) * cosine) + tilt2)) / rms * (voiced * window_[j]);
            }
            std::array<std::complex<float>,257> spectrum;
            fft_->forward({512},{sizeof(float)},{sizeof(std::complex<float>)},0,e,spectrum.data(),1,1);
            const auto ni = ((in.state.noise_position + t) * 7) % 64;
            const auto ci = ((in.state.noise_position + t) * 7) % 32;
            const float creak = (sigmoid(out.tensors.at("creak")[t]) * .15F) * voiced;
            const float gate = sigmoid((mcep[t * 48] + 9) * 1.5F);
            for (int j = 0; j < 257; ++j) {
                const float envelope = std::exp(std::clamp(out.tensors.at("spectral")[t * 514 + j],-12.0F,6.0F)) * gate;
                const float angle = out.tensors.at("spectral")[t * 514 + 257 + j] * phase_scale_;
                const auto * head = out.tensors.at("head").data() + t * 771;
                const float re = envelope * (head[j] + 1), im = envelope * head[j + 257];
                const float filter_re = re * std::cos(angle) - im * std::sin(angle);
                const float filter_im = re * std::sin(angle) + im * std::cos(angle);
                const float noise = (envelope * (1 - voiced * (1 - std::clamp(out.tensors.at("bap")[t * 257 + j],.03F,1.0F))))
                    * std::exp(std::clamp(head[j + 514],-4.0F,3.0F));
                const float er = spectrum[j].real() + creak * creak_re_[ci * 257 + j];
                const float ei = spectrum[j].imag() + creak * creak_im_[ci * 257 + j];
                const float sr = (er * filter_re - ei * filter_im) + noise_re_[ni * 257 + j] * noise;
                const float si = (er * filter_im + ei * filter_re) + noise_im_[ni * 257 + j] * noise;
                spectrum[j] = {sr,si}; spectrum_re[row * 257 + j] = sr; spectrum_im[row * 257 + j] = si;
            }
            auto * w = windowed.data() + row * 512;
            fft_->inverse({512},{sizeof(std::complex<float>)},{sizeof(float)},0,spectrum.data(),w,1.0F / 512,1);
            for (int j = 0; j < 512; ++j) w[j] *= window_[j];
            for (int j = 0; j < hop; ++j) {
                const float sample = j < 212 ? w[j] + out.state.tail[j] : w[j];
                out.audio[t * hop + j] = std::clamp(sample,-.99F,.99F);
            }
            std::copy_n(w + hop,212,out.state.tail.data());
        }
        out.state.phase = wrap_phase(in.state.phase + accumulated);
        out.state.noise_position = in.state.noise_position + n;
        out.tensors["audio"] = out.audio;
        out.tensors["new_stem"] = out.state.stem; out.tensors["new_conv"] = out.state.conv;
        out.tensors["new_tail"] = out.state.tail; out.tensors["new_phase"] = {out.state.phase};
        for (const auto & t : out.tensors) finite(t.second);
    }
private:
    core::BackendWeightStore weights_;
    core::PreparedGraph graph_;
    std::shared_ptr<audio::RealFFTPlan> fft_;
    modules::LinearWeights stem_,film0_,film2_,head0_,head2_,tilt_,creak_;
    std::array<modules::LinearWeights,4> pw1_,pw2_;
    std::array<modules::DepthwiseConv1dWeights,4> dw_;
    std::array<ggml_tensor *,6> nw_{},nb_{};
    std::array<ggml_tensor *,4> old_{};
    ggml_tensor * taps_ = nullptr, * voice_ = nullptr, * mcep_ = nullptr, * aperiodicity_ = nullptr;
    ggml_tensor * phi_ = nullptr, * bap_ = nullptr;
    float lf0_mean_,lf0_std_,phase_scale_;
    std::vector<float> mcep_mean_,mcep_std_,window_,noise_re_,noise_im_,creak_re_,creak_im_;
    std::map<std::string,ggml_tensor *> trace_;
    int64_t length_ = 0;
    size_t builds_ = 0;
    bool retain_traces_ = true;
};
Vocoder::Vocoder(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces)
    : impl_(std::make_unique<Impl>(source,execution,retain_traces)) {}
Vocoder::~Vocoder() = default;
VocoderResult Vocoder::run(const VocoderInput & in) { return impl_->run(in); }
void Vocoder::reset() { impl_->reset(); }
size_t Vocoder::graph_builds() const { return impl_->graph_builds(); }
} // namespace engine::community_models::chotu_tts
