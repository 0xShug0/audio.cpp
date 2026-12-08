#include "engine/models/dbs/lstm_cudnn.h"
#include "engine/framework/debug/profiler.h"
#include <ggml-cuda.h>
#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::models::dbs {
namespace {
void check(cudnnStatus_t status) {
    if (status != CUDNN_STATUS_SUCCESS) throw std::runtime_error(std::string("DBS cuDNN LSTM: ") + cudnnGetErrorString(status));
}
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("DBS CUDA LSTM: ") + cudaGetErrorString(status));
}
template<typename T, auto Create, auto Destroy> struct Descriptor {
    T value = nullptr;
    Descriptor() { check(Create(&value)); }
    ~Descriptor() { if (value) Destroy(value); }
    Descriptor(const Descriptor &) = delete;
    Descriptor & operator=(const Descriptor &) = delete;
};
using Handle = Descriptor<cudnnHandle_t, cudnnCreate, cudnnDestroy>;
using Rnn = Descriptor<cudnnRNNDescriptor_t, cudnnCreateRNNDescriptor, cudnnDestroyRNNDescriptor>;
using Data = Descriptor<cudnnRNNDataDescriptor_t, cudnnCreateRNNDataDescriptor, cudnnDestroyRNNDataDescriptor>;
using Tensor = Descriptor<cudnnTensorDescriptor_t, cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor>;
using Dropout = Descriptor<cudnnDropoutDescriptor_t, cudnnCreateDropoutDescriptor, cudnnDestroyDropoutDescriptor>;
struct DeviceBuffer {
    void * data = nullptr;
    size_t bytes = 0;
    ~DeviceBuffer() { if (data) cudaFree(data); }
    void reserve(size_t size) {
        if (size <= bytes) return;
        void * next = nullptr;
        check(cudaMalloc(&next, size));
        if (data) {
            const auto status = cudaFree(data);
            if (status != cudaSuccess) { cudaFree(next); check(status); }
        }
        data = next;
        bytes = size;
    }
};
struct LibraryState {
    Handle handle;
    DeviceBuffer workspace;
};
class LstmExecutor final : public core::GraphRegionExecutor {
public:
    LstmExecutor(std::shared_ptr<LibraryState> state, core::TensorValue input,
                 modules::BidirectionalLSTMOutputs output, modules::BidirectionalLSTMWeights weights,
                 LstmAlgorithm algorithm)
        : state_(std::move(state)), input_(input), output_(output), weights_(weights), algorithm_(algorithm) {}
    void prepare(ggml_backend_t backend, ggml_cgraph *) override {
        backend_ = backend;
        auto stream = static_cast<cudaStream_t>(ggml_backend_cuda_get_stream(backend));
        check(cudnnSetStream(state_->handle.value, stream));
        const int input_size = static_cast<int>(input_.tensor->ne[0]);
        const int batch = static_cast<int>(input_.tensor->ne[1]);
        const int steps = static_cast<int>(input_.tensor->ne[2]);
        const int hidden = static_cast<int>(weights_.forward.weight_hh.tensor->ne[0]);
        auto algorithm = CUDNN_RNN_ALGO_STANDARD;
#if CUDNN_VERSION >= 90000
        int device = 0;
        cudaDeviceProp properties{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&properties, device));
        // Match PyTorch's small-hidden LSTM selection for uniform-length input.
        if (algorithm_ == LstmAlgorithm::SmallHidden && properties.major >= 6 && hidden <= 192)
            algorithm = CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H;
#endif
        check(cudnnSetDropoutDescriptor(dropout_.value, state_->handle.value, 0, nullptr, 0, 0));
        check(cudnnSetRNNDescriptor_v8(rnn_.value, algorithm, CUDNN_LSTM, CUDNN_RNN_DOUBLE_BIAS,
            CUDNN_BIDIRECTIONAL, CUDNN_LINEAR_INPUT, CUDNN_DATA_FLOAT, CUDNN_DATA_FLOAT, CUDNN_FMA_MATH,
            input_size, hidden, hidden, 1, dropout_.value, CUDNN_RNN_PADDED_IO_ENABLED));
        std::vector<int> lengths(static_cast<size_t>(batch), steps);
        float padding = 0;
        check(cudnnSetRNNDataDescriptor(x_.value, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
                                       steps, batch, input_size, lengths.data(), &padding));
        check(cudnnSetRNNDataDescriptor(y_.value, CUDNN_DATA_FLOAT, CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED,
                                       steps, batch, 2 * hidden, lengths.data(), &padding));
        int dims[] = {2, batch, hidden}, strides[] = {batch * hidden, hidden, 1};
        check(cudnnSetTensorNdDescriptor(h_.value, CUDNN_DATA_FLOAT, 3, dims, strides));
        sequence_lengths_.reserve(lengths.size() * sizeof(int));
        check(cudaMemcpyAsync(sequence_lengths_.data, lengths.data(), sequence_lengths_.bytes, cudaMemcpyHostToDevice, stream));
        hidden_.reserve(static_cast<size_t>(2 * batch * hidden) * sizeof(float));
        size_t weight_bytes = 0, reserve_bytes = 0;
        check(cudnnGetRNNWeightSpaceSize(state_->handle.value, rnn_.value, &weight_bytes));
        packed_.reserve(weight_bytes);
        check(cudaMemsetAsync(packed_.data, 0, packed_.bytes, stream));
        Tensor matrix, bias;
        for (int direction = 0; direction < 2; ++direction) {
            const auto & w = direction ? weights_.reverse : weights_.forward;
            for (int gate = 0; gate < 8; ++gate) {
                void * matrix_data = nullptr, * bias_data = nullptr;
                check(cudnnGetRNNWeightParams(state_->handle.value, rnn_.value, direction, packed_.bytes, packed_.data,
                    gate, matrix.value, &matrix_data, bias.value, &bias_data));
                auto * matrix_source = gate < 4 ? w.weight_ih.tensor : w.weight_hh.tensor;
                auto * bias_source = gate < 4 ? w.bias_ih.tensor : w.bias_hh.tensor;
                const size_t matrix_elements = static_cast<size_t>(hidden) * (gate < 4 ? input_size : hidden);
                validate_parameter(matrix.value, matrix_elements);
                validate_parameter(bias.value, static_cast<size_t>(hidden));
                check(cudaMemcpyAsync(matrix_data, static_cast<const float *>(matrix_source->data) + (gate % 4) * matrix_elements,
                    matrix_elements * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                check(cudaMemcpyAsync(bias_data, static_cast<const float *>(bias_source->data) + (gate % 4) * hidden,
                    static_cast<size_t>(hidden) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
        }
        check(cudnnGetRNNTempSpaceSizes(state_->handle.value, rnn_.value, CUDNN_FWD_MODE_INFERENCE,
                                       x_.value, &workspace_bytes_, &reserve_bytes));
        state_->workspace.reserve(workspace_bytes_);
        check(cudaStreamSynchronize(stream));
        debug::timing_log_scalar("dbs.cudnn.packed_weight_bytes", static_cast<double>(packed_.bytes));
        debug::timing_log_scalar("dbs.cudnn.workspace_bytes", static_cast<double>(workspace_bytes_));
    }
    ggml_status compute() override {
        const auto stream = static_cast<cudaStream_t>(ggml_backend_cuda_get_stream(backend_));
        check(cudnnSetStream(state_->handle.value, stream));
        check(cudnnRNNForward(state_->handle.value, rnn_.value, CUDNN_FWD_MODE_INFERENCE,
            static_cast<const int *>(sequence_lengths_.data), x_.value, input_.tensor->data, y_.value,
            output_.sequence.tensor->data, h_.value, nullptr, hidden_.data, h_.value, nullptr, nullptr,
            packed_.bytes, packed_.data, workspace_bytes_, state_->workspace.data, 0, nullptr));
        const size_t direction_bytes = hidden_.bytes / 2;
        check(cudaMemcpyAsync(output_.forward_hidden.tensor->data, hidden_.data, direction_bytes, cudaMemcpyDeviceToDevice, stream));
        check(cudaMemcpyAsync(output_.reverse_hidden.tensor->data, static_cast<char *>(hidden_.data) + direction_bytes,
                              direction_bytes, cudaMemcpyDeviceToDevice, stream));
        return GGML_STATUS_SUCCESS;
    }
    void reset() noexcept override {
        if (backend_) ggml_backend_synchronize(backend_);
        backend_ = nullptr;
    }
private:
    static void validate_parameter(cudnnTensorDescriptor_t descriptor, size_t expected) {
        cudnnDataType_t type;
        int rank = 0, dims[8], strides[8];
        check(cudnnGetTensorNdDescriptor(descriptor, 8, &type, &rank, dims, strides));
        size_t elements = 1;
        for (int i = rank - 1; i >= 0; --i) {
            if (dims[i] > 1 && static_cast<size_t>(strides[i]) != elements)
                throw std::runtime_error("DBS cuDNN LSTM has a noncontiguous weight layout");
            elements *= static_cast<size_t>(dims[i]);
        }
        if (type != CUDNN_DATA_FLOAT || elements != expected)
            throw std::runtime_error("DBS cuDNN LSTM weight geometry mismatch");
    }
    std::shared_ptr<LibraryState> state_;
    core::TensorValue input_;
    modules::BidirectionalLSTMOutputs output_;
    modules::BidirectionalLSTMWeights weights_;
    LstmAlgorithm algorithm_;
    Rnn rnn_;
    Dropout dropout_;
    Data x_, y_;
    Tensor h_;
    DeviceBuffer packed_, hidden_, sequence_lengths_;
    size_t workspace_bytes_ = 0;
    ggml_backend_t backend_ = nullptr;
};
}
void bind_cudnn_lstm(core::PreparedGraph & owner, core::GraphRegion region,
    core::TensorValue input, modules::BidirectionalLSTMOutputs output, modules::BidirectionalLSTMWeights weights,
    LstmAlgorithm algorithm) {
    auto state = owner.region_state<LibraryState>();
    owner.record_region(std::move(region), [state, input, output, weights, algorithm] {
        return std::make_unique<LstmExecutor>(state, input, output, weights, algorithm);
    });
}
}
