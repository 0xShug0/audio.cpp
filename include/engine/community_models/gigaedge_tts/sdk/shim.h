#pragma once

// The small part of the GigaEdge SDK framework that its text stage uses, re-implemented for audio.cpp: data files
// by name (a model package directory or the sidecars of a GGUF), host tensors and a model interface whose Invoke
// runs a ggml graph, and a read-only JSON value over engine::io::json. The text stage under sdk/ is the SDK's own
// code (MIT, see src/community_models/gigaedge_tts/THIRD_PARTY_NOTICES.md); only its includes, namespaces and the model glue were changed.

#include "engine/framework/io/json.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace engine::models::gigaedge_tts::sdk {

class ReaderException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class IDataSpan {
public:
    virtual ~IDataSpan() = default;
    virtual std::pair<const char *, size_t> Get() = 0;
    std::string_view View() {
        const auto data = Get();
        return {data.first, data.second};
    }
};

class IMovableDataSpan : public IDataSpan {
public:
    virtual std::vector<char> Extract() = 0;
};

using IDataSpanPtr = std::shared_ptr<IDataSpan>;
using IMovableDataSpanPtr = std::unique_ptr<IMovableDataSpan>;

class Interpreter;
using InterpreterPtr = std::shared_ptr<Interpreter>;

// Files by path; a missing file reads as nullptr. The text models of the stage are made by the reader too.
class IDataReader {
public:
    virtual ~IDataReader() = default;
    virtual IMovableDataSpanPtr ReadTransientData(const std::string & file_path) = 0;
    virtual IDataSpanPtr ReadPersistentData(const std::string & file_path) = 0;
    virtual std::optional<std::string> GetPathPrefix() const { return std::nullopt; }
    virtual bool Exists(const std::filesystem::path & path) = 0;
    // The model of a text-stage file (".onnx" by its name in the package), or nullptr.
    virtual InterpreterPtr MakeModel(const std::string & file_path) { (void)file_path; return nullptr; }
};

using IDataReaderPtr = std::shared_ptr<IDataReader>;

class Environment {};
using EnvironmentPtr = std::shared_ptr<Environment>;

namespace data_reader {

template<typename T>
T && EnsureNotNull(T && span, const std::string & path) {
    if (span.get() == nullptr) {
        throw ReaderException("Data reader failed to read path " + path);
    }
    return std::forward<T>(span);
}

inline std::string ToString(const IDataSpan & span) {
    const auto data = const_cast<IDataSpan &>(span).Get();
    return std::string(data.first, data.second);
}

template<typename T, typename = decltype(std::declval<const T &>().get())>
std::string ToString(const T & span) {
    return ToString(*span);
}

}  // namespace data_reader

using data_reader::EnsureNotNull;
using data_reader::ToString;

// A span over bytes it owns.
class OwnedSpan final : public IMovableDataSpan {
public:
    explicit OwnedSpan(std::vector<char> bytes) : bytes_(std::move(bytes)) {}
    std::pair<const char *, size_t> Get() override { return {bytes_.data(), bytes_.size()}; }
    std::vector<char> Extract() override { return bytes_; }

private:
    std::vector<char> bytes_;
};

// Files of the text stage: `<directory>/<name>` maps to a path on disk.
class FileMapReader : public IDataReader {
public:
    void add(const std::string & name, std::filesystem::path path) { files_[name] = std::move(path); }
    void set_model_factory(std::function<InterpreterPtr(const std::string &)> factory) {
        factory_ = std::move(factory);
    }
    void add_model(const std::string & name) { models_.push_back(name); }

    IMovableDataSpanPtr ReadTransientData(const std::string & file_path) override;
    IDataSpanPtr ReadPersistentData(const std::string & file_path) override;
    bool Exists(const std::filesystem::path & path) override;
    InterpreterPtr MakeModel(const std::string & file_path) override;

private:
    std::map<std::string, std::filesystem::path> files_;
    std::vector<std::string> models_;
    std::function<InterpreterPtr(const std::string &)> factory_;
    std::map<std::string, IDataSpanPtr> cache_;
};

// Host tensors of a text model: int64 or float32, row-major.
class Tensor {
public:
    enum class DataType { FLOAT32, INT64 };

    Tensor(std::string name, DataType type, std::vector<int> shape) : name_(std::move(name)), type_(type) {
        Resize(std::move(shape));
    }

    void Resize(std::vector<int> shape) {
        shape_ = std::move(shape);
        size_t count = 1;
        for (const auto dim : shape_) {
            count *= static_cast<size_t>(std::max(dim, 0));
        }
        if (type_ == DataType::INT64) {
            ints_.assign(count, 0);
        } else {
            floats_.assign(count, 0.0F);
        }
    }

    const char * GetName() const { return name_.c_str(); }
    DataType GetDataType() const { return type_; }
    const std::vector<int> & GetShape() const { return shape_; }
    int DimsNum() const { return static_cast<int>(shape_.size()); }
    int Dim(int index) const { return shape_.at(static_cast<size_t>(index)); }
    int NumElements() const {
        return static_cast<int>(type_ == DataType::INT64 ? ints_.size() : floats_.size());
    }
    int64_t Size() const {
        return static_cast<int64_t>(NumElements()) * static_cast<int64_t>(type_ == DataType::INT64 ? 8 : 4);
    }
    int64_t * Int64Data() { return ints_.data(); }
    float * FloatData() { return floats_.data(); }
    void * Data() { return type_ == DataType::INT64 ? static_cast<void *>(ints_.data()) : floats_.data(); }

private:
    std::string name_;
    DataType type_;
    std::vector<int> shape_;
    std::vector<int64_t> ints_;
    std::vector<float> floats_;
};

using TensorPtr = std::shared_ptr<Tensor>;

// A text model: named host inputs and outputs; Invoke runs the network on them.
class Interpreter {
public:
    using Run = std::function<void(Interpreter &)>;

    Interpreter(std::vector<TensorPtr> inputs, std::vector<TensorPtr> outputs, Run run)
        : inputs_(std::move(inputs)), outputs_(std::move(outputs)), run_(std::move(run)) {}

    void Invoke() { run_(*this); }
    TensorPtr Input(const std::string & name) const { return find(inputs_, name); }
    TensorPtr Output(const std::string & name) const { return find(outputs_, name); }
    std::vector<std::string> InputNames() const { return names(inputs_); }
    std::vector<std::string> OutputNames() const { return names(outputs_); }
    void ResizeInput(const std::string & name, const int * dims, int count) {
        Input(name)->Resize(std::vector<int>(dims, dims + count));
    }
    void ReallocateTensors() {}

private:
    static TensorPtr find(const std::vector<TensorPtr> & list, const std::string & name) {
        for (const auto & tensor : list) {
            if (name == tensor->GetName()) {
                return tensor;
            }
        }
        throw std::runtime_error("gigaedge_tts text model has no tensor " + name);
    }
    static std::vector<std::string> names(const std::vector<TensorPtr> & list) {
        std::vector<std::string> out;
        for (const auto & tensor : list) {
            out.emplace_back(tensor->GetName());
        }
        return out;
    }

    std::vector<TensorPtr> inputs_;
    std::vector<TensorPtr> outputs_;
    Run run_;
};

// The read-only subset of JsonCpp's Json::Value that the stage uses, over engine::io::json.
namespace Json {

using ArrayIndex = unsigned int;

class Value {
public:
    Value() = default;
    explicit Value(engine::io::json::Value value) : value_(std::make_shared<engine::io::json::Value>(std::move(value))) {}

    bool isObject() const { return value_ && value_->is_object(); }
    bool isArray() const { return value_ && value_->is_array(); }
    bool isString() const { return value_ && value_->is_string(); }
    bool isBool() const { return value_ && value_->is_bool(); }
    bool isNumeric() const { return value_ && value_->is_number(); }
    bool isInt64() const {
        return isNumeric() && std::floor(value_->as_number()) == value_->as_number() &&
            std::abs(value_->as_number()) < 9.0e18;
    }
    bool isMember(const std::string & key) const { return isObject() && value_->find(key) != nullptr; }
    std::string asString() const { return value_->as_string(); }
    bool asBool() const { return value_->as_bool(); }
    int64_t asInt64() const { return value_->as_i64(); }
    float asFloat() const { return static_cast<float>(value_->as_number()); }
    ArrayIndex size() const {
        if (isArray()) {
            return static_cast<ArrayIndex>(value_->as_array().size());
        }
        return isObject() ? static_cast<ArrayIndex>(value_->as_object().size()) : 0;
    }
    bool empty() const { return size() == 0; }
    Value operator[](const std::string & key) const {
        const auto * found = isObject() ? value_->find(key) : nullptr;
        return found ? Value(*found) : Value();
    }
    Value operator[](const char * key) const { return (*this)[std::string(key)]; }
    Value operator[](ArrayIndex index) const { return Value(value_->as_array().at(index)); }
    Value operator[](int index) const { return (*this)[static_cast<ArrayIndex>(index)]; }
    std::vector<std::string> getMemberNames() const {
        std::vector<std::string> names;
        if (isObject()) {
            for (const auto & item : value_->as_object()) {
                names.push_back(item.first);
            }
        }
        std::sort(names.begin(), names.end());
        return names;
    }
    std::vector<Value> items() const {
        std::vector<Value> out;
        if (isArray()) {
            for (const auto & item : value_->as_array()) {
                out.emplace_back(item);
            }
        }
        return out;
    }
    std::string text() const { return value_ ? engine::io::json::stringify(*value_) : "null"; }

private:
    std::shared_ptr<engine::io::json::Value> value_;
};

inline Value Parse(std::string_view text) { return Value(engine::io::json::parse(text)); }

}  // namespace Json

}  // namespace engine::models::gigaedge_tts::sdk
