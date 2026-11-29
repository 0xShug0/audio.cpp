#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Standalone private-ANE transport. No GGML, Metal or model dependencies.
namespace engine::ane {

struct Weight {
    std::string name;
    std::vector<uint8_t> bytes;
};

struct Binding {
    void * data;
    size_t bytes;
};

struct Tensor {
    std::string name;
    size_t bytes;
};

struct Timings {
    double input_us = 0;
    double evaluate_us = 0;
    double output_us = 0;
};

bool available();

// MIL programs own fixed-shape fp16 IOSurface bindings. Compile once, reuse.
// Calls on one instance are serialized; independent instances own separate buffers.
class Program {
  public:
    Program(const std::string & mil, const std::vector<Weight> & weights, const std::vector<Tensor> & inputs,
            const std::vector<Tensor> & outputs);
    ~Program();
    Program(const Program &) = delete;
    Program & operator=(const Program &) = delete;
    void run(const std::vector<Binding> & inputs, const std::vector<Binding> & outputs, Timings * timings = nullptr);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::ane
