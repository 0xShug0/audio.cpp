#include "engine/framework/ane/engine.h"
#include <array>
#include <cstring>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
const char * mil = R"(program(1.3)
[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, {"coremlc-version", "3505.4.1"}, {"coremltools-component-milinternal", ""}, {"coremltools-version", "9.0"}})]
{
func main<ios18>(tensor<fp16, [1,2,3,17]> input) {
fp16 scale = const()[name=string("scale"),val=fp16(2.0)];
tensor<fp16, [1,2,3,17]> output = mul(x=input,y=scale)[name=string("output")];
} -> (output);
}
)";
constexpr size_t count = 2 * 3 * 17;
constexpr size_t bytes = count * sizeof(uint16_t);
std::unique_ptr<engine::ane::Program> make_weighted_program(uint16_t factor) {
    std::string weighted_mil = mil;
    const std::string scalar = "fp16 scale = const()[name=string(\"scale\"),val=fp16(2.0)];";
    weighted_mil.replace(
        weighted_mil.find(scalar), scalar.size(),
        "tensor<fp16, [1,1,1,1]> scale = const()[name=string(\"scale\"),"
        "val=tensor<fp16, [1,1,1,1]>(BLOBFILE(path=string(\"@model_path/weights/test.bin\"),offset=uint64(64)))];");
    engine::ane::Weight weight{"@model_path/weights/test.bin", std::vector<uint8_t>(130, 0)};
    const uint32_t records = 1, version = 2, magic = 0xdeadbeef, dtype = 1;
    const uint64_t size = 2, offset = 128;
    std::memcpy(weight.bytes.data(), &records, 4);
    std::memcpy(weight.bytes.data() + 4, &version, 4);
    std::memcpy(weight.bytes.data() + 64, &magic, 4);
    std::memcpy(weight.bytes.data() + 68, &dtype, 4);
    std::memcpy(weight.bytes.data() + 72, &size, 8);
    std::memcpy(weight.bytes.data() + 80, &offset, 8);
    std::memcpy(weight.bytes.data() + 128, &factor, 2);
    return std::make_unique<engine::ane::Program>(weighted_mil, std::vector<engine::ane::Weight>{weight},
                                                  std::vector<engine::ane::Tensor>{{"input", bytes}},
                                                  std::vector<engine::ane::Tensor>{{"output", bytes}});
}
std::unique_ptr<engine::ane::Program> make_program() {
    return std::make_unique<engine::ane::Program>(mil, std::vector<engine::ane::Weight>{},
                                                  std::vector<engine::ane::Tensor>{{"input", bytes}},
                                                  std::vector<engine::ane::Tensor>{{"output", bytes}});
}
void check(engine::ane::Program & program, size_t phase = 0) {
    std::array<uint16_t, count> input{}, output{};
    // Exact IEEE binary16 encodings, independent of GGML and the ANE compiler.
    const uint16_t values[] = {0x0000, 0x3c00, 0xbc00, 0x4000};
    const uint16_t doubled[] = {0x0000, 0x4000, 0xc000, 0x4400};
    for (size_t round = 0; round < 8; ++round) {
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = values[(i + round + phase) % 4];
        program.run({{input.data(), bytes}}, {{output.data(), bytes}});
        for (size_t i = 0; i < output.size(); ++i)
            if (output[i] != doubled[(i + round + phase) % 4])
                throw std::runtime_error("ANE result differs from exact binary16 oracle");
    }
    bool rejected = false;
    try {
        program.run({{input.data(), bytes}}, {{output.data(), bytes - 2}});
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("ANE accepted an undersized output");
    program.run({{input.data(), bytes}}, {{output.data(), bytes}});
    for (size_t i = 0; i < output.size(); ++i)
        if (output[i] != doubled[(i + 7 + phase) % 4])
            throw std::runtime_error("Rejected binding corrupted the next execution");
}
void check_multiple_bindings() {
    std::string text = mil;
    const size_t start = text.find("func main");
    text.replace(start, text.size() - start, R"(func main<ios18>(tensor<fp16, [2,3,2,17]> right, tensor<fp16, [2,3,2,17]> left) {
tensor<fp16, [2,3,2,17]> sum = add(x=left,y=right)[name=string("sum")];
tensor<fp16, [2,3,2,17]> difference = sub(x=left,y=right)[name=string("difference")];
} -> (difference, sum);
}
)");
    constexpr size_t n = 2 * 3 * 2 * 17, size = n * sizeof(uint16_t);
    engine::ane::Program program(text, {}, {{"left", size}, {"right", size}},
                                {{"sum", size}, {"difference", size}});
    std::array<uint16_t, n> left{}, right{}, sum{}, difference{};
    // Exact binary16 operands and answers, with reordered symbols and padded batches.
    const uint16_t tuples[][4] = {
        {0x3c00, 0x4000, 0x4200, 0xbc00},
        {0xbc00, 0x3c00, 0x0000, 0xc000},
        {0x4000, 0xbc00, 0x3c00, 0x4200},
        {0xc000, 0x0000, 0xc000, 0xc000},
    };
    for (size_t round = 0; round < 8; ++round) {
        for (size_t i = 0; i < n; ++i) {
            left[i] = tuples[(i + round) % 4][0];
            right[i] = tuples[(i + round) % 4][1];
        }
        program.run({{left.data(), size}, {right.data(), size}},
                    {{sum.data(), size}, {difference.data(), size}});
        for (size_t i = 0; i < n; ++i)
            if (sum[i] != tuples[(i + round) % 4][2] ||
                difference[i] != tuples[(i + round) % 4][3])
                throw std::runtime_error("ANE reordered/batched binding differs from exact oracle");
    }
}
} // namespace

int main() {
    if (!engine::ane::available()) {
        std::cout << "Private ANE API unavailable\n";
        return 77;
    }
    try {
        check_multiple_bindings();
        auto first = make_program();
        auto second = make_program();
        check(*first);
        bool rejected = false;
        try {
            engine::ane::Program invalid(mil, {}, {{"input", bytes}}, {{"missing_output", bytes}});
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("ANE accepted an unknown compiled output");
        check(*second); // A failed constructor must release only its own resources.
        first.reset();
        check(*second); // Identical programs share a compiler directory.
        std::exception_ptr worker_error;
        std::thread worker([&] {
            try {
                auto local = make_program();
                check(*local);
            } catch (...) {
                worker_error = std::current_exception();
            }
        });
        std::exception_ptr main_error;
        try {
            check(*second);
        } catch (...) {
            main_error = std::current_exception();
        }
        worker.join();
        if (main_error)
            std::rethrow_exception(main_error);
        if (worker_error)
            std::rethrow_exception(worker_error);
        auto identity = make_weighted_program(0x3c00);
        auto doubled = make_weighted_program(0x4000);
        check(*doubled);
        std::array<uint16_t, count> input{}, output{};
        input.fill(0x3c00);
        identity->run({{input.data(), bytes}}, {{output.data(), bytes}});
        if (input != output)
            throw std::runtime_error("Different constants with identical MIL contaminated another program");
        auto shared = make_program();
        std::vector<std::future<void>> requests;
        for (size_t phase = 0; phase < 6; ++phase)
            requests.push_back(std::async(std::launch::async, [&, phase] { check(*shared, phase); }));
        for (auto & request : requests)
            request.get();
        std::cout << "ANE exact outputs, binding recovery, shared lifetime and worker lifecycle passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
