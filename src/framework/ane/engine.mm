#include "engine/framework/ane/engine.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <chrono>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <mutex>
#import <objc/message.h>
#include <stdexcept>

namespace engine::ane {
namespace {

struct Api {
    Class descriptor = Nil, model = Nil, request = Nil, surface = Nil;
    Api() {
        // See maderix/ANE bridge/ane_bridge.m for the recovered private ABI.
        void * framework = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
                                  RTLD_NOW | RTLD_LOCAL);
        if (!framework)
            return;
        descriptor = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        model = NSClassFromString(@"_ANEInMemoryModel");
        request = NSClassFromString(@"_ANERequest");
        surface = NSClassFromString(@"_ANEIOSurfaceObject");
    }
    bool valid() const {
        return descriptor && model && request && surface &&
               [descriptor respondsToSelector:@selector(modelWithMILText:weights:optionsPlist:)] &&
               [model respondsToSelector:@selector(inMemoryModelWithDescriptor:)] &&
               [surface respondsToSelector:@selector(objectWithIOSurface:)] &&
               [request respondsToSelector:@selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:
                                                     perfStats:procedureIndex:)];
    }
};

const Api & api() {
    static const Api value;
    return value;
}

std::runtime_error failure(const char * operation, NSError * error) {
    return std::runtime_error(std::string("private ANE ") + operation + ": " +
                              (error ? error.description.UTF8String : "unavailable or rejected"));
}

std::mutex & compiler_mutex() {
    static std::mutex mutex;
    return mutex;
}

struct Directory {
    NSString * path;
    explicit Directory(NSString * value) : path(value) {}
    ~Directory() { [[NSFileManager defaultManager] removeItemAtPath:path error:nil]; }
};

std::shared_ptr<Directory> directory(NSString * path) {
    // Identical programs share the private compiler's hash-named directory.
    // The compile/unload mutex protects both this registry and final cleanup.
    static std::map<std::string, std::weak_ptr<Directory>> directories;
    for (auto i = directories.begin(); i != directories.end();)
        if (i->second.expired())
            i = directories.erase(i);
        else
            ++i;
    auto & entry = directories[path.UTF8String];
    auto value = entry.lock();
    if (!value) {
        value = std::make_shared<Directory>(path);
        entry = value;
    }
    return value;
}

struct Surface {
    IOSurfaceRef value = nullptr;
    size_t bytes, batches, channels, height, row_bytes, row_stride, plane_stride, batch_stride;
    Surface(NSDictionary * entry, size_t logical_bytes) : bytes(logical_bytes) {
        batches = [entry[@"Batches"] unsignedLongLongValue];
        channels = [entry[@"Channels"] unsignedLongLongValue];
        height = [entry[@"Height"] unsignedLongLongValue];
        row_bytes = [entry[@"Width"] unsignedLongLongValue] * 2;
        row_stride = [entry[@"RowStride"] unsignedLongLongValue];
        plane_stride = [entry[@"PlaneStride"] unsignedLongLongValue];
        batch_stride = [entry[@"BatchStride"] unsignedLongLongValue];
        if (![entry[@"Type"] isEqual:@"Float16"] || [entry[@"Interleave"] integerValue] != 1 ||
            [entry[@"Depth"] integerValue] != 1 || !batches || !channels || !height || !row_bytes ||
            row_stride < row_bytes || row_stride % 64 || plane_stride < height * row_stride ||
            batch_stride < channels * plane_stride || bytes != batches * channels * height * row_bytes) {
            throw std::runtime_error("private ANE unsupported compiled tensor layout");
        }
        const size_t size = batches * batch_stride;
        if (!size || size > INT32_MAX)
            throw std::invalid_argument("invalid private ANE tensor size");
        value = IOSurfaceCreate((__bridge CFDictionaryRef) @{
            (id)kIOSurfaceWidth : @(size),
            (id)kIOSurfaceHeight : @1,
            (id)kIOSurfaceBytesPerElement : @1,
            (id)kIOSurfaceBytesPerRow : @(size),
            (id)kIOSurfaceAllocSize : @(size),
            (id)kIOSurfacePixelFormat : @0
        });
        if (!value)
            throw std::runtime_error("private ANE IOSurface allocation failed");
    }
    ~Surface() {
        if (value)
            CFRelease(value);
    }
    void transfer(const Binding & binding, bool read) {
        if (!binding.data || binding.bytes != bytes)
            throw std::invalid_argument("private ANE binding size mismatch");
        const auto options = read ? kIOSurfaceLockReadOnly : 0;
        if (IOSurfaceLock(value, options, nullptr) != kIOReturnSuccess) {
            throw std::runtime_error("private ANE IOSurface lock failed");
        }
        auto * storage = static_cast<uint8_t *>(IOSurfaceGetBaseAddress(value));
        auto * logical = static_cast<uint8_t *>(binding.data);
        size_t offset = 0;
        if (row_stride == row_bytes && plane_stride == height * row_stride && batch_stride == channels * plane_stride) {
            if (read)
                std::memcpy(logical, storage, bytes);
            else
                std::memcpy(storage, logical, bytes);
            IOSurfaceUnlock(value, options, nullptr);
            return;
        }
        // Use compiler-reported padded rows and symbol indices, not MIL order.
        for (size_t b = 0; b < batches; ++b)
            for (size_t c = 0; c < channels; ++c)
                for (size_t h = 0; h < height; ++h) {
                    auto * row = storage + b * batch_stride + c * plane_stride + h * row_stride;
                    if (read)
                        std::memcpy(logical + offset, row, row_bytes);
                    else
                        std::memcpy(row, logical + offset, row_bytes);
                    offset += row_bytes;
                }
        IOSurfaceUnlock(value, options, nullptr);
    }
};

} // namespace

struct Program::Impl {
    id model = nil, request = nil;
    NSString * directory = nil;
    std::shared_ptr<Directory> directory_owner;
    bool loaded = false;
    std::mutex execution_mutex;
    std::vector<std::unique_ptr<Surface>> inputs, outputs;

    ~Impl() {
        @autoreleasepool {
            std::lock_guard<std::mutex> lock(compiler_mutex());
            if (loaded) {
                NSError * error = nil;
                ((BOOL (*)(id, SEL, unsigned int, NSError **))objc_msgSend)(model, @selector(unloadWithQoS:error:), 21,
                                                                            &error);
            }
            directory_owner.reset();
        }
    }
};

bool available() { return api().valid(); }

Program::Program(const std::string & mil, const std::vector<Weight> & weights, const std::vector<Tensor> & inputs,
                 const std::vector<Tensor> & outputs)
    : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        if (!available())
            throw failure("API discovery", nil);
        std::lock_guard<std::mutex> lock(compiler_mutex());
        const auto & a = api();
        auto data = [NSData dataWithBytes:mil.data() length:mil.size()];
        auto blobs = [NSMutableDictionary dictionary];
        for (const auto & w : weights) {
            NSString * name = [NSString stringWithUTF8String:w.name.c_str()];
            if (![name hasPrefix:@"@model_path/weights/"] || [name containsString:@".."] || blobs[name]) {
                throw std::invalid_argument("invalid private ANE weight name");
            }
            blobs[name] = @{@"offset" : @0, @"data" : [NSData dataWithBytes:w.bytes.data() length:w.bytes.size()]};
        }
        id descriptor = ((id (*)(id, SEL, id, id, id))objc_msgSend)(
            a.descriptor, @selector(modelWithMILText:weights:optionsPlist:), data, blobs, nil);
        impl_->model =
            descriptor
                ? ((id (*)(id, SEL, id))objc_msgSend)(a.model, @selector(inMemoryModelWithDescriptor:), descriptor)
                : nil;
        if (!impl_->model || ![impl_->model respondsToSelector:@selector(compileWithQoS:options:error:)] ||
            ![impl_->model respondsToSelector:@selector(loadWithQoS:options:error:)] ||
            ![impl_->model respondsToSelector:@selector(unloadWithQoS:error:)] ||
            ![impl_->model respondsToSelector:@selector(hexStringIdentifier)] ||
            ![impl_->model respondsToSelector:@selector(model)] ||
            ![impl_->model respondsToSelector:@selector(evaluateWithQoS:options:request:error:)]) {
            throw failure("model creation", nil);
        }
        // The compiler resolves BLOBFILEs relative to this private model directory.
        id identifier = ((id (*)(id, SEL))objc_msgSend)(impl_->model, @selector(hexStringIdentifier));
        if (![identifier isKindOfClass:[NSString class]] || ![identifier length])
            throw failure("model identifier", nil);
        impl_->directory = [NSTemporaryDirectory() stringByAppendingPathComponent:identifier];
        impl_->directory_owner = directory(impl_->directory);
        auto files = [NSFileManager defaultManager];
        NSError * error = nil;
        if (![files createDirectoryAtPath:[impl_->directory stringByAppendingPathComponent:@"weights"]
                withIntermediateDirectories:YES
                                 attributes:nil
                                      error:&error] ||
            ![data writeToFile:[impl_->directory stringByAppendingPathComponent:@"model.mil"]
                       options:NSDataWritingAtomic
                         error:&error]) {
            throw failure("compiler input", error);
        }
        for (const auto & w : weights) {
            NSString * relative = [[NSString stringWithUTF8String:w.name.c_str()] substringFromIndex:12];
            if (![[NSData dataWithBytes:w.bytes.data() length:w.bytes.size()]
                    writeToFile:[impl_->directory stringByAppendingPathComponent:relative]
                        options:NSDataWritingAtomic
                          error:&error]) {
                throw failure("weight storage", error);
            }
        }
        if (!((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                impl_->model, @selector(compileWithQoS:options:error:), 21, @{}, &error))
            throw failure("compile", error);
        if (!((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                impl_->model, @selector(loadWithQoS:options:error:), 21, @{}, &error))
            throw failure("load", error);
        impl_->loaded = true;
        id underlying = ((id (*)(id, SEL))objc_msgSend)(impl_->model, @selector(model));
        if (![underlying respondsToSelector:@selector(modelAttributes)])
            throw failure("compiled layout", nil);
        NSDictionary * attributes = ((id (*)(id, SEL))objc_msgSend)(underlying, @selector(modelAttributes));
        NSArray * networks = attributes[@"NetworkStatusList"];
        if (![networks isKindOfClass:[NSArray class]] || networks.count != 1)
            throw failure("compiled procedures", nil);
        NSDictionary *network = networks[0], *description = attributes[@"ANEFModelDescription"];
        auto bind = [&](const std::vector<Tensor> & tensors, NSArray * entries, NSArray * symbols, auto & surfaces,
                        NSMutableArray * objects, NSMutableArray * indices) {
            if (entries.count != tensors.size() || symbols.count != tensors.size())
                throw failure("compiled binding count", nil);
            for (const auto & tensor : tensors) {
                NSString * expected = [NSString stringWithUTF8String:tensor.name.c_str()];
                NSDictionary * matched = nil;
                for (NSDictionary * entry in entries) {
                    NSString * symbol = entry[@"Symbol"];
                    NSString * name =
                        [symbol hasSuffix:@"@output"] ? [symbol substringToIndex:symbol.length - 7] : symbol;
                    if ([name isEqual:expected]) {
                        matched = entry;
                        break;
                    }
                }
                if (!matched)
                    throw failure("compiled symbol binding", nil);
                NSUInteger index = [symbols indexOfObject:matched[@"Symbol"]];
                if (index == NSNotFound)
                    throw failure("compiled symbol binding", nil);
                surfaces.emplace_back(std::make_unique<Surface>(matched, tensor.bytes));
                id object = ((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)(a.surface, @selector(objectWithIOSurface:),
                                                                          surfaces.back()->value);
                if (!object)
                    throw failure("surface binding", nil);
                [objects addObject:object];
                [indices addObject:@(index)];
            }
        };
        auto in = [NSMutableArray array], out = [NSMutableArray array];
        auto in_indices = [NSMutableArray array], out_indices = [NSMutableArray array];
        bind(inputs, network[@"LiveInputList"], description[@"kANEFModelInputSymbolsArrayKey"], impl_->inputs, in,
             in_indices);
        bind(outputs, network[@"LiveOutputList"], description[@"kANEFModelOutputSymbolsArrayKey"], impl_->outputs, out,
             out_indices);
        impl_->request = ((id (*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            a.request,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:), in,
            in_indices, out, out_indices, nil, nil, @0);
        if (!impl_->request)
            throw failure("request creation", nil);
    }
}

Program::~Program() = default;

void Program::run(const std::vector<Binding> & inputs, const std::vector<Binding> & outputs, Timings * timings) {
    std::lock_guard<std::mutex> lock(impl_->execution_mutex);
    @autoreleasepool {
        if (inputs.size() != impl_->inputs.size() || outputs.size() != impl_->outputs.size()) {
            throw std::invalid_argument("private ANE binding count mismatch");
        }
        // Validate all bindings before executing, including output capacity.
        for (size_t i = 0; i < inputs.size(); ++i)
            if (!inputs[i].data || inputs[i].bytes != impl_->inputs[i]->bytes) {
                throw std::invalid_argument("private ANE input size mismatch");
            }
        for (size_t i = 0; i < outputs.size(); ++i)
            if (!outputs[i].data || outputs[i].bytes != impl_->outputs[i]->bytes) {
                throw std::invalid_argument("private ANE output size mismatch");
            }
        using Clock = std::chrono::steady_clock;
        auto start = timings ? Clock::now() : Clock::time_point{};
        for (size_t i = 0; i < inputs.size(); ++i)
            impl_->inputs[i]->transfer(inputs[i], false);
        auto submitted = timings ? Clock::now() : Clock::time_point{};
        NSError * error = nil;
        if (!((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
                impl_->model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, impl_->request, &error)) {
            throw failure("evaluate", error);
        }
        auto completed = timings ? Clock::now() : Clock::time_point{};
        for (size_t i = 0; i < outputs.size(); ++i)
            impl_->outputs[i]->transfer(outputs[i], true);
        if (timings) {
            timings->input_us = std::chrono::duration<double, std::micro>(submitted - start).count();
            timings->evaluate_us = std::chrono::duration<double, std::micro>(completed - submitted).count();
            timings->output_us = std::chrono::duration<double, std::micro>(Clock::now() - completed).count();
        }
    }
}

} // namespace engine::ane
