#include "moe_engine_internal.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/binary.h"

#include <ggml-alloc.h>
#include <gguf.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#if defined(__APPLE__)
#include "apple_expert_reader.h"
#endif

namespace engine::moe::detail {
namespace {
struct ContextDeleter { void operator()(ggml_context * ctx) const { ggml_free(ctx); } };
struct HeaderDeleter { void operator()(gguf_context * ctx) const { gguf_free(ctx); } };
} // namespace
using core::TensorValue;
using core::TensorShape;
using core::wrap_tensor;

class ExpertStorage::Impl {
public:
    struct Projection {
        ggml_type type;
        int64_t input, output, experts;
        size_t offset, expert_bytes;
        std::byte * host_data = nullptr;
    };
    struct Miss { int32_t id; size_t slot; };
    struct HostCache {
        std::vector<int32_t> ids, slots, requested;
        std::vector<Miss> loads;
        std::vector<uint64_t> used;
        uint64_t clock = 0;
    };
    struct Group {
        std::unique_ptr<HostCache> host;
        std::unique_ptr<ggml_context, ContextDeleter> context;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_backend_buffer_t host_buffer = nullptr;
        ggml_backend_t backend = nullptr;
        std::vector<Projection> projections;
        std::vector<ggml_tensor *> tensors;
        std::vector<int32_t> expert_ids;
        std::vector<uint64_t> last_used;
        std::unique_ptr<EvictionPolicy> eviction;
        std::vector<EvictionCandidate> candidates;
        std::vector<uint8_t> required;
        std::vector<int32_t> planned_ids, mapped_ids;
        std::vector<Miss> misses;
        std::unique_ptr<ggml_context, ContextDeleter> host_context;
        std::vector<ggml_tensor *> host_tensors;
        std::vector<ViewBuffer> host_views;
        ~Group() {
            host_views.clear();
            if (buffer) ggml_backend_buffer_free(buffer);
            if (host_buffer) ggml_backend_buffer_free(host_buffer);
        }
    };
    struct Staging {
        ggml_backend_buffer_t buffer = nullptr;
        std::vector<std::byte> bytes;
        size_t capacity = 0;
        ~Staging() { if (buffer) ggml_backend_buffer_free(buffer); }
        std::byte * data() { return buffer ? static_cast<std::byte *>(ggml_backend_buffer_get_base(buffer)) : bytes.data(); }
    };

    Impl(const std::filesystem::path & path, bool pin, size_t threads,
        ggml_backend_t host_buffer_backend,
        std::function<std::unique_ptr<EvictionPolicy>(size_t)> eviction)
        : eviction_factory(std::move(eviction)), file(path, std::ios::binary), pin_experts(pin), read_threads(threads),
          host_buffer_backend(host_buffer_backend) {
        if (read_threads < 1 || read_threads > 64)
            throw std::invalid_argument("disk expert read_threads must be between 1 and 64");
#if !defined(_OPENMP) && !defined(__APPLE__)
        if (!pin_experts && read_threads > 1)
            throw std::runtime_error("parallel disk expert reads require ENGINE_ENABLE_OPENMP=ON");
#endif
        if (!file) throw std::runtime_error("cannot open disk expert GGUF: " + path.string());
        bank_index = std::make_unique<GgufBankIndex>(path);
        for (const auto & [name, bank] : bank_index->banks())
            projections.emplace(name, Projection{bank.type, bank.input, bank.output, bank.experts, bank.offset, bank.expert_bytes});
    }

    // Pin all hits for the current group before selecting any LRU victims.
    // Requests contain unique logical experts, already grouped by the caller.
    const std::vector<int32_t> & fill_host(Group & group, const std::vector<int32_t> & ids) {
        auto & cache = *group.host;
        if (ids.size() > cache.ids.size())
            throw std::invalid_argument("invalid MoE host cache request");
        const auto started = std::chrono::steady_clock::now();
        cache.loads.clear();
        ++cache.clock;
        for (auto id : ids) {
            const auto slot = cache.slots.at(id);
            if (slot >= 0) {
                cache.used[slot] = cache.clock;
                ++stats.host_hits;
            }
        }
        for (auto id : ids) {
            if (cache.slots[id] >= 0) continue;
            const auto slot = std::min_element(cache.used.begin(), cache.used.end()) - cache.used.begin();
            if (cache.ids[slot] >= 0) {
                cache.slots[cache.ids[slot]] = -1;
                cache.ids[slot] = -1;
                ++stats.host_evictions;
            }
            cache.loads.push_back({id, static_cast<size_t>(slot)});
            cache.used[slot] = cache.clock;
        }
        // Schedule independent projection reads even when only one expert misses.
        const size_t tasks = cache.loads.size() * group.projections.size();
        const size_t workers = std::min(read_threads, tasks);
        uint8_t failed[64]{};
        auto read = [&](size_t worker) {
#if !defined(__linux__)
            auto & stream = readers[worker];
            stream.clear();
#endif
            for (size_t i = worker; i < tasks; i += workers) {
                const auto & load = cache.loads[i / group.projections.size()];
                const auto & p = group.projections[i % group.projections.size()];
                auto * dst = p.host_data + load.slot * p.expert_bytes;
                const size_t offset = p.offset + load.id * p.expert_bytes;
#if defined(__linux__)
                constexpr size_t alignment = 4096;
                const auto skip = offset % alignment;
                const auto length = (skip + p.expert_bytes + alignment - 1) / alignment * alignment;
                auto & bytes = scratch[worker];
                if (bytes.size() < length + alignment) bytes.resize(length + alignment);
                auto * ptr = bytes.data() + (alignment - reinterpret_cast<uintptr_t>(bytes.data()) % alignment) % alignment;
                ssize_t n;
                do { n = pread(reader, ptr, length, offset - skip); } while (n < 0 && errno == EINTR);
                if (n < 0 || static_cast<size_t>(n) < skip + p.expert_bytes) { failed[worker] = 1; return; }
                std::memcpy(dst, ptr + skip, p.expert_bytes);
#else
                stream.seekg(offset);
                if (!stream.read(reinterpret_cast<char *>(dst), p.expert_bytes)) { failed[worker] = 1; return; }
#endif
            }
        };
        if (workers == 1) read(0);
        else if (workers > 1) {
#if defined(_OPENMP)
            const int count = static_cast<int>(read_threads);
            #pragma omp parallel for num_threads(count) schedule(static)
            for (int i = 0; i < static_cast<int>(workers); ++i) read(i);
#elif defined(__APPLE__)
            dispatch_apply_f(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                &read, [](void * context, size_t worker) { (*static_cast<decltype(read) *>(context))(worker); });
#endif
        }
        for (size_t i = 0; i < workers; ++i)
            if (failed[i]) throw std::runtime_error("failed to read selected expert into MoE host cache");
        for (const auto & load : cache.loads) {
            cache.ids[load.slot] = load.id;
            cache.slots[load.id] = static_cast<int32_t>(load.slot);
        }
        stats.host_misses += cache.loads.size();
        for (const auto & p : group.projections) stats.bytes_read += cache.loads.size() * p.expert_bytes;
        stats.read_ms += debug::elapsed_ms(started);
        return cache.slots;
    }

#if defined(__APPLE__)
    std::unique_ptr<AppleExpertReader> positional;
    std::vector<AppleExpertReader::Range> ranges;

    // Write directly only into contiguous plain CPU tensors. Other buffers (including
    // Metal private storage) use the normal staging and ggml upload path.
    bool read_misses(Group & group, std::byte * staging) {
        const auto started = std::chrono::steady_clock::now();
        bool cpu_slots = core::is_host_backend(group.backend) &&
            ggml_backend_buffer_get_type(group.buffer) == ggml_backend_cpu_buffer_type();
        for (size_t p = 0; cpu_slots && p < group.tensors.size(); ++p) {
            const auto * tensor = group.tensors[p];
            cpu_slots = tensor->data && ggml_is_contiguous(tensor) &&
                tensor->nb[2] == group.projections[p].expert_bytes;
        }

        ranges.clear();
        const auto count = group.misses.size();
        size_t offset = 0;
        for (size_t p = 0; p < group.projections.size(); ++p) {
            const auto & projection = group.projections[p];
            const auto bytes = projection.expert_bytes;
            auto * base = cpu_slots ? static_cast<std::byte *>(group.tensors[p]->data) : staging + offset;
            for (size_t m = 0; m < count; ++m) {
                const auto & miss = group.misses[m];
                ranges.push_back({base + (cpu_slots ? miss.slot : m) * bytes,
                    projection.offset + static_cast<size_t>(miss.id) * bytes, bytes});
            }
            offset += count * bytes;
        }
        positional->read(ranges, read_threads);
        stats.bytes_read += offset;
        stats.read_ms += debug::elapsed_ms(started);
        return cpu_slots;
    }
#endif

    const std::vector<int32_t> & stage(const std::vector<int32_t> & ids, size_t index) {
        const auto stage_started = std::chrono::steady_clock::now();
        auto & group = *groups.at(index);
        auto & required = group.required;
        std::fill(required.begin(), required.end(), uint8_t{0});
        size_t unique = 0;
        for (auto id : ids) {
            if (id < 0 || static_cast<size_t>(id) >= required.size()) throw std::runtime_error("MoE expert routing ID out of range");
            if (!required[static_cast<size_t>(id)]) { required[static_cast<size_t>(id)] = 1; ++unique; }
        }
        if (unique > group.expert_ids.size()) throw std::runtime_error("routed experts exceed MoE cache capacity");
        ++clock;
        auto & misses = group.misses; misses.clear();
        auto & planned_ids = group.planned_ids;
        std::copy(group.expert_ids.begin(), group.expert_ids.end(), planned_ids.begin());
        // Preserve the established cache-slot assignment order. Slot indices
        // participate in indexed expert execution, so changing their assignment
        // can change floating-point results even with identical logical routes.
        const std::unordered_set<int32_t> requested(ids.begin(), ids.end());
        for (const auto id : requested) {
            const auto found = std::find(planned_ids.begin(), planned_ids.end(), id);
            size_t slot;
            if (found != planned_ids.end()) {
                slot = static_cast<size_t>(found - planned_ids.begin());
                ++stats.cache_hits;
            } else {
                group.candidates.clear();
                for (size_t candidate = 0; candidate < planned_ids.size(); ++candidate)
                    if (planned_ids[candidate] < 0 || !required[static_cast<size_t>(planned_ids[candidate])])
                        group.candidates.push_back({candidate, planned_ids[candidate], group.last_used[candidate]});
                slot = group.eviction->select({group.candidates, {index, cache_epoch, group.expert_ids}});
                if (std::none_of(group.candidates.begin(), group.candidates.end(),
                    [slot](const auto & candidate) { return candidate.slot == slot; }))
                    throw std::logic_error("MoE eviction selected a protected or invalid cache slot");
                planned_ids[slot] = id;
                misses.push_back({id, slot});
                // This slot must not remain a hit if a later read/upload fails.
                group.expert_ids[slot] = -1;
            }
            group.last_used[slot] = clock;
        }
        std::sort(misses.begin(), misses.end(), [](const Miss & a, const Miss & b) { return a.slot < b.slot; });
        if (group.host && !misses.empty()) {
            auto & requested_ids = group.host->requested;
            requested_ids.clear();
            for (const auto & miss : misses) requested_ids.push_back(miss.id);
            const auto & slots = fill_host(group, requested_ids);
            for (auto & miss : misses) miss.id = slots[miss.id];
        }
        const bool direct = pin_experts || group.host;
        auto * staging = direct ? nullptr : host_staging.at(group.backend)->data();
        if (!direct && !misses.empty()) {
            file.clear();
            file.seekg(0, std::ios::end);
            if (file.tellg() < static_cast<std::streamoff>(bank_index->blob().size()))
                throw std::runtime_error("failed to read selected expert: GGUF was truncated");
        }
        bool copy_mapping = !direct && !misses.empty();
        bool in_cpu_slots = false;
#if defined(__APPLE__)
        if (positional && copy_mapping) {
            in_cpu_slots = read_misses(group, staging);
            copy_mapping = false;
        }
#endif
        size_t offset = 0;
        // Projection ranges in staging do not overlap. The positional path fills
        // every range before the first upload. The mapped path fills one at a time.
        for (size_t p = 0; !in_cpu_slots && p < group.projections.size(); ++p) {
            const auto & projection = group.projections[p];
            const auto bytes = projection.expert_bytes;
            auto started = std::chrono::steady_clock::now();
            if (copy_mapping) {
                if (read_threads == 1 || misses.size() == 1) {
                    for (size_t m = 0; m < misses.size(); ++m) {
                        std::memcpy(staging + offset + m * bytes,
                            bank_index->blob().data() + projection.offset + static_cast<size_t>(misses[m].id) * bytes, bytes);
                    }
                } else {
#if defined(_OPENMP)
                    // Varying team sizes recreates OpenMP workers in the routing hot path.
                    const int worker_count = static_cast<int>(std::min(read_threads, group.expert_ids.size()));
                    #pragma omp parallel for num_threads(worker_count) schedule(static)
                    for (int64_t m = 0; m < static_cast<int64_t>(misses.size()); ++m) {
                        std::memcpy(staging + offset + m * bytes,
                            bank_index->blob().data() + projection.offset + static_cast<size_t>(misses[m].id) * bytes, bytes);
                    }
#elif defined(__APPLE__)
                    // Apple release builds omit OpenMP; dispatch joins all reads before upload.
                    const size_t workers = std::min(read_threads, misses.size());
                    struct ReadBatch {
                        std::byte * destination;
                        const std::byte * source;
                        const std::vector<Miss> & misses;
                        size_t bytes, workers;
                    } batch{staging + offset, bank_index->blob().data() + projection.offset, misses, bytes, workers};
                    dispatch_apply_f(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                        &batch, [](void * context, size_t worker) {
                            const auto & batch = *static_cast<ReadBatch *>(context);
                            for (size_t m = worker; m < batch.misses.size(); m += batch.workers) {
                                std::memcpy(batch.destination + m * batch.bytes,
                                    batch.source + static_cast<size_t>(batch.misses[m].id) * batch.bytes,
                                    batch.bytes);
                            }
                        });
#endif
                }
                stats.bytes_read += misses.size() * bytes;
            }
            stats.read_ms += debug::elapsed_ms(started);
            started = std::chrono::steady_clock::now();
            for (size_t begin = 0; begin < misses.size();) {
                size_t end = begin + 1;
                while (end < misses.size() && misses[end].slot == misses[end - 1].slot + 1 &&
                    (!direct || misses[end].id == misses[end - 1].id + 1)) ++end;
                const auto * data = direct ? projection.host_data + static_cast<size_t>(misses[begin].id) * bytes
                                               : staging + offset + begin * bytes;
                ggml_backend_tensor_set_async(group.backend, group.tensors[p], data,
                    misses[begin].slot * bytes, (end - begin) * bytes);
                begin = end;
            }
            stats.upload_ms += debug::elapsed_ms(started);
            offset += misses.size() * bytes;
        }
        const auto started = std::chrono::steady_clock::now();
        if (!misses.empty()) ggml_backend_synchronize(group.backend);
        stats.upload_ms += debug::elapsed_ms(started);
        for (const auto & miss : misses) group.expert_ids[miss.slot] = planned_ids[miss.slot];
        stats.expert_loads += misses.size();
        auto & mapped = group.mapped_ids; mapped.clear();
        for (auto id : ids) {
            const auto found = std::find(group.expert_ids.begin(), group.expert_ids.end(), id);
            mapped.push_back(static_cast<int32_t>(found - group.expert_ids.begin()));
        }
        stats.stage_ms += debug::elapsed_ms(stage_started);
        return mapped;
    }

    void stage_range(const std::vector<int32_t> & ids, size_t index, size_t base, ggml_backend_t copy) {
        const auto stage_started = std::chrono::steady_clock::now();
        auto & group = *groups.at(index);
        if (!pin_experts) throw std::logic_error("overlapped MoE staging requires pinned experts");
        if (base + ids.size() > group.expert_ids.size()) throw std::logic_error("overlapped MoE staging exceeds the cache");
        ++clock;
        auto & misses = group.misses; misses.clear();
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto id = ids[i];
            const auto slot = base + i;
            if (id < 0 || static_cast<size_t>(id) >= group.required.size()) throw std::runtime_error("MoE expert routing ID out of range");
            group.last_used[slot] = clock;
            if (group.expert_ids[slot] == id) { ++stats.cache_hits; continue; }
            // One slot per expert: a stale copy elsewhere would make later lookups ambiguous.
            for (auto & cached : group.expert_ids) if (cached == id) cached = -1;
            group.expert_ids[slot] = -1;  // finish_range publishes it once the copy has landed
            misses.push_back({id, slot});
        }
        const auto started = std::chrono::steady_clock::now();
        for (size_t p = 0; p < group.projections.size(); ++p) {
            const auto & projection = group.projections[p];
            const auto bytes = projection.expert_bytes;
            for (size_t begin = 0; begin < misses.size();) {
                size_t end = begin + 1;
                while (end < misses.size() && misses[end].slot == misses[end - 1].slot + 1 && misses[end].id == misses[end - 1].id + 1) ++end;
                ggml_backend_tensor_set_async(copy, group.tensors[p], projection.host_data + static_cast<size_t>(misses[begin].id) * bytes,
                    misses[begin].slot * bytes, (end - begin) * bytes);
                begin = end;
            }
        }
        stats.upload_ms += debug::elapsed_ms(started);
        stats.stage_ms += debug::elapsed_ms(stage_started);
    }

    void finish_range(size_t index) {
        auto & group = *groups.at(index);
        for (const auto & miss : group.misses) group.expert_ids[miss.slot] = miss.id;
        stats.expert_loads += group.misses.size();
        group.misses.clear();
    }

    std::function<std::unique_ptr<EvictionPolicy>(size_t)> eviction_factory;
    std::ifstream file;
    std::unique_ptr<GgufBankIndex> bank_index;  // the file mapped once; host banks and disk reads read from it
    int64_t host_slots = 0;
#if defined(__linux__)
    int reader = -1;
    ~Impl() { if (reader >= 0) close(reader); }
    std::vector<std::vector<std::byte>> scratch;
#else
    std::vector<std::ifstream> readers;
#endif
    bool pin_experts;
    size_t read_threads;
    ggml_backend_t host_buffer_backend;
    std::map<std::string, Projection> projections;
    std::vector<std::unique_ptr<Group>> groups;
    std::map<ggml_backend_t, std::unique_ptr<Staging>> host_staging;
    uint64_t clock = 0;
    uint64_t cache_epoch = 0;
    Statistics stats;
};

GgufBankIndex::GgufBankIndex(const std::filesystem::path & path) {
    ggml_context * tensors = nullptr;
    std::unique_ptr<gguf_context, HeaderDeleter> header(gguf_init_from_file(path.string().c_str(), {true, &tensors}));
    std::unique_ptr<ggml_context, ContextDeleter> context(tensors);
    if (!header || !context) throw std::runtime_error("cannot read expert GGUF header: " + path.string());
    const auto names = gguf_find_key(header.get(), "audiocpp.tensor_names");
    const auto count = gguf_get_n_tensors(header.get());
    if (names >= 0 && (gguf_get_kv_type(header.get(), names) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(header.get(), names) != GGUF_TYPE_STRING ||
        gguf_get_arr_n(header.get(), names) != static_cast<size_t>(count))) {
        throw std::runtime_error("invalid expert GGUF logical names");
    }
    blob_ = io::read_binary_blob(path, true);
    for (int64_t i = 0; i < count; ++i) {
        const auto * physical = gguf_get_tensor_name(header.get(), i);
        const std::string name = names >= 0 ? gguf_get_arr_str(header.get(), names, i) : physical;
        const auto * tensor = ggml_get_tensor(context.get(), physical);
        if (tensor->ne[3] != 1) continue;
        const auto offset = gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), i);
        const auto bytes = gguf_get_tensor_size(header.get(), i);
        if (offset > blob_.size() || bytes > blob_.size() - offset) throw std::runtime_error("truncated expert tensor: " + name);
        const auto expert_bytes = ggml_row_size(tensor->type, tensor->ne[0]) * tensor->ne[1];
        if (bytes != expert_bytes * tensor->ne[2]) throw std::runtime_error("invalid expert bank size: " + name);
        if (!banks_.emplace(name, Bank{tensor->type, tensor->ne[0], tensor->ne[1], tensor->ne[2],
            static_cast<size_t>(offset), static_cast<size_t>(expert_bytes)}).second) throw std::runtime_error("duplicate expert bank: " + name);
    }
}

// Wraps native expert bytes (in a mapping or a host copy) as a CPU weight tensor without copying them.
ggml_tensor * wrap_host_bank(ggml_context * context, ggml_type type, int64_t input, int64_t output, int64_t experts,
    const std::byte * data, std::vector<ViewBuffer> & views) {
    auto * tensor = ggml_new_tensor_3d(context, type, input, output, experts);
    if (!tensor) throw std::runtime_error("cannot allocate host expert tensor");
    ViewBuffer buffer(ggml_backend_cpu_buffer_from_ptr(const_cast<std::byte *>(data), ggml_nbytes(tensor)));
    if (!buffer) throw std::runtime_error("cannot wrap native host expert weights");
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (ggml_backend_tensor_alloc(buffer.get(), tensor, const_cast<std::byte *>(data)) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("cannot bind native host expert weights");
    ggml_set_param(tensor);
    views.push_back(std::move(buffer));
    return tensor;
}

class MappedBanks::Impl {
public:
    explicit Impl(const std::filesystem::path & path) : index(path) {
        context.reset(ggml_init({index.banks().size() * ggml_tensor_overhead() + 1024, nullptr, true}));
        if (!context) throw std::runtime_error("cannot allocate expert view metadata");
    }
    ~Impl() { views.clear(); }
    GgufBankIndex index;
    std::unique_ptr<ggml_context, ContextDeleter> context;
    std::vector<ViewBuffer> views;
    size_t bytes = 0;
};

MappedBanks::MappedBanks(const std::filesystem::path & gguf_path) : impl_(std::make_unique<Impl>(gguf_path)) {}
MappedBanks::~MappedBanks() = default;

ggml_tensor * MappedBanks::view(const std::string & name, const std::vector<int64_t> & shape) {
    const auto * bank = impl_->index.find(name);
    if (!bank || shape.size() != 3 || bank->experts != shape[0] || bank->output != shape[1] || bank->input != shape[2]) return nullptr;
    auto * tensor = wrap_host_bank(impl_->context.get(), bank->type, bank->input, bank->output, bank->experts,
        impl_->index.blob().data() + bank->offset, impl_->views);
    ggml_set_name(tensor, name.c_str());
    impl_->bytes += ggml_nbytes(tensor);
    return tensor;
}

size_t MappedBanks::viewed_bytes() const noexcept { return impl_->bytes; }

ExpertStorage::ExpertStorage(const std::filesystem::path & path, bool pin_experts, size_t read_threads,
    ggml_backend_t host_buffer_backend,
    std::function<std::unique_ptr<EvictionPolicy>(size_t)> eviction, int64_t host_slots, bool pread_experts)
    : impl_(std::make_unique<Impl>(path, pin_experts, read_threads, host_buffer_backend, std::move(eviction))) {
    if (pread_experts) {
#if defined(__APPLE__)
        if (pin_experts || host_slots)
            throw std::invalid_argument("MoE pread is incompatible with pinned experts or a host cache");
        impl_->positional = std::make_unique<AppleExpertReader>(path);
#else
        throw std::invalid_argument("MoE pread is only available on Apple platforms");
#endif
    }
    impl_->host_slots = host_slots;
    if (host_slots) {
#if defined(__linux__)
        impl_->reader = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (impl_->reader < 0) throw std::runtime_error("cannot open MoE host cache reader");
        impl_->scratch.resize(read_threads);
#else
        for (size_t i = 0; i < read_threads; ++i) {
            impl_->readers.emplace_back(path, std::ios::binary);
            if (!impl_->readers.back()) throw std::runtime_error("cannot open MoE host cache reader");
        }
#endif
    }
}

ExpertStorage::~ExpertStorage() {
    if (impl_->host_slots) {
        debug::timing_log_scalar("disk_experts.host_hits", impl_->stats.host_hits);
        debug::timing_log_scalar("disk_experts.host_misses", impl_->stats.host_misses);
        debug::timing_log_scalar("disk_experts.host_evictions", impl_->stats.host_evictions);
    }
    debug::timing_log_scalar("disk_experts.bytes_read", impl_->stats.bytes_read);
    debug::timing_log_scalar("disk_experts.expert_loads", impl_->stats.expert_loads);
    debug::timing_log_scalar("disk_experts.cache_hits", impl_->stats.cache_hits);
    debug::timing_log_scalar("disk_experts.buffer_mb", double(impl_->stats.buffer_bytes) / (1024 * 1024));
    debug::timing_log_scalar("disk_experts.host_buffer_mb", double(impl_->stats.host_buffer_bytes) / (1024 * 1024));
    debug::timing_log_scalar("disk_experts.read_ms", impl_->stats.read_ms);
    debug::timing_log_scalar("disk_experts.upload_ms", impl_->stats.upload_ms);
    debug::timing_log_scalar("disk_experts.stage_ms", impl_->stats.stage_ms);
}

size_t ExpertStorage::add_group(const std::vector<std::string> & names, ggml_backend_t backend, int64_t slots) {
    if (names.empty() || !backend || slots <= 0) throw std::runtime_error("disk expert group requires projections, backend and positive capacity");
    auto group = std::make_unique<Impl::Group>();
    group->backend = backend;
    group->context.reset(ggml_init({names.size() * ggml_tensor_overhead() + 1024, nullptr, true}));
    if (!group->context) throw std::runtime_error("cannot allocate disk expert tensor context");
    for (const auto & name : names) {
        const auto entry = impl_->projections.find(name);
        if (entry == impl_->projections.end()) throw std::runtime_error("GGUF expert bank not found: " + name);
        const auto & p = entry->second;
        if (slots > p.experts || (!group->projections.empty() && p.experts != group->projections.front().experts))
            throw std::runtime_error("disk expert group has inconsistent expert counts or capacity");
        group->projections.push_back(p);
        auto * tensor = ggml_new_tensor_3d(group->context.get(), p.type, p.input, p.output, slots);
        ggml_set_name(tensor, name.c_str());
        ggml_set_param(tensor);
        group->tensors.push_back(tensor);
    }
    group->buffer = ggml_backend_alloc_ctx_tensors(group->context.get(), backend);
    if (!group->buffer) throw std::runtime_error("cannot allocate disk expert cache");
    ggml_backend_buffer_set_usage(group->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    // Unoccupied slots are valid zero weights for padded batched expert work.
    ggml_backend_buffer_clear(group->buffer, 0);
    group->expert_ids.assign(static_cast<size_t>(slots), -1);
    group->last_used.assign(static_cast<size_t>(slots), 0);
    group->candidates.reserve(static_cast<size_t>(slots));
    group->required.resize(static_cast<size_t>(group->projections.front().experts));
    group->planned_ids.resize(static_cast<size_t>(slots));
    group->mapped_ids.reserve(static_cast<size_t>(slots));
    group->misses.reserve(static_cast<size_t>(slots));
    group->eviction = impl_->eviction_factory(static_cast<size_t>(group->projections.front().experts));
    auto stats = impl_->stats;
    std::unique_ptr<Impl::Staging> replacement_staging;
    const auto staging = impl_->host_staging.find(backend);
    if (impl_->host_slots) {
        const auto count = impl_->host_slots;
        if (count < slots || count > group->projections.front().experts)
            throw std::invalid_argument("moe_host_expert_cache_size must be between the backend slot count and expert count");
        group->host = std::make_unique<Impl::HostCache>();
        group->host->ids.assign(count, -1);
        group->host->slots.assign(group->required.size(), -1);
        group->host->used.resize(count);
        group->host->requested.reserve(slots);
        group->host->loads.reserve(count);
    }
    if (impl_->pin_experts || group->host) {
        const auto provider = impl_->host_buffer_backend ? impl_->host_buffer_backend : backend;
        auto host_type = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(provider));
        if (group->host && !host_type) host_type = ggml_backend_cpu_buffer_type();
        if (!host_type) throw std::runtime_error("pinned experts require a backend with pinned host buffers");
        size_t host_bytes = 0;
        for (const auto & projection : group->projections) host_bytes += projection.expert_bytes * (group->host ? impl_->host_slots : projection.experts);
        group->host_buffer = ggml_backend_buft_alloc_buffer(host_type, host_bytes);
        if (!group->host_buffer || ggml_backend_buffer_get_type(group->host_buffer) != host_type)
            throw std::runtime_error("cannot allocate pinned host expert banks");
        if (stats.host_buffer_bytes == 0)
            debug::trace_log_scalar("disk_experts.host_buffer_type", ggml_backend_buft_name(host_type));
        auto * data = static_cast<std::byte *>(ggml_backend_buffer_get_base(group->host_buffer));
        const auto started = std::chrono::steady_clock::now();
        for (auto & projection : group->projections) {
            if (group->host) {
                projection.host_data = data;
                data += projection.expert_bytes * impl_->host_slots;
                continue;
            }
            const auto bytes = projection.expert_bytes * projection.experts;
            std::memcpy(data, impl_->bank_index->blob().data() + projection.offset, bytes);
            projection.host_data = data;
            data += bytes;
            stats.bytes_read += bytes;
            impl_->bank_index->blob().discard_range(projection.offset, bytes);
        }
        stats.read_ms += debug::elapsed_ms(started);
        stats.host_buffer_bytes += ggml_backend_buffer_get_size(group->host_buffer);
    } else {
        size_t staging_bytes = 0;
        for (const auto & projection : group->projections) staging_bytes += projection.expert_bytes * slots;
        if (staging == impl_->host_staging.end() || staging->second->capacity < staging_bytes) {
            auto buffer = std::make_unique<Impl::Staging>();
            const auto host_type = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            if (host_type) {
                buffer->buffer = ggml_backend_buft_alloc_buffer(host_type, staging_bytes);
                if (!buffer->buffer || ggml_backend_buffer_get_type(buffer->buffer) != host_type)
                    throw std::runtime_error("cannot allocate pinned expert upload staging buffer");
            } else {
                // Backends without pinned host buffers use ordinary host staging.
                buffer->bytes.resize(staging_bytes);
            }
            buffer->capacity = staging_bytes;
            replacement_staging = std::move(buffer);
            debug::trace_log_scalar("disk_experts.staging_backend", ggml_backend_name(backend));
            debug::trace_log_scalar("disk_experts.staging_type", host_type ? ggml_backend_buft_name(host_type) : "host");
            debug::timing_log_scalar("disk_experts.staging_mb", double(staging_bytes) / (1024 * 1024));
        }
    }
    stats.buffer_bytes += ggml_backend_buffer_get_size(group->buffer);
    const auto index = impl_->groups.size();
    // Allocate publication nodes and vector capacity before changing live state.
    // The default map allocators match, so node insertion allocates nothing;
    // string/pointer comparison and the reserved unique_ptr moves cannot throw.
    decltype(impl_->host_staging) prepared_staging;
    if (replacement_staging && staging == impl_->host_staging.end())
        prepared_staging.emplace(backend, std::move(replacement_staging));
    impl_->groups.reserve(index + 1);

    if (!prepared_staging.empty())
        impl_->host_staging.insert(prepared_staging.extract(prepared_staging.begin()));
    else if (replacement_staging)
        staging->second = std::move(replacement_staging);
    impl_->groups.push_back(std::move(group));
    impl_->stats = stats;
    return index;
}

ggml_backend_t ExpertStorage::group_backend(size_t group) const {
    return impl_->groups.at(group)->backend;
}

TensorValue ExpertStorage::tensor(size_t group, size_t projection) const {
    auto * tensor = impl_->groups.at(group)->tensors.at(projection);
    return wrap_tensor(tensor, TensorShape::from_dims({tensor->ne[2], tensor->ne[1], tensor->ne[0]}), tensor->type);
}

TensorValue ExpertStorage::host_tensor(size_t index, const ggml_tensor * device_tensor) {
    auto & group = *impl_->groups.at(index);
    const auto found = std::find(group.tensors.begin(), group.tensors.end(), device_tensor);
    if (found == group.tensors.end()) throw std::invalid_argument("expert tensor does not belong to this cache group");
    if (!group.host_context) {
        std::unique_ptr<ggml_context, ContextDeleter> context(
            ggml_init({group.projections.size() * ggml_tensor_overhead() + 1024, nullptr, true}));
        if (!context) throw std::runtime_error("cannot allocate host expert tensor metadata");
        std::vector<ggml_tensor *> tensors;
        std::vector<ViewBuffer> views;
        tensors.reserve(group.projections.size());
        views.reserve(group.projections.size());
        for (const auto & projection : group.projections) {
            const auto * data = projection.host_data ? projection.host_data : impl_->bank_index->blob().data() + projection.offset;
            tensors.push_back(wrap_host_bank(context.get(), projection.type, projection.input, projection.output,
                group.host ? impl_->host_slots : projection.experts, data, views));
        }
        group.host_tensors = std::move(tensors);
        group.host_views = std::move(views);
        group.host_context = std::move(context);
    }
    auto * tensor = group.host_tensors.at(static_cast<size_t>(found - group.tensors.begin()));
    return wrap_tensor(tensor, TensorShape::from_dims({tensor->ne[2], tensor->ne[1], tensor->ne[0]}), tensor->type);
}

const std::vector<int32_t> & ExpertStorage::cached_experts(size_t group) const {
    return impl_->groups.at(group)->expert_ids;
}

uint64_t ExpertStorage::cache_epoch() const {
    return impl_->cache_epoch;
}

const std::vector<int32_t> & ExpertStorage::stage(size_t group, const std::vector<int32_t> & expert_ids) {
    return impl_->stage(expert_ids, group);
}

size_t ExpertStorage::host_capacity() const noexcept { return impl_->host_slots; }

const std::vector<int32_t> & ExpertStorage::stage_host(size_t index, const std::vector<int32_t> & ids) {
    return impl_->fill_host(*impl_->groups.at(index), ids);
}

void ExpertStorage::stage_range(size_t group, const std::vector<int32_t> & expert_ids, size_t base, ggml_backend_t copy) {
    impl_->stage_range(expert_ids, group, base, copy);
}

void ExpertStorage::finish_range(size_t group) { impl_->finish_range(group); }

bool ExpertStorage::pinned() const noexcept { return impl_->pin_experts; }

void ExpertStorage::invalidate_cache() {
    ++impl_->cache_epoch;
    for (auto & group : impl_->groups) {
        std::fill(group->expert_ids.begin(), group->expert_ids.end(), -1);
        if (group->host) {
            auto & host = *group->host;
            std::fill(host.ids.begin(), host.ids.end(), -1);
            std::fill(host.slots.begin(), host.slots.end(), -1);
            std::fill(host.used.begin(), host.used.end(), 0);
        }
        std::fill(group->last_used.begin(), group->last_used.end(), 0);
    }
    impl_->clock = 0;
    event({PolicyEvent::CacheInvalidated, 0, impl_->cache_epoch});
}

ExpertStorage::Statistics ExpertStorage::statistics() const noexcept { return impl_->stats; }

size_t ExpertStorage::expert_bytes(size_t group) const {
    size_t bytes = 0;
    for (const auto & projection : impl_->groups.at(group)->projections) bytes += projection.expert_bytes;
    return bytes;
}
void ExpertStorage::accessed(size_t group, int32_t expert, size_t assignments) {
    auto & entry = *impl_->groups.at(group);
    entry.eviction->accessed({expert, assignments}, {group, impl_->cache_epoch, entry.expert_ids});
}
void ExpertStorage::event(size_t group, const PolicyNotification & notification) {
    auto & entry = *impl_->groups.at(group);
    entry.eviction->event(notification, {group, impl_->cache_epoch, entry.expert_ids});
}
void ExpertStorage::event(const PolicyNotification & notification) {
    for (size_t group = 0; group < impl_->groups.size(); ++group) event(group, notification);
}
} // namespace engine::moe::detail
