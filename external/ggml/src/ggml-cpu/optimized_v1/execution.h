#pragma once

#include "ggml-backend.h"
#include "ggml-cpu.h"

struct ggml_cpu_optimized;
struct ggml_cpu_optimized_plan;

bool ggml_cpu_optimized_available();
ggml_cpu_optimized * ggml_cpu_optimized_create(const char * params);
void ggml_cpu_optimized_free(ggml_cpu_optimized * impl);
ggml_cpu_optimized_plan * ggml_cpu_optimized_plan_create(ggml_cpu_optimized * impl, const ggml_cgraph * graph,
    int threads, ggml_threadpool_t pool, ggml_abort_callback abort, void * abort_data, bool use_ref);
void ggml_cpu_optimized_plan_free(ggml_cpu_optimized_plan * plan);
ggml_status ggml_cpu_optimized_plan_compute(ggml_cpu_optimized_plan * plan);
ggml_status ggml_cpu_optimized_compute(ggml_cpu_optimized * impl, ggml_cgraph * graph,
    int threads, ggml_threadpool_t pool, ggml_abort_callback abort, void * abort_data, bool use_ref);
uint64_t ggml_cpu_optimized_executions(const ggml_cpu_optimized * impl, ggml_op op);
ggml_backend_buffer_t ggml_cpu_optimized_alloc_weights(const ggml_cpu_optimized * impl,
    ggml_backend_t backend, ggml_context * ctx, ggml_tensor * const * weights, size_t count);
