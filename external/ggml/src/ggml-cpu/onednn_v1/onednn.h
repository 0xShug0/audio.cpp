#pragma once

#include "ggml-backend.h"
#include "ggml-cpu.h"

struct ggml_cpu_onednn;
struct ggml_cpu_onednn_plan;

bool ggml_cpu_onednn_available();
ggml_cpu_onednn * ggml_cpu_onednn_create(const char * params);
void ggml_cpu_onednn_free(ggml_cpu_onednn * impl);
ggml_cpu_onednn_plan * ggml_cpu_onednn_plan_create(ggml_cpu_onednn * impl, const ggml_cgraph * graph,
    int threads, ggml_threadpool_t pool, ggml_abort_callback abort, void * abort_data, bool use_ref);
void ggml_cpu_onednn_plan_free(ggml_cpu_onednn_plan * plan);
ggml_status ggml_cpu_onednn_plan_compute(ggml_cpu_onednn_plan * plan);
ggml_status ggml_cpu_onednn_compute(ggml_cpu_onednn * impl, ggml_cgraph * graph,
    int threads, ggml_threadpool_t pool, ggml_abort_callback abort, void * abort_data, bool use_ref);
uint64_t ggml_cpu_onednn_executions(const ggml_cpu_onednn * impl, ggml_op op);
