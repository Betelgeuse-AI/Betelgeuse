#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API void ggml_backend_cuda_set_tensor_copy_stream_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_copy_stream_record(ggml_backend_t backend);
GGML_BACKEND_API void ggml_backend_cuda_wait_copy_stream(ggml_backend_t backend);

struct ggml_cuda_prefill_stream_layer {
    int32_t il;
    int32_t slot;
    int32_t n_tensors;
    int64_t n_expert;
    const struct ggml_tensor * tensors[4];
    const void *               hosts[4];
    size_t                     expert_size[4];
    size_t                     total_bytes[4];
};

struct ggml_cuda_prefill_stream_plan {
    bool    selective;
    int32_t n_slots;
    int32_t n_layers;
    const struct ggml_cuda_prefill_stream_layer * layers;
    size_t  bytes_uploaded;
    size_t  dma_calls;
};

GGML_BACKEND_API void ggml_backend_cuda_set_prefill_stream_plan(ggml_backend_t backend, struct ggml_cuda_prefill_stream_plan * plan);

typedef void (*ggml_cuda_moe_slot_resolve_fn_t)(
    void * stream,
    const int32_t * topk,
    const int32_t * table,
    int32_t * out,
    int64_t nk,
    int64_t nt,
    size_t topk_nb0,
    size_t topk_nb1,
    size_t table_nb0,
    size_t out_nb0,
    size_t out_nb1,
    const int32_t * full,
    int64_t fnk,
    int64_t fnt,
    size_t full_nb1,
    const int32_t * look,
    int64_t lnk,
    const float * weights,
    size_t weights_nb0,
    size_t weights_nb1,
    const float * cur,
    size_t cur_nb0,
    size_t cur_nb1,
    int32_t il,
    int32_t n_exp,
    int32_t sentinel,
    int32_t op,
    int32_t count);

GGML_BACKEND_API void ggml_cuda_moe_slot_resolve_register(ggml_cuda_moe_slot_resolve_fn_t fn);

typedef bool (*ggml_cuda_moe_expert_pp_fetch_t)(
    void * stream, int layer, const int32_t * experts, int count,
    void * gate, size_t gate_stride, void * up, size_t up_stride, void * down, size_t down_stride);

GGML_BACKEND_API void ggml_cuda_moe_expert_pp_register(ggml_cuda_moe_expert_pp_fetch_t fetch);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
