#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// Check that the prefix has no external consumers except for its last node.
GGML_API bool ggml_backend_sched_can_fuse_prefix(const struct ggml_cgraph * graph, const enum ggml_op * ops, int count);

// A positive result consumes the host input and the first N graph nodes for this submission.
// Returning zero leaves both to the regular copy callback. Both callbacks use the same user data.
typedef int (*ggml_backend_sched_prefix_callback)(ggml_backend_t backend, const struct ggml_tensor * src,
        struct ggml_tensor * dst, struct ggml_cgraph * graph, void * user_data);
GGML_API void ggml_backend_sched_set_prefix_callback(ggml_backend_sched_t sched, ggml_backend_sched_prefix_callback callback);

#ifdef __cplusplus
}
#endif
