// CUDA 13 activity collector for the single-process Nano timeline. Use with CUDA_INJECTION64_PATH.
#include <cupti.h>

#include <cstdlib>
#include <cstdio>
#include <cstdint>

static FILE * fp;
static void req(uint8_t ** buf, size_t * sz, size_t * n) {
    *sz = 2 * 1024 * 1024;
    *buf = (uint8_t *) malloc(*sz);
    if (!*buf) {
        abort();
    }
    *n = 0;
}

static void done(CUcontext ctx, uint32_t stream, uint8_t * buf, size_t, size_t n) {
    CUpti_Activity * r = nullptr;
    while (cuptiActivityGetNextRecord(buf, n, &r) == CUPTI_SUCCESS) {
        if (r->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto * k = (CUpti_ActivityKernel12 *) r;
            fprintf(fp, "%lu %lu K %u %.95s %u %u %dx%dx%d %dx%dx%d %u %d %d\n", k->start, k->end, k->streamId, k->name, k->correlationId, k->graphId, k->gridX, k->gridY, k->gridZ, k->blockX, k->blockY, k->blockZ, k->registersPerThread, k->staticSharedMemory, k->dynamicSharedMemory);
        } else if (r->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto * k = (CUpti_ActivityMemcpy6 *) r;
            fprintf(fp, "%lu %lu M%u %lu %u %u %u\n", k->start, k->end, k->copyKind, k->bytes, k->streamId, k->correlationId, k->graphId);
        } else if (r->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
            auto * k = (CUpti_ActivityAPI *) r;
            const char * name = nullptr;
            cuptiGetCallbackName(CUPTI_CB_DOMAIN_RUNTIME_API, k->cbid, &name);
            fprintf(fp, "%lu %lu A %u %s %u\n", k->start, k->end, k->threadId, name ? name : "?", k->correlationId);
        }
    }
    size_t drop = 0;
    cuptiActivityGetNumDroppedRecords(ctx, stream, &drop);
    if (drop) {
        fprintf(stderr, "dropped %zu\n", drop);
    }
    free(buf);
}

static void flush() {
    cuptiActivityFlushAll(0);
    fflush(fp);
}

extern "C" int InitializeInjection() {
    const char * path = getenv("CUP_OUT");
    if (!path) {
        return 0;
    }
    fp = fopen(path, "wx");
    if (!fp) {
        return 0;
    }
    setvbuf(fp, nullptr, _IOFBF, 1024 * 1024);
    if (cuptiActivityRegisterCallbacks(req, done) != CUPTI_SUCCESS) {
        fclose(fp);
        return 0;
    }
    int a = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    int b = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
    int c = getenv("N41_API") && atoi(getenv("N41_API")) ? cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME) : 0;
    fprintf(stderr, "cupti %d %d %d\n", a, b, c);
    atexit(flush);
    return a == 0 && b == 0 && c == 0;
}
