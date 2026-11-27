// CUDA 13.3 CUPTI injection library for the DSpark benchmark.
#include <cupti.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

std::mutex trace_mutex;
FILE * trace;

void check(CUptiResult result) {
    if (result == CUPTI_SUCCESS) {
        return;
    }
    const char * message = nullptr;
    cuptiGetResultString(result, &message);
    std::fprintf(stderr, "DSpark CUPTI: %s\n", message);
    std::abort();
}

void CUPTIAPI request(uint8_t ** buffer, size_t * size, size_t * max_records) {
    *size = 4 << 20;
    *buffer = static_cast<uint8_t *>(std::malloc(*size));
    *max_records = 0;
    if (!*buffer) {
        std::abort();
    }
}

void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t * buffer, size_t, size_t valid) {
    std::lock_guard<std::mutex> lock(trace_mutex);
    CUpti_Activity * record = nullptr;
    CUptiResult result;
    while ((result = cuptiActivityGetNextRecord(buffer, valid, &record)) == CUPTI_SUCCESS) {
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            continue;
        }
        const auto * k = reinterpret_cast<const CUpti_ActivityKernel12 *>(record);
        if (k->start && k->end >= k->start) {
            std::fprintf(trace, "%u\t%u\t%llu\t%llu\t%d\t%s\n", k->graphId, k->streamId,
                         (unsigned long long) k->start, (unsigned long long) k->end, k->gridX, k->name);
        }
    }
    if (result != CUPTI_ERROR_MAX_LIMIT_REACHED) {
        check(result);
    }
    size_t dropped;
    check(cuptiActivityGetNumDroppedRecords(context, stream, &dropped));
    if (dropped) {
        std::fprintf(stderr, "DSpark CUPTI dropped %zu records\n", dropped);
    }
    std::free(buffer);
}

void flush() {
    check(cuptiActivityFlushAll(0));
    std::fclose(trace);
}

} // namespace

extern "C" int InitializeInjection() {
    const char * path = std::getenv("INK2_CUPTI_TRACE");
    if (!path || !(trace = std::fopen(path, "w"))) {
        return 0;
    }
    std::atexit(flush);
    check(cuptiActivityRegisterCallbacks(request, complete));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    return 1;
}
