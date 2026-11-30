#pragma once

#ifdef _WIN32
#include <cerrno>
#include <cstdint>

struct io_uring {};
struct io_uring_sqe {
    std::uint64_t user_data = 0;
    std::uint8_t flags = 0;
    std::uint16_t ioprio = 0;
};
struct io_uring_cqe {
    std::uint64_t user_data = 0;
    std::int32_t res = 0;
};

#define IOSQE_ASYNC 1
#define IOPRIO_CLASS_IDLE 3
#define IOPRIO_PRIO_VALUE(class, data) (((class) << 13) | (data))

static inline int io_uring_queue_init(unsigned, io_uring *, unsigned) { return -ENOSYS; }
static inline void io_uring_queue_exit(io_uring *) {}
static inline io_uring_sqe * io_uring_get_sqe(io_uring *) { return nullptr; }
static inline int io_uring_submit(io_uring *) { return -ENOSYS; }
static inline int io_uring_peek_cqe(io_uring *, io_uring_cqe **) { return -ENOSYS; }
static inline int io_uring_wait_cqe(io_uring *, io_uring_cqe **) { return -ENOSYS; }
static inline void io_uring_cqe_seen(io_uring *, io_uring_cqe *) {}
static inline void io_uring_prep_read(io_uring_sqe *, int, void *, unsigned, std::uint64_t) {}
static inline void io_uring_prep_cancel64(io_uring_sqe *, std::uint64_t, int) {}
static inline void io_uring_sqe_set_data(io_uring_sqe * sqe, void * data) { sqe->user_data = (std::uint64_t) (std::uintptr_t) data; }
static inline void io_uring_sqe_set_data64(io_uring_sqe * sqe, std::uint64_t data) { sqe->user_data = data; }
static inline void * io_uring_cqe_get_data(const io_uring_cqe * cqe) { return (void *) (std::uintptr_t) cqe->user_data; }
static inline std::uint64_t io_uring_cqe_get_data64(const io_uring_cqe * cqe) { return cqe->user_data; }

#else
#include <liburing.h>
#include <linux/ioprio.h>
#endif
