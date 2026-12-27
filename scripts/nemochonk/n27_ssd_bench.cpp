// N27 P3: Read-only O_DIRECT io_uring benchmark on real NNS1 sidecar to measure
// effective bandwidth, IOPS, and latency across block sizes and selective down-projection patterns.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <liburing.h>
#include <random>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static uint64_t now_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

struct req_spec {
    uint64_t off;
    uint32_t len;
};

static void run_pattern(int fd, char * buf, size_t buf_sz, size_t file_sz,
                        const char * label, uint32_t req_len, int reqs_per_exp, int qd,
                        int n_experts, std::mt19937_64 & rng) {
    const uint64_t max_off = (file_sz - 4096) - req_len;
    const uint64_t n_pages = max_off / 4096;
    const int n_total = n_experts * reqs_per_exp;
    std::vector<req_spec> specs(n_total);
    // Spread across the whole NNS1 file (real cold random access)
    for (int i = 0; i < n_total; ++i) {
        const uint64_t pg = rng() % n_pages;
        specs[i].off = 4096ULL + pg * 4096ULL;
        specs[i].len = req_len;
    }

    struct io_uring ring{};
    if (io_uring_queue_init(std::max(qd, 16), &ring, 0) != 0) {
        std::fprintf(stderr, "io_uring_queue_init failed\n");
        std::exit(1);
    }

    // Warmup 16 reqs
    const int warm = std::min(16, n_total);
    for (int i = 0; i < warm; ++i) {
        struct io_uring_sqe * sqe = io_uring_get_sqe(&ring);
        io_uring_prep_read(sqe, fd, buf + (size_t(i % qd) * req_len) % (buf_sz - req_len + 1), req_len, specs[i].off);
        io_uring_sqe_set_data64(sqe, uint64_t(i));
    }
    io_uring_submit(&ring);
    for (int i = 0; i < warm; ++i) {
        struct io_uring_cqe * cqe = nullptr;
        io_uring_wait_cqe(&ring, &cqe);
        io_uring_cqe_seen(&ring, cqe);
    }

    int next_sub = 0;
    int done = 0;
    int inflight = 0;
    const size_t max_slot = std::max<size_t>(1, buf_sz / req_len);
    std::vector<int> free_slots;
    for (int s = 0; s < int(std::min<size_t>(max_slot, qd)); ++s) free_slots.push_back(s);

    const uint64_t t0 = now_ns();
    while (done < n_total) {
        while (next_sub < n_total && inflight < qd && !free_slots.empty()) {
            const int sl = free_slots.back();
            free_slots.pop_back();
            struct io_uring_sqe * sqe = io_uring_get_sqe(&ring);
            if (!sqe) break;
            io_uring_prep_read(sqe, fd, buf + size_t(sl) * req_len, req_len, specs[next_sub].off);
            io_uring_sqe_set_data64(sqe, uint64_t(sl));
            ++next_sub;
            ++inflight;
        }
        io_uring_submit(&ring);
        struct io_uring_cqe * cqe = nullptr;
        if (io_uring_wait_cqe(&ring, &cqe) != 0) {
            std::perror("wait_cqe");
            std::exit(1);
        }
        do {
            if (cqe->res != int(req_len)) {
                std::fprintf(stderr, "short read %s: res=%d exp=%u\n", label, cqe->res, req_len);
                std::exit(1);
            }
            const int sl = int(io_uring_cqe_get_data64(cqe));
            free_slots.push_back(sl);
            --inflight;
            ++done;
            io_uring_cqe_seen(&ring, cqe);
        } while (io_uring_peek_cqe(&ring, &cqe) == 0);
    }
    const uint64_t t1 = now_ns();
    io_uring_queue_exit(&ring);

    const double secs = double(t1 - t0) / 1e9;
    const double total_bytes = double(n_total) * double(req_len);
    const double gb_s = total_bytes / secs / 1e9;
    const double iops = double(n_total) / secs;
    const double us_per_exp = secs * 1e6 / double(n_experts);
    const double kb_per_exp = double(reqs_per_exp) * double(req_len) / 1024.0;
    std::printf("%-24s req=%7u B  n/exp=%2d  qd=%2d | %6.1f KiB/exp | %6.3f GB/s | %8.0f IOPS | %7.1f us/exp\n",
                label, req_len, reqs_per_exp, qd, kb_per_exp, gb_s, iops, us_per_exp);
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <nemochonk_experts.nss>\n", argv[0]);
        return 1;
    }
    int fd = ::open(argv[1], O_RDONLY | O_DIRECT);
    if (fd < 0) {
        std::perror("open O_DIRECT");
        return 1;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        std::perror("fstat");
        return 1;
    }
    const size_t file_sz = size_t(st.st_size);
    const size_t buf_sz = 128ULL * 1024 * 1024;
    void * raw_buf = nullptr;
    if (posix_memalign(&raw_buf, 4096, buf_sz) != 0) {
        std::perror("posix_memalign");
        return 1;
    }
    char * buf = static_cast<char *>(raw_buf);
    std::mt19937_64 rng(2703);

    std::printf("=== Block-size sweep (O_DIRECT io_uring, read-only on NNS1 %.1f GB) ===\n", double(file_sz) / 1e9);
    for (uint32_t bs : {4096u, 8192u, 16384u, 32768u, 65536u, 131072u, 262144u, 524288u, 1671168u, 3342336u}) {
        const int n_exp = (bs >= 524288u) ? 64 : 256;
        for (int qd : {1, 4, 16}) {
            if (bs >= 1671168u && qd == 16) continue;
            run_pattern(fd, buf, buf_sz, file_sz, "bs_sweep", bs, 1, qd, n_exp, rng);
        }
    }

    std::printf("\n=== Realistic selective W_down patterns per expert ===\n");
    for (int qd : {4, 16, 32}) {
        run_pattern(fd, buf, buf_sz, file_sz, "full_pair_1x3.19M",   3342336u, 1,  std::min(qd, 16), 32, rng);
        run_pattern(fd, buf, buf_sz, file_sz, "full_down_1x1.59M",   1671168u, 1,  std::min(qd, 16), 32, rng);
        run_pattern(fd, buf, buf_sz, file_sz, "freq_oo_g0_50x20K",   20480u,   50, qd, 32, rng);
        run_pattern(fd, buf, buf_sz, file_sz, "freq_oo_g4_9x144K",   147456u,  9,  qd, 32, rng);
        run_pattern(fd, buf, buf_sz, file_sz, "keep50_g0_33x8K",     8192u,    33, qd, 64, rng);
        run_pattern(fd, buf, buf_sz, file_sz, "keep50_g4_8x56K",     57344u,   8,  qd, 64, rng);
        run_pattern(fd, buf, buf_sz, file_sz, "keep75_g0_13x4K",     4096u,    13, qd, 64, rng);
        run_pattern(fd, buf, buf_sz, file_sz, "keep75_g4_5x28K",     28672u,   5,  qd, 64, rng);
    }

    free(raw_buf);
    ::close(fd);
    return 0;
}
