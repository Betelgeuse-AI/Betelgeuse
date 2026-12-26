// N14 P4: Diagnosing Foxin 512GB NVMe O_DIRECT bandwidth on nemochonk_experts.nss (44.63 GiB)
// Compares:
//   1. Single-layer blk.3 vs 6 early layers (3..9) vs all-28 layers (same QD & size!)
//   2. 1 x 3.34 MiB SQE vs split 4x835K, 8x418K, 13x256K SQEs per expert!
//   3. QD=1, QD=2, QD=4, QD=8 (batch-submitted like multi-miss MoE layers!)
//   4. io_uring SQPOLL vs default vs multi-thread pread!
//   5. O_DIRECT vs buffered (posix_fadvise RANDOM) vs RWF_NOWAIT!
#include <fcntl.h>
#include <liburing.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

static constexpr size_t EXP_B = 3342336;
static constexpr size_t DATA_OFF = 4096;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void bench_uring(const char * label, int fd, const std::vector<size_t> & offs,
                        int qd, int splits, bool sqpoll, char * buf) {
    io_uring ring{};
    unsigned flags = sqpoll ? IORING_SETUP_SQPOLL : 0;
    int rc = io_uring_queue_init(std::max(64, qd * splits * 2), &ring, flags);
    if (rc < 0) { printf("  %-34s SKIP (rc=%d)\n", label, rc); return; }

    const size_t chunk = EXP_B / splits; // must be 4K aligned!
    std::vector<int> done_cnt(qd, 0);
    size_t issued = 0, completed = 0;
    int inflight_exp = 0;
    std::vector<int> free_slots;
    for (int i = qd - 1; i >= 0; --i) free_slots.push_back(i);

    double t0 = now_s();
    while (completed < offs.size()) {
        while (issued < offs.size() && !free_slots.empty()) {
            int s = free_slots.back(); free_slots.pop_back();
            done_cnt[s] = 0;
            size_t base_off = offs[issued++];
            for (int k = 0; k < splits; ++k) {
                auto * sqe = io_uring_get_sqe(&ring);
                size_t len = (k + 1 == splits) ? (EXP_B - k * chunk) : chunk;
                io_uring_prep_read(sqe, fd, buf + s * EXP_B + k * chunk, len, base_off + k * chunk);
                io_uring_sqe_set_data64(sqe, s);
            }
            inflight_exp++;
        }
        io_uring_submit(&ring);
        io_uring_cqe * cqe = nullptr;
        rc = io_uring_wait_cqe(&ring, &cqe);
        if (rc < 0) { fprintf(stderr, "wait err %d\n", rc); std::exit(1); }
        unsigned head, cnt = 0;
        io_uring_for_each_cqe(&ring, head, cqe) {
            int s = (int)io_uring_cqe_get_data64(cqe);
            if (cqe->res < 0) { fprintf(stderr, "read err %d\n", cqe->res); std::exit(1); }
            done_cnt[s]++;
            if (done_cnt[s] == splits) {
                free_slots.push_back(s);
                completed++;
                inflight_exp--;
            }
            cnt++;
        }
        io_uring_cq_advance(&ring, cnt);
    }
    double dt = now_s() - t0;
    double mb = offs.size() * EXP_B / 1e6;
    printf("  %-34s %6.2f MB in %5.1f ms  =>  %5.3f GB/s  (%5.2f ms/exp)\n",
           label, mb, dt * 1000.0, mb / (dt * 1000.0), dt * 1000.0 / offs.size());
    io_uring_queue_exit(&ring);
}

static void bench_pread_threads(const char * label, int fd, const std::vector<size_t> & offs, int nthr, char * buf) {
    std::atomic<size_t> idx{0};
    double t0 = now_s();
    std::vector<std::thread> ts;
    for (int t = 0; t < nthr; ++t) {
        ts.emplace_back([&, t] {
            for (;;) {
                size_t i = idx.fetch_add(1);
                if (i >= offs.size()) break;
                ssize_t r = pread(fd, buf + t * EXP_B, EXP_B, offs[i]);
                if (r != (ssize_t)EXP_B) { fprintf(stderr, "pread err %zd\n", r); std::exit(1); }
            }
        });
    }
    for (auto & th : ts) th.join();
    double dt = now_s() - t0;
    double mb = offs.size() * EXP_B / 1e6;
    printf("  %-34s %6.2f MB in %5.1f ms  =>  %5.3f GB/s  (%5.2f ms/exp)\n",
           label, mb, dt * 1000.0, mb / (dt * 1000.0), dt * 1000.0 / offs.size());
}

int main() {
    std::string path = std::string(getenv("HOME")) + "/bench/n10c/nemochonk_experts.nss";
    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open O_DIRECT"); return 1; }
    // Align buffer for O_DIRECT
    char * buf = nullptr;
    if (posix_memalign((void **)&buf, 4096, 16 * EXP_B) != 0) return 1;
    memset(buf, 0, 16 * EXP_B);

    std::mt19937_64 rng(42);
    auto make_offs = [&](int m0, int m1, int n) {
        std::vector<size_t> v;
        std::uniform_int_distribution<int> dm(m0, m1), de(0, 511);
        for (int i = 0; i < n; ++i) v.push_back(DATA_OFF + (size_t(dm(rng)) * 512 + de(rng)) * EXP_B);
        return v;
    };
    auto o_l0 = make_offs(0, 0, 160);
    auto o_e6 = make_offs(0, 5, 160);
    auto o_a28 = make_offs(0, 27, 256);

    // Note: EXP_B = 3342336 = 816 * 4096. Divisors of 816: 1, 2, 3, 4, 6, 8, 12, 16, 17!
    printf("=== Span effect (QD=1 vs QD=4, 1 SQE/exp, O_DIRECT) ===\n");
    bench_uring("blk.3 only (1.6G)   QD=1", fd, o_l0, 1, 1, false, buf);
    bench_uring("blk.3 only (1.6G)   QD=4", fd, o_l0, 4, 1, false, buf);
    bench_uring("early 6L   (9.6G)   QD=1", fd, o_e6, 1, 1, false, buf);
    bench_uring("early 6L   (9.6G)   QD=4", fd, o_e6, 4, 1, false, buf);
    bench_uring("all 28L    (44.6G)  QD=1", fd, o_a28, 1, 1, false, buf);
    bench_uring("all 28L    (44.6G)  QD=2", fd, o_a28, 2, 1, false, buf);
    bench_uring("all 28L    (44.6G)  QD=4", fd, o_a28, 4, 1, false, buf);
    bench_uring("all 28L    (44.6G)  QD=8", fd, o_a28, 8, 1, false, buf);

    printf("\n=== Split-SQE effect (all 28L, O_DIRECT) ===\n");
    bench_uring("all 28L QD=1 split=2 (1.67M)", fd, o_a28, 1, 2, false, buf);
    bench_uring("all 28L QD=1 split=4 (836K)", fd, o_a28, 1, 4, false, buf);
    bench_uring("all 28L QD=1 split=6 (557K)", fd, o_a28, 1, 6, false, buf);
    bench_uring("all 28L QD=1 split=12 (279K)", fd, o_a28, 1, 12, false, buf);
    bench_uring("all 28L QD=1 split=16 (209K)", fd, o_a28, 1, 16, false, buf);
    bench_uring("all 28L QD=4 split=4 (836K)", fd, o_a28, 4, 4, false, buf);
    bench_uring("all 28L QD=4 split=12 (279K)", fd, o_a28, 4, 12, false, buf);

    printf("\n=== SQPOLL & pread threads (all 28L, O_DIRECT) ===\n");
    bench_uring("all 28L QD=1 SQPOLL", fd, o_a28, 1, 1, true, buf);
    bench_uring("all 28L QD=4 SQPOLL", fd, o_a28, 4, 1, true, buf);
    bench_pread_threads("all 28L pread 1 thread", fd, o_a28, 1, buf);
    bench_pread_threads("all 28L pread 2 threads", fd, o_a28, 2, buf);
    bench_pread_threads("all 28L pread 4 threads", fd, o_a28, 4, buf);
    bench_pread_threads("all 28L pread 8 threads", fd, o_a28, 8, buf);

    // Also test SORTED-within-layer vs unsorted (all 28L)
    auto o_seq = o_a28; std::sort(o_seq.begin(), o_seq.end());
    printf("\n=== Order/physical locality (all 28L, O_DIRECT) ===\n");
    bench_uring("all 28L sorted QD=1", fd, o_seq, 1, 1, false, buf);
    bench_uring("all 28L sorted QD=4", fd, o_seq, 4, 1, false, buf);

    close(fd);
    free(buf);
    return 0;
}
