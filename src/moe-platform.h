#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <fcntl.h>
#include <io.h>
#include <malloc.h>
#include <process.h>
#include <sys/stat.h>
#include <windows.h>

using moe_off_t = std::int64_t;
using moe_ssize_t = int;

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

#ifndef O_RDONLY
#define O_RDONLY _O_RDONLY
#endif

#ifndef POSIX_FADV_RANDOM
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4
#endif

#define MOE_MAP_FAILED reinterpret_cast<void *>(static_cast<std::intptr_t>(-1))

inline std::mutex & moe_pread_mutex() {
    static std::mutex mutex;
    return mutex;
}

static inline int moe_open(const char * path, int flags) {
    return _wopen(std::filesystem::u8path(path).c_str(), flags | _O_BINARY);
}

static inline int moe_close(int fd) {
    return _close(fd);
}

static inline moe_ssize_t moe_read(int fd, void * dst, size_t size) {
    return _read(fd, dst, (unsigned int) std::min(size, (size_t) INT_MAX));
}

static inline moe_ssize_t moe_pread(int fd, void * dst, size_t size, moe_off_t offset) {
    std::lock_guard<std::mutex> lock(moe_pread_mutex());
    const __int64 current = _lseeki64(fd, 0, SEEK_CUR);
    if (current < 0 || _lseeki64(fd, offset, SEEK_SET) < 0) return -1;
    const int result = _read(fd, dst, (unsigned int) std::min(size, (size_t) INT_MAX));
    _lseeki64(fd, current, SEEK_SET);
    return result;
}

static inline int moe_aligned_alloc(void ** ptr, size_t alignment, size_t size) {
    *ptr = _aligned_malloc(size, alignment);
    return *ptr ? 0 : ENOMEM;
}

static inline void moe_aligned_free(void * ptr) {
    _aligned_free(ptr);
}

static inline int moe_fileno(FILE * file) {
    return _fileno(file);
}

static inline bool moe_file_size(int fd, std::uint64_t & size) {
    struct _stat64 info;
    if (_fstat64(fd, &info) != 0 || info.st_size < 0) return false;
    size = (std::uint64_t) info.st_size;
    return true;
}

static inline void * moe_mmap(void *, size_t size, bool write, int fd, moe_off_t offset) {
    if (fd < 0) return VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    const std::intptr_t raw = _get_osfhandle(fd);
    if (raw == -1) return MOE_MAP_FAILED;
    const DWORD protect = write ? PAGE_READWRITE : PAGE_READONLY;
    const DWORD access = write ? FILE_MAP_WRITE : FILE_MAP_READ;
    HANDLE mapping = CreateFileMappingW(reinterpret_cast<HANDLE>(raw), nullptr, protect, 0, 0, nullptr);
    if (!mapping) return MOE_MAP_FAILED;
    void * result = MapViewOfFile(mapping, access, (DWORD) ((std::uint64_t) offset >> 32),
                                  (DWORD) offset, size);
    CloseHandle(mapping);
    return result ? result : MOE_MAP_FAILED;
}

static inline int moe_munmap(void * address, size_t) {
    MEMORY_BASIC_INFORMATION info;
    if (VirtualQuery(address, &info, sizeof(info)) == 0) return -1;
    return info.Type == MEM_MAPPED ? !UnmapViewOfFile(address) : !VirtualFree(address, 0, MEM_RELEASE);
}

static inline int moe_file_advise(int, moe_off_t, moe_off_t, int advice) {
    return advice == POSIX_FADV_RANDOM ? 0 : ENOTSUP;
}

static inline int moe_readahead(int, moe_off_t, size_t) {
    return ENOTSUP;
}

static inline size_t moe_page_size() {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return (size_t) info.dwPageSize;
}

static inline int moe_getpid() {
    return _getpid();
}

static inline void * moe_dynamic_symbol(const char * name) {
    (void) name;
    return nullptr;
}

static inline double moe_now_s() {
    static const double scale = []() {
        LARGE_INTEGER frequency;
        QueryPerformanceFrequency(&frequency);
        return 1.0 / (double) frequency.QuadPart;
    }();
    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);
    return (double) counter.QuadPart * scale;
}

#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

using moe_off_t = off_t;
using moe_ssize_t = ssize_t;

#define MOE_MAP_FAILED MAP_FAILED

static inline int moe_open(const char * path, int flags) {
    return ::open(path, flags);
}

static inline int moe_close(int fd) {
    return ::close(fd);
}

static inline moe_ssize_t moe_read(int fd, void * dst, size_t size) {
    return ::read(fd, dst, size);
}

static inline moe_ssize_t moe_pread(int fd, void * dst, size_t size, moe_off_t offset) {
    return ::pread(fd, dst, size, offset);
}

static inline int moe_aligned_alloc(void ** ptr, size_t alignment, size_t size) {
    return ::posix_memalign(ptr, alignment, size);
}

static inline void moe_aligned_free(void * ptr) {
    std::free(ptr);
}

static inline int moe_fileno(FILE * file) {
    return ::fileno(file);
}

static inline bool moe_file_size(int fd, std::uint64_t & size) {
    struct stat info;
    if (fstat(fd, &info) != 0 || info.st_size < 0) return false;
    size = (std::uint64_t) info.st_size;
    return true;
}

static inline void * moe_mmap(void * address, size_t size, bool write, int fd, moe_off_t offset) {
    return ::mmap(address, size, PROT_READ | (write ? PROT_WRITE : 0),
                  fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED, fd, offset);
}

static inline int moe_munmap(void * address, size_t size) {
    return ::munmap(address, size);
}

static inline int moe_file_advise(int fd, moe_off_t offset, moe_off_t size, int advice) {
    return ::posix_fadvise(fd, offset, size, advice);
}

static inline int moe_readahead(int fd, moe_off_t offset, size_t size) {
    return ::readahead(fd, offset, size);
}

static inline size_t moe_page_size() {
    return (size_t) sysconf(_SC_PAGESIZE);
}

static inline int moe_getpid() {
    return (int) ::getpid();
}

static inline void * moe_dynamic_symbol(const char * name) {
    return ::dlsym(RTLD_DEFAULT, name);
}

static inline double moe_now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif

static inline bool moe_atomic_compare_exchange_u32(volatile std::uint32_t * ptr, std::uint32_t * expected,
        std::uint32_t desired) {
#ifdef _WIN32
    const std::uint32_t observed = (std::uint32_t) InterlockedCompareExchange(
            reinterpret_cast<volatile LONG *>(ptr), (LONG) desired, (LONG) *expected);
    if (observed == *expected) return true;
    *expected = observed;
    return false;
#else
    return __atomic_compare_exchange_n(ptr, expected, desired, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
#endif
}
