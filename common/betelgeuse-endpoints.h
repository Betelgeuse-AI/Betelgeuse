#pragma once

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace betelgeuse_endpoints {

struct endpoint_record {
    std::string url;
    std::filesystem::path path;
};

inline std::filesystem::path directory() {
    return std::filesystem::temp_directory_path() / "betelgeuse" / "endpoints";
}

inline unsigned long process_id() {
#if defined(_WIN32)
    return static_cast<unsigned long>(GetCurrentProcessId());
#else
    return static_cast<unsigned long>(getpid());
#endif
}

inline std::vector<endpoint_record> read_all() {
    std::vector<endpoint_record> result;
    std::error_code ec;
    const auto dir = directory();
    if (!std::filesystem::is_directory(dir, ec)) return result;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->path().extension() != ".url") continue;
        std::ifstream input(it->path());
        std::string url;
        if (input && std::getline(input, url) && !url.empty()) result.push_back({std::move(url), it->path()});
    }
    return result;
}

class registration {
public:
    explicit registration(int port) {
        std::error_code ec;
        const auto dir = directory();
        std::filesystem::create_directories(dir, ec);
        if (ec) return;
#if !defined(_WIN32)
        std::filesystem::permissions(dir, std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::replace, ec);
#endif
        path_ = dir / (std::to_string(process_id()) + "-" + std::to_string(port) + ".url");
        const auto temp = path_.string() + ".tmp";
        std::filesystem::remove(path_, ec);
        std::ofstream output(temp, std::ios::trunc);
        if (!output) {
            path_.clear();
            return;
        }
        output << "http://127.0.0.1:" << port << '\n';
        output.close();
        std::filesystem::rename(temp, path_, ec);
        if (ec) path_.clear();
    }

    registration(const registration &) = delete;
    registration & operator=(const registration &) = delete;

    ~registration() {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
    }

private:
    std::filesystem::path path_;
};

} // namespace betelgeuse_endpoints
