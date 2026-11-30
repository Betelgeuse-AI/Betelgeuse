#pragma once

#include "json.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace betelgeuse_profile {

inline std::string normalize_model_path(const std::string & model_path) {
    std::error_code ec;
    const auto path = std::filesystem::weakly_canonical(model_path, ec);
    return (ec ? std::filesystem::path(model_path).lexically_normal() : path).generic_string();
}

inline std::filesystem::path file_path() {
    std::filesystem::path root;
#if defined(_WIN32)
    if (const char * appdata = std::getenv("APPDATA")) {
        root = appdata;
    } else if (const char * home = std::getenv("USERPROFILE")) {
        root = std::filesystem::path(home) / "AppData" / "Roaming";
    }
#elif defined(__APPLE__)
    if (const char * home = std::getenv("HOME")) {
        root = std::filesystem::path(home) / "Library" / "Application Support";
    }
#else
    if (const char * xdg = std::getenv("XDG_CONFIG_HOME")) {
        root = xdg;
    } else if (const char * home = std::getenv("HOME")) {
        root = std::filesystem::path(home) / ".config";
    }
#endif
    if (root.empty()) {
        throw std::runtime_error("cannot resolve the Betelgeuse user configuration directory");
    }
    return root / "betelgeuse" / "server-profile.json";
}

inline bool method_is_supported(const std::string & method) {
    return method == "none" || method == "ngram-mod" || method == "draft-simple" ||
           method == "draft-mtp" || method == "draft-dflash" || method == "draft-dspark" ||
           method == "draft-eagle3" || method == "ngram-simple" || method == "ngram-map-k" ||
           method == "ngram-map-k4v" || method == "ngram-cache";
}

inline std::optional<std::string> read_method(const std::string & model_path) {
    try {
        const auto path = file_path();
        if (!std::filesystem::is_regular_file(path)) {
            return std::nullopt;
        }
        if (std::filesystem::file_size(path) > 4096) {
            return std::nullopt;
        }
        std::ifstream input(path);
        const std::string text(std::istreambuf_iterator<char>(input), {});
        const json config = json::parse(text);
        if (!config.is_object() || config.value("schema_version", 0) != 2 ||
                !config.contains("model_path") || !config["model_path"].is_string()) {
            return std::nullopt;
        }
        if (config["model_path"].get<std::string>() != normalize_model_path(model_path)) {
            return std::nullopt;
        }
        const std::string method = config.value("speculative_method", "");
        if (!method_is_supported(method)) {
            return std::nullopt;
        }
        return method;
    } catch (...) {
        return std::nullopt;
    }
}

inline void write_method(const std::string & method, const std::string & model_path) {
    static std::mutex write_mutex;
    const std::lock_guard<std::mutex> lock(write_mutex);
    if (!method_is_supported(method)) {
        throw std::invalid_argument("unsupported speculative method");
    }
    if (model_path.empty()) {
        throw std::invalid_argument("cannot save a profile without a loaded model path");
    }
    const auto path = file_path();
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
        throw std::runtime_error("cannot create Betelgeuse configuration directory: " + ec.message());
    }
    auto temp = path;
#if defined(_WIN32)
    temp += L".tmp";
#else
    temp += ".tmp";
#endif
    {
        std::ofstream output(temp, std::ios::trunc);
        if (!output) {
            throw std::runtime_error("cannot write the Betelgeuse startup profile");
        }
        output << json{{"schema_version", 2}, {"model_path", normalize_model_path(model_path)}, {"speculative_method", method}}.dump(2) << '\n';
        if (!output) {
            throw std::runtime_error("failed to write the Betelgeuse startup profile");
        }
    }
#if defined(_WIN32)
    if (!MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        ec = std::error_code((int) GetLastError(), std::system_category());
    }
#else
    std::filesystem::rename(temp, path, ec);
#endif
    if (ec) {
        const std::string message = ec.message();
        std::filesystem::remove(temp);
        throw std::runtime_error("cannot replace the Betelgeuse startup profile: " + message);
    }
}

} // namespace betelgeuse_profile
