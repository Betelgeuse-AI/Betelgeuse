#include "json.h"
#include "httplib.h"
#include "betelgeuse-endpoints.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <conio.h>
#include <io.h>
#else
#include <sys/ioctl.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>
#endif

#ifndef BETELGEUSE_VERSION
#define BETELGEUSE_VERSION "0.10.1"
#endif

using json = common_json;

namespace {

volatile sig_atomic_t g_stop = 0;
volatile sig_atomic_t g_resized = 0;

void on_signal(int sig) {
#if !defined(_WIN32)
    if (sig == SIGWINCH) {
        g_resized = 1;
        return;
    }
#endif
    (void) sig;
    g_stop = 1;
}

struct options {
    std::string url;
    std::string api_key;
    std::string github_repo = "Betelgeuse-AI/Betelgeuse";
    int view = 1;
    int columns = 0;
    int rows = 0;
    int interval_ms = 750;
    bool once = false;
    bool ansi = false;
    bool github_enabled = true;
    bool github_eager = false;
};

struct response {
    json data;
    bool connected = false;
    std::string error = "not connected";
    bool transient = false;
};

struct gh_item {
    int number = 0;
    std::string title;
    std::string state;
    std::string author;
    std::string updated;
};

struct gh_snapshot {
    bool loaded = false;
    bool loading = false;
    std::string status = "Open tab 5 to load GitHub PRs and issues via gh";
    std::vector<gh_item> prs;
    std::vector<gh_item> issues;
    int64_t fetched_at_s = 0;
};

std::string env(const char * name) {
    const char * value = std::getenv(name);
    return value ? value : "";
}

std::string help_text() {
    return "Usage: bel-monitor [options]\n"
           "  --url URL          Local Betelgeuse server URL (default: auto-detect)\n"
           "  --api-key KEY      Bearer API key (or BETELGEUSE_API_KEY)\n"
           "  --view N           Initial view 1-6 (default: 1 Overview)\n"
           "  --interval MS      Poll interval in ms, >= 250 (default: 750)\n"
           "  --cols N           Override terminal columns\n"
           "  --rows N           Override terminal rows\n"
           "  --once             Render one snapshot and exit\n"
           "  --ansi             Use 16-color ANSI palette instead of 24-bit color\n"
           "  --github           Eagerly fetch GitHub PRs/issues in background\n"
           "  --no-github        Disable optional GitHub integration\n"
           "Views: 1 Overview | 2 Serving | 3 Engine | 4 Hardware | 5 GitHub | 6 Connect\n"
           "Keys:  1-6 views | Space freeze | c/s profile | r refresh | t theme | / filter | ? help | q quit\n";
}

options parse_args(int argc, char ** argv) {
    options o;
    if (!env("BETELGEUSE_URL").empty()) o.url = env("BETELGEUSE_URL");
    o.api_key = env("BETELGEUSE_API_KEY");
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](const char * flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            std::cout << help_text();
            std::exit(0);
        } else if (arg == "--version" || arg == "-V") {
            std::cout << "bel-monitor " << BETELGEUSE_VERSION << '\n';
            std::exit(0);
        } else if (arg == "--url") {
            o.url = value("--url");
        } else if (arg == "--api-key") {
            o.api_key = value("--api-key");
        } else if (arg == "--view") {
            o.view = std::stoi(value("--view"));
            if (o.view < 1 || o.view > 6) throw std::runtime_error("--view must be 1..6");
        } else if (arg == "--interval") {
            o.interval_ms = std::max(250, std::stoi(value("--interval")));
        } else if (arg == "--cols") {
            o.columns = std::stoi(value("--cols"));
        } else if (arg == "--rows") {
            o.rows = std::stoi(value("--rows"));
        } else if (arg == "--once") {
            o.once = true;
        } else if (arg == "--ansi") {
            o.ansi = true;
        } else if (arg == "--github") {
            o.github_enabled = true;
            o.github_eager = true;
        } else if (arg == "--no-github") {
            o.github_enabled = false;
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }
    return o;
}

struct endpoint {
    std::string host;
    int port = 80;
    std::string base_path;
    std::string url;
};

endpoint parse_endpoint(const std::string & url) {
    std::string rest = url;
    if (rest.rfind("http://", 0) == 0) {
        rest.erase(0, 7);
    } else {
        throw std::runtime_error("bel-monitor supports local HTTP server URLs");
    }
    endpoint out;
    out.url = url;
    const auto slash = rest.find('/');
    const std::string authority = rest.substr(0, slash);
    out.base_path = slash == std::string::npos ? "" : rest.substr(slash);
    if (!authority.empty() && authority.front() == '[') {
        const auto close = authority.find(']');
        if (close == std::string::npos) throw std::runtime_error("invalid IPv6 server URL");
        out.host = authority.substr(1, close - 1);
        if (close + 1 < authority.size()) out.port = std::stoi(authority.substr(close + 2));
    } else {
        const auto colon = authority.rfind(':');
        if (colon != std::string::npos) {
            out.host = authority.substr(0, colon);
            out.port = std::stoi(authority.substr(colon + 1));
        } else {
            out.host = authority;
        }
    }
    if (out.host.empty() || out.port < 1 || out.port > 65535) throw std::runtime_error("invalid server URL");
    return out;
}

json object_at(const json & value, const std::string & key) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_object()) return json::object();
    return value.at(key);
}

json array_at(const json & value, const std::string & key) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_array()) return json::array();
    return value.at(key);
}

std::string string_at(const json & value, const std::string & key, const std::string & fallback = "-") {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_string()) return fallback;
    return value.at(key).get<std::string>();
}

double number_at(const json & value, const std::string & key, double fallback = NAN) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_number()) return fallback;
    return value.at(key).get<double>();
}

bool bool_at(const json & value, const std::string & key, bool fallback = false) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_boolean()) return fallback;
    return value.at(key).get<bool>();
}

std::string fmt_num(double n, int precision = 0) {
    if (!std::isfinite(n)) return "-";
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << n;
    return out.str();
}

std::string fmt_commas(double n) {
    if (!std::isfinite(n)) return "-";
    const bool neg = n < 0;
    const std::string raw = fmt_num(std::abs(std::round(n)), 0);
    std::string out;
    int group = 0;
    for (int i = (int) raw.size() - 1; i >= 0; --i) {
        if (group == 3) {
            out.push_back(',');
            group = 0;
        }
        out.push_back(raw[i]);
        ++group;
    }
    if (neg) out.push_back('-');
    std::reverse(out.begin(), out.end());
    return out;
}

std::string fmt_compact_tokens(double n) {
    if (!std::isfinite(n)) return "-";
    if (n >= 1000000.0) return fmt_num(n / 1000000.0, 2) + "M";
    if (n >= 1000.0) return fmt_num(n / 1000.0, n >= 100000.0 ? 0 : 1) + "K";
    return fmt_num(n, 0);
}

std::string fmt_uptime(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0) return "-";
    const int64_t total = (int64_t) seconds;
    const int64_t h = total / 3600;
    const int64_t m = (total % 3600) / 60;
    const int64_t s = total % 60;
    std::ostringstream out;
    if (h > 0) out << h << "h" << std::setw(2) << std::setfill('0') << m << "m";
    else if (m > 0) out << m << "m" << std::setw(2) << std::setfill('0') << s << "s";
    else out << s << "s";
    return out.str();
}

std::string fmt_bytes(double bytes) {
    if (!std::isfinite(bytes)) return "-";
    constexpr double mib = 1024.0 * 1024.0;
    constexpr double gib = mib * 1024.0;
    if (bytes >= gib) return fmt_num(bytes / gib, 1) + " GiB";
    if (bytes >= mib) return fmt_num(bytes / mib, 0) + " MiB";
    return fmt_num(bytes, 0) + " B";
}

std::string fmt_mem_pair(const json & mem) {
    const double used = number_at(mem, "used_bytes");
    const double total = number_at(mem, "total_bytes");
    if (!std::isfinite(used) || !std::isfinite(total) || total <= 0) return "-";
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    return fmt_num(used / gib, 1) + " / " + fmt_num(total / gib, 1) + " GiB";
}

double mem_percent(const json & mem) {
    const double used = number_at(mem, "used_bytes");
    const double total = number_at(mem, "total_bytes");
    return (std::isfinite(used) && std::isfinite(total) && total > 0) ? (used * 100.0 / total) : NAN;
}

std::string repeat_utf8(const std::string & value, int n) {
    std::string result;
    if (n <= 0) return result;
    result.reserve(value.size() * (size_t) n);
    for (int i = 0; i < n; ++i) result += value;
    return result;
}

int display_width(const std::string & value) {
    int cells = 0;
    for (size_t i = 0; i < value.size();) {
        if (value[i] == '\033' && i + 1 < value.size() && value[i + 1] == '[') {
            size_t end = i + 2;
            while (end < value.size() && !(value[end] >= '@' && value[end] <= '~')) ++end;
            if (end < value.size()) {
                i = end + 1;
                continue;
            }
        }
        const unsigned char lead = (unsigned char) value[i];
        size_t length = lead < 0x80 ? 1 : (lead & 0xe0) == 0xc0 ? 2 : (lead & 0xf0) == 0xe0 ? 3 : (lead & 0xf8) == 0xf0 ? 4 : 1;
        length = std::min(length, value.size() - i);
        uint32_t codepoint = lead & (length == 1 ? 0x7f : length == 2 ? 0x1f : length == 3 ? 0x0f : 0x07);
        for (size_t j = 1; j < length; ++j) codepoint = (codepoint << 6) | ((unsigned char) value[i + j] & 0x3f);
        const bool combining = (codepoint >= 0x0300 && codepoint <= 0x036f) ||
                               (codepoint >= 0x1ab0 && codepoint <= 0x1aff) ||
                               (codepoint >= 0x1dc0 && codepoint <= 0x1dff) ||
                               (codepoint >= 0x20d0 && codepoint <= 0x20ff) ||
                               (codepoint >= 0xfe20 && codepoint <= 0xfe2f);
        const bool wide = (codepoint >= 0x1100 && codepoint <= 0x115f) || codepoint == 0x2329 || codepoint == 0x232a ||
                          (codepoint >= 0x2e80 && codepoint <= 0xa4cf && codepoint != 0x303f) ||
                          (codepoint >= 0xac00 && codepoint <= 0xd7a3) || (codepoint >= 0xf900 && codepoint <= 0xfaff) ||
                          (codepoint >= 0xfe10 && codepoint <= 0xfe19) || (codepoint >= 0xfe30 && codepoint <= 0xfe6f) ||
                          (codepoint >= 0xff00 && codepoint <= 0xff60) || (codepoint >= 0xffe0 && codepoint <= 0xffe6) ||
                          (codepoint >= 0x1f300 && codepoint <= 0x1faff);
        cells += combining ? 0 : wide ? 2 : 1;
        i += length;
    }
    return cells;
}

std::string fit_width(const std::string & value, int max_cells, bool pad_right = false) {
    if (max_cells <= 0) return "\033[0m";
    std::string result;
    int cells = 0;
    for (size_t i = 0; i < value.size() && cells < max_cells;) {
        if (value[i] == '\033' && i + 1 < value.size() && value[i + 1] == '[') {
            size_t end = i + 2;
            while (end < value.size() && !(value[end] >= '@' && value[end] <= '~')) ++end;
            if (end < value.size()) {
                result.append(value, i, end - i + 1);
                i = end + 1;
                continue;
            }
        }
        const unsigned char lead = (unsigned char) value[i];
        size_t length = lead < 0x80 ? 1 : (lead & 0xe0) == 0xc0 ? 2 : (lead & 0xf0) == 0xe0 ? 3 : (lead & 0xf8) == 0xf0 ? 4 : 1;
        length = std::min(length, value.size() - i);
        uint32_t codepoint = lead & (length == 1 ? 0x7f : length == 2 ? 0x1f : length == 3 ? 0x0f : 0x07);
        for (size_t j = 1; j < length; ++j) codepoint = (codepoint << 6) | ((unsigned char) value[i + j] & 0x3f);
        const bool combining = (codepoint >= 0x0300 && codepoint <= 0x036f) ||
                               (codepoint >= 0x1ab0 && codepoint <= 0x1aff) ||
                               (codepoint >= 0x1dc0 && codepoint <= 0x1dff) ||
                               (codepoint >= 0x20d0 && codepoint <= 0x20ff) ||
                               (codepoint >= 0xfe20 && codepoint <= 0xfe2f);
        const bool wide = (codepoint >= 0x1100 && codepoint <= 0x115f) || codepoint == 0x2329 || codepoint == 0x232a ||
                          (codepoint >= 0x2e80 && codepoint <= 0xa4cf && codepoint != 0x303f) ||
                          (codepoint >= 0xac00 && codepoint <= 0xd7a3) || (codepoint >= 0xf900 && codepoint <= 0xfaff) ||
                          (codepoint >= 0xfe10 && codepoint <= 0xfe19) || (codepoint >= 0xfe30 && codepoint <= 0xfe6f) ||
                          (codepoint >= 0xff00 && codepoint <= 0xff60) || (codepoint >= 0xffe0 && codepoint <= 0xffe6) ||
                          (codepoint >= 0x1f300 && codepoint <= 0x1faff);
        const int cc = combining ? 0 : wide ? 2 : 1;
        if (cells + cc > max_cells) break;
        result.append(value, i, length);
        cells += cc;
        i += length;
    }
    if (pad_right && cells < max_cells) result.append((size_t) (max_cells - cells), ' ');
    return result;
}

std::string pad_ascii(const std::string & value, int width) {
    if (width <= 0) return "";
    if ((int) value.size() >= width) return value.substr(0, (size_t) width);
    return value + std::string((size_t) (width - (int) value.size()), ' ');
}

std::string clip_text(const std::string & value, int width) {
    if (width <= 0) return "";
    if ((int) value.size() <= width) return value;
    if (width <= 3) return value.substr(0, (size_t) width);
    return value.substr(0, (size_t) (width - 3)) + "...";
}

std::string method_label(const json & data) {
    const json gl = object_at(data, "glimmer");
    if (bool_at(gl, "active")) {
        const std::string mode = string_at(gl, "mode", "base");
        const std::string draft = string_at(gl, "draft_name", "none");
        if (mode == "base" || draft == "none") return mode;
        std::string short_draft = draft;
        const std::string pfx = "Muse-Glimmer-DFlash-";
        if (short_draft.rfind(pfx, 0) == 0) short_draft = short_draft.substr(pfx.size());
        if (short_draft.size() > 5 && short_draft.substr(short_draft.size() - 5) == ".gguf") {
            short_draft.resize(short_draft.size() - 5);
        }
        if (short_draft == "Muse-Glimmer-SoloSpec-F16") short_draft = "solospec";
        return mode + " · " + short_draft;
    }
    const json methods = array_at(object_at(data, "speculative"), "methods");
    if (methods.empty()) return "ordinary";
    std::string out;
    for (const auto & m : methods) {
        if (!out.empty()) out += ", ";
        out += m.is_string() ? m.get<std::string>() : "?";
    }
    return out;
}

class client {
public:
    explicit client(const options & o) : requested_url_(o.url), api_key_(o.api_key) {}

    response get() const {
        std::vector<betelgeuse_endpoints::endpoint_record> candidates;
        const auto add_candidate = [&candidates](const std::string & url, const std::filesystem::path & path) {
            const auto found = std::find_if(candidates.begin(), candidates.end(), [&](const auto & item) { return item.url == url; });
            if (found == candidates.end()) candidates.push_back({url, path});
            else if (found->path.empty() && !path.empty()) found->path = path;
        };
        if (!requested_url_.empty()) {
            add_candidate(requested_url_, {});
        } else {
            if (!endpoint_.url.empty()) add_candidate(endpoint_.url, {});
            try {
                for (const auto & record : betelgeuse_endpoints::read_all()) add_candidate(record.url, record.path);
            } catch (const std::exception &) {
            }
            for (const int port : {8080, 18080, 8081, 18090}) {
                add_candidate("http://127.0.0.1:" + std::to_string(port), {});
            }
        }

        std::string last_error = "No local bel-server found";
        bool transient_error = false;
        for (const auto & rec : candidates) {
            try {
                const endpoint cand = parse_endpoint(rec.url);
                httplib::Client http(cand.host, cand.port);
                http.set_connection_timeout(0, requested_url_.empty() ? 200000 : 800000);
                http.set_read_timeout(1, 500000);
                http.set_write_timeout(0, 400000);
                httplib::Headers headers;
                if (!api_key_.empty()) headers.emplace("Authorization", "Bearer " + api_key_);
                const auto res = http.Get((cand.base_path + "/betelgeuse/telemetry").c_str(), headers);
                if (!res) {
                    const auto err = res.error();
                    last_error = rec.url + ": " + httplib::to_string(err);
                    const bool known = endpoint_.url == rec.url;
                    const bool slow = err == httplib::Error::Timeout || err == httplib::Error::Read ||
                                      err == httplib::Error::ConnectionClosed || err == httplib::Error::ConnectionTimeout;
                    if (known && slow) return {{}, false, last_error, true};
                    continue;
                }
                if (res->status != 200) {
                    last_error = rec.url + ": HTTP " + std::to_string(res->status);
                    transient_error = transient_error || res->status >= 500 || res->status == 429;
                    continue;
                }
                endpoint_ = cand;
                return {json::parse(res->body), true, {}, false};
            } catch (const std::exception & e) {
                last_error = e.what();
                transient_error = true;
            }
        }
        return {{}, false, last_error, transient_error};
    }

    std::string url() const {
        if (!endpoint_.url.empty()) return endpoint_.url;
        return requested_url_.empty() ? "auto-detect" : requested_url_;
    }

    std::string save_profile(const std::string & method) const {
        if (endpoint_.url.empty()) return "Connect to bel-server first";
        httplib::Client http(endpoint_.host, endpoint_.port);
        http.set_connection_timeout(1, 0);
        http.set_read_timeout(2, 0);
        httplib::Headers headers;
        if (!api_key_.empty()) headers.emplace("Authorization", "Bearer " + api_key_);
        json body = {{"speculative_method", method}};
        const auto res = http.Post((endpoint_.base_path + "/betelgeuse/telemetry/profile").c_str(),
                                   headers, body.dump(), "application/json");
        if (!res) return "Cannot reach server";
        if (res->status != 200) return "Save failed: HTTP " + std::to_string(res->status);
        return "Saved next-launch profile (restart required)";
    }

private:
    std::string requested_url_;
    mutable endpoint endpoint_;
    std::string api_key_;
};

class github_fetcher {
public:
    github_fetcher(bool enabled, std::string repo) : enabled_(enabled), repo_(std::move(repo)) {}

    ~github_fetcher() {
        stop_ = true;
        if (worker_.joinable()) worker_.join();
    }

    gh_snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mu_);
        return state_;
    }

    void maybe_refresh(bool force = false) {
#if defined(_WIN32)
        (void) force;
        std::lock_guard<std::mutex> lock(mu_);
        state_.status = "GitHub view not enabled on Windows";
        return;
#else
        if (!enabled_) return;
        const int64_t now = (int64_t) std::time(nullptr);
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (state_.loading) return;
            if (!force && state_.loaded && (now - state_.fetched_at_s) < 120) return;
            state_.loading = true;
            state_.status = "Refreshing via gh...";
        }
        if (worker_.joinable()) worker_.join();
        worker_ = std::thread([this]() { run_fetch(); });
#endif
    }

private:
#if !defined(_WIN32)
    static std::pair<int, std::string> run_cmd(const std::string & cmd) {
        std::string out;
        FILE * pipe = popen(cmd.c_str(), "r");
        if (!pipe) return {-1, ""};
        char buf[1024];
        while (fgets(buf, sizeof(buf), pipe)) {
            out += buf;
            if (out.size() > 262144) break;
        }
        const int rc = pclose(pipe);
        return {rc, out};
    }

    static std::vector<gh_item> parse_items(const std::string & raw) {
        std::vector<gh_item> items;
        if (raw.empty() || raw.front() != '[') return items;
        const json arr = json::parse(raw);
        for (const auto & el : arr) {
            if (!el.is_object()) continue;
            gh_item it;
            it.number = (int) number_at(el, "number", 0);
            it.title = string_at(el, "title", "");
            it.state = string_at(el, "state", "");
            const json author = object_at(el, "author");
            it.author = string_at(author, "login", "-");
            const std::string upd = string_at(el, "updatedAt", "");
            it.updated = upd.size() >= 10 ? upd.substr(0, 10) : upd;
            items.push_back(std::move(it));
        }
        return items;
    }

    void run_fetch() {
        gh_snapshot next;
        next.loading = false;
        next.fetched_at_s = (int64_t) std::time(nullptr);
        try {
            const std::string base = "gh ";
            const auto [pr_rc, pr_out] = run_cmd(
                base + "pr list --repo " + repo_ + " --state open --limit 8 --json number,title,state,author,updatedAt </dev/null 2>&1");
            if (stop_) return;
            if (pr_rc != 0) {
                next.loaded = true;
                if (pr_out.find("not found") != std::string::npos) next.status = "gh CLI not installed";
                else if (pr_out.find("auth") != std::string::npos || pr_out.find("login") != std::string::npos) next.status = "gh not authenticated (run gh auth login)";
                else if (pr_out.find("rate limit") != std::string::npos) next.status = "GitHub API rate limit reached";
                else next.status = "GitHub unavailable (" + clip_text(pr_out, 52) + ")";
            } else {
                const auto [is_rc, is_out] = run_cmd(
                    base + "issue list --repo " + repo_ + " --state open --limit 8 --json number,title,state,author,updatedAt </dev/null 2>&1");
                if (stop_) return;
                next.prs = parse_items(pr_out);
                if (is_rc == 0) next.issues = parse_items(is_out);
                next.loaded = true;
                next.status = "Updated via gh (" + repo_ + ")";
            }
        } catch (const std::exception &) {
            next.loaded = true;
            next.status = "GitHub parse error";
        }
        std::lock_guard<std::mutex> lock(mu_);
        state_ = std::move(next);
    }
#endif

    bool enabled_ = true;
    std::string repo_;
    std::atomic<bool> stop_{false};
    mutable std::mutex mu_;
    gh_snapshot state_;
    std::thread worker_;
};

class terminal {
public:
    terminal() {
#if defined(_WIN32)
        input_ = _isatty(_fileno(stdin));
        output_ = _isatty(_fileno(stdout));
        if (output_) {
            handle_ = GetStdHandle(STD_OUTPUT_HANDLE);
            GetConsoleMode(handle_, &old_output_mode_);
        }
#else
        input_ = isatty(STDIN_FILENO);
        output_ = isatty(STDOUT_FILENO);
#endif
    }

    ~terminal() { restore(); }

    bool interactive() const { return input_ && output_; }

    void begin() {
        if (!interactive()) return;
#if defined(_WIN32)
        if (handle_) SetConsoleMode(handle_, old_output_mode_ | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
#else
        if (!raw_enabled_ && tcgetattr(STDIN_FILENO, &old_termios_) == 0) {
            termios raw = old_termios_;
            raw.c_lflag &= (tcflag_t) ~(ICANON | ECHO);
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            tcsetattr(STDIN_FILENO, TCSANOW, &raw);
            raw_enabled_ = true;
        }
#endif
        alt_active_ = true;
        std::cout << "\033[?1049h\033[?25l\033[2J\033[H" << std::flush;
    }

    void restore() {
#if defined(_WIN32)
        if (handle_ && old_output_mode_) SetConsoleMode(handle_, old_output_mode_);
#else
        if (raw_enabled_) {
            tcsetattr(STDIN_FILENO, TCSANOW, &old_termios_);
            raw_enabled_ = false;
        }
#endif
        if (alt_active_) {
            alt_active_ = false;
            std::cout << "\033[0m\033[?25h\033[?1049l" << std::flush;
        }
    }

    char read_key(int timeout_ms) {
#if defined(_WIN32)
        const int rounds = std::max(1, timeout_ms / 20);
        for (int i = 0; i < rounds; ++i) {
            if (g_stop) return 'q';
            if (_kbhit()) {
                const int c = _getch();
                if (c == 0 || c == 224) { _getch(); return 0; }
                return (char) c;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return 0;
#else
        fd_set set;
        FD_ZERO(&set);
        FD_SET(STDIN_FILENO, &set);
        timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
        if (select(STDIN_FILENO + 1, &set, nullptr, nullptr, &tv) <= 0) return 0;
        char c = 0;
        return read(STDIN_FILENO, &c, 1) == 1 ? c : 0;
#endif
    }

    std::pair<int, int> size(int cols, int rows) const {
        int c = cols, r = rows;
#if defined(_WIN32)
        if (c == 0 || r == 0) {
            CONSOLE_SCREEN_BUFFER_INFO info;
            if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info)) {
                if (c == 0) c = info.srWindow.Right - info.srWindow.Left + 1;
                if (r == 0) r = info.srWindow.Bottom - info.srWindow.Top + 1;
            }
        }
#else
        if (c == 0 || r == 0) {
            winsize ws{};
            if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0) {
                if (c == 0) c = ws.ws_col;
                if (r == 0) r = ws.ws_row;
            }
        }
#endif
        return {c > 0 ? c : 112, r > 0 ? r : 30};
    }

    std::string prompt_line(const std::string & label) {
        restore();
        std::cout << label << std::flush;
        std::string result;
        std::getline(std::cin, result);
        begin();
        return result;
    }

private:
    bool input_ = false;
    bool output_ = false;
    bool alt_active_ = false;
#if defined(_WIN32)
    HANDLE handle_ = nullptr;
    DWORD old_output_mode_ = 0;
#else
    termios old_termios_{};
    bool raw_enabled_ = false;
#endif
};

struct palette {
    std::string reset = "\033[0m";
    std::string bold = "\033[1m";
    std::string red, star, amber, ok, fg, muted, line, dim, bg, bad_bg;

    explicit palette(bool ansi) {
        if (ansi) {
            red = "\033[91m";
            star = "\033[31m";
            amber = "\033[93m";
            ok = "\033[92m";
            fg = "\033[97m";
            muted = "\033[37m";
            line = "\033[90m";
            dim = "\033[90m";
            bg = "";
            bad_bg = "\033[41m";
        } else {
            // Betelgeuse obsidian + crimson + amber identity
            red = "\033[38;2;220;102;109m";
            star = "\033[38;2;185;28;46m";
            amber = "\033[38;2;237;170;67m";
            ok = "\033[38;2;114;201;143m";
            fg = "\033[38;2;235;228;226m";
            muted = "\033[38;2;148;137;141m";
            line = "\033[38;2;76;58;64m";
            dim = "\033[38;2;52;40;45m";
            bg = "\033[48;2;14;13;16m";
            bad_bg = "\033[48;2;110;22;36m";
        }
    }
};

class monitor {
public:
    monitor(options opts, client & api, github_fetcher & gh)
        : opts_(std::move(opts)), api_(api), gh_(gh), c_(opts_.ansi) {
        if (opts_.github_enabled && opts_.github_eager) {
            gh_.maybe_refresh(true);
        }
    }

    void update() {
        response next = api_.get();
        if (!next.connected && current_.connected && next.transient) {
            current_.error = std::move(next.error);
            return;
        }
        current_ = std::move(next);
        if (current_.connected) {
            const json perf = performance();
            const json gl = glimmer();
            push(tg_hist_, number_at(perf, "generation_tokens_per_second"));
            push(pp_hist_, number_at(perf, "prompt_tokens_per_second"));
            if (bool_at(gl, "active")) {
                push(commit_hist_, number_at(gl, "commit_per_round"));
                push(lat_hist_, number_at(gl, "last_round_ms"));
            }
        }
        if (opts_.view == 5 && opts_.github_enabled) {
            gh_.maybe_refresh(false);
        }
    }

    void render(int cols, int rows, bool once) {
        cols_ = cols;
        width_ = std::max(40, cols - 2);
        height_ = rows;
        frame_.clear();

        if (cols < 60 || rows < 18) {
            add(c_.red + c_.bold + "BETELGEUSE" + c_.reset + c_.muted + "  Resize to >= 60x18 (current " +
                std::to_string(cols) + "x" + std::to_string(rows) + ") · q quit");
        } else {
            draw_header();
            if (help_) draw_help();
            else switch (opts_.view) {
                case 1: draw_overview(); break;
                case 2: draw_serving(); break;
                case 3: draw_engine(); break;
                case 4: draw_hardware(); break;
                case 5: draw_github(); break;
                case 6: draw_connect(); break;
            }
            while ((int) frame_.size() < height_ - 2) add("");
            draw_footer();
        }

        if (once || !terminal_.interactive()) {
            for (const auto & line : frame_) {
                std::cout << line << c_.reset << "\033[K\n";
            }
            std::cout << c_.reset << std::flush;
            return;
        }

        std::string output;
        const bool resized = g_resized || cols != prev_cols_ || rows != prev_rows_;
        g_resized = 0;
        if (resized) output += "\033[2J";
        for (size_t i = 0; i < frame_.size(); ++i) {
            if (resized || i >= prev_frame_.size() || frame_[i] != prev_frame_[i]) {
                output += "\033[" + std::to_string(i + 1) + ";1H" + c_.bg + frame_[i] + c_.bg + "\033[K" + c_.reset;
            }
        }
        for (size_t i = frame_.size(); i < prev_frame_.size(); ++i) {
            output += "\033[" + std::to_string(i + 1) + ";1H" + c_.bg + "\033[K" + c_.reset;
        }
        if (!output.empty()) {
            std::cout << output << std::flush;
        }
        prev_frame_ = frame_;
        prev_cols_ = cols;
        prev_rows_ = rows;
    }

    char read_key(int timeout_ms) { return terminal_.read_key(timeout_ms); }
    bool interactive() const { return terminal_.interactive(); }
    std::pair<int, int> size(int cols, int rows) const { return terminal_.size(cols, rows); }
    void begin() { terminal_.begin(); }
    void restore() { terminal_.restore(); }
    bool frozen() const { return frozen_; }

    void key(char ch) {
        if (ch >= '1' && ch <= '6') {
            opts_.view = ch - '0';
            help_ = false;
            if (opts_.view == 5 && opts_.github_enabled) gh_.maybe_refresh(false);
        } else if (ch == 'r' || ch == 'R') {
            if (opts_.view == 5 && opts_.github_enabled) gh_.maybe_refresh(true);
            else update();
        } else if (ch == 't' || ch == 'T') {
            opts_.ansi = !opts_.ansi;
            c_ = palette(opts_.ansi);
            prev_frame_.clear();
        } else if (ch == 'c' || ch == 'C') {
            cycle_method();
        } else if (ch == 's' || ch == 'S') {
            save_method();
        } else if (ch == '?') {
            help_ = !help_;
        } else if (ch == '/') {
            filter_ = terminal_.prompt_line("Filter requests (empty clears): ");
        } else if (ch == ' ') {
            frozen_ = !frozen_;
        }
    }

private:
    options opts_;
    client & api_;
    github_fetcher & gh_;
    terminal terminal_;
    palette c_;
    response current_;
    std::vector<std::string> frame_;
    std::vector<std::string> prev_frame_;
    std::vector<double> tg_hist_;
    std::vector<double> pp_hist_;
    std::vector<double> commit_hist_;
    std::vector<double> lat_hist_;
    std::vector<std::string> methods_;
    std::string selected_method_ = "none";
    std::string profile_message_;
    std::string filter_;
    bool help_ = false;
    bool frozen_ = false;
    int cols_ = 112;
    int width_ = 110;
    int height_ = 30;
    int prev_cols_ = 0;
    int prev_rows_ = 0;

    json server() const { return object_at(current_.data, "server"); }
    json model() const { return object_at(current_.data, "model"); }
    json performance() const { return object_at(current_.data, "performance"); }
    json context() const { return object_at(current_.data, "context"); }
    json memory() const { return object_at(current_.data, "memory"); }
    json speculative() const { return object_at(current_.data, "speculative"); }
    json backend() const { return object_at(current_.data, "backend"); }
    json hardware() const { return object_at(current_.data, "hardware"); }
    json glimmer() const { return object_at(current_.data, "glimmer"); }

    std::string active_phase() const {
        if (!current_.connected) return "offline";
        const std::string p = string_at(server(), "phase", "");
        if (!p.empty() && p != "-") return p;
        return string_at(server(), "state", "idle");
    }

    static void push(std::vector<double> & hist, double v) {
        if (!std::isfinite(v) || v < 0) return;
        hist.push_back(v);
        if (hist.size() > 64) hist.erase(hist.begin());
    }

    void add(const std::string & line) {
        frame_.push_back(" " + fit_width(line, width_, true) + c_.reset);
    }

    void rule() {
        add(c_.line + repeat_utf8("\xe2\x94\x80", width_) + c_.reset);
    }

    void section(const std::string & title) {
        add("");
        add(c_.red + c_.bold + title + c_.reset);
        rule();
    }

    void kv(const std::string & key, const std::string & val) {
        add(c_.muted + pad_ascii(key, 24) + c_.fg + val);
    }

    std::string bar(double pct, int len, const std::string & color_override = "") const {
        if (len <= 0) return "";
        if (!std::isfinite(pct)) return c_.dim + repeat_utf8("\xe2\x94\x80", len) + c_.reset;
        const double clamped = std::max(0.0, std::min(100.0, pct));
        const int filled = (int) std::round(clamped * len / 100.0);
        std::string col = color_override;
        if (col.empty()) col = clamped >= 94.0 ? c_.red : clamped >= 84.0 ? c_.amber : c_.star;
        return col + repeat_utf8("\xe2\x96\x88", filled) + c_.dim + repeat_utf8("\xe2\x96\x91", len - filled) + c_.reset;
    }

    std::string spark(const std::vector<double> & vals, int len, const std::string & col) const {
        if (len <= 0) return "";
        if (vals.empty()) return c_.dim + repeat_utf8("\xe2\x96\x81", len) + c_.reset;
        static const char * glyphs[8] = {"\xe2\x96\x81", "\xe2\x96\x82", "\xe2\x96\x83", "\xe2\x96\x84",
                                         "\xe2\x96\x85", "\xe2\x96\x86", "\xe2\x96\x87", "\xe2\x96\x88"};
        const size_t shown = std::min(vals.size(), (size_t) len);
        const size_t start = vals.size() - shown;
        double hi = 0.0;
        for (size_t i = start; i < vals.size(); ++i) hi = std::max(hi, vals[i]);
        std::string out;
        if ((int) shown < len) out += c_.dim + repeat_utf8("\xe2\x96\x81", len - (int) shown);
        out += col;
        for (size_t i = start; i < vals.size(); ++i) {
            const int idx = hi > 0.0 ? std::clamp((int) std::round(vals[i] * 7.0 / hi), 0, 7) : 0;
            out += glyphs[idx];
        }
        return out + c_.reset;
    }

    std::vector<std::string> make_card(const std::string & title, const std::string & value,
                                       const std::string & detail, const std::string & meter,
                                       int outer_w) const {
        const int inner = std::max(8, outer_w - 2);
        const std::string top_fill = repeat_utf8("\xe2\x94\x80", std::max(0, inner - (int) title.size() - 1));
        const std::string bot_fill = repeat_utf8("\xe2\x94\x80", inner);
        const std::string shown_title = (int) title.size() > inner - 1 ? title.substr(0, (size_t) (inner - 1)) : title;
        return {
            c_.line + "\xe2\x95\xad\xe2\x94\x80" + c_.muted + shown_title + c_.line + top_fill + "\xe2\x95\xae" + c_.reset,
            c_.line + "\xe2\x94\x82 " + c_.bold + c_.fg + fit_width(value, inner - 2, true) + c_.line + " \xe2\x94\x82" + c_.reset,
            c_.line + "\xe2\x94\x82 " + c_.muted + fit_width(detail, inner - 2, true) + c_.line + " \xe2\x94\x82" + c_.reset,
            c_.line + "\xe2\x94\x82 " + fit_width(meter, inner - 2, true) + c_.line + " \xe2\x94\x82" + c_.reset,
            c_.line + "\xe2\x95\xb0" + bot_fill + "\xe2\x95\xaf" + c_.reset,
        };
    }

    void card_row(const std::vector<std::vector<std::string>> & cards_list) {
        if (cards_list.empty()) return;
        for (size_t line = 0; line < 5; ++line) {
            std::string row;
            for (size_t i = 0; i < cards_list.size(); ++i) {
                if (i) row += " ";
                row += cards_list[i][line];
            }
            add(row);
        }
    }

    void draw_header() {
        const std::string phase = active_phase();
        std::string badge_col = c_.muted;
        std::string badge_txt = "IDLE";
        if (!current_.connected) { badge_col = c_.red; badge_txt = "OFFLINE"; }
        else if (phase == "prefill") { badge_col = c_.amber; badge_txt = "PREFILL"; }
        else if (phase == "decode" || phase == "processing") { badge_col = c_.ok; badge_txt = phase == "decode" ? "DECODE" : "ACTIVE"; }
        else if (phase == "sleeping") { badge_col = c_.amber; badge_txt = "SLEEP"; }

        const std::string ver = current_.connected ? string_at(server(), "version", BETELGEUSE_VERSION) : BETELGEUSE_VERSION;
        const std::string model_name = current_.connected ? clip_text(string_at(model(), "name", "model"), width_ >= 108 ? 24 : 16) : "Waiting for bel-server";
        const std::string profile = current_.connected ? method_label(current_.data) : "-";
        const double cap = number_at(context(), "capacity_tokens");
        const std::string cap_s = std::isfinite(cap) && cap > 0 ? fmt_compact_tokens(cap) : "";
        const std::string up = fmt_uptime(number_at(server(), "uptime_seconds"));

        std::string left = c_.star + c_.bold + "\xe2\x9c\xa6 BETELGEUSE" + c_.reset +
                           c_.muted + "  v" + ver + "  " + c_.fg + model_name;
        if (current_.connected) {
            left += c_.muted + "  " + c_.amber + profile;
            if (!cap_s.empty() && width_ >= 86) left += c_.muted + "  " + cap_s;
        }
        std::string right = badge_col + "\xe2\x97\x8f " + badge_txt + c_.reset;
        if (current_.connected && up != "-" && width_ >= 78) right += c_.muted + "  up " + up;
        if (frozen_) right = c_.amber + "[PAUSED] " + c_.reset + right;

        const int gap = std::max(1, width_ - display_width(left) - display_width(right));
        add(left + std::string((size_t) gap, ' ') + right);

        static const char * tabs[6] = {"Overview", "Serving", "Engine", "Hardware", "GitHub", "Connect"};
        static const char * short_tabs[6] = {"Overview", "Serve", "Engine", "HW", "GH", "Link"};
        const char * const * names = width_ < 80 ? short_tabs : tabs;
        std::string menu;
        for (int i = 0; i < 6; ++i) {
            if (i + 1 == opts_.view) {
                menu += c_.red + c_.bold + "[" + std::to_string(i + 1) + " " + names[i] + "]" + c_.reset + "  ";
            } else {
                menu += c_.muted + std::to_string(i + 1) + " " + names[i] + c_.reset + "   ";
            }
        }
        if (width_ >= 96 && current_.connected) {
            const std::string url = api_.url();
            const int ugap = std::max(1, width_ - display_width(menu) - (int) url.size());
            menu += std::string((size_t) ugap, ' ') + c_.muted + url;
        }
        add(menu);
        rule();
    }

    void draw_overview() {
        const json perf = performance(), ctx = context(), mem = memory(), spec = speculative(), gl = glimmer();
        const json gpu = object_at(mem, "vram"), ram = object_at(mem, "system_ram");
        const json sensors = object_at(hardware(), "gpu");
        const bool is_gl = bool_at(gl, "active");
        const std::string phase = active_phase();

        auto pill = [&](const std::string & label, bool active, const std::string & col) {
            return active ? (col + c_.bold + "[" + label + "]" + c_.reset) : (c_.muted + label + c_.reset);
        };
        const std::string state_line =
            c_.muted + "Phase  " +
            pill("Idle", phase == "idle", c_.fg) + "  " +
            pill("Prefill", phase == "prefill", c_.amber) + "  " +
            pill("Decode", phase == "decode" || phase == "processing", c_.ok) + "  " +
            pill("Offline", !current_.connected, c_.red);

        const double used_ctx = number_at(ctx, "active_tokens", 0);
        const double cap_ctx = number_at(ctx, "capacity_tokens", 0);
        const double ctx_pct = cap_ctx > 0 ? (used_ctx * 100.0 / cap_ctx) : NAN;
        std::string ctx_right;
        if (current_.connected && cap_ctx > 0) {
            ctx_right = c_.fg + fmt_commas(used_ctx) + c_.muted + " / " + fmt_commas(cap_ctx) + " tok · " +
                        fmt_num(ctx_pct, 1) + "%";
            if (is_gl) {
                const int bits = (int) number_at(gl, "basin_bits", 0);
                if (bits > 0) ctx_right += " · BasinKV " + std::string(bits == 4 ? "WHT4" : "INT8");
                else ctx_right += " · native KV";
            }
        }
        const int sgap = std::max(1, width_ - display_width(state_line) - display_width(ctx_right));
        add(state_line + std::string((size_t) sgap, ' ') + ctx_right);
        add(bar(ctx_pct, width_, phase == "prefill" ? c_.amber : c_.star));

        const double tg = number_at(perf, "generation_tokens_per_second");
        const double pp = number_at(perf, "prompt_tokens_per_second");
        const double vram_pct = mem_percent(gpu);
        const double vram_free = number_at(gpu, "free_bytes");
        const double ram_pct = mem_percent(ram);
        const double ram_avail = number_at(ram, "available_bytes");
        const double acc = number_at(spec, "acceptance_rate");
        const double drafted = number_at(spec, "drafted_tokens");
        const double accepted = number_at(spec, "accepted_tokens");
        const double commit_rd = is_gl ? number_at(gl, "commit_per_round") : NAN;
        const double prop_ms = is_gl ? number_at(gl, "proposal_ms_per_round") : NAN;
        const double ver_ms = is_gl ? number_at(gl, "verify_ms_per_round") : NAN;
        const double cache_hit = is_gl ? number_at(gl, "cache_hit_rate") : NAN;
        const double cache_toks = is_gl ? number_at(gl, "prompt_tokens_cached_total") : NAN;
        const double pp_tot = is_gl ? number_at(gl, "prompt_tokens_total") : NAN;
        const double gpu_load = number_at(sensors, "gpu_utilization_percent");
        const double temp_c = number_at(sensors, "temperature_c");
        const double power_w = number_at(sensors, "power_w");

        const int cols_cards = width_ >= 96 ? 4 : 2;
        const int cw = (width_ - (cols_cards - 1)) / cols_cards;
        const int mw = std::max(6, cw - 4);

        auto c_tg = make_card("Decode", std::isfinite(tg) ? fmt_num(tg, 1) + " tok/s" : "-",
                              current_.connected ? method_label(current_.data) : "-",
                              spark(tg_hist_, mw, c_.red), cw);
        auto c_pp = make_card("Prefill", std::isfinite(pp) ? fmt_num(pp, 1) + " tok/s" : "-",
                              is_gl ? ("ubatch " + fmt_num(number_at(gl, "ubatch", 0))) : "prompt rate",
                              spark(pp_hist_, mw, c_.amber), cw);
        auto c_vr = make_card("VRAM", fmt_mem_pair(gpu),
                              std::isfinite(vram_free) ? fmt_bytes(vram_free) + " free" : clip_text(string_at(gpu, "device_name", "-"), cw - 4),
                              bar(vram_pct, mw), cw);
        auto c_rm = make_card("Host RAM", fmt_mem_pair(ram),
                              std::isfinite(ram_avail) ? fmt_bytes(ram_avail) + " avail" : "system memory",
                              bar(ram_pct, mw), cw);

        auto c_ac = make_card("Acceptance", std::isfinite(acc) ? fmt_num(acc * 100.0, 1) + "%" : "-",
                              (std::isfinite(accepted) && std::isfinite(drafted) && drafted > 0)
                                  ? fmt_compact_tokens(accepted) + " / " + fmt_compact_tokens(drafted)
                                  : "no draft rounds",
                              bar(std::isfinite(acc) ? acc * 100.0 : NAN, mw, c_.amber), cw);
        auto c_cm = is_gl
            ? make_card("Commit / rd", std::isfinite(commit_rd) ? fmt_num(commit_rd, 2) + " tok" : "-",
                        fmt_commas(number_at(gl, "rounds_total", 0)) + " rounds · ng " + fmt_num(number_at(gl, "ngram_rounds_total", 0)),
                        spark(commit_hist_, mw, c_.ok), cw)
            : make_card("GPU load", std::isfinite(gpu_load) ? fmt_num(gpu_load, 0) + "%" : "-",
                        clip_text(string_at(gpu, "device_name", "-"), cw - 4),
                        bar(gpu_load, mw, c_.ok), cw);
        auto c_lt = is_gl
            ? make_card("Latency", (std::isfinite(prop_ms) && std::isfinite(ver_ms))
                            ? fmt_num(prop_ms, 1) + " / " + fmt_num(ver_ms, 1) + " ms" : "-",
                        "prop / verify avg",
                        spark(lat_hist_, mw, c_.amber), cw)
            : make_card("Temp / Power",
                        (std::isfinite(temp_c) ? fmt_num(temp_c, 0) + " C" : "-") + " · " +
                        (std::isfinite(power_w) ? fmt_num(power_w, 0) + " W" : "-"),
                        "NVIDIA sensor",
                        bar(std::isfinite(temp_c) ? (temp_c / 95.0) * 100.0 : NAN, mw), cw);
        auto c_ch = is_gl
            ? make_card("Cache reuse", (std::isfinite(pp_tot) && pp_tot + cache_toks > 0)
                            ? fmt_num(cache_hit * 100.0, 1) + "%" : "-",
                        "reused " + fmt_compact_tokens(cache_toks) + " · cont " + fmt_num(number_at(gl, "continuation_reuses", 0)),
                        bar((std::isfinite(pp_tot) && pp_tot + cache_toks > 0) ? cache_hit * 100.0 : NAN, mw, c_.ok), cw)
            : make_card("Requests", fmt_num(number_at(server(), "active_requests", 0)) + " active",
                        fmt_num(number_at(server(), "queued_requests", 0)) + " queued",
                        bar(number_at(server(), "active_requests", 0) > 0 ? 100.0 : 0.0, mw, c_.ok), cw);

        add("");
        if (cols_cards == 4) {
            card_row({c_tg, c_pp, c_vr, c_rm});
            card_row({c_ac, c_cm, c_lt, c_ch});
        } else {
            card_row({c_tg, c_pp});
            card_row({c_vr, c_rm});
            if (height_ >= 28) {
                card_row({c_ac, c_cm});
                card_row({c_lt, c_ch});
            }
        }

        if (height_ >= 24 && width_ >= 96) {
            const int left_w = width_ / 2 - 1;
            const int right_w = width_ - left_w - 2;
            add("");
            add(c_.red + c_.bold + fit_width("Hardware", left_w, true) + c_.reset + "  " +
                c_.red + c_.bold + (is_gl ? "Glimmer live" : "Active requests") + c_.reset);
            const double cpu = number_at(hardware(), "cpu_utilization_percent");
            const double pcie_tx = number_at(sensors, "pcie_tx_kib_s");
            const double pcie_rx = number_at(sensors, "pcie_rx_kib_s");
            const std::string pcie_s = (std::isfinite(pcie_tx) || std::isfinite(pcie_rx))
                ? (fmt_num(std::isfinite(pcie_tx) ? pcie_tx / 1024.0 : 0, 1) + " / " +
                   fmt_num(std::isfinite(pcie_rx) ? pcie_rx / 1024.0 : 0, 1) + " MiB/s")
                : "-";

            std::vector<std::string> left_lines = {
                c_.muted + pad_ascii("GPU load", 10) + c_.fg + pad_ascii(std::isfinite(gpu_load) ? fmt_num(gpu_load, 0) + "%" : "-", 7) + bar(gpu_load, std::max(8, left_w - 18), c_.ok),
                c_.muted + pad_ascii("Temp", 10) + c_.fg + pad_ascii(std::isfinite(temp_c) ? fmt_num(temp_c, 0) + " C" : "-", 7) + bar(std::isfinite(temp_c) ? temp_c * 100.0 / 95.0 : NAN, std::max(8, left_w - 18), c_.amber),
                c_.muted + pad_ascii("Power", 10) + c_.fg + pad_ascii(std::isfinite(power_w) ? fmt_num(power_w, 0) + " W" : "-", 7) + bar(std::isfinite(power_w) ? power_w * 100.0 / 170.0 : NAN, std::max(8, left_w - 18), c_.star),
                c_.muted + pad_ascii("CPU", 10) + c_.fg + pad_ascii(std::isfinite(cpu) ? fmt_num(cpu, 0) + "%" : "-", 7) + bar(cpu, std::max(8, left_w - 18), c_.muted),
                c_.muted + pad_ascii("PCIe TX/RX", 11) + c_.fg + pcie_s,
            };

            std::vector<std::string> right_lines;
            if (is_gl) {
                const int pf_done = (int) number_at(gl, "last_prefill_done", 0);
                const int pf_tot = (int) number_at(gl, "last_prompt_tokens", 0);
                const double pf_pct = pf_tot > 0 ? std::min(100.0, 100.0 * pf_done / pf_tot) : 0.0;
                right_lines = {
                    c_.muted + pad_ascii("Profile", 14) + c_.fg + string_at(gl, "mode") + " · " + string_at(gl, "draft_name"),
                    c_.muted + pad_ascii("Prefill", 14) + c_.fg + fmt_commas(pf_done) + " / " + fmt_commas(pf_tot) + " tok (" + fmt_num(pf_pct, 0) + "%)",
                    c_.muted + pad_ascii("Last round", 14) + c_.fg + fmt_num(number_at(gl, "last_committed", 0)) + " tok · " +
                        fmt_num(number_at(gl, "last_proposal_ms", 0), 1) + " / " + fmt_num(number_at(gl, "last_verify_ms", 0), 1) + " ms",
                    c_.muted + pad_ascii("Promoted", 14) + c_.fg + fmt_num(number_at(gl, "promoted", 0)) + " gates · free " +
                        fmt_num(number_at(gl, "last_free_mib", 0), 0) + " MiB",
                    c_.muted + pad_ascii("Requests", 14) + c_.fg + fmt_commas(number_at(gl, "requests", 0)) + " total · emitted " +
                        fmt_commas(number_at(gl, "emitted_total", 0)),
                };
            } else {
                const json reqs = array_at(current_.data, "requests");
                right_lines.push_back(c_.muted + "TASK      PROMPT   OUTPUT   TOK/S");
                if (reqs.empty()) {
                    right_lines.push_back(c_.muted + "No active requests.");
                } else {
                    for (size_t i = 0; i < std::min<size_t>(4, reqs.size()); ++i) {
                        const auto & r = reqs[i];
                        right_lines.push_back(c_.fg + pad_ascii(fmt_num(number_at(r, "task_id", 0)), 10) +
                            pad_ascii(fmt_compact_tokens(number_at(r, "prompt_tokens", 0)), 9) +
                            pad_ascii(fmt_compact_tokens(number_at(r, "generated_tokens", 0)), 9) +
                            fmt_num(number_at(object_at(r, "timings"), "predicted_per_second"), 1));
                    }
                }
            }
            const size_t nrows = std::max(left_lines.size(), right_lines.size());
            for (size_t i = 0; i < nrows; ++i) {
                const std::string l = i < left_lines.size() ? left_lines[i] : "";
                const std::string r = i < right_lines.size() ? right_lines[i] : "";
                add(fit_width(l, left_w, true) + "  " + fit_width(r, right_w, false));
            }
        }
    }

    void draw_serving() {
        section("Serving status");
        kv("State / phase", string_at(server(), "state") + " / " + active_phase());
        kv("Uptime", fmt_uptime(number_at(server(), "uptime_seconds")));
        kv("Version", string_at(server(), "version", BETELGEUSE_VERSION));
        kv("Active / queued", fmt_num(number_at(server(), "active_requests", 0)) + " / " + fmt_num(number_at(server(), "queued_requests", 0)));
        kv("Model", string_at(model(), "name"));
        kv("Profile", method_label(current_.data));

        section("Slots");
        const json slots = array_at(current_.data, "slots");
        if (slots.empty()) {
            add(c_.muted + "No slot data available.");
            return;
        }
        for (const auto & slot : slots) {
            const bool act = bool_at(slot, "active");
            add(c_.amber + "Slot " + fmt_num(number_at(slot, "id", 0)) + c_.reset + "  " +
                (act ? (c_.ok + "ACTIVE") : (c_.muted + "IDLE")));
            kv("Context", fmt_commas(number_at(slot, "context_tokens", 0)) + " / " + fmt_commas(number_at(slot, "context_capacity_tokens", 0)));
            kv("Prompt / output", fmt_commas(number_at(slot, "prompt_tokens", 0)) + " / " + fmt_commas(number_at(slot, "generated_tokens", 0)));
            const std::string line = "slot=" + fmt_num(number_at(slot, "id", 0)) + " " + string_at(model(), "name");
            if (!filter_.empty() && line.find(filter_) == std::string::npos) continue;
        }
    }

    void draw_engine() {
        const json gl = glimmer(), spec = speculative(), be = backend();
        section("Inference engine");
        kv("Backend", string_at(be, "name"));
        kv("Active profile", method_label(current_.data));
        if (bool_at(gl, "active")) {
            const int bits = (int) number_at(gl, "basin_bits", 0);
            kv("Draft / adapter", string_at(gl, "draft_name"));
            kv("BasinKV cold tier", bits == 4 ? "WHT4" : bits == 8 ? "INT8" : "native (<=4096)");
            kv("Active ubatch", fmt_num(number_at(gl, "ubatch", 0)));
            kv("Promoted gates", fmt_num(number_at(gl, "promoted", 0)));
            kv("Prompt n-gram", bool_at(gl, "ngram") ? ("enabled (" + fmt_num(number_at(gl, "ngram_rounds_total", 0)) + " rd)") : "disabled");
            kv("Continuation reuses", fmt_commas(number_at(gl, "continuation_reuses", 0)));
            kv("Cache hit rate", fmt_num(number_at(gl, "cache_hit_rate", 0) * 100.0, 1) + "%");
            kv("Prefill progress", fmt_commas(number_at(gl, "last_prefill_done", 0)) + " / " + fmt_commas(number_at(gl, "last_prompt_tokens", 0)));
        } else {
            const json exp = object_at(current_.data, "experts");
            kv("Expert pool", bool_at(exp, "available") ? fmt_commas(number_at(exp, "resident", 0)) + " / " + fmt_commas(number_at(exp, "total", 0)) : "-");
            kv("GPU layers requested", fmt_num(number_at(be, "gpu_layers_requested", 0)));
        }

        section("Speculative decoding");
        const double acc = number_at(spec, "acceptance_rate");
        kv("Drafted / accepted", fmt_commas(number_at(spec, "drafted_tokens", 0)) + " / " + fmt_commas(number_at(spec, "accepted_tokens", 0)));
        kv("Acceptance rate", std::isfinite(acc) ? fmt_num(acc * 100.0, 1) + "%" : "-");
        if (bool_at(gl, "active")) {
            kv("Committed / round", fmt_num(number_at(gl, "commit_per_round", 0), 2) + " tok/rd");
            kv("Avg proposal / verify", fmt_num(number_at(gl, "proposal_ms_per_round", 0), 2) + " / " + fmt_num(number_at(gl, "verify_ms_per_round", 0), 2) + " ms");
            kv("Last proposal / verify", fmt_num(number_at(gl, "last_proposal_ms", 0), 2) + " / " + fmt_num(number_at(gl, "last_verify_ms", 0), 2) + " ms");
            kv("Last round total", fmt_num(number_at(gl, "last_round_ms", 0), 2) + " ms");
        }
    }

    void draw_hardware() {
        const json mem = memory(), gpu = object_at(mem, "vram"), ram = object_at(mem, "system_ram");
        const json hw = hardware(), sensors = object_at(hw, "gpu");
        section("GPU");
        kv("Device", string_at(gpu, "device_name", string_at(backend(), "active_device")));
        kv("VRAM used / total", fmt_mem_pair(gpu));
        kv("VRAM headroom", fmt_bytes(number_at(gpu, "free_bytes")));
        kv("Utilization", std::isfinite(number_at(sensors, "gpu_utilization_percent")) ? fmt_num(number_at(sensors, "gpu_utilization_percent"), 0) + "%" : "-");
        kv("Temperature / power", (std::isfinite(number_at(sensors, "temperature_c")) ? fmt_num(number_at(sensors, "temperature_c"), 0) + " C" : "-") + " / " +
                                  (std::isfinite(number_at(sensors, "power_w")) ? fmt_num(number_at(sensors, "power_w"), 1) + " W" : "-"));
        const double tx = number_at(sensors, "pcie_tx_kib_s"), rx = number_at(sensors, "pcie_rx_kib_s");
        kv("PCIe TX / RX", (std::isfinite(tx) ? fmt_num(tx / 1024.0, 1) : "-") + " / " + (std::isfinite(rx) ? fmt_num(rx / 1024.0, 1) : "-") + " MiB/s");

        section("Host memory & CPU");
        kv("RAM used / total", fmt_mem_pair(ram));
        kv("RAM available", fmt_bytes(number_at(ram, "available_bytes")));
        kv("CPU utilization", std::isfinite(number_at(hw, "cpu_utilization_percent")) ? fmt_num(number_at(hw, "cpu_utilization_percent"), 1) + "%" : "-");
    }

    void draw_github() {
        section("GitHub · " + opts_.github_repo);
        if (!opts_.github_enabled) {
            add(c_.muted + "GitHub integration disabled (--no-github).");
            return;
        }
        const gh_snapshot snap = gh_.snapshot();
        add(c_.muted + snap.status + "  (r to refresh)");
        add("");
        add(c_.amber + c_.bold + "Open pull requests" + c_.reset);
        if (snap.prs.empty()) add(c_.muted + "None loaded.");
        for (const auto & pr : snap.prs) {
            add(c_.fg + "#" + pad_ascii(std::to_string(pr.number), 5) + " " +
                clip_text(pr.title, std::max(20, width_ - 28)) + c_.muted + "  @" + pr.author + " " + pr.updated);
        }
        add("");
        add(c_.amber + c_.bold + "Open issues" + c_.reset);
        if (snap.issues.empty()) add(c_.muted + "None loaded.");
        for (const auto & is : snap.issues) {
            add(c_.fg + "#" + pad_ascii(std::to_string(is.number), 5) + " " +
                clip_text(is.title, std::max(20, width_ - 28)) + c_.muted + "  @" + is.author + " " + is.updated);
        }
    }

    void draw_connect() {
        section("Connection");
        kv("Server URL", api_.url());
        kv("Status", current_.connected ? "Connected" : ("Disconnected (" + current_.error + ")"));
        kv("Uptime", fmt_uptime(number_at(server(), "uptime_seconds")));
        kv("Active profile", method_label(current_.data));
        kv("Selected startup", selected_method_);
        if (!profile_message_.empty()) kv("Profile save", profile_message_);
        add("");
        add(c_.muted + "bel-monitor is read-only and never interrupts inference or restarts bel-server.");
        add(c_.muted + "For Glimmer, pass --glimmer-mode, --glimmer-draft, or --glimmer-solo to bel-server.");
    }

    void draw_help() {
        section("Keyboard shortcuts");
        kv("1 - 6", "Switch view (Overview, Serving, Engine, Hardware, GitHub, Connect)");
        kv("Space", "Pause / resume polling");
        kv("r", "Force immediate refresh");
        kv("t", "Toggle 24-bit color / 16-color ANSI theme");
        kv("c / s", "Cycle / save next-launch generic server profile");
        kv("/", "Filter serving view");
        kv("? / q", "Toggle help / quit (never stops bel-server)");
    }

    void draw_footer() {
        rule();
        const std::string keys = width_ < 92
            ? "1-6 views  Space pause  r refresh  t theme  ? help  q quit"
            : "1-6 views   Space pause   r refresh   t theme   c/s profile   / filter   ? help   q quit";
        const std::string right = current_.connected ? (c_.ok + "LIVE") : (c_.red + "DISCONNECTED");
        const int gap = std::max(1, width_ - display_width(keys) - display_width(right));
        add(c_.muted + keys + std::string((size_t) gap, ' ') + right);
    }

    void cycle_method() {
        const json supported = array_at(speculative(), "supported_methods");
        methods_.clear();
        for (const auto & m : supported) if (m.is_string()) methods_.push_back(m.get<std::string>());
        if (methods_.empty()) methods_ = {"none", "ngram-mod"};
        auto it = std::find(methods_.begin(), methods_.end(), selected_method_);
        selected_method_ = (it == methods_.end() || ++it == methods_.end()) ? methods_.front() : *it;
        profile_message_.clear();
    }

    void save_method() {
        profile_message_ = api_.save_profile(selected_method_);
        update();
    }
};

} // namespace

int main(int argc, char ** argv) {
    try {
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
#if !defined(_WIN32)
        std::signal(SIGWINCH, on_signal);
#endif
        options opts = parse_args(argc, argv);
        client api(opts);
        github_fetcher gh(opts.github_enabled, opts.github_repo);
        monitor app(opts, api, gh);
        app.update();
        if (opts.once || !app.interactive()) {
            const auto [cols, rows] = app.size(opts.columns, opts.rows);
            app.render(cols, rows, true);
            return 0;
        }
        app.begin();
        auto last_poll = std::chrono::steady_clock::now();
        while (!g_stop) {
            const auto [cols, rows] = app.size(opts.columns, opts.rows);
            app.render(cols, rows, false);
            const char key = app.read_key(100);
            if (key == 'q' || key == 'Q') break;
            if (key) app.key(key);
            const auto now = std::chrono::steady_clock::now();
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_poll).count();
            if (!app.frozen() && elapsed_ms >= opts.interval_ms) {
                app.update();
                last_poll = std::chrono::steady_clock::now();
            }
        }
        app.restore();
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "bel-monitor: " << e.what() << '\n';
        return 2;
    }
}
