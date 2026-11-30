#include "json.h"
#include "httplib.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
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

using json = common_json;

namespace {

struct options {
    std::string url = "http://127.0.0.1:8080";
    std::string api_key;
    int view = 1;
    int columns = 0;
    int rows = 0;
    bool once = false;
    bool ansi = false;
};

struct response {
    json data;
    bool connected = false;
    std::string error = "not connected";
};

std::string env(const char * name) {
    const char * value = std::getenv(name);
    return value ? value : "";
}

std::string help_text() {
    return "Usage: bel-monitor [--url URL] [--api-key KEY] [--once] [--cols N] [--rows N] [--ansi]\n"
           "Views: 1-7 | c choose next-launch method | s save method | r refresh | t theme | / filter | ? help | q quit\n";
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
        } else if (arg == "--url") {
            o.url = value("--url");
        } else if (arg == "--api-key") {
            o.api_key = value("--api-key");
        } else if (arg == "--cols") {
            o.columns = std::stoi(value("--cols"));
        } else if (arg == "--rows") {
            o.rows = std::stoi(value("--rows"));
        } else if (arg == "--once") {
            o.once = true;
        } else if (arg == "--ansi") {
            o.ansi = true;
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
};

endpoint parse_endpoint(const std::string & url) {
    std::string rest = url;
    if (rest.rfind("http://", 0) == 0) {
        rest.erase(0, 7);
    } else {
        throw std::runtime_error("bel-monitor supports local HTTP server URLs");
    }
    endpoint out;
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

std::string string_at(const json & value, const std::string & key, const std::string & fallback = "Unavailable") {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_string()) return fallback;
    return value.at(key).get<std::string>();
}

double number_at(const json & value, const std::string & key, double fallback = NAN) {
    if (!value.is_object() || !value.contains(key) || !value.at(key).is_number()) return fallback;
    return value.at(key).get<double>();
}

std::string fmt(double n, int precision = 0) {
    if (!std::isfinite(n)) return "Unavailable";
    std::ostringstream out;
    if (precision > 0) out << std::fixed << std::setprecision(precision);
    out << n;
    return out.str();
}

std::string count(double n) {
    if (!std::isfinite(n)) return "Unavailable";
    std::ostringstream out;
    out << std::fixed << std::setprecision(0) << n;
    return out.str();
}

std::string repeat_utf8(const std::string & value, int count) {
    std::string result;
    for (int i = 0; i < count; ++i) result += value;
    return result;
}

std::string method_name(const json & data) {
    const json methods = array_at(object_at(data, "speculative"), "methods");
    if (methods.empty()) return "Ordinary decoding";
    std::string result;
    for (const auto & method : methods) {
        if (!result.empty()) result += ", ";
        result += method.is_string() ? method.get<std::string>() : "Unknown";
    }
    return result;
}

std::string value_or_unavailable(const json & object, const std::string & key, const std::string & suffix = "") {
    if (!object.is_object() || !object.contains(key) || object.at(key).is_null()) return "Unavailable";
    const auto & item = object.at(key);
    if (item.is_number()) return fmt(item.get<double>()) + suffix;
    if (item.is_string()) return item.get<std::string>() + suffix;
    if (item.is_boolean()) return item.get<bool>() ? "Yes" : "No";
    return "Unavailable";
}

class client {
public:
    explicit client(const options & o) : endpoint_(parse_endpoint(o.url)), api_key_(o.api_key) {}

    response get() const {
        httplib::Client http(endpoint_.host, endpoint_.port);
        http.set_connection_timeout(1, 0);
        http.set_read_timeout(2, 0);
        http.set_write_timeout(2, 0);
        httplib::Headers headers;
        if (!api_key_.empty()) headers.emplace("Authorization", "Bearer " + api_key_);
        const std::string path = endpoint_.base_path + "/betelgeuse/telemetry";
        const auto res = http.Get(path.c_str(), headers);
        if (!res) return {{}, false, "cannot connect to " + endpoint_.host + ":" + std::to_string(endpoint_.port)};
        if (res->status != 200) return {{}, false, "telemetry returned HTTP " + std::to_string(res->status)};
        try {
            return {json::parse(res->body), true, {}};
        } catch (const std::exception & e) {
            return {{}, false, std::string("invalid telemetry response: ") + e.what()};
        }
    }

    std::string save_profile(const std::string & method) const {
        httplib::Client http(endpoint_.host, endpoint_.port);
        http.set_connection_timeout(1, 0);
        http.set_read_timeout(2, 0);
        httplib::Headers headers;
        if (!api_key_.empty()) headers.emplace("Authorization", "Bearer " + api_key_);
        json body = json::object();
        body["speculative_method"] = method;
        const std::string path = endpoint_.base_path + "/betelgeuse/telemetry/profile";
        const auto res = http.Post(path.c_str(), headers, body.dump(), "application/json");
        if (!res) return "cannot connect to server";
        if (res->status != 200) return "profile save failed with HTTP " + std::to_string(res->status);
        return "Saved for next launch. Restart required before the method becomes active.";
    }

private:
    endpoint endpoint_;
    std::string api_key_;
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
            SetConsoleMode(handle_, old_output_mode_ | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        }
#else
        input_ = isatty(STDIN_FILENO);
        output_ = isatty(STDOUT_FILENO);
        if (input_ && tcgetattr(STDIN_FILENO, &old_termios_) == 0) {
            termios raw = old_termios_;
            raw.c_lflag &= (tcflag_t) ~(ICANON | ECHO);
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            tcsetattr(STDIN_FILENO, TCSANOW, &raw);
            raw_enabled_ = true;
        }
#endif
    }

    ~terminal() { restore(); }

    bool interactive() const { return input_ && output_; }

    void begin() {
        if (!interactive()) return;
#if defined(_WIN32)
        if (handle_) SetConsoleMode(handle_, old_output_mode_ | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
#else
        if (input_ && !raw_enabled_ && tcgetattr(STDIN_FILENO, &old_termios_) == 0) {
            termios raw = old_termios_;
            raw.c_lflag &= (tcflag_t) ~(ICANON | ECHO);
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            tcsetattr(STDIN_FILENO, TCSANOW, &raw);
            raw_enabled_ = true;
        }
#endif
        std::cout << "\033[?1049h\033[?25l\033[2J" << std::flush;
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
        if (interactive()) std::cout << "\033[0m\033[?25h\033[?1049l" << std::flush;
    }

    char read_key(int timeout_ms) {
#if defined(_WIN32)
        const int rounds = std::max(1, timeout_ms / 20);
        for (int i = 0; i < rounds; ++i) {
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
        timeval timeout{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
        if (select(STDIN_FILENO + 1, &set, nullptr, nullptr, &timeout) <= 0) return 0;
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
        return {c > 0 ? c : 120, r > 0 ? r : 32};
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
#if defined(_WIN32)
    HANDLE handle_ = nullptr;
    DWORD old_output_mode_ = 0;
#else
    termios old_termios_{};
    bool raw_enabled_ = false;
#endif
};

struct colors {
    std::string reset = "\033[0m";
    std::string bold = "\033[1m";
    std::string red, amber, fg, muted, line, dim, bg, bfg, red_bg, amber_bg;

    explicit colors(bool ansi) {
        if (ansi) {
            red = "\033[91m"; amber = "\033[93m"; fg = "\033[97m"; muted = "\033[37m";
            line = "\033[90m"; dim = "\033[90m"; bg = "\033[40m"; bfg = "\033[30m";
            red_bg = "\033[41m"; amber_bg = "\033[43m";
        } else {
            red = "\033[38;2;220;102;109m"; amber = "\033[38;2;237;170;67m";
            fg = "\033[38;2;233;225;223m"; muted = "\033[38;2;144;134;138m";
            line = "\033[38;2;75;55;62m"; dim = "\033[38;2;65;48;54m";
            bg = "\033[48;2;16;15;17m"; bfg = "\033[38;2;16;15;17m";
            red_bg = "\033[48;2;152;30;50m"; amber_bg = "\033[48;2;237;170;67m";
        }
    }
};

class monitor {
public:
    monitor(options opts, client & api) : opts_(std::move(opts)), api_(api), colors_(opts_.ansi) {}

    void update() {
        current_ = api_.get();
    }

    void render(int cols, int rows, bool once) {
        width_ = cols - 1;
        height_ = rows;
        frame_.clear();
        if (cols < 80 || rows < 28) {
            add(colors_.red + colors_.bold + " BETELGEUSE " + colors_.reset + colors_.muted + "Resize terminal to at least 80 x 24.");
            add(colors_.muted + "Current: " + std::to_string(cols) + " x " + std::to_string(rows) + "   |   q quit");
        } else {
            header();
            if (help_) help_view();
            else switch (opts_.view) {
                case 1: overview(); break;
                case 2: serving(); break;
                case 3: requests(); break;
                case 4: engine(); break;
                case 5: hardware(); break;
                case 6: logs(); break;
                case 7: connect(); break;
            }
            while ((int) frame_.size() < height_ - 3) add("");
            rule();
            add(colors_.muted + "1-7 views  / filter  Space freeze display  c next method  s save  r refresh  t theme  ? help  q quit");
            add(colors_.muted + (current_.connected ? "Live telemetry" : "Disconnected") + "  |  " + method_status());
        }
        std::ostream & out = std::cout;
        if (!once && terminal_.interactive()) out << "\033[H\033[J";
        for (const auto & line : frame_) out << colors_.bg << line << colors_.reset << "\033[K\n";
        out << colors_.reset << std::flush;
    }

    char read_key(int timeout_ms) { return terminal_.read_key(timeout_ms); }
    bool interactive() const { return terminal_.interactive(); }
    std::pair<int, int> size(int cols, int rows) const { return terminal_.size(cols, rows); }
    void begin() { terminal_.begin(); }
    void restore() { terminal_.restore(); }

    void key(char c) {
        if (c >= '1' && c <= '7') { opts_.view = c - '0'; help_ = false; }
        else if (c == 'c' || c == 'C') cycle_method();
        else if (c == 's' || c == 'S') save_method();
        else if (c == 'r' || c == 'R') update();
        else if (c == 't' || c == 'T') { opts_.ansi = !opts_.ansi; colors_ = colors(opts_.ansi); }
        else if (c == '?') help_ = !help_;
        else if (c == '/') filter_ = terminal_.prompt_line("Filter requests (empty clears): ");
        else if (c == ' ') frozen_ = !frozen_;
    }

    bool frozen() const { return frozen_; }

private:
    options opts_;
    client & api_;
    terminal terminal_;
    colors colors_;
    response current_;
    std::vector<std::string> frame_;
    std::vector<double> generation_history_;
    std::vector<double> prompt_history_;
    std::vector<std::string> methods_;
    std::string selected_method_ = "none";
    std::string profile_message_;
    std::string filter_;
    bool help_ = false;
    bool frozen_ = false;
    int width_ = 120;
    int height_ = 32;

    json server() const { return object_at(current_.data, "server"); }
    json model() const { return object_at(current_.data, "model"); }
    json performance() const { return object_at(current_.data, "performance"); }
    json context() const { return object_at(current_.data, "context"); }
    json memory() const { return object_at(current_.data, "memory"); }
    json speculative() const { return object_at(current_.data, "speculative"); }

    std::string active_method() const { return method_name(current_.data); }
    std::string configured_method() const { return string_at(speculative(), "configured_method", "none"); }
    std::string method_status() const {
        if (!profile_message_.empty()) return profile_message_;
        if (boolean(speculative(), "restart_required")) return "Restart required for " + configured_method();
        return "Active method: " + active_method();
    }

    static bool boolean(const json & object, const std::string & key, bool fallback = false) {
        if (!object.is_object() || !object.contains(key) || !object.at(key).is_boolean()) return fallback;
        return object.at(key).get<bool>();
    }

    void update_methods() {
        methods_.clear();
        const json methods = array_at(speculative(), "supported_methods");
        for (const auto & method : methods) if (method.is_string()) methods_.push_back(method.get<std::string>());
        if (methods_.empty()) methods_ = {"none", "ngram-mod"};
        const std::string configured = configured_method();
        if (std::find(methods_.begin(), methods_.end(), configured) == methods_.end()) methods_.push_back(configured);
        if (selected_method_.empty() || std::find(methods_.begin(), methods_.end(), selected_method_) == methods_.end()) {
            selected_method_ = configured;
        }
    }

    void cycle_method() {
        update_methods();
        if (methods_.empty()) return;
        auto it = std::find(methods_.begin(), methods_.end(), selected_method_);
        selected_method_ = it == methods_.end() || ++it == methods_.end() ? methods_.front() : *it;
        profile_message_.clear();
    }

    void save_method() {
        update_methods();
        profile_message_ = api_.save_profile(selected_method_);
        update();
    }

    void add(const std::string & value) { frame_.push_back(colors_.bg + value + colors_.reset); }
    void blank() { add(""); }
    void rule() { add(colors_.line + std::string(std::max(0, width_), '-') + colors_.reset); }
    void section(const std::string & title) { blank(); add(colors_.red + colors_.bold + title + colors_.reset); rule(); }
    void kv(const std::string & key, const std::string & value) { add(colors_.muted + pad(key, 27) + colors_.fg + value); }

    static std::string pad(const std::string & value, int width) {
        if ((int) value.size() >= width) return value.substr(0, std::max(0, width));
        return value + std::string(width - value.size(), ' ');
    }

    std::string logo_line(int row, bool large) const {
        static const std::vector<std::string> small = {"...RR...", ".R.RR...", "..RRRR..", "RRRAARRR", "RRRAARRR", "..RRRR..", "...RR.R.", "...RR..."};
        static const std::vector<std::string> big = {".....RR.....", ".R...RR.....", ".....RR.....", "...RRRRR....", "...RRAAR....", "RRRRAAAARRR.", "RRRRAAAARRR.", "...RRAAR....", ".....RR.....", ".....RR..R..", ".....RR.....", "............"};
        const auto & pixels = large ? big : small;
        const std::string & top = pixels[row * 2], & bottom = pixels[row * 2 + 1];
        std::string result;
        for (size_t i = 0; i < top.size(); ++i) {
            const char a = top[i], b = bottom[i];
            const std::string & fg = a == 'R' ? colors_.red : a == 'A' ? colors_.amber : colors_.bfg;
            const std::string & bg = b == 'R' ? colors_.red_bg : b == 'A' ? colors_.amber_bg : colors_.bg;
            result += fg + bg + "\342\226\200";
        }
        return result + colors_.reset + colors_.bg;
    }

    void header() {
        const auto [cols, rows] = std::pair<int, int>{width_ + 1, height_};
        const bool large = rows >= 34 && cols >= 100;
        const int n = large ? 6 : 4;
        const std::string state = current_.connected ? string_at(server(), "state", "Connected") : "DISCONNECTED";
        std::vector<std::string> labels = {
            colors_.red + colors_.bold + "BETELGEUSE" + colors_.reset + colors_.muted + "  /  Inference monitor",
            colors_.amber + "A L P H A - O R I O N I S" + colors_.reset + colors_.muted + "  \302\267  v0.9.0",
            colors_.fg + string_at(model(), "name", "Waiting for bel-server") + colors_.muted + "  /  " + string_at(model(), "format", "model unknown"),
            colors_.muted + opts_.url + "  " + colors_.amber + "\342\227\217 " + state + colors_.reset,
        };
        if (large) {
            labels.push_back(colors_.muted + "Backend: " + string_at(object_at(current_.data, "backend"), "name"));
            labels.push_back(colors_.muted + "Read-only monitor \302\267 live telemetry");
        }
        for (int i = 0; i < n; ++i) add(logo_line(i, large) + "  " + labels[i]);
        static const std::vector<std::string> tabs = {"Overview", "Serving", "Requests", "Engine", "Hardware", "Logs", "Connect"};
        static const std::vector<std::string> compact_tabs = {"Overview", "Serve", "Req", "Engine", "HW", "Logs", "Link"};
        const auto & visible_tabs = cols < 97 ? compact_tabs : tabs;
        std::string menu;
        for (int i = 0; i < 7; ++i) {
            if (i + 1 == opts_.view) menu += colors_.red + colors_.bold + "[" + std::to_string(i + 1) + " " + visible_tabs[i] + "]" + colors_.reset + " ";
            else menu += colors_.muted + " " + std::to_string(i + 1) + " " + visible_tabs[i] + " " + colors_.reset + " ";
        }
        add(menu);
        rule();
    }

    std::string progress(double percent, int size = 32) const {
        if (!std::isfinite(percent)) return "Unavailable";
        const int n = std::max(0, std::min(100, (int) percent)) * size / 100;
        return colors_.red + repeat_utf8("\342\226\210", n) + colors_.dim + repeat_utf8("\342\226\221", size - n) + colors_.reset;
    }

    void cards(const std::vector<std::string> & labels, const std::vector<std::string> & values,
               const std::vector<std::string> & details, const std::vector<double> & percentages) {
        const int inner = std::max(8, (width_ + 1) / 4 - 3);
        std::string row;
        for (size_t i = 0; i < labels.size(); ++i) {
            row += colors_.line + "\342\225\255\342\224\200" + colors_.muted + labels[i] + colors_.line +
                   repeat_utf8("\342\224\200", std::max(0, inner - (int) labels[i].size() - 1)) + "\342\225\256 " + colors_.reset;
        }
        add(row);
        row.clear();
        for (const auto & value : values) {
            row += colors_.line + "\342\224\202 " + colors_.bold + colors_.fg + pad(value, inner - 2) + colors_.reset + colors_.line + " \342\224\202 ";
        }
        add(row);
        row.clear();
        for (const auto & detail : details) {
            row += colors_.line + "\342\224\202 " + colors_.muted + pad(detail, inner - 2) + colors_.reset + colors_.line + " \342\224\202 ";
        }
        add(row);
        row.clear();
        for (size_t i = 0; i < labels.size(); ++i) {
            std::string bar = std::isfinite(percentages[i]) ? progress(percentages[i], inner - 2) : colors_.muted + pad("Unavailable", inner - 2) + colors_.reset;
            row += colors_.line + "\342\224\202 " + bar + colors_.line + " \342\224\202 ";
        }
        add(row);
        row.clear();
        for (size_t i = 0; i < labels.size(); ++i) {
            row += colors_.line + "\342\225\260" + repeat_utf8("\342\224\200", inner) + "\342\225\257 " + colors_.reset;
        }
        add(row);
    }

    void request_table(int max_rows = -1) {
        const json rows = array_at(current_.data, "requests");
        add(colors_.muted + "TASK     STATE     PROMPT   OUTPUT   TOK/S      METHOD");
        int count_rows = 0;
        for (const auto & row : rows) {
            if (!row.is_object()) continue;
            const std::string task = value_or_unavailable(row, "task_id");
            const std::string line = task + "  Generating  " + count(number_at(row, "prompt_tokens")) + "  " +
                count(number_at(row, "generated_tokens")) + "  " + fmt(number_at(object_at(row, "timings"), "predicted_per_second"), 1) +
                "  " + method_name(current_.data);
            if (!filter_.empty() && line.find(filter_) == std::string::npos) continue;
            add(colors_.fg + line);
            if (max_rows >= 0 && ++count_rows >= max_rows) break;
        }
        if (rows.empty()) add(colors_.muted + "No active requests.");
        else if (count_rows == 0 && max_rows < 0) add(colors_.muted + "No requests match the current filter.");
    }

    void overview() {
        const json perf = performance(), ctx = context(), mem = memory();
        const double cap = number_at(ctx, "capacity_tokens"), used = number_at(ctx, "active_tokens");
        const double pct = cap > 0 && std::isfinite(used) ? used * 100.0 / cap : NAN;
        add(colors_.red + colors_.bold + "Model state" + colors_.reset + "  " + colors_.amber + string_at(server(), "state", current_.connected ? "Idle" : "Disconnected") +
            colors_.reset + "  " + colors_.fg + count(used) + " / " + count(cap) + " tokens");
        add(progress(pct, width_ - 2));
        blank();
        const json backend = object_at(current_.data, "backend"), gpu = object_at(mem, "vram");
        const bool gpu_available = boolean(gpu, "available");
        const double generation = number_at(perf, "generation_tokens_per_second");
        const double prefill = number_at(perf, "prompt_tokens_per_second");
        cards({"Speed", "GPU load", "VRAM", "Temp"},
              {fmt(generation, 1) + " tok/s", "Unavailable", gpu_available ? value_or_unavailable(gpu, "used_bytes") : "Unavailable", "Unavailable"},
              {active_method(), string_at(backend, "active_device", "Unavailable"), "live memory", "device sensor"},
              {NAN, NAN, NAN, NAN});
        cards({"Power", "PCIe", "CPU", "Prefill"},
              {"Unavailable", "Unavailable", "Unavailable", fmt(prefill, 1) + " tok/s"},
              {"device sensor", "transfer rate", "host details", "last prompt"},
              {NAN, NAN, NAN, NAN});
        if (width_ >= 96) {
            const int left = std::min(55, std::max(25, width_ - 48));
            const int right = width_ - left - 2;
            add(colors_.red + colors_.bold + pad("Context / memory", left) + colors_.reset + "  " + colors_.red + colors_.bold + "Recent requests" + colors_.reset);
            add(colors_.fg + pad("Context " + count(used) + " / " + count(cap), left) + "  " + colors_.muted + pad("TASK      STATE     PROMPT   OUTPUT   TOK/S", right));
            add(progress(pct, left - 2) + "  " + colors_.fg + pad("No time series is exposed by the telemetry API.", right));
            add(colors_.fg + pad("Experts " + value_or_unavailable(object_at(current_.data, "experts"), "resident") + " / " + value_or_unavailable(object_at(current_.data, "experts"), "total"), left) + "  " + colors_.muted + pad("", right));
            add(colors_.muted + pad("Expert map unavailable", left) + "  " + colors_.muted + pad("", right));
            add(colors_.fg + pad("RAM " + (boolean(object_at(mem, "system_ram"), "available") ? value_or_unavailable(object_at(mem, "system_ram"), "used_bytes") + " bytes" : "Unavailable"), left) + "  " + colors_.muted + pad("", right));
            const json rows = array_at(current_.data, "requests");
            for (size_t i = 0; i < 4; ++i) {
                std::string row;
                if (i < rows.size()) {
                    const json & request = rows[i];
                    row = pad(value_or_unavailable(request, "task_id"), 10) + pad("Generating", 10) +
                          pad(value_or_unavailable(request, "prompt_tokens"), 9) + pad(value_or_unavailable(request, "generated_tokens"), 9) +
                          fmt(number_at(object_at(request, "timings"), "predicted_per_second"), 1);
                } else {
                    row = "No active requests";
                }
                add(colors_.fg + pad("", left) + "  " + colors_.muted + pad(row, right));
            }
        } else {
            section("Context / memory");
            kv("Context", std::isfinite(pct) ? count(used) + " / " + count(cap) + " (" + fmt(pct, 1) + "%)" : "Unavailable");
            kv("Active requests", count(number_at(server(), "active_requests")));
            kv("VRAM", gpu_available ? value_or_unavailable(gpu, "used_bytes") + " bytes" : "Unavailable");
            kv("System RAM", boolean(object_at(mem, "system_ram"), "available") ? value_or_unavailable(object_at(mem, "system_ram"), "used_bytes") + " bytes" : "Unavailable");
            section("Recent requests");
            request_table(4);
        }
    }

    void serving() {
        section("Serving / active slots");
        const json slots = array_at(current_.data, "slots");
        if (slots.empty()) add(colors_.muted + "No slot telemetry available.");
        for (const auto & slot : slots) {
            const bool active = boolean(slot, "active");
            const std::string id = value_or_unavailable(slot, "id");
            add(colors_.red + colors_.bold + "Slot " + id + colors_.reset + "  " + colors_.amber + (active ? "GENERATING" : "IDLE") + colors_.reset);
            kv("Context", count(number_at(slot, "context_tokens")) + " / " + count(number_at(slot, "context_capacity_tokens")));
            kv("Prompt / output", count(number_at(slot, "prompt_tokens")) + " / " + count(number_at(slot, "generated_tokens")) + " tokens");
            kv("Generation", fmt(number_at(object_at(slot, "timings"), "predicted_per_second"), 1) + " tok/s");
            kv("Execution", method_name(current_.data));
            kv("Acceptance", value_or_unavailable(speculative(), "acceptance_rate"));
            rule();
        }
        kv("Next launch", selected_method_);
        kv("Profile", method_status());
    }

    void requests() { section("Active requests"); kv("Filter", filter_.empty() ? "none" : filter_); request_table(); }

    void engine() {
        const json expert = object_at(current_.data, "experts"), mla = object_at(current_.data, "mla");
        const json spec = speculative();
        section("Expert residency / physical layers");
        kv("Expert residency", boolean(expert, "available") ? count(number_at(expert, "resident")) + " / " + count(number_at(expert, "total")) : "Unavailable");
        kv("CPU offloaded", value_or_unavailable(expert, "cpu_offloaded"));
        kv("Recurrent core", current_.data.contains("recurrent_core") ? "Available" : "Unavailable");
        kv("Global KV bytes", boolean(object_at(memory(), "kv_cache"), "available") ? value_or_unavailable(object_at(memory(), "kv_cache"), "used_bytes") : "Unavailable");
        kv("Routing oracle", value_or_unavailable(object_at(current_.data, "oracle"), "enabled"));
        section("Speculative decoding");
        kv("Active method", active_method());
        kv("Drafted tokens", count(number_at(spec, "drafted_tokens")));
        kv("Accepted tokens", count(number_at(spec, "accepted_tokens")));
        const double acceptance = number_at(spec, "acceptance_rate");
        kv("Acceptance rate", std::isfinite(acceptance) ? fmt(acceptance * 100.0, 1) + "%" : "Unavailable");
        kv("ngram cache", value_or_unavailable(spec, "ngram_cache_bytes") + " bytes");
        kv("Effective generation speed", fmt(number_at(performance(), "effective_generation_tokens_per_second"), 1) + " tok/s");
        const double improvement = number_at(spec, "performance_improvement_over_ordinary");
        kv("Speed vs ordinary probes", std::isfinite(improvement) ? fmt(improvement * 100.0, 1) + "%" : "Collecting");
        section("MLA / verification");
        kv("MLA", boolean(mla, "available") ? (boolean(mla, "enabled") ? "Enabled" : "Disabled") : "Unavailable");
        kv("Attention visits", value_or_unavailable(mla, "visits"));
        kv("Exact target verification", "Target model");
    }

    void hardware() {
        const json backend = object_at(current_.data, "backend"), mem = memory();
        const json gpu = object_at(mem, "vram"), ram = object_at(mem, "system_ram");
        section("GPU / active device");
        kv("Backend", string_at(backend, "name"));
        kv("Device", string_at(backend, "active_device"));
        kv("VRAM", boolean(gpu, "available") ? value_or_unavailable(gpu, "used_bytes") + " / " + value_or_unavailable(gpu, "total_bytes") + " bytes" : "Unavailable");
        kv("GPU layers requested", value_or_unavailable(backend, "gpu_layers_requested"));
        section("Host / CPU");
        kv("System RAM", boolean(ram, "available") ? value_or_unavailable(ram, "used_bytes") + " / " + value_or_unavailable(ram, "total_bytes") + " bytes" : "Unavailable");
        kv("CPU offloaded experts", value_or_unavailable(object_at(current_.data, "experts"), "cpu_offloaded"));
        kv("Device details", "Unavailable");
    }

    void logs() {
        section("Server event stream");
        add(colors_.muted + "bel-server does not expose logs through the shared telemetry API.");
        add(colors_.muted + "Read the bel-server console or configured log file for live events.");
    }

    void connect() {
        section("Connection / startup profile");
        kv("Endpoint", opts_.url);
        kv("Telemetry", current_.connected ? "Connected \302\267 JSON schema " + fmt(number_at(current_.data, "schema_version")) : current_.error);
        kv("Active method", active_method());
        kv("Next launch", configured_method());
        kv("Pending restart", boolean(speculative(), "restart_required") ? "Yes" : "No");
        kv("Selected method", selected_method_);
        if (!profile_message_.empty()) kv("Profile save", profile_message_);
        blank();
        add(colors_.muted + "c selects a startup method. s saves it for the next server launch.");
        add(colors_.muted + "The monitor never restarts bel-server or interrupts requests.");
    }

    void help_view() {
        section("Keyboard shortcuts");
        add(colors_.fg + "1-7 views          c choose next-launch speculative method");
        add(colors_.fg + "s save profile     r refresh telemetry      t switch theme");
        add(colors_.fg + "/ filter requests  Space freeze display    ? help    q quit");
        add(colors_.muted + "Speculative selection applies only after the next manual server restart.");
    }
};

} // namespace

int main(int argc, char ** argv) {
    try {
        options opts = parse_args(argc, argv);
        client api(opts);
        monitor app(opts, api);
        app.update();
        if (opts.once || !app.interactive()) {
            const auto [cols, rows] = app.size(opts.columns, opts.rows);
            app.render(cols, rows, true);
            return 0;
        }
        app.begin();
        while (true) {
            const auto [cols, rows] = app.size(opts.columns, opts.rows);
            app.render(cols, rows, false);
            for (int elapsed = 0; elapsed < 1000; elapsed += 100) {
                const char key = app.read_key(100);
                if (key == 'q' || key == 'Q') {
                    app.restore();
                    return 0;
                }
                if (key) app.key(key);
                if (!app.frozen() && elapsed >= 900) app.update();
            }
        }
    } catch (const std::exception & e) {
        std::cerr << "bel-monitor: " << e.what() << '\n';
        return 2;
    }
}
