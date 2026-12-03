#pragma once

#include "http.h"

#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace minitts::server {

// Parsed server CORS origin allowlist from --cors-origins / "cors_origins".
//
// Supported forms:
//   ""                                    - CORS disabled
//   "*"                                   - allow any request Origin
//   "http://localhost:3000,https://a.com" - comma-separated explicit origins
class CorsOriginPolicy {
public:
    static CorsOriginPolicy parse(std::string_view spec) {
        CorsOriginPolicy policy;
        if (spec.empty()) {
            return policy;
        }
        if (spec == "*") {
            policy.allow_all_ = true;
            return policy;
        }

        size_t start = 0;
        while (start <= spec.size()) {
            const size_t comma = spec.find(',', start);
            const size_t end = comma == std::string_view::npos ? spec.size() : comma;
            const std::string_view entry = trim_ascii_whitespace(spec.substr(start, end - start));
            if (entry.empty()) {
                throw std::runtime_error(
                    "cors_origins contains an empty entry (use '', '*', or a comma-separated list of http(s)://host[:port] origins)");
            }
            if (entry == "*") {
                throw std::runtime_error(
                    "cors_origins cannot combine '*' with specific origins (use '*' alone or list explicit origins)");
            }
            if (!is_valid_origin(entry)) {
                throw std::runtime_error(
                    "invalid CORS origin '" + std::string(entry) +
                    "' (expected http:// or https:// followed by host[:port] with no path or trailing slash)");
            }
            policy.allowed_origins_.emplace(entry);
            if (comma == std::string_view::npos) {
                break;
            }
            start = comma + 1;
        }
        return policy;
    }

    std::string match(const HttpRequest & request) const {
        if (!allow_all_ && allowed_origins_.empty()) {
            return "";
        }
        const auto it = request.headers.find("origin");
        if (it == request.headers.end() || it->second.empty()) {
            return "";
        }
        return match_origin(it->second);
    }

    std::string match_origin(std::string_view origin) const {
        if (origin.empty() || has_control_char(origin)) {
            return "";
        }
        if (allow_all_) {
            return std::string(origin);
        }
        if (allowed_origins_.find(std::string(origin)) != allowed_origins_.end()) {
            return std::string(origin);
        }
        return "";
    }

    bool enabled() const noexcept {
        return allow_all_ || !allowed_origins_.empty();
    }

private:
    static std::string_view trim_ascii_whitespace(std::string_view value) noexcept {
        while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
            value.remove_prefix(1);
        }
        while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) {
            value.remove_suffix(1);
        }
        return value;
    }

    static bool has_control_char(std::string_view value) noexcept {
        for (const char ch : value) {
            const unsigned char uch = static_cast<unsigned char>(ch);
            if (uch < 0x20 || uch == 0x7f) {
                return true;
            }
        }
        return false;
    }

    static bool is_valid_port(std::string_view port) noexcept {
        if (port.empty() || port.size() > 5) {
            return false;
        }
        int value = 0;
        for (const char ch : port) {
            if (ch < '0' || ch > '9') {
                return false;
            }
            value = value * 10 + (ch - '0');
        }
        return value >= 1 && value <= 65535;
    }

    static bool is_valid_origin(std::string_view origin) noexcept {
        if (has_control_char(origin)) {
            return false;
        }
        std::string_view authority;
        if (origin.size() > 7 && origin.compare(0, 7, "http://") == 0) {
            authority = origin.substr(7);
        } else if (origin.size() > 8 && origin.compare(0, 8, "https://") == 0) {
            authority = origin.substr(8);
        } else {
            return false;
        }
        if (authority.empty()) {
            return false;
        }

        // Bracketed IPv6 literal: [::1] or [::1]:3000
        if (authority.front() == '[') {
            const size_t close = authority.find(']');
            if (close == std::string_view::npos || close <= 1) {
                return false;
            }
            const std::string_view ipv6 = authority.substr(1, close - 1);
            for (const char ch : ipv6) {
                const bool hex = (ch >= '0' && ch <= '9') ||
                    (ch >= 'a' && ch <= 'f') ||
                    (ch >= 'A' && ch <= 'F');
                if (!hex && ch != ':') {
                    return false;
                }
            }
            const std::string_view rest = authority.substr(close + 1);
            if (rest.empty()) {
                return true;
            }
            return rest.front() == ':' && is_valid_port(rest.substr(1));
        }

        // Hostname or IPv4 literal with optional :port.
        const size_t colon = authority.find(':');
        const std::string_view host = colon == std::string_view::npos
            ? authority
            : authority.substr(0, colon);
        if (host.empty()) {
            return false;
        }
        for (const char ch : host) {
            const bool alnum = (ch >= 'a' && ch <= 'z') ||
                (ch >= 'A' && ch <= 'Z') ||
                (ch >= '0' && ch <= '9');
            if (!alnum && ch != '.' && ch != '-') {
                return false;
            }
        }
        if (colon == std::string_view::npos) {
            return true;
        }
        return is_valid_port(authority.substr(colon + 1));
    }

    bool allow_all_ = false;
    std::unordered_set<std::string> allowed_origins_;
};

// Ensures `Origin` is present in the HTTP `Vary` response header while
// preserving any existing `Vary` values (case-insensitive header lookup and
// token deduplication per RFC 9110 §12.5.5).
inline void append_vary_origin(std::unordered_map<std::string, std::string> & headers) {
    auto ascii_iequals = [](std::string_view a, std::string_view b) noexcept {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            unsigned char ca = static_cast<unsigned char>(a[i]);
            unsigned char cb = static_cast<unsigned char>(b[i]);
            if (ca >= 'A' && ca <= 'Z') {
                ca = static_cast<unsigned char>(ca + ('a' - 'A'));
            }
            if (cb >= 'A' && cb <= 'Z') {
                cb = static_cast<unsigned char>(cb + ('a' - 'A'));
            }
            if (ca != cb) {
                return false;
            }
        }
        return true;
    };
    auto trim = [](std::string_view value) noexcept {
        while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
            value.remove_prefix(1);
        }
        while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) {
            value.remove_suffix(1);
        }
        return value;
    };

    auto vary_it = headers.end();
    for (auto it = headers.begin(); it != headers.end(); ++it) {
        if (ascii_iequals(it->first, "Vary")) {
            vary_it = it;
            break;
        }
    }
    if (vary_it == headers.end()) {
        headers.emplace("Vary", "Origin");
        return;
    }

    const std::string_view existing = trim(vary_it->second);
    if (existing.empty()) {
        vary_it->second = "Origin";
        return;
    }

    size_t start = 0;
    while (start <= existing.size()) {
        const size_t comma = existing.find(',', start);
        const size_t end = comma == std::string_view::npos ? existing.size() : comma;
        const std::string_view token = trim(existing.substr(start, end - start));
        if (token == "*" || ascii_iequals(token, "Origin")) {
            return;
        }
        if (comma == std::string_view::npos) {
            break;
        }
        start = comma + 1;
    }

    vary_it->second = std::string(existing) + ", Origin";
}

}  // namespace minitts::server
