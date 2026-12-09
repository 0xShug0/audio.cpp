#include "multipart.h"

#include <cctype>
#include <string>
#include <string_view>

namespace minitts::server {
namespace {

std::string lower_ascii(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const char ch : value) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

std::string_view trim_view(std::string_view value) noexcept {
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front())) != 0) {
        value.remove_prefix(1);
    }
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back())) != 0) {
        value.remove_suffix(1);
    }
    return value;
}

// Extracts a `key="value"` or `key=value` parameter from a header value such as
// `form-data; name="file"; filename="clip.wav"` or
// `multipart/form-data; boundary="abc;def"`.
std::string extract_header_param(std::string_view header_value, std::string_view key) {
    std::string needle;
    needle.reserve(key.size() + 1);
    needle.append(key);
    needle.push_back('=');
    const std::string lowered = lower_ascii(header_value);
    size_t pos = 0;
    while (true) {
        pos = lowered.find(needle, pos);
        if (pos == std::string::npos) {
            return {};
        }
        // Make sure we matched a whole parameter name, not a suffix (e.g. "filename" vs "name").
        if (pos == 0 ||
            header_value[pos - 1] == ' ' ||
            header_value[pos - 1] == '\t' ||
            header_value[pos - 1] == ';') {
            break;
        }
        pos += needle.size();
    }
    const size_t start = pos + needle.size();
    if (start < header_value.size() && header_value[start] == '"') {
        std::string unescaped;
        for (size_t i = start + 1; i < header_value.size(); ++i) {
            const char ch = header_value[i];
            if (ch == '\\' && i + 1 < header_value.size()) {
                unescaped.push_back(header_value[++i]);
                continue;
            }
            if (ch == '"') {
                return unescaped;
            }
            unescaped.push_back(ch);
        }
        return unescaped;
    }
    size_t end = header_value.find(';', start);
    if (end == std::string_view::npos) {
        end = header_value.size();
    }
    return std::string(trim_view(header_value.substr(start, end - start)));
}

std::string_view strip_trailing_newline(std::string_view value) noexcept {
    if (value.size() >= 2 && value[value.size() - 2] == '\r' && value.back() == '\n') {
        value.remove_suffix(2);
    } else if (!value.empty() && value.back() == '\n') {
        value.remove_suffix(1);
    }
    return value;
}

bool is_boundary_line_end(std::string_view body, size_t after_delim) noexcept {
    if (after_delim == body.size()) {
        return true;
    }
    if (body.size() - after_delim >= 2 && body[after_delim] == '-' && body[after_delim + 1] == '-') {
        return true;
    }
    size_t pos = after_delim;
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) {
        ++pos;
    }
    if (pos == body.size() || body[pos] == '\n') {
        return true;
    }
    return pos + 1 < body.size() && body[pos] == '\r' && body[pos + 1] == '\n';
}

size_t skip_boundary_eol(std::string_view body, size_t pos) noexcept {
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t')) {
        ++pos;
    }
    if (body.size() - pos >= 2 && body[pos] == '\r' && body[pos + 1] == '\n') {
        return pos + 2;
    }
    if (pos < body.size() && body[pos] == '\n') {
        return pos + 1;
    }
    return pos;
}

size_t find_boundary_at_line_start(
    std::string_view body,
    std::string_view delimiter,
    size_t search_from,
    bool allow_search_from_start) noexcept {
    size_t pos = search_from;
    while (true) {
        pos = body.find(delimiter, pos);
        if (pos == std::string_view::npos) {
            return std::string_view::npos;
        }
        const bool at_line_start =
            (pos == 0) ||
            (allow_search_from_start && pos == search_from) ||
            (body[pos - 1] == '\n');
        if (at_line_start && is_boundary_line_end(body, pos + delimiter.size())) {
            return pos;
        }
        ++pos;
    }
}

MultipartPart parse_part(std::string_view segment) {
    MultipartPart part;
    size_t header_end = segment.find("\r\n\r\n");
    size_t separator_len = 4;
    if (header_end == std::string_view::npos) {
        header_end = segment.find("\n\n");
        separator_len = 2;
    }
    if (header_end == std::string_view::npos) {
        return part;
    }

    const std::string_view payload = segment.substr(header_end + separator_len);
    part.data.assign(payload.data(), payload.size());

    const std::string_view headers = segment.substr(0, header_end);
    size_t line_start = 0;
    while (line_start <= headers.size()) {
        const size_t nl = headers.find('\n', line_start);
        const size_t line_end = nl == std::string_view::npos ? headers.size() : nl;
        std::string_view line = headers.substr(line_start, line_end - line_start);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        const size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            const std::string key = lower_ascii(trim_view(line.substr(0, colon)));
            if (key == "content-disposition") {
                const std::string_view value = trim_view(line.substr(colon + 1));
                part.name = extract_header_param(value, "name");
                part.filename = extract_header_param(value, "filename");
            }
        }
        if (nl == std::string_view::npos) {
            break;
        }
        line_start = nl + 1;
    }
    return part;
}

}  // namespace

std::optional<std::string> extract_multipart_boundary(const std::string & content_type) {
    const std::string_view trimmed = trim_view(content_type);
    const std::string lowered = lower_ascii(trimmed);
    if (lowered.rfind("multipart/", 0) != 0) {
        return std::nullopt;
    }
    std::string value = extract_header_param(trimmed, "boundary");
    if (value.empty()) {
        return std::nullopt;
    }
    return value;
}

std::vector<MultipartPart> parse_multipart_body(const std::string & body, const std::string & boundary) {
    std::vector<MultipartPart> parts;
    if (boundary.empty()) {
        return parts;
    }
    const std::string delimiter = "--" + boundary;
    const std::string_view body_view(body);

    size_t pos = find_boundary_at_line_start(body_view, delimiter, 0, true);
    if (pos == std::string_view::npos) {
        return parts;
    }
    pos += delimiter.size();

    while (true) {
        if (body_view.size() - pos >= 2 && body_view[pos] == '-' && body_view[pos + 1] == '-') {
            break;
        }
        pos = skip_boundary_eol(body_view, pos);

        const size_t next_delim = find_boundary_at_line_start(body_view, delimiter, pos, true);
        if (next_delim == std::string_view::npos) {
            break;
        }

        const std::string_view segment = strip_trailing_newline(body_view.substr(pos, next_delim - pos));
        parts.push_back(parse_part(segment));
        pos = next_delim + delimiter.size();
    }

    return parts;
}

}  // namespace minitts::server
