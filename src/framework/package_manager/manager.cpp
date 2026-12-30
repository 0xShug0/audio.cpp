#include "engine/framework/package_manager/manager.h"

#include "engine/framework/io/json.h"
#include "http_util.h"
#include "xet.h"

#include "httplib.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cctype>
#include <ctime>
#include <cstdlib>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::package_manager {
namespace {

namespace json = engine::io::json;
using detail::Cancelled;
using detail::configure_client;
using detail::getenv_text;
using detail::http_origin;
using detail::huggingface_base_url;
using detail::huggingface_token;
using detail::lower;
using detail::parse_http_url;
using detail::url_encode;

struct RemoteFileInfo {
    std::optional<uint64_t> size;
    std::string revision;
    std::string etag;
    // Hugging Face Xet transfer metadata from the un-followed /resolve
    // response. Never written to package manifests.
    std::string xet_hash;
    std::string xet_auth_url;
    std::string sha256;
};

struct Package {
    std::string family;
    std::string id;
    std::string display_name;
    std::filesystem::path target_directory;
    std::string format;
    std::string precision;
    std::vector<std::string> files;
    std::string strip_prefix;
    std::string download_kind;
    std::string repo;
    std::string revision;
    bool gated = false;
};

std::string trim_quotes(std::string value) {
    while (value.size() >= 2 && value.front() == '"' && value.back() == '"') {
        value = value.substr(1, value.size() - 2);
    }
    return value;
}

std::string modelscope_token() {
    return getenv_text("AUDIOCPP_MS_TOKEN");
}

std::string hf_url(const Package & package, const std::string & remote_path) {
    return huggingface_base_url() + "/" + package.repo + "/resolve/" +
        url_encode(package.revision, false) + "/" + url_encode(remote_path, true);
}

std::string modelscope_base_url() {
    auto base = getenv_text("AUDIOCPP_MS_BASE_URL");
    if (base.empty()) base = "https://www.modelscope.cn";
    while (!base.empty() && base.back() == '/') base.pop_back();
    return base;
}

std::string ms_url(const Package & package, const std::string & remote_path) {
    return modelscope_base_url() + "/models/" + package.repo + "/resolve/" +
        url_encode(package.revision, false) + "/" + url_encode(remote_path, true);
}

std::string ms_files_url(const Package & package) {
    return modelscope_base_url() + "/api/v1/models/" + package.repo +
        "/repo/files?Revision=" + url_encode(package.revision, false) + "&Recursive=true";
}

std::filesystem::path validate_relative_path(const std::filesystem::path & path, const char * label) {
    if (path.empty() || path == "." || path.is_absolute()) {
        throw std::runtime_error(std::string(label) + " must be a non-empty relative path: " + path.string());
    }
    for (const auto & part : path) {
        if (part == "..") {
            throw std::runtime_error(std::string(label) + " must not escape its root: " + path.string());
        }
    }
    return path;
}

std::filesystem::path stripped_path(const Package & package, const std::string & remote) {
    std::string result = remote;
    if (!package.strip_prefix.empty() && package.strip_prefix != ".") {
        std::string prefix = package.strip_prefix;
        while (!prefix.empty() && prefix.back() == '/') prefix.pop_back();
        if (result.size() <= prefix.size() || result.compare(0, prefix.size(), prefix) != 0 ||
            result[prefix.size()] != '/') {
            throw std::runtime_error("file path does not start with strip_prefix '" + prefix + "': " + remote);
        }
        result.erase(0, prefix.size() + 1);
    }
    return validate_relative_path(std::filesystem::path(result), "local file path");
}

std::filesystem::path manifest_path(const Package & package, const std::filesystem::path & models_root) {
    return models_root / package.target_directory / (".audiocpp-package-" + package.id + ".json");
}

bool package_installed(const Package & package, const std::filesystem::path & models_root) {
    if (package.files.empty()) return false;
    const auto root = models_root / package.target_directory;
    return std::all_of(package.files.begin(), package.files.end(), [&](const std::string & remote) {
        return std::filesystem::is_regular_file(root / stripped_path(package, remote));
    });
}

std::string read_text(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("could not read " + path.string());
    std::ostringstream out;
    out << input.rdbuf();
    return out.str();
}

std::string os_error_suffix(int err) {
    return err != 0 ? (": " + std::generic_category().message(err)) : std::string{};
}

std::string provider_label(const Package & package) {
    return package.download_kind == "modelscope_snapshot" ? "ModelScope" : "Hugging Face";
}

std::string describe_http_status_error(const Package & package, const std::string & remote, long status) {
    const std::string target = package.repo + "/" + remote;
    const std::string provider = provider_label(package);
    if (status == 401 || status == 403) {
        return target + (package.download_kind == "modelscope_snapshot"
            ? " requires ModelScope access to this repo (set AUDIOCPP_MS_TOKEN; HTTP "
            : " requires accepted Hugging Face access and a valid HF token (set HF_TOKEN or log in via Hugging Face CLI; HTTP ") +
            std::to_string(status) + ")";
    }
    if (status == 404) {
        return target + " was not found on " + provider + " (HTTP 404)";
    }
    if (status == 429) {
        return provider + " rate-limited " + target + " (HTTP 429); try again later" +
            (package.download_kind == "modelscope_snapshot" ? "" : " or set HF_TOKEN");
    }
    if (status >= 500 && status <= 599) {
        return provider + " returned a server error for " + target +
            " (HTTP " + std::to_string(status) + "); try again later";
    }
    return "failed to access " + target + " on " + provider + " (HTTP " + std::to_string(status) + ")";
}

std::string describe_transport_error(const std::string & host, httplib::Error err) {
    switch (err) {
        case httplib::Error::Connection:
            return "could not connect to " + host + " (connection failed)";
        case httplib::Error::ConnectionTimeout:
            return "timed out connecting to " + host;
        case httplib::Error::Timeout:
            return "request to " + host + " timed out";
        case httplib::Error::ConnectionClosed:
            return "connection to " + host + " was closed unexpectedly";
        case httplib::Error::Read:
            return "connection to " + host + " dropped while reading response";
        case httplib::Error::Write:
            return "connection to " + host + " dropped while sending request";
        case httplib::Error::ExceedRedirectCount:
            return "too many redirects from " + host;
        case httplib::Error::SSLConnection:
            return "TLS handshake failed with " + host;
        case httplib::Error::SSLLoadingCerts:
            return "failed to load TLS CA certificates while connecting to " + host;
        case httplib::Error::SSLServerVerification:
            return "TLS certificate verification failed for " + host;
        case httplib::Error::SSLServerHostnameVerification:
            return "TLS hostname verification failed for " + host;
        case httplib::Error::ProxyConnection:
            return "could not connect to proxy while reaching " + host;
        default:
            return "model host request to " + host + " failed (" + httplib::to_string(err) + ")";
    }
}

void write_text_atomic(const std::filesystem::path & path, const std::string & text) {
    std::filesystem::create_directories(path.parent_path());
    const auto temporary = path.string() + ".tmp";
    {
        errno = 0;
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("could not write " + temporary + os_error_suffix(errno));
        errno = 0;
        output.write(text.data(), static_cast<std::streamsize>(text.size()));
        output.flush();
        if (!output) throw std::runtime_error("could not write " + temporary + os_error_suffix(errno));
    }
    std::error_code error;
    std::filesystem::remove(path, error);
    std::filesystem::rename(temporary, path);
}

json::Value string_value(const std::string & value) { return json::Value::make_string(value); }
json::Value bool_value(bool value) { return json::Value::make_bool(value); }
json::Value number_value(uint64_t value) { return json::Value::make_number(static_cast<double>(value)); }

json::Value file_metadata(const RemoteFileInfo & info) {
    return json::Value::make_object({
        {"size", info.size ? number_value(*info.size) : json::Value::make_null()},
        {"etag", string_value(info.etag)},
    });
}

json::Value read_manifest(const Package & package, const std::filesystem::path & models_root) {
    try {
        auto manifest = json::parse_file(manifest_path(package, models_root));
        if (json::optional_string(manifest, "repo", "") == package.repo &&
            json::optional_string(manifest, "requested_revision", "") == package.revision &&
            manifest.find("files") && manifest.require("files").is_object()) {
            return manifest;
        }
    } catch (const std::exception &) {
    }
    return json::Value::make_null();
}

std::vector<Package> parse_specs(const std::vector<std::pair<std::string, std::string>> & specs) {
    std::vector<Package> packages;
    std::set<std::string> ids;
    for (const auto & [source, text] : specs) {
        const auto root = json::parse(text);
        const auto family = json::require_string(root, "family");
        std::string default_kind;
        std::string default_repo;
        std::string default_revision;
        bool default_gated = false;
        if (const auto * defaults = root.find("package_defaults")) {
            if (const auto * download = defaults->find("download")) {
                default_kind = json::optional_string(*download, "kind", "");
                default_repo = json::optional_string(*download, "repo", "");
                default_revision = json::optional_string(*download, "revision", "");
                default_gated = json::optional_bool(*download, "gated", false);
            }
        }
        const auto * values = root.find("packages");
        if (values == nullptr) continue;
        for (const auto & item : values->as_array()) {
            Package package;
            package.family = family;
            package.id = json::require_string(item, "id");
            package.display_name = json::require_string(item, "display_name");
            package.target_directory = validate_relative_path(
                json::require_string(item, "target_directory"), "target_directory");
            package.format = json::require_string(item, "format");
            package.precision = json::require_string(item, "precision");
            package.files = json::require_string_array(item, "files");
            package.strip_prefix = json::optional_string(item, "strip_prefix", "");
            package.download_kind = default_kind;
            package.repo = default_repo;
            package.revision = default_revision;
            package.gated = default_gated;
            if (const auto * download = item.find("download")) {
                package.download_kind = json::optional_string(*download, "kind", package.download_kind);
                package.repo = json::optional_string(*download, "repo", package.repo);
                package.revision = json::optional_string(*download, "revision", package.revision);
                package.gated = json::optional_bool(*download, "gated", package.gated);
            }
            if (package.download_kind != "huggingface_snapshot" &&
                package.download_kind != "modelscope_snapshot") continue;
            if (package.revision.empty()) {
                // ModelScope's default branch is master; Hugging Face uses main.
                package.revision = package.download_kind == "modelscope_snapshot" ? "master" : "main";
            }
            if (package.repo.empty()) {
                throw std::runtime_error(source + ": package " + package.id +
                    " has no remote repo for download kind '" + package.download_kind + "'");
            }
            if (!ids.insert(package.id).second) {
                throw std::runtime_error("duplicate package id: " + package.id);
            }
            for (const auto & remote : package.files) (void) stripped_path(package, remote);
            packages.push_back(std::move(package));
        }
    }
    return packages;
}

std::vector<std::pair<std::string, std::string>> load_specs(const std::filesystem::path & repository_root) {
    std::vector<std::pair<std::string, std::string>> specs;
    const auto directory = repository_root / "model_specs";
    if (std::filesystem::is_directory(directory)) {
        for (const auto & entry : std::filesystem::directory_iterator(directory)) {
            if (entry.is_regular_file() && entry.path().extension() == ".json") {
                specs.emplace_back(entry.path().string(), read_text(entry.path()));
            }
        }
        std::sort(specs.begin(), specs.end());
    }
    if (!specs.empty()) return specs;

    static const std::pair<const char *, const char *> embedded[] = {
#include "native_package_specs.inc"
    };
    for (const auto & item : embedded) specs.emplace_back(item.first, item.second);
    if (specs.empty()) {
        throw std::runtime_error("no model package specifications are available");
    }
    return specs;
}

struct HttpResult {
    long status = 0;
    std::unordered_map<std::string, std::string> headers;
};

// Request auth is provider-scoped: Hugging Face requests may carry the HF
// token, ModelScope requests carry only AUDIOCPP_MS_TOKEN. A request must
// never leak one provider's credential to the other provider's host.
enum class RequestAuth { huggingface, modelscope };

RequestAuth package_auth(const Package & package) {
    return package.download_kind == "modelscope_snapshot"
        ? RequestAuth::modelscope
        : RequestAuth::huggingface;
}

httplib::Headers request_headers(RequestAuth auth) {
    httplib::Headers headers{{"User-Agent", "audio.cpp native model manager/1.0"}};
    const auto token = auth == RequestAuth::modelscope ? modelscope_token() : huggingface_token();
    if (!token.empty()) {
        headers.emplace("Authorization", "Bearer " + token);
    }
    return headers;
}

HttpResult http_request(
    const std::string & url,
    bool head,
    std::ofstream * output,
    const std::shared_ptr<std::atomic_bool> & cancelled,
    const std::function<void(uint64_t)> & progress,
    RequestAuth auth,
    bool follow_redirects = true,
    const std::filesystem::path * output_path = nullptr) {
    const auto parsed = parse_http_url(url);
    // Inventory workers issue many requests to the same origin. Keep their
    // connections local to each thread rather than resolving every file anew.
    thread_local std::map<std::string, std::unique_ptr<httplib::Client>> clients;
    const auto origin = http_origin(parsed);
    auto & cached = clients[origin];
    if (!cached) cached = std::make_unique<httplib::Client>(origin);
    auto & client = *cached;
    configure_client(client, head ? 60 : 300);
    client.set_keep_alive(true);
    client.set_follow_location(follow_redirects);

    const auto headers = request_headers(auth);

    uint64_t downloaded = 0;
    bool write_failed = false;
    int write_errno = 0;
    const httplib::ContentReceiver receiver = [&](const char * data, size_t size) {
        if (cancelled && cancelled->load()) return false;
        if (output != nullptr) {
            errno = 0;
            output->write(data, static_cast<std::streamsize>(size));
            if (!*output) {
                write_failed = true;
                write_errno = errno;
                return false;
            }
        }
        downloaded += size;
        if (progress) progress(downloaded);
        return true;
    };
    const httplib::DownloadProgress keep_downloading = [&](size_t, size_t) {
        return !(cancelled && cancelled->load());
    };

    httplib::Result response = head
        ? client.Head(parsed.path, headers)
        : client.Get(parsed.path, headers, receiver, keep_downloading);
    if (!response) {
        if (cancelled && cancelled->load()) throw Cancelled();
        if (write_failed) {
            const std::string target = output_path != nullptr && !output_path->empty()
                ? output_path->string()
                : "downloaded model file";
            throw std::runtime_error("could not write " + target + os_error_suffix(write_errno));
        }
        throw std::runtime_error(describe_transport_error(parsed.host, response.error()));
    }

    HttpResult result;
    result.status = response->status;
    for (const auto & [name, value] : response->headers) {
        result.headers[lower(name)] = value;
    }
    return result;
}

HttpResult http_get_body(const std::string & url, std::string & body, RequestAuth auth) {
    const auto parsed = parse_http_url(url);
    httplib::Client client(http_origin(parsed));
    configure_client(client, 60);
    auto response = client.Get(parsed.path, request_headers(auth));
    if (!response) {
        throw std::runtime_error(describe_transport_error(parsed.host, response.error()));
    }
    HttpResult result;
    result.status = response->status;
    for (const auto & [name, value] : response->headers) {
        result.headers[lower(name)] = value;
    }
    body = std::move(response->body);
    return result;
}

using RemoteFileMap = std::map<std::string, RemoteFileInfo>;

// ModelScope resolve HEAD responses carry no Content-Length or ETag, so
// per-file size and checksum come from the repo file-list API instead. The
// listing is fetched once per repo+revision and shared through this cache.
using ListingCache = std::map<std::string, RemoteFileMap>;

RemoteFileMap fetch_modelscope_listing(const Package & package) {
    std::string body;
    const auto response = http_get_body(ms_files_url(package), body, RequestAuth::modelscope);
    if (response.status < 200 || response.status >= 300) {
        throw std::runtime_error("ModelScope repo listing is not accessible: " + package.repo +
            " (HTTP " + std::to_string(response.status) + ")");
    }
    const auto root = json::parse(body);
    if (json::optional_i64(root, "Code", 0) != 200) {
        throw std::runtime_error("ModelScope repo listing failed for " + package.repo + ": " +
            json::optional_string(root, "Message", "unknown error"));
    }
    const auto * data = root.find("Data");
    const auto * files = data != nullptr ? data->find("Files") : nullptr;
    if (files == nullptr || !files->is_array()) {
        throw std::runtime_error("ModelScope repo listing has no file list: " + package.repo);
    }
    RemoteFileMap listing;
    for (const auto & item : files->as_array()) {
        if (json::optional_string(item, "Type", "") != "blob") continue;
        const auto path = json::optional_string(item, "Path", "");
        if (path.empty()) continue;
        RemoteFileInfo info;
        info.etag = json::optional_string(item, "Sha256", "");
        const auto size = json::optional_i64(item, "Size", -1);
        if (size >= 0) info.size = static_cast<uint64_t>(size);
        listing.emplace(path, std::move(info));
    }
    return listing;
}

RemoteFileInfo modelscope_remote_info(
    const Package & package,
    const std::string & remote,
    ListingCache & cache) {
    const auto key = package.repo + "\n" + package.revision;
    auto found = cache.find(key);
    if (found == cache.end()) {
        RemoteFileMap listing;
        try {
            listing = fetch_modelscope_listing(package);
        } catch (...) {
            listing.clear();
        }
        found = cache.emplace(key, std::move(listing)).first;
    }
    const auto file = found->second.find(remote);
    if (file != found->second.end()) return file->second;
    if (!found->second.empty()) {
        throw std::runtime_error("remote file is not accessible: " + package.repo + "/" + remote +
            " (not in the ModelScope repo listing)");
    }
    // The listing API is unreachable; fall back to a HEAD on the resolve URL,
    // which reports the file checksum as X-Linked-Etag but no size.
    const auto response = http_request(ms_url(package, remote), true, nullptr, {}, {}, RequestAuth::modelscope);
    if (response.status < 200 || response.status >= 300) {
        throw std::runtime_error(describe_http_status_error(package, remote, response.status));
    }
    RemoteFileInfo result;
    const auto etag = response.headers.find("x-linked-etag");
    if (etag != response.headers.end()) result.etag = trim_quotes(etag->second);
    return result;
}

// Returns the target of the first RFC 8288 Link entry with the given rel.
std::string link_target(const std::string & header, const std::string & rel) {
    size_t position = 0;
    while ((position = header.find('<', position)) != std::string::npos) {
        const auto close = header.find('>', position);
        if (close == std::string::npos) break;
        const auto target = header.substr(position + 1, close - position - 1);
        const auto next = header.find('<', close);
        const auto params = lower(header.substr(close + 1,
            next == std::string::npos ? std::string::npos : next - close - 1));
        if (params.find("rel=\"" + rel + "\"") != std::string::npos ||
            params.find("rel=" + rel) != std::string::npos) {
            return target;
        }
        position = close + 1;
    }
    return {};
}

RemoteFileInfo remote_info(const Package & package, const std::string & remote, ListingCache * ms_cache) {
    if (package.download_kind == "modelscope_snapshot") {
        if (ms_cache == nullptr) {
            ListingCache local;
            return modelscope_remote_info(package, remote, local);
        }
        return modelscope_remote_info(package, remote, *ms_cache);
    }
    const auto url = hf_url(package, remote);
    auto response = http_request(url, true, nullptr, {}, {}, RequestAuth::huggingface, false);
    if (response.status >= 300 && response.status < 400) {
        // HF provides LFS metadata before redirecting to the storage CDN.
        // Avoid opening a second connection just to ask for the same size.
        const auto size = response.headers.find("x-linked-size");
        const auto etag = response.headers.find("x-linked-etag");
        const auto revision = response.headers.find("x-repo-commit");
        if (size != response.headers.end() && etag != response.headers.end() &&
            revision != response.headers.end()) {
            uint64_t bytes = 0;
            const auto end = size->second.data() + size->second.size();
            const auto parsed_size = std::from_chars(size->second.data(), end, bytes);
            if (parsed_size.ec == std::errc{} && parsed_size.ptr == end) {
                // Preserve the CDN ETag stored in existing Xet manifests.
                const auto xet = response.headers.find("x-xet-hash");
                RemoteFileInfo info;
                info.size = bytes;
                info.revision = revision->second;
                info.etag = trim_quotes(xet != response.headers.end() ? xet->second : etag->second);
                if (xet != response.headers.end()) {
                    info.xet_hash = lower(trim_quotes(xet->second));
                    const auto link = response.headers.find("link");
                    if (link != response.headers.end()) info.xet_auth_url = link_target(link->second, "xet-auth");
                    // For LFS/Xet files X-Linked-ETag is the SHA-256 of the content.
                    info.sha256 = lower(trim_quotes(etag->second));
                }
                return info;
            }
        }
        response = http_request(url, true, nullptr, {}, {}, RequestAuth::huggingface);
    }
    if (response.status == 401 || response.status == 403) {
        if (package.gated) return {};
    }
    if (response.status < 200 || response.status >= 300) {
        throw std::runtime_error(describe_http_status_error(package, remote, response.status));
    }
    RemoteFileInfo result;
    const auto size = response.headers.find("content-length");
    if (size != response.headers.end() && !size->second.empty()) {
        try { result.size = std::stoull(size->second); } catch (...) {}
    }
    const auto revision = response.headers.find("x-repo-commit");
    if (revision != response.headers.end()) result.revision = revision->second;
    const auto etag = response.headers.find("etag");
    if (etag != response.headers.end()) result.etag = trim_quotes(etag->second);
    return result;
}

bool try_xet_download(
    const Package & package,
    const RemoteFileInfo & info,
    const std::filesystem::path & destination,
    const std::shared_ptr<std::atomic_bool> & cancelled,
    const std::function<void(uint64_t)> & progress,
    std::string & transport_note) {
    if (package.download_kind != "huggingface_snapshot" || !detail::is_xet_hash(info.xet_hash) ||
        !info.size || *info.size == 0 || !detail::xet_enabled_from_env()) {
        return false;
    }
    detail::XetFileRequest request;
    request.repo = package.repo;
    request.revision = info.revision.empty() ? package.revision : info.revision;
    request.xet_hash = info.xet_hash;
    request.auth_url = info.xet_auth_url;
    request.expected_sha256 = detail::is_xet_hash(info.sha256) ? info.sha256 : std::string{};
    request.size = *info.size;
    transport_note = " (Xet)";
    try {
        detail::xet_download(request, destination, detail::xet_options_from_env(), cancelled, progress);
        return true;
    } catch (const Cancelled &) {
        throw;
    } catch (const detail::XetIntegrityError &) {
        // A complete reconstruction that fails verification is corrupt data,
        // not a transport problem; report it instead of silently retrying.
        throw;
    } catch (const std::exception & error) {
        if (cancelled && cancelled->load()) throw Cancelled();
        // Nothing has been published; the regular HTTP route rewrites the
        // staged file from scratch.
        transport_note = std::string(" (Xet unavailable: ") + error.what() + "; using HTTP)";
        if (progress) progress(0);
        return false;
    }
}

void download_file(
    const Package & package,
    const std::string & remote,
    const RemoteFileInfo & info,
    const std::filesystem::path & destination,
    const std::shared_ptr<std::atomic_bool> & cancelled,
    const std::function<void(uint64_t)> & progress,
    std::string & transport_note) {
    if (try_xet_download(package, info, destination, cancelled, progress, transport_note)) return;
    std::filesystem::create_directories(destination.parent_path());
    errno = 0;
    std::ofstream output(destination, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("could not create " + destination.string() + os_error_suffix(errno));
    const auto url = package.download_kind == "modelscope_snapshot"
        ? ms_url(package, remote)
        : hf_url(package, remote);
    const auto response = http_request(url, false, &output, cancelled, progress, package_auth(package), true, &destination);
    errno = 0;
    output.flush();
    const bool flush_failed = !output;
    const int flush_errno = flush_failed ? errno : 0;
    output.close();
    const bool close_failed = !flush_failed && !output;
    const int close_errno = close_failed ? errno : 0;
    if (response.status < 200 || response.status >= 300) {
        throw std::runtime_error(describe_http_status_error(package, remote, response.status));
    }
    if (flush_failed || close_failed) {
        throw std::runtime_error("could not write " + destination.string() +
            os_error_suffix(flush_failed ? flush_errno : close_errno));
    }
}

std::filesystem::path make_staging(const std::filesystem::path & models_root, const Package & package) {
    std::filesystem::create_directories(models_root);
    std::string prefix = package.target_directory.generic_string();
    std::replace(prefix.begin(), prefix.end(), '/', '_');
    std::random_device random;
    std::error_code last_error;
    for (int attempt = 0; attempt < 32; ++attempt) {
        const auto path = models_root / ("." + prefix + "." + std::to_string(random()));
        std::error_code error;
        if (std::filesystem::create_directory(path, error)) return path;
        if (error) last_error = error;
    }
    throw std::runtime_error("could not create package staging directory in " + models_root.string() +
        (last_error ? ": " + last_error.message() : ""));
}

}  // namespace

struct PackageManager::Impl {
    std::filesystem::path repository_root;
    std::filesystem::path models_root;
    std::vector<Package> packages;
    // Sibling packages share staging prefixes and may reuse installed sidecars.
    std::map<std::filesystem::path, std::timed_mutex> destination_locks;

    std::unique_lock<std::timed_mutex> try_lock_destination(const Package & package) {
        std::unique_lock lock(destination_locks.at(package.target_directory), std::try_to_lock);
        if (!lock) {
            throw std::runtime_error("package destination is busy: " + package.target_directory.generic_string());
        }
        return lock;
    }

    const Package & require_package(const std::string & id) const {
        const auto found = std::find_if(packages.begin(), packages.end(), [&](const Package & item) {
            return item.id == id;
        });
        if (found == packages.end()) throw std::runtime_error("unknown package: " + id);
        return *found;
    }

    std::map<std::filesystem::path, std::vector<const Package *>> shared_outputs(const Package & package) const {
        std::map<std::filesystem::path, std::vector<const Package *>> shared;
        const auto root = models_root / package.target_directory;
        for (const auto & other : packages) {
            if (other.id == package.id || other.repo != package.repo || other.revision != package.revision ||
                !package_installed(other, models_root)) continue;
            const auto other_root = models_root / other.target_directory;
            for (const auto & remote : package.files) {
                const auto output = root / stripped_path(package, remote);
                for (const auto & other_remote : other.files) {
                    if (remote == other_remote && output == other_root / stripped_path(other, other_remote)) {
                        shared[output].push_back(&other);
                    }
                }
            }
        }
        return shared;
    }
};

PackageManager::PackageManager(
    std::filesystem::path repository_root,
    std::filesystem::path models_root)
    : impl_(std::make_unique<Impl>()) {
    impl_->repository_root = std::filesystem::absolute(std::move(repository_root)).lexically_normal();
    impl_->models_root = std::filesystem::absolute(std::move(models_root)).lexically_normal();
    impl_->packages = parse_specs(load_specs(impl_->repository_root));
    for (const auto & package : impl_->packages) {
        impl_->destination_locks.try_emplace(package.target_directory);
    }
    std::filesystem::create_directories(impl_->models_root);
}

PackageManager::~PackageManager() = default;

std::string PackageManager::install(
    const std::string & package_id,
    bool overwrite,
    const std::shared_ptr<std::atomic_bool> & cancelled,
    const std::function<void(const PackageProgress &)> & progress) {
    const auto & package = impl_->require_package(package_id);
    std::unique_lock lock(impl_->destination_locks.at(package.target_directory), std::defer_lock);
    while (!lock.try_lock_for(std::chrono::milliseconds(50))) {
        if (cancelled && cancelled->load()) throw Cancelled();
    }
    if (cancelled && cancelled->load()) throw Cancelled();

    const auto final_root = impl_->models_root / package.target_directory;
    std::vector<std::pair<std::string, std::filesystem::path>> plan;
    for (const auto & remote : package.files) plan.emplace_back(remote, final_root / stripped_path(package, remote));

    const auto shared = impl_->shared_outputs(package);
    std::vector<std::pair<std::string, std::filesystem::path>> downloads;
    for (const auto & item : plan) {
        if (std::filesystem::exists(item.second) && !overwrite) {
            if (shared.count(item.second) != 0) continue;
            if (std::all_of(plan.begin(), plan.end(), [](const auto & entry) {
                    return std::filesystem::is_regular_file(entry.second);
                })) {
                return "Already installed " + package.id;
            }
            throw std::runtime_error("some package files already exist in: " + final_root.string() + " (use overwrite)");
        }
        downloads.push_back(item);
    }

    std::map<std::string, RemoteFileInfo> remote_files;
    ListingCache ms_cache;
    uint64_t total = 0;
    bool known_total = true;
    for (const auto & [remote, output] : downloads) {
        (void) output;
        auto info = remote_info(package, remote, &ms_cache);
        if (!info.size) known_total = false; else total += *info.size;
        remote_files.emplace(remote, std::move(info));
    }
    if (!known_total) total = 0;
    if (progress) progress({0, total, "Downloading and preparing model files"});

    const auto staging = make_staging(impl_->models_root, package);
    uint64_t completed = 0;
    try {
        for (const auto & [remote, output] : downloads) {
            if (cancelled && cancelled->load()) throw Cancelled();
            const auto destination = staging / output.lexically_relative(final_root);
            const auto progress_message = "Downloading " + remote;
            std::string transport_note;
            download_file(package, remote, remote_files.at(remote), destination, cancelled,
                [&, progress_message](uint64_t file_bytes) {
                    if (progress) progress({completed + file_bytes, total, progress_message + transport_note});
                },
                transport_note);
            const auto file_size = std::filesystem::file_size(destination);
            const auto expected = remote_files.at(remote).size;
            if (expected && file_size != *expected) {
                throw std::runtime_error(
                    "downloaded file size mismatch for " + remote + ": expected " +
                    std::to_string(*expected) + ", got " + std::to_string(file_size));
            }
            completed += file_size;
            if (progress) progress({completed, total, "Downloaded " + remote});
        }
        if (cancelled && cancelled->load()) throw Cancelled();
        std::filesystem::create_directories(final_root);
        std::vector<std::filesystem::path> staged_files;
        for (const auto & entry : std::filesystem::recursive_directory_iterator(staging)) {
            if (entry.is_regular_file()) staged_files.push_back(entry.path());
        }
        std::sort(staged_files.begin(), staged_files.end());
        for (const auto & staged_file : staged_files) {
            const auto relative = staged_file.lexically_relative(staging);
            const auto destination = final_root / relative;
            std::filesystem::create_directories(destination.parent_path());
            std::error_code error;
            if (std::filesystem::exists(destination)) {
                if (!overwrite) throw std::runtime_error("package file already exists: " + destination.string());
                std::filesystem::remove(destination, error);
                if (error) throw std::runtime_error("could not replace " + destination.string() + ": " + error.message());
            }
            std::filesystem::rename(staged_file, destination);
        }
        std::filesystem::remove_all(staging);

        // Reused bytes retain their installed identity, independent of the remote HEAD.
        for (const auto & [remote, output] : plan) {
            if (remote_files.count(remote) != 0) continue;
            RemoteFileInfo info;
            info.size = std::filesystem::file_size(output);
            for (const auto * owner : shared.at(output)) {
                if (owner->download_kind != package.download_kind) continue;
                const auto manifest = read_manifest(*owner, impl_->models_root);
                if (manifest.is_null()) continue;
                const auto * stored = manifest.require("files").find(remote);
                if (!stored || json::optional_i64(*stored, "size", -1) < 0 ||
                    static_cast<uint64_t>(json::optional_i64(*stored, "size", -1)) != *info.size) continue;
                const auto etag = trim_quotes(json::optional_string(*stored, "etag", ""));
                if (etag.empty()) continue;
                if (!info.etag.empty() && info.etag != etag) {
                    info.etag.clear();
                    break;
                }
                info.etag = etag;
            }
            remote_files.emplace(remote, std::move(info));
        }
        // Overwriting a shared file also changes the bytes owned by its siblings.
        if (overwrite) {
            for (const auto & [remote, output] : downloads) {
                const auto owners = shared.find(output);
                if (owners == shared.end()) continue;
                for (const auto * owner : owners->second) {
                    if (owner->download_kind != package.download_kind) continue;
                    const auto manifest = read_manifest(*owner, impl_->models_root);
                    if (manifest.is_null()) continue;
                    auto updated = manifest.as_object();
                    auto files = manifest.require("files").as_object();
                    files[remote] = file_metadata(remote_files.at(remote));
                    updated["files"] = json::Value::make_object(std::move(files));
                    write_text_atomic(manifest_path(*owner, impl_->models_root),
                        json::stringify(json::Value::make_object(std::move(updated))) + "\n");
                }
            }
        }
        json::Value::Object manifest;
        manifest["schema_version"] = number_value(1);
        manifest["package_id"] = string_value(package.id);
        manifest["repo"] = string_value(package.repo);
        manifest["requested_revision"] = string_value(package.revision);
        std::string resolved = package.revision;
        for (const auto & [remote, info] : remote_files) {
            (void) remote;
            if (!info.revision.empty()) { resolved = info.revision; break; }
        }
        manifest["resolved_revision"] = string_value(resolved);
        manifest["installed_at_unix"] = number_value(static_cast<uint64_t>(std::time(nullptr)));
        json::Value::Object files;
        for (const auto & [remote, info] : remote_files) {
            files[remote] = file_metadata(info);
        }
        manifest["files"] = json::Value::make_object(std::move(files));
        write_text_atomic(manifest_path(package, impl_->models_root),
            json::stringify(json::Value::make_object(std::move(manifest))) + "\n");
    } catch (...) {
        std::error_code error;
        std::filesystem::remove_all(staging, error);
        throw;
    }
    return "Installed " + package.id + " -> " + final_root.string();
}

std::string PackageManager::clean_partial(const std::string & package_id) {
    const auto & package = impl_->require_package(package_id);
    const auto lock = impl_->try_lock_destination(package);
    std::string prefix = "." + package.target_directory.generic_string() + ".";
    std::replace(prefix.begin(), prefix.end(), '/', '_');
    size_t removed = 0;
    for (const auto & entry : std::filesystem::directory_iterator(impl_->models_root)) {
        const auto name = entry.path().filename().string();
        if (entry.is_directory() && name.rfind(prefix, 0) == 0) {
            removed += std::filesystem::remove_all(entry.path()) > 0 ? 1 : 0;
        }
    }
    return "Cleaned " + std::to_string(removed) + " partial download " +
        (removed == 1 ? "directory" : "directories") + " for " + package.id;
}

std::string PackageManager::remove(const std::string & package_id) {
    const auto & package = impl_->require_package(package_id);
    const auto lock = impl_->try_lock_destination(package);
    if (!package_installed(package, impl_->models_root)) {
        throw std::runtime_error("package is not installed: " + package.id);
    }
    const auto root = impl_->models_root / package.target_directory;
    const auto shared = impl_->shared_outputs(package);
    std::vector<std::filesystem::path> outputs;
    for (const auto & remote : package.files) outputs.push_back(root / stripped_path(package, remote));
    for (const auto & output : outputs) {
        if (shared.count(output) == 0) std::filesystem::remove(output);
    }
    std::filesystem::remove(manifest_path(package, impl_->models_root));
    std::set<std::filesystem::path> directories;
    for (auto output : outputs) {
        for (auto parent = output.parent_path(); parent != root.parent_path(); parent = parent.parent_path()) {
            directories.insert(parent);
        }
    }
    std::vector<std::filesystem::path> ordered(directories.begin(), directories.end());
    std::sort(ordered.begin(), ordered.end(), [](const auto & a, const auto & b) {
        return a.native().size() > b.native().size();
    });
    for (const auto & directory : ordered) {
        std::error_code error;
        std::filesystem::remove(directory, error);
    }
    return "Removed " + package.id + " -> " + root.string();
}

std::optional<PackageInfo> PackageManager::package_info(const std::string & package_id) const {
    const auto found = std::find_if(impl_->packages.begin(), impl_->packages.end(), [&](const Package & package) {
        return package.id == package_id;
    });
    if (found == impl_->packages.end()) return std::nullopt;
    PackageInfo info;
    info.family = found->family;
    info.package.root = (impl_->models_root / found->target_directory).lexically_normal();
    info.package.format = found->format;
    info.package.files.reserve(found->files.size());
    for (const auto & remote : found->files) {
        info.package.files.push_back(stripped_path(*found, remote).lexically_normal());
    }
    info.installed = package_installed(*found, impl_->models_root);
    return info;
}

std::string PackageManager::inventory(bool query_remote, const std::string & package_id) const {
    std::vector<const Package *> selected;
    selected.reserve(impl_->packages.size());
    for (const auto & package : impl_->packages) {
        if (package_id.empty() || package.id == package_id) selected.push_back(&package);
    }
    if (!package_id.empty() && selected.empty()) throw std::runtime_error("unknown package id: " + package_id);
    std::vector<json::Value> rows(selected.size());
    std::atomic_size_t next{0};
    const auto worker_count = std::min<size_t>(12, std::max<size_t>(1, selected.size()));
    std::vector<std::future<void>> workers;
    workers.reserve(worker_count);
    for (size_t worker = 0; worker < worker_count; ++worker) {
        workers.push_back(std::async(std::launch::async, [this, query_remote, &selected, &rows, &next] {
          ListingCache ms_cache;
          for (;;) {
            const auto index = next.fetch_add(1);
            if (index >= selected.size()) return;
            const auto & package = *selected[index];
            const bool installed = package_installed(package, impl_->models_root);
            json::Value::Object row;
            row["id"] = string_value(package.id);
            row["installed"] = bool_value(installed);
            json::Value::Array files;
            files.reserve(package.files.size());
            for (const auto & remote : package.files) {
                files.push_back(string_value(stripped_path(package, remote).lexically_normal().generic_string()));
            }
            json::Value::Object metadata;
            metadata["family"] = string_value(package.family);
            metadata["root"] = string_value((impl_->models_root / package.target_directory).lexically_normal().generic_string());
            metadata["files"] = json::Value::make_array(std::move(files));
            metadata["format"] = string_value(package.format);
            row["package"] = json::Value::make_object(std::move(metadata));
            row["state"] = string_value(query_remote ? "ok" : "pending");
            row["message"] = string_value("");
            row["size_bytes"] = json::Value::make_null();
            row["version_state"] = string_value(installed ? "unknown" : "not_installed");
            row["local_revision"] = string_value("");
            row["remote_revision"] = string_value("");
            if (!query_remote) {
                rows[index] = json::Value::make_object(std::move(row));
                continue;
            }
            try {
                uint64_t total = 0;
                bool size_known = true;
                std::map<std::string, RemoteFileInfo> remote;
                std::string revision;
                for (const auto & file : package.files) {
                    auto info = remote_info(package, file, &ms_cache);
                    if (!info.size) size_known = false; else total += *info.size;
                    if (revision.empty()) revision = info.revision;
                    remote.emplace(file, std::move(info));
                }
                if (size_known) row["size_bytes"] = number_value(total);
                row["remote_revision"] = string_value(revision);
                if (!size_known && package.gated) {
                    row["state"] = string_value("gated");
                    row["message"] = string_value("Hugging Face access and a valid token are required");
                }
                if (installed) {
                    try {
                        const auto manifest = json::parse_file(manifest_path(package, impl_->models_root));
                        row["local_revision"] = string_value(json::optional_string(manifest, "resolved_revision", ""));
                        size_t compared = 0;
                        bool changed = false;
                        if (const auto * files = manifest.find("files")) {
                            for (const auto & [name, info] : remote) {
                                const auto * stored = files->find(name);
                                if (!stored) continue;
                                const auto local_etag = trim_quotes(json::optional_string(*stored, "etag", ""));
                                if (!local_etag.empty() && !info.etag.empty()) {
                                    ++compared;
                                    changed = changed || local_etag != info.etag;
                                }
                            }
                        }
                        row["version_state"] = string_value(
                            changed ? "update_available" : compared == package.files.size() ? "up_to_date" : "unknown");
                    } catch (...) {
                        row["version_state"] = string_value("unknown");
                    }
                }
            } catch (const std::exception & error) {
                row["state"] = string_value("error");
                row["message"] = string_value(error.what());
            }
            rows[index] = json::Value::make_object(std::move(row));
          }
        }));
    }
    for (auto & worker : workers) worker.get();
    return json::stringify(json::Value::make_array(std::move(rows)));
}

}  // namespace engine::package_manager
