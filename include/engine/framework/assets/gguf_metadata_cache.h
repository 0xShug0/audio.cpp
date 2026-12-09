#pragma once

namespace engine::assets {

// While one of these is alive on a thread, each GGUF's embedded model spec,
// embedded sidecar names and materialized sidecar directory are read once and
// then served from memory on that thread. A model load asks the same file for
// them many times: every loader the registry probes resolves its spec from it.
// Each of those reads parses the whole metadata section again, which holds the
// embedded sidecar blob.
//
// Entries are keyed by the file's canonical path, size and modification time,
// so a file rewritten inside the scope is read again. A read that throws is not
// cached. Scopes nest; the cache is dropped when the outermost one ends, so
// nothing outlives the operation that opened it.
class ScopedGgufMetadataCache {
public:
    ScopedGgufMetadataCache();
    ~ScopedGgufMetadataCache();

    ScopedGgufMetadataCache(const ScopedGgufMetadataCache &) = delete;
    ScopedGgufMetadataCache & operator=(const ScopedGgufMetadataCache &) = delete;
};

}  // namespace engine::assets
