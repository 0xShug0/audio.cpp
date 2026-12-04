#include "engine/models/nemotron_3_diar/streaming.h"

#include "engine/framework/io/safetensors.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace engine::models::nemotron_3_diar;

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

// True when the call threw invalid_argument. A serializer that wrote a short tensor would pass
// every read-back check below, so the refusals are what guard the shape.
template <typename Call>
bool refused(Call && call) {
    try {
        call();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

// Writes the bytes to a temp file and returns what the framework reader parsed. An artifact holds
// these same bytes, so this is the read the file really gets.
engine::io::SafeTensorIndex read_back(const std::vector<std::byte> & bytes, const std::string & stem) {
    const auto path = std::filesystem::temp_directory_path() / (stem + ".safetensors");
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    auto index = engine::io::load_safetensors_index(path);
    std::filesystem::remove(path);
    return index;
}

std::vector<float> ramp(size_t count) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) values[i] = static_cast<float>(i) * 0.001F - 0.25F;
    return values;
}

// Lookup that names what it asked for. unordered_map::at reports neither key nor file, so a wrong
// tensor name would arrive as a stack trace about a standard library header.
engine::io::SafeTensorInfo tensor_named(const engine::io::SafeTensorIndex & index, const std::string & name) {
    const auto found = index.tensors.find(name);
    require(found != index.tensors.end(), "no tensor named '" + name + "' in the written artifact");
    return found->second;
}

std::string metadata_named(const engine::io::SafeTensorIndex & index, const std::string & name) {
    const auto found = index.metadata.find(name);
    require(found != index.metadata.end(), "no metadata entry named '" + name + "'");
    return found->second;
}

void test_embedding_round_trip() {
    const int64_t frames = 7;
    const int64_t embedding_dim = 512;
    const auto embeddings = ramp(static_cast<size_t>(frames * embedding_dim));
    const auto bytes = encode_speaker_embeddings_safetensors(
        embeddings, frames, embedding_dim,
        {{"format_version", "1"}, {"source_family", "nemotron_3_diar"}, {"latency_profile", "very_high"}});

    const auto index = read_back(bytes, "nemotron_3_diar_embeddings_round_trip");
    require(index.header_bytes % 8 == 0, "header is not 8-byte aligned");
    require(metadata_named(index, "source_family") == "nemotron_3_diar", "source_family metadata");
    const auto tensor = tensor_named(index, "speaker_embeddings");
    require(tensor.dtype == "F32", "embedding tensor dtype is not F32");
    require(tensor.shape == std::vector<int64_t>{frames, embedding_dim}, "embedding tensor shape changed");
    require(tensor.data_end - tensor.data_begin == embeddings.size() * sizeof(float), "embedding size changed");

    std::vector<float> read(embeddings.size());
    std::memcpy(read.data(), bytes.data() + index.header_bytes + tensor.data_begin, read.size() * sizeof(float));
    require(read == embeddings, "embedding data mismatch");
}

// A timeline whose length disagrees with its shape must be refused, not written short: a
// truncated matrix still loads, and every vector pooled from it is quietly wrong.
void test_shape_mismatches_are_refused() {
    require(refused([&] { (void) encode_speaker_embeddings_safetensors(ramp(4 * 8 - 1), 4, 8, {}); }),
        "a short embedding timeline must be refused");
    require(refused([&] { (void) encode_speaker_embeddings_safetensors(ramp(8), 0, 8, {}); }),
        "zero frames with a non-empty timeline must be refused");
    require(refused([&] { (void) encode_speaker_embeddings_safetensors(ramp(8), 1, 0, {}); }),
        "a zero embedding dimension must be refused");
}

// Both timelines share one serialization body, so what matters is that they keep their own
// names. Swap the two names in the shared helper and this check fails.
void test_the_two_timelines_keep_their_own_names() {
    const auto probabilities = encode_speaker_probabilities_safetensors(ramp(6), 3, 2, {});
    const auto embeddings = encode_speaker_embeddings_safetensors(ramp(6), 3, 2, {});
    const auto probability_index = read_back(probabilities, "nemotron_3_diar_names_probabilities");
    const auto embedding_index = read_back(embeddings, "nemotron_3_diar_names_embeddings");
    require(probability_index.tensors.count("speaker_probabilities") == 1, "probabilities lost their name");
    require(embedding_index.tensors.count("speaker_embeddings") == 1, "embeddings lost their name");
    require(probability_index.tensors.count("speaker_embeddings") == 0, "probabilities borrowed the other name");
    require(embedding_index.tensors.count("speaker_probabilities") == 0, "embeddings borrowed the other name");
    require(tensor_named(probability_index, "speaker_probabilities").shape == std::vector<int64_t>{3, 2},
        "the shared body changed the probability shape");
    require(tensor_named(embedding_index, "speaker_embeddings").shape == std::vector<int64_t>{3, 2},
        "the shared body changed the embedding shape");
}

// The probabilities path predates this change. Its wording is what a user reads when the option
// was asked for and nothing came back.
void test_probability_message_is_unchanged() {
    std::string message;
    const bool was_refused = refused([&] {
        try {
            (void) encode_speaker_probabilities_safetensors(ramp(5), 3, 2, {});
        } catch (const std::invalid_argument & error) {
            message = error.what();
            throw;
        }
    });
    require(was_refused, "a short probability timeline must still be refused");
    require(message == "speaker probability timeline shape mismatch", "probability wording changed: " + message);
}

}  // namespace

int main() {
    try {
        test_embedding_round_trip();
        test_shape_mismatches_are_refused();
        test_the_two_timelines_keep_their_own_names();
        test_probability_message_is_unchanged();
    } catch (const std::exception & error) {
        std::cerr << "nemotron_3_diar_embedding_artifact_test failed: " << error.what() << "\n";
        return 1;
    }
    std::cout << "nemotron_3_diar_embedding_artifact_test passed\n";
    return 0;
}
