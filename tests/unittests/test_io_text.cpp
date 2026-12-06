#include "engine/framework/io/text.h"
#include "test_assert.h"

#include <clocale>
#include <iostream>
#include <string>

namespace {

// Every byte: A-Z become a-z, every other byte (UTF-8 lead and continuation bytes included) is copied unchanged.
void require_ascii_only(const std::string & label) {
    for (int byte = 0; byte < 256; ++byte) {
        const std::string in(1, static_cast<char>(byte));
        const char expected = byte >= 'A' && byte <= 'Z' ? static_cast<char>(byte + ('a' - 'A')) : static_cast<char>(byte);
        engine::test::require(engine::io::lowercase_ascii(in) == std::string(1, expected),
            label + ": byte " + std::to_string(byte));
    }
}

}  // namespace

int main() {
    try {
        using engine::io::lowercase_ascii;
        using engine::test::require_eq;
        require_ascii_only("C locale");
        require_eq(lowercase_ascii("MiXeD 123_Ab"), std::string("mixed 123_ab"), "mixed ASCII");
        require_eq(lowercase_ascii("\xC3\x89" "COLE \xC3\x84"), std::string("\xC3\x89" "cole \xC3\x84"), "UTF-8 bytes");
        require_eq(lowercase_ascii(""), std::string(), "empty");
        const std::string original = "KEEP";
        require_eq(lowercase_ascii(original), std::string("keep"), "copy");
        require_eq(original, std::string("KEEP"), "argument unchanged");
        // A host application may set a single-byte locale; the helper must not follow it.
        for (const char * locale : {"en_US.ISO-8859-1", "de_DE.ISO-8859-1", "C.UTF-8"}) {
            if (std::setlocale(LC_CTYPE, locale) != nullptr) require_ascii_only(locale);
        }
        std::setlocale(LC_CTYPE, "C");
        std::cout << "lowercase_ascii maps A-Z only and copies every other byte\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "io_text_test failed: " << error.what() << "\n";
        return 1;
    }
}
