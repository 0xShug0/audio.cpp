#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/language_normalizer.h"

#include "test_assert.h"

#include <iostream>
#include <string>

using engine::test::require_eq;

int main() {
    try {
        engine::text::LanguageNormalizer plain;
        const std::string russian = "Встреча 05.12.2026, цена 5 руб.";
        const std::string spoken = "Встреча пятого декабря две тысячи двадцать шестого года, цена пять рублей.";
        for (const char * language : {"ru", "Russian", "rus", "ru-RU"}) {
            require_eq(plain.normalize(russian, language), spoken, std::string("language ") + language);
        }
        for (const char * language : {"", "auto", "Auto", "pt", "yue", "nonsense"}) {
            require_eq(plain.normalize(russian, language), russian, std::string("no pack: '") + language + "'");
        }
        require_eq(plain.normalize("I have 2 cats.", "English"), std::string("I have two cats."), "another language in one session");
        require_eq(plain.normalize("省了1/3的电费", "zh"), std::string("省了三分之一的电费"), "Chinese");
        require_eq(plain.normalize(russian, "ru"), spoken, "back to the first language");
        require_eq(plain.normalize("", "ru"), std::string(), "empty");

        engine::text::LanguageNormalizer model({"[breath]", "[AA]", "[AA1]", "<strong>", "</strong>"});
        require_eq(model.normalize("[breath]2 cats [AA1] <strong>3</strong> dogs", "en"),
                   std::string("[breath]two cats [AA1] <strong>three</strong> dogs"), "control tokens stay");
        require_eq(model.normalize("[breath]", "en"), std::string("[breath]"), "a token alone");

        bool refused = false;
        try {
            plain.normalize("\xC3\x28", "ru");
        } catch (const engine::runtime::InvalidRequestError &) {
            refused = true;
        }
        require_eq(refused, true, "broken UTF-8 is an error of the request");
        std::cout << "language_normalizer_test passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
