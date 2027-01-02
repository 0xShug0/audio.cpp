#pragma once

#include "engine/framework/text/TN/frontend.h"

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <string_view>

// Feminine and neuter nouns that are often counted: минута, строка, ночь, окно.
//
// A numeral in 1 or 2 agrees with its noun, and the ending alone does not tell
// the gender: 1 минута, but 1 победила and студент 1 курса. So the nouns are
// listed, by stem, together with a few suffixes that have one gender. This is
// not a dictionary: a word that is not here keeps the default masculine form.
namespace engine::text::normalization {

struct CountedWord {
    GrammaticalGender gender;
    std::string_view ending;  // о for every neuter nominative: окно, поле, сообщение
};

template <size_t N>
bool has_stem(std::string_view stem, const std::string_view (&stems)[N]) {
    return std::find(std::begin(stems), std::end(stems), stem) != std::end(stems);
}
template <size_t N>
bool has_suffix(std::string_view stem, const std::string_view (&suffixes)[N]) {
    return std::any_of(std::begin(suffixes), std::end(suffixes), [&](std::string_view suffix) {
        return stem.size() > suffix.size() && stem.substr(stem.size() - suffix.size()) == suffix;
    });
}

// Expects a lower-case word with е for ё.
inline std::optional<CountedWord> counted_word(std::string_view word) {
    constexpr size_t letter = std::string_view("а").size();
    if (word.size() <= 2 * letter) return std::nullopt;
    const auto stem = word.substr(0, word.size() - letter), ending = word.substr(word.size() - letter);
    const auto ends_in = [&](std::initializer_list<std::string_view> endings) {
        return std::find(endings.begin(), endings.end(), ending) != endings.end();
    };

    // минута, минуты, минуту, минуте
    static constexpr std::string_view feminine[] = {
        // time, money, measures
        "минут", "секунд", "миллисекунд", "микросекунд", "недел", "эпох", "копейк", "гривн", "крон", "лир", "йен", "тысяч", "тонн", "мил", "единиц", "половин",
        "пар", "дюжин", "сотн", "штук", "штучк", "дол", "порци", "капл", "ложк", "чашк", "кружк", "тарелк", "бутылк", "банк", "пачк", "коробк", "упаковк", "таблетк",
        "капсул", "доз", "калори",
        // text and documents
        "страниц", "строк", "строчк", "букв", "цифр", "фраз", "глав", "книг", "стать", "таблиц", "колонк", "кавычк", "скобк", "цитат", "ссылк", "сноск",
        "заметк", "записк", "анкет", "справк", "заявк", "подписк", "публикаци", "истори", "новелл", "поэм", "газет", "тем", "лекци", "программ",
        // software
        "верси", "сесси", "задач", "команд", "ошибк", "попытк", "проблем", "папк", "кнопк", "вкладк", "ветк", "правк", "библиотек", "систем", "схем", "баз",
        "копи", "функци", "переменн", "матриц", "карт", "видеокарт", "карточк", "картинк", "картин", "иконк", "проверк", "настройк", "установк", "загрузк",
        "сборк", "ячейк", "метк", "заглушк", "утечк", "атак", "подсказк", "реплик", "категори", "групп", "платформ",
        // people, places, things
        "женщин", "девочк", "девушк", "сестр", "подруг", "бабушк", "студентк", "кошк", "собак", "птиц", "рыб", "коров", "голов", "ног", "рук", "семь", "компани",
        "фирм", "организаци", "стран", "школ", "больниц", "квартир", "комнат", "улиц", "деревн", "станци", "остановк", "машин", "камер", "ламп", "батарейк", "розетк",
        "труб", "трубк", "стен", "полк", "сумк", "рубашк", "монет", "купюр", "марк", "игрушк", "конфет", "груш", "роз", "свеч", "сигарет", "звезд",
        "планет", "волн", "гор", "рек", "дорог", "полос", "лини", "точк", "сторон", "зон", "границ", "вершин", "башн", "шахт", "бомб", "ракет", "пушк", "стрел",
        // events and abstractions
        "игр", "побед", "встреч", "поездк", "прогулк", "тренировк", "передач", "сери", "песн", "сцен", "фаз", "стади", "смен",
        "причин", "иде", "теори", "теорем", "гипотез", "оценк", "отметк", "цен", "скидк", "покупк", "продаж", "сделк", "сумм", "сил", "жертв", "ваканси",
        "просьб", "жалоб", "шутк", "находк", "загадк", "разработк", "сортировк", "операци"};
    // ночь, ночи
    static constexpr std::string_view soft[] = {
        "ноч", "част", "модел", "запис", "подпис", "надпис", "рукопис", "вещ", "реч", "мелоч", "цел", "рол", "детал", "двер", "площад", "тетрад", "лошад", "сет", "нит",
        "цеп", "ветв", "церков", "кроват", "ступен", "степен", "четверт", "трет", "област", "отрасл", "мысл", "смерт", "жизн", "связ", "очеред", "панел", "параллел",
        "диагонал", "медал", "доч", "печ", "печат", "повест", "песн", "смес", "осен", "кост", "ос", "тен", "мыш", "пристан", "ткан", "карусел"};
    // станция, миссия, технология, скорость
    static constexpr std::string_view feminine_suffixes[] = {"ци", "сси", "логи", "графи", "ровк"};
    static constexpr std::string_view soft_suffixes[] = {"ност", "мост", "рост", "зост"};
    // окно, окне
    static constexpr std::string_view neuter[] = {
        "окн", "окошк", "мест", "слов", "числ", "дел", "письм", "лиц", "яйц", "яблок", "дерев", "ядр", "очк", "звен", "блюд", "ведр", "зерн", "кресл", "кольц", "колес",
        "крыл", "пер", "пятн", "стекл", "облак", "озер", "сел", "полотенц", "одеял", "зеркал", "правил", "лет", "чуд", "ребр", "утр"};
    // сообщение, сообщении, устройство
    static constexpr std::string_view neuter_suffixes[] = {"ани", "ени", "яни", "ыти", "яти", "стви", "лови", "личи", "ств"};
    static constexpr std::string_view whole_words[] = {"видео", "фото", "меню", "интервью", "резюме", "шоу", "радио", "кафе", "метро", "такси", "реле", "поле", "море", "сердце", "солнце", "время", "имя"};

    if (has_stem(word, whole_words)) return CountedWord{GrammaticalGender::Neuter, "о"};
    if (ends_in({"а", "я", "ы", "и", "у", "ю", "е"}) && (has_stem(stem, feminine) || has_suffix(stem, feminine_suffixes)))
        return CountedWord{GrammaticalGender::Feminine, ending};
    if (ends_in({"ь", "и"}) && (has_stem(stem, soft) || has_suffix(stem, soft_suffixes))) return CountedWord{GrammaticalGender::Feminine, ending};
    if (ends_in({"о", "е"}) && has_stem(stem, neuter)) {
        static constexpr std::string_view soft_stem[] = {"ц"};
        return CountedWord{GrammaticalGender::Neuter, has_suffix(stem, soft_stem) ? "о" : ending};
    }
    if (ends_in({"о", "е", "и"}) && has_suffix(stem, neuter_suffixes)) return CountedWord{GrammaticalGender::Neuter, ending == "и" ? ending : "о"};
    return std::nullopt;
}

} // namespace engine::text::normalization
