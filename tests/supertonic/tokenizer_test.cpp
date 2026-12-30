#include "engine/framework/text/preparation.h"
#include "engine/framework/text/codepoints.h"
#include "engine/models/supertonic/tokenizer_text.h"

#include "unicode_test_cases.h"

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

using engine::test::unicode::require_eq_u32_vector;
using engine::test::unicode::supertonic_failure_class_nfkd_cases;

struct TextCase {
    const char * language;
    const char * text;
};

namespace prep = engine::text::normalization;
const prep::PreparationOptions nfkd{prep::UnicodeForm::NFKD, prep::Whitespace::Preserve};

const std::vector<TextCase> & supertonic_issue_text_cases() {
    static const std::vector<TextCase> cases = {
        {"en", "Hello there."},
        {"en", "你好"},
        {"en", "你好。"},
        {"en", "你好！"},
        {"en", "你好，世界"},
        {"en", "你好!"},
        {"ja", "こんにちは / コンニチハ / ガガガ"},
        {"ja", "日本語"},
        {"ja", "はい、そうです"},
        {"ja", "こんにちは！"},
        {"ko", "안녕하세요"},
        {"ko", "안녕하세요"},
        {"ko", "안녕하세요！"},
        {"vi", "Xin chào bạn"},
        {"vi", "Xin chao ban"},
    };
    return cases;
}

const std::vector<TextCase> & supertonic_supported_language_text_cases() {
    static const std::vector<TextCase> cases = {
        {"en", "The careful narrator paused at the red signal, then described the quiet station clearly."},
        {"ko", "오늘 아침 연구실에서 팀원들은 새 음성 모델의 발음과 쉼표 뒤 멈춤을 차분히 확인했습니다."},
        {"ja", "今朝の研究室で、担当者は新しい音声モデルの発音と句読点の間を丁寧に確認しました。"},
        {"ar", "في صباح هادئ، شرح المهندس نتيجة الاختبار بوضوح ثم توقف قليلا عند كل فاصلة."},
        {"bg", "Тази сутрин екипът провери гласа, паузите и ясното произношение в новия модел."},
        {"cs", "Ráno tým pečlivě ověřil hlas, krátké pauzy po čárkách a srozumitelnou výslovnost."},
        {"da", "I morges testede holdet stemmen, pauserne efter kommaer og en tydelig rolig udtale."},
        {"de", "Am Morgen prüfte das Team die Stimme, kurze Pausen nach Kommas und klare Aussprache."},
        {"el", "Το πρωί η ομάδα έλεγξε τη φωνή, τις παύσεις μετά τα κόμματα και την καθαρή άρθρωση."},
        {"es", "Esta mañana el equipo revisó la voz, las pausas tras las comas y una pronunciación clara."},
        {"et", "Täna hommikul kontrollis meeskond häält, komajärgseid pause ja selget hääldust."},
        {"fi", "Tänä aamuna ryhmä tarkisti äänen, pilkkujen jälkeiset tauot ja selkeän ääntämyksen."},
        {"fr", "Ce matin, l’équipe a vérifié la voix, les pauses après les virgules et la diction claire."},
        {"hi", "आज सुबह दल ने आवाज, अल्पविराम के बाद ठहराव और स्पष्ट उच्चारण को ध्यान से परखा।"},
        {"hr", "Jutros je tim provjerio glas, kratke pauze nakon zareza i jasno izgovorene riječi."},
        {"hu", "Ma reggel a csapat ellenőrizte a hangot, a vessző utáni szüneteket és a tiszta kiejtést."},
        {"id", "Pagi ini tim memeriksa suara, jeda setelah koma, dan pengucapan yang jelas serta tenang."},
        {"it", "Stamattina il gruppo ha controllato la voce, le pause dopo le virgole e una dizione chiara."},
        {"lt", "Šį rytą komanda tikrino balsą, pauzes po kablelių ir aiškų, ramų tarimą."},
        {"lv", "Šorīt komanda pārbaudīja balsi, pauzes pēc komatiem un skaidru, mierīgu izrunu."},
        {"nl", "Vanmorgen controleerde het team de stem, pauzes na komma’s en een heldere uitspraak."},
        {"pl", "Dziś rano zespół sprawdził głos, pauzy po przecinkach oraz wyraźną wymowę."},
        {"pt", "Nesta manhã, a equipe revisou a voz, as pausas após vírgulas e a pronúncia clara."},
        {"ro", "În această dimineață, echipa a verificat vocea, pauzele după virgule și dicția clară."},
        {"ru", "Сегодня утром команда проверила голос, паузы после запятых и ясное произношение."},
        {"sk", "Dnes ráno tím skontroloval hlas, pauzy po čiarkach a jasnú, pokojnú výslovnosť."},
        {"sl", "Danes zjutraj je ekipa preverila glas, premore po vejicah in jasno izgovorjavo."},
        {"sv", "I morse granskade teamet rösten, pauser efter kommatecken och ett tydligt uttal."},
        {"tr", "Bu sabah ekip sesi, virgüllerden sonraki durakları ve açık telaffuzu dikkatle inceledi."},
        {"uk", "Сьогодні вранці команда перевірила голос, паузи після ком і чітку вимову."},
        {"vi", "Sáng nay nhóm kiểm tra giọng đọc, quãng ngừng sau dấu phẩy và cách phát âm rõ ràng."},
        {"na", "A calm speaker tests punctuation, short pauses, and steady rhythm across an unknown language tag."},
    };
    return cases;
}

const std::vector<TextCase> & supertonic_failure_class_text_cases() {
    static const std::vector<TextCase> cases = {
        {"ja", "こんにちは，世界！本当に大丈夫？"},
        {"ko", "안녕하세요，세계！정말 괜찮아요？"},
        {"na", "你好，世界！真的可以吗？"},
        {"cs", "Příliš žluťoučký kůň úpěl ďábelské ódy."},
        {"hu", "Árvíztűrő tükörfúrógép ellenőrzi a hosszú ő és ű hangokat."},
        {"pl", "Zażółć gęślą jaźń, później sprawdź ś, ź, ż oraz ą i ę."},
        {"ro", "Încălzirea verifică ă, â, î, ș și ț într-o propoziție clară."},
        {"tr", "Çağrı öğlen ışıklı köşede şüpheli küçük üçgeni inceledi."},
        {"lt", "Šį rytą ąžuolas, ėriukas, įrankis, ūdra ir žirgas skambėjo aiškiai."},
        {"lv", "Šorīt ābele, čiekurs, ģimene, ķirsis, ļaudis un žogs skanēja skaidri."},
        {"vi", "Tiếng Việt có ạ, ậ, ệ, ộ, ữ, ỳ và dấu hỏi ngã rõ ràng."},
        {"ar", "اللغة العربية تختبر الحروف والنقاط والفواصل بوضوح."},
        {"bg", "Българският текст проверява кирилица, ударения и ясна пунктуация."},
        {"el", "Τα ελληνικά ελέγχουν τόνους, διαλυτικά και καθαρή στίξη."},
        {"hi", "हिंदी वाक्य देवनागरी मात्राओं और स्पष्ट विरामों को परखता है।"},
        {"ru", "Русский текст проверяет кириллицу, запятые и ясное произношение."},
        {"uk", "Український текст перевіряє ї, є, ґ, апостроф і чіткі паузи."},
    };
    return cases;
}

std::shared_ptr<const engine::models::supertonic::SupertonicAssets> make_synthetic_supertonic_assets() {
    std::unordered_set<uint32_t> codepoints;
    for (uint32_t codepoint = 0x20; codepoint <= 0x7E; ++codepoint) {
        codepoints.insert(codepoint);
    }

    const auto add_text = [&](const TextCase & text_case) {
        const std::string wrapped = "<" + std::string(text_case.language) + ">" + text_case.text +
                                    "</" + text_case.language + ">";
        for (const uint32_t codepoint : engine::text::decode_codepoints(prep::prepare_text(wrapped, nfkd))) {
            codepoints.insert(codepoint);
        }
    };
    for (const auto & text_case : supertonic_issue_text_cases()) {
        add_text(text_case);
    }
    for (const auto & text_case : supertonic_supported_language_text_cases()) {
        add_text(text_case);
    }
    for (const auto & text_case : supertonic_failure_class_text_cases()) {
        add_text(text_case);
    }
    for (const auto & test_case : supertonic_failure_class_nfkd_cases()) {
        for (const uint32_t codepoint : test_case.expected) {
            codepoints.insert(codepoint);
        }
    }

    auto assets = std::make_shared<engine::models::supertonic::SupertonicAssets>();
    int64_t token = 1;
    for (const uint32_t codepoint : codepoints) {
        assets->unicode_indexer.emplace(codepoint, token++);
    }
    return assets;
}

void test_supertonic_tokenizer_regression_inputs() {
    const auto assets = make_synthetic_supertonic_assets();
    const engine::models::supertonic::SupertonicTextTokenizer tokenizer(assets);
    for (const auto & test_case : supertonic_failure_class_nfkd_cases()) {
        const bool unchanged = test_case.expected.size() == 1 && test_case.expected.front() == test_case.input;
        if (!unchanged) {
            engine::test::require(
                assets->unicode_indexer.find(test_case.input) == assets->unicode_indexer.end(),
                "synthetic Supertonic indexer should not contain raw failing codepoint " +
                    std::to_string(test_case.input));
        }
        for (const uint32_t codepoint : test_case.expected) {
            engine::test::require(
                assets->unicode_indexer.find(codepoint) != assets->unicode_indexer.end(),
                "synthetic Supertonic indexer missing expected normalized codepoint " + std::to_string(codepoint));
        }
    }

    for (const auto & text_case : supertonic_issue_text_cases()) {
        const auto encoded = tokenizer.encode(text_case.text, text_case.language);
        engine::test::require(encoded.length > 0, std::string("Supertonic issue input encoded for ") + text_case.language);
        engine::test::require_eq(
            encoded.ids.size(),
            encoded.mask.size(),
            std::string("Supertonic issue input mask size for ") + text_case.language);
    }
    for (const auto & text_case : supertonic_supported_language_text_cases()) {
        const auto encoded = tokenizer.encode(text_case.text, text_case.language);
        engine::test::require(
            encoded.length > 0,
            std::string("Supertonic supported language input encoded for ") + text_case.language);
        engine::test::require_eq(
            encoded.ids.size(),
            encoded.mask.size(),
            std::string("Supertonic supported language input mask size for ") + text_case.language);
    }
    for (const auto & text_case : supertonic_failure_class_text_cases()) {
        const auto encoded = tokenizer.encode(text_case.text, text_case.language);
        engine::test::require(
            encoded.length > 0,
            std::string("Supertonic failure class input encoded for ") + text_case.language);
        engine::test::require_eq(
            encoded.ids.size(),
            encoded.mask.size(),
            std::string("Supertonic failure class input mask size for ") + text_case.language);
    }
}

// Expected strings come from the reference UnicodeProcessor._preprocess_text in
// supertone-inc/supertonic py/helper.py.
void test_supertonic_tokenizer_matches_reference_preprocessing() {
    auto assets = std::make_shared<engine::models::supertonic::SupertonicAssets>();
    for (uint32_t codepoint = 0; codepoint < 0x10000; ++codepoint) {
        assets->unicode_indexer.emplace(codepoint, static_cast<int64_t>(codepoint));
    }
    const engine::models::supertonic::SupertonicTextTokenizer tokenizer(assets);
    const struct {
        const char * language;
        const char * text;
        const char * expected;
    } cases[] = {
        {"en", "  “Hello”_😀/world ! ", "<en>\"Hello\" world!</en>"},
        {"en", "A\u0085B @ C", "<en>A B at C.</en>"},
        {"en", "Write to a@b.org, e.g., today, i.e., now.", "<en>Write to a at b.org, for example, today, that is, now.</en>"},
        {"en", "Hello there 😀", "<en>Hello there.</en>"},
        {"en", "Great job! 🎉🎉", "<en>Great job!</en>"},
        {"en", "Rocket 🚀 launch", "<en>Rocket launch.</en>"},
        {"en", "Sunny ☀ day", "<en>Sunny day.</en>"},
        {"en", "Go Canada 🇨🇦", "<en>Go Canada.</en>"},
        {"ja", "すごい！", "<ja>\u3059\u3053\u3099\u3044!</ja>"},
        {"ja", "本当？", "<ja>本当?</ja>"},
        {"ja", "こんにちは。　", "<ja>こんにちは。</ja>"},
        {"ko", "안녕하세요！", "<ko>\u110b\u1161\u11ab\u1102\u1167\u11bc\u1112\u1161\u1109\u1166\u110b\u116d!</ko>"},
        {"na", "你好，世界！", "<na>你好,世界!</na>"},
        {"en", "Ｈｅｌｌｏ ， world", "<en>Hello, world.</en>"},
    };
    for (const auto & test_case : cases) {
        const auto encoded = tokenizer.encode(test_case.text, test_case.language);
        const auto expected = engine::text::decode_codepoints(test_case.expected);
        std::vector<uint32_t> actual;
        for (const int64_t id : encoded.ids) {
            actual.push_back(static_cast<uint32_t>(id));
        }
        require_eq_u32_vector(actual, expected, std::string("Supertonic reference preprocessing: ") + test_case.text);
    }
}

}  // namespace

int main() {
    try {
        test_supertonic_tokenizer_regression_inputs();
        test_supertonic_tokenizer_matches_reference_preprocessing();
        std::cout << "supertonic_tokenizer_test passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "supertonic_tokenizer_test failed: " << ex.what() << "\n";
        return 1;
    }
}
