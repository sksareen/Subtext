//! Language codes: Whisper (ISO 639-1) for speech, NLLB-200 (FLORES) for translation.

/// Whisper code -> NLLB-200 code, for the languages Whisper detects well.
const NLLB: &[(&str, &str)] = &[
    ("en", "eng_Latn"),
    ("es", "spa_Latn"),
    ("hi", "hin_Deva"),
    ("fr", "fra_Latn"),
    ("de", "deu_Latn"),
    ("it", "ita_Latn"),
    ("pt", "por_Latn"),
    ("ja", "jpn_Jpan"),
    ("ko", "kor_Hang"),
    ("zh", "zho_Hans"),
    ("ar", "arb_Arab"),
    ("ru", "rus_Cyrl"),
    ("tr", "tur_Latn"),
    ("nl", "nld_Latn"),
    ("pl", "pol_Latn"),
    ("uk", "ukr_Cyrl"),
    ("vi", "vie_Latn"),
    ("id", "ind_Latn"),
    ("th", "tha_Thai"),
    ("bn", "ben_Beng"),
    ("ur", "urd_Arab"),
    ("ta", "tam_Taml"),
    ("te", "tel_Telu"),
    ("mr", "mar_Deva"),
    ("gu", "guj_Gujr"),
    ("pa", "pan_Guru"),
    ("fa", "pes_Arab"),
    ("he", "heb_Hebr"),
    ("el", "ell_Grek"),
    ("sv", "swe_Latn"),
    ("da", "dan_Latn"),
    ("no", "nob_Latn"),
    ("fi", "fin_Latn"),
    ("cs", "ces_Latn"),
    ("ro", "ron_Latn"),
    ("hu", "hun_Latn"),
    ("ms", "zsm_Latn"),
    ("tl", "tgl_Latn"),
    ("sw", "swh_Latn"),
    ("ca", "cat_Latn"),
    ("bg", "bul_Cyrl"),
    ("hr", "hrv_Latn"),
    ("et", "est_Latn"),
    ("lv", "lvs_Latn"),
    ("lt", "lit_Latn"),
    ("mt", "mlt_Latn"),
    ("sk", "slk_Latn"),
    ("sl", "slv_Latn"),
    ("km", "khm_Khmr"),
    ("my", "mya_Mymr"),
];

/// Languages Parakeet TDT 0.6B v3 transcribes. Everything else goes to Whisper.
const PARAKEET: &[&str] = &[
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro",
    "sk", "sl", "es", "sv", "ru", "uk",
];

/// Whisper code <-> English name, for models that report or want full names.
const NAMES: &[(&str, &str)] = &[
    ("en", "English"),
    ("es", "Spanish"),
    ("hi", "Hindi"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("zh", "Chinese"),
    ("ar", "Arabic"),
    ("ru", "Russian"),
    ("tr", "Turkish"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("uk", "Ukrainian"),
    ("vi", "Vietnamese"),
    ("id", "Indonesian"),
    ("th", "Thai"),
    ("bn", "Bengali"),
    ("ur", "Urdu"),
    ("ta", "Tamil"),
    ("te", "Telugu"),
    ("mr", "Marathi"),
    ("gu", "Gujarati"),
    ("fa", "Persian"),
    ("he", "Hebrew"),
    ("cs", "Czech"),
    ("ms", "Malay"),
    ("tl", "Filipino"),
    ("km", "Khmer"),
    ("my", "Burmese"),
    ("el", "Greek"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("ro", "Romanian"),
    ("hu", "Hungarian"),
    ("yue", "Cantonese"),
];

/// Hy-MT2 1.8B's 33 languages (Whisper codes; Cantonese and minority languages left out).
const HYMT: &[&str] = &[
    "zh", "en", "fr", "pt", "es", "ja", "tr", "ru", "ar", "ko", "th", "it", "de", "vi", "ms", "id", "tl", "hi", "pl",
    "cs", "nl", "km", "my", "fa", "gu", "ur", "te", "mr", "he", "bn", "ta", "uk",
];

/// A language as a model reported it ("Chinese", "zh", "<|zh|>") -> Whisper code, or "".
pub fn code_from_name(raw: &str) -> String {
    let t = raw.trim().trim_matches(|c: char| !c.is_alphanumeric());
    if t.is_empty() {
        return String::new();
    }
    if let Some((c, _)) = NAMES
        .iter()
        .find(|(c, n)| n.eq_ignore_ascii_case(t) || c.eq_ignore_ascii_case(t))
    {
        return c.to_string();
    }
    if t.len() <= 3 && t.chars().all(|c| c.is_ascii_alphabetic()) {
        return t.to_ascii_lowercase();
    }
    String::new()
}

/// Language from the writing system of a transcript, for scripts that name one language well
/// enough for routing and translation: kana means Japanese, Hangul Korean, Han alone Chinese, and so on.
/// Latin and Cyrillic text returns None.
pub fn lang_from_script(text: &str) -> Option<&'static str> {
    let mut counts = [0usize; 8];
    for c in text.chars() {
        let i = match c as u32 {
            0x3040..=0x30FF => 0,                   // kana
            0xAC00..=0xD7AF | 0x1100..=0x11FF => 1, // Hangul
            0x4E00..=0x9FFF | 0x3400..=0x4DBF => 2, // Han
            0x0900..=0x097F => 3,                   // Devanagari
            0x0600..=0x06FF => 4,                   // Arabic
            0x0E00..=0x0E7F => 5,                   // Thai
            0x0590..=0x05FF => 6,                   // Hebrew
            0x0980..=0x09FF => 7,                   // Bengali
            _ => continue,
        };
        counts[i] += 1;
    }
    if counts[0] > 0 {
        return Some("ja");
    }
    let (i, n) = counts.iter().enumerate().max_by_key(|(_, n)| **n)?;
    if *n == 0 {
        return None;
    }
    Some(["ja", "ko", "zh", "hi", "ar", "th", "he", "bn"][i])
}

/// The language of a transcript: its script when that settles it, else a text classifier
/// (whatlang). Qwen3-ASR does not always name the language, and Latin or Cyrillic script alone
/// cannot tell Spanish from English.
pub fn lang_from_text(text: &str) -> Option<&'static str> {
    text_lang(text, 8, false)
}

/// Like `lang_from_text`, but only for a long transcript whose language whatlang is sure of: used
/// to overrule a language check that heard just the first second or two of a caption.
pub fn lang_from_text_sure(text: &str) -> Option<&'static str> {
    text_lang(text, 30, true)
}

fn text_lang(text: &str, min_letters: usize, sure: bool) -> Option<&'static str> {
    if let Some(l) = lang_from_script(text) {
        return Some(l);
    }
    if text.chars().filter(|c| c.is_alphabetic()).count() < min_letters {
        return None;
    }
    const ISO3: &[(&str, &str)] = &[
        ("eng", "en"),
        ("spa", "es"),
        ("fra", "fr"),
        ("deu", "de"),
        ("ita", "it"),
        ("por", "pt"),
        ("nld", "nl"),
        ("pol", "pl"),
        ("rus", "ru"),
        ("ukr", "uk"),
        ("tur", "tr"),
        ("ces", "cs"),
        ("swe", "sv"),
        ("dan", "da"),
        ("fin", "fi"),
        ("ron", "ro"),
        ("hun", "hu"),
        ("ell", "el"),
        ("bul", "bg"),
        ("hrv", "hr"),
        ("slk", "sk"),
        ("slv", "sl"),
        ("lit", "lt"),
        ("lav", "lv"),
        ("est", "et"),
        ("vie", "vi"),
        ("ind", "id"),
        ("tgl", "tl"),
    ];
    // Only languages we caption: an open list mistakes short Spanish for Catalan.
    static DETECTOR: std::sync::OnceLock<whatlang::Detector> = std::sync::OnceLock::new();
    let det = DETECTOR.get_or_init(|| {
        let allow = ISO3.iter().filter_map(|(c, _)| whatlang::Lang::from_code(*c)).collect();
        whatlang::Detector::with_allowlist(allow)
    });
    let info = det.detect(text)?;
    let code = info.lang().code();
    if matches!(code, "spa" | "por" | "ita") {
        // Trigrams mix up Spanish, Portuguese and Italian on short lines; their small words don't.
        let (lang, margin) = romance(text);
        return (!sure || margin >= 2).then_some(lang).flatten();
    }
    if sure && info.confidence() < 0.5 {
        return None;
    }
    ISO3.iter().find(|(c, _)| *c == code).map(|(_, w)| *w)
}

/// Spanish, Portuguese or Italian by function words and letters only one of them uses, with the
/// winning margin. `None` when nothing tells them apart.
fn romance(text: &str) -> (Option<&'static str>, i32) {
    const WORDS: [(&str, &[&str]); 3] = [
        (
            "es",
            &[
                "el", "los", "las", "y", "es", "por", "con", "para", "una", "mis", "muy", "del", "al", "pero", "como",
                "está", "hoy", "señor", "usted", "tardes", "buenas", "yo", "nosotros",
            ],
        ),
        (
            "pt",
            &[
                "o", "os", "as", "e", "é", "em", "um", "uma", "do", "da", "dos", "das", "não", "com", "você", "muito",
                "no", "na", "mas", "isso", "eu", "nós", "obrigado", "boa",
            ],
        ),
        (
            "it",
            &[
                "il",
                "lo",
                "gli",
                "e",
                "è",
                "di",
                "che",
                "un",
                "una",
                "per",
                "con",
                "non",
                "sono",
                "del",
                "della",
                "molto",
                "ma",
                "io",
                "noi",
                "buongiorno",
                "grazie",
            ],
        ),
    ];
    let lower = text.to_lowercase();
    let mut score = [0i32; 3];
    for w in lower.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()) {
        for (i, (_, list)) in WORDS.iter().enumerate() {
            if list.contains(&w) {
                score[i] += 1;
            }
        }
    }
    for c in lower.chars() {
        match c {
            'ñ' | '¿' | '¡' => score[0] += 2,
            'ã' | 'õ' | 'ç' => score[1] += 2,
            _ => {}
        }
    }
    let mut order = [0usize, 1, 2];
    order.sort_by_key(|&i| -score[i]);
    let (best, second) = (score[order[0]], score[order[1]]);
    if best == second {
        return (None, 0);
    }
    (Some(WORDS[order[0]].0), best - second)
}

/// English name Hy-MT2 wants for an NLLB target code, if Hy-MT2 translates into it.
pub fn hymt_target(nllb: &str) -> Option<&'static str> {
    let (code, _) = NLLB.iter().find(|(_, n)| *n == nllb)?;
    if !HYMT.contains(code) {
        return None;
    }
    NAMES.iter().find(|(c, _)| c == code).map(|(_, n)| *n)
}

pub fn nllb_code(whisper: &str) -> Option<&'static str> {
    NLLB.iter().find(|(w, _)| *w == whisper).map(|(_, n)| *n)
}

pub fn parakeet_speaks(whisper: &str) -> bool {
    PARAKEET.contains(&whisper)
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_hymt_language_is_a_target() {
        for code in super::HYMT {
            let nllb = super::nllb_code(code).unwrap_or_else(|| panic!("{code} has no NLLB code"));
            assert!(super::hymt_target(nllb).is_some(), "{code} has no Hy-MT2 name");
        }
    }

    #[test]
    fn text_lang() {
        use super::lang_from_text;
        assert_eq!(
            lang_from_text("Esta prenda es amplia. Talla menor al habitual."),
            Some("es")
        );
        assert_eq!(
            lang_from_text("Thanks everyone for joining the call today."),
            Some("en")
        );
        assert_eq!(lang_from_text("抜群の運動神経を持ち合わせ"), Some("ja"));
        assert_eq!(lang_from_text("ok"), None);
        let es = "Days, manavamos a visitar el museo de arte con mis amigos, después sineromis juntos en el centro.";
        assert_eq!(super::lang_from_text_sure(es), Some("es"));
        assert_eq!(super::lang_from_text_sure("Buenas tardes."), None);
        assert_eq!(lang_from_text("Esta prenda es amplia."), Some("es"));
        assert_eq!(lang_from_text("Bom dia, tudo bem com você?"), Some("pt"));
        assert_eq!(lang_from_text("Grazie mille, sono molto contento."), Some("it"));
    }

    use super::*;

    #[test]
    fn maps() {
        assert_eq!(nllb_code("es"), Some("spa_Latn"));
        assert_eq!(nllb_code("xx"), None);
        assert!(parakeet_speaks("de"));
        assert!(!parakeet_speaks("ja"));
        assert_eq!(lang_from_script("抜群の運動神経"), Some("ja"));
        assert_eq!(lang_from_script("你好世界"), Some("zh"));
        assert_eq!(lang_from_script("안녕하세요"), Some("ko"));
        assert_eq!(lang_from_script("नमस्ते"), Some("hi"));
        assert_eq!(lang_from_script("hello"), None);
        assert_eq!(code_from_name("Chinese"), "zh");
        assert_eq!(code_from_name("<|ja|>"), "ja");
        assert_eq!(code_from_name(""), "");
        assert_eq!(hymt_target("spa_Latn"), Some("Spanish"));
        assert_eq!(hymt_target("jpn_Jpan"), Some("Japanese"));
        assert_eq!(hymt_target("swh_Latn"), None);
        // Every Parakeet language can be translated.
        assert!(PARAKEET.iter().all(|l| nllb_code(l).is_some()));
    }
}
