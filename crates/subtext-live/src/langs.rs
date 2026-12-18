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
];

/// Languages Parakeet TDT 0.6B v3 transcribes. Everything else goes to Whisper.
const PARAKEET: &[&str] = &[
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro",
    "sk", "sl", "es", "sv", "ru", "uk",
];

pub fn nllb_code(whisper: &str) -> Option<&'static str> {
    NLLB.iter().find(|(w, _)| *w == whisper).map(|(_, n)| *n)
}

pub fn parakeet_speaks(whisper: &str) -> bool {
    PARAKEET.contains(&whisper)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps() {
        assert_eq!(nllb_code("es"), Some("spa_Latn"));
        assert_eq!(nllb_code("xx"), None);
        assert!(parakeet_speaks("de"));
        assert!(!parakeet_speaks("ja"));
        // Every Parakeet language can be translated.
        assert!(PARAKEET.iter().all(|l| nllb_code(l).is_some()));
    }
}
