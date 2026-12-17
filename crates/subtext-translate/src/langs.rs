//! Language code tables. Our codes: en es fr de ja zh ko hi pt it.

use subtext_core::{Error, Lang, Result};

/// "pt-BR" -> "pt", "zh_Hans" -> "zh".
fn primary(lang: &Lang) -> String {
    lang.as_str()
        .split(['-', '_'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
}

/// FLORES-200 code used by NLLB.
pub fn nllb_code(lang: &Lang) -> Result<&'static str> {
    Ok(match primary(lang).as_str() {
        "en" => "eng_Latn",
        "es" => "spa_Latn",
        "fr" => "fra_Latn",
        "de" => "deu_Latn",
        "ja" => "jpn_Jpan",
        "zh" => "zho_Hans",
        "ko" => "kor_Hang",
        "hi" => "hin_Deva",
        "pt" => "por_Latn",
        "it" => "ita_Latn",
        _ => return Err(Error::Config(format!("NLLB: unsupported language '{lang}'"))),
    })
}

/// English language name used in Hy-MT2 prompts (the model card asks for full names).
pub fn hymt_name(lang: &Lang) -> Result<&'static str> {
    Ok(match primary(lang).as_str() {
        "en" => "English",
        "es" => "Spanish",
        "fr" => "French",
        "de" => "German",
        "ja" => "Japanese",
        "zh" => "Chinese",
        "ko" => "Korean",
        "hi" => "Hindi",
        "pt" => "Portuguese",
        "it" => "Italian",
        _ => return Err(Error::Config(format!("Hy-MT2: unsupported language '{lang}'"))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_codes_and_variants() {
        assert_eq!(nllb_code(&Lang::new("pt-BR")).unwrap(), "por_Latn");
        assert_eq!(nllb_code(&Lang::new("zh")).unwrap(), "zho_Hans");
        assert_eq!(hymt_name(&Lang::new("ja")).unwrap(), "Japanese");
        assert!(nllb_code(&Lang::new("xx")).is_err());
        assert!(hymt_name(&Lang::new("")).is_err());
    }
}
