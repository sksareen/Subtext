//! Text normalisation for scoring.
//!
//! Reference and hypothesis go through the same function before they are
//! compared, so scores do not depend on casing or punctuation style.
//!
//! Rules:
//! 1. Unicode lowercase (`str::to_lowercase`).
//! 2. Hyphens, dashes (`-`, U+2010 to U+2015) and slashes become spaces, so
//!    "well-known" is two words and "and/or" is two words.
//! 3. An apostrophe (`'` or U+2019) between two letters or digits is kept and
//!    written as `'` ("don't", "l'eau"). Any other apostrophe is dropped.
//! 4. All other punctuation is deleted: ASCII punctuation, Latin-1 punctuation
//!    and symbols such as inverted marks and guillemets, general punctuation
//!    (U+2000 to U+206F), CJK punctuation (U+3000 block) and fullwidth
//!    punctuation. Letters, digits and combining marks (Thai vowel and tone
//!    marks, accents) are kept.
//! 5. Whitespace runs collapse to one space; the ends are trimmed.
//!
//! Units: languages in [`is_char_lang`] (zh, ja, ko, th) are written without
//! spaces between words, so they are scored per character (CER) over the
//! normalised text with spaces removed. Every other language is scored per
//! word (WER) over whitespace-separated tokens.

/// True for languages scored by character error rate.
pub fn is_char_lang(lang: &str) -> bool {
    let primary = lang.split(['-', '_']).next().unwrap_or("").to_lowercase();
    matches!(primary.as_str(), "zh" | "ja" | "ko" | "th")
}

fn is_dash_or_slash(c: char) -> bool {
    matches!(c, '-' | '/' | '\u{2010}'..='\u{2015}')
}

fn is_apostrophe(c: char) -> bool {
    c == '\'' || c == '\u{2019}'
}

fn is_punct(c: char) -> bool {
    let u = c as u32;
    c.is_ascii_punctuation()
        || matches!(u,
            0xA1..=0xA9 | 0xAB..=0xB4 | 0xB6..=0xB9 | 0xBB..=0xBF | 0xD7 | 0xF7
            | 0x2000..=0x206F | 0x2E00..=0x2E7F
            | 0x3000..=0x3004 | 0x3008..=0x3020 | 0x3030 | 0x303D | 0x30FB
            | 0xFE30..=0xFE4F | 0xFF01..=0xFF0F | 0xFF1A..=0xFF20 | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65)
}

fn is_word_char(c: char) -> bool {
    !c.is_whitespace() && !is_punct(c) && !is_apostrophe(c)
}

/// Normalises text as described in the module docs.
pub fn normalize(text: &str) -> String {
    let chars: Vec<char> = text.to_lowercase().chars().collect();
    let mut out = String::with_capacity(text.len());
    for (i, &c) in chars.iter().enumerate() {
        if is_dash_or_slash(c) || c.is_whitespace() {
            out.push(' ');
        } else if is_apostrophe(c) {
            let before = i > 0 && is_word_char(chars[i - 1]) && !is_dash_or_slash(chars[i - 1]);
            let after = chars
                .get(i + 1)
                .is_some_and(|n| is_word_char(*n) && !is_dash_or_slash(*n));
            if before && after {
                out.push('\'');
            }
        } else if !is_punct(c) {
            out.push(c);
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Normalised whitespace-separated tokens.
pub fn words(text: &str) -> Vec<String> {
    normalize(text)
        .split(' ')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

/// Normalised characters with spaces removed.
pub fn chars(text: &str) -> Vec<char> {
    normalize(text).chars().filter(|c| *c != ' ').collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowercases_and_strips_punctuation() {
        assert_eq!(normalize("  Hello,   World! "), "hello world");
        assert_eq!(normalize("¿Cómo estás?"), "cómo estás");
        assert_eq!(normalize("“Quoted” text…"), "quoted text");
        assert_eq!(normalize("U.S. $5"), "us 5");
    }

    #[test]
    fn apostrophes_inside_words_stay() {
        assert_eq!(normalize("Don't stop"), "don't stop");
        assert_eq!(normalize("it’s"), "it's");
        assert_eq!(normalize("'quoted' dogs'"), "quoted dogs");
        assert_eq!(normalize("-'x"), "x");
    }

    #[test]
    fn dashes_and_slashes_split_words() {
        assert_eq!(normalize("well-known and/or"), "well known and or");
        assert_eq!(normalize("a — b"), "a b");
    }

    #[test]
    fn cjk_and_thai() {
        assert_eq!(normalize("你好，世界。"), "你好世界");
        assert_eq!(chars("你好， 世界。"), vec!['你', '好', '世', '界']);
        // Thai combining marks survive.
        assert_eq!(normalize("สวัสดี!"), "สวัสดี");
        assert_eq!(normalize("こんにちは、世界！"), "こんにちは世界");
    }

    #[test]
    fn language_units() {
        assert!(is_char_lang("zh"));
        assert!(is_char_lang("ZH-CN"));
        assert!(is_char_lang("ja"));
        assert!(!is_char_lang("en"));
        assert!(!is_char_lang("es-MX"));
    }

    #[test]
    fn words_split() {
        assert_eq!(words("A  b, c"), ["a", "b", "c"]);
        assert!(words("...").is_empty());
    }
}
