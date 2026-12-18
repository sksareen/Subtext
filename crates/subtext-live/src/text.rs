//! Caption text clean-up, shared by every speech engine.

use std::sync::OnceLock;

use regex::Regex;

const JUNK: &[&str] = &[
    "",
    "music",
    "music.",
    "you",
    "thank you.",
    "thanks for watching!",
    "bye.",
    ".",
];

fn noise() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\*[^*]*\*|\[[^\]]*\]|\([^)]*\)|[♪♫¶]").unwrap())
}

fn has_word() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^\W\d_]{2}").unwrap())
}

/// Drops sound tags ("[music]", "(laughs)"), collapses whitespace, and returns "" for text with
/// no real word in it or for the stock phrases models hallucinate on silence.
pub fn clean(text: &str) -> String {
    let text = noise().replace_all(text, " ");
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if !has_word().is_match(&text) || JUNK.contains(&text.to_lowercase().as_str()) {
        return String::new();
    }
    text
}

/// Lower-cased word with punctuation stripped, for comparing words across decodes.
pub fn norm(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphanumeric() || *c == '\'' || *c == '_')
        .flat_map(char::to_lowercase)
        .collect()
}

/// Splits text into sentences after `.!?。！？` followed by whitespace (NLLB tends to drop later
/// sentences of a multi-sentence input, so each one is translated on its own).
pub fn sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut prev_end = false;
    for (i, c) in text.char_indices() {
        if c.is_whitespace() && prev_end {
            let s = text[start..i].trim();
            if !s.is_empty() {
                out.push(s);
            }
            start = i;
        }
        prev_end = matches!(c, '.' | '!' | '?' | '。' | '！' | '？');
    }
    let s = text[start..].trim();
    if !s.is_empty() {
        out.push(s);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans() {
        assert_eq!(clean("  [Music] hello   there (laughs) "), "hello there");
        assert_eq!(clean("Thank you."), "");
        assert_eq!(clean("♪ ♪"), "");
        assert_eq!(clean("42"), "");
        assert_eq!(clean("¿Qué tal?"), "¿Qué tal?");
    }

    #[test]
    fn norms() {
        assert_eq!(norm("Don't,"), "don't");
        assert_eq!(norm("ÉTÉ."), "été");
    }

    #[test]
    fn splits() {
        assert_eq!(
            sentences("Hi there. How are you? Fine"),
            vec!["Hi there.", "How are you?", "Fine"]
        );
        assert_eq!(sentences("3.5 apples"), vec!["3.5 apples"]);
        assert_eq!(sentences("你好。 再见"), vec!["你好。", "再见"]);
        assert!(sentences("  ").is_empty());
    }
}
