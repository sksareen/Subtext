use std::collections::HashMap;
use subtext_core::{Result, Translation, TranslationRequest, Translator};

/// Word-by-word dictionary translation. Unknown words are kept as is.
#[derive(Debug, Clone, Default)]
pub struct DictionaryTranslator {
    map: HashMap<String, String>,
}

fn key(word: &str) -> String {
    word.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()
}

impl DictionaryTranslator {
    pub fn new<I, A, B>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (A, B)>,
        A: AsRef<str>,
        B: Into<String>,
    {
        Self {
            map: pairs.into_iter().map(|(a, b)| (key(a.as_ref()), b.into())).collect(),
        }
    }

    /// About 40 common English words to Spanish.
    pub fn demo_en_es() -> Self {
        Self::new([
            ("hello", "hola"),
            ("world", "mundo"),
            ("how", "cómo"),
            ("are", "estás"),
            ("you", "tú"),
            ("good", "buen"),
            ("morning", "día"),
            ("evening", "tarde"),
            ("night", "noche"),
            ("thank", "gracias"),
            ("thanks", "gracias"),
            ("please", "por favor"),
            ("yes", "sí"),
            ("no", "no"),
            ("the", "el"),
            ("a", "un"),
            ("is", "es"),
            ("this", "esto"),
            ("that", "eso"),
            ("we", "nosotros"),
            ("they", "ellos"),
            ("i", "yo"),
            ("and", "y"),
            ("to", "a"),
            ("of", "de"),
            ("in", "en"),
            ("my", "mi"),
            ("name", "nombre"),
            ("what", "qué"),
            ("where", "dónde"),
            ("today", "hoy"),
            ("tomorrow", "mañana"),
            ("friend", "amigo"),
            ("welcome", "bienvenido"),
            ("meeting", "reunión"),
            ("water", "agua"),
            ("food", "comida"),
            ("time", "tiempo"),
            ("people", "gente"),
            ("work", "trabajo"),
        ])
    }

    fn translate_text(&self, text: &str) -> String {
        text.split_whitespace()
            .map(|w| self.map.get(&key(w)).map(String::as_str).unwrap_or(w))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

impl Translator for DictionaryTranslator {
    fn name(&self) -> &str {
        "dictionary"
    }

    fn translate(&mut self, req: &TranslationRequest) -> Result<Translation> {
        Ok(Translation {
            text: self.translate_text(&req.text),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use subtext_core::Lang;

    fn req(text: &str) -> TranslationRequest {
        TranslationRequest {
            text: text.into(),
            source: None,
            target: Lang::new("es"),
            context: vec![],
            glossary: vec![],
        }
    }

    #[test]
    fn translates_known_and_keeps_unknown() {
        let mut t = DictionaryTranslator::demo_en_es();
        assert_eq!(t.name(), "dictionary");
        assert_eq!(
            t.translate(&req("Hello, WORLD zebra")).unwrap().text,
            "hola mundo zebra"
        );
        assert_eq!(t.translate(&req("")).unwrap().text, "");
    }

    #[test]
    fn custom_pairs() {
        let mut t = DictionaryTranslator::new([("cat", "gato")]);
        assert_eq!(t.translate(&req("the cat")).unwrap().text, "the gato");
    }
}
