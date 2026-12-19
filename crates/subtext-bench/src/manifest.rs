//! Manifest: JSONL, one clip per line.
//!
//! ```json
//! {"id":"c1","audio":"c1.wav","text":"hello world","lang":"en","set":"golden-synthetic",
//!  "accent":"us","target_lang":"es","translation_ref":"hola mundo","speech":[[0.5,1.14]]}
//! ```
//!
//! `audio` is relative to the manifest file. `speech` lists the true speech
//! segments in seconds; it enables the hallucination metric (an empty list
//! means the clip has no speech at all). Blank lines are ignored.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use subtext_core::{Error, Result};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub id: String,
    pub audio: String,
    /// Reference transcript.
    pub text: String,
    pub lang: String,
    pub set: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accent: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_lang: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translation_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speech: Option<Vec<[f64; 2]>>,
    /// Absolute-ish path to the audio file, filled in by [`Manifest::load`].
    #[serde(skip)]
    pub audio_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct Manifest {
    pub path: PathBuf,
    pub clips: Vec<Clip>,
}

impl Manifest {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Config(format!("cannot read manifest {}: {e}", path.display())))?;
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mut clips = Vec::new();
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let mut clip: Clip =
                serde_json::from_str(line).map_err(|e| Error::Config(format!("{}:{}: {e}", path.display(), n + 1)))?;
            clip.audio_path = dir.join(&clip.audio);
            clips.push(clip);
        }
        Ok(Self {
            path: path.to_path_buf(),
            clips,
        })
    }

    /// Writes the manifest as JSONL.
    pub fn write(path: impl AsRef<Path>, clips: &[Clip]) -> Result<()> {
        let mut out = String::new();
        for c in clips {
            out.push_str(&serde_json::to_string(c).map_err(|e| Error::Config(e.to_string()))?);
            out.push('\n');
        }
        std::fs::write(path, out)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_jsonl_with_optional_fields() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.jsonl");
        std::fs::write(
            &p,
            concat!(
                r#"{"id":"a","audio":"x/a.wav","text":"hi","lang":"en","set":"s"}"#,
                "\n\n",
                r#"{"id":"b","audio":"b.wav","text":"","lang":"en","set":"s","accent":"uk","speech":[[0.5,1.0]],"target_lang":"es","translation_ref":"hola"}"#,
                "\n"
            ),
        )
        .unwrap();
        let m = Manifest::load(&p).unwrap();
        assert_eq!(m.clips.len(), 2);
        assert_eq!(m.clips[0].audio_path, dir.path().join("x/a.wav"));
        assert_eq!(m.clips[0].speech, None);
        assert_eq!(m.clips[1].speech, Some(vec![[0.5, 1.0]]));
        assert_eq!(m.clips[1].accent.as_deref(), Some("uk"));
    }

    #[test]
    fn bad_line_reports_position() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.jsonl");
        std::fs::write(&p, "{\"id\":1}\n").unwrap();
        let err = Manifest::load(&p).unwrap_err().to_string();
        assert!(err.contains(":1:"), "{err}");
    }
}
