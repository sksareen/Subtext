use std::sync::{Arc, Mutex};
use subtext_core::{Caption, CaptionSink, Result};

/// Records every caption. Clones share the same buffer, so keep one handle
/// and give another to the pipeline.
#[derive(Debug, Clone, Default)]
pub struct MemorySink {
    captions: Arc<Mutex<Vec<Caption>>>,
}

impl MemorySink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn captions(&self) -> Vec<Caption> {
        self.captions.lock().expect("sink lock").clone()
    }
}

impl CaptionSink for MemorySink {
    fn name(&self) -> &str {
        "memory"
    }

    fn show(&mut self, caption: &Caption) -> Result<()> {
        self.captions.lock().expect("sink lock").push(caption.clone());
        Ok(())
    }
}

/// Prints captions: committed text, draft in brackets, then the translation.
#[derive(Debug, Clone, Copy, Default)]
pub struct StdoutSink;

impl StdoutSink {
    pub fn render(caption: &Caption) -> String {
        let mut line = format!(
            "[{:>6.2}s] #{} {}",
            caption.stream_time.as_secs_f64(),
            caption.utterance_id,
            caption.original_committed
        );
        if !caption.original_draft.is_empty() {
            if !caption.original_committed.is_empty() {
                line.push(' ');
            }
            line.push_str(&format!("[{}]", caption.original_draft));
        }
        if let Some(t) = &caption.translation {
            line.push_str(&format!("  =>  {t}"));
        }
        if caption.is_final {
            line.push_str("  (final)");
        }
        line
    }
}

impl CaptionSink for StdoutSink {
    fn name(&self) -> &str {
        "stdout"
    }

    fn show(&mut self, caption: &Caption) -> Result<()> {
        println!("{}", Self::render(caption));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn cap(committed: &str, draft: &str, tr: Option<&str>, fin: bool) -> Caption {
        Caption {
            utterance_id: 1,
            original_committed: committed.into(),
            original_draft: draft.into(),
            translation: tr.map(String::from),
            is_final: fin,
            stream_time: Duration::from_millis(1500),
        }
    }

    #[test]
    fn memory_sink_clones_share_buffer() {
        let handle = MemorySink::new();
        let mut s = handle.clone();
        s.show(&cap("a", "", None, false)).unwrap();
        assert_eq!(handle.captions().len(), 1);
    }

    #[test]
    fn stdout_render() {
        let line = StdoutSink::render(&cap("hello", "wor", Some("hola"), true));
        assert_eq!(line, "[  1.50s] #1 hello [wor]  =>  hola  (final)");
    }
}
