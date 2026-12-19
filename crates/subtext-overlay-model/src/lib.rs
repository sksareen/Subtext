//! Turns the [`Caption`] stream into what is on screen.
//!
//! Both overlay renderers (Tauri and native) draw the [`Frame`] this model
//! produces, so the rules live here once and are tested without a display.
//!
//! Rules:
//! - at most 2 lines of translation, optionally 1 line of original (dimmer);
//! - committed text is solid, draft text is drawn at [`DRAFT_ALPHA`];
//! - a new utterance pushes the previous one up; a previous utterance fades
//!   after [`PREVIOUS_FADE_AFTER`] without updates;
//! - word wrap uses a pluggable measure function;
//! - the layout never shrinks by more than one line between frames, and a
//!   shrink is held for [`SHRINK_HOLD`] to avoid jumpy reflow;
//! - everything hides after [`HIDE_AFTER`] without captions.

use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;
use subtext_core::Caption;

pub const MAX_TRANSLATION_LINES: usize = 2;
pub const DRAFT_ALPHA: f32 = 0.55;
pub const ORIGINAL_ALPHA: f32 = 0.7;
pub const PREVIOUS_FADE_AFTER: Duration = Duration::from_secs(4);
pub const FADE_DURATION: Duration = Duration::from_millis(500);
pub const SHRINK_HOLD: Duration = Duration::from_millis(300);
pub const HIDE_AFTER: Duration = Duration::from_secs(6);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Style {
    Committed,
    Draft,
    Original,
}

impl Style {
    /// Opacity multiplier a renderer applies on top of the line opacity.
    pub fn alpha(self) -> f32 {
        match self {
            Style::Committed => 1.0,
            Style::Draft => DRAFT_ALPHA,
            Style::Original => ORIGINAL_ALPHA,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Span {
    pub text: String,
    pub style: Style,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Line {
    pub spans: Vec<Span>,
    /// 0.0 to 1.0; used for fading whole lines.
    pub opacity: f32,
}

impl Line {
    pub fn text(&self) -> String {
        self.spans.iter().map(|s| s.text.as_str()).collect()
    }
    fn blank() -> Self {
        Line {
            spans: vec![],
            opacity: 1.0,
        }
    }
}

/// What to draw right now. Lines run top to bottom; an empty frame means hide.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub lines: Vec<Line>,
}

impl Frame {
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
}

/// Width of a string in whatever unit `max_width` uses (characters, pixels).
pub type MeasureFn = Arc<dyn Fn(&str) -> f32 + Send + Sync>;

#[derive(Clone)]
pub struct OverlayOptions {
    pub max_width: f32,
    pub measure: MeasureFn,
    pub show_original: bool,
}

impl Default for OverlayOptions {
    fn default() -> Self {
        Self {
            max_width: 48.0,
            measure: Arc::new(|s: &str| s.chars().count() as f32),
            show_original: false,
        }
    }
}

#[derive(Debug, Clone)]
struct Utterance {
    id: u64,
    caption: Caption,
    updated: Duration,
}

pub struct OverlayState {
    opts: OverlayOptions,
    /// Oldest first; at most two kept.
    utts: Vec<Utterance>,
    /// Translation line count currently on screen (after hysteresis).
    shown: usize,
    shrink_since: Option<Duration>,
}

impl OverlayState {
    pub fn new(opts: OverlayOptions) -> Self {
        Self {
            opts,
            utts: vec![],
            shown: 0,
            shrink_since: None,
        }
    }

    pub fn options(&self) -> &OverlayOptions {
        &self.opts
    }

    pub fn set_show_original(&mut self, on: bool) {
        self.opts.show_original = on;
    }

    pub fn set_max_width(&mut self, w: f32) {
        self.opts.max_width = w;
    }

    /// Feeds a caption received at (overlay clock) `now`.
    pub fn apply(&mut self, caption: &Caption, now: Duration) {
        // An update can land for the previous utterance too: a translation that finishes
        // after the next utterance has started still replaces its line in place.
        if let Some(u) = self.utts.iter_mut().find(|u| u.id == caption.utterance_id) {
            u.caption = caption.clone();
            u.updated = now;
            self.settle(now);
            return;
        }
        match self.utts.last() {
            Some(u) if u.id > caption.utterance_id => return,
            _ => {
                self.utts.push(Utterance {
                    id: caption.utterance_id,
                    caption: caption.clone(),
                    updated: now,
                });
                if self.utts.len() > 2 {
                    self.utts.remove(0);
                }
            }
        }
        self.settle(now);
    }

    /// The lines to draw at `now`.
    pub fn frame(&mut self, now: Duration) -> Frame {
        let last = self.utts.last().map(|u| u.updated);
        match last {
            Some(t) if now.saturating_sub(t) < HIDE_AFTER => {}
            _ => {
                self.shown = 0;
                self.shrink_since = None;
                return Frame::default();
            }
        }
        let mut lines = self.translation_lines(now);
        let target = lines.len();
        self.settle_to(target, now);
        while lines.len() < self.shown {
            lines.insert(0, Line::blank());
        }
        if self.opts.show_original {
            if let Some(l) = self.original_line(now) {
                lines.insert(0, l);
            }
        }
        if lines.iter().all(|l| l.spans.is_empty()) {
            return Frame::default();
        }
        Frame { lines }
    }

    fn settle(&mut self, now: Duration) {
        let target = self.translation_lines(now).len();
        self.settle_to(target, now);
    }

    fn settle_to(&mut self, target: usize, now: Duration) {
        if target >= self.shown {
            self.shown = target;
            self.shrink_since = None;
            return;
        }
        let since = *self.shrink_since.get_or_insert(now);
        if now.saturating_sub(since) >= SHRINK_HOLD {
            // Never shrink by more than one line per step.
            self.shown -= 1;
            self.shrink_since = if target < self.shown { Some(now) } else { None };
        }
    }

    fn current_opacity(&self, u: &Utterance, now: Duration, is_latest: bool) -> f32 {
        let age = now.saturating_sub(u.updated);
        if is_latest {
            fade(age, HIDE_AFTER - FADE_DURATION)
        } else {
            fade(age, PREVIOUS_FADE_AFTER)
        }
    }

    fn translation_lines(&self, now: Duration) -> Vec<Line> {
        let n = self.utts.len();
        let mut per_utt: Vec<Vec<Line>> = vec![];
        for (i, u) in self.utts.iter().enumerate() {
            let op = self.current_opacity(u, now, i + 1 == n);
            if op <= 0.0 {
                per_utt.push(vec![]);
                continue;
            }
            let mut ls = self.wrap_utterance(&u.caption);
            for l in &mut ls {
                l.opacity = op;
            }
            per_utt.push(ls);
        }
        let mut out: Vec<Line> = vec![];
        for ls in per_utt.into_iter().rev() {
            let room = MAX_TRANSLATION_LINES - out.len();
            if room == 0 {
                break;
            }
            let keep = ls.len().min(room);
            let tail: Vec<Line> = ls[ls.len() - keep..].to_vec();
            out.splice(0..0, tail);
        }
        out
    }

    fn wrap_utterance(&self, c: &Caption) -> Vec<Line> {
        let mut words: Vec<(String, Style)> = vec![];
        match &c.translation {
            Some(t) => words.extend(t.split_whitespace().map(|w| (w.to_string(), Style::Committed))),
            None => {
                words.extend(
                    c.original_committed
                        .split_whitespace()
                        .map(|w| (w.to_string(), Style::Committed)),
                );
                words.extend(
                    c.original_draft
                        .split_whitespace()
                        .map(|w| (w.to_string(), Style::Draft)),
                );
            }
        }
        wrap(&words, self.opts.max_width, &*self.opts.measure)
    }

    fn original_line(&self, now: Duration) -> Option<Line> {
        let u = self.utts.last()?;
        let op = self.current_opacity(u, now, true);
        let c = &u.caption;
        let words: Vec<(String, Style)> = c
            .original_committed
            .split_whitespace()
            .chain(c.original_draft.split_whitespace())
            .map(|w| (w.to_string(), Style::Original))
            .collect();
        let mut ls = wrap(&words, self.opts.max_width, &*self.opts.measure);
        let mut l = ls.pop()?;
        if !ls.is_empty() {
            // Only the last line fits; mark the cut.
            if let Some(first) = l.spans.first_mut() {
                first.text.insert(0, '…');
            }
        }
        l.opacity = op;
        Some(l)
    }
}

fn fade(age: Duration, start: Duration) -> f32 {
    if age <= start {
        return 1.0;
    }
    let t = (age - start).as_secs_f32() / FADE_DURATION.as_secs_f32();
    (1.0 - t).clamp(0.0, 1.0)
}

/// Greedy word wrap. Words wider than the line are split by character.
pub fn wrap(words: &[(String, Style)], max_width: f32, measure: &dyn Fn(&str) -> f32) -> Vec<Line> {
    let mut lines: Vec<Line> = vec![];
    let mut cur: Vec<Span> = vec![];
    let mut cur_text = String::new();

    let push_word = |cur: &mut Vec<Span>, text: &str, style: Style, sep: bool| {
        let t = if sep { format!(" {text}") } else { text.to_string() };
        match cur.last_mut() {
            Some(s) if s.style == style => s.text.push_str(&t),
            _ => cur.push(Span { text: t, style }),
        }
    };
    let flush = |lines: &mut Vec<Line>, cur: &mut Vec<Span>, cur_text: &mut String| {
        if !cur.is_empty() {
            lines.push(Line {
                spans: std::mem::take(cur),
                opacity: 1.0,
            });
            cur_text.clear();
        }
    };

    for (word, style) in words {
        let mut rest: &str = word;
        loop {
            let candidate = if cur_text.is_empty() {
                rest.to_string()
            } else {
                format!("{cur_text} {rest}")
            };
            if measure(&candidate) <= max_width {
                push_word(&mut cur, rest, *style, !cur_text.is_empty());
                cur_text = candidate;
                break;
            }
            if !cur_text.is_empty() {
                flush(&mut lines, &mut cur, &mut cur_text);
                continue;
            }
            // A single word too wide for an empty line: split it.
            let mut end = rest.char_indices().map(|(i, c)| i + c.len_utf8()).collect::<Vec<_>>();
            end.retain(|&e| measure(&rest[..e]) <= max_width);
            let cut = end
                .last()
                .copied()
                .unwrap_or_else(|| rest.chars().next().map_or(0, |c| c.len_utf8()));
            let (head, tail) = rest.split_at(cut);
            push_word(&mut cur, head, *style, false);
            cur_text = head.to_string();
            flush(&mut lines, &mut cur, &mut cur_text);
            if tail.is_empty() {
                break;
            }
            rest = tail;
        }
    }
    flush(&mut lines, &mut cur, &mut cur_text);
    lines
}

#[cfg(test)]
mod tests;
