use super::*;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

fn cap(id: u64, committed: &str, draft: &str, tr: Option<&str>) -> Caption {
    Caption {
        utterance_id: id,
        original_committed: committed.into(),
        original_draft: draft.into(),
        translation: tr.map(Into::into),
        is_final: false,
        stream_time: Duration::ZERO,
    }
}

fn opts(width: f32, original: bool) -> OverlayOptions {
    OverlayOptions {
        max_width: width,
        show_original: original,
        ..Default::default()
    }
}

fn texts(f: &Frame) -> Vec<String> {
    f.lines.iter().map(|l| l.text()).collect()
}

#[test]
fn empty_state_is_empty_frame() {
    let mut s = OverlayState::new(OverlayOptions::default());
    assert!(s.frame(ms(0)).is_empty());
}

#[test]
fn committed_solid_and_draft_dim() {
    let mut s = OverlayState::new(opts(80.0, false));
    s.apply(&cap(1, "hello there", "wor", None), ms(0));
    let f = s.frame(ms(10));
    assert_eq!(f.lines.len(), 1);
    let spans = &f.lines[0].spans;
    assert_eq!(
        spans[0],
        Span {
            text: "hello there".into(),
            style: Style::Committed
        }
    );
    assert_eq!(
        spans[1],
        Span {
            text: " wor".into(),
            style: Style::Draft
        }
    );
    assert_eq!(Style::Committed.alpha(), 1.0);
    assert_eq!(Style::Draft.alpha(), 0.55);
}

#[test]
fn translation_replaces_original_in_main_lines() {
    let mut s = OverlayState::new(opts(80.0, false));
    s.apply(&cap(1, "hello", "wor", Some("hola")), ms(0));
    assert_eq!(texts(&s.frame(ms(1))), vec!["hola"]);
}

#[test]
fn wraps_at_max_width() {
    let mut s = OverlayState::new(opts(11.0, false));
    s.apply(&cap(1, "aaaa bbbb cccc dddd", "", None), ms(0));
    assert_eq!(texts(&s.frame(ms(1))), vec!["aaaa bbbb", "cccc dddd"]);
}

#[test]
fn pluggable_measure_is_used() {
    let o = OverlayOptions {
        max_width: 100.0,
        measure: Arc::new(|s: &str| s.chars().count() as f32 * 10.0),
        show_original: false,
    };
    let mut s = OverlayState::new(o);
    s.apply(&cap(1, "aaaa bbbb cccc", "", None), ms(0));
    // 10 chars per line fits "aaaa bbbb" (9 chars = 90).
    assert_eq!(texts(&s.frame(ms(1))), vec!["aaaa bbbb", "cccc"]);
}

#[test]
fn long_word_is_split() {
    let w = vec![("abcdefghij".to_string(), Style::Committed)];
    let ls = wrap(&w, 4.0, &|s: &str| s.chars().count() as f32);
    let t: Vec<String> = ls.iter().map(|l| l.text()).collect();
    assert_eq!(t, vec!["abcd", "efgh", "ij"]);
}

#[test]
fn at_most_two_translation_lines_keeps_the_tail() {
    let mut s = OverlayState::new(opts(5.0, false));
    s.apply(&cap(1, "aaaa bbbb cccc dddd", "", None), ms(0));
    assert_eq!(texts(&s.frame(ms(1))), vec!["cccc", "dddd"]);
}

#[test]
fn new_utterance_pushes_previous_up() {
    let mut s = OverlayState::new(opts(80.0, false));
    s.apply(&cap(1, "first", "", None), ms(0));
    s.apply(&cap(2, "second", "", None), ms(1000));
    let f = s.frame(ms(1100));
    assert_eq!(texts(&f), vec!["first", "second"]);
    assert_eq!(f.lines[0].opacity, 1.0);
}

#[test]
fn previous_fades_after_four_seconds_of_inactivity() {
    let mut s = OverlayState::new(opts(80.0, false));
    s.apply(&cap(1, "first", "", None), ms(0));
    s.apply(&cap(2, "second", "", None), ms(1000));
    // 4.25 s after the first utterance's last update: half faded.
    let f = s.frame(ms(4250));
    assert_eq!(texts(&f)[0], "first");
    assert!((f.lines[0].opacity - 0.5).abs() < 0.01);
    s.apply(&cap(2, "second one", "", None), ms(4400));
    // Gone completely after 4.5 s.
    let f = s.frame(ms(4600));
    assert_eq!(f.lines.last().unwrap().text(), "second one");
    // The vanished line is held blank for 300 ms, then the layout settles.
    let f = s.frame(ms(5000));
    assert_eq!(texts(&f), vec!["second one"]);
}

#[test]
fn old_utterance_ids_are_ignored() {
    let mut s = OverlayState::new(opts(80.0, false));
    s.apply(&cap(2, "two", "", None), ms(0));
    s.apply(&cap(1, "one", "", None), ms(10));
    assert_eq!(texts(&s.frame(ms(20))), vec!["two"]);
}

#[test]
fn late_update_for_previous_utterance_lands_in_place() {
    let mut s = OverlayState::new(opts(80.0, false));
    s.apply(&cap(1, "", "one", None), ms(0));
    s.apply(&cap(2, "", "two", None), ms(10));
    s.apply(&cap(1, "one", "", Some("uno")), ms(20));
    assert_eq!(texts(&s.frame(ms(30))), vec!["uno", "two"]);
}

#[test]
fn hides_after_six_seconds_without_captions() {
    let mut s = OverlayState::new(opts(80.0, false));
    s.apply(&cap(1, "hi", "", None), ms(0));
    assert!(!s.frame(ms(5000)).is_empty());
    assert!(s.frame(ms(6000)).is_empty());
    // And comes back on a new caption.
    s.apply(&cap(2, "again", "", None), ms(7000));
    assert_eq!(texts(&s.frame(ms(7010))), vec!["again"]);
}

#[test]
fn latest_utterance_fades_before_hiding() {
    let mut s = OverlayState::new(opts(80.0, false));
    s.apply(&cap(1, "hi", "", None), ms(0));
    let f = s.frame(ms(5750));
    assert!((f.lines[0].opacity - 0.5).abs() < 0.01);
}

#[test]
fn shrinking_is_held_for_300ms() {
    let mut s = OverlayState::new(opts(5.0, false));
    s.apply(&cap(1, "aaaa bbbb", "", None), ms(0));
    assert_eq!(s.frame(ms(10)).lines.len(), 2);
    s.apply(&cap(1, "aaaa", "", None), ms(100));
    // Still two lines (one blank) for the hold period.
    let f = s.frame(ms(200));
    assert_eq!(f.lines.len(), 2);
    assert!(f.lines[0].spans.is_empty());
    assert_eq!(f.lines[1].text(), "aaaa");
    let f = s.frame(ms(450));
    assert_eq!(texts(&f), vec!["aaaa"]);
}

#[test]
fn growing_is_immediate_and_cancels_hold() {
    let mut s = OverlayState::new(opts(5.0, false));
    s.apply(&cap(1, "aaaa", "", None), ms(0));
    s.apply(&cap(1, "aaaa bbbb", "", None), ms(10));
    assert_eq!(s.frame(ms(11)).lines.len(), 2);
}

#[test]
fn never_shrinks_by_more_than_one_line_per_step() {
    let mut s = OverlayState::new(opts(80.0, true));
    s.shown = 2;
    // Pretend the layout was 2 lines and the new content is empty-ish: use
    // settle directly with a target of 0.
    s.settle_to(0, ms(0));
    assert_eq!(s.shown, 2);
    s.settle_to(0, ms(300));
    assert_eq!(s.shown, 1);
    s.settle_to(0, ms(400));
    assert_eq!(s.shown, 1);
    s.settle_to(0, ms(600));
    assert_eq!(s.shown, 0);
}

#[test]
fn original_line_optional_dim_and_on_top() {
    let mut s = OverlayState::new(opts(80.0, true));
    s.apply(&cap(1, "hello", "wor", Some("hola")), ms(0));
    let f = s.frame(ms(1));
    assert_eq!(texts(&f), vec!["hello wor", "hola"]);
    assert!(f.lines[0].spans.iter().all(|sp| sp.style == Style::Original));
    assert!(Style::Original.alpha() < 1.0);

    s.set_show_original(false);
    assert_eq!(texts(&s.frame(ms(2))), vec!["hola"]);
}

#[test]
fn original_is_a_single_line_truncated_at_the_front() {
    let mut s = OverlayState::new(opts(10.0, true));
    s.apply(&cap(1, "aaaa bbbb cccc dddd", "", Some("x")), ms(0));
    let f = s.frame(ms(1));
    assert_eq!(f.lines[0].text(), "…cccc dddd");
    assert_eq!(f.lines.len(), 2);
}

#[test]
fn frame_serializes_for_the_frontend() {
    let mut s = OverlayState::new(opts(80.0, false));
    s.apply(&cap(1, "hi", "x", None), ms(0));
    let json = serde_json_like(&s.frame(ms(1)));
    assert!(json.contains("\"draft\"") && json.contains("\"committed\""));
}

fn serde_json_like(f: &Frame) -> String {
    // serde_json is a dev-dependency only for this check.
    serde_json::to_string(f).unwrap()
}
