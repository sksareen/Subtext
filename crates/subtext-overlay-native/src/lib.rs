//! Software renderer for [`Frame`]s: rasterises text with fontdue into a
//! premultiplied RGBA buffer. The window code in `main.rs` blits it.

use fontdue::{Font, FontSettings};
use std::sync::Arc;
use subtext_overlay_model::{Frame, Line, MeasureFn};

pub const BASE_PX: f32 = 28.0;
const ORIGINAL_SCALE: f32 = 0.65;
const LINE_HEIGHT: f32 = 1.3;
const PAD_X: f32 = 22.0;
const PAD_Y: f32 = 10.0;
const BOTTOM_MARGIN: u32 = 8;
const PILL_RGBA: [f32; 4] = [12.0, 12.0, 14.0, 0.72];

/// Font files tried in order; the first that loads wins.
const FONT_CANDIDATES: &[&str] = &[
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:\\Windows\\Fonts\\segoeuib.ttf",
];

pub fn load_system_font() -> Option<Font> {
    FONT_CANDIDATES.iter().find_map(|p| {
        let bytes = std::fs::read(p).ok()?;
        Font::from_bytes(bytes, FontSettings::default()).ok()
    })
}

/// A measure function for the view-model, in pixels at `px` size.
pub fn pixel_measure(font: Arc<Font>, px: f32) -> MeasureFn {
    Arc::new(move |s: &str| text_width(&font, s, px))
}

pub fn text_width(font: &Font, text: &str, px: f32) -> f32 {
    text.chars().map(|c| font.metrics(c, px).advance_width).sum()
}

/// Premultiplied RGBA8 image.
pub struct Canvas {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Canvas {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            rgba: vec![0; (width * height * 4) as usize],
        }
    }

    /// Source-over blend of a straight-alpha color onto the premultiplied buffer.
    fn blend(&mut self, x: i32, y: i32, rgb: [f32; 3], a: f32) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 || a <= 0.0 {
            return;
        }
        let i = ((y as u32 * self.width + x as u32) * 4) as usize;
        let inv = 1.0 - a;
        for (c, v) in rgb.iter().enumerate() {
            let d = self.rgba[i + c] as f32;
            self.rgba[i + c] = (v * a + d * inv).round().min(255.0) as u8;
        }
        let da = self.rgba[i + 3] as f32;
        self.rgba[i + 3] = (a * 255.0 + da * inv).round().min(255.0) as u8;
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_round_rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, r: i32, rgb: [f32; 3], a: f32) {
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                let dx = (x0 + r - x).max(x - (x0 + w - 1 - r)).max(0);
                let dy = (y0 + r - y).max(y - (y0 + h - 1 - r)).max(0);
                if dx * dx + dy * dy <= r * r {
                    self.blend(x, y, rgb, a);
                }
            }
        }
    }

    /// Draws text with its baseline at `baseline`, starting at `x`. Returns the end x.
    fn draw_text(&mut self, font: &Font, text: &str, px: f32, x: f32, baseline: f32, alpha: f32) -> f32 {
        let mut pen = x;
        for ch in text.chars() {
            let (m, bitmap) = font.rasterize(ch, px);
            let gx = (pen + m.xmin as f32).round() as i32;
            let gy = (baseline - m.height as f32 - m.ymin as f32).round() as i32;
            for row in 0..m.height {
                for col in 0..m.width {
                    let cov = bitmap[row * m.width + col] as f32 / 255.0;
                    if cov > 0.0 {
                        // Shadow first, then the glyph.
                        self.blend(gx + col as i32 + 1, gy + row as i32 + 1, [0.0; 3], cov * alpha * 0.8);
                        self.blend(gx + col as i32, gy + row as i32, [255.0; 3], cov * alpha);
                    }
                }
            }
            pen += m.advance_width;
        }
        pen
    }
}

fn line_scale(line: &Line) -> f32 {
    let original = !line.spans.is_empty()
        && line
            .spans
            .iter()
            .all(|s| s.style == subtext_overlay_model::Style::Original);
    if original {
        ORIGINAL_SCALE
    } else {
        1.0
    }
}

/// Draws `frame` into a new canvas: a translucent pill, bottom-centred, with
/// centred lines. An empty frame yields a fully transparent canvas.
pub fn render_frame(frame: &Frame, font: &Font, px: f32, width: u32, height: u32) -> Canvas {
    let mut canvas = Canvas::new(width, height);
    if frame.is_empty() {
        return canvas;
    }
    let heights: Vec<f32> = frame.lines.iter().map(|l| px * line_scale(l) * LINE_HEIGHT).collect();
    let widths: Vec<f32> = frame
        .lines
        .iter()
        .map(|l| text_width(font, &l.text(), px * line_scale(l)))
        .collect();
    let text_w = widths.iter().cloned().fold(0.0, f32::max);
    let pill_w = ((text_w + 2.0 * PAD_X).ceil() as i32).min(width as i32);
    let pill_h = ((heights.iter().sum::<f32>() + 2.0 * PAD_Y).ceil() as i32).min(height as i32);
    let pill_x = (width as i32 - pill_w) / 2;
    let pill_y = height as i32 - BOTTOM_MARGIN as i32 - pill_h;
    let max_opacity = frame.lines.iter().map(|l| l.opacity).fold(0.0, f32::max);
    canvas.fill_round_rect(
        pill_x,
        pill_y,
        pill_w,
        pill_h,
        16,
        [PILL_RGBA[0], PILL_RGBA[1], PILL_RGBA[2]],
        PILL_RGBA[3] * max_opacity,
    );

    let mut top = pill_y as f32 + PAD_Y;
    for (i, line) in frame.lines.iter().enumerate() {
        let lpx = px * line_scale(line);
        let baseline = top + lpx * 1.0;
        let mut x = (width as f32 - widths[i]) / 2.0;
        for span in &line.spans {
            x = canvas.draw_text(font, &span.text, lpx, x, baseline, line.opacity * span.style.alpha());
        }
        top += heights[i];
    }
    canvas
}

#[cfg(test)]
mod tests {
    use super::*;
    use subtext_overlay_model::{Span, Style};

    fn frame(lines: &[(&str, Style, f32)]) -> Frame {
        Frame {
            lines: lines
                .iter()
                .map(|(t, s, o)| Line {
                    spans: vec![Span {
                        text: (*t).into(),
                        style: *s,
                    }],
                    opacity: *o,
                })
                .collect(),
        }
    }

    fn font() -> Font {
        load_system_font().expect("no system font found; install DejaVu or Liberation fonts")
    }

    fn opaque_bounds(c: &Canvas) -> Option<(u32, u32, u32, u32)> {
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
        for y in 0..c.height {
            for x in 0..c.width {
                if c.rgba[((y * c.width + x) * 4 + 3) as usize] > 0 {
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                }
            }
        }
        (x0 != u32::MAX).then_some((x0, y0, x1, y1))
    }

    #[test]
    fn empty_frame_is_transparent() {
        let c = render_frame(&Frame::default(), &font(), BASE_PX, 800, 200);
        assert!(c.rgba.iter().all(|b| *b == 0));
    }

    #[test]
    fn frame_draws_bottom_centred_pill_with_bright_text() {
        let (w, h) = (800, 200);
        let c = render_frame(&frame(&[("Hola mundo", Style::Committed, 1.0)]), &font(), BASE_PX, w, h);
        let (x0, y0, x1, y1) = opaque_bounds(&c).expect("pixels drawn");
        // Bottom-centred.
        assert!(y0 > h / 2, "pill should sit in the lower half, got y0={y0}");
        assert!(y1 < h, "inside the canvas");
        let mid = (x0 + x1) / 2;
        assert!((mid as i32 - (w / 2) as i32).abs() <= 2, "centred, mid={mid}");
        // Some bright (text) pixels inside the pill.
        let bright = (y0..=y1)
            .flat_map(|y| (x0..=x1).map(move |x| (x, y)))
            .filter(|&(x, y)| c.rgba[((y * w + x) * 4) as usize] > 200)
            .count();
        assert!(bright > 50, "expected text pixels, got {bright}");
        // Pixels outside the pill stay transparent.
        assert_eq!(c.rgba[3], 0);
    }

    #[test]
    fn draft_is_dimmer_than_committed() {
        let f = font();
        let max_red = |style| {
            let c = render_frame(&frame(&[("MMMM", style, 1.0)]), &f, BASE_PX, 600, 200);
            c.rgba.chunks(4).map(|p| p[0]).max().unwrap()
        };
        assert!(max_red(Style::Draft) < max_red(Style::Committed));
    }

    #[test]
    fn two_lines_make_a_taller_pill() {
        let f = font();
        let one = render_frame(&frame(&[("Hello", Style::Committed, 1.0)]), &f, BASE_PX, 600, 300);
        let two = render_frame(
            &frame(&[("Hello", Style::Committed, 1.0), ("World", Style::Committed, 1.0)]),
            &f,
            BASE_PX,
            600,
            300,
        );
        let (_, a0, _, _) = opaque_bounds(&one).unwrap();
        let (_, b0, _, _) = opaque_bounds(&two).unwrap();
        assert!(b0 < a0);
    }

    #[test]
    fn pixel_measure_matches_text_width() {
        let f = Arc::new(font());
        let m = pixel_measure(f.clone(), 28.0);
        assert!(m("iiii") < m("MMMM"));
        assert!((m("abc") - text_width(&f, "abc", 28.0)).abs() < 1e-3);
    }
}
