// Renders Frame JSON pushed by the Rust side over the "frame" event.
// Draft opacity is 0.55 and original opacity 0.7 (see subtext-overlay-model).
const ALPHA = { committed: 1, draft: 0.55, original: 0.7 };
const pill = document.getElementById("pill");

// While nothing is captioned yet, the window says what Subtext is doing (downloading, listening,
// no sound reaching it) instead of staying blank.
let hint = null;
let lastFrame = null;

function render(frame) {
  lastFrame = frame;
  const lines = (frame && frame.lines) || [];
  if (lines.length === 0) {
    if (hint) {
      const el = document.createElement("div");
      el.className = "line hint";
      el.textContent = hint;
      pill.hidden = false;
      pill.replaceChildren(el);
    } else {
      pill.hidden = true;
      pill.replaceChildren();
    }
    return;
  }
  pill.hidden = false;
  pill.replaceChildren(
    ...lines.map((line) => {
      const el = document.createElement("div");
      el.className = "line";
      el.style.opacity = line.opacity;
      for (const span of line.spans) {
        const s = document.createElement("span");
        s.className = span.style;
        s.style.opacity = ALPHA[span.style] ?? 1;
        s.textContent = span.text;
        el.appendChild(s);
      }
      return el;
    })
  );
}

const { listen } = window.__TAURI__.event;
listen("frame", (e) => render(e.payload));
listen("hint", (e) => {
  hint = e.payload || null;
  render(lastFrame);
});
listen("size", (e) => {
  document.body.className = "size-" + e.payload;
});
