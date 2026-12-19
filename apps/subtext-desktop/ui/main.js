// Renders Frame JSON pushed by the Rust side over the "frame" event.
// Draft opacity is 0.55 and original opacity 0.7 (see subtext-overlay-model).
const ALPHA = { committed: 1, draft: 0.55, original: 0.7 };
const pill = document.getElementById("pill");

function render(frame) {
  const lines = (frame && frame.lines) || [];
  if (lines.length === 0) {
    pill.hidden = true;
    pill.replaceChildren();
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
listen("size", (e) => {
  document.body.className = "size-" + e.payload;
});
