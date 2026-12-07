// Tách tốc độ nhận token khỏi tốc độ vẽ chữ: mỗi khung hình chỉ cập nhật một lần.
const CHARACTERS_PER_SECOND = 55;
const CATCH_UP_SECONDS = 0.9;
const FINISH_DURATION_MS = 650;

export function createStreamWriter(write) {
  const segmenter = new Intl.Segmenter("vi", { granularity: "grapheme" });
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let buffer = "";
  let frame = null;
  let lastTime = 0;
  let credit = 0;
  let endTime = null;
  let finished = null;
  let resolveFinished;

  function flush() {
    if (buffer) write(buffer);
    buffer = "";
  }

  function settle() {
    document.removeEventListener("visibilitychange", onVisibilityChange);
    resolveFinished?.();
  }

  function paint(now) {
    frame = null;
    const elapsed = Math.min(now - lastTime, 50);
    lastTime = now;
    const characters = Array.from(segmenter.segment(buffer), (part) => part.segment);
    // Theo kịp cụm dữ liệu lớn nhưng giữ nhịp đọc; tránh chạy ào phần đuôi sau done.
    const seconds = endTime === null ? CATCH_UP_SECONDS : Math.max((endTime - now) / 1000, 0.001);
    credit += elapsed / 1000 * Math.max(CHARACTERS_PER_SECOND, characters.length / seconds);
    const count = Math.min(characters.length, Math.floor(credit));
    if (count) {
      const text = characters.slice(0, count).join("");
      buffer = buffer.slice(text.length);
      credit -= count;
      write(text);
    }
    if (buffer) schedule();
    else if (finished) settle();
  }

  function schedule() {
    if (frame === null) frame = requestAnimationFrame(paint);
  }

  function onVisibilityChange() {
    // requestAnimationFrame dừng ở tab ẩn: hiển thị ngay để không giữ khóa UI.
    if (document.hidden) {
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
      flush();
      if (finished) settle();
    }
  }
  document.addEventListener("visibilitychange", onVisibilityChange);

  return {
    append(text) {
      if (finished) return;
      if (!buffer) { lastTime = performance.now(); credit = 0; }
      buffer += text;
      if (reducedMotion || document.hidden) flush();
      else if (buffer) schedule();
    },
    finish() {
      if (!finished) {
        finished = new Promise((resolve) => { resolveFinished = resolve; });
        endTime = performance.now() + FINISH_DURATION_MS;
        if (reducedMotion || document.hidden) flush();
        if (!buffer) settle();
        else schedule();
      }
      return finished;
    },
  };
}
