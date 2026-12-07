// Định dạng từng dòng khi chữ đang xuất hiện; không dựng lại toàn bộ câu trả lời.
// Mọi nội dung đều được tạo bằng text node, không chèn HTML từ model.
export function createAnswerRenderer(container) {
  container.classList.add('formatted-answer');
  let line = '';
  let block = null;
  let kind = null;
  let list = null;

  function updateLine() {
    if (!line.trim()) return;
    const bullet = line.match(/^\s*([-*]|\d+[.)])\s+(.*)$/);
    const heading = line.match(/^#{1,4}\s+(.*)$/);
    const nextKind = bullet ? (/^\d/.test(bullet[1]) ? 'ol' : 'ul') : heading ? 'h3' : 'p';
    const text = bullet ? bullet[2] : heading ? heading[1] : line;

    if (!block || kind !== nextKind) {
      block?.remove();
      if (nextKind === 'ol' || nextKind === 'ul') {
        if (!list || list.tagName.toLowerCase() !== nextKind) {
          list = document.createElement(nextKind);
          container.append(list);
        }
        block = document.createElement('li');
        list.append(block);
      } else {
        block = document.createElement(nextKind);
        container.append(block);
      }
      kind = nextKind;
    }
    if (nextKind === 'ol') block.value = Number.parseInt(bullet[1], 10);
    renderInline(block, text);
  }

  return {
    append(text) {
      const lines = text.split('\n');
      for (let index = 0; index < lines.length; index++) {
        line += lines[index];
        updateLine();
        if (index < lines.length - 1) {
          if (kind !== 'ol' && kind !== 'ul') list = null;
          line = '';
          block = null;
          kind = null;
        }
      }
    },
  };
}

function renderInline(block, text) {
  const fragment = document.createDocumentFragment();
  // Cho phép phần chữ đậm còn đang nhận dở, tránh nhấp nháy dấu ** khi stream.
  const parts = text.split('**');
  for (let index = 0; index < parts.length; index++) {
    if (index % 2) {
      const strong = document.createElement('strong');
      strong.textContent = parts[index];
      fragment.append(strong);
    } else {
      fragment.append(document.createTextNode(parts[index]));
    }
  }
  block.replaceChildren(fragment);
}
