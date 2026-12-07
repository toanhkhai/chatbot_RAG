import { deleteSession, streamChat } from "./api.js";
import { createAnswerRenderer } from "./answer.js";
import { createStreamWriter } from "./stream-writer.js";

// Trạng thái chỉ tồn tại trong trang hiện tại; cuộc trò chuyện mới có phiên mới.
const form = document.querySelector("#chat-form");
const questionInput = document.querySelector("#question");
const sendButton = document.querySelector("#send-button");
const newChatButton = document.querySelector("#new-chat");
const conversation = document.querySelector("#conversation");
const messages = document.querySelector("#messages");
const welcome = document.querySelector("#welcome");
const status = document.querySelector("#status");
const suggestions = document.querySelectorAll("[data-question]");
let sessionId = null;
let pending = false;
let followResponse = true;

function cloneTemplate(id) {
  return document.querySelector(id).content.firstElementChild.cloneNode(true);
}

function updateComposer() {
  sendButton.disabled = pending || !questionInput.value.trim();
  questionInput.style.height = "auto";
  questionInput.style.height = `${Math.min(questionInput.scrollHeight, 140)}px`;
}

function setPending(value) {
  pending = value;
  questionInput.disabled = value;
  newChatButton.disabled = value;
  sendButton.textContent = value ? "Đang trả lời…" : "Gửi câu hỏi";
  document.querySelectorAll("[data-question], .copy-answer, .retry-answer").forEach((button) => {
    button.disabled = value;
  });
  form.setAttribute("aria-busy", String(value));
  updateComposer();
}

// Chỉ theo dõi câu trả lời khi người đọc vẫn ở gần cuối cuộc trò chuyện.
function scrollToLatest(force = false) {
  if (force) followResponse = true;
  if (followResponse) conversation.scrollTop = conversation.scrollHeight;
}
conversation.addEventListener("scroll", () => {
  followResponse = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight < 90;
});

function appendUserMessage(question) {
  const article = cloneTemplate("#user-template");
  article.querySelector(".message-content").textContent = question;
  messages.append(article);
}

function renderSources(article, sources) {
  if (!sources.length) return;
  const section = article.querySelector(".sources");
  const list = section.querySelector(".source-list");
  for (const source of sources) {
    const details = cloneTemplate("#source-template");
    details.querySelector(".source-file").textContent = source.file_name || "Tài liệu dinh dưỡng chạy thận";
    const pageText = source.page_number
      ? (/^\d+$/.test(source.page_number) ? `Trang ${source.page_number}` : source.page_number)
      : "";
    details.querySelector(".source-page").textContent = pageText;
    details.querySelector(".source-excerpt").textContent = source.excerpt || "Không có trích đoạn để hiển thị.";
    list.append(details);
  }
  section.hidden = false;
}

function enableCopy(article, answer) {
  const button = article.querySelector(".copy-answer");
  button.hidden = false;
  button.addEventListener("click", async () => {
    if (pending) return;
    button.disabled = true;
    try {
      await navigator.clipboard.writeText(answer);
      button.textContent = "Đã sao chép";
      status.textContent = "Đã sao chép câu trả lời.";
    } catch {
      status.textContent = "Chưa sao chép được. Bạn có thể chọn và sao chép phần văn bản.";
      button.textContent = "Chưa sao chép được";
    } finally {
      button.disabled = pending;
      setTimeout(() => { button.textContent = "Sao chép câu trả lời"; }, 2000);
    }
  });
}

function showError(article, question, message, hasPartialAnswer) {
  const box = article.querySelector(".message-error");
  box.querySelector("p").textContent = hasPartialAnswer
    ? `Câu trả lời phía trên chưa hoàn tất. ${message}` : message;
  box.hidden = false;
  const retry = article.querySelector(".retry-answer");
  retry.hidden = false;
  retry.addEventListener("click", () => {
    if (pending) return;
    questionInput.value = question;
    void submitQuestion();
  });
}

async function submitQuestion() {
  const question = questionInput.value.trim();
  if (pending || !question || question.length > 4000) return;
  welcome.hidden = true;
  messages.hidden = false;
  appendUserMessage(question);
  const reply = cloneTemplate("#assistant-template");
  const content = reply.querySelector(".message-content");
  const renderer = createAnswerRenderer(content);
  const writer = createStreamWriter((text) => {
    renderer.append(text);
    scrollToLatest();
  });
  messages.append(reply);
  questionInput.value = "";
  setPending(true);
  scrollToLatest(true);
  status.textContent = "Đã gửi câu hỏi. Trợ lý đang tra cứu tài liệu.";
  let answer = "";
  let sources = [];

  try {
    await streamChat({ question, session_id: sessionId }, (event) => {
      if (event.type === "session") {
        sessionId = event.session_id;
      } else if (event.type === "token") {
        if (!answer) {
          reply.dataset.state = "streaming";
          reply.querySelector(".waiting").hidden = true;
          reply.querySelector(".message-state").textContent = "Đang trả lời";
          status.textContent = "Trợ lý đang trả lời.";
        }
        answer += event.content;
        writer.append(event.content);
      } else if (event.type === "done") {
        sources = event.sources;
      }
    });
    await writer.finish();
    if (!answer.trim()) throw new Error("Trợ lý chưa trả về nội dung. Vui lòng thử lại câu hỏi.");
    renderSources(reply, sources);
    enableCopy(reply, answer);
    reply.dataset.state = "done";
    reply.querySelector(".message-state").textContent = "";
    status.textContent = "Trợ lý đã trả lời xong. Bạn có thể xem nguồn tham khảo hoặc hỏi tiếp.";
  } catch (error) {
    await writer.finish();
    const message = error instanceof TypeError
      ? "Không thể kết nối với trợ lý. Hãy kiểm tra kết nối và thử lại."
      : error.message || "Không thể hoàn tất câu trả lời. Vui lòng thử lại.";
    reply.dataset.state = "error";
    reply.querySelector(".message-state").textContent = "Chưa hoàn tất";
    showError(reply, question, message, Boolean(answer.trim()));
    questionInput.value = question;
    status.textContent = message;
  } finally {
    reply.querySelector(".waiting").hidden = true;
    reply.setAttribute("aria-busy", "false");
    setPending(false);
    scrollToLatest();
    questionInput.focus({ preventScroll: true });
  }
}

// Các thao tác nhập liệu; Enter gửi, Shift + Enter xuống dòng, giữ an toàn cho IME.
form.addEventListener("submit", (event) => {
  event.preventDefault();
  void submitQuestion();
});
questionInput.addEventListener("input", updateComposer);
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!sendButton.disabled) form.requestSubmit();
  }
});
suggestions.forEach((button) => {
  button.addEventListener("click", () => {
    if (pending) return;
    questionInput.value = button.dataset.question;
    updateComposer();
    questionInput.focus();
  });
});
newChatButton.addEventListener("click", () => {
  if (pending) return;
  void deleteSession(sessionId);
  sessionId = null;
  messages.replaceChildren();
  messages.hidden = true;
  welcome.hidden = false;
  questionInput.value = "";
  followResponse = true;
  conversation.scrollTop = 0;
  updateComposer();
  questionInput.focus();
  status.textContent = "Đã bắt đầu cuộc trò chuyện mới.";
});
updateComposer();
