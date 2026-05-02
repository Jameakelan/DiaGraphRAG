import "./styles.css";

const apiBase = import.meta.env.VITE_API_BASE_URL || "";
let stream = null;
let isOpen = true;
let messages = [
  {
    role: "assistant",
    text: "Ask a question about the local DiaRAG data. The answer will stream into this chat as it is generated.",
  },
];

const app = document.querySelector("#app");

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function truncate(value, length = 160) {
  const text = String(value || "").replace(/\s+/g, " ").trim();
  return text.length > length ? `${text.slice(0, length)}...` : text;
}

function addMessage(message) {
  messages = [...messages, message];
  render();
}

function updateMessage(id, patch) {
  messages = messages.map((message) => (message.id === id ? { ...message, ...patch } : message));
  render();
}

function sourcesToText(sources) {
  if (!sources.length) return "";

  return sources
    .slice(0, 4)
    .map((source, index) => {
      const citation = source.metadata?.citation || source.metadata?.source || "local dataset";
      return `${index + 1}. ${citation} - ${truncate(source.content)}`;
    })
    .join("\n");
}

function closeStream() {
  if (stream) {
    stream.close();
    stream = null;
  }
}

function sendQuestion(question) {
  const trimmed = question.trim();
  if (!trimmed) return;

  closeStream();
  addMessage({ role: "user", text: trimmed });

  const assistantId = crypto.randomUUID();
  addMessage({
    id: assistantId,
    role: "assistant",
    text: "Searching...",
    streaming: true,
  });

  const params = new URLSearchParams({ q: trimmed, limit: "8", delay_ms: "35" });
  stream = new EventSource(`${apiBase}/api/chat/stream?${params.toString()}`);
  let answer = "";
  let sourceText = "";

  stream.addEventListener("start", () => {
    updateMessage(assistantId, {
      text: "Retrieving context...",
    });
  });

  stream.addEventListener("sources", (event) => {
    const data = JSON.parse(event.data);
    sourceText = sourcesToText(data.sources || []);
    updateMessage(assistantId, {
      text: "Streaming answer...",
      streaming: true,
    });
  });

  stream.addEventListener("rag_error", (event) => {
    const data = JSON.parse(event.data);
    updateMessage(assistantId, {
      text: `DiaRAG error: ${data.message || "Unknown error"}`,
      streaming: false,
      error: true,
    });
    closeStream();
  });

  stream.addEventListener("token", (event) => {
    const data = JSON.parse(event.data);
    answer += data.content || "";
    updateMessage(assistantId, {
      text: answer,
      streaming: true,
    });
  });

  stream.addEventListener("done", () => {
    if (!answer.trim()) {
      updateMessage(assistantId, {
        text: "ไม่ได้รับ token คำตอบจาก DiaRAG stream",
        streaming: false,
      });
    } else {
      updateMessage(assistantId, {
        text: [answer.trim(), sourceText ? `Sources\n${sourceText}` : ""]
          .filter(Boolean)
          .join("\n\n"),
        streaming: false,
      });
    }
    closeStream();
  });

  stream.onerror = () => {
    if (!stream) return;
    updateMessage(assistantId, {
      text: "The stream connection failed. Check that the FastAPI server is running.",
      streaming: false,
      error: true,
    });
    closeStream();
  };
}

function renderMessages() {
  return messages
    .map((message) => {
      const isUser = message.role === "user";
      const bubbleClass = isUser
        ? "ml-auto bg-slate-950 text-white"
        : message.error
          ? "mr-auto border border-red-200 bg-red-50 text-red-950"
          : "mr-auto border border-slate-200 bg-white text-slate-900";

      return `
        <div class="flex ${isUser ? "justify-end" : "justify-start"}">
          <div class="max-w-[88%] whitespace-pre-wrap rounded-lg px-4 py-3 text-sm leading-6 shadow-sm ${bubbleClass}">
            ${escapeHtml(message.text)}
            ${
              message.streaming
                ? '<span class="ml-1 inline-block h-2 w-2 animate-pulse rounded-full bg-emerald-500 align-middle"></span>'
                : ""
            }
          </div>
        </div>
      `;
    })
    .join("");
}

function renderChatModal() {
  if (!isOpen) return "";

  return `
    <section class="fixed inset-x-3 bottom-3 z-20 mx-auto flex h-[min(720px,calc(100vh-24px))] max-w-3xl flex-col overflow-hidden rounded-lg border border-slate-200 bg-slate-100 shadow-2xl sm:inset-x-auto sm:right-5 sm:w-[440px]">
      <header class="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3">
        <div>
          <h2 class="text-sm font-semibold text-slate-950">DiaRAG Chat</h2>
          <p class="text-xs text-slate-500">Streaming DiaRAG answers from the API</p>
        </div>
        <button id="close-chat" class="grid h-9 w-9 place-items-center rounded-md border border-slate-200 text-slate-600 hover:bg-slate-50" aria-label="Close chat">
          X
        </button>
      </header>

      <div id="message-list" class="scrollbar-thin flex-1 space-y-3 overflow-y-auto px-4 py-4">
        ${renderMessages()}
      </div>

      <form id="chat-form" class="border-t border-slate-200 bg-white p-3">
        <div class="flex gap-2">
          <input
            id="chat-input"
            class="min-w-0 flex-1 rounded-md border border-slate-300 bg-white px-3 py-2 text-sm outline-none ring-0 placeholder:text-slate-400 focus:border-slate-500"
            placeholder="Ask about diabetes, insulin, HbA1c..."
            autocomplete="off"
          />
          <button class="rounded-md bg-emerald-700 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-800" type="submit">
            Send
          </button>
        </div>
      </form>
    </section>
  `;
}

function render() {
  app.innerHTML = `
    <main class="min-h-screen px-5 py-8 sm:px-8">
      <section class="mx-auto max-w-5xl">
        <div class="mb-7 flex flex-col justify-between gap-4 border-b border-slate-200 pb-6 sm:flex-row sm:items-end">
          <div>
            <p class="text-sm font-medium text-emerald-700">DiaRAG UI</p>
            <h1 class="mt-2 text-3xl font-semibold tracking-normal text-slate-950 sm:text-4xl">Streaming chat for local RAG data</h1>
          </div>
          <button id="open-chat" class="w-fit rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-900 shadow-sm hover:bg-slate-50">
            Open chat
          </button>
        </div>

        <div class="grid gap-4 sm:grid-cols-3">
          <div class="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <p class="text-xs font-semibold uppercase tracking-wide text-slate-500">Transport</p>
            <p class="mt-2 text-lg font-semibold text-slate-950">Server-Sent Events</p>
          </div>
          <div class="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <p class="text-xs font-semibold uppercase tracking-wide text-slate-500">Endpoint</p>
            <p class="mt-2 break-all text-sm font-medium text-slate-950">/api/chat/stream</p>
          </div>
          <div class="rounded-lg border border-slate-200 bg-white p-4 shadow-sm">
            <p class="text-xs font-semibold uppercase tracking-wide text-slate-500">Status</p>
            <p class="mt-2 text-lg font-semibold text-slate-950">Ready</p>
          </div>
        </div>
      </section>
    </main>

    ${renderChatModal()}
  `;

  document.querySelector("#open-chat")?.addEventListener("click", () => {
    isOpen = true;
    render();
  });

  document.querySelector("#close-chat")?.addEventListener("click", () => {
    isOpen = false;
    render();
  });

  document.querySelector("#chat-form")?.addEventListener("submit", (event) => {
    event.preventDefault();
    const input = document.querySelector("#chat-input");
    sendQuestion(input.value);
    input.value = "";
  });

  const messageList = document.querySelector("#message-list");
  if (messageList) {
    messageList.scrollTop = messageList.scrollHeight;
  }
}

render();
