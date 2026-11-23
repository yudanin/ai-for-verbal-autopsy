"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

type Message = { role: "user" | "assistant"; content: string; note?: string };

const WELCOME: Message = {
  role: "assistant",
  content:
    "Hi! Attach a **verbal autopsy CSV** with 📎 (or drag it onto this page) and I'll explain what's in it: " +
    "its format (WHO 2012 / PHMRC), what each column means, causes of death, and data quality.\n\n" +
    "Then ask follow-up questions in plain English.",
};

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([WELCOME]);
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const endRef = useRef<HTMLDivElement>(null);
  // Only the conversation about the current file goes to the chat API.
  const chatStart = useRef(0);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  async function upload(file: File) {
    setBusy(true);
    setMessages((m) => [...m, { role: "user", content: `📎 ${file.name}` }]);
    try {
      const body = new FormData();
      body.append("file", file);
      const res = await fetch("/api/analyze", { method: "POST", body });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error ?? res.statusText);
      setDatasetId(data.datasetId);
      setFileName(file.name);
      setMessages((m) => {
        chatStart.current = m.length + 1;
        return [...m, { role: "assistant", content: data.summary }];
      });
    } catch (err) {
      setMessages((m) => [...m, { role: "assistant", content: `⚠️ Couldn't read that file: ${(err as Error).message}` }]);
    } finally {
      setBusy(false);
    }
  }

  async function send() {
    const text = input.trim();
    if (!text || busy) return;
    setInput("");
    if (!datasetId) {
      setMessages((m) => [
        ...m,
        { role: "user", content: text },
        { role: "assistant", content: "Please attach a CSV file first (📎 button or drag-and-drop)." },
      ]);
      return;
    }
    const next = [...messages, { role: "user" as const, content: text }];
    setMessages(next);
    setBusy(true);
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          datasetId,
          messages: next.slice(chatStart.current).map(({ role, content }) => ({ role, content })),
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error ?? res.statusText);
      setMessages((m) => [
        ...m,
        { role: "assistant", content: data.reply, note: data.source === "claude" ? "Claude" : "built-in rules" },
      ]);
    } catch (err) {
      setMessages((m) => [...m, { role: "assistant", content: `⚠️ ${(err as Error).message}` }]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main
      className={dragging ? "app dragging" : "app"}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const file = e.dataTransfer.files[0];
        if (file) upload(file);
      }}
    >
      <header>
        <h1>VA CSV Explainer</h1>
        <a href="/pipeline" className="back-link">Run pipelines →</a>
        <span className="file-chip">{fileName ? `📄 ${fileName}` : "No file loaded"}</span>
      </header>

      <section className="thread">
        {messages.map((m, i) => (
          <div key={i} className={`msg ${m.role}`}>
            <div className="bubble">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
              {m.note && <div className="note">answered by {m.note}</div>}
            </div>
          </div>
        ))}
        {busy && (
          <div className="msg assistant">
            <div className="bubble typing">Thinking…</div>
          </div>
        )}
        <div ref={endRef} />
      </section>

      <form
        className="prompt"
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
      >
        <button type="button" className="attach" title="Attach CSV" onClick={() => fileRef.current?.click()} disabled={busy}>
          📎
        </button>
        <input
          ref={fileRef}
          type="file"
          accept=".csv,text/csv"
          hidden
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) upload(file);
            e.target.value = "";
          }}
        />
        <input
          className="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder={datasetId ? "Ask about this file, e.g. what does gs_text34 mean?" : "Attach a CSV to begin…"}
          disabled={busy}
          autoFocus
        />
        <button type="submit" className="send" disabled={busy || !input.trim()}>
          Send
        </button>
      </form>
    </main>
  );
}
