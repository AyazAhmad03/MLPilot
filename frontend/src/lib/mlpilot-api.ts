import type { RunEvent, RunResult } from "./mlpilot-types";
import { demoResult, demoTimeline } from "./mlpilot-demo";

export const API_URL: string =
  (import.meta.env["VITE_API_URL"] as string | undefined) ?? "http://localhost:8000";

export async function checkApi(): Promise<boolean> {
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 1500);
    const res = await fetch(`${API_URL}/api/health`, { signal: ctrl.signal });
    clearTimeout(t);
    return res.ok;
  } catch {
    return false;
  }
}

export async function uploadCsv(file: File): Promise<{ file_id: string; columns: string[] }> {
  const body = new FormData();
  body.append("file", file);
  const res = await fetch(`${API_URL}/api/upload`, { method: "POST", body });
  if (!res.ok) throw new Error(await errorDetail(res, "Upload failed"));
  return (await res.json()) as { file_id: string; columns: string[] };
}

/** Reads FastAPI's {"detail": ...} message so the user sees the real reason. */
async function errorDetail(res: Response, fallback: string): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown };
    return typeof body.detail === "string" ? body.detail : fallback;
  } catch {
    return fallback;
  }
}

interface RunInput {
  demo?: string;
  file_id?: string;
  target: string;
}

/** Streams pipeline events from FastAPI (NDJSON), or replays a sample run when offline. */
export async function runPipeline(
  input: RunInput,
  live: boolean,
  onEvent: (e: RunEvent) => void,
): Promise<RunResult> {
  if (!live) {
    for (const e of demoTimeline(input.demo ?? "iris")) {
      await new Promise((r) => setTimeout(r, 480));
      onEvent(e);
    }
    return demoResult(input.demo ?? "iris", input.target);
  }
  const res = await fetch(`${API_URL}/api/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  if (!res.ok || !res.body) throw new Error(await errorDetail(res, "The pipeline could not start"));
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  let result: RunResult | null = null;
  for (;;) {
    const { value, done } = await reader.read();
    buf += decoder.decode(value, { stream: !done });
    const lines = buf.split("\n");
    buf = lines.pop() ?? "";
    if (done && buf.trim()) lines.push(buf);
    for (const line of lines) {
      if (!line.trim()) continue;
      const msg = JSON.parse(line) as
        | { type: "event"; event: RunEvent }
        | { type: "result"; result: RunResult }
        | { type: "error"; message: string };
      if (msg.type === "event") onEvent(msg.event);
      else if (msg.type === "result") result = msg.result;
      else throw new Error(msg.message);
    }
    if (done) break;
  }
  if (!result)
    throw new Error("The pipeline stopped without a result. Check the API terminal for the Python error.");
  return result;
}
