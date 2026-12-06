import type { Capabilities, HistoryItem, PhotoGuardResult, ProcessResult } from "../types";

const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
const endpoint = (path: string) => API + path;

async function parseError(response: Response): Promise<string> {
  const text = await response.text();
  try {
    const parsed = JSON.parse(text) as { detail?: string | Array<{ loc?: Array<string | number>; msg?: string; type?: string }> };
    if (typeof parsed.detail === "string") return parsed.detail;
    if (Array.isArray(parsed.detail)) return parsed.detail.map(issue => {
      const field = issue.loc?.filter(part => part !== "body").join(".") || "request";
      return field + ": " + (issue.msg ?? issue.type ?? "Invalid value");
    }).join("; ");
    return text || "Request failed (" + response.status + ")";
  } catch { return text || "Request failed (" + response.status + ")"; }
}

export async function health(): Promise<boolean> {
  try { return (await fetch(endpoint("/health"))).ok; } catch { return false; }
}

export async function upload(file: File) {
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(endpoint("/api/v1/images/upload"), { method: "POST", body: form });
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<{ image_id: string; width: number; height: number; file_size: number }>;
}

export async function getHistory(): Promise<HistoryItem[]> {
  const response = await fetch(endpoint("/api/v1/images/history"));
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<HistoryItem[]>;
}

export function assetUrl(path: string, cacheBust?: number) {
  const url = path.startsWith("http") ? path : endpoint(path);
  if (!cacheBust) return url;
  return url + (url.includes("?") ? "&" : "?") + "t=" + cacheBust;
}

export async function protectImage(imageId: string, filename: string, budget: number, iterations: number, seed: number) {
  const response = await fetch(endpoint("/api/v1/protection/optimize"), {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_id: imageId, filename, budget, iterations, seed, eot_samples: 2 }),
  });
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<ProcessResult & {
    configured_models: string[];
    objective_before: number;
    objective_after: number;
    max_channel_delta: number;
  }>;
}

export async function getCapabilities(): Promise<Capabilities> {
  const response = await fetch(endpoint("/api/v1/capabilities"));
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<Capabilities>;
}

export async function photoGuardImage(
  imageId: string, filename: string, mode: "encoder" | "diffusion",
  budget: number, iterations: number, maxSide: number,
) {
  const response = await fetch(endpoint("/api/v1/protection/photoguard"), {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_id: imageId, filename, mode, budget, iterations, max_side: maxSide, target: "gray", seed: 42 }),
  });
  if (!response.ok) throw new Error(await parseError(response));
  return response.json() as Promise<PhotoGuardResult>;
}
