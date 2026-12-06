import { useEffect, useState, type CSSProperties } from "react";
import { Check, Download, FileImage, History, Info, Moon, ShieldCheck, UploadCloud, X } from "lucide-react";
import { assetUrl, getCapabilities, getHistory, health, photoGuardImage, protectImage, upload } from "./services/api";
import type { Capabilities, HistoryItem, PhotoGuardResult, ProcessResult } from "./types";

type ProtectionMethod = "photoguard-encoder" | "photoguard-diffusion" | "facenet";
type Preset = "quick" | "standard" | "high";

const METHODS: Record<ProtectionMethod, { title: string; tag: string; plain: string; limits: string }> = {
  "photoguard-encoder": {
    title: "PhotoGuard · Encoder", tag: "Recommended · runs on a laptop",
    plain: "Adds small, hard-to-see noise to the whole photo. AI editors such as Stable Diffusion first translate a photo into an internal code; this noise corrupts that code, so edits are designed to come out distorted.",
    limits: "Based on the PhotoGuard research paper (MIT, 2023). Strength against a particular AI editor still has to be tested by trying real edits.",
  },
  "photoguard-diffusion": {
    title: "PhotoGuard · Diffusion", tag: "Stronger · needs a graphics card",
    plain: "Same idea, but the noise is optimised against the whole editing process, not just the first step. The paper reports this is stronger, but it needs a GPU with a lot of memory.",
    limits: "Disabled on computers without an NVIDIA GPU.",
  },
  facenet: {
    title: "Face privacy · FaceNet", tag: "Face recognition only",
    plain: "Changes only the largest face so face-recognition systems match it less well. It does not target AI image editors.",
    limits: "Needs the optional FaceNet packages and a clear, front-facing face.",
  },
};

const PRESETS: Record<Preset, { label: string; maxSide: number; iterations: number }> = {
  quick: { label: "Quick demo · under a minute", maxSide: 192, iterations: 30 },
  standard: { label: "Standard · a few minutes", maxSide: 256, iterations: 100 },
  high: { label: "High quality · GPU recommended", maxSide: 512, iterations: 200 },
};

function formatElapsed(seconds: number) {
  return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
}

function Metric({ label, value, note }: { label: string; value: string; note: string }) {
  return <div className="metric"><div><span>{label}</span><small>{note}</small></div><strong>{value}</strong></div>;
}

export default function App() {
  const [online, setOnline] = useState(false);
  const [file, setFile] = useState<File>();
  const [imageId, setImageId] = useState("");
  const [result, setResult] = useState<ProcessResult>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [method, setMethod] = useState<ProtectionMethod>("photoguard-encoder");
  const [preset, setPreset] = useState<Preset>("standard");
  const [budget, setBudget] = useState(12);
  const [caps, setCaps] = useState<Capabilities>();
  const [elapsed, setElapsed] = useState(0);
  const [extra, setExtra] = useState<{ kind: "photoguard" | "facenet"; before: number; after: number; work?: string }>();
  const [split, setSplit] = useState(50);
  const [tab, setTab] = useState<"protect" | "history">("protect");
  const [dark, setDark] = useState(false);
  const [historyItems, setHistoryItems] = useState<HistoryItem[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [runVersion, setRunVersion] = useState(0);

  useEffect(() => { health().then(setOnline); }, []);
  useEffect(() => { if (online) getCapabilities().then(setCaps).catch(() => undefined); }, [online]);
  useEffect(() => {
    if (!busy) return;
    setElapsed(0);
    const timer = window.setInterval(() => setElapsed(v => v + 1), 1000);
    return () => window.clearInterval(timer);
  }, [busy]);
  const diffusionBlocked = caps ? !caps.cuda_available : false;

  function pickMethod(next: ProtectionMethod) {
    if (next === "photoguard-diffusion" && diffusionBlocked) return;
    setMethod(next); setError("");
    setBudget(next === "facenet" ? 4 : 12);
  }
  useEffect(() => {
    if (tab !== "history" || !online) return;
    let active = true;
    setHistoryLoading(true);
    setHistoryError("");
    getHistory().then(items => { if (active) setHistoryItems(items); })
      .catch(e => { if (active) setHistoryError(e instanceof Error ? e.message : "Could not load history."); })
      .finally(() => { if (active) setHistoryLoading(false); });
    return () => { active = false; };
  }, [tab, online, runVersion]);

  async function choose(next: File) {
    setError(""); setResult(undefined); setImageId("");
    if (!["image/jpeg", "image/png", "image/webp"].includes(next.type)) {
      setFile(undefined); setError("Choose a JPG, PNG, or WebP image."); return;
    }
    if (next.size > 15 * 1024 * 1024) {
      setFile(undefined); setError("Image must be 15 MB or smaller."); return;
    }
    setFile(next);
    try {
      const uploaded = await upload(next);
      setImageId(uploaded.image_id);
    } catch (e) { setError(e instanceof Error ? e.message : "Image upload failed."); }
  }

  async function protect() {
    if (!imageId) { setError("Upload an image first."); return; }
    setBusy(true); setError("");
    try {
      const name = file?.name ?? "image";
      if (method === "facenet") {
        const output = await protectImage(imageId, name, budget, 12, 42);
        setExtra({ kind: "facenet", before: output.objective_before, after: output.objective_after });
        setResult(output);
      } else {
        const chosen = PRESETS[preset];
        const mode = method === "photoguard-diffusion" ? "diffusion" : "encoder";
        const iterations = mode === "diffusion" ? Math.min(chosen.iterations, 100) : chosen.iterations;
        const output: PhotoGuardResult = await photoGuardImage(imageId, name, mode, budget, iterations, chosen.maxSide);
        setExtra({ kind: "photoguard", before: output.loss_before, after: output.loss_after, work: output.working_width + " × " + output.working_height });
        setResult(output);
      }
      setRunVersion(v => v + 1);
    } catch (e) { setError(e instanceof Error ? e.message : "Protection failed."); }
    finally { setBusy(false); }
  }

  return <div className={dark ? "app dark" : "app"}>
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark">V</div><span>VISION</span></div>
      <div className="workspace-label">IMAGE PRIVACY TOOL</div>
      <nav>
        <button className={tab === "protect" ? "nav active" : "nav"} onClick={() => setTab("protect")}><ShieldCheck size={16} />Protect image</button>
        <button className={tab === "history" ? "nav active" : "nav"} onClick={() => setTab("history")}><History size={16} />History</button>
      </nav>
      <div className="sidebar-foot"><span className={online ? "status-dot" : "status-dot off"} />{online ? "Engine connected" : "Engine offline"}<button className="icon-btn" onClick={() => setDark(v => !v)} title="Toggle theme"><Moon size={15} /></button></div>
    </aside>
    <main>
      <header><div><span className="eyebrow">VISION / {tab === "protect" ? "IMAGE PROTECTION" : "EXPERIMENT HISTORY"}</span><h1>{tab === "protect" ? "Protect your image" : "Protection history"}</h1></div><div className="header-actions"><span className={online ? "connection" : "connection offline"}><span />{online ? "Backend online" : "Backend offline"}</span></div></header>
      {tab === "history" ? (
        historyLoading ? <div className="empty-panel"><p>Loading history…</p></div> :
        historyError ? <div className="empty-panel"><p>{historyError}</p></div> :
        historyItems.length ? <div className="history-panel"><table className="history-table"><thead><tr><th>Image</th><th>Method</th><th>Budget</th><th>PSNR</th><th>SSIM</th><th>ΔE 2000</th><th>Time</th></tr></thead><tbody>{historyItems.map(item => <tr key={item.id}><td>{item.filename}</td><td>{item.method}</td><td>{item.budget}</td><td>{item.metrics.psnr.toFixed(2)} dB</td><td>{item.metrics.ssim.toFixed(4)}</td><td>{item.metrics.delta_e_2000.toFixed(3)}</td><td>{item.duration_ms.toFixed(0)} ms</td></tr>)}</tbody></table></div> :
        <div className="empty-panel"><History size={24} /><h2>No protection runs yet</h2><p>Completed image-protection runs will appear here.</p></div>
      ) : (
        <div className="workspace">
          <section className="control-panel">
            <div className="section-head"><div><span className="section-index">01</span><h2>Choose an image</h2></div><span className="muted">JPG · PNG · WEBP / 15 MB MAX</span></div>
            <label className="dropzone" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); const dropped = e.dataTransfer.files[0]; if (dropped) void choose(dropped); }}>
              <input id="image-upload" name="image-upload" type="file" accept=".jpg,.jpeg,.png,.webp" onChange={e => { const selected = e.target.files?.[0]; if (selected) void choose(selected); }} />
              <UploadCloud size={25} /><strong>{file ? file.name : "Drop your photo here"}</strong><span>{file ? (file.size / 1024).toFixed(1) + " KB · " + file.type : "or browse from your computer"}</span><span className="browse">Browse image</span>
            </label>
            <div className="section-head controls-head"><div><span className="section-index">02</span><h2>Protection method</h2></div></div>
            <div className="method-list" role="radiogroup" aria-label="Protection method">
              {(Object.keys(METHODS) as ProtectionMethod[]).map(key => {
                const disabled = key === "photoguard-diffusion" && diffusionBlocked;
                return <button key={key} type="button" role="radio" aria-checked={method === key} disabled={disabled}
                  className={method === key ? "method-card active" : "method-card"} onClick={() => pickMethod(key)}>
                  <strong>{METHODS[key].title}</strong>
                  <small>{disabled ? "Unavailable: no NVIDIA GPU found on this computer" : METHODS[key].tag}</small>
                </button>;
              })}
            </div>
            <div className="protection-note"><Info size={16} /><span>{METHODS[method].plain}</span></div>
            {caps && method !== "facenet" && !caps.photoguard_configured && <div className="error"><X size={15} />PhotoGuard packages are not installed on the server (torch and diffusers). See docs/AI_PROTECTION.md.</div>}
            <div className="section-head controls-head"><div><span className="section-index">03</span><h2>Strength and quality</h2></div></div>
            <div className="form-grid single-control">
              <label>Maximum pixel change <output>{budget.toFixed(method === "facenet" ? 1 : 0)} / 255</output><input id="protection-budget" name="protection-budget" type="range" min={method === "facenet" ? 1 : 2} max={method === "facenet" ? 8 : 24} step={method === "facenet" ? 0.5 : 1} value={budget} onChange={e => setBudget(Number(e.target.value))} /><small>Higher is expected to protect more but makes the noise easier to see. Around 12 is a reasonable start for PhotoGuard.</small></label>
              {method !== "facenet" && <label>Quality and speed<select id="protection-preset" name="protection-preset" value={preset} onChange={e => setPreset(e.target.value as Preset)}>{(Object.keys(PRESETS) as Preset[]).map(key => <option key={key} value={key}>{PRESETS[key].label}</option>)}</select><small>Works on a {PRESETS[preset].maxSide} px copy of the photo with {method === "photoguard-diffusion" ? Math.min(PRESETS[preset].iterations, 100) : PRESETS[preset].iterations} optimisation steps, then applies the result at full size. Large photos get weaker protection.</small></label>}
            </div>
            <button className="run-btn" disabled={!online || !imageId || busy} onClick={() => void protect()}>{busy ? <><span className="spinner" /> Protecting image… {formatElapsed(elapsed)}</> : <><ShieldCheck size={16} /> Generate protected image</>}</button>
            {busy && method !== "facenet" && <p className="muted helper">This runs on your own computer and shows no progress bar. The first run also downloads the model (about 0.3 GB). Please keep this tab open.</p>}
            {!online && <p className="muted helper">Start the FastAPI backend to enable image protection.</p>}
            {error && <div className="error"><X size={15} />{error}</div>}
            <div className="scope-note">{METHODS[method].limits} Research prototype: no image change can guarantee protection against every AI editor, and resizing, JPEG compression or screenshots can weaken it.</div>
          </section>
          <section className="results">
            <div className="section-head"><div><span className="section-index">04</span><h2>Original vs protected</h2></div>{result && <a className="download" href={assetUrl(result.modified_url, runVersion)} download="vision-protected.png"><Download size={14} /> Download PNG</a>}</div>
            {result ? <>
              <div className="comparison" style={{ "--split": split + "%" } as CSSProperties}>
                <div className="compare-base" style={{ backgroundImage: "url(" + assetUrl(result.original_url, runVersion) + ")" }} />
                <div className="compare-modified" style={{ backgroundImage: "url(" + assetUrl(result.modified_url, runVersion) + ")", clipPath: "inset(0 " + (100 - split) + "% 0 0)" }} />
                <input id="comparison-slider" name="comparison-slider" aria-label="Drag to compare original and protected image" type="range" min="0" max="100" value={split} onChange={e => setSplit(Number(e.target.value))} />
                <div className="compare-label left">ORIGINAL</div><div className="compare-label right">PROTECTED</div>
              </div>
              <div className="image-meta"><span>{result.width} × {result.height}px</span><span>{(result.original_size / 1024).toFixed(1)} KB → {(result.modified_size / 1024).toFixed(1)} KB</span><span>{result.processing_time_ms.toFixed(0)} ms</span></div>
              {extra && <div className="result-explain">
                <div><span>{extra.kind === "photoguard" ? "AI-encoding distance to target" : "Face identity similarity"}</span><strong>{extra.before.toFixed(3)} → {extra.after.toFixed(3)}</strong></div>
                <p>{extra.kind === "photoguard"
                  ? "How far the photo's internal AI code is from a neutral grey target. Lower after protection means the attack moved the code, as intended. This is not proof that an editor will be blocked." + (extra.work ? " Optimised at " + extra.work + " px." : "")
                  : "Similarity between the original and protected face under the FaceNet models. Lower means the face is less recognisable to them."}</p>
              </div>}
              <div className="section-head metrics-head"><h2>Visual quality metrics</h2><span className="verified"><Check size={13} /> Computed locally</span></div>
              <div className="metrics">
                <Metric label="PSNR" value={result.metrics.psnr.toFixed(2) + " dB"} note="Signal fidelity" />
                <Metric label="SSIM" value={result.metrics.ssim.toFixed(4)} note="Structural similarity" />
                <Metric label="Mean ΔE 2000" value={result.metrics.delta_e_2000.toFixed(3)} note="Perceptual color difference" />
                <Metric label="Changed pixels" value={result.metrics.changed_pixel_percentage.toFixed(1) + "%"} note="Pixels with a change" />
                <Metric label="Max channel delta" value={String(result.metrics.maximum_pixel_difference)} note="Maximum RGB difference" />
                <Metric label="Mean RGB delta" value={result.metrics.mean_absolute_rgb_difference.toFixed(2)} note="Average channel difference" />
              </div>
            </> : <div className="result-placeholder"><FileImage size={30} /><p>Your protected image will appear here</p><small>Upload a photo, choose a method, then generate its protected version. Drag the comparison slider to inspect the result.</small></div>}
          </section>
        </div>
      )}
    </main>
  </div>;
}
