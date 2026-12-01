import { useEffect, useState, type CSSProperties } from "react";
import { Check, Download, FileImage, History, Moon, ShieldCheck, UploadCloud, X } from "lucide-react";
import { assetUrl, getHistory, health, protectImage, upload } from "./services/api";
import type { HistoryItem, ProcessResult } from "./types";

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
  const [budget, setBudget] = useState(4);
  const [split, setSplit] = useState(50);
  const [tab, setTab] = useState<"protect" | "history">("protect");
  const [dark, setDark] = useState(false);
  const [historyItems, setHistoryItems] = useState<HistoryItem[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [runVersion, setRunVersion] = useState(0);

  useEffect(() => { health().then(setOnline); }, []);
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
      const output = await protectImage(imageId, file?.name ?? "image", budget, 12, 42);
      setResult(output); setRunVersion(v => v + 1);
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
            <div className="section-head controls-head"><div><span className="section-index">02</span><h2>Protection strength</h2></div></div>
            <div className="form-grid single-control"><label>Maximum pixel change <output>{budget.toFixed(1)} / 255</output><input id="protection-budget" name="protection-budget" type="range" min="1" max="8" step=".5" value={budget} onChange={e => setBudget(Number(e.target.value))} /><small>Higher values allow stronger perturbations but may increase visible changes.</small></label></div>
            <div className="protection-note"><ShieldCheck size={16} /><span>Local adversarial optimization against two FaceNet identity encoders. CPU processing; first run downloads model weights.</span></div>
            <button className="run-btn" disabled={!online || !imageId || busy} onClick={() => void protect()}>{busy ? <><span className="spinner" /> Protecting image…</> : <><ShieldCheck size={16} /> Generate protected image</>}</button>
            {!online && <p className="muted helper">Start the FastAPI backend to enable image protection.</p>}
            {error && <div className="error"><X size={15} />{error}</div>}
            <div className="scope-note">Research prototype: this method targets face-identity embeddings. It does not guarantee protection against every image editor, face swap, or deepfake system.</div>
          </section>
          <section className="results">
            <div className="section-head"><div><span className="section-index">03</span><h2>Original vs protected</h2></div>{result && <a className="download" href={assetUrl(result.modified_url, runVersion)} download="vision-protected.png"><Download size={14} /> Download PNG</a>}</div>
            {result ? <>
              <div className="comparison" style={{ "--split": split + "%" } as CSSProperties}>
                <div className="compare-base" style={{ backgroundImage: "url(" + assetUrl(result.original_url, runVersion) + ")" }} />
                <div className="compare-modified" style={{ backgroundImage: "url(" + assetUrl(result.modified_url, runVersion) + ")", clipPath: "inset(0 " + (100 - split) + "% 0 0)" }} />
                <input id="comparison-slider" name="comparison-slider" aria-label="Drag to compare original and protected image" type="range" min="0" max="100" value={split} onChange={e => setSplit(Number(e.target.value))} />
                <div className="compare-label left">ORIGINAL</div><div className="compare-label right">PROTECTED</div>
              </div>
              <div className="image-meta"><span>{result.width} × {result.height}px</span><span>{(result.original_size / 1024).toFixed(1)} KB → {(result.modified_size / 1024).toFixed(1)} KB</span><span>{result.processing_time_ms.toFixed(0)} ms</span></div>
              <div className="section-head metrics-head"><h2>Visual quality metrics</h2><span className="verified"><Check size={13} /> Computed locally</span></div>
              <div className="metrics">
                <Metric label="PSNR" value={result.metrics.psnr.toFixed(2) + " dB"} note="Signal fidelity" />
                <Metric label="SSIM" value={result.metrics.ssim.toFixed(4)} note="Structural similarity" />
                <Metric label="Mean ΔE 2000" value={result.metrics.delta_e_2000.toFixed(3)} note="Perceptual color difference" />
                <Metric label="Changed pixels" value={result.metrics.changed_pixel_percentage.toFixed(1) + "%"} note="Pixels with a change" />
                <Metric label="Max channel delta" value={String(result.metrics.maximum_pixel_difference)} note="Maximum RGB difference" />
                <Metric label="Mean RGB delta" value={result.metrics.mean_absolute_rgb_difference.toFixed(2)} note="Average channel difference" />
              </div>
            </> : <div className="result-placeholder"><FileImage size={30} /><p>Your protected image will appear here</p><small>Upload a face photo, then generate its protected version. Drag the comparison slider to inspect the result.</small></div>}
          </section>
        </div>
      )}
    </main>
  </div>;
}
