const { useEffect, useMemo, useState } = React;

function localDate() {
  const d = new Date();
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  const text = await res.text();
  let body = {};
  try {
    body = text ? JSON.parse(text) : {};
  } catch {
    body = { detail: text || `HTTP ${res.status}` };
  }
  if (!res.ok) {
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return body;
}

function Radar({ score }) {
  const labels = ["Focus", "Stability", "Interaction", "Activity", "Learning"];
  const values = [
    Number(score?.focus || 0),
    Number(score?.stability || 0),
    Number(score?.interaction || 0),
    Number(score?.activity || 0),
    Number(score?.learning || 0),
  ].map((v) => Math.max(0, Math.min(100, v)));

  const size = 340;
  const c = size / 2;
  const r = 120;
  const rings = [20, 40, 60, 80, 100];

  const ringPolys = rings.map((ring) =>
    labels
      .map((_, i) => {
        const a = -Math.PI / 2 + (i * Math.PI * 2) / labels.length;
        const x = c + Math.cos(a) * r * (ring / 100);
        const y = c + Math.sin(a) * r * (ring / 100);
        return `${x},${y}`;
      })
      .join(" "),
  );

  const valuePoly = values
    .map((value, i) => {
      const a = -Math.PI / 2 + (i * Math.PI * 2) / labels.length;
      const x = c + Math.cos(a) * r * (value / 100);
      const y = c + Math.sin(a) * r * (value / 100);
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <div className="radar-panel">
      <svg className="radar-svg" viewBox={`0 0 ${size} ${size}`} aria-label="radar chart">
        {ringPolys.map((points, i) => (
          <polygon key={i} points={points} fill="none" stroke="#dbe4ff" strokeWidth="1" />
        ))}
        {labels.map((label, i) => {
          const a = -Math.PI / 2 + (i * Math.PI * 2) / labels.length;
          const x = c + Math.cos(a) * r;
          const y = c + Math.sin(a) * r;
          const lx = c + Math.cos(a) * (r + 16);
          const ly = c + Math.sin(a) * (r + 16);
          return (
            <g key={label}>
              <line x1={c} y1={c} x2={x} y2={y} stroke="#dbe4ff" strokeWidth="1" />
              <text x={lx} y={ly} fill="#5f6a83" fontSize="12" textAnchor="middle">
                {label}
              </text>
            </g>
          );
        })}
        <polygon points={valuePoly} fill="rgba(95,156,255,0.28)" stroke="#5f9cff" strokeWidth="2" />
      </svg>
    </div>
  );
}

function App() {
  const today = localDate();
  const parentUrl = `${window.location.origin}/line`;
  const [ingestForm, setIngestForm] = useState({
    videoPath: "IMG_2883.MOV",
    captureDate: today,
    detectorBackend: "yolo",
    frameStride: 8,
  });
  const [queryForm, setQueryForm] = useState({
    childCode: "",
    queryDate: today,
  });

  const [children, setChildren] = useState([]);
  const [ingestState, setIngestState] = useState({
    status: "idle",
    message: "Ready. YOLO + ByteTrack is now default. Click Start Ingest.",
    startedAt: null,
    result: null,
  });
  const [queryState, setQueryState] = useState({
    title: "No child selected",
    score: null,
    photos: [],
    error: "",
  });

  useEffect(() => {
    refreshChildren();
  }, []);

  useEffect(() => {
    if (ingestState.status !== "running" || !ingestState.startedAt) return;
    const t = setInterval(() => {
      const sec = Math.floor((Date.now() - ingestState.startedAt) / 1000);
      setIngestState((prev) => ({
        ...prev,
        message: `Ingest running... ${sec}s elapsed.`,
      }));
    }, 1000);
    return () => clearInterval(t);
  }, [ingestState.status, ingestState.startedAt]);

  const scoreText = useMemo(() => {
    if (!queryState.score) return "No score data";
    const s = queryState.score;
    return `Focus ${Number(s.focus || 0).toFixed(1)} | Stability ${Number(s.stability || 0).toFixed(
      1,
    )} | Interaction ${Number(s.interaction || 0).toFixed(1)} | Activity ${Number(s.activity || 0).toFixed(
      1,
    )} | Learning ${Number(s.learning || 0).toFixed(1)}`;
  }, [queryState.score]);

  async function refreshChildren() {
    try {
      const rows = await api("/api/children");
      setChildren(rows);
    } catch (err) {
      setChildren([]);
      setIngestState((prev) => ({
        ...prev,
        status: "error",
        message: `Failed to load child list: ${err.message}`,
      }));
    }
  }

  async function submitIngest(e) {
    e.preventDefault();
    setIngestState({
      status: "running",
      message: "Ingest started...",
      startedAt: Date.now(),
      result: null,
    });
    try {
      const payload = {
        video_path: ingestForm.videoPath.trim(),
        capture_date: ingestForm.captureDate,
        detector_backend: ingestForm.detectorBackend,
        frame_stride: Number(ingestForm.frameStride),
      };
      const result = await api("/api/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      setIngestState({
        status: "done",
        message: "Ingest complete.",
        startedAt: null,
        result,
      });
      await refreshChildren();
    } catch (err) {
      setIngestState({
        status: "error",
        message: `Ingest failed: ${err.message}`,
        startedAt: null,
        result: null,
      });
    }
  }

  async function submitQuery(e) {
    e.preventDefault();
    setQueryState({
      title: "Loading...",
      score: null,
      photos: [],
      error: "",
    });
    try {
      const code = queryForm.childCode.trim().toUpperCase();
      const child = await api(`/api/children/by-code/${code}`);
      const [score, photos] = await Promise.all([
        api(`/api/children/${child.id}/scores?score_date=${queryForm.queryDate}`),
        api(`/api/children/${child.id}/photos?score_date=${queryForm.queryDate}`),
      ]);
      setQueryState({
        title: `${child.code} (DB ID ${child.id})`,
        score,
        photos,
        error: "",
      });
    } catch (err) {
      setQueryState({
        title: "Query failed",
        score: null,
        photos: [],
        error: err.message,
      });
    }
  }

  return (
    <div className="shell">
      <header className="hero">
        <h1>Kids Vision Studio</h1>
        <p>Cute dashboard for YOLO + ByteTrack ingest, child ID lookup, and daily radar scores.</p>
      </header>

      <section className="card line-bridge">
        <div>
          <h2>LINE Parent Entry</h2>
          <p className="sub">Share this QR code with parents. They scan, open the page, then input child code.</p>
          <a className="btn btn-ghost" href="/line" target="_blank" rel="noreferrer">
            Open Parent Page
          </a>
          <div className="line-link">{parentUrl}</div>
        </div>
        <img className="qr-image" src="/api/line/qr" alt="Parent page QR code" />
      </section>

      <div className="layout">
        <section className="card">
          <h2>Video Ingest</h2>
          <p className="sub">Default mode is YOLO + ByteTrack. If no response, check running timer below.</p>
          <form className="form-grid" onSubmit={submitIngest}>
            <label className="field">
              Video path
              <input
                value={ingestForm.videoPath}
                onChange={(e) => setIngestForm((p) => ({ ...p, videoPath: e.target.value }))}
                required
              />
            </label>
            <label className="field">
              Date
              <input
                type="date"
                value={ingestForm.captureDate}
                onChange={(e) => setIngestForm((p) => ({ ...p, captureDate: e.target.value }))}
                required
              />
            </label>
            <label className="field">
              Detector
              <select
                value={ingestForm.detectorBackend}
                onChange={(e) => setIngestForm((p) => ({ ...p, detectorBackend: e.target.value }))}
              >
                <option value="yolo">YOLO + ByteTrack</option>
                <option value="hog">OpenCV HOG fallback</option>
              </select>
            </label>
            <label className="field">
              Frame stride
              <input
                type="number"
                min="1"
                max="120"
                value={ingestForm.frameStride}
                onChange={(e) => setIngestForm((p) => ({ ...p, frameStride: e.target.value }))}
                required
              />
            </label>
            <button type="submit" className="btn btn-main" disabled={ingestState.status === "running"}>
              {ingestState.status === "running" ? "Ingesting..." : "Start Ingest"}
            </button>
          </form>

          <div
            className={
              ingestState.status === "error"
                ? "status-box status-error"
                : ingestState.status === "running"
                  ? "status-box status-running"
                  : "status-box"
            }
          >
            {ingestState.message}
            {ingestState.result ? `\n${JSON.stringify(ingestState.result, null, 2)}` : ""}
          </div>
        </section>

        <section className="card">
          <div className="head-row">
            <h2>Child Lookup</h2>
            <button type="button" className="btn btn-ghost" onClick={refreshChildren}>
              Refresh IDs
            </button>
          </div>
          <form className="form-grid" onSubmit={submitQuery}>
            <label className="field">
              Child code
              <input
                value={queryForm.childCode}
                onChange={(e) => setQueryForm((p) => ({ ...p, childCode: e.target.value }))}
                placeholder="C0001"
                required
              />
            </label>
            <label className="field">
              Date
              <input
                type="date"
                value={queryForm.queryDate}
                onChange={(e) => setQueryForm((p) => ({ ...p, queryDate: e.target.value }))}
                required
              />
            </label>
            <button type="submit" className="btn btn-main">
              Query
            </button>
          </form>

          <div className="chip-wrap">
            {children.length === 0 ? (
              <span className="chip">No child IDs yet</span>
            ) : (
              children.map((child) => (
                <span key={child.id} className="chip">
                  {child.code} (ID {child.id})
                </span>
              ))
            )}
          </div>

          <h3>{queryState.title}</h3>
          <Radar score={queryState.score || {}} />
          <div className="scores">{queryState.error || scoreText}</div>

          <h3>Photos</h3>
          {queryState.photos.length === 0 ? (
            <div className="empty">No photos yet for this child/date.</div>
          ) : (
            <div className="gallery">
              {queryState.photos
                .filter((p) => p.image_url)
                .slice(0, 200)
                .map((photo) => (
                  <div className="photo-item" key={photo.observation_id}>
                    <img src={photo.image_url} alt={`${queryForm.childCode} ${photo.timestamp_sec.toFixed(1)}s`} />
                  </div>
                ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

const root = ReactDOM.createRoot(document.getElementById("root"));
root.render(<App />);
