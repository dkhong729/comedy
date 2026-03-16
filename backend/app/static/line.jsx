const { useMemo, useState } = React;

function todayDate() {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

async function apiFetch(path, options = {}) {
  const res = await fetch(path, options);
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text || `HTTP ${res.status}` };
  }
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function MiniRadar({ score }) {
  const labels = ["F", "S", "I", "A", "L"];
  const values = [
    Number(score?.focus || 0),
    Number(score?.stability || 0),
    Number(score?.interaction || 0),
    Number(score?.activity || 0),
    Number(score?.learning || 0),
  ].map((v) => Math.max(0, Math.min(100, v)));

  const size = 260;
  const c = size / 2;
  const r = 90;

  const poly = values
    .map((v, i) => {
      const a = -Math.PI / 2 + (i * Math.PI * 2) / values.length;
      const x = c + Math.cos(a) * r * (v / 100);
      const y = c + Math.sin(a) * r * (v / 100);
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="line-radar">
      {[20, 40, 60, 80, 100].map((ring) => {
        const ringPoints = values
          .map((_, i) => {
            const a = -Math.PI / 2 + (i * Math.PI * 2) / values.length;
            const x = c + Math.cos(a) * r * (ring / 100);
            const y = c + Math.sin(a) * r * (ring / 100);
            return `${x},${y}`;
          })
          .join(" ");
        return <polygon key={ring} points={ringPoints} fill="none" stroke="#dbe4ff" strokeWidth="1" />;
      })}
      {labels.map((label, i) => {
        const a = -Math.PI / 2 + (i * Math.PI * 2) / labels.length;
        const x = c + Math.cos(a) * r;
        const y = c + Math.sin(a) * r;
        const lx = c + Math.cos(a) * (r + 14);
        const ly = c + Math.sin(a) * (r + 14);
        return (
          <g key={label}>
            <line x1={c} y1={c} x2={x} y2={y} stroke="#dbe4ff" strokeWidth="1" />
            <text x={lx} y={ly} fill="#5f6a83" fontSize="11" textAnchor="middle">
              {label}
            </text>
          </g>
        );
      })}
      <polygon points={poly} fill="rgba(95,156,255,0.30)" stroke="#5f9cff" strokeWidth="2" />
    </svg>
  );
}

function ParentApp() {
  const [form, setForm] = useState({ code: "", date: todayDate() });
  const [state, setState] = useState({
    title: "Please enter your child code",
    error: "",
    score: null,
    photos: [],
  });

  const scoreText = useMemo(() => {
    if (!state.score) return "";
    const s = state.score;
    return `Focus ${Number(s.focus || 0).toFixed(1)} / Stability ${Number(s.stability || 0).toFixed(
      1,
    )} / Interaction ${Number(s.interaction || 0).toFixed(1)} / Activity ${Number(s.activity || 0).toFixed(
      1,
    )} / Learning ${Number(s.learning || 0).toFixed(1)}`;
  }, [state.score]);

  async function onSubmit(e) {
    e.preventDefault();
    setState({ title: "Loading...", error: "", score: null, photos: [] });
    try {
      const code = form.code.trim().toUpperCase();
      const child = await apiFetch(`/api/children/by-code/${code}`);
      const [score, photos] = await Promise.all([
        apiFetch(`/api/children/${child.id}/scores?score_date=${form.date}`),
        apiFetch(`/api/children/${child.id}/photos?score_date=${form.date}`),
      ]);
      setState({
        title: `${child.code}`,
        error: "",
        score,
        photos: photos.filter((p) => p.image_url).slice(0, 60),
      });
    } catch (err) {
      setState({ title: "Not found", error: err.message, score: null, photos: [] });
    }
  }

  return (
    <div className="line-shell">
      <div className="line-card">
        <h1>Parent Lookup</h1>
        <p className="line-sub">Enter child code to view daily radar and photos.</p>

        <form onSubmit={onSubmit} className="line-form">
          <label className="field">
            Child code
            <input
              value={form.code}
              onChange={(e) => setForm((p) => ({ ...p, code: e.target.value }))}
              placeholder="C0001"
              required
            />
          </label>
          <label className="field">
            Date
            <input type="date" value={form.date} onChange={(e) => setForm((p) => ({ ...p, date: e.target.value }))} required />
          </label>
          <button className="btn btn-main" type="submit">
            Get Report
          </button>
        </form>

        <h2>{state.title}</h2>
        {state.error ? <div className="status-box status-error">{state.error}</div> : null}
        <MiniRadar score={state.score || {}} />
        {scoreText ? <div className="scores">{scoreText}</div> : null}

        {state.photos.length === 0 ? (
          <div className="empty">No photo data yet.</div>
        ) : (
          <div className="gallery line-gallery">
            {state.photos.map((p) => (
              <div className="photo-item" key={p.observation_id}>
                <img src={p.image_url} alt={`${state.title}-${p.timestamp_sec}`} />
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

const root = ReactDOM.createRoot(document.getElementById("line-root"));
root.render(<ParentApp />);

