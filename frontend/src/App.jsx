import { useState, useEffect, useMemo, useRef } from "react";
import {
  ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Cell, ReferenceLine,
  AreaChart, Area, ComposedChart, Bar,
} from "recharts";

// Run values are tiny per pitch, so everything on screen is per 100 pitches.
const per100 = (v) => v * 100;
// "sanchez" should find "Sánchez".
const plain = (text) => text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

// Chart labels: "T. Rogers", "C. Edwards Jr."
const shortName = (name) => {
  const [first, ...rest] = name.split(" ");
  return rest.length ? `${first[0]}. ${rest.join(" ")}` : name;
};

const chance = (p) => (p > 0.99 ? ">99%" : p < 0.01 ? "<1%" : `${Math.round(p * 100)}%`);
const signed = (v, digits = 2) => `${v > 0 ? "+" : ""}${v.toFixed(digits)}`;

// ─── GAUSSIAN PDF ──────────────────────────────────────────────────────────
function gaussianPDF(x, mu, sigma) {
  const coeff = 1 / (sigma * Math.sqrt(2 * Math.PI));
  const exp = -0.5 * ((x - mu) / sigma) ** 2;
  return coeff * Math.exp(exp);
}

function generatePosterior(mu, sigma, nPoints = 200) {
  const lo = mu - 4 * sigma;
  const hi = mu + 4 * sigma;
  const step = (hi - lo) / nPoints;
  const pts = [];
  for (let x = lo; x <= hi; x += step) {
    pts.push({
      x: parseFloat(per100(x).toFixed(3)),
      density: gaussianPDF(x, mu, sigma) / 100,
    });
  }
  return pts;
}

// ─── CUSTOM TOOLTIP COMPONENTS ─────────────────────────────────────────────
const tooltipStyle = {
  background: "rgba(15, 18, 25, 0.95)",
  border: "1px solid rgba(255,255,255,0.1)",
  borderRadius: 6,
  padding: "10px 14px",
  fontSize: 12,
  fontFamily: "'JetBrains Mono', monospace",
  color: "#c8ccd4",
};

const MovementTooltip = ({ active, payload }) => {
  if (!active || !payload?.[0]) return null;
  const d = payload[0].payload;
  return (
    <div style={tooltipStyle}>
      <div style={{ fontWeight: 700, color: "#fff", marginBottom: 4 }}>
        {d.name}
      </div>
      <div>
        Horz: <span style={{ color: "#60a5fa" }}>{d.pfx_x}"</span> &nbsp;
        Vert: <span style={{ color: "#60a5fa" }}>{d.pfx_z}"</span>
      </div>
      <div>
        Velo: <span style={{ color: "#f59e0b" }}>{d.velo} mph</span> &nbsp;
        Spin: <span style={{ color: "#f59e0b" }}>{d.spin != null ? `${d.spin} rpm` : "not tracked"}</span>
      </div>
      <div>
        Usage: <span style={{ color: "#a78bfa" }}>{(d.usage * 100).toFixed(0)}%</span>
        &nbsp; Runs/100: <span style={{ color: d.rawDRE < 0 ? "#34d399" : "#f87171" }}>
          {signed(per100(d.rawDRE), 1)}
        </span>
      </div>
    </div>
  );
};

const PosteriorTooltip = ({ active, payload }) => {
  if (!active || !payload?.[0]) return null;
  return (
    <div style={tooltipStyle}>
      <div>
        Runs/100: <span style={{ color: "#60a5fa" }}>{signed(payload[0].payload.x)}</span>
      </div>
      <div>
        density: <span style={{ color: "#a78bfa" }}>{payload[0].value.toFixed(2)}</span>
      </div>
    </div>
  );
};

// ─── LOADING STATE ─────────────────────────────────────────────────────────
function LoadingScreen() {
  return (
    <div style={{
      minHeight: "100vh", background: "#0a0c10", display: "flex",
      alignItems: "center", justifyContent: "center", flexDirection: "column",
      fontFamily: "'JetBrains Mono', monospace", color: "#c8ccd4",
    }}>
      <div style={{ fontSize: 10, letterSpacing: 4, color: "#60a5fa", marginBottom: 12 }}>
        STATCAST 2025
      </div>
      <div style={{ fontSize: 18, fontWeight: 700, color: "#fff" }}>Loading posterior data...</div>
      <div style={{ fontSize: 11, color: "rgba(255,255,255,0.6)", marginTop: 8 }}>
        Fetching hierarchical model results
      </div>
    </div>
  );
}

function ErrorScreen({ error }) {
  return (
    <div style={{
      minHeight: "100vh", background: "#0a0c10", display: "flex",
      alignItems: "center", justifyContent: "center", flexDirection: "column",
      fontFamily: "'JetBrains Mono', monospace", color: "#c8ccd4", padding: 40,
    }}>
      <div style={{ fontSize: 18, fontWeight: 700, color: "#f87171", marginBottom: 12 }}>
        Failed to load model data
      </div>
      <div style={{ fontSize: 12, color: "rgba(255,255,255,0.5)", maxWidth: 500, textAlign: "center" }}>
        {error}
      </div>
      <div style={{ fontSize: 11, color: "rgba(255,255,255,0.6)", marginTop: 16 }}>
        Run: python -m src.export_posteriors to generate the data file.
      </div>
    </div>
  );
}

// ─── MAIN APP ──────────────────────────────────────────────────────────────
export default function App() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [selectedPitcher, setSelectedPitcher] = useState(null);
  const [activeTab, setActiveTab] = useState("movement");
  const [searchQuery, setSearchQuery] = useState("");
  const [searchOpen, setSearchOpen] = useState(false);
  const [highlight, setHighlight] = useState(0);
  const searchRef = useRef(null);

  // Load JSON data
  useEffect(() => {
    fetch(import.meta.env.BASE_URL + "data/posteriors.json")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}: ${res.statusText}`);
        return res.json();
      })
      .then((json) => {
        setData(json);
        // Default to first pitcher
        const names = Object.keys(json.pitchers);
        if (names.length > 0) setSelectedPitcher(names[0]);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message);
        setLoading(false);
      });
  }, []);

  // Derived data
  const pitcher = data?.pitchers?.[selectedPitcher];
  const pitcherNames = data ? Object.keys(data.pitchers) : [];

  const movementData = useMemo(() => {
    if (!pitcher) return [];
    return Object.entries(pitcher.pitches).map(([type, p]) => ({
      type, ...p,
    }));
  }, [pitcher]);

  const posteriorData = useMemo(() => {
    if (!pitcher) return [];
    return generatePosterior(pitcher.posteriorMean, pitcher.posteriorSD);
  }, [pitcher]);

  const shrinkageData = useMemo(() => {
    if (!data || !pitcher) return [];
    const team = pitcher.team;
    return Object.entries(data.pitchers)
      .filter(([name, p]) => p.team === team && (!p.positionPlayer || name === selectedPitcher))
      .map(([name, p]) => ({
        name: shortName(name),
        fullName: name,
        raw: parseFloat(per100(p.rawMeanDRE).toFixed(3)),
        posterior: parseFloat(per100(p.posteriorMean).toFixed(3)),
        ci90lo: parseFloat(per100(p.ci90[0]).toFixed(3)),
        ci90hi: parseFloat(per100(p.ci90[1]).toFixed(3)),
        nPitches: p.nPitches,
        selected: name === selectedPitcher,
      }))
      .sort((a, b) => a.posterior - b.posterior);
  }, [data, pitcher, selectedPitcher]);

  const leaders = useMemo(() => {
    if (!data) return [];
    return Object.values(data.pitchers)
      .filter((p) => !p.positionPlayer)
      .sort((a, b) => a.posteriorMean - b.posteriorMean);
  }, [data]);

  // Keep the arrow-key choice in view.
  useEffect(() => {
    document.getElementById(`result-${highlight}`)?.scrollIntoView({ block: "nearest" });
  }, [highlight]);

  const filteredPitchers = useMemo(() => {
    if (!data) return [];
    const q = plain(searchQuery.trim());
    if (!q) return [];
    return pitcherNames
      .filter((name) => plain(name).includes(q))
      .slice(0, 25);
  }, [data, pitcherNames, searchQuery]);

  if (loading) return <LoadingScreen />;
  if (error) return <ErrorScreen error={error} />;
  if (!pitcher) return <ErrorScreen error="No pitcher data available" />;

  const ci90 = pitcher.ci90.map((v) => signed(per100(v)));
  const leagueMean = per100(data.league.mean);
  const estimate = per100(pitcher.posteriorMean);

  const tabs = [
    { key: "movement", label: "ARSENAL" },
    { key: "posterior", label: "POSTERIOR" },
    { key: "shrinkage", label: "SHRINKAGE" },
    { key: "leaders", label: "LEADERBOARD" },
  ];

  return (
    <div style={{
      minHeight: "100vh", background: "#0a0c10",
      fontFamily: "'JetBrains Mono', 'SF Mono', 'Fira Code', monospace",
      color: "#c8ccd4", padding: 0,
    }}>
      {/* Header */}
      <div style={{
        background: "linear-gradient(135deg, #005a9c 0%, #002d62 50%, #0a0c10 100%)",
        padding: "28px 32px 20px",
        borderBottom: "2px solid #ef4444",
      }}>
        <div style={{
          display: "flex", justifyContent: "space-between",
          alignItems: "flex-start", flexWrap: "wrap", gap: 16,
        }}>
          <div>
            <div style={{
              fontSize: 10, letterSpacing: 4, color: "#60a5fa",
              marginBottom: 4, fontWeight: 600,
            }}>
              STATCAST 2025
            </div>
            <h1 style={{
              margin: 0, fontSize: 26, fontWeight: 800,
              letterSpacing: -0.5, color: "#fff", lineHeight: 1.1,
            }}>
              Bayesian Pitch Model Explorer
            </h1>
            <div style={{ fontSize: 11, color: "rgba(255,255,255,0.5)", marginTop: 6 }}>
              Hierarchical model | {data._meta.season} |{" "}
              {data._meta.totalPitches.toLocaleString()} pitches |{" "}
              Partial pooling on run value per pitch
            </div>
          </div>
          <div style={{
            background: "rgba(0,0,0,0.3)", borderRadius: 8, padding: "10px 14px",
            border: "1px solid rgba(255,255,255,0.08)", minWidth: 240, position: "relative",
          }}>
            <div style={{ fontSize: 10, letterSpacing: 2, color: "#60a5fa", marginBottom: 6 }}>
              SEARCH PITCHER
            </div>
            <input
              ref={searchRef}
              type="text"
              value={searchOpen ? searchQuery : selectedPitcher || ""}
              placeholder="Type a name..."
              aria-label="Search for a pitcher"
              onFocus={() => { setSearchOpen(true); setSearchQuery(""); }}
              onBlur={() => setTimeout(() => setSearchOpen(false), 200)}
              onChange={(e) => { setSearchQuery(e.target.value); setHighlight(0); }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && filteredPitchers.length > 0) {
                  setSelectedPitcher(filteredPitchers[highlight]);
                  setSearchQuery("");
                  searchRef.current?.blur();
                }
                if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                  e.preventDefault();
                  const step = e.key === "ArrowDown" ? 1 : -1;
                  setHighlight((h) => Math.min(Math.max(h + step, 0), filteredPitchers.length - 1));
                }
                if (e.key === "Escape") {
                  setSearchQuery("");
                  searchRef.current?.blur();
                }
              }}
              style={{
                width: "100%", background: "rgba(255,255,255,0.06)", color: "#fff",
                border: `1px solid ${searchOpen ? "#60a5fa" : "rgba(255,255,255,0.15)"}`,
                borderRadius: searchOpen && searchQuery.trim().length > 0 && filteredPitchers.length > 0 ? "4px 4px 0 0" : 4,
                padding: "6px 8px", fontSize: 13, fontFamily: "inherit",
                outline: "none", transition: "border-color 0.15s",
              }}
            />
            {searchOpen && searchQuery.trim().length > 0 && (
              <div style={{
                position: "absolute", top: "100%", left: 0, right: 0, zIndex: 50,
                background: "#1a1d27", border: "1px solid rgba(255,255,255,0.15)",
                borderTop: "none", borderRadius: "0 0 6px 6px",
                maxHeight: 280, overflowY: "auto",
              }}>
                {filteredPitchers.length === 0 ? (
                  <div style={{
                    padding: "10px 12px", fontSize: 11, color: "rgba(255,255,255,0.6)",
                    textAlign: "center",
                  }}>
                    No pitchers found
                  </div>
                ) : (
                  filteredPitchers.map((name, i) => (
                    <div
                      key={name}
                      id={`result-${i}`}
                      onMouseDown={(e) => {
                        e.preventDefault();
                        setSelectedPitcher(name);
                        setSearchQuery("");
                        setSearchOpen(false);
                      }}
                      style={{
                        padding: "7px 12px", fontSize: 12, cursor: "pointer",
                        color: i === highlight ? "#60a5fa" : "#c8ccd4",
                        background: i === highlight ? "rgba(96,165,250,0.08)" : "transparent",
                        borderLeft: i === highlight ? "2px solid #60a5fa" : "2px solid transparent",
                        transition: "background 0.1s",
                      }}
                      onMouseEnter={() => setHighlight(i)}
                    >
                      <span>{name}</span>
                      <span style={{
                        float: "right", fontSize: 10, color: "rgba(255,255,255,0.6)",
                      }}>
                        <span style={{ color: "rgba(255,255,255,0.6)", marginRight: 8 }}>
                          {data.pitchers[name].team}
                        </span>
                        {data.pitchers[name].nPitches.toLocaleString()}
                      </span>
                    </div>
                  ))
                )}
              </div>
            )}
          </div>
        </div>

        {/* Stat chips */}
        <div style={{ display: "flex", gap: 12, marginTop: 16, flexWrap: "wrap" }}>
          {[
            { label: "TEAM", value: pitcher.team || "—" },
            { label: "ERA", value: pitcher.era != null ? pitcher.era.toFixed(2) : "—" },
            { label: "IP", value: pitcher.inningsPitched != null ? pitcher.inningsPitched.toFixed(1) : "—" },
            { label: "PITCHES", value: pitcher.nPitches.toLocaleString() },
            {
              label: "RUNS PER 100 PITCHES",
              value: signed(estimate),
              color: pitcher.posteriorMean < 0 ? "#34d399" : "#f87171",
            },
            { label: "90% INTERVAL", value: `[${ci90[0]}, ${ci90[1]}]` },
            {
              label: "CHANCE BETTER THAN AVERAGE",
              value: chance(pitcher.probBetter),
            },
          ].map((s) => (
            <div key={s.label} style={{
              background: "rgba(0,0,0,0.25)", borderRadius: 6, padding: "6px 12px",
              border: "1px solid rgba(255,255,255,0.06)",
            }}>
              <div style={{ fontSize: 10, letterSpacing: 2, color: "rgba(255,255,255,0.6)" }}>
                {s.label}
              </div>
              <div style={{
                fontSize: 15, fontWeight: 700,
                color: s.color || "#fff", marginTop: 1,
              }}>
                {s.value}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Tab bar */}
      <div role="tablist" style={{
        display: "flex", gap: 0, background: "#0d0f14",
        borderBottom: "1px solid rgba(255,255,255,0.06)",
      }}>
        {tabs.map((t) => (
          <button
            key={t.key}
            role="tab"
            aria-selected={activeTab === t.key}
            onClick={() => setActiveTab(t.key)}
            style={{
              padding: "12px 20px", fontSize: 10, letterSpacing: 2.5, fontWeight: 700,
              background: activeTab === t.key ? "rgba(96, 165, 250, 0.08)" : "transparent",
              color: activeTab === t.key ? "#60a5fa" : "rgba(255,255,255,0.6)",
              border: "none",
              borderBottom: activeTab === t.key
                ? "2px solid #60a5fa"
                : "2px solid transparent",
              cursor: "pointer", fontFamily: "inherit", transition: "all 0.15s",
            }}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Content */}
      <div style={{ padding: "24px 28px" }}>

        {/* ── MOVEMENT TAB ──────────────────────────────────── */}
        {activeTab === "movement" && (
          <div>
            <div style={{ marginBottom: 16 }}>
              <h2 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: "#fff" }}>
                Pitch Movement Profile
              </h2>
              <p style={{ margin: "4px 0 0", fontSize: 11, color: "rgba(255,255,255,0.6)" }}>
                Average movement in inches, catcher's view. Negative horizontal is toward
                third base: arm side for a righty, glove side for a lefty.
              </p>
            </div>
            <div style={{ display: "flex", gap: 24, flexWrap: "wrap" }}>
              <div style={{ flex: "1 1 420px", minWidth: 320 }}>
                <ResponsiveContainer width="100%" height={360}>
                  <ScatterChart margin={{ top: 10, right: 20, bottom: 20, left: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis
                      dataKey="pfx_x" type="number" name="Horz Movement"
                      domain={[-25, 25]} tick={{ fill: "#999", fontSize: 10 }}
                      label={{ value: "Horizontal Movement (in)", position: "bottom", offset: 5, fill: "#999", fontSize: 10 }}
                    />
                    <YAxis
                      dataKey="pfx_z" type="number" name="Vert Movement"
                      domain={[-25, 25]} tick={{ fill: "#999", fontSize: 10 }}
                      label={{ value: "Induced Vert. Break (in)", angle: -90, position: "insideLeft", offset: 5, fill: "#999", fontSize: 10 }}
                    />
                    <ReferenceLine x={0} stroke="rgba(255,255,255,0.1)" />
                    <ReferenceLine y={0} stroke="rgba(255,255,255,0.1)" />
                    <Tooltip content={<MovementTooltip />} />
                    <Scatter data={movementData} shape="circle">
                      {movementData.map((d, i) => (
                        <Cell key={i} fill={d.color} r={Math.max(8, d.usage * 40)} opacity={0.85} />
                      ))}
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
              <div style={{ flex: "0 0 220px" }}>
                <div style={{
                  fontSize: 10, letterSpacing: 2, color: "#60a5fa",
                  marginBottom: 10, fontWeight: 600,
                }}>
                  ARSENAL BREAKDOWN
                </div>
                {movementData.map((d) => (
                  <div key={d.type} style={{
                    display: "flex", alignItems: "center", gap: 10, padding: "8px 0",
                    borderBottom: "1px solid rgba(255,255,255,0.04)",
                  }}>
                    <div style={{
                      width: 10, height: 10, borderRadius: "50%",
                      background: d.color, flexShrink: 0,
                    }} />
                    <div style={{ flex: 1 }}>
                      <div style={{ fontSize: 11, fontWeight: 600, color: "#fff" }}>{d.type}</div>
                      <div style={{ fontSize: 10, color: "rgba(255,255,255,0.6)" }}>{d.name}</div>
                    </div>
                    <div style={{ textAlign: "right" }}>
                      <div style={{ fontSize: 11, color: "#fff" }}>{d.velo} mph</div>
                      <div style={{
                        fontSize: 10,
                        color: d.rawDRE < 0 ? "#34d399" : "#f87171",
                      }}>
                        {signed(per100(d.rawDRE), 1)} runs/100
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ── POSTERIOR TAB ─────────────────────────────────── */}
        {activeTab === "posterior" && (
          <div>
            <div style={{ marginBottom: 16 }}>
              <h2 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: "#fff" }}>
                Posterior: {selectedPitcher}
              </h2>
              <p style={{ margin: "4px 0 0", fontSize: 11, color: "rgba(255,255,255,0.6)" }}>
                Runs per 100 pitches after partial pooling, drawn as a normal curve. Lower is
                better for the pitcher.
              </p>
            </div>
            <ResponsiveContainer width="100%" height={380}>
              <AreaChart data={posteriorData} margin={{ top: 24, right: 30, bottom: 30, left: 20 }}>
                <defs>
                  <linearGradient id="posteriorGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#60a5fa" stopOpacity={0.4} />
                    <stop offset="100%" stopColor="#60a5fa" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis
                  dataKey="x" type="number" tick={{ fill: "#999", fontSize: 10 }}
                  label={{
                    value: "Runs per 100 pitches",
                    position: "bottom", offset: 10, fill: "#999", fontSize: 10,
                  }}
                />
                <YAxis
                  tick={{ fill: "#999", fontSize: 10 }}
                  domain={[0, (dataMax) => dataMax * 1.15]} tickFormatter={(v) => v.toFixed(1)}
                  label={{ value: "density", angle: -90, position: "insideLeft", fill: "#999", fontSize: 10 }}
                />
                <Tooltip content={<PosteriorTooltip />} />
                <ReferenceLine
                  x={leagueMean}
                  stroke="#ef4444" strokeDasharray="6 3" strokeWidth={1.5}
                  label={{ value: "league mean", position: "insideTopLeft", fill: "#ef4444", fontSize: 10, dy: -6 }}
                />
                <ReferenceLine
                  x={estimate}
                  stroke="#60a5fa" strokeDasharray="3 3" strokeWidth={1.5}
                  label={{ value: "estimate", position: "insideTopRight", fill: "#60a5fa", fontSize: 10, fontWeight: 700, dy: -6 }}
                />
                <ReferenceLine
                  x={per100(pitcher.rawMeanDRE)}
                  ifOverflow={Math.abs(pitcher.rawMeanDRE) < 0.06 ? "extendDomain" : "discard"}
                  stroke="#f59e0b" strokeDasharray="3 3" strokeWidth={1}
                  label={{ value: "raw mean", position: "insideTopRight", fill: "#f59e0b", fontSize: 10 }}
                />
                <Area
                  type="monotone" dataKey="density" stroke="#60a5fa"
                  strokeWidth={2} fill="url(#posteriorGrad)"
                />
              </AreaChart>
            </ResponsiveContainer>
            <div style={{
              display: "flex", gap: 20, justifyContent: "center",
              marginTop: 12, flexWrap: "wrap",
            }}>
              {[
                { color: "#60a5fa", dash: "3 3", label: "Posterior mean" },
                { color: "#f59e0b", dash: "3 3", label: "Raw sample mean" },
                { color: "#ef4444", dash: "6 3", label: "League mean" },
              ].map((l) => (
                <div key={l.label} style={{
                  display: "flex", alignItems: "center", gap: 6, fontSize: 10,
                }}>
                  <svg width={24} height={2}>
                    <line x1={0} y1={1} x2={24} y2={1}
                      stroke={l.color} strokeWidth={2} strokeDasharray={l.dash}
                    />
                  </svg>
                  <span style={{ color: "rgba(255,255,255,0.5)" }}>{l.label}</span>
                </div>
              ))}
            </div>
            <div style={{
              marginTop: 20, background: "rgba(96, 165, 250, 0.05)",
              border: "1px solid rgba(96, 165, 250, 0.12)",
              borderRadius: 8, padding: "14px 18px", fontSize: 11,
              color: "rgba(255,255,255,0.55)", lineHeight: 1.6,
            }}>
              <strong style={{ color: "#60a5fa" }}>Interpretation:</strong>{" "}
              {selectedPitcher}'s raw mean is {signed(per100(pitcher.rawMeanDRE))} runs per 100
              pitches over {pitcher.nPitches.toLocaleString()} pitches. Pooling moves it to{" "}
              {signed(estimate)}, with a 90% interval of {ci90[0]} to {ci90[1]}. The league mean is{" "}
              {signed(leagueMean)}. {pitcher.positionPlayer
                ? "This looks like a position player, so the league numbers leave this record out."
                : `The model puts the chance of being better than average at ${chance(pitcher.probBetter)}.`}
            </div>
          </div>
        )}

        {/* ── SHRINKAGE TAB ────────────────────────────────── */}
        {activeTab === "shrinkage" && (
          <div>
            <div style={{ marginBottom: 16 }}>
              <h2 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: "#fff" }}>
                Bayesian Shrinkage: {pitcher.team} Pitching Staff
              </h2>
              <p style={{ margin: "4px 0 0", fontSize: 11, color: "rgba(255,255,255,0.6)" }}>
                The fewer pitches, the harder the pull toward the league mean. Showing{" "}
                {pitcher.team} pitchers, position players left out. Diamond is the raw mean. Bar is the pooled estimate.
              </p>
            </div>
            <ResponsiveContainer width="100%" height={Math.max(340, shrinkageData.length * 32)}>
              <ComposedChart
                data={shrinkageData} layout="vertical"
                margin={{ top: 10, right: 30, bottom: 20, left: 110 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                <XAxis
                  type="number" tick={{ fill: "#999", fontSize: 10 }}
                  label={{
                    value: "Runs per 100 pitches",
                    position: "bottom", offset: 5, fill: "#999", fontSize: 10,
                  }}
                />
                <YAxis
                  dataKey="name" type="category"
                  tick={{ fill: "#bbb", fontSize: 11, fontWeight: 600 }} width={120}
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (!active || !payload?.[0]) return null;
                    const d = payload[0].payload;
                    return (
                      <div style={tooltipStyle}>
                        <div style={{ fontWeight: 700, color: "#fff", marginBottom: 4 }}>
                          {d.fullName}
                        </div>
                        <div>Raw mean: <span style={{ color: "#f59e0b" }}>{signed(d.raw)}</span></div>
                        <div>Posterior: <span style={{ color: "#60a5fa" }}>{signed(d.posterior)}</span></div>
                        <div>
                          90% CI: <span style={{ color: "#a78bfa" }}>
                            [{signed(d.ci90lo)}, {signed(d.ci90hi)}]
                          </span>
                        </div>
                        <div>n = {d.nPitches.toLocaleString()} pitches</div>
                      </div>
                    );
                  }}
                />
                <ReferenceLine
                  x={leagueMean}
                  stroke="#ef4444" strokeDasharray="6 3" strokeWidth={1.5}
                />
                <Bar dataKey="posterior" barSize={14} radius={[0, 3, 3, 0]}>
                  {shrinkageData.map((d, i) => (
                    <Cell
                      key={i}
                      fill={d.selected ? "#60a5fa" : "rgba(96, 165, 250, 0.3)"}
                    />
                  ))}
                </Bar>
                <Scatter dataKey="raw" fill="#f59e0b" shape="diamond" legendType="diamond" />
              </ComposedChart>
            </ResponsiveContainer>
            <div style={{
              display: "flex", gap: 20, justifyContent: "center",
              marginTop: 8, flexWrap: "wrap",
            }}>
              {[
                { shape: "\u25a0", color: "#60a5fa", label: "Pooled estimate" },
                { shape: "\u25c6", color: "#f59e0b", label: "Raw mean" },
                { shape: "\u2502", color: "#ef4444", label: "League mean" },
              ].map((l) => (
                <div key={l.label} style={{
                  display: "flex", alignItems: "center", gap: 6, fontSize: 10,
                }}>
                  <span style={{ color: l.color, fontSize: 12 }}>{l.shape}</span>
                  <span style={{ color: "rgba(255,255,255,0.5)" }}>{l.label}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* ── LEADERBOARD TAB ──────────────────────────────── */}
        {activeTab === "leaders" && (
          <div>
            <h2 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: "#fff" }}>
              Best and Worst After Pooling
            </h2>
            <p style={{ margin: "4px 0 16px", fontSize: 11, color: "rgba(255,255,255,0.6)" }}>
              Runs per 100 pitches, lower is better. Not adjusted for ballpark, which hurts
              Colorado. Click a name to open it.
            </p>
            <div style={{ display: "flex", gap: 32, flexWrap: "wrap" }}>
              {[
                { title: "BEST 15", rows: leaders.slice(0, 15) },
                { title: "WORST 15", rows: leaders.slice(-15).reverse() },
              ].map((half) => (
                <div key={half.title} style={{ flex: "1 1 420px", overflowX: "auto" }}>
                  <div style={{ fontSize: 10, letterSpacing: 2, color: "#60a5fa", fontWeight: 600 }}>
                    {half.title}
                  </div>
                  <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
                    <thead>
                      <tr style={{ color: "rgba(255,255,255,0.6)", textAlign: "right" }}>
                        <th style={{ textAlign: "left", padding: "6px 0" }}>Pitcher</th>
                        <th>Pitches</th><th>Raw</th><th>Pooled</th><th>90% interval</th>
                      </tr>
                    </thead>
                    <tbody>
                      {half.rows.map((p) => (
                        <tr key={p.pitcherId} style={{
                          textAlign: "right", borderTop: "1px solid rgba(255,255,255,0.05)",
                        }}>
                          <td style={{ textAlign: "left", padding: "3px 0" }}>
                            <button
                              onClick={() => { setSelectedPitcher(p.name); setActiveTab("posterior"); }}
                              style={{
                                background: "none", border: "none", padding: 0, cursor: "pointer",
                                color: "#60a5fa", font: "inherit",
                              }}
                            >
                              {p.name}
                            </button>{" "}
                            <span style={{ color: "rgba(255,255,255,0.6)" }}>{p.team}</span>
                          </td>
                          <td>{p.nPitches.toLocaleString()}</td>
                          <td>{signed(per100(p.rawMeanDRE))}</td>
                          <td style={{ color: "#fff", fontWeight: 700 }}>
                            {signed(per100(p.posteriorMean))}
                          </td>
                          <td>{p.ci90.map((v) => signed(per100(v))).join(" to ")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Footer */}
      <div style={{
        padding: "16px 28px",
        borderTop: "1px solid rgba(255,255,255,0.04)",
        fontSize: 10, color: "rgba(255,255,255,0.6)",
        textAlign: "center", lineHeight: 1.6,
      }}>
        <div>
          Model: raw mean ~ Normal(pitcher, σ²/n) | pitcher ~ Normal(league mean, spread²)
        </div>
        <div>
          Data: {data._meta.season}, Statcast via pybaseball |{" "}
          {data._meta.totalPitches.toLocaleString()} pitches | pitchers with at least{" "}
          {data._meta.minPitches} pitches
        </div>
        <div>
          League mean and spread fit on {data.league.nPitchersFit} pitchers, position players
          left out. Run values are not adjusted for ballpark, defense or opponent.
        </div>
        <div style={{ marginTop: 4 }}>
          Angel Rios | github.com/arios37
        </div>
      </div>
    </div>
  );
}
