import { useEffect, useState } from "react";
import { getTeamLogo } from "../utils/logos";

const PALETTE = ["#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#a78bfa"];

export default function EvolutionView({ seasons, selectedSeason, setSelectedSeason, seed }) {
  const [league, setLeague] = useState("pl");
  const [evoData, setEvoData] = useState(null);
  const [selectedTeams, setSelectedTeams] = useState([]);
  const [hoverDay, setHoverDay] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetch(`/api/evolution/${encodeURIComponent(selectedSeason)}/${league}?seed=${seed}`)
      .then((r) => r.json())
      .then((data) => {
        if (!active) return;
        setEvoData(data);
        const topDefaults = (seasons[selectedSeason]?.[league === "pl" ? "pl_table" : "ch_table"] || [])
          .slice(0, 3)
          .map((r) => r.team);
        setSelectedTeams(topDefaults.length ? topDefaults : data.teams.slice(0, 3));
        setHoverDay(null);
      })
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [selectedSeason, league, seed, seasons]);

  const toggleTeam = (team) => {
    setSelectedTeams((prev) => {
      if (prev.includes(team)) return prev.length > 1 ? prev.filter((t) => t !== team) : prev;
      if (prev.length >= 5) return [...prev.slice(1), team];
      return [...prev, team];
    });
  };

  const totalTeams = league === "pl" ? 20 : 24;
  const totalDays = evoData?.total_matchdays || (league === "pl" ? 38 : 46);
  const W = 900;
  const H = 380;
  const PAD = { top: 24, right: 24, bottom: 34, left: 42 };
  const plotW = W - PAD.left - PAD.right;
  const plotH = H - PAD.top - PAD.bottom;

  const xPos = (day) => PAD.left + ((day - 1) / Math.max(1, totalDays - 1)) * plotW;
  const yPos = (rank) => PAD.top + ((rank - 1) / Math.max(1, totalTeams - 1)) * plotH;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-extrabold text-white">Évolution du Classement</h2>
          <p className="text-sm text-slate-400">
            Comparez jusqu&apos;à 5 clubs journée par journée (cliquez sur les clubs ci-dessous).
          </p>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={selectedSeason}
            onChange={(e) => setSelectedSeason(e.target.value)}
            className="rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-sm font-semibold text-white"
          >
            {Object.keys(seasons).map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
          <div className="flex rounded-xl border border-slate-700 bg-slate-900 p-1 text-xs font-bold">
            <button
              onClick={() => setLeague("pl")}
              className={`rounded-lg px-3 py-1.5 transition ${
                league === "pl" ? "bg-sky-500 text-slate-950" : "text-slate-300 hover:text-white"
              }`}
            >
              Premier League
            </button>
            <button
              onClick={() => setLeague("ch")}
              className={`rounded-lg px-3 py-1.5 transition ${
                league === "ch" ? "bg-sky-500 text-slate-950" : "text-slate-300 hover:text-white"
              }`}
            >
              Championship
            </button>
          </div>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
        <div className="flex flex-wrap gap-1.5">
          {(evoData?.teams || []).map((team) => {
            const idx = selectedTeams.indexOf(team);
            const selected = idx !== -1;
            const color = selected ? PALETTE[idx % PALETTE.length] : undefined;
            return (
              <button
                key={team}
                onClick={() => toggleTeam(team)}
                style={selected ? { borderColor: color, backgroundColor: `${color}22` } : undefined}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-semibold transition ${
                  selected
                    ? "text-white"
                    : "border-slate-800 bg-slate-950/50 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                }`}
              >
                <img src={getTeamLogo(team)} alt={team} className="h-3.5 w-3.5 object-contain" />
                <span>{team}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        {loading || !evoData ? (
          <div className="flex h-80 items-center justify-center text-sm text-slate-400">
            Chargement de la courbe...
          </div>
        ) : (
          <div className="relative">
            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="h-auto w-full select-none"
              onMouseLeave={() => setHoverDay(null)}
            >
              {[1, 4, 6, 10, 15, totalTeams].map((r) => (
                <g key={r}>
                  <line
                    x1={PAD.left}
                    x2={W - PAD.right}
                    y1={yPos(r)}
                    y2={yPos(r)}
                    stroke="#1e293b"
                    strokeDasharray="4 4"
                  />
                  <text
                    x={PAD.left - 8}
                    y={yPos(r) + 4}
                    textAnchor="end"
                    className="fill-slate-500 text-[11px] font-mono"
                  >
                    {r}
                  </text>
                </g>
              ))}

              {[1, Math.round(totalDays / 4), Math.round(totalDays / 2), Math.round((3 * totalDays) / 4), totalDays].map(
                (d) => (
                  <text
                    key={d}
                    x={xPos(d)}
                    y={H - 8}
                    textAnchor="middle"
                    className="fill-slate-500 text-[11px] font-mono"
                  >
                    J{d}
                  </text>
                )
              )}

              {selectedTeams.map((team, idx) => {
                const pts = evoData.series[team] || [];
                if (!pts.length) return null;
                const color = PALETTE[idx % PALETTE.length];
                const dPath = pts
                  .map((p, i) => `${i === 0 ? "M" : "L"} ${xPos(p.matchday)} ${yPos(p.rank)}`)
                  .join(" ");
                return (
                  <g key={team}>
                    <path d={dPath} fill="none" stroke={color} strokeWidth="2.5" strokeLinejoin="round" />
                    {hoverDay !== null &&
                      pts
                        .filter((p) => p.matchday === hoverDay)
                        .map((p) => (
                          <circle
                            key={p.matchday}
                            cx={xPos(p.matchday)}
                            cy={yPos(p.rank)}
                            r="5"
                            fill={color}
                            stroke="#0B0F19"
                            strokeWidth="2"
                          />
                        ))}
                  </g>
                );
              })}

              {Array.from({ length: totalDays }, (_, i) => i + 1).map((day) => (
                <rect
                  key={day}
                  x={xPos(day) - plotW / (2 * totalDays)}
                  y={PAD.top}
                  width={plotW / totalDays}
                  height={plotH}
                  fill="transparent"
                  onMouseEnter={() => setHoverDay(day)}
                />
              ))}
            </svg>

            {hoverDay !== null && (
              <div className="mt-3 flex flex-wrap items-center gap-3 rounded-xl border border-slate-800 bg-slate-950/80 px-4 py-2.5 text-xs">
                <span className="font-mono font-bold text-sky-400">Journée {hoverDay}</span>
                {selectedTeams.map((team, idx) => {
                  const pt = (evoData.series[team] || []).find((p) => p.matchday === hoverDay);
                  if (!pt) return null;
                  return (
                    <span key={team} className="flex items-center gap-1.5 text-slate-200">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: PALETTE[idx % PALETTE.length] }}
                      />
                      <strong>{team}</strong>: #{pt.rank} ({pt.points} pts, {pt.gd >= 0 ? `+${pt.gd}` : pt.gd})
                    </span>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
