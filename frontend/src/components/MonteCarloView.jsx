import { useEffect, useState } from "react";
import { Play } from "lucide-react";
import { getTeamLogo } from "../utils/logos";

function ProbCell({ value, color }) {
  const pct = (value * 100).toFixed(1);
  return (
    <div className="flex items-center gap-2">
      <div className="h-2 w-20 overflow-hidden rounded-full bg-slate-800">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${Math.min(100, value * 100)}%` }} />
      </div>
      <span className="w-12 text-right font-mono text-xs text-slate-200">{pct}%</span>
    </div>
  );
}

export default function MonteCarloView({ seasons, selectedSeason, setSelectedSeason, seed }) {
  const [league, setLeague] = useState("pl");
  const [numSims, setNumSims] = useState(200);
  const [rows, setRows] = useState([]);
  const [sortBy, setSortBy] = useState("avg_points");
  const [loading, setLoading] = useState(false);

  const runSimulation = () => {
    setLoading(true);
    fetch("/api/monte-carlo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        season: selectedSeason,
        league,
        num_simulations: numSims,
        seed,
      }),
    })
      .then((r) => r.json())
      .then((data) => setRows(data.rows || []))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    runSimulation();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedSeason, league, seed]);

  const sortedRows = [...rows].sort((a, b) => (b[sortBy] ?? 0) - (a[sortBy] ?? 0));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-extrabold text-white">Simulations Monte-Carlo</h2>
          <p className="text-sm text-slate-400">
            Probabilités de titre, places européennes, barrages et relégation sur {numSims} saisons.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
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

      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
        <div className="flex flex-1 items-center gap-4">
          <label className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Simulations : <span className="font-mono text-sm text-sky-400">{numSims}</span>
          </label>
          <input
            type="range"
            min={50}
            max={1000}
            step={50}
            value={numSims}
            onChange={(e) => setNumSims(Number(e.target.value))}
            className="h-2 w-full max-w-xs cursor-pointer accent-sky-500"
          />
        </div>
        <button
          onClick={runSimulation}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2 text-sm font-bold text-slate-950 transition hover:bg-sky-400 disabled:opacity-50"
        >
          <Play className="h-4 w-4" />
          <span>{loading ? "Calcul..." : `Lancer ${numSims} simulations`}</span>
        </button>
      </div>

      <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/60">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-800 bg-slate-950/50 text-xs uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-4 py-3">Équipe</th>
                <th className="cursor-pointer px-4 py-3 hover:text-white" onClick={() => setSortBy("avg_points")}>
                  Pts moy. {sortBy === "avg_points" ? "▼" : ""}
                </th>
                <th className="cursor-pointer px-4 py-3 hover:text-white" onClick={() => setSortBy("title")}>
                  Titre {sortBy === "title" ? "▼" : ""}
                </th>
                {league === "pl" ? (
                  <th className="cursor-pointer px-4 py-3 hover:text-white" onClick={() => setSortBy("top4")}>
                    Top 4 (LDC) {sortBy === "top4" ? "▼" : ""}
                  </th>
                ) : (
                  <>
                    <th className="cursor-pointer px-4 py-3 hover:text-white" onClick={() => setSortBy("auto_promo")}>
                      Top 2 {sortBy === "auto_promo" ? "▼" : ""}
                    </th>
                    <th className="cursor-pointer px-4 py-3 hover:text-white" onClick={() => setSortBy("playoffs")}>
                      Barrages {sortBy === "playoffs" ? "▼" : ""}
                    </th>
                    <th className="cursor-pointer px-4 py-3 hover:text-white" onClick={() => setSortBy("promotion")}>
                      Promotion {sortBy === "promotion" ? "▼" : ""}
                    </th>
                  </>
                )}
                <th className="cursor-pointer px-4 py-3 hover:text-white" onClick={() => setSortBy("relegation")}>
                  Relégation {sortBy === "relegation" ? "▼" : ""}
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {sortedRows.map((r) => (
                <tr key={r.team} className="transition hover:bg-slate-800/40">
                  <td className="px-4 py-2.5">
                    <div className="flex items-center gap-2.5">
                      <img src={getTeamLogo(r.team)} alt={r.team} className="h-5 w-5 object-contain" loading="lazy" />
                      <span className="font-semibold text-white">{r.team}</span>
                    </div>
                  </td>
                  <td className="px-4 py-2.5 font-mono text-sm font-bold text-sky-300">
                    {r.avg_points.toFixed(1)}
                  </td>
                  <td className="px-4 py-2.5">
                    <ProbCell value={r.title} color="bg-amber-400" />
                  </td>
                  {league === "pl" ? (
                    <td className="px-4 py-2.5">
                      <ProbCell value={r.top4} color="bg-sky-400" />
                    </td>
                  ) : (
                    <>
                      <td className="px-4 py-2.5">
                        <ProbCell value={r.auto_promo} color="bg-emerald-400" />
                      </td>
                      <td className="px-4 py-2.5">
                        <ProbCell value={r.playoffs} color="bg-amber-400" />
                      </td>
                      <td className="px-4 py-2.5">
                        <ProbCell value={r.promotion} color="bg-emerald-500" />
                      </td>
                    </>
                  )}
                  <td className="px-4 py-2.5">
                    <ProbCell value={r.relegation} color="bg-rose-500" />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
