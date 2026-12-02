import { useEffect, useState } from "react";
import { getTeamLogo } from "../utils/logos";

export default function VersusView({ seasons, selectedSeason, setSelectedSeason, seed }) {
  const [league, setLeague] = useState("pl");
  const teams = seasons[selectedSeason]?.[league === "pl" ? "pl_teams" : "ch_teams"] || [];
  const [home, setHome] = useState(teams[0] || "");
  const [away, setAway] = useState(teams[1] || "");
  const [pred, setPred] = useState(null);

  useEffect(() => {
    if (teams.length >= 2) {
      if (!teams.includes(home)) setHome(teams[0]);
      if (!teams.includes(away) || away === home) setAway(teams.find((t) => t !== teams[0]) || teams[1]);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedSeason, league, seasons]);

  useEffect(() => {
    if (!home || !away || home === away) return;
    let active = true;
    const params = new URLSearchParams({
      season: selectedSeason,
      league,
      home,
      away,
      seed: String(seed),
    });
    fetch(`/api/versus?${params.toString()}`)
      .then((r) => r.json())
      .then((data) => active && setPred(data));
    return () => {
      active = false;
    };
  }, [selectedSeason, league, home, away, seed]);

  const maxCellProb = pred
    ? Math.max(...pred.score_matrix.flat(), 0.01)
    : 0.1;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-extrabold text-white">Analyse Face-à-Face</h2>
          <p className="text-sm text-slate-400">
            Probabilités 1N2, xG attendus et matrice des scores exacts (0–5 buts).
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

      <div className="grid gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5 md:grid-cols-2">
        <div>
          <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-400">
            Équipe à domicile
          </label>
          <div className="flex items-center gap-3">
            {home && <img src={getTeamLogo(home)} alt={home} className="h-9 w-9 object-contain" />}
            <select
              value={home}
              onChange={(e) => setHome(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm font-semibold text-white"
            >
              {teams.map((t) => (
                <option key={t} value={t} disabled={t === away}>
                  {t}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div>
          <label className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-slate-400">
            Équipe à l&apos;extérieur
          </label>
          <div className="flex items-center gap-3">
            {away && <img src={getTeamLogo(away)} alt={away} className="h-9 w-9 object-contain" />}
            <select
              value={away}
              onChange={(e) => setAway(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm font-semibold text-white"
            >
              {teams.map((t) => (
                <option key={t} value={t} disabled={t === home}>
                  {t}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {pred && (
        <>
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-5">
            <div className="grid gap-4 sm:grid-cols-3">
              <div className="rounded-xl border border-sky-500/20 bg-sky-500/5 p-4 text-center">
                <p className="text-xs font-semibold text-sky-300">Victoire {pred.home}</p>
                <p className="mt-1 font-mono text-3xl font-black text-white">
                  {(pred.home_win_prob * 100).toFixed(1)}%
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  xG attendus : <span className="font-mono text-sky-300">{pred.expected_goals_home.toFixed(2)}</span>
                </p>
              </div>
              <div className="rounded-xl border border-slate-700 bg-slate-800/40 p-4 text-center">
                <p className="text-xs font-semibold text-slate-300">Match Nul</p>
                <p className="mt-1 font-mono text-3xl font-black text-white">
                  {(pred.draw_prob * 100).toFixed(1)}%
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Score le + probable : <span className="font-mono text-white">{pred.most_likely_score}</span>
                </p>
              </div>
              <div className="rounded-xl border border-orange-500/20 bg-orange-500/5 p-4 text-center">
                <p className="text-xs font-semibold text-orange-300">Victoire {pred.away}</p>
                <p className="mt-1 font-mono text-3xl font-black text-white">
                  {(pred.away_win_prob * 100).toFixed(1)}%
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  xG attendus : <span className="font-mono text-orange-300">{pred.expected_goals_away.toFixed(2)}</span>
                </p>
              </div>
            </div>

            <div className="flex h-4 w-full overflow-hidden rounded-full bg-slate-800">
              <div className="bg-sky-500 transition-all" style={{ width: `${pred.home_win_prob * 100}%` }} />
              <div className="bg-slate-500 transition-all" style={{ width: `${pred.draw_prob * 100}%` }} />
              <div className="bg-orange-500 transition-all" style={{ width: `${pred.away_win_prob * 100}%` }} />
            </div>
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <h3 className="mb-3 text-base font-bold text-white">
                Matrice des scores exacts ({pred.home} vs {pred.away})
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full border-separate border-spacing-1 text-center font-mono text-xs">
                  <thead>
                    <tr className="text-slate-400">
                      <th className="p-1 text-left">Dom \ Ext</th>
                      {[0, 1, 2, 3, 4, 5].map((a) => (
                        <th key={a} className="p-1">
                          {a}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {pred.score_matrix.map((row, h) => (
                      <tr key={h}>
                        <td className="p-1 text-left font-bold text-slate-400">{h}</td>
                        {row.map((prob, a) => {
                          const intensity = Math.min(1, prob / maxCellProb);
                          return (
                            <td
                              key={a}
                              style={{
                                backgroundColor: `rgba(14, 165, 233, ${0.08 + intensity * 0.65})`,
                              }}
                              className="rounded-md p-2 text-white"
                            >
                              {(prob * 100).toFixed(1)}%
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
              <h3 className="text-base font-bold text-white">Forces du modèle (Dixon-Coles)</h3>
              <div className="grid gap-4 sm:grid-cols-2">
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 space-y-2">
                  <p className="text-sm font-bold text-sky-300">{pred.home} (Domicile)</p>
                  <p className="text-xs text-slate-400">
                    Attaque (α) :{" "}
                    <span className="font-mono font-bold text-white">
                      {pred.home_strength.alpha >= 0 ? "+" : ""}
                      {pred.home_strength.alpha.toFixed(3)}
                    </span>
                  </p>
                  <p className="text-xs text-slate-400">
                    Défense (β) :{" "}
                    <span className="font-mono font-bold text-white">
                      {pred.home_strength.beta >= 0 ? "+" : ""}
                      {pred.home_strength.beta.toFixed(3)}
                    </span>
                  </p>
                  <p className="text-xs text-slate-400">
                    Avantage domicile :{" "}
                    <span className="font-mono font-bold text-emerald-400">
                      +{pred.home_strength.home_adv.toFixed(3)}
                    </span>
                  </p>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 space-y-2">
                  <p className="text-sm font-bold text-orange-300">{pred.away} (Extérieur)</p>
                  <p className="text-xs text-slate-400">
                    Attaque (α) :{" "}
                    <span className="font-mono font-bold text-white">
                      {pred.away_strength.alpha >= 0 ? "+" : ""}
                      {pred.away_strength.alpha.toFixed(3)}
                    </span>
                  </p>
                  <p className="text-xs text-slate-400">
                    Défense (β) :{" "}
                    <span className="font-mono font-bold text-white">
                      {pred.away_strength.beta >= 0 ? "+" : ""}
                      {pred.away_strength.beta.toFixed(3)}
                    </span>
                  </p>
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
