import { ArrowDownRight, Trophy } from "lucide-react";
import { getTeamLogo } from "../utils/logos";

function getZoneBadge(league, pos) {
  if (league === "pl") {
    if (pos <= 4) return { label: "LDC", cls: "bg-sky-500/20 text-sky-300 border-sky-500/30" };
    if (pos === 5) return { label: "UEL", cls: "bg-indigo-500/20 text-indigo-300 border-indigo-500/30" };
    if (pos >= 18) return { label: "REL", cls: "bg-rose-500/20 text-rose-300 border-rose-500/30" };
  } else {
    if (pos <= 2) return { label: "PRO", cls: "bg-emerald-500/20 text-emerald-300 border-emerald-500/30" };
    if (pos <= 6) return { label: "BAR", cls: "bg-amber-500/20 text-amber-300 border-amber-500/30" };
    if (pos >= 22) return { label: "REL", cls: "bg-rose-500/20 text-rose-300 border-rose-500/30" };
  }
  return null;
}

function LeagueTable({ title, rows, league }) {
  return (
    <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-900/60">
      <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
        <h3 className="text-base font-bold text-white">{title}</h3>
        <span className="text-xs font-medium text-slate-400">{rows.length} équipes</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-slate-800/80 bg-slate-950/40 text-xs uppercase tracking-wider text-slate-400">
            <tr>
              <th className="px-4 py-2.5">#</th>
              <th className="px-4 py-2.5">Équipe</th>
              <th className="px-4 py-2.5 text-right">Diff</th>
              <th className="px-4 py-2.5 text-right">Pts</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {rows.map((r) => {
              const badge = getZoneBadge(league, r.position);
              return (
                <tr key={r.team} className="transition hover:bg-slate-800/40">
                  <td className="px-4 py-2.5 font-mono text-xs font-semibold text-slate-400">
                    <div className="flex items-center gap-2">
                      <span className="w-5">{r.position}</span>
                      {badge && (
                        <span className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${badge.cls}`}>
                          {badge.label}
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="px-4 py-2.5">
                    <div className="flex items-center gap-2.5">
                      <img
                        src={getTeamLogo(r.team)}
                        alt={r.team}
                        className="h-5 w-5 rounded-sm object-contain"
                        loading="lazy"
                      />
                      <span className="font-medium text-slate-100">{r.team}</span>
                    </div>
                  </td>
                  <td
                    className={`px-4 py-2.5 text-right font-mono text-xs ${
                      r.gd > 0 ? "text-emerald-400" : r.gd < 0 ? "text-rose-400" : "text-slate-400"
                    }`}
                  >
                    {r.gd > 0 ? `+${r.gd}` : r.gd}
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-sm font-bold text-white">
                    {r.pts}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function StandingsView({ seasons, selectedSeason, setSelectedSeason }) {
  const seasonKeys = Object.keys(seasons);
  const data = seasons[selectedSeason];
  if (!data) return null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-extrabold text-white">Analyse par Saison</h2>
          <p className="text-sm text-slate-400">Classements finaux simulés et mouvements entre divisions.</p>
        </div>
        <select
          value={selectedSeason}
          onChange={(e) => setSelectedSeason(e.target.value)}
          className="rounded-xl border border-slate-700 bg-slate-900 px-4 py-2 text-sm font-semibold text-white focus:border-sky-500 focus:outline-none"
        >
          {seasonKeys.map((s) => (
            <option key={s} value={s}>
              Saison {s}
            </option>
          ))}
        </select>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-rose-500/20 bg-rose-500/5 p-5">
          <div className="mb-3 flex items-center gap-2 text-sm font-bold text-rose-300">
            <ArrowDownRight className="h-4 w-4" />
            <span>Relégués de Premier League</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {data.relegated.map((t) => (
              <span
                key={t}
                className="inline-flex items-center gap-2 rounded-lg border border-rose-500/25 bg-slate-900/80 px-3 py-1.5 text-xs font-semibold text-slate-100"
              >
                <img src={getTeamLogo(t)} alt={t} className="h-4 w-4 object-contain" />
                {t}
              </span>
            ))}
          </div>
        </div>

        <div className="rounded-2xl border border-emerald-500/20 bg-emerald-500/5 p-5">
          <div className="mb-3 flex items-center gap-2 text-sm font-bold text-emerald-300">
            <Trophy className="h-4 w-4" />
            <span>Promus en Premier League</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {data.promoted.map((t) => {
              const isPlayoff = t === data.playoff_winner;
              return (
                <span
                  key={t}
                  className="inline-flex items-center gap-2 rounded-lg border border-emerald-500/25 bg-slate-900/80 px-3 py-1.5 text-xs font-semibold text-slate-100"
                >
                  <img src={getTeamLogo(t)} alt={t} className="h-4 w-4 object-contain" />
                  <span>{t}</span>
                  <span className="text-[10px] text-emerald-400">
                    {isPlayoff ? "(Barrages)" : "(Direct)"}
                  </span>
                </span>
              );
            })}
          </div>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <LeagueTable title={`Premier League ${selectedSeason}`} rows={data.pl_table} league="pl" />
        <LeagueTable title={`Championship ${selectedSeason}`} rows={data.ch_table} league="ch" />
      </div>
    </div>
  );
}
