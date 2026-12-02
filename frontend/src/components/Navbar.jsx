import { BarChart3, Dices, Home, RefreshCw, Swords, TrendingUp } from "lucide-react";

const TABS = [
  { id: "home", label: "Accueil", icon: Home },
  { id: "standings", label: "Classements", icon: BarChart3 },
  { id: "evolution", label: "Évolution", icon: TrendingUp },
  { id: "montecarlo", label: "Monte-Carlo", icon: Dices },
  { id: "versus", label: "Versus", icon: Swords },
];

export default function Navbar({ activeTab, setActiveTab, seed, onResimulate, loading }) {
  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#0B0F19]/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3">
        <button
          onClick={() => setActiveTab("home")}
          className="flex items-center gap-2.5 text-left transition hover:opacity-90"
        >
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400 to-blue-600 font-black text-slate-950 shadow-lg shadow-sky-500/20">
            EP
          </div>
          <div>
            <span className="text-base font-extrabold tracking-tight text-white">
              EPL <span className="text-sky-400">Predictor</span>
            </span>
            <p className="text-[11px] font-medium text-slate-400">Dixon-Coles &amp; xG Engine</p>
          </div>
        </button>

        <nav className="flex flex-wrap items-center gap-1 rounded-xl border border-slate-800 bg-slate-900/70 p-1">
          {TABS.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                onClick={() => setActiveTab(id)}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition sm:text-sm ${
                  active
                    ? "bg-sky-500 text-slate-950 shadow-sm shadow-sky-500/30"
                    : "text-slate-300 hover:bg-slate-800 hover:text-white"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{label}</span>
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-2">
          <span className="hidden rounded-lg border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 font-mono text-xs text-slate-400 md:inline-block">
            Seed #{seed}
          </span>
          <button
            onClick={onResimulate}
            disabled={loading}
            className="flex items-center gap-1.5 rounded-xl border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-semibold text-sky-300 transition hover:bg-sky-500/20 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            <span>Relancer</span>
          </button>
        </div>
      </div>
    </header>
  );
}
