import { Activity, ArrowRight, BarChart3, Dices, Swords, Target } from "lucide-react";

export default function HomeView({ onNavigate }) {
  return (
    <div className="space-y-12 pb-12">
      <section className="relative overflow-hidden rounded-3xl border border-slate-800/80 bg-gradient-to-br from-slate-900 via-[#0F172A] to-slate-950 px-6 py-14 shadow-2xl sm:px-12 sm:py-20">
        <div className="pointer-events-none absolute -right-24 -top-24 h-80 w-80 rounded-full bg-sky-500/15 blur-3xl" />
        <div className="pointer-events-none absolute -bottom-24 -left-24 h-80 w-80 rounded-full bg-emerald-500/10 blur-3xl" />

        <div className="relative mx-auto max-w-3xl text-center">
          <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-sky-500/30 bg-sky-500/10 px-3.5 py-1 text-xs font-semibold text-sky-300">
            <Activity className="h-3.5 w-3.5" />
            Modèle probabiliste Dixon-Coles + xG glissants
          </div>
          <h1 className="text-4xl font-black tracking-tight text-white sm:text-6xl">
            EPL <span className="bg-gradient-to-r from-sky-400 to-cyan-300 bg-clip-text text-transparent">Predictor</span>
          </h1>
          <p className="mx-auto mt-4 max-w-2xl text-base leading-relaxed text-slate-300 sm:text-lg">
            Simulez les saisons de Premier League et de Championship jusqu&apos;en 2030, analysez les probabilités de titre, top 4, barrages et relégation en temps réel.
          </p>

          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <button
              onClick={() => onNavigate("standings")}
              className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-5 py-3 text-sm font-bold text-slate-950 shadow-lg shadow-sky-500/25 transition hover:bg-sky-400"
            >
              <BarChart3 className="h-4 w-4" />
              <span>Voir les classements</span>
              <ArrowRight className="h-4 w-4" />
            </button>
            <button
              onClick={() => onNavigate("montecarlo")}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-800/70 px-5 py-3 text-sm font-semibold text-white transition hover:border-sky-500/50 hover:bg-slate-800"
            >
              <Dices className="h-4 w-4 text-sky-400" />
              <span>Simulations Monte-Carlo</span>
            </button>
            <button
              onClick={() => onNavigate("versus")}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-800/70 px-5 py-3 text-sm font-semibold text-white transition hover:border-emerald-500/50 hover:bg-slate-800"
            >
              <Swords className="h-4 w-4 text-emerald-400" />
              <span>Analyser un face-à-face</span>
            </button>
          </div>
        </div>
      </section>

      <section className="grid gap-5 md:grid-cols-3">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
          <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-xl bg-sky-500/15 text-sky-400">
            <BarChart3 className="h-5 w-5" />
          </div>
          <h3 className="text-lg font-bold text-white">Modèle Dixon-Coles</h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-400">
            Estimation par maximum de vraisemblance avec décroissance temporelle et régularisation L2 des forces d&apos;attaque, défense, avantage domicile et corrélation ρ.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
          <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-400">
            <Target className="h-5 w-5" />
          </div>
          <h3 className="text-lg font-bold text-white">xG glissants dynamiques</h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-400">
            La forme récente en Expected Goals (xGS / xGC sur 5 matchs) ajuste les taux de buts attendus journée après journée tout au long de la saison simulée.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
          <div className="mb-4 flex h-11 w-11 items-center justify-center rounded-xl bg-amber-500/15 text-amber-400">
            <Dices className="h-5 w-5" />
          </div>
          <h3 className="text-lg font-bold text-white">Monte-Carlo &amp; Barrages</h3>
          <p className="mt-2 text-sm leading-relaxed text-slate-400">
            Des centaines de saisons simulées en moins d&apos;une seconde avec calendrier équilibré aller-retour et barrages de Championship en deux manches.
          </p>
        </div>
      </section>

      <section className="flex flex-wrap items-center justify-center gap-10 rounded-2xl border border-slate-800/80 bg-slate-900/40 px-6 py-8">
        <div className="flex items-center gap-4">
          <img src="/logos/EPL.png" alt="Premier League" className="h-16 w-auto object-contain drop-shadow" />
          <div>
            <p className="text-base font-bold text-white">Premier League</p>
            <p className="text-xs text-slate-400">20 clubs · 38 journées</p>
          </div>
        </div>
        <span className="text-2xl font-light text-slate-600">+</span>
        <div className="flex items-center gap-4">
          <img src="/logos/CH.png" alt="Championship" className="h-16 w-auto object-contain drop-shadow" />
          <div>
            <p className="text-base font-bold text-white">EFL Championship</p>
            <p className="text-xs text-slate-400">24 clubs · 46 journées + Barrages</p>
          </div>
        </div>
      </section>
    </div>
  );
}
