import { useEffect, useState } from "react";
import EvolutionView from "./components/EvolutionView";
import HomeView from "./components/HomeView";
import MonteCarloView from "./components/MonteCarloView";
import Navbar from "./components/Navbar";
import StandingsView from "./components/StandingsView";
import VersusView from "./components/VersusView";

export default function App() {
  const [activeTab, setActiveTab] = useState("home");
  const [seed, setSeed] = useState(42);
  const [seasons, setSeasons] = useState({});
  const [selectedSeason, setSelectedSeason] = useState("2024-2025");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    fetch(`/api/seasons?seed=${seed}`)
      .then((res) => {
        if (!res.ok) throw new Error(`Erreur API (${res.status})`);
        return res.json();
      })
      .then((data) => {
        if (!active) return;
        setSeasons(data.seasons || {});
        const keys = Object.keys(data.seasons || {});
        if (keys.length && !keys.includes(selectedSeason)) {
          setSelectedSeason(keys[0]);
        }
      })
      .catch((err) => active && setError(err.message))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seed]);

  return (
    <div className="min-h-screen bg-[#0B0F19] text-slate-100">
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        seed={seed}
        onResimulate={() => setSeed((s) => s + 1)}
        loading={loading}
      />

      <main className="mx-auto max-w-7xl px-4 py-8">
        {error && (
          <div className="mb-6 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
            Impossible de joindre le backend FastAPI ({error}). Assurez-vous que{" "}
            <code className="font-mono">uvicorn api:app</code> est lancé.
          </div>
        )}

        {activeTab === "home" && <HomeView onNavigate={setActiveTab} />}
        {activeTab === "standings" && (
          <StandingsView
            seasons={seasons}
            selectedSeason={selectedSeason}
            setSelectedSeason={setSelectedSeason}
          />
        )}
        {activeTab === "evolution" && (
          <EvolutionView
            seasons={seasons}
            selectedSeason={selectedSeason}
            setSelectedSeason={setSelectedSeason}
            seed={seed}
          />
        )}
        {activeTab === "montecarlo" && (
          <MonteCarloView
            seasons={seasons}
            selectedSeason={selectedSeason}
            setSelectedSeason={setSelectedSeason}
            seed={seed}
          />
        )}
        {activeTab === "versus" && (
          <VersusView
            seasons={seasons}
            selectedSeason={selectedSeason}
            setSelectedSeason={setSelectedSeason}
            seed={seed}
          />
        )}
      </main>
    </div>
  );
}
