# -*- coding: utf-8 -*-
"""FastAPI backend serving the EPL & Championship Dixon-Coles simulation engine."""

from functools import lru_cache
import os
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from simulation_engine import (
    load_model,
    predict_match_probabilities,
    run_monte_carlo_simulation,
    seed_initial_xg_form,
    simulate_multi_season,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
LOGO_DIR = os.path.join(BASE_DIR, "logos")
FRONTEND_DIST = os.path.join(BASE_DIR, "frontend", "dist")

app = FastAPI(title="EPL Predictor API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.isdir(LOGO_DIR):
    app.mount("/logos", StaticFiles(directory=LOGO_DIR), name="logos")


@lru_cache(maxsize=1)
def _get_base_artifacts():
    pl_base = load_model("Premier League", MODEL_DIR)
    ch_base = load_model("Championship", MODEL_DIR)
    if pl_base is None or ch_base is None:
        raise RuntimeError("Trained models not found in /models.")
    pl_xg = seed_initial_xg_form(os.path.join(DATA_DIR, "combined_data_pl.csv"))
    ch_xg = seed_initial_xg_form(os.path.join(DATA_DIR, "combined_data_ch.csv"))
    return pl_base, ch_base, pl_xg, ch_xg


@lru_cache(maxsize=16)
def _get_cached_simulation(seed: int) -> dict:
    pl_base, ch_base, pl_xg, ch_xg = _get_base_artifacts()
    return simulate_multi_season(
        pl_base,
        ch_base,
        start_year=2024,
        end_year=2030,
        pl_xg=pl_xg,
        ch_xg=ch_xg,
        seed=seed,
    )


class MonteCarloRequest(BaseModel):
    season: str = "2024-2025"
    league: str = "pl"
    num_simulations: int = Field(default=200, ge=10, le=1000)
    seed: int = 42


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/seasons")
def get_seasons(seed: int = Query(default=42)):
    sim = _get_cached_simulation(seed)
    seasons_payload = {}
    for season, data in sim.items():
        pl_records = [
            {"position": idx + 1, "team": row["Équipe"], "pts": int(row["Pts"]), "gd": int(row["GD"])}
            for idx, row in data["pl_table"].iterrows()
        ]
        ch_records = [
            {"position": idx + 1, "team": row["Équipe"], "pts": int(row["Pts"]), "gd": int(row["GD"])}
            for idx, row in data["ch_table"].iterrows()
        ]
        seasons_payload[season] = {
            "pl_table": pl_records,
            "ch_table": ch_records,
            "pl_teams": sorted(data["pl_teams"]),
            "ch_teams": sorted(data["ch_teams"]),
            "promoted": data["promoted"],
            "relegated": data["relegated"],
            "playoff_winner": data["playoff_winner"],
        }
    return {"seed": seed, "seasons": seasons_payload}


@app.get("/api/evolution/{season}/{league}")
def get_evolution(season: str, league: str, seed: int = Query(default=42)):
    sim = _get_cached_simulation(seed)
    if season not in sim:
        raise HTTPException(status_code=404, detail="Season not found")
    if league not in ("pl", "ch"):
        raise HTTPException(status_code=400, detail="League must be 'pl' or 'ch'")

    data = sim[season]
    weekly = data["weekly_pl"] if league == "pl" else data["weekly_ch"]
    teams = sorted(data["pl_teams"] if league == "pl" else data["ch_teams"])
    total_matchdays = 38 if league == "pl" else 46

    series = {team: [] for team in teams}
    if not weekly.empty:
        for row in weekly.itertuples(index=False):
            if row.Équipe in series:
                series[row.Équipe].append(
                    {
                        "matchday": int(row.Journée),
                        "rank": int(row.Classement),
                        "points": int(row.Points),
                        "gd": int(row.Diff),
                    }
                )

    return {
        "season": season,
        "league": league,
        "total_matchdays": total_matchdays,
        "teams": teams,
        "series": series,
    }


@app.post("/api/monte-carlo")
def run_monte_carlo(req: MonteCarloRequest):
    sim = _get_cached_simulation(req.seed)
    if req.season not in sim:
        raise HTTPException(status_code=404, detail="Season not found")
    if req.league not in ("pl", "ch"):
        raise HTTPException(status_code=400, detail="League must be 'pl' or 'ch'")

    data = sim[req.season]
    model = data["pl_model"] if req.league == "pl" else data["ch_model"]
    teams = data["pl_teams"] if req.league == "pl" else data["ch_teams"]

    df = run_monte_carlo_simulation(
        model, teams, num_simulations=req.num_simulations, seed=req.seed
    )
    df = df.sort_values("Pts moyens", ascending=False)
    rows = [
        {
            "team": team,
            "title": float(r["Titre"]),
            "top4": float(r["Top 4"]),
            "auto_promo": float(r["Promotion directe"]),
            "playoffs": float(r["Barrages"]),
            "promotion": float(r["Promotion"]),
            "relegation": float(r["Relégation"]),
            "avg_points": float(r["Pts moyens"]),
        }
        for team, r in df.iterrows()
    ]
    return {
        "season": req.season,
        "league": req.league,
        "num_simulations": req.num_simulations,
        "rows": rows,
    }


@app.get("/api/versus")
def get_versus(
    season: str = Query(...),
    league: str = Query(...),
    home: str = Query(...),
    away: str = Query(...),
    seed: int = Query(default=42),
):
    sim = _get_cached_simulation(seed)
    if season not in sim:
        raise HTTPException(status_code=404, detail="Season not found")
    if league not in ("pl", "ch"):
        raise HTTPException(status_code=400, detail="League must be 'pl' or 'ch'")
    if home == away:
        raise HTTPException(status_code=400, detail="Home and away teams must differ")

    data = sim[season]
    model = data["pl_model"] if league == "pl" else data["ch_model"]
    pred = predict_match_probabilities(model, home, away)

    matrix_6x6 = pred["score_matrix"][:6, :6].round(4).tolist()
    return {
        "home": home,
        "away": away,
        "home_win_prob": pred["home_win_prob"],
        "draw_prob": pred["draw_prob"],
        "away_win_prob": pred["away_win_prob"],
        "expected_goals_home": pred["expected_goals_home"],
        "expected_goals_away": pred["expected_goals_away"],
        "most_likely_score": pred["most_likely_score"],
        "most_likely_winner": pred["most_likely_winner"],
        "score_matrix": matrix_6x6,
        "home_strength": pred["home_strength"],
        "away_strength": pred["away_strength"],
    }


if os.path.isdir(FRONTEND_DIST):
    assets_dir = os.path.join(FRONTEND_DIST, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = os.path.join(FRONTEND_DIST, full_path)
        if full_path and os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(os.path.join(FRONTEND_DIST, "index.html"))
