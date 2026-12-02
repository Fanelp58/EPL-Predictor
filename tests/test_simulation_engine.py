import ast
import csv
import os
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    import numpy as np
    import pandas as pd
    import simulation_engine as se

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


class TestProjectIntegrity(unittest.TestCase):
    def test_python_files_parse_cleanly(self):
        for filename in ("simulation_engine.py", "model_training.py", "api.py"):
            path = os.path.join(BASE_DIR, filename)
            with open(path, "r", encoding="utf-8") as f:
                ast.parse(f.read(), filename=filename)

    def test_frontend_bundle_exists(self):
        index_html = os.path.join(BASE_DIR, "frontend", "dist", "index.html")
        self.assertTrue(os.path.isfile(index_html), "frontend/dist/index.html should be built")

    def test_csv_team_names_aligned_with_app(self):
        with open(os.path.join(BASE_DIR, "simulation_engine.py"), "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())

        constants = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in (
                    "INITIAL_PL_TEAMS_2024",
                    "INITIAL_CH_TEAMS_2024",
                ):
                    constants[target.id] = ast.literal_eval(node.value)

        self.assertEqual(len(constants["INITIAL_PL_TEAMS_2024"]), 20)
        self.assertEqual(len(constants["INITIAL_CH_TEAMS_2024"]), 24)

        pl_csv_teams = set()
        with open(os.path.join(BASE_DIR, "data", "combined_data_pl.csv"), encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pl_csv_teams.add(row["HomeTeam"])
                pl_csv_teams.add(row["AwayTeam"])

        ch_csv_teams = set()
        with open(os.path.join(BASE_DIR, "data", "combined_data_ch.csv"), encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ch_csv_teams.add(row["HomeTeam"])
                ch_csv_teams.add(row["AwayTeam"])

        # Clubs present in CSVs must appear with their exact CSV name in the 2024 rosters
        all_rosters = set(constants["INITIAL_PL_TEAMS_2024"]) | set(constants["INITIAL_CH_TEAMS_2024"])
        for expected in ("Manchester City", "Ipswich Town", "Leicester City", "Nott'ham Forest", "Cardiff City", "Leeds United"):
            self.assertIn(expected, pl_csv_teams | ch_csv_teams)
            self.assertIn(expected, all_rosters)


@unittest.skipUnless(HAS_DEPS, "Requires numpy, pandas, scipy, and joblib")
class TestSimulationEngine(unittest.TestCase):
    def setUp(self):
        self.teams = ["Team A", "Team B", "Team C", "Team D", "Team E", "Team F"]
        self.model = {
            "alphas": {t: 0.1 * (i - 2.5) for i, t in enumerate(self.teams)},
            "betas": {t: -0.05 * (i - 2.5) for i, t in enumerate(self.teams)},
            "home_advantage": {t: 0.2 for t in self.teams},
            "rho": -0.1,
            "rf_coefficients": np.array([0.05, -0.05]),
            "rf_window_size": 5,
            "xg_form": {t: (1.5, 1.1) for t in self.teams},
            "trained_teams": list(self.teams),
        }

    def test_rho_correction(self):
        self.assertAlmostEqual(se.rho_correction_dc(0, 0, 1.5, 1.0, -0.1), 1.15)
        self.assertAlmostEqual(se.rho_correction_dc(0, 1, 1.5, 1.0, -0.1), 0.85)
        self.assertAlmostEqual(se.rho_correction_dc(1, 0, 1.5, 1.0, -0.1), 0.90)
        self.assertAlmostEqual(se.rho_correction_dc(1, 1, 1.5, 1.0, -0.1), 1.10)
        self.assertEqual(se.rho_correction_dc(2, 1, 1.5, 1.0, -0.1), 1.0)

    def test_score_matrix_and_xg_effect(self):
        matrix, lam1, mu1 = se.compute_score_matrix(self.model, "Team A", "Team B")
        self.assertAlmostEqual(float(matrix.sum()), 1.0, places=6)

        high_xg = {"Team A": (3.0, 0.5), "Team B": (0.5, 2.5)}
        _, lam2, _ = se.compute_score_matrix(self.model, "Team A", "Team B", xg_form=high_xg)
        self.assertGreater(lam2, lam1)

    def test_round_robin_schedule_balanced(self):
        sched = se.generate_round_robin_schedule(self.teams, rng=np.random.default_rng(0))
        self.assertEqual(len(sched), len(self.teams) * (len(self.teams) - 1))
        for _, day_df in sched.groupby("Matchday"):
            playing = list(day_df["HomeTeam"]) + list(day_df["AwayTeam"])
            self.assertEqual(len(playing), len(self.teams))
            self.assertEqual(len(set(playing)), len(self.teams))

    def test_season_and_playoffs(self):
        rng = np.random.default_rng(42)
        sched = se.generate_round_robin_schedule(self.teams, rng=rng)
        table, weekly = se.simulate_season(self.model, sched, track_weekly_rankings=True, rng=rng)
        self.assertEqual(len(table), len(self.teams))
        self.assertEqual(weekly["Journée"].max(), 2 * (len(self.teams) - 1))
        winner = se.simulate_playoffs(self.model, table["Équipe"].tolist(), rng=rng)
        self.assertIn(winner, table["Équipe"].tolist()[2:6])


if __name__ == "__main__":
    unittest.main()
