#tests for the comparison experiment and its saved result files
#the file checks are skipped when evaluate.py has not been run yet

import csv
import os
import sys

import numpy as np
import pytest
from stable_baselines3 import PPO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from network_env import NetworkEnv, load_config, SCENARIOS, CLASSES
from run_baseline import run_episode, summarize, fixed_action
from train_ppo import ScaleAction, env_for_model
from evaluate import full_budget_action, pick_best_run

RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")
TOL = 1e-9


def read(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        pytest.skip("run evaluate.py first to create " + name)
    with open(path) as f:
        return list(csv.DictReader(f))


def best_model():
    path = os.path.join(MODELS, "ppo_b_normal_best.zip")
    if not os.path.exists(path):
        pytest.skip("trained model not found")
    return PPO.load(path, device="cpu")


def test_full_budget_action():
    cfg = load_config()
    a = fixed_action(cfg)
    full = full_budget_action(cfg)
    for k in range(0, 9, 3):
        assert np.isclose(full[k:k + 3].sum(), 1.0)
        #the split between the classes must stay the same as in the original controller
        assert np.allclose(full[k:k + 3] / full[k:k + 3].sum(), a[k:k + 3] / a[k:k + 3].sum())
    #and the original controller itself must not have been touched
    assert np.allclose(a, [0.15, 0.75, 0.05, 0.15, 0.75, 0.05, 0.15, 0.6, 0.05])


def test_scale_action_wrapper():
    env = ScaleAction(NetworkEnv())
    assert env.action_space.low.min() == -1.0 and env.action_space.high.max() == 1.0
    assert np.allclose(env.action(np.array([-1.0, 0.0, 1.0, 5.0, -5.0, 0.5, -0.5, 1.0, -1.0])),
                       [0.0, 0.5, 1.0, 1.0, 0.0, 0.75, 0.25, 1.0, 0.0])


def test_seeds_are_separate():
    cfg = load_config()
    ev = cfg["evaluation"]
    assert len(ev["test_seeds"]) == 10
    assert len(set(ev["test_seeds"])) == 10
    assert not set(ev["test_seeds"]) & set(ev["val_seeds"])
    assert cfg["seed"] not in ev["test_seeds"] and cfg["seed"] not in ev["val_seeds"]


def test_same_conditions_for_all_controllers():
    #with the same seed the traffic must be identical no matter which controller is running
    cfg = load_config()
    model = best_model()
    for scenario in SCENARIOS:
        logs = [run_episode(NetworkEnv(cfg, scenario=scenario), fixed_action(cfg), 3000),
                run_episode(NetworkEnv(cfg, scenario=scenario), full_budget_action(cfg), 3000),
                run_episode(env_for_model(model, cfg, scenario), None, 3000, model=model)]
        for log in logs:
            assert len(log) == cfg["episode_steps"]
            assert [r["arrived_bits"] for r in log] == [r["arrived_bits"] for r in logs[0]]


def test_ppo_respects_budgets_in_all_scenarios():
    cfg = load_config()
    model = best_model()
    for scenario in SCENARIOS:
        log = run_episode(env_for_model(model, cfg, scenario), None, 3001, model=model)
        for r in log:
            for res in ["bw", "power", "compute"]:
                fr = [r[res + "_frac_" + c] for c in CLASSES]
                assert min(fr) >= 0.0
                assert sum(fr) <= 1.0 + TOL
            assert all(np.isfinite(v) for v in r.values())
            assert r["decision_ms"] >= 0.0
        assert np.isfinite(summarize(log)["total_reward"])


def test_model_selection_uses_validation_only():
    cfg = load_config()
    read("model_selection.csv")
    best, rows = pick_best_run(cfg)
    by_name = {r["run"]: r for r in rows}
    assert best in cfg["ppo_runs"]
    assert by_name[best]["best_val_reward"] == max(by_name[n]["best_val_reward"] for n in cfg["ppo_runs"])
    saved = [r for r in read("model_selection.csv") if int(r["selected"])]
    assert len(saved) == 1 and saved[0]["run"] == best


def test_summary_matches_episode_data():
    cfg = load_config()
    eps = read("comparison_episodes.csv")
    summ = read("comparison_summary.csv")
    seeds = cfg["evaluation"]["test_seeds"]
    #3 scenarios times 4 controllers
    assert len(summ) == 12
    assert len(eps) == 12 * len(seeds)
    for s in summ:
        rows = [r for r in eps if r["scenario"] == s["scenario"] and r["controller"] == s["controller"]]
        assert sorted(int(r["seed"]) for r in rows) == seeds
        for key in ["throughput_mbps", "urllc_delay_ms", "sla_violation_pct", "energy_j",
                    "energy_eff_mbit_per_j", "reward", "final_queue_embb_kbit", "decision_ms"]:
            vals = [float(r[key]) for r in rows]
            assert np.all(np.isfinite(vals))
            assert np.isclose(float(s[key + "_mean"]), np.mean(vals))
            assert np.isclose(float(s[key + "_std"]), np.std(vals, ddof=1))
        assert 0.0 <= float(s["sla_violation_pct_mean"]) <= 100.0
        assert float(s["throughput_mbps_mean"]) > 0 and float(s["energy_j_mean"]) > 0

    #every controller saw the same traffic for a given scenario and seed
    for sc in SCENARIOS:
        for seed in seeds:
            arr = {r["arrived_mbit"] for r in eps if r["scenario"] == sc and int(r["seed"]) == seed}
            assert len(arr) == 1


def test_saved_fixed_results_can_be_reproduced():
    #rerun one row of the saved table and make sure we get the same numbers again
    cfg = load_config()
    eps = read("comparison_episodes.csv")
    for name, action in [("fixed", fixed_action(cfg)), ("fixed_full", full_budget_action(cfg))]:
        row = [r for r in eps if r["scenario"] == "urllc_surge" and r["controller"] == name and r["seed"] == "3005"][0]
        s = summarize(run_episode(NetworkEnv(cfg, scenario="urllc_surge"), action, 3005))
        assert np.isclose(float(row["throughput_mbps"]), s["avg_throughput_mbps"])
        assert np.isclose(float(row["reward"]), s["total_reward"])
        assert np.isclose(float(row["sla_violation_pct"]), 100.0 * s["urllc_sla_violation_rate"])


def test_windows_match_step_data():
    cfg = load_config()
    steps = read("adaptation_steps.csv")
    wins = read("adaptation_windows.csv")
    assert len(steps) == 12 * cfg["episode_steps"]
    for w in wins:
        a, b = cfg["evaluation"]["windows"][w["window"]]
        assert (int(w["first_step"]), int(w["last_step"])) == (a, b)
        rows = [r for r in steps if r["scenario"] == w["scenario"] and r["controller"] == w["controller"]
                and a <= int(r["step"]) <= b]
        assert len(rows) == b - a + 1
        for key in ["urllc_delay_ms", "sla_violation_pct", "throughput_mbps", "queue_urllc_kbit"]:
            assert np.isclose(float(w[key]), np.mean([float(r[key]) for r in rows]))
    for r in steps:
        assert all(np.isfinite(float(v)) for k, v in r.items() if k not in ("scenario", "controller"))


def test_graphs_exist():
    read("comparison_summary.csv")
    for name in ["fig1_ppo_learning_curve.png", "fig2_throughput.png", "fig3_sla_violation.png",
                 "fig4_surge_urllc_delay.png", "fig5_energy_efficiency.png"]:
        path = os.path.join(RESULTS, name)
        if not os.path.exists(path):
            pytest.skip("run make_graphs.py first")
        assert os.path.getsize(path) > 10000
