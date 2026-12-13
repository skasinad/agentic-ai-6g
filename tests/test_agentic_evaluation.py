#integration tests for agentic evaluation support
#run them from the project folder with  python -m pytest tests

import os
import sys

import numpy as np
import pytest
from stable_baselines3 import PPO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from network_env import NetworkEnv, load_config, SCENARIOS, CLASSES
from run_baseline import run_episode, summarize, fixed_action
from train_ppo import env_for_model
from evaluate import (full_budget_action, make_agentic, build_final_controllers,
                      build_midreview_controllers, run_evaluation, agentic_kwargs_from_config)

TOL = 1e-9
MODEL = os.path.join(ROOT, "models", "ppo_b_normal_best.zip")
MIDREVIEW = [
    "comparison_summary.csv",
    "comparison_episodes.csv",
    "adaptation_steps.csv",
    "adaptation_windows.csv",
    "model_selection.csv",
]


@pytest.fixture(scope="module")
def shared_model():
    if not os.path.exists(MODEL):
        pytest.skip("trained model not found")
    return PPO.load(MODEL, device="cpu")


@pytest.fixture
def cfg():
    return load_config()


def midreview_snapshot():
    #file sizes before a test, used to check we do not overwrite midreview outputs
    out = {}
    for name in MIDREVIEW:
        path = os.path.join(ROOT, "results", name)
        if os.path.exists(path):
            out[name] = (os.path.getsize(path), os.path.getmtime(path))
    return out


def test_agentic_completes_full_episode(shared_model, cfg):
    ctrl = make_agentic(cfg, shared_model, use_memory=True)
    env = NetworkEnv(cfg, scenario="normal")
    log = run_episode(env, None, seed=100, controller=ctrl)
    assert len(log) == cfg["episode_steps"]
    s = summarize(log)
    assert np.isfinite(s["total_reward"])
    assert s["n_choice_ppo"] + s["n_choice_demand"] + s["n_choice_memory"] == len(log)


def test_agentic_no_memory_completes_full_episode(shared_model, cfg):
    ctrl = make_agentic(cfg, shared_model, use_memory=False)
    env = NetworkEnv(cfg, scenario="urllc_surge")
    log = run_episode(env, None, seed=101, controller=ctrl)
    assert len(log) == cfg["episode_steps"]
    s = summarize(log)
    assert s["n_choice_memory"] == 0
    assert s["n_choice_ppo"] + s["n_choice_demand"] == len(log)


def test_all_final_controller_types_supported(shared_model, cfg):
    controllers = build_final_controllers(cfg, shared_model)
    names = [c[0] for c in controllers]
    assert names == ["fixed", "fixed_full", "ppo", "agentic", "agentic_no_memory"]


def test_identical_conditions_across_controllers(shared_model, cfg):
    seed = 100
    scenario = "channel_degradation"
    agentic = make_agentic(cfg, shared_model, True)
    no_mem = make_agentic(cfg, shared_model, False)
    logs = [
        run_episode(NetworkEnv(cfg, scenario=scenario), fixed_action(cfg), seed),
        run_episode(NetworkEnv(cfg, scenario=scenario), full_budget_action(cfg), seed),
        run_episode(env_for_model(shared_model, cfg, scenario), None, seed, model=shared_model),
        run_episode(NetworkEnv(cfg, scenario=scenario), None, seed, controller=agentic),
        run_episode(NetworkEnv(cfg, scenario=scenario), None, seed, controller=no_mem),
    ]
    arrivals = [[r["arrived_bits"] for r in log] for log in logs]
    for a in arrivals[1:]:
        assert a == arrivals[0]


def test_memory_resets_between_episodes(shared_model, cfg):
    ctrl = make_agentic(cfg, shared_model, True)
    env = NetworkEnv(cfg)
    run_episode(env, None, seed=100, controller=ctrl)
    assert len(ctrl.memory) == cfg["episode_steps"]
    #starting the next episode must clear memory at reset inside run_episode
    obs, _ = env.reset(seed=101)
    ctrl.reset()
    assert len(ctrl.memory) == 0
    #and a second full episode through run_episode also starts empty then fills again
    log = run_episode(env, None, seed=101, controller=ctrl)
    assert len(log) == cfg["episode_steps"]
    assert len(ctrl.memory) == cfg["episode_steps"]


def test_memory_persists_through_within_episode_change(shared_model, cfg):
    ctrl = make_agentic(cfg, shared_model, True)
    env = NetworkEnv(cfg, scenario="urllc_surge")
    obs, _ = env.reset(seed=100)
    ctrl.reset()
    change = cfg["scenarios"]["change_step"]
    sizes = []
    for t in range(change + 5):
        action = ctrl.select_action(obs)
        obs, reward, _, _, info = env.step(action)
        ctrl.reflect(reward, info, step=t)
        sizes.append(len(ctrl.memory))
    #memory should keep growing across the scenario change at step 100
    assert sizes[change - 1] == change
    assert sizes[change + 4] == change + 5
    assert sizes == list(range(1, change + 6))


def test_reflect_once_per_step(shared_model, cfg):
    ctrl = make_agentic(cfg, shared_model, True)
    env = NetworkEnv(cfg)
    log = run_episode(env, None, seed=100, controller=ctrl)
    #one stored experience per executed step, including the final step
    assert len(ctrl.memory) == len(log) == cfg["episode_steps"]
    assert all("reflect_ms" in r for r in log)
    assert all(r["reflect_ms"] >= 0.0 for r in log)


def test_resource_budgets_respected(shared_model, cfg):
    for use_memory in (True, False):
        ctrl = make_agentic(cfg, shared_model, use_memory)
        env = NetworkEnv(cfg, scenario="urllc_surge")
        log = run_episode(env, None, seed=100, controller=ctrl)
        for r in log:
            for res in ("bw", "power", "compute"):
                fr = [r[res + "_frac_" + c] for c in CLASSES]
                assert min(fr) >= 0.0
                assert sum(fr) <= 1.0 + TOL


def test_metrics_are_finite(shared_model, cfg):
    ctrl = make_agentic(cfg, shared_model, True)
    log = run_episode(NetworkEnv(cfg), None, seed=100, controller=ctrl)
    s = summarize(log)
    for key in ["avg_throughput_mbps", "avg_urllc_delay_ms", "urllc_sla_violation_rate",
                "total_energy_j", "total_reward", "avg_decision_ms", "avg_reflect_ms",
                "avg_overhead_ms"]:
        assert np.isfinite(s[key])


def test_decision_timing_recorded(shared_model, cfg):
    ctrl = make_agentic(cfg, shared_model, True)
    log = run_episode(NetworkEnv(cfg), None, seed=100, controller=ctrl)
    assert all(r["decision_ms"] >= 0.0 for r in log)
    assert all(r["overhead_ms"] >= r["decision_ms"] for r in log)
    #fixed controller still records decision timing and zero reflection
    fixed_log = run_episode(NetworkEnv(cfg), fixed_action(cfg), seed=100)
    assert all(r["decision_ms"] >= 0.0 for r in fixed_log)
    assert all(r["reflect_ms"] == 0.0 for r in fixed_log)


def test_ablation_does_not_use_memory(shared_model, cfg):
    ctrl = make_agentic(cfg, shared_model, use_memory=False)
    assert ctrl.use_memory is False
    log = run_episode(NetworkEnv(cfg), None, seed=100, controller=ctrl)
    assert len(ctrl.memory) == 0
    assert all(r["choice"] in ("ppo", "demand") for r in log)
    assert summarize(log)["n_choice_memory"] == 0


def test_choice_counts_match_episode_length(shared_model, cfg):
    ctrl = make_agentic(cfg, shared_model, True)
    log = run_episode(NetworkEnv(cfg), None, seed=101, controller=ctrl)
    s = summarize(log)
    assert s["n_choice_ppo"] + s["n_choice_demand"] + s["n_choice_memory"] == len(log)


def test_baseline_behavior_preserved(shared_model, cfg):
    #fixed baseline path must still match the known seed-42 normal result
    result = summarize(run_episode(NetworkEnv(cfg), fixed_action(cfg), cfg["seed"]))
    assert np.isclose(result["avg_throughput_mbps"], 176.15, atol=0.01)
    assert result["urllc_sla_violation_rate"] == 0.0
    #PPO path still works through run_episode
    log = run_episode(env_for_model(shared_model, cfg, "normal"), None, 100, model=shared_model)
    assert len(log) == cfg["episode_steps"]
    assert "choice" not in log[0]


def test_existing_result_files_not_overwritten(shared_model, cfg, tmp_path):
    before = midreview_snapshot()
    assert before, "expected midreview CSVs under results/"
    controllers = build_final_controllers(cfg, shared_model)
    #write only into a temporary directory
    run_evaluation(cfg, controllers, seeds=[100], outdir=str(tmp_path / "diag"))
    after = midreview_snapshot()
    assert after == before
    #and the temporary run actually produced final-style outputs
    assert (tmp_path / "diag" / "comparison_summary.csv").exists()
    assert (tmp_path / "diag" / "agentic_choice_counts.csv").exists()


def test_config_agentic_defaults(cfg):
    kw = agentic_kwargs_from_config(cfg)
    assert kw["memory_capacity"] == 500
    assert kw["top_k"] == 5
    assert kw["memory_weight"] == 1.0
    assert kw["action_match"] == 0.15
    assert kw["max_obs_distance"] == 2.0


def test_midreview_controller_list_unchanged(shared_model, cfg):
    ppo_first = PPO.load(os.path.join(ROOT, "models", "ppo_normal.zip"), device="cpu")
    names = [c[0] for c in build_midreview_controllers(cfg, ppo_first, shared_model)]
    assert names == ["fixed", "fixed_full", "ppo_initial", "ppo"]
