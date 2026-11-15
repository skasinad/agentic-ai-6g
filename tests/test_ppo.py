#tests for the PPO training pipeline
#they use a very short training run so the whole file finishes in a few seconds

import copy
import os
import sys

import numpy as np
import pytest
from stable_baselines3 import PPO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from network_env import NetworkEnv, load_config
from run_baseline import run_episode, summarize
from train_ppo import train, eval_model

TOL = 1e-9


def small_config():
    #smaller rollouts so that two PPO updates and two evaluations happen quickly
    cfg = copy.deepcopy(load_config())
    cfg["ppo"]["n_steps"] = 256
    cfg["ppo"]["eval_freq"] = 256
    cfg["ppo"]["eval_episodes"] = 1
    return cfg


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    #train once and share the result between the tests below
    folder = tmp_path_factory.mktemp("ppo")
    cfg = small_config()
    out = train(cfg, "normal", timesteps=512, seed=0,
                model_dir=str(folder / "models"), results_dir=str(folder / "results"))
    out["cfg"] = cfg
    out["folder"] = folder
    return out


def test_ppo_initializes():
    model = PPO("MlpPolicy", NetworkEnv(), n_steps=64, seed=0, device="cpu")
    assert model.observation_space.shape == (22,)
    assert model.action_space.shape == (9,)


def test_short_training_completes(trained):
    assert trained["timesteps"] == 512
    #512 steps is two full 200 step episodes plus part of a third
    assert len(trained["episodes"]) == 2
    assert len(trained["evals"]) == 2
    assert os.path.exists(trained["folder"] / "results" / "ppo_training.csv")
    assert os.path.exists(trained["folder"] / "results" / "ppo_eval.csv")
    assert os.path.exists(trained["folder"] / "results" / "ppo_training.png")


def test_predicted_actions(trained):
    env = NetworkEnv(trained["cfg"])
    obs, _ = env.reset(seed=1)
    for deterministic in [True, False]:
        for _ in range(20):
            action, _ = trained["model"].predict(obs, deterministic=deterministic)
            assert action.shape == (9,)
            assert np.all(np.isfinite(action))
            assert np.all(action >= 0.0) and np.all(action <= 1.0)
            obs, _, _, _, _ = env.step(action)


def test_env_handles_ppo_actions(trained):
    #random exploration actions often ask for more than the budget, the env has to scale them down
    env = NetworkEnv(trained["cfg"])
    obs, _ = env.reset(seed=2)
    done = False
    while not done:
        action, _ = trained["model"].predict(obs, deterministic=False)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        assert info["class_bw_hz"].sum() <= env.total_bw * (1 + TOL)
        assert info["class_power_w"].sum() <= env.total_power * (1 + TOL)
        assert info["class_compute_hz"].sum() <= env.cpu_cap * (1 + TOL)
        assert np.all(info["user_queue_bits"] >= 0)


def test_save_and_load(trained):
    assert os.path.exists(trained["model_path"])
    loaded = PPO.load(trained["model_path"], device="cpu")
    #the loaded policy should give exactly the same action as the one still in memory
    env = NetworkEnv(trained["cfg"])
    obs, _ = env.reset(seed=3)
    a1, _ = trained["model"].predict(obs, deterministic=True)
    a2, _ = loaded.predict(obs, deterministic=True)
    assert np.array_equal(a1, a2)


def test_loaded_model_completes_episode(trained):
    loaded = PPO.load(trained["model_path"], device="cpu")
    env = NetworkEnv(trained["cfg"])
    log = run_episode(env, None, 4, model=loaded)
    assert len(log) == env.episode_steps
    result = summarize(log)
    for key in ["avg_throughput_mbps", "avg_urllc_delay_ms", "urllc_sla_violation_rate",
                "total_energy_j", "total_reward"]:
        assert np.isfinite(result[key]), key


def test_metrics_are_finite(trained):
    assert trained["all_finite"]
    assert trained["bad_stats"] == []
    assert trained["train_time_s"] > 0
    for row in trained["episodes"]:
        assert all(np.isfinite(v) for v in row.values())
    for row in trained["evals"]:
        assert all(np.isfinite(v) for v in row.values())
    #timesteps in the episode log must keep increasing
    steps = [r["timesteps"] for r in trained["episodes"]]
    assert steps == sorted(steps) and steps[0] == 200


def test_eval_is_deterministic(trained):
    #same model, same seeds and deterministic actions should give the same numbers twice
    env = NetworkEnv(trained["cfg"])
    a = eval_model(trained["model"], env, [5, 6])
    b = eval_model(trained["model"], env, [5, 6])
    assert a == b


def test_baseline_still_works():
    #the fixed controller path of run_episode must not be affected by the model option
    cfg = load_config()
    b = cfg["baseline"]
    action = np.array(b["bw_frac"] + b["power_frac"] + b["compute_frac"])
    result = summarize(run_episode(NetworkEnv(cfg), action, cfg["seed"]))
    assert np.isclose(result["avg_throughput_mbps"], 176.15, atol=0.01)
    assert result["urllc_sla_violation_rate"] == 0.0
