#trains a conventional PPO controller on the network environment
#run it with  python train_ppo.py
#this is plain PPO from Stable-Baselines3, there is no memory, planning or LLM part in here

import argparse
import csv
import os
import time

import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from network_env import NetworkEnv, load_config, SCENARIOS
from run_baseline import run_episode, summarize

#the moving average in the csv and the graph is taken over this many episodes
AVG_WINDOW = 10


class ScaleAction(gym.ActionWrapper):
    #optional wrapper that lets PPO work with actions from -1 to 1
    #they are shifted into the 0 to 1 fractions that NetworkEnv expects, the env itself is not changed
    def __init__(self, env):
        super().__init__(env)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(9,), dtype=np.float32)

    def action(self, action):
        return (np.clip(action, -1.0, 1.0) + 1.0) / 2.0


def make_env(cfg, scenario, rescale=False):
    env = NetworkEnv(cfg, scenario=scenario)
    if rescale:
        env = ScaleAction(env)
    return env


def env_for_model(model, cfg, scenario):
    #a model trained with the wrapper has -1 as its lowest action, so it needs the wrapper again
    return make_env(cfg, scenario, rescale=bool(model.action_space.low.min() < 0))


def eval_model(model, env, seeds):
    #runs the model on a few fixed evaluation episodes and averages the results
    #actions are deterministic here so we measure the policy itself and not its exploration noise
    runs = [summarize(run_episode(env, None, s, model=model)) for s in seeds]
    return {
        "reward": float(np.mean([r["total_reward"] for r in runs])),
        "throughput_mbps": float(np.mean([r["avg_throughput_mbps"] for r in runs])),
        "urllc_delay_ms": float(np.mean([r["avg_urllc_delay_ms"] for r in runs])),
        "urllc_viol_rate": float(np.mean([r["urllc_sla_violation_rate"] for r in runs])),
        "energy_j": float(np.mean([r["total_energy_j"] for r in runs])),
    }


class EvalLog(BaseCallback):
    #every eval_freq training steps this pauses and tests the current policy on the evaluation env
    #it also watches the PPO loss numbers so we notice if anything turns into NaN

    def __init__(self, eval_env, eval_seeds, eval_freq, best_path):
        super().__init__()
        self.eval_env = eval_env
        self.eval_seeds = eval_seeds
        self.eval_freq = eval_freq
        self.best_path = best_path
        self.best_reward = -np.inf
        self.rows = []
        self.bad_stats = []

    def _on_step(self):
        if self.num_timesteps % self.eval_freq == 0:
            row = eval_model(self.model, self.eval_env, self.eval_seeds)
            row["timesteps"] = self.num_timesteps
            self.rows.append(row)
            #keep a copy of the policy that did best on the validation seeds so far
            if row["reward"] > self.best_reward:
                self.best_reward = row["reward"]
                self.model.save(self.best_path)
            print("  step %6d  eval reward %8.2f  throughput %6.1f Mbps  URLLC delay %6.2f ms  violations %5.1f %%"
                  % (self.num_timesteps, row["reward"], row["throughput_mbps"],
                     row["urllc_delay_ms"], 100.0 * row["urllc_viol_rate"]))
        return True

    def _on_rollout_end(self):
        self.check_stats()

    def check_stats(self):
        #the logger still holds the losses from the last PPO update at this point
        for key, val in self.logger.name_to_value.items():
            if key.startswith("train/") and not np.isfinite(val):
                self.bad_stats.append((self.num_timesteps, key))


def train(cfg, scenario="normal", timesteps=None, seed=None, model_dir="models", results_dir="results",
          name="ppo"):
    hp = cfg["ppo"]
    rescale = bool(hp.get("rescale_actions", False))
    if timesteps is None:
        timesteps = hp["total_timesteps"]
    if seed is None:
        seed = cfg["seed"]
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    #Monitor is the SB3 wrapper that remembers the total reward of every training episode
    env = Monitor(make_env(cfg, scenario, rescale))

    #evaluation uses its own env and seeds that training never sees
    #the same seeds are reused at every evaluation so the points can be compared with each other
    eval_env = make_env(cfg, scenario, rescale)
    eval_seeds = [seed + 1000 + i for i in range(hp["eval_episodes"])]

    #log_std_init sets how much random noise the policy starts with, SB3 uses 0 (std of 1) by default
    policy_kwargs = None
    if hp.get("log_std_init") is not None:
        policy_kwargs = {"log_std_init": float(hp["log_std_init"])}

    model = PPO("MlpPolicy", env,
                learning_rate=hp["learning_rate"],
                gamma=hp["gamma"],
                n_steps=hp["n_steps"],
                batch_size=hp["batch_size"],
                n_epochs=hp["n_epochs"],
                policy_kwargs=policy_kwargs,
                seed=seed,
                device="cpu",
                verbose=0)

    print("Training PPO on the", scenario, "scenario for about", timesteps, "timesteps, seed", seed)
    model_path = os.path.join(model_dir, name + "_" + scenario)
    best_path = model_path + "_best"
    callback = EvalLog(eval_env, eval_seeds, hp["eval_freq"], best_path)
    start = time.time()
    model.learn(total_timesteps=timesteps, callback=callback)
    train_time = time.time() - start
    callback.check_stats()

    #one row per finished training episode
    rewards = env.get_episode_rewards()
    lengths = env.get_episode_lengths()
    times = env.get_episode_times()
    ep_rows = []
    for i in range(len(rewards)):
        ep_rows.append({
            "episode": i + 1,
            "timesteps": int(np.sum(lengths[:i + 1])),
            "reward": float(rewards[i]),
            #plain average of the last 10 episodes, or fewer at the very start
            "avg_reward": float(np.mean(rewards[max(0, i + 1 - AVG_WINDOW):i + 1])),
            "time_s": float(times[i]),
        })

    #this is the policy at the end of training, the best validation one was saved by the callback
    model.save(model_path)

    with open(os.path.join(results_dir, name + "_training.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ep_rows)
    if callback.rows:
        cols = ["timesteps", "reward", "throughput_mbps", "urllc_delay_ms", "urllc_viol_rate", "energy_j"]
        with open(os.path.join(results_dir, name + "_eval.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(callback.rows)
    make_plot(ep_rows, callback.rows, scenario, os.path.join(results_dir, name + "_training.png"))

    #sanity checks, nothing in the rewards, PPO losses or network weights should be NaN or inf
    weights_ok = all(bool(torch.isfinite(p).all()) for p in model.policy.parameters())
    all_finite = bool(np.all(np.isfinite(rewards))) and len(callback.bad_stats) == 0 and weights_ok

    return {
        "model": model,
        "model_path": model_path + ".zip",
        "best_path": best_path + ".zip",
        "best_val_reward": float(callback.best_reward),
        "timesteps": int(model.num_timesteps),
        "train_time_s": train_time,
        "episodes": ep_rows,
        "evals": callback.rows,
        "eval_seeds": eval_seeds,
        "all_finite": all_finite,
        "bad_stats": callback.bad_stats,
    }


def make_plot(ep_rows, eval_rows, scenario, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    steps = [r["timesteps"] for r in ep_rows]
    #raw episode rewards are drawn as they are, the average line is only there to show the trend
    ax.plot(steps, [r["reward"] for r in ep_rows], color="lightsteelblue", label="training episode reward")
    ax.plot(steps, [r["avg_reward"] for r in ep_rows], color="tab:blue",
            label="average of last %d training episodes" % AVG_WINDOW)
    if eval_rows:
        ax.plot([r["timesteps"] for r in eval_rows], [r["reward"] for r in eval_rows],
                "o-", color="tab:orange", label="evaluation reward (deterministic, separate seeds)")
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Episode reward")
    ax.set_title("PPO training, " + scenario + " scenario")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="normal", choices=SCENARIOS)
    #name of one of the entries under ppo_runs in config.json, for example ppo_a
    parser.add_argument("--run", default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--model_dir", default="models")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    name = "ppo"
    if args.run is not None:
        #a named run starts from the normal ppo settings and overrides a few of them
        cfg["ppo"].update(cfg["ppo_runs"][args.run])
        name = args.run
    out = train(cfg, args.scenario, args.timesteps, args.seed, args.model_dir, args.results_dir, name)

    #load the saved file again and play one full episode to prove the saved model really works
    loaded = PPO.load(out["model_path"], device="cpu")
    test_env = env_for_model(loaded, cfg, args.scenario)
    test_seed = out["eval_seeds"][0]
    log = run_episode(test_env, None, test_seed, model=loaded)
    result = summarize(log)

    ep = out["episodes"]
    print("")
    print("PPO training summary")
    print("  Total training timesteps   %d (%d episodes)" % (out["timesteps"], len(ep)))
    print("  Total training time        %.1f s" % out["train_time_s"])
    print("  First %d episodes average  %.2f" % (AVG_WINDOW, np.mean([r["reward"] for r in ep[:AVG_WINDOW]])))
    print("  Final average train reward %.2f (last %d episodes)" % (ep[-1]["avg_reward"], AVG_WINDOW))
    print("  Best validation reward     %.2f (saved as %s)" % (out["best_val_reward"], out["best_path"]))
    print("  All values finite          %s" % out["all_finite"])
    print("Loaded model from %s, one evaluation episode with seed %d" % (out["model_path"], test_seed))
    print("  Episode length             %d steps" % len(log))
    print("  Evaluation episode reward  %.2f" % result["total_reward"])
    print("  Average throughput         %.2f Mbps" % result["avg_throughput_mbps"])
    print("  Average URLLC delay        %.2f ms" % result["avg_urllc_delay_ms"])
    print("  URLLC SLA violation rate   %.1f %%" % (100.0 * result["urllc_sla_violation_rate"]))
    print("  Total energy consumption   %.3f J" % result["total_energy_j"])


if __name__ == "__main__":
    main()
