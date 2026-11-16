#rule-based baseline, the same fixed resource split is used at every step
#run it with  python run_baseline.py --scenario normal
#results go into the results folder so we can compare them with PPO later

import argparse
import csv
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from network_env import NetworkEnv, load_config, CLASSES, SCENARIOS


def fixed_action(cfg):
    #9 numbers in the order the env expects, bandwidth then power then compute
    b = cfg["baseline"]
    return np.array(b["bw_frac"] + b["power_frac"] + b["compute_frac"], dtype=np.float64)


def run_episode(env, action, seed, model=None):
    #plays one full episode and keeps the per step numbers
    #normally the same fixed action is used every step
    #if a trained model is passed in, it picks the action from the observation instead
    obs, info = env.reset(seed=seed)
    log = []
    done = False
    while not done:
        #time only the part where the controller picks its action, not the network simulation
        t0 = time.perf_counter()
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
        decision_ms = (time.perf_counter() - t0) * 1000.0
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        log.append({
            "step": len(log),
            "reward": reward,
            "throughput_mbps": info["throughput_mbps"],
            "urllc_delay_ms": info["urllc_delay_s"] * 1000.0,
            "urllc_viol_frac": info["urllc_viol_frac"],
            "energy_j": info["energy_j"],
            "served_bits": info["served_bits"],
            "queue_urllc_bits": info["class_queue_bits"][0],
            "queue_embb_bits": info["class_queue_bits"][1],
            "queue_mmtc_bits": info["class_queue_bits"][2],
            "arrived_bits": float(info["class_arrivals_bits"].sum()),
            "decision_ms": decision_ms,
        })
        #fraction of each total budget that every class actually received this step
        base = env.unwrapped
        for c in range(3):
            log[-1]["bw_frac_" + CLASSES[c]] = info["class_bw_hz"][c] / base.total_bw
            log[-1]["power_frac_" + CLASSES[c]] = info["class_power_w"][c] / base.total_power
            log[-1]["compute_frac_" + CLASSES[c]] = info["class_compute_hz"][c] / base.cpu_cap
    return log


def summarize(log):
    total_energy = sum(r["energy_j"] for r in log)
    total_bits = sum(r["served_bits"] for r in log)
    last = log[-1]
    return {
        "avg_throughput_mbps": float(np.mean([r["throughput_mbps"] for r in log])),
        "avg_urllc_delay_ms": float(np.mean([r["urllc_delay_ms"] for r in log])),
        #fraction of all URLLC user-steps where the delay estimate was over the target
        "urllc_sla_violation_rate": float(np.mean([r["urllc_viol_frac"] for r in log])),
        "total_energy_j": float(total_energy),
        #bits delivered per joule over the whole episode
        "energy_efficiency_mbit_per_j": float(total_bits / total_energy / 1e6) if total_energy > 0 else 0.0,
        "total_reward": float(sum(r["reward"] for r in log)),
        "final_queue_bits": {
            "urllc": float(last["queue_urllc_bits"]),
            "embb": float(last["queue_embb_bits"]),
            "mmtc": float(last["queue_mmtc_bits"]),
        },
    }


def make_plot(log, env, title, path):
    steps = [r["step"] for r in log]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    ax1.plot(steps, [r["throughput_mbps"] for r in log])
    ax1.set_ylabel("Throughput (Mbps)")
    ax1.set_title(title)
    ax1.grid(True)

    ax2.plot(steps, [r["urllc_delay_ms"] for r in log], label="avg URLLC delay")
    ax2.axhline(env.delay_target * 1000.0, color="red", linestyle="--", label="delay target")
    ax2.set_ylabel("URLLC delay (ms)")
    ax2.set_xlabel("Simulation step (10 ms each)")
    ax2.grid(True)

    #mark where the scenario changes the network
    if env.scenario != "normal":
        for ax in (ax1, ax2):
            ax.axvline(env.cfg["scenarios"]["change_step"], color="gray", linestyle=":", label="scenario change")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default=None, choices=SCENARIOS)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["seed"]
    env = NetworkEnv(cfg, scenario=args.scenario)
    action = fixed_action(cfg)

    log = run_episode(env, action, seed)
    summary = summarize(log)
    summary["controller"] = "fixed_baseline"
    summary["scenario"] = env.scenario
    summary["seed"] = seed
    summary["action"] = [float(a) for a in action]

    print("Fixed allocation baseline, scenario", env.scenario, "seed", seed)
    print("  bandwidth fractions (URLLC, eMBB, mMTC)", cfg["baseline"]["bw_frac"])
    print("  power fractions     (URLLC, eMBB, mMTC)", cfg["baseline"]["power_frac"])
    print("  compute fractions   (URLLC, eMBB, mMTC)", cfg["baseline"]["compute_frac"])
    print("  Average throughput        %.2f Mbps" % summary["avg_throughput_mbps"])
    print("  Average URLLC delay       %.2f ms" % summary["avg_urllc_delay_ms"])
    print("  URLLC SLA violation rate  %.1f %%" % (100.0 * summary["urllc_sla_violation_rate"]))
    print("  Total energy consumption  %.3f J" % summary["total_energy_j"])
    print("  Energy efficiency         %.1f Mbit/J" % summary["energy_efficiency_mbit_per_j"])
    print("  Total reward              %.2f" % summary["total_reward"])
    for c in CLASSES:
        print("  Final %-5s queue         %.1f kbit" % (c, summary["final_queue_bits"][c] / 1e3))

    os.makedirs("results", exist_ok=True)
    name = os.path.join("results", "baseline_" + env.scenario)
    with open(name + "_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(name + "_steps.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        writer.writeheader()
        writer.writerows(log)
    make_plot(log, env, "Fixed baseline, " + env.scenario + " scenario", name + ".png")
    print("  Saved", name + "_summary.json,", name + "_steps.csv and", name + ".png")


if __name__ == "__main__":
    main()
