#compares the fixed controllers and PPO on seeds that were never used for training or model selection
#run it with  python evaluate.py  and then  python make_graphs.py
#every controller goes through the same run_episode and summarize code, only the action choice differs

import csv
import os

import numpy as np
from stable_baselines3 import PPO

from network_env import NetworkEnv, load_config, SCENARIOS, CLASSES
from run_baseline import run_episode, summarize, fixed_action
from train_ppo import env_for_model

RESULTS = "results"
MODELS = "models"


def full_budget_action(cfg):
    #same proportions between the classes as the original fixed controller
    #but each resource is scaled up so the three fractions add to exactly 1
    a = fixed_action(cfg)
    for k in range(0, 9, 3):
        a[k:k + 3] = a[k:k + 3] / a[k:k + 3].sum()
    return a


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def pick_best_run(cfg):
    #model selection only looks at validation reward in the normal scenario
    #the test seeds and the surge and degradation scenarios are not used here
    rows = []
    runs = [("ppo", "initial 50k run")] + [(name, str(hp)) for name, hp in cfg["ppo_runs"].items()]
    for name, note in runs:
        ev = read_csv(os.path.join(RESULTS, name + "_eval.csv"))
        rewards = [float(r["reward"]) for r in ev]
        best = int(np.argmax(rewards))
        rows.append({
            "run": name,
            "settings": note,
            "best_val_reward": rewards[best],
            "best_val_step": int(ev[best]["timesteps"]),
            "final_val_reward": rewards[-1],
        })
    tuned = [r for r in rows if r["run"] != "ppo"]
    best_run = max(tuned, key=lambda r: r["best_val_reward"])["run"]
    return best_run, rows


def main():
    cfg = load_config()
    ev = cfg["evaluation"]
    seeds = ev["test_seeds"]
    os.makedirs(RESULTS, exist_ok=True)

    best_run, sel_rows = pick_best_run(cfg)
    print("Selected PPO run", best_run, "based on validation reward")

    ppo_first = PPO.load(os.path.join(MODELS, "ppo_normal.zip"), device="cpu")
    ppo_best = PPO.load(os.path.join(MODELS, best_run + "_normal_best.zip"), device="cpu")

    #name, fixed action, model
    controllers = [
        ("fixed", fixed_action(cfg), None),
        ("fixed_full", full_budget_action(cfg), None),
        ("ppo_initial", None, ppo_first),
        ("ppo", None, ppo_best),
    ]

    #validation reward of the fixed controllers, only as a reference line for the learning curve
    for name, action, model in controllers[:2]:
        env = NetworkEnv(cfg, scenario="normal")
        r = [summarize(run_episode(env, action, s))["total_reward"] for s in ev["val_seeds"]]
        sel_rows.append({"run": name, "settings": "fixed controller", "best_val_reward": float(np.mean(r)),
                         "best_val_step": 0, "final_val_reward": float(np.mean(r))})
    for r in sel_rows:
        r["selected"] = int(r["run"] == best_run)
    write_csv(os.path.join(RESULTS, "model_selection.csv"), sel_rows)

    ep_rows = []
    step_rows = []
    window_rows = []
    for scenario in SCENARIOS:
        for name, action, model in controllers:
            if model is None:
                env = NetworkEnv(cfg, scenario=scenario)
            else:
                env = env_for_model(model, cfg, scenario)

            logs = []
            for seed in seeds:
                log = run_episode(env, action, seed, model=model)
                logs.append(log)
                s = summarize(log)
                ep_rows.append({
                    "scenario": scenario,
                    "controller": name,
                    "seed": seed,
                    "throughput_mbps": s["avg_throughput_mbps"],
                    "urllc_delay_ms": s["avg_urllc_delay_ms"],
                    "sla_violation_pct": 100.0 * s["urllc_sla_violation_rate"],
                    "energy_j": s["total_energy_j"],
                    "energy_eff_mbit_per_j": s["energy_efficiency_mbit_per_j"],
                    "reward": s["total_reward"],
                    "final_queue_urllc_kbit": s["final_queue_bits"]["urllc"] / 1e3,
                    "final_queue_embb_kbit": s["final_queue_bits"]["embb"] / 1e3,
                    "final_queue_mmtc_kbit": s["final_queue_bits"]["mmtc"] / 1e3,
                    "decision_ms": float(np.mean([r["decision_ms"] for r in log])),
                    #total traffic generated, this must match between controllers for the same seed
                    "arrived_mbit": sum(r["arrived_bits"] for r in log) / 1e6,
                })

            #per step numbers averaged over the ten seeds, used for the adaptation graphs
            def col(key, scale=1.0):
                return np.array([[r[key] for r in log] for log in logs]) * scale
            delay = col("urllc_delay_ms")
            viol = col("urllc_viol_frac", 100.0)
            thr = col("throughput_mbps")
            q_u = col("queue_urllc_bits", 1e-3)
            q_e = col("queue_embb_bits", 1e-3)
            q_m = col("queue_mmtc_bits", 1e-3)
            #allocation shares, 9 columns such as bw_frac_urllc
            frac_keys = [r + "_frac_" + c for r in ("bw", "power", "compute") for c in CLASSES]
            fracs = {k: col(k) for k in frac_keys}
            for t in range(delay.shape[1]):
                step_rows.append({
                    "scenario": scenario, "controller": name, "step": t,
                    "urllc_delay_ms": delay[:, t].mean(),
                    "sla_violation_pct": viol[:, t].mean(),
                    "throughput_mbps": thr[:, t].mean(),
                    "queue_urllc_kbit": q_u[:, t].mean(),
                    "queue_embb_kbit": q_e[:, t].mean(),
                    "queue_mmtc_kbit": q_m[:, t].mean(),
                })
                for k in frac_keys:
                    step_rows[-1][k] = fracs[k][:, t].mean()

            #averages over fixed step windows around the change at step 100, end step is included
            for wname, (a, b) in ev["windows"].items():
                window_rows.append({
                    "scenario": scenario, "controller": name, "window": wname,
                    "first_step": a, "last_step": b,
                    "urllc_delay_ms": delay[:, a:b + 1].mean(),
                    "sla_violation_pct": viol[:, a:b + 1].mean(),
                    "throughput_mbps": thr[:, a:b + 1].mean(),
                    "queue_urllc_kbit": q_u[:, a:b + 1].mean(),
                    "queue_embb_kbit": q_e[:, a:b + 1].mean(),
                })
                for k in frac_keys:
                    window_rows[-1][k] = fracs[k][:, a:b + 1].mean()

    #mean and standard deviation over the ten test seeds, sample standard deviation with n minus 1
    metrics = [k for k in ep_rows[0].keys() if k not in ("scenario", "controller", "seed")]
    sum_rows = []
    for scenario in SCENARIOS:
        for name, _, _ in controllers:
            rows = [r for r in ep_rows if r["scenario"] == scenario and r["controller"] == name]
            out = {"scenario": scenario, "controller": name, "n_seeds": len(rows)}
            for m in metrics:
                vals = [r[m] for r in rows]
                out[m + "_mean"] = float(np.mean(vals))
                out[m + "_std"] = float(np.std(vals, ddof=1))
            sum_rows.append(out)

    write_csv(os.path.join(RESULTS, "comparison_episodes.csv"), ep_rows)
    write_csv(os.path.join(RESULTS, "comparison_summary.csv"), sum_rows)
    write_csv(os.path.join(RESULTS, "adaptation_steps.csv"), step_rows)
    write_csv(os.path.join(RESULTS, "adaptation_windows.csv"), window_rows)

    print("")
    print("Mean and std over test seeds %d to %d" % (seeds[0], seeds[-1]))
    print("%-20s %-12s %15s %15s %13s %12s %15s %16s %12s" % (
        "scenario", "controller", "thr Mbps", "URLLC delay ms", "SLA viol %", "energy J", "eff Mbit/J", "reward", "decide ms"))
    for r in sum_rows:
        print("%-20s %-12s %8.1f ± %-4.1f %8.2f ± %-5.2f %6.1f ± %-4.1f %6.3f ± %-5.3f %7.1f ± %-4.1f %8.1f ± %-5.1f %9.4f" % (
            r["scenario"], r["controller"],
            r["throughput_mbps_mean"], r["throughput_mbps_std"],
            r["urllc_delay_ms_mean"], r["urllc_delay_ms_std"],
            r["sla_violation_pct_mean"], r["sla_violation_pct_std"],
            r["energy_j_mean"], r["energy_j_std"],
            r["energy_eff_mbit_per_j_mean"], r["energy_eff_mbit_per_j_std"],
            r["reward_mean"], r["reward_std"],
            r["decision_ms_mean"]))

    print("")
    print("Final queues in kbit (URLLC, eMBB, mMTC), mean over seeds")
    for r in sum_rows:
        print("%-20s %-12s %10.1f %10.1f %10.1f" % (
            r["scenario"], r["controller"], r["final_queue_urllc_kbit_mean"],
            r["final_queue_embb_kbit_mean"], r["final_queue_mmtc_kbit_mean"]))

    print("")
    print("Windows around the change at step 100")
    print("%-20s %-12s %-12s %15s %12s %10s %14s" % (
        "scenario", "controller", "window", "URLLC delay ms", "SLA viol %", "thr Mbps", "URLLC q kbit"))
    for r in window_rows:
        if r["scenario"] != "normal":
            print("%-20s %-12s %-12s %15.2f %12.1f %10.1f %14.1f" % (
                r["scenario"], r["controller"], r["window"], r["urllc_delay_ms"],
                r["sla_violation_pct"], r["throughput_mbps"], r["queue_urllc_kbit"]))


if __name__ == "__main__":
    main()
