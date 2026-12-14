#compares controllers on seeds that were never used for training or model selection
#run  python evaluate.py  for the midreview comparison (the default)
#run  python evaluate.py --final  for the final five controller comparison
#every controller goes through the same run_episode and summarize code

import argparse
import csv
import os

import numpy as np
from stable_baselines3 import PPO

from network_env import NetworkEnv, load_config, SCENARIOS, CLASSES
from run_baseline import run_episode, summarize, fixed_action
from train_ppo import env_for_model
from agentic_controller import AgenticController

RESULTS = "results"
FINAL_RESULTS = os.path.join("results", "final")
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
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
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


def agentic_kwargs_from_config(cfg):
    #read reproducible agentic settings from config.json, with the same defaults as the class
    ag = cfg.get("agentic", {})
    return {
        "memory_capacity": int(ag.get("memory_capacity", 500)),
        "top_k": int(ag.get("top_k", 5)),
        "memory_weight": float(ag.get("memory_weight", 1.0)),
        "action_match": float(ag.get("action_match", 0.15)),
        "max_obs_distance": float(ag.get("max_obs_distance", 2.0)),
    }


def make_agentic(cfg, model, use_memory):
    kw = agentic_kwargs_from_config(cfg)
    return AgenticController(model=model, cfg=cfg, use_memory=use_memory, **kw)


def build_midreview_controllers(cfg, ppo_first, ppo_best):
    #original midreview set, written under results/
    return [
        ("fixed", fixed_action(cfg), None, None),
        ("fixed_full", full_budget_action(cfg), None, None),
        ("ppo_initial", None, ppo_first, None),
        ("ppo", None, ppo_best, None),
    ]


def build_final_controllers(cfg, ppo_best):
    #final comparison set for Task 4 / ablation Task 5
    #both agentic variants share the same frozen PPO weights and scoring settings
    agentic = make_agentic(cfg, ppo_best, use_memory=True)
    agentic_no_mem = make_agentic(cfg, ppo_best, use_memory=False)
    return [
        ("fixed", fixed_action(cfg), None, None),
        ("fixed_full", full_budget_action(cfg), None, None),
        ("ppo", None, ppo_best, None),
        ("agentic", None, None, agentic),
        ("agentic_no_memory", None, None, agentic_no_mem),
    ]


def episode_row(scenario, name, seed, log, summary):
    row = {
        "scenario": scenario,
        "controller": name,
        "seed": seed,
        "throughput_mbps": summary["avg_throughput_mbps"],
        "urllc_delay_ms": summary["avg_urllc_delay_ms"],
        "sla_violation_pct": 100.0 * summary["urllc_sla_violation_rate"],
        "energy_j": summary["total_energy_j"],
        "energy_eff_mbit_per_j": summary["energy_efficiency_mbit_per_j"],
        "reward": summary["total_reward"],
        "final_queue_urllc_kbit": summary["final_queue_bits"]["urllc"] / 1e3,
        "final_queue_embb_kbit": summary["final_queue_bits"]["embb"] / 1e3,
        "final_queue_mmtc_kbit": summary["final_queue_bits"]["mmtc"] / 1e3,
        "decision_ms": summary["avg_decision_ms"],
        "reflect_ms": summary["avg_reflect_ms"],
        "overhead_ms": summary["avg_overhead_ms"],
        #total traffic generated, this must match between controllers for the same seed
        "arrived_mbit": sum(r["arrived_bits"] for r in log) / 1e6,
    }
    #always include these columns so every controller row has the same CSV fields
    row["n_choice_ppo"] = summary.get("n_choice_ppo", "")
    row["n_choice_demand"] = summary.get("n_choice_demand", "")
    row["n_choice_memory"] = summary.get("n_choice_memory", "")
    return row


def run_evaluation(cfg, controllers, seeds, outdir, write_model_selection=False, sel_rows=None):
    #shared comparison loop used by midreview, final, and diagnostic runs
    os.makedirs(outdir, exist_ok=True)
    ev = cfg["evaluation"]

    if write_model_selection and sel_rows is not None:
        write_csv(os.path.join(outdir, "model_selection.csv"), sel_rows)

    ep_rows = []
    step_rows = []
    window_rows = []
    choice_rows = []

    for scenario in SCENARIOS:
        for name, action, model, controller in controllers:
            if model is not None:
                env = env_for_model(model, cfg, scenario)
            else:
                env = NetworkEnv(cfg, scenario=scenario)

            logs = []
            for seed in seeds:
                log = run_episode(env, action, seed, model=model, controller=controller)
                logs.append(log)
                s = summarize(log)
                ep_rows.append(episode_row(scenario, name, seed, log, s))

                if "n_choice_ppo" in s:
                    choice_rows.append({
                        "scenario": scenario,
                        "controller": name,
                        "seed": seed,
                        "n_choice_ppo": s["n_choice_ppo"],
                        "n_choice_demand": s["n_choice_demand"],
                        "n_choice_memory": s["n_choice_memory"],
                        "n_steps": len(log),
                    })

            #per step numbers averaged over the seeds, used for the adaptation graphs
            def col(key, scale=1.0):
                return np.array([[r[key] for r in log] for log in logs]) * scale
            delay = col("urllc_delay_ms")
            viol = col("urllc_viol_frac", 100.0)
            thr = col("throughput_mbps")
            q_u = col("queue_urllc_bits", 1e-3)
            q_e = col("queue_embb_bits", 1e-3)
            q_m = col("queue_mmtc_bits", 1e-3)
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

    #numeric episode metrics only, the choice counts are blank on non-agentic rows so they are skipped
    skip = {"scenario", "controller", "seed", "n_choice_ppo", "n_choice_demand", "n_choice_memory"}
    metrics = [k for k in ep_rows[0].keys() if k not in skip]
    sum_rows = []
    for scenario in SCENARIOS:
        for name, _, _, _ in controllers:
            rows = [r for r in ep_rows if r["scenario"] == scenario and r["controller"] == name]
            out = {"scenario": scenario, "controller": name, "n_seeds": len(rows)}
            for m in metrics:
                vals = [r[m] for r in rows]
                out[m + "_mean"] = float(np.mean(vals))
                out[m + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            #keep the same columns for every controller and leave them blank when it is not agentic
            if rows and rows[0]["n_choice_ppo"] != "":
                for key in ("n_choice_ppo", "n_choice_demand", "n_choice_memory"):
                    vals = [float(r[key]) for r in rows]
                    out[key + "_mean"] = float(np.mean(vals))
                    out[key + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            else:
                for key in ("n_choice_ppo", "n_choice_demand", "n_choice_memory"):
                    out[key + "_mean"] = ""
                    out[key + "_std"] = ""
            sum_rows.append(out)

    write_csv(os.path.join(outdir, "comparison_episodes.csv"), ep_rows)
    write_csv(os.path.join(outdir, "comparison_summary.csv"), sum_rows)
    write_csv(os.path.join(outdir, "adaptation_steps.csv"), step_rows)
    write_csv(os.path.join(outdir, "adaptation_windows.csv"), window_rows)
    if choice_rows:
        write_csv(os.path.join(outdir, "agentic_choice_counts.csv"), choice_rows)

    return {
        "episodes": ep_rows,
        "summary": sum_rows,
        "steps": step_rows,
        "windows": window_rows,
        "choices": choice_rows,
    }


def print_summary(sum_rows, seeds):
    print("")
    print("Mean and std over seeds %d to %d" % (seeds[0], seeds[-1]))
    print("%-20s %-18s %15s %15s %13s %12s %15s %16s %12s" % (
        "scenario", "controller", "thr Mbps", "URLLC delay ms", "SLA viol %", "energy J", "eff Mbit/J", "reward", "decide ms"))
    for r in sum_rows:
        print("%-20s %-18s %8.1f ± %-4.1f %8.2f ± %-5.2f %6.1f ± %-4.1f %6.3f ± %-5.3f %7.1f ± %-4.1f %8.1f ± %-5.1f %9.4f" % (
            r["scenario"], r["controller"],
            r["throughput_mbps_mean"], r["throughput_mbps_std"],
            r["urllc_delay_ms_mean"], r["urllc_delay_ms_std"],
            r["sla_violation_pct_mean"], r["sla_violation_pct_std"],
            r["energy_j_mean"], r["energy_j_std"],
            r["energy_eff_mbit_per_j_mean"], r["energy_eff_mbit_per_j_std"],
            r["reward_mean"], r["reward_std"],
            r["decision_ms_mean"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true",
                        help="run the final five-controller comparison into results/final/")
    parser.add_argument("--outdir", default=None,
                        help="CSV output directory (default: results/ or results/final/)")
    parser.add_argument("--seeds", default=None,
                        help="comma-separated seeds; default uses config test_seeds")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ev = cfg["evaluation"]
    if args.seeds is not None:
        seeds = [int(s) for s in args.seeds.split(",")]
    else:
        seeds = list(ev["test_seeds"])

    best_run, sel_rows = pick_best_run(cfg)
    print("Selected PPO run", best_run, "based on validation reward")
    print("Loading", os.path.join(MODELS, best_run + "_normal_best.zip"))

    ppo_best = PPO.load(os.path.join(MODELS, best_run + "_normal_best.zip"), device="cpu")

    if args.final:
        outdir = args.outdir if args.outdir is not None else FINAL_RESULTS
        controllers = build_final_controllers(cfg, ppo_best)
        #leave the midreview model_selection.csv alone, the final run does not rewrite it
        for r in sel_rows:
            r["selected"] = int(r["run"] == best_run)
        #fixed reference lines for the learning-curve plot are midreview-only
        write_sel = False
        print("Final comparison controllers:", [c[0] for c in controllers])
        print("Writing CSVs under", outdir)
        out = run_evaluation(cfg, controllers, seeds, outdir,
                             write_model_selection=write_sel, sel_rows=sel_rows)
    else:
        #default is the original midreview evaluation so the old workflow still works
        outdir = args.outdir if args.outdir is not None else RESULTS
        ppo_first = PPO.load(os.path.join(MODELS, "ppo_normal.zip"), device="cpu")
        controllers = build_midreview_controllers(cfg, ppo_first, ppo_best)

        for name, action, model, controller in controllers[:2]:
            env = NetworkEnv(cfg, scenario="normal")
            r = [summarize(run_episode(env, action, s))["total_reward"] for s in ev["val_seeds"]]
            sel_rows.append({"run": name, "settings": "fixed controller",
                             "best_val_reward": float(np.mean(r)),
                             "best_val_step": 0, "final_val_reward": float(np.mean(r))})
        for r in sel_rows:
            r["selected"] = int(r["run"] == best_run)

        print("Midreview controllers:", [c[0] for c in controllers])
        print("Writing CSVs under", outdir)
        out = run_evaluation(cfg, controllers, seeds, outdir,
                             write_model_selection=True, sel_rows=sel_rows)

    print_summary(out["summary"], seeds)

    print("")
    print("Final queues in kbit (URLLC, eMBB, mMTC), mean over seeds")
    for r in out["summary"]:
        print("%-20s %-18s %10.1f %10.1f %10.1f" % (
            r["scenario"], r["controller"], r["final_queue_urllc_kbit_mean"],
            r["final_queue_embb_kbit_mean"], r["final_queue_mmtc_kbit_mean"]))

    print("")
    print("Windows around the change at step 100")
    print("%-20s %-18s %-12s %15s %12s %10s %14s" % (
        "scenario", "controller", "window", "URLLC delay ms", "SLA viol %", "thr Mbps", "URLLC q kbit"))
    for r in out["windows"]:
        if r["scenario"] != "normal":
            print("%-20s %-18s %-12s %15.2f %12.1f %10.1f %14.1f" % (
                r["scenario"], r["controller"], r["window"], r["urllc_delay_ms"],
                r["sla_violation_pct"], r["throughput_mbps"], r["queue_urllc_kbit"]))


if __name__ == "__main__":
    main()
