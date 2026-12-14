#draws presentation graphs from the csv files that train_ppo.py and evaluate.py saved
#nothing is simulated in here, so every graph shows exactly the recorded numbers
#run  python make_graphs.py  for the midreview graphs
#run  python make_graphs.py --final  for the final graphs

import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from network_env import load_config, SCENARIOS

RESULTS = "results"
FINAL_DIR = os.path.join("results", "final")
FINAL_GRAPHS = os.path.join(FINAL_DIR, "graphs")

#midreview comparison set
SHOWN = [("fixed", "Fixed (original)", "tab:gray"),
         ("fixed_full", "Fixed (full budget)", "tab:blue"),
         ("ppo", "PPO (trained on normal)", "tab:orange")]

#final comparison set, same colors reused wherever a controller appears
FINAL_SHOWN = [
    ("fixed", "Fixed", "#7f7f7f"),
    ("fixed_full", "Fixed Full Budget", "#1f77b4"),
    ("ppo", "PPO", "#ff7f0e"),
    ("agentic", "Agentic AI", "#2ca02c"),
    ("agentic_no_memory", "Agentic AI Without Memory", "#9467bd"),
]

SCEN_LABELS = {"normal": "Normal traffic",
               "urllc_surge": "URLLC surge",
               "channel_degradation": "Channel degradation"}


def read_csv_path(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def read_csv(name):
    return read_csv_path(os.path.join(RESULTS, name))


def save(fig, name, outdir=RESULTS, dpi=150):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def learning_curve(cfg):
    sel = {r["run"]: r for r in read_csv("model_selection.csv")}
    runs = [("ppo", "Initial run, 50k steps", "black"),
            ("ppo_a", "Run A, same settings, 200k steps", "tab:green"),
            ("ppo_b", "Run B, lower starting noise", "tab:orange"),
            ("ppo_c", "Run C, lower noise and rescaled actions", "tab:purple")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor="white")
    for name, label, color in runs:
        tr = read_csv(name + "_training.csv")
        ev = read_csv(name + "_eval.csv")
        if int(sel[name]["selected"]):
            label = label + " (selected)"
        width = 3.0 if name == "ppo" else 1.5
        ax1.plot([int(r["timesteps"]) for r in tr], [float(r["avg_reward"]) for r in tr],
                 color=color, linewidth=width, label=label)
        ax2.plot([int(r["timesteps"]) for r in ev], [float(r["reward"]) for r in ev],
                 color=color, linewidth=width, marker="o", markersize=3, label=label)
    ax2.axhline(float(sel["fixed"]["best_val_reward"]), color="tab:gray", linestyle="--",
                label="Fixed (original) on the same seeds")
    ax2.axhline(float(sel["fixed_full"]["best_val_reward"]), color="tab:blue", linestyle="--",
                label="Fixed (full budget) on the same seeds")
    ax1.set_title("Training reward (average of last 10 episodes, with exploration noise)")
    ax2.set_title("Validation reward (deterministic, seeds %d to %d)"
                  % (cfg["evaluation"]["val_seeds"][0], cfg["evaluation"]["val_seeds"][-1]))
    for ax in (ax1, ax2):
        ax.set_xlabel("Training timesteps")
        ax.set_ylabel("Episode reward (unitless)")
        ax.grid(True)
        ax.set_facecolor("white")
    ax2.legend(fontsize=8)
    fig.suptitle("PPO learning curves, normal traffic scenario")
    save(fig, "fig1_ppo_learning_curve.png")


def bar_chart(summary, metric, ylabel, title, fname, fmt, shown=None, outdir=RESULTS, dpi=150,
              allow_negative=False):
    if shown is None:
        shown = SHOWN
    fig, ax = plt.subplots(figsize=(11, 5.5), facecolor="white")
    n_ctrl = len(shown)
    width = min(0.16, 0.8 / n_ctrl)
    x = np.arange(len(SCENARIOS))
    for k, (name, label, color) in enumerate(shown):
        means, stds = [], []
        for sc in SCENARIOS:
            row = [r for r in summary if r["scenario"] == sc and r["controller"] == name][0]
            means.append(float(row[metric + "_mean"]))
            stds.append(float(row[metric + "_std"]))
        pos = x + (k - (n_ctrl - 1) / 2.0) * width
        ax.bar(pos, means, width, yerr=stds, capsize=3, color=color, label=label, edgecolor="black",
               linewidth=0.4)
        for p, m, s in zip(pos, means, stds):
            y = m + s if m >= 0 else m - s
            va = "bottom" if m >= 0 else "top"
            ax.text(p, y, fmt % m, ha="center", va=va, fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([SCEN_LABELS[sc] for sc in SCENARIOS])
    ax.set_ylabel(ylabel)
    if not allow_negative:
        ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.4)
    ax.set_axisbelow(True)
    ax.set_facecolor("white")
    ax.legend(fontsize=8, loc="best")
    save(fig, fname, outdir=outdir, dpi=dpi)


def step_series(steps, scenario, name, key):
    rows = [r for r in steps if r["scenario"] == scenario and r["controller"] == name]
    return [int(r["step"]) for r in rows], [float(r[key]) for r in rows]


def delay_graph(cfg, steps):
    change = cfg["scenarios"]["change_step"]
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    for name, label, color in SHOWN:
        x, y = step_series(steps, "urllc_surge", name, "urllc_delay_ms")
        ax.plot(x, y, color=color, label=label)
    ax.axhline(cfg["urllc_delay_target_s"] * 1000.0, color="red", linestyle="--", label="10 ms delay target")
    ax.axvline(change, color="black", linestyle=":", label="URLLC traffic x%g starts" % cfg["scenarios"]["urllc_surge_factor"])
    ax.set_xlabel("Simulation step (10 ms each)")
    ax.set_ylabel("Average URLLC delay estimate (ms)")
    ax.set_ylim(bottom=0)
    ax.set_title("Adaptation to the URLLC traffic surge (mean of 10 test seeds)\n"
                 "the delay estimate is capped at %g ms per user" % (cfg["max_delay_s"] * 1000.0))
    ax.grid(True)
    ax.set_facecolor("white")
    ax.legend()
    save(fig, "fig4_surge_urllc_delay.png")


def detail_graph(cfg, steps, scenario, fname):
    change = cfg["scenarios"]["change_step"]
    panels = [("urllc_delay_ms", "Average URLLC delay estimate (ms)"),
              ("sla_violation_pct", "URLLC users violating the SLA (%)"),
              ("throughput_mbps", "Network throughput (Mbps)"),
              ("queue_urllc_kbit", "Total URLLC queue (kbit)"),
              ("queue_embb_kbit", "Total eMBB queue (kbit)"),
              ("queue_mmtc_kbit", "Total mMTC queue (kbit)")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True, facecolor="white")
    for ax, (key, ylabel) in zip(axes.flat, panels):
        for name, label, color in SHOWN:
            x, y = step_series(steps, scenario, name, key)
            ax.plot(x, y, color=color, label=label)
        if scenario != "normal":
            ax.axvline(change, color="black", linestyle=":", label="change at step %d" % change)
        if key == "urllc_delay_ms":
            ax.axhline(cfg["urllc_delay_target_s"] * 1000.0, color="red", linestyle="--", label="10 ms target")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(True)
        ax.set_facecolor("white")
    for ax in axes[1]:
        ax.set_xlabel("Simulation step (10 ms each)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(SCEN_LABELS[scenario] + " scenario, mean of 10 test seeds")
    save(fig, fname)


def allocation_graph(cfg, steps):
    change = cfg["scenarios"]["change_step"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True, facecolor="white")
    colors = {"urllc": "tab:red", "embb": "tab:blue", "mmtc": "tab:green"}
    names = {"bw": "Bandwidth", "power": "Transmit power", "compute": "Edge compute"}
    for ax, res in zip(axes, ["bw", "power", "compute"]):
        for c in ["urllc", "embb", "mmtc"]:
            x, y = step_series(steps, "urllc_surge", "ppo", res + "_frac_" + c)
            ax.plot(x, [100.0 * v for v in y], color=colors[c], label="PPO " + c)
            x, y = step_series(steps, "urllc_surge", "fixed_full", res + "_frac_" + c)
            ax.plot(x, [100.0 * v for v in y], color=colors[c], linestyle="--", alpha=0.6,
                    label="Fixed (full budget) " + c)
        ax.axvline(change, color="black", linestyle=":")
        ax.set_title(names[res])
        ax.set_xlabel("Simulation step (10 ms each)")
        ax.grid(True)
        ax.set_facecolor("white")
    axes[0].set_ylabel("Share of the total budget (%)")
    axes[0].set_ylim(0, 100)
    axes[2].legend(fontsize=8)
    fig.suptitle("Resource shares during the URLLC surge, mean of 10 test seeds (surge starts at step %d)" % change)
    save(fig, "fig4c_surge_allocations.png")


def make_midreview_graphs(cfg):
    summary = read_csv("comparison_summary.csv")
    steps = read_csv("adaptation_steps.csv")
    n = summary[0]["n_seeds"]

    learning_curve(cfg)
    bar_chart(summary, "throughput_mbps", "Average network throughput (Mbps)",
              "Average network throughput (mean and std over %s test seeds)" % n,
              "fig2_throughput.png", "%.1f")
    bar_chart(summary, "sla_violation_pct", "URLLC SLA violation rate (% of user-steps over 10 ms)",
              "URLLC SLA violation rate (mean and std over %s test seeds)" % n,
              "fig3_sla_violation.png", "%.1f")
    delay_graph(cfg, steps)
    detail_graph(cfg, steps, "urllc_surge", "fig4b_surge_detail.png")
    allocation_graph(cfg, steps)
    bar_chart(summary, "energy_eff_mbit_per_j", "Energy efficiency (Mbit per joule)",
              "Energy efficiency (mean and std over %s test seeds)" % n,
              "fig5_energy_efficiency.png", "%.1f")
    detail_graph(cfg, steps, "channel_degradation", "fig6_degradation_detail.png")


#final experiment graphs

def final_learning_and_eval_rewards(cfg, summary, outdir):
    #left panel is PPO utility versus episode, the learning curve the professor asked for
    #right panel is the held-out evaluation utility of the five controllers
    n = int(summary[0]["n_seeds"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="white")

    tr = read_csv("ppo_b_training.csv")
    episodes = [int(r["episode"]) for r in tr]
    ax1.plot(episodes, [float(r["reward"]) for r in tr],
             color="#ffbb78", linewidth=0.8, alpha=0.55, label="PPO B training utility (per episode)")
    ax1.plot(episodes, [float(r["avg_reward"]) for r in tr],
             color="#ff7f0e", linewidth=1.8, label="PPO B training utility (avg of last 10 episodes)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Utility / episode reward (unitless)")
    ax1.set_title("Learning: utility versus episode (PPO B, normal scenario)")
    ax1.grid(True, alpha=0.4)
    ax1.set_facecolor("white")
    ax1.legend(fontsize=8)

    #evaluation utilities from the official final comparison (not training)
    width = 0.15
    x = np.arange(len(SCENARIOS))
    for k, (name, label, color) in enumerate(FINAL_SHOWN):
        means, stds = [], []
        for sc in SCENARIOS:
            row = [r for r in summary if r["scenario"] == sc and r["controller"] == name][0]
            means.append(float(row["reward_mean"]))
            stds.append(float(row["reward_std"]))
        pos = x + (k - 2) * width
        ax2.bar(pos, means, width, yerr=stds, capsize=2.5, color=color, label=label,
                edgecolor="black", linewidth=0.4)
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([SCEN_LABELS[sc] for sc in SCENARIOS])
    ax2.set_ylabel("Utility / episode reward (unitless)")
    ax2.set_title("Evaluation: episode utility by controller (mean ± std, %d seeds)" % n)
    ax2.grid(True, axis="y", alpha=0.4)
    ax2.set_facecolor("white")
    ax2.legend(fontsize=7, loc="best")
    fig.suptitle("Learning / utility versus episode\n"
                 "Left: PPO training utility vs episode. "
                 "Right: held-out evaluation only (seeds 3000-3009).")
    save(fig, "fig1_learning_and_eval_reward.png", outdir=outdir, dpi=300)


def final_adaptation(cfg, steps, outdir):
    #URLLC delay and SLA vs time for surge and degradation, with change marked
    change = cfg["scenarios"]["change_step"]
    n = len(cfg["evaluation"]["test_seeds"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex="col", facecolor="white")
    panels = [
        (axes[0, 0], "urllc_surge", "urllc_delay_ms", "URLLC delay (ms)", "URLLC surge"),
        (axes[1, 0], "urllc_surge", "sla_violation_pct", "SLA violation (%)", "URLLC surge"),
        (axes[0, 1], "channel_degradation", "urllc_delay_ms", "URLLC delay (ms)", "Channel degradation"),
        (axes[1, 1], "channel_degradation", "sla_violation_pct", "SLA violation (%)", "Channel degradation"),
    ]
    for ax, scenario, key, ylabel, title in panels:
        for name, label, color in FINAL_SHOWN:
            x, y = step_series(steps, scenario, name, key)
            ax.plot(x, y, color=color, label=label, linewidth=1.5)
        ax.axvline(change, color="black", linestyle="--", linewidth=1.2, label="Change at step %d" % change)
        if key == "urllc_delay_ms":
            ax.axhline(cfg["urllc_delay_target_s"] * 1000.0, color="red", linestyle=":",
                       linewidth=1.0, label="10 ms SLA target")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.35)
        ax.set_facecolor("white")
    for ax in axes[1]:
        ax.set_xlabel("Simulation step (10 ms each)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    #keep unique legend entries
    seen = set()
    uniq = []
    for h, lab in zip(handles, labels):
        if lab not in seen:
            uniq.append((h, lab))
            seen.add(lab)
    #legend goes under the plots so it can never cover the title
    fig.legend([h for h, _ in uniq], [lab for _, lab in uniq],
               loc="lower center", ncol=7, fontsize=9, frameon=True)
    fig.suptitle("Adaptation to unseen network changes (mean of %d test seeds)" % n)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    path = os.path.join(outdir, "fig4_adaptation_unseen_change.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


def make_final_graphs(cfg):
    #professor-required final figures only (overhead / ablation go in report tables)
    summary = read_csv_path(os.path.join(FINAL_DIR, "comparison_summary.csv"))
    steps = read_csv_path(os.path.join(FINAL_DIR, "adaptation_steps.csv"))
    n = summary[0]["n_seeds"]
    outdir = FINAL_GRAPHS
    os.makedirs(outdir, exist_ok=True)

    final_learning_and_eval_rewards(cfg, summary, outdir)
    bar_chart(summary, "sla_violation_pct",
              "URLLC SLA violation rate (% of user-steps over 10 ms)",
              "SLA violation rate (mean ± std over %s test seeds)" % n,
              "fig2_sla_violation.png", "%.1f",
              shown=FINAL_SHOWN, outdir=outdir, dpi=300)
    bar_chart(summary, "throughput_mbps",
              "Average network throughput (Mbps)",
              "Throughput comparison (mean ± std over %s test seeds)" % n,
              "fig3_throughput.png", "%.1f",
              shown=FINAL_SHOWN, outdir=outdir, dpi=300)
    final_adaptation(cfg, steps, outdir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true",
                        help="build final experiment graphs under results/final/graphs/")
    args = parser.parse_args()
    cfg = load_config()
    if args.final:
        make_final_graphs(cfg)
    else:
        make_midreview_graphs(cfg)


if __name__ == "__main__":
    main()
