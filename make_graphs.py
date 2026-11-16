#draws the presentation graphs from the csv files that train_ppo.py and evaluate.py saved
#nothing is simulated in here, so every graph shows exactly the recorded numbers
#run it with  python make_graphs.py  after evaluate.py

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from network_env import load_config, SCENARIOS

RESULTS = "results"

#the three controllers shown in the comparison graphs, with the label and color used everywhere
SHOWN = [("fixed", "Fixed (original)", "tab:gray"),
         ("fixed_full", "Fixed (full budget)", "tab:blue"),
         ("ppo", "PPO (trained on normal)", "tab:orange")]
SCEN_LABELS = {"normal": "Normal traffic", "urllc_surge": "URLLC surge", "channel_degradation": "Channel degradation"}


def read_csv(name):
    with open(os.path.join(RESULTS, name)) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, name), dpi=150)
    plt.close(fig)
    print("saved", os.path.join(RESULTS, name))


def learning_curve(cfg):
    sel = {r["run"]: r for r in read_csv("model_selection.csv")}
    #file prefix, legend label, color
    runs = [("ppo", "Initial run, 50k steps", "black"),
            ("ppo_a", "Run A, same settings, 200k steps", "tab:green"),
            ("ppo_b", "Run B, lower starting noise", "tab:orange"),
            ("ppo_c", "Run C, lower noise and rescaled actions", "tab:purple")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for name, label, color in runs:
        tr = read_csv(name + "_training.csv")
        ev = read_csv(name + "_eval.csv")
        if int(sel[name]["selected"]):
            label = label + " (selected)"
        #the initial run is drawn thicker because run A repeats it exactly for the first 50k steps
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
    ax2.legend(fontsize=8)
    fig.suptitle("PPO learning curves, normal traffic scenario")
    save(fig, "fig1_ppo_learning_curve.png")


def bar_chart(summary, metric, ylabel, title, fname, fmt):
    #grouped bars, one group per scenario and one bar per controller
    #the bars start at zero and the error bars are one standard deviation over the test seeds
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.26
    x = np.arange(len(SCENARIOS))
    for k, (name, label, color) in enumerate(SHOWN):
        means = []
        stds = []
        for sc in SCENARIOS:
            row = [r for r in summary if r["scenario"] == sc and r["controller"] == name][0]
            means.append(float(row[metric + "_mean"]))
            stds.append(float(row[metric + "_std"]))
        pos = x + (k - 1) * width
        ax.bar(pos, means, width, yerr=stds, capsize=3, color=color, label=label)
        for p, m, s in zip(pos, means, stds):
            ax.text(p, m + s, fmt % m, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([SCEN_LABELS[sc] for sc in SCENARIOS])
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="lower right" if metric != "sla_violation_pct" else "upper right")
    save(fig, fname)


def step_series(steps, scenario, name, key):
    rows = [r for r in steps if r["scenario"] == scenario and r["controller"] == name]
    return [int(r["step"]) for r in rows], [float(r[key]) for r in rows]


def delay_graph(cfg, steps):
    change = cfg["scenarios"]["change_step"]
    fig, ax = plt.subplots(figsize=(9, 5))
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
    ax.legend()
    save(fig, "fig4_surge_urllc_delay.png")


def detail_graph(cfg, steps, scenario, fname):
    #four panels with the step by step behavior around the change
    change = cfg["scenarios"]["change_step"]
    panels = [("urllc_delay_ms", "Average URLLC delay estimate (ms)"),
              ("sla_violation_pct", "URLLC users violating the SLA (%)"),
              ("throughput_mbps", "Network throughput (Mbps)"),
              ("queue_urllc_kbit", "Total URLLC queue (kbit)"),
              ("queue_embb_kbit", "Total eMBB queue (kbit)"),
              ("queue_mmtc_kbit", "Total mMTC queue (kbit)")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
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
    for ax in axes[1]:
        ax.set_xlabel("Simulation step (10 ms each)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(SCEN_LABELS[scenario] + " scenario, mean of 10 test seeds")
    save(fig, fname)


def allocation_graph(cfg, steps):
    #shows what PPO actually did with the resources when the surge started
    change = cfg["scenarios"]["change_step"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    colors = {"urllc": "tab:red", "embb": "tab:blue", "mmtc": "tab:green"}
    names = {"bw": "Bandwidth", "power": "Transmit power", "compute": "Edge compute"}
    for ax, res in zip(axes, ["bw", "power", "compute"]):
        for c in ["urllc", "embb", "mmtc"]:
            x, y = step_series(steps, "urllc_surge", "ppo", res + "_frac_" + c)
            ax.plot(x, [100.0 * v for v in y], color=colors[c], label="PPO " + c)
            x, y = step_series(steps, "urllc_surge", "fixed_full", res + "_frac_" + c)
            ax.plot(x, [100.0 * v for v in y], color=colors[c], linestyle="--", alpha=0.6, label="Fixed (full budget) " + c)
        ax.axvline(change, color="black", linestyle=":")
        ax.set_title(names[res])
        ax.set_xlabel("Simulation step (10 ms each)")
        ax.grid(True)
    axes[0].set_ylabel("Share of the total budget (%)")
    axes[0].set_ylim(0, 100)
    axes[2].legend(fontsize=8)
    fig.suptitle("Resource shares during the URLLC surge, mean of 10 test seeds (surge starts at step %d)" % change)
    save(fig, "fig4c_surge_allocations.png")


def main():
    cfg = load_config()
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


if __name__ == "__main__":
    main()
