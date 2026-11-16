# Mid-Review Summary (November 16, 2026)

ECE 527, Group 7, "Self-Evolving Agentic AI for 6G Network Orchestration"

All numbers below come from the CSV files in this folder. They can be reproduced with
`train_ppo.py`, `evaluate.py`, and `make_graphs.py`.

## What we implemented

- A Gymnasium simulation of a 6G edge network with one base station, one edge server, and 20 users (4 URLLC, 10 eMBB, 6 mMTC). The controller splits bandwidth, transmit power, and edge compute between the three classes every 10 ms.
- A fixed rule-based controller that always uses the same split.
- A conventional PPO controller (Stable-Baselines3, `MlpPolicy`).
- An evaluation script that runs all controllers on the same seeds and scenarios.

The agentic AI controller (cache memory, planning, reflection) is **not implemented yet**. That is the next part of the project.

## How PPO was trained

PPO was trained only on the normal traffic scenario with seed 42. Every 5,000 steps the policy was tested on three validation seeds (1042 to 1044) with deterministic actions, and the best validation policy was saved.

We tried three training configurations of about 200,000 timesteps each.

| Run | Change from the initial settings | Best validation reward |
|---|---|---|
| Initial | 50,176 steps, default settings | 75.7 |
| A | Same settings, 200,704 steps | 82.8 |
| B | Lower starting exploration noise (`log_std_init = -1`) | **128.2** |
| C | Run B plus actions rescaled from the range -1 to 1 | 117.2 |
| Fixed (original) on the same seeds | | 148.1 |
| Fixed (full budget) on the same seeds | | 151.4 |

Run B was selected because it had the best validation reward. The selection did not use the test seeds or the surge and degradation scenarios. Run B took 77 seconds for 200,704 timesteps (1,003 episodes) on a laptop CPU, including the periodic validation.

### Why the initial PPO model was behind

We looked at the actions of the initial model. Its URLLC bandwidth and power outputs were above the limit of 1 on every step, and the eMBB outputs were close to 1 as well. After clipping and normalizing, URLLC and eMBB each got about 47 % of the bandwidth, even though URLLC only carries about 2 % of the traffic. URLLC delay was very low (2 ms) but eMBB lost throughput and its queue grew, which is where the reward was lost.

The reason is the exploration noise. PPO started with a noise standard deviation of 1 on actions that are limited to 0 to 1, so many sampled actions were clipped. Once an output is far above 1, almost every sample gets clipped to the same value and PPO stops learning about that output. Run A shows this. With four times more training it stayed stuck at about 83. Lowering the starting noise (run B) fixed most of it.

## Scenarios and test setup

- **Normal traffic**
- **URLLC surge**, URLLC traffic becomes 4 times larger at step 100
- **Channel degradation**, a random half of the users lose 10 dB at step 100

Each controller ran 10 episodes per scenario on test seeds 3000 to 3009, which were never used for training or model selection. With the same seed, every controller sees exactly the same traffic and channel.

Controllers compared

- **Fixed (original)** uses 95 % of bandwidth, 95 % of power, and 80 % of compute.
- **Fixed (full budget)** uses the same proportions scaled up to 100 % of every resource.
- **PPO** is run B, trained only on the normal scenario.

## Results (mean ± standard deviation over 10 test seeds)

| Scenario | Controller | Throughput (Mbps) | URLLC delay (ms) | SLA violation (%) | Energy (J) | Efficiency (Mbit/J) | Episode reward |
|---|---|---|---|---|---|---|---|
| Normal | Fixed (original) | 178.7 ± 3.7 | 4.53 ± 0.30 | 0.7 ± 1.0 | 2.648 ± 0.016 | 135.0 ± 2.0 | 119.1 ± 21.5 |
| Normal | Fixed (full budget) | 179.5 ± 3.4 | 3.88 ± 0.29 | 0.6 ± 0.9 | 2.749 ± 0.015 | 130.6 ± 1.8 | 123.4 ± 20.3 |
| Normal | PPO | 175.3 ± 5.3 | 2.30 ± 0.15 | 0.1 ± 0.3 | 2.513 ± 0.032 | 139.5 ± 2.5 | 104.7 ± 25.9 |
| URLLC surge | Fixed (original) | 180.2 ± 4.4 | 40.66 ± 4.26 | 50.6 ± 0.8 | 2.718 ± 0.018 | 132.6 ± 2.4 | -88.0 ± 17.9 |
| URLLC surge | Fixed (full budget) | 182.7 ± 4.3 | 22.82 ± 2.11 | 50.0 ± 1.3 | 2.849 ± 0.017 | 128.2 ± 2.2 | -77.3 ± 18.1 |
| URLLC surge | PPO | 169.9 ± 4.5 | 4.20 ± 0.20 | 0.4 ± 0.5 | 2.732 ± 0.020 | 124.4 ± 2.4 | 85.1 ± 18.2 |
| Channel degradation | Fixed (original) | 167.1 ± 8.2 | 8.80 ± 3.92 | 7.5 ± 5.5 | 2.602 ± 0.033 | 128.4 ± 4.6 | 66.0 ± 30.1 |
| Channel degradation | Fixed (full budget) | 168.3 ± 8.1 | 7.96 ± 3.83 | 7.2 ± 5.3 | 2.705 ± 0.033 | 124.4 ± 4.5 | 70.3 ± 29.2 |
| Channel degradation | PPO | 161.6 ± 9.0 | 3.48 ± 1.33 | 3.3 ± 2.9 | 2.457 ± 0.047 | 131.5 ± 4.9 | 68.8 ± 28.0 |

Final queue sizes (mean, kbit)

| Scenario | Controller | URLLC | eMBB | mMTC |
|---|---|---|---|---|
| Normal | Fixed (original) | 0 | 11,577 | 0 |
| Normal | Fixed (full budget) | 0 | 9,906 | 0 |
| Normal | PPO | 0 | 17,890 | 466 |
| URLLC surge | Fixed (original) | 3,987 | 15,455 | 0 |
| URLLC surge | Fixed (full budget) | 1,050 | 13,417 | 0 |
| URLLC surge | PPO | 0 | 39,575 | 462 |
| Channel degradation | Fixed (original) | 71 | 34,642 | 0 |
| Channel degradation | Fixed (full budget) | 61 | 32,264 | 0 |
| Channel degradation | PPO | 6 | 45,369 | 460 |

Before and after tuning, on the same test seeds, the initial PPO model had reward 75.2 (normal), 74.2 (surge), and 55.2 (degradation). The tuned model has 104.7, 85.1, and 68.8.

Decision time per action was about 0.067 ms for PPO and about 0.00004 ms for the fixed controllers, which only return a stored array. These times depend on the computer. They were measured around the action selection only, not the simulation step.

## Adaptation to the URLLC surge

Averages over the 10 test seeds for three windows around the change at step 100.

| Controller | Window (steps) | URLLC delay (ms) | SLA violation (%) | Throughput (Mbps) | URLLC queue (kbit) |
|---|---|---|---|---|---|
| Fixed (original) | Before, 80–99 | 4.43 | 0.0 | 179.8 | 0 |
| Fixed (original) | Right after, 100–119 | 46.18 | 100.0 | 185.0 | 429 |
| Fixed (original) | Later, 150–199 | 87.70 | 100.0 | 186.5 | 3,016 |
| Fixed (full budget) | Before, 80–99 | 3.77 | 0.0 | 180.8 | 0 |
| Fixed (full budget) | Right after, 100–119 | 20.78 | 96.1 | 188.4 | 131 |
| Fixed (full budget) | Later, 150–199 | 52.43 | 99.7 | 190.6 | 801 |
| PPO | Before, 80–99 | 2.28 | 0.0 | 173.8 | 0 |
| PPO | Right after, 100–119 | 6.30 | 1.2 | 164.7 | 1 |
| PPO | Later, 150–199 | 5.95 | 0.6 | 172.5 | 0 |

The delay estimate is capped at 100 ms per user, so the fixed controller numbers after the surge understate how bad the backlog really is. The growing URLLC queue shows it more clearly.

What PPO actually did when the surge started (resource shares, see `fig4c_surge_allocations.png`)

- It moved transmit power to URLLC, from 28 % before the surge to 67 % right after.
- It already gave URLLC more than the fixed controllers before the surge (27 % of bandwidth and 42 % of compute, compared with about 16 % and 19 %). So part of its good surge result is that it was over-provisioned for URLLC from the start, not only that it reacted.
- It also dropped the eMBB bandwidth from 72 % to about 50 % and left roughly a quarter of the bandwidth unused. That does not help anyone. PPO never saw a surge in training, so this part of its reaction is not sensible, and it is why its eMBB queue grows to about 39,600 kbit.

For channel degradation the picture is weaker. PPO kept URLLC violations lower than the fixed controllers (5.9 % against about 10 % right after the change, 8.4 % against about 18 % later) but lost more throughput (about 151 Mbps against about 160 Mbps later).

## Did PPO outperform fixed allocation?

It depends on the scenario.

- **Normal traffic, no.** PPO has lower reward than both fixed controllers (104.7 against 119.1 and 123.4) and lost on all 10 test seeds against the full-budget controller. It has slightly lower throughput and a larger eMBB queue. It does have lower URLLC delay and the best energy efficiency.
- **URLLC surge, yes, clearly.** PPO kept SLA violations at 0.4 % while both fixed controllers were at about 50 % (100 % after the surge starts). PPO won on all 10 seeds.
- **Channel degradation, about equal.** Reward is 68.8 for PPO against 66.0 and 70.3, well inside the seed-to-seed variation. PPO won on 5 of 10 seeds against the full-budget controller.

The full-budget fixed controller is only slightly better than the original one, so unused resources were not the main reason for the differences.

## Limitations

- **PPO starves mMTC.** It gives mMTC zero bandwidth, so almost none of the mMTC traffic is served (the final mMTC queue of about 466 kbit is nearly everything that arrived). mMTC is only about 0.1 % of the traffic, so the reward barely notices. The reward has no per-class fairness or minimum service term.
- **Part of PPO's energy saving comes from this.** It assigns about 15 % of the power to mMTC, which has no bandwidth, so that power is never transmitted.
- **PPO is still behind the fixed controller in the normal scenario.** The validation reward of run B was still rising at 200,000 steps, so it is probably not fully trained. We limited ourselves to three configurations and did not tune further.
- **One training seed.** Each configuration was trained once with seed 42, so we do not know how much the results vary between training runs.
- **The fixed controller was hand-picked for the normal scenario** and it is a strong baseline there. A fixed split tuned for the surge would do better in the surge and worse in normal traffic.
- **Simplified simulator.** Shannon rates, no interference or mobility, a combined radio and compute bottleneck, and a delay estimate that is capped at 100 ms. The absolute numbers should not be read as real network performance.
- **Reward weights are initial guesses.** The SLA term only counts whether a user is above 10 ms, not by how much.
- **Decision times are tiny for both controllers** and were measured on one laptop. They will matter more when the agentic controller adds cache lookups and planning.

## What remains

- The agentic AI controller with cache memory, strategy selection, a safety check, and reflection, built on top of PPO.
- Comparison of all three controllers (fixed, PPO, agentic) on the same test seeds and scenarios, including decision time overhead.
- The ablation with the cache memory turned off.
- Possibly a per-class service term in the reward so mMTC is not ignored, and more PPO training seeds.

## Files

| File | Content |
|---|---|
| `comparison_summary.csv` | Mean and std of every metric per scenario and controller |
| `comparison_episodes.csv` | One row per scenario, controller, and seed |
| `adaptation_steps.csv` | Step by step metrics and resource shares, averaged over the test seeds |
| `adaptation_windows.csv` | Averages for the three windows around step 100 |
| `model_selection.csv` | Validation reward of each PPO run and the fixed controllers |
| `ppo_training.csv`, `ppo_eval.csv` | Initial 50k run |
| `ppo_a_*`, `ppo_b_*`, `ppo_c_*` | The three 200k runs |
| `fig1_ppo_learning_curve.png` | Graph 1, learning curves of all runs |
| `fig2_throughput.png` | Graph 2, average throughput |
| `fig3_sla_violation.png` | Graph 3, URLLC SLA violation rate |
| `fig4_surge_urllc_delay.png` | Graph 4, URLLC delay around the surge |
| `fig4b_surge_detail.png` | Delay, violations, throughput, and queues around the surge |
| `fig4c_surge_allocations.png` | Resource shares of PPO and the full-budget controller during the surge |
| `fig5_energy_efficiency.png` | Graph 5, energy efficiency |
| `fig6_degradation_detail.png` | Same detail panels for channel degradation |
