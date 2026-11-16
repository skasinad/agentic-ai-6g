
# Self-Evolving Agentic AI for 6G Network Orchestration

### ECE 527 - Fall 2026 | Group 7
University of Massachusetts Amherst

## Project Overview

The goal of this project is to develop an agentic AI controller that can manage network resources in a simulated 6G edge network. As wireless networks become more complex, managing resources efficiently becomes more challenging, especially when different users have different service requirements.

Traditional resource allocation methods usually follow fixed rules or rely on a trained reinforcement learning policy. While these methods can work well under certain network conditions, their performance may decrease when there are unexpected changes in traffic, channel conditions, or service priorities.

For our project, we want to explore whether an agentic AI controller with memory and planning capabilities can handle these changes more effectively. Our approach uses a cache-based memory system where the controller can store previous network conditions and successful strategies. When a similar situation occurs again, the agent can retrieve that information and potentially make a faster decision.

We will compare our proposed controller against a rule-based approach and a conventional Deep Reinforcement Learning (DRL) controller to evaluate if the additional agentic features actually improve network performance.

## 1. Network Scenario

We plan to simulate a simplified 6G edge network using Python. The initial setup will consist of:

- 1 Base Station
- 1 Edge Server
- Approximately 20 users, with the option to vary between 15 and 30
- Three different network service classes

The three service classes are:

**URLLC (Ultra-Reliable Low-Latency Communications):** These users require very low latency and high reliability. The main priority is making sure their delay requirements are satisfied.

**eMBB (Enhanced Mobile Broadband):** This service focuses on providing high data rates and throughput. Users running applications that require a large amount of data would fall into this category.

**mMTC (Massive Machine-Type Communications):** This service involves a large number of connected devices, such as IoT sensors, that generally transmit smaller amounts of data.

All three service classes will share the available network resources. Since these resources are limited, the controller needs to decide how to distribute them while trying to maintain the required quality of service.

## 2. Problem Formulation

The main problem we are trying to solve is how to efficiently allocate network resources when network conditions are constantly changing.

Our controller will focus on three resource allocation decisions:

1. **Bandwidth Allocation:** Determine how much bandwidth should be assigned to different users or service classes.
2. **Transmit Power Allocation:** Adjust transmit power while considering network performance and energy consumption.
3. **Edge Compute Allocation:** Decide how the available edge server processing capacity should be distributed.

The overall objective is to maximize network throughput while keeping URLLC latency within its required limit. At the same time, we want to avoid unnecessary energy and resource consumption.

There are also several constraints that the controller must follow:

- Total bandwidth allocation cannot exceed the available bandwidth.
- Total transmit power must remain within the power budget.
- Edge computing allocations cannot exceed the server's capacity.
- URLLC traffic should meet its specified delay requirement.

We will model changing traffic arrivals and wireless channel conditions so that the controller has to make decisions based on the current network state.

## 3. Proposed AI Architecture

Our proposed approach is a cache-inspired agentic AI controller that combines memory, planning, reinforcement learning, and self-evaluation.

The general workflow is:

Network State → Cache Lookup → Strategy Selection → PPO Resource Allocation → Safety Check → Reflection → Cache Update

The controller will work through the following steps.

### Step 1: Network State Observation

The controller first collects information about the current network conditions. This includes the number of active users, traffic demands, channel conditions, available resources, and current network performance.

This information will be used to determine which resource allocation strategy is appropriate.

### Step 2: Cache Lookup

Before creating a new strategy, the agent checks whether a similar network condition has already been encountered.

Our cache will store information such as:

- Previous network states
- Strategies used in those situations
- Resource allocation decisions
- Performance results
- How recently and successfully a strategy was used

If a similar network state is found, the controller may reuse a previously successful strategy. Otherwise, it will proceed with planning a new one.

We also need to define how similar two network states must be before a cached strategy can be reused.

### Step 3: Planning and Resource Allocation

When the cache does not contain a suitable strategy, the agent will use its planning component to determine how the network resources should be prioritized.

We plan to use Proximal Policy Optimization (PPO) for resource allocation. PPO is a reinforcement learning algorithm that learns which actions produce better rewards through interaction with an environment.

The planning component will help guide the resource allocation process based on the current network conditions and service requirements.

We will also implement a conventional PPO controller separately so that we can compare its performance against our agentic approach.

### Step 4: Safety Verification

Before applying the selected resource allocation, the controller will verify that the proposed decisions do not exceed the available bandwidth, power, or computing resources.

If an allocation violates these constraints, it must be corrected or rejected.

This is necessary because the AI should not be allowed to apply resource allocations that are physically infeasible.

### Step 5: Reflection and Memory Update

After applying an allocation, the agent will evaluate how well the decision performed.

For example, it can check whether URLLC latency improved, whether throughput increased, and if the allocation used too many resources.

Based on the results, the controller can update its cache and adjust which strategies are preferred in future situations.

Through this process, we want the controller to improve how it handles changing network conditions instead of always relying on the same fixed policy.

## 4. Implementation Plan

The project will be implemented in Python. We will divide the development process into several stages.

### Phase 1: Network Simulation

First, we will create the simulation environment that represents our 6G network.

The environment will model user traffic, wireless channel conditions, resource availability, and network performance.

We also need to define how throughput, latency, and energy consumption are calculated. This is important because all three controllers must be evaluated using the same network model.

### Phase 2: Baseline Controllers

Once the simulation is working, we will implement two baseline controllers.

**Rule-Based Controller**

This controller will allocate resources using predefined rules. It gives us a simple reference point for evaluating the AI-based methods.

**Conventional PPO Controller**

This controller will use reinforcement learning to determine resource allocations. It will be trained on the simulation environment and evaluated using the same performance metrics.

### Phase 3: Agentic AI Controller

Next, we will implement our proposed controller.

This involves adding the cache memory, strategy planning, safety checks, and reflection mechanism. PPO will be used as part of the resource allocation process.

A major focus here is making sure that our agentic controller is meaningfully different from conventional PPO, especially in how it responds to changing network conditions.

### Phase 4: Testing and Evaluation

After implementing all three controllers, we will run experiments under different network conditions.

Our planned test scenarios include:

- Normal network traffic with relatively stable conditions
- Increased traffic demand from one or more service classes
- An unexpected change in traffic or service priorities that the controllers have not seen during training

The third scenario is particularly important because we want to measure how quickly each controller can adapt to a new situation.

We will use consistent simulation settings and random seeds to make the comparisons reproducible.

### Phase 5: Analysis and Improvements

After collecting the results, we will compare the performance of all three approaches.

We also plan to perform an ablation experiment where the cache memory is disabled from our agentic controller.

This should help us understand whether the memory component provides a measurable advantage, or if the performance improvements mainly come from PPO itself.

## 5. Performance Metrics

We will evaluate the controllers using the following metrics.

| Metric | What We Want to Measure |
|---|---|
| SLA Violation Rate | How often the network fails to meet URLLC latency requirements |
| Network Throughput | The total amount of data successfully transmitted |
| Energy Efficiency | How efficiently network resources and energy are being used |
| Adaptation Performance | How well the controller responds when network conditions change |
| Decision Latency | How much time the controller takes to make a resource allocation decision |

We will also examine the tradeoff between network performance and computational overhead.

Even if the agentic controller produces better allocations, we still need to determine whether the additional planning and memory operations are worth the extra decision time.

## 6. Research Hypotheses

We want to test two main hypotheses through our simulation.

**Hypothesis 1:** The agentic AI controller will adapt more effectively than fixed rule-based allocation and conventional PPO when unexpected network conditions occur.

**Hypothesis 2:** Using cache-based memory will help reduce repeated planning and improve decision efficiency when the controller encounters similar network situations.

These are our expected outcomes, but the actual results will depend on the experiments. We will evaluate whether the simulation supports these hypotheses.

## 7. Expected Results

By the end of the project, we aim to have a working simulation that allows us to compare three different network resource allocation methods.

The results will be presented through graphs showing:

- Training reward or network utility across episodes
- URLLC SLA violation rates
- Overall network throughput
- Performance before and after an unexpected network change
- Decision latency and computational overhead
- Performance with and without the cache memory

Our main goal is to determine whether the additional planning, memory, and reflection capabilities of agentic AI provide a meaningful advantage over conventional reinforcement learning.

We also want to identify any limitations, particularly situations where the agentic controller may introduce unnecessary computational costs or fail to improve performance.

## 8. Project Timeline

| Milestone | Date |
|---|---|
| Project Proposal | October 15, 2026 |
| Progress Presentation | November 17, 2026 |
| Final Report and Code Submission | December 13, 2026 |
| Final Project Presentation | December 15, 2026 |

## 9. Project Deliverables

The final project will include:

- Python network simulation environment
- Rule-based resource allocation controller
- Conventional PPO controller
- Cache-inspired agentic AI controller
- Experiment configurations and evaluation scripts
- Performance comparison graphs
- Final project report
- Instructions for running and reproducing the experiments

## Simulation Environment (Phase 1 Implementation)

This section describes the network simulation that is implemented so far. PPO and the agentic controller are not implemented yet.

### Files

| File | Purpose |
|---|---|
| `network_env.py` | The `NetworkEnv` Gymnasium environment |
| `run_baseline.py` | Fixed allocation baseline, prints results and saves them under `results/` |
| `config.json` | All simulation parameters, including the random seed |
| `tests/test_network_env.py` | Correctness tests |
| `requirements.txt` | Dependencies with versions |

### How to run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_baseline.py --scenario normal
.venv/bin/python -m pytest tests
```

`--scenario` can be `normal`, `urllc_surge`, or `channel_degradation`. `--seed` overrides the seed in `config.json`.

### Default parameters

| Parameter | Value |
|---|---|
| Users | 4 URLLC, 10 eMBB, 6 mMTC (configurable) |
| Total bandwidth | 120 MHz |
| Total transmit power | 1 W (30 dBm) |
| Edge server capacity | 40e9 CPU cycles/s |
| CPU cycles per bit | URLLC 500, eMBB 100, mMTC 200 |
| Noise | -174 dBm/Hz plus a 7 dB noise figure |
| Step length / episode length | 10 ms / 200 steps |
| Compute update interval | every 10 steps |
| URLLC delay target | 10 ms |

These are starting values that we chose so the network is loaded but not hopeless. They are not taken from a standard or from the WirelessAgent paper, and they may change after PPO testing.

### Actions and observations

The action is 9 numbers between 0 and 1. The first three are bandwidth fractions for URLLC, eMBB, and mMTC, the next three are power fractions, and the last three are edge compute fractions. If the three fractions of a resource add up to more than 1, they are divided by their sum. If they add up to 1 or less they are used as they are, so a controller can leave resources unused.

The compute fractions are only applied on steps 0, 10, 20, and so on. On other steps the compute part of the action is ignored and the last compute split is kept.

The observation has 22 values: arrivals last step per class (3), queue sizes per class (3), average channel gain per class (3), throughput last step per class (3), average delay last step per class (3), URLLC violation fraction (1), current compute split (3), a flag that is 1 when the next action is allowed to change compute (1), time until the next compute update (1), and energy used last step (1). Everything is normalized and clipped to the range 0 to 5. The controller only sees measured values, so it is not told when a scenario change is coming.

### Channel and throughput

Each user gets a random distance from the base station between 50 m and 400 m at reset. The channel gain is

`gain_dB = -(128.1 + 37.6 * log10(d_km) + shadowing_dB + extra_loss_dB)`

Shadowing is log-normal with a 6 dB standard deviation and it changes slowly over time using a first-order autoregressive update with correlation 0.95 per step. There is no fast fading, interference, or mobility.

Within a class, bandwidth and power are split equally between the active users. A user is active when it has data in its queue. The rate of a user is

`R = B * log2(1 + SNR)`, with `SNR = P * gain / (N0 * NF * B)`

where `B` and `P` are the user's share of bandwidth (Hz) and power (W), and `N0 * NF` is the noise density in W/Hz. If `B` or `P` is zero the rate is zero. This is the ideal Shannon rate, not a real physical layer with coding and modulation limits.

### Traffic

Each step, each user is switched on with a probability `active_prob`, and if it is on it generates a Poisson number of fixed-size packets.

| Class | Packet size | Mean packets per step | On probability | Mean rate per user |
|---|---|---|---|---|
| URLLC | 1000 bits | 10 | 1.0 | 1 Mbps |
| eMBB | 12000 bits | 15 | 1.0 | 18 Mbps |
| mMTC | 1000 bits | 2 | 0.2 | 0.04 Mbps |

Arrivals go into a per-user queue. Whatever is not served in a step stays in the queue. The queues have no size limit and no packets are dropped.

### Edge computing

A class with compute allocation `C` cycles/s can process `C * dt / cycles_per_bit` bits in one step. We assume every bit has to be both transmitted and processed in the same step to count as served. So for each user

`served = min(queue, radio_capacity, compute_share)`

The class compute capacity is shared between its users in proportion to how much each one could send over the air. This is a simplification. A real system would have separate radio and compute queues, and the two stages would add delay one after the other. We combined them into one bottleneck to keep the model easy to follow.

### Latency

The delay of a user is estimated as

`delay = fixed_delay + queue / service_rate`

where `queue` is the backlog including this step's arrivals, `service_rate` is the smaller of the radio and compute capacity in bits/s, and `fixed_delay` is 1 ms. This is the time needed to drain the current backlog at the current service rate. It is a simplified estimate and not an exact packet-level end-to-end delay. The estimate is capped at 100 ms so it stays finite when a user gets no service at all, which means the reported average URLLC delay saturates at 100 ms under heavy overload.

A URLLC user violates the SLA in a step if its delay estimate is above 10 ms. We report the average URLLC delay and the fraction of URLLC users in violation.

### Energy

`energy = transmit_power_used * dt + cycles_processed * energy_per_cycle`

Transmit power counts only for classes that had an active user and a nonzero band in that step. CPU energy counts only for cycles that actually processed data. Energy efficiency is total bits served divided by total energy.

The default `energy_per_cycle` is 2e-11 J. We picked this value so that a fully loaded server costs about the same energy per step (8 mJ) as full transmit power (10 mJ), which makes both parts matter in the tradeoff. A real server would use much more energy per cycle, so this number should not be read as a hardware measurement.

### Reward

`reward = 1.0 * throughput_term - 2.0 * sla_term - 0.2 * energy_term - 0.5 * queue_term`

- `throughput_term` is bits served divided by the average offered load per step, so it is about 1 when the network keeps up with demand.
- `sla_term` is the fraction of URLLC users above the delay target, from 0 to 1.
- `energy_term` is energy used divided by the most energy a step can cost, from 0 to 1.
- `queue_term` is the total queue divided by 10 steps worth of average traffic, capped at 1.

All terms are unitless and roughly between 0 and 1, so the weights show the priorities directly. The SLA weight is the largest because URLLC delay is our main constraint. The energy weight is kept small on purpose. If it were close to the throughput weight, the best policy would be to switch everything off. These weights are a starting point and will be tuned when we train PPO.

### Scenarios

- `normal` uses the default traffic and channel model.
- `urllc_surge` multiplies the URLLC packet rate by 4 starting at step 100.
- `channel_degradation` adds 10 dB of extra loss to a random half of the users starting at step 100.

### Fixed baseline results (seed 42)

The baseline always uses bandwidth and power fractions of 0.15 / 0.75 / 0.05 and compute fractions of 0.15 / 0.60 / 0.05 for URLLC / eMBB / mMTC.

| Scenario | Avg throughput (Mbps) | Avg URLLC delay (ms) | URLLC SLA violation rate | Total energy (J) | Energy efficiency (Mbit/J) |
|---|---|---|---|---|---|
| normal | 176.15 | 4.31 | 0.0 % | 2.635 | 133.7 |
| urllc_surge | 172.83 | 41.58 | 50.0 % | 2.690 | 128.5 |
| channel_degradation | 155.67 | 6.37 | 5.9 % | 2.553 | 122.0 |

### Tests

`tests/test_network_env.py` has 16 tests covering a full episode, the Gymnasium interface, the Stable-Baselines3 environment checker, the three resource budgets, nonnegative and finite values, reproducibility with a seed, the traffic surge, and the effect of a worse channel. The SB3 checker passes with one warning that recommends an action range of -1 to 1. We kept 0 to 1 because the actions are resource fractions.

### Libraries

| Library | Version |
|---|---|
| Python | 3.14 |
| numpy | 2.5.4 |
| gymnasium | 1.4.0 |
| stable-baselines3 | 2.9.2 |
| matplotlib | 3.11.2 |
| torch (installed with stable-baselines3) | 2.15.0 |
| pytest | 9.2.0 |

## Conventional PPO Controller (Phase 2, Part 1)

This section covers the first part of the PPO work. It is a plain PPO baseline with no memory, planning, or LLM component, so that we can compare it fairly with the agentic controller later.

### How PPO interacts with the network

PPO (Proximal Policy Optimization) learns by trial and error. We use the implementation from Stable-Baselines3 with its standard `MlpPolicy`, which is a small fully connected neural network. Every 10 ms step works like this.

- **State.** PPO reads the 22 observation values from `NetworkEnv` (arrivals, queues, channel quality, last step's throughput and delay, the current compute split, and the compute update flag).
- **Action.** The network outputs 9 numbers between 0 and 1, the bandwidth, power, and compute fractions for URLLC, eMBB, and mMTC. These go through the same budget checks in `NetworkEnv.step()` as every other controller, so PPO cannot exceed a resource budget.
- **Reward.** The environment returns the reward described above (throughput minus penalties for URLLC violations, energy, and queues).

PPO collects 1024 steps of experience with its current policy, then updates the neural network so that actions which led to higher reward become more likely, and repeats. During training the actions include random exploration noise. During evaluation we use the deterministic action (the mean of the policy) instead.

### Training setup

| Setting | Value |
|---|---|
| Scenario | normal |
| Policy | MlpPolicy |
| Learning rate | 0.0003 |
| Discount factor gamma | 0.99 |
| Rollout steps | 1024 |
| Batch size | 64 |
| Epochs per update | 10 |
| Seed | 42 |
| Device | CPU |
| Training timesteps | 50,176 (250 episodes) |

These are in the `ppo` block of `config.json`. Stable-Baselines3 always finishes a full rollout, so asking for 50,000 timesteps gives 49 rollouts of 1024 steps. No hyperparameter tuning has been done yet.

```bash
.venv/bin/python train_ppo.py
```

`train_ppo.py` trains the model, saves it to `models/ppo_normal.zip`, loads it again, and runs one evaluation episode. Every 5000 training steps it also evaluates the current policy on a separate environment using seeds 1042, 1043, and 1044, which training never uses.

| Output | Content |
|---|---|
| `models/ppo_normal.zip` | Trained model |
| `results/ppo_training.csv` | Reward of every training episode and the average of the last 10 episodes |
| `results/ppo_eval.csv` | Periodic evaluation reward, throughput, URLLC delay, violation rate, and energy |
| `results/ppo_training.png` | Training graph |

### Initial results

Training took about 32 seconds. The average training episode reward went from about -465 over the first 10 episodes to about +30 over the last 10. The evaluation reward went from -101 at 5,000 steps to +76 at 50,000 steps.

One evaluation episode with the saved and reloaded model (seed 1042) gave

| Metric | Value |
|---|---|
| Episode reward | 76.81 |
| Average throughput | 171.40 Mbps |
| Average URLLC delay | 1.99 ms |
| URLLC SLA violation rate | 0.0 % |
| Total energy | 2.741 J |

This is an initial training run, not a finished model. The reward was still rising when training stopped, and on the same seed the fixed baseline still scores higher (reward about 150). The full comparison, tuning, and the surge and degradation scenarios are the next task.

### Notes for the comparison

- **The fixed baseline leaves capacity unused.** It allocates 95 % of bandwidth, 95 % of power, and 80 % of compute. PPO is free to use 100 %. We left the baseline results unchanged for now, but the comparison should account for this, for example by also running a fixed controller that uses the full budgets.
- **Training and evaluation rewards are not the same thing.** Training rewards include exploration noise, so they are lower than the deterministic evaluation rewards at the same point in training.
- **Reward check.** A controller that uses no resources gets about -498 per episode, compared with +120 for the fixed baseline, so PPO cannot score well by saving energy. The energy term can change the reward by at most 40 per episode.
- **Delay cap.** The 100 ms cap on the delay estimate does not enter the reward, because the reward only uses whether each URLLC user is above the 10 ms target. How bad an overload is shows up through the queue term and the lost throughput. Two limits remain. The queue term stops growing once the total queue is above 10 steps of traffic, and URLLC queues are a small part of that total. We did not change this because PPO trained fine in the normal scenario, but it may matter for the surge scenario.
- **Action range.** Actions are between 0 and 1, and Stable-Baselines3 clips the policy output into that range. The trained policy currently pushes several outputs to the limit of 1 and relies on the environment to scale them down. It works, but it is something to look at during tuning.

### PPO tests

`tests/test_ppo.py` has 9 tests that run a short training and check that PPO initializes, trains, predicts 9 valid action values, respects the resource budgets, saves and loads, completes an episode after loading, and produces only finite values. Together with the environment tests there are 25 tests.

## PPO Evaluation (Phase 2, Part 2)

This section summarizes the longer PPO training and the comparison with the fixed controllers. The full write-up with all tables is in `results/midreview_summary.md`.

### Training configurations

All runs use the normal scenario, seed 42, and the hyperparameters listed in the previous section. Each run is about 200,000 timesteps and is defined under `ppo_runs` in `config.json`.

| Run | Change | Purpose | Best validation reward |
|---|---|---|---|
| Initial | 50,176 steps | First model from Part 1 | 75.7 |
| `ppo_a` | Same settings, 200,704 steps | Check whether more training is enough | 82.8 |
| `ppo_b` | `log_std_init = -1` | Start with less exploration noise so fewer actions get clipped at 0 and 1 | 128.2 |
| `ppo_c` | `ppo_b` plus actions rescaled from -1 to 1 | Start from a 50 % allocation instead of 0 | 117.2 |

The validation reward is the average over seeds 1042 to 1044 with deterministic actions. The policy with the best validation reward during each run is saved as `models/<run>_normal_best.zip`. `evaluate.py` picks the run with the highest validation reward, which is `ppo_b`. The initial model is still in `models/ppo_normal.zip`.

The initial model was behind the fixed controller because its URLLC and eMBB outputs were stuck above the action limit of 1. After clipping, URLLC got about 47 % of the bandwidth and eMBB lost throughput. More training alone (`ppo_a`) did not fix it. Starting with less exploration noise did.

```bash
.venv/bin/python train_ppo.py --run ppo_b
.venv/bin/python evaluate.py
.venv/bin/python make_graphs.py
```

### Comparison setup

- Three controllers. The original fixed controller, a full-budget fixed controller with the same proportions scaled to use 100 % of each resource, and PPO (`ppo_b`).
- Three scenarios. Normal, URLLC surge, and channel degradation.
- Ten test seeds, 3000 to 3009, which were not used for training or model selection. The same seed gives every controller the same traffic and channel.
- Metrics. Throughput, URLLC delay, URLLC SLA violation rate, energy, energy efficiency, episode reward, final queue sizes, and decision time per action.

### Main results (mean over 10 test seeds)

| Scenario | Controller | Throughput (Mbps) | URLLC delay (ms) | SLA violation (%) | Efficiency (Mbit/J) | Reward |
|---|---|---|---|---|---|---|
| Normal | Fixed (original) | 178.7 | 4.53 | 0.7 | 135.0 | 119.1 |
| Normal | Fixed (full budget) | 179.5 | 3.88 | 0.6 | 130.6 | 123.4 |
| Normal | PPO | 175.3 | 2.30 | 0.1 | 139.5 | 104.7 |
| URLLC surge | Fixed (original) | 180.2 | 40.66 | 50.6 | 132.6 | -88.0 |
| URLLC surge | Fixed (full budget) | 182.7 | 22.82 | 50.0 | 128.2 | -77.3 |
| URLLC surge | PPO | 169.9 | 4.20 | 0.4 | 124.4 | 85.1 |
| Channel degradation | Fixed (original) | 167.1 | 8.80 | 7.5 | 128.4 | 66.0 |
| Channel degradation | Fixed (full budget) | 168.3 | 7.96 | 7.2 | 124.4 | 70.3 |
| Channel degradation | PPO | 161.6 | 3.48 | 3.3 | 131.5 | 68.8 |

PPO is behind the fixed controllers in normal traffic, far ahead in the URLLC surge, and about equal in channel degradation. Standard deviations, queue sizes, and the before and after windows of the adaptation experiment are in `results/midreview_summary.md` and the CSV files.

Decision time was about 0.067 ms per action for PPO and about 0.00004 ms for the fixed controllers on our laptop. These values depend on the computer.

### Known limitations

- PPO gives mMTC no bandwidth, so mMTC traffic is not served. The reward does not notice because mMTC is about 0.1 % of the traffic.
- During the surge PPO moves power to URLLC but also leaves about a quarter of the bandwidth unused, which hurts eMBB.
- Each configuration was trained once with a single seed, and `ppo_b` was still improving when training stopped.

### Evaluation tests

`tests/test_evaluation.py` adds 10 tests. They check the full-budget controller, that all controllers get identical traffic for the same seed, that PPO respects the budgets in all three scenarios, that the summary CSV matches the per-episode data, and that the window averages match the step data. There are 35 tests in total.

## 10. References

T. Jingwen et al., "WirelessAgent: Large language model agents for intelligent wireless networks," China Communications, vol. 23, no. 3, pp. 265-285, March 2026.

This paper will serve as our primary technical reference for developing the agentic AI architecture. We will also document any additional libraries, frameworks, or external code used during implementation.

### References used for the simulation environment

- WirelessAgent paper, https://arxiv.org/abs/2505.01074, and its repository, https://github.com/jwentong/WirelessAgent_R1. We used the general idea of slicing bandwidth between service types based on channel quality and Shannon rates. No code or parameter values were copied from the repository.
- Gymnasium documentation, "Create a Custom Environment", https://gymnasium.farama.org/introduction/create_custom_env/. Used for the structure of `reset()`, `step()`, and the spaces.
- Stable-Baselines3 environment checker, https://stable-baselines3.readthedocs.io/en/master/common/env_checker.html. Used to check the environment.
- 3GPP TR 36.814, "Further advancements for E-UTRA physical layer aspects", Annex A.2, https://www.3gpp.org/ftp/Specs/archive/36_series/36.814/. Source of the macro cell path loss formula `128.1 + 37.6 * log10(d_km)`.
- Stable-Baselines3 PPO documentation, https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html. Used for the PPO model, its hyperparameters, and saving and loading.
- Stable-Baselines3 callbacks documentation, https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html. Used for the evaluation callback in `train_ppo.py`.
- Stable-Baselines3 Monitor wrapper, https://stable-baselines3.readthedocs.io/en/master/common/monitor.html. Used to record training episode rewards.
- Stable-Baselines3 custom policy documentation, https://stable-baselines3.readthedocs.io/en/master/guide/custom_policy.html. Used for the `log_std_init` policy setting.
- Stable-Baselines3 reinforcement learning tips, https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html. Source of the advice to rescale actions to the range -1 to 1, which we tested in run `ppo_c`.
- Gymnasium `ActionWrapper`, https://gymnasium.farama.org/api/wrappers/action_wrappers/. Used for the small action rescaling wrapper in `train_ppo.py`.
