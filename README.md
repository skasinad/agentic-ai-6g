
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

## 10. References

T. Jingwen et al., "WirelessAgent: Large language model agents for intelligent wireless networks," China Communications, vol. 23, no. 3, pp. 265-285, March 2026.

This paper will serve as our primary technical reference for developing the agentic AI architecture. We will also document any additional libraries, frameworks, or external code used during implementation.
