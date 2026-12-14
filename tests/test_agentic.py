#tests for the self-evolving agentic controller
#run them from the project folder with  python -m pytest tests

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agentic_controller as ac
from agentic_controller import AgenticController
from memory import OBS_SIZE, ACTION_SIZE
from network_env import NetworkEnv

TOL = 1e-9
MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "models", "ppo_b_normal_best.zip")


@pytest.fixture(scope="module")
def shared_model():
    #load the selected PPO model once for the whole file
    from stable_baselines3 import PPO
    if not os.path.exists(MODEL):
        pytest.skip("trained model not found: " + MODEL)
    return PPO.load(MODEL, device="cpu")


@pytest.fixture
def controller(shared_model):
    ctrl = AgenticController(model=shared_model, use_memory=True)
    ctrl.reset()
    return ctrl


def make_obs(urllc_q=0.0, embb_q=0.0, sla=0.0, can_update=1.0):
    #build a simple observation with the NetworkEnv index layout
    obs = np.zeros(OBS_SIZE, dtype=np.float64)
    obs[0] = 0.5
    obs[1] = 0.5
    obs[3] = urllc_q
    obs[4] = embb_q
    obs[12] = min(urllc_q, 1.0)
    obs[15] = sla
    obs[16:19] = [0.15, 0.60, 0.05]
    obs[19] = can_update
    return obs


def snapshot_params(model):
    return [p.detach().cpu().clone() for p in model.policy.parameters()]


def test_controller_initializes(controller):
    assert controller.model is not None
    assert len(controller.memory) == 0
    assert controller.use_memory is True
    assert controller.fallback.shape == (ACTION_SIZE,)
    assert controller.memory_weight == ac.W_MEMORY
    assert not hasattr(ac, "W_PAST_SLA")


def test_action_shape_and_range(controller):
    env = NetworkEnv()
    obs, _ = env.reset(seed=0)
    action = controller.select_action(obs)
    assert action.shape == (ACTION_SIZE,)
    assert np.all(np.isfinite(action))
    assert np.all(action >= 0.0) and np.all(action <= 1.0)


def test_resource_budgets(controller):
    env = NetworkEnv()
    obs, _ = env.reset(seed=1)
    for _ in range(30):
        action = controller.select_action(obs)
        assert action[0:3].sum() <= 1.0 + TOL
        assert action[3:6].sum() <= 1.0 + TOL
        assert action[6:9].sum() <= 1.0 + TOL
        obs, reward, terminated, truncated, info = env.step(action)
        controller.reflect(reward, info)
        if terminated or truncated:
            break
        assert info["class_bw_hz"].sum() <= env.total_bw * (1 + TOL)
        assert info["class_power_w"].sum() <= env.total_power * (1 + TOL)
        assert info["class_compute_hz"].sum() <= env.cpu_cap * (1 + TOL)


def test_empty_memory_still_acts(controller):
    assert len(controller.memory) == 0
    action = controller.select_action(make_obs(urllc_q=0.2, can_update=1.0))
    assert action.shape == (ACTION_SIZE,)
    assert controller.last_choice in ("ppo", "demand")


def test_memory_based_selection(controller):
    obs = make_obs(urllc_q=1.0, sla=0.5, can_update=1.0)
    good = np.array([0.7, 0.2, 0.1, 0.7, 0.2, 0.1, 0.7, 0.2, 0.1])
    controller.memory.store(obs, good, 20.0, 180.0, 0.002, 0.0, 0.01, 0)
    action = controller.select_action(obs)
    assert np.allclose(action, good, atol=1e-9)
    assert controller.last_choice == "memory"


def test_reflect_stores_outcomes(controller):
    env = NetworkEnv()
    obs, _ = env.reset(seed=2)
    action = controller.select_action(obs)
    assert len(controller.memory) == 0
    next_obs, reward, _, _, info = env.step(action)
    controller.reflect(reward, info, step=0)
    assert len(controller.memory) == 1
    exp = controller.memory.entries[0]
    assert exp["reward"] == reward
    assert exp["throughput_mbps"] == info["throughput_mbps"]
    assert exp["urllc_viol_frac"] == info["urllc_viol_frac"]
    assert np.allclose(exp["obs"], obs)
    #action stored should match what the env applied
    applied = np.concatenate([
        info["class_bw_hz"] / env.total_bw,
        info["class_power_w"] / env.total_power,
        info["class_compute_hz"] / env.cpu_cap,
    ])
    assert np.allclose(exp["action"], applied)


def test_unsuccessful_experience_discouraged(controller):
    #same observation, a bad past outcome should lose to a good past outcome
    obs = make_obs(urllc_q=1.0, sla=0.8, can_update=1.0)
    bad = np.array([0.05, 0.9, 0.05, 0.05, 0.9, 0.05, 0.05, 0.9, 0.05])
    good = np.array([0.65, 0.25, 0.1, 0.65, 0.25, 0.1, 0.65, 0.25, 0.1])
    controller.memory.store(obs, bad, -20.0, 40.0, 0.08, 1.0, 0.02, 0)
    controller.memory.store(obs, good, 20.0, 160.0, 0.002, 0.0, 0.01, 1)
    action = controller.select_action(obs)
    assert np.linalg.norm(action - good) < np.linalg.norm(action - bad)


def test_outcomes_change_selected_action(controller):
    #controlled test where swapping which action has the good outcome changes the choice
    #use allocations far from the demand planner so action-matching does not blur the winner
    obs = make_obs(urllc_q=0.8, sla=0.4, can_update=1.0)
    action_a = np.array([0.1, 0.1, 0.8, 0.1, 0.1, 0.8, 0.1, 0.1, 0.8])
    action_b = np.array([0.1, 0.8, 0.1, 0.1, 0.8, 0.1, 0.1, 0.8, 0.1])

    controller.memory.clear()
    controller.memory.store(obs, action_a, 25.0, 170.0, 0.002, 0.0, 0.01, 0)
    controller.memory.store(obs, action_b, -25.0, 40.0, 0.09, 1.0, 0.02, 1)
    chosen1 = controller.select_action(obs).copy()

    controller.memory.clear()
    controller.last_obs = None
    controller.last_action = None
    controller.memory.store(obs, action_a, -25.0, 40.0, 0.09, 1.0, 0.02, 0)
    controller.memory.store(obs, action_b, 25.0, 170.0, 0.002, 0.0, 0.01, 1)
    chosen2 = controller.select_action(obs).copy()

    assert np.allclose(chosen1, action_a)
    assert np.allclose(chosen2, action_b)
    assert not np.allclose(chosen1, chosen2)


def test_memory_disabled(shared_model):
    ctrl = AgenticController(model=shared_model, use_memory=False)
    ctrl.reset()
    obs = make_obs(urllc_q=1.0, sla=0.5, can_update=1.0)
    good = np.array([0.7, 0.2, 0.1, 0.7, 0.2, 0.1, 0.7, 0.2, 0.1])
    #even if something were stored, disabled memory must ignore it
    ctrl.memory.store(obs, good, 50.0, 180.0, 0.001, 0.0, 0.01, 0)
    action = ctrl.select_action(obs)
    assert ctrl.last_choice in ("ppo", "demand")
    assert not np.allclose(action, good)
    env = NetworkEnv()
    obs2, _ = env.reset(seed=3)
    a2 = ctrl.select_action(obs2)
    _, reward, _, _, info = env.step(a2)
    ctrl.reflect(reward, info)
    #reflect must not grow memory when use_memory is False
    assert len(ctrl.memory) == 1


def test_deterministic_behavior(controller):
    obs = make_obs(urllc_q=0.3, embb_q=0.4, can_update=1.0)
    controller.reset()
    a1 = controller.select_action(obs).copy()
    controller.reset()
    a2 = controller.select_action(obs).copy()
    assert np.array_equal(a1, a2)


def test_reset_clears_state(controller):
    obs = make_obs(can_update=1.0)
    controller.select_action(obs)
    controller.memory.store(obs, controller.fallback, 1.0, 100.0, 0.005, 0.0, 0.01, 0)
    assert len(controller.memory) == 1
    assert controller.last_obs is not None
    controller.reset()
    assert len(controller.memory) == 0
    assert controller.last_obs is None
    assert controller.last_action is None
    assert controller.decision_step == 0


def test_compute_update_interval(controller):
    #when the observation says compute cannot change, keep the previous split
    obs_update = make_obs(can_update=1.0)
    first = controller.select_action(obs_update).copy()
    held = first[6:9].copy()

    obs_hold = make_obs(urllc_q=1.0, sla=1.0, can_update=0.0)
    second = controller.select_action(obs_hold)
    assert np.allclose(second[6:9], held)

    #a real env episode should only change compute on the allowed steps
    controller.reset()
    env = NetworkEnv()
    obs, _ = env.reset(seed=4)
    prev_cp = None
    for t in range(25):
        action = controller.select_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        controller.reflect(reward, info, step=t)
        cp = info["class_compute_hz"].copy()
        if t % env.comp_interval != 0:
            assert np.allclose(cp, prev_cp)
        prev_cp = cp
        if terminated or truncated:
            break


def test_invalid_candidate_fallback(controller):
    perception = controller.perceive(make_obs(can_update=1.0))
    bad = np.array([np.nan] * 9)
    fixed = controller._verify(bad, perception, commit_compute=True)
    assert fixed.shape == (ACTION_SIZE,)
    assert np.all(np.isfinite(fixed))
    assert fixed[0:3].sum() <= 1.0 + TOL
    assert fixed[3:6].sum() <= 1.0 + TOL
    assert fixed[6:9].sum() <= 1.0 + TOL
    #invalid inputs should fall back to the verified baseline allocation
    expected = controller._verify(controller.fallback, perception, commit_compute=False)
    assert np.allclose(fixed, expected)


def test_compatible_with_network_env(controller):
    env = NetworkEnv()
    obs, _ = env.reset(seed=5)
    assert obs.shape == (OBS_SIZE,)
    action = controller.select_action(obs)
    next_obs, reward, terminated, truncated, info = env.step(action)
    assert np.isfinite(reward)
    assert "throughput_mbps" in info
    controller.reflect(reward, info)
    assert next_obs.shape == (OBS_SIZE,)
    assert terminated is False


def test_short_episode_completes(controller):
    env = NetworkEnv()
    obs, _ = env.reset(seed=6)
    done = False
    steps = 0
    while not done:
        action = controller.select_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        controller.reflect(reward, info, step=steps)
        done = terminated or truncated
        steps += 1
    assert steps == env.episode_steps
    assert len(controller.memory) == env.episode_steps


def test_ppo_remains_frozen(controller):
    before = snapshot_params(controller.model)
    env = NetworkEnv()
    obs, _ = env.reset(seed=7)
    for t in range(20):
        action = controller.select_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        controller.reflect(reward, info, step=t)
        if terminated or truncated:
            break
    after = snapshot_params(controller.model)
    assert len(before) == len(after)
    for a, b in zip(before, after):
        assert torch.equal(a, b)


def test_perception_fields(controller):
    obs = make_obs(urllc_q=0.4, embb_q=0.6, sla=0.25, can_update=1.0)
    p = controller.perceive(obs)
    assert np.isclose(p["queues"][0], 0.4)
    assert np.isclose(p["queues"][1], 0.6)
    assert np.isclose(p["sla_viol"], 0.25)
    assert p["can_update_compute"] is True
    assert "arrivals" in p and "channels" in p and "delays" in p


def test_no_redundant_sla_penalty(controller):
    #memory term must use the env reward only, without another -2 * SLA term
    obs = make_obs(urllc_q=0.5, can_update=1.0)
    action = np.array([0.4, 0.5, 0.1, 0.4, 0.5, 0.1, 0.4, 0.5, 0.1])
    perception = controller.perceive(obs)
    base = controller._score(action, perception, hits=[])

    #reward already includes the SLA penalty, so viol=1 must not subtract another 2.0
    hits = [({"obs": obs, "action": action, "reward": -1.5, "urllc_viol_frac": 1.0}, 0.0)]
    scored = controller._score(action, perception, hits=hits)
    expected = base + controller.memory_weight * (-1.5)
    assert np.isclose(scored, expected)
    #old double-penalty formula would have used reward - 2*viol = -3.5
    assert not np.isclose(scored, base + controller.memory_weight * (-3.5))


def test_identical_actions_identical_scores(controller):
    obs = make_obs(urllc_q=0.7, sla=0.2, can_update=1.0)
    action = np.array([0.55, 0.35, 0.1, 0.55, 0.35, 0.1, 0.55, 0.35, 0.1])
    perception = controller.perceive(obs)
    controller.memory.store(obs, action, 1.2, 150.0, 0.003, 0.0, 0.01, 0)
    hits = controller.memory.retrieve(obs, max_distance=controller.max_obs_distance)

    #same verified action must get the same score whether labeled ppo, demand, or memory
    s1 = controller._score(action, perception, hits)
    s2 = controller._score(action.copy(), perception, hits)
    assert s1 == s2
    assert controller._memory_term(action, hits) != 0.0


def test_poor_history_affects_matching_ppo_and_demand(controller):
    obs = make_obs(urllc_q=0.6, embb_q=0.4, can_update=1.0)
    perception = controller.perceive(obs)
    ppo_raw, _ = controller.model.predict(obs.astype(np.float32), deterministic=True)
    ppo_action = controller._verify(ppo_raw, perception, commit_compute=False)
    demand_action = controller._verify(controller._demand_action(perception), perception,
                                       commit_compute=False)

    s_ppo_before = controller._score(ppo_action, perception, hits=[])
    s_dem_before = controller._score(demand_action, perception, hits=[])

    #store a poor outcome for each of those verified actions
    controller.memory.store(obs, ppo_action, -5.0, 40.0, 0.05, 1.0, 0.02, 0)
    controller.memory.store(obs, demand_action, -5.0, 40.0, 0.05, 1.0, 0.02, 1)
    hits = controller.memory.retrieve(obs, max_distance=controller.max_obs_distance)

    s_ppo_after = controller._score(ppo_action, perception, hits)
    s_dem_after = controller._score(demand_action, perception, hits)
    assert s_ppo_after < s_ppo_before
    assert s_dem_after < s_dem_before


def test_good_history_improves_candidate_score(controller):
    obs = make_obs(urllc_q=0.5, can_update=1.0)
    perception = controller.perceive(obs)
    action = np.array([0.5, 0.4, 0.1, 0.5, 0.4, 0.1, 0.5, 0.4, 0.1])
    before = controller._score(action, perception, hits=[])
    controller.memory.store(obs, action, 3.0, 170.0, 0.002, 0.0, 0.01, 0)
    hits = controller.memory.retrieve(obs, max_distance=controller.max_obs_distance)
    after = controller._score(action, perception, hits)
    assert after > before
    assert np.isclose(after, before + controller.memory_weight * 3.0)


def test_unrelated_experiences_ignored(controller):
    obs = make_obs(urllc_q=0.3, can_update=1.0)
    far = make_obs(urllc_q=0.3, can_update=1.0)
    #push the stored observation outside the max distance of 2.0
    far = far.copy()
    far[0:6] = 5.0
    action = np.array([0.3, 0.6, 0.1, 0.3, 0.6, 0.1, 0.3, 0.6, 0.1])
    controller.memory.store(far, action, 50.0, 200.0, 0.001, 0.0, 0.01, 0)

    hits = controller.memory.retrieve(obs, max_distance=controller.max_obs_distance)
    assert hits == []
    perception = controller.perceive(obs)
    base = controller._score(action, perception, hits=[])
    scored = controller._score(action, perception, hits=hits)
    assert scored == base

    #a nearby observation with the same action should still count
    controller.memory.clear()
    controller.memory.store(obs, action, 2.0, 160.0, 0.003, 0.0, 0.01, 0)
    hits = controller.memory.retrieve(obs, max_distance=controller.max_obs_distance)
    assert len(hits) == 1
    assert controller._memory_term(action, hits) > 0.0


def test_identical_obs_stronger_than_distant_positive(controller):
    #with the same reward, distance 0 must count more than a distant match
    action = np.array([0.4, 0.5, 0.1, 0.4, 0.5, 0.1, 0.4, 0.5, 0.1])
    reward = 2.0
    near = [({"action": action, "reward": reward}, 0.0)]
    far = [({"action": action, "reward": reward}, 1.9)]
    near_term = controller._memory_term(action, near)
    far_term = controller._memory_term(action, far)
    assert near_term > far_term
    assert np.isclose(near_term, controller.memory_weight * reward)
    assert np.isclose(far_term, controller.memory_weight * (1.0 / (1.0 + 1.9)) * reward)


def test_distant_negative_smaller_penalty(controller):
    #with the same negative reward, a distant match must give a smaller penalty
    action = np.array([0.35, 0.55, 0.1, 0.35, 0.55, 0.1, 0.35, 0.55, 0.1])
    reward = -2.0
    near = [({"action": action, "reward": reward}, 0.0)]
    far = [({"action": action, "reward": reward}, 1.9)]
    near_term = controller._memory_term(action, near)
    far_term = controller._memory_term(action, far)
    assert near_term < far_term < 0.0
    assert abs(far_term) < abs(near_term)


def test_multiple_matches_similarity_discounted_average(controller):
    #two matches give the average of sim * reward, then times memory_weight
    action = np.array([0.45, 0.45, 0.1, 0.45, 0.45, 0.1, 0.45, 0.45, 0.1])
    hits = [
        ({"action": action, "reward": 2.0}, 0.0),
        ({"action": action, "reward": 2.0}, 1.0),
    ]
    term = controller._memory_term(action, hits)
    expected = controller.memory_weight * (1.0 * 2.0 + 0.5 * 2.0) / 2.0
    assert np.isclose(term, expected)


def test_no_matches_zero_memory_term(controller):
    action = np.array([0.2, 0.7, 0.1, 0.2, 0.7, 0.1, 0.2, 0.7, 0.1])
    assert controller._memory_term(action, hits=[]) == 0.0
    #retrieved experiences whose actions do not match still count as no matches
    other = np.array([0.9, 0.05, 0.05, 0.9, 0.05, 0.05, 0.9, 0.05, 0.05])
    hits = [({"action": other, "reward": 5.0}, 0.0)]
    assert controller._memory_term(action, hits) == 0.0
