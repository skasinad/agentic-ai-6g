#tests for the cache-based experience memory
#run them from the project folder with  python -m pytest tests

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memory import ExperienceMemory, OBS_SIZE, ACTION_SIZE
from network_env import NetworkEnv
from run_baseline import fixed_action


def make_obs(fill=0.0):
    return np.full(OBS_SIZE, fill, dtype=np.float64)


def make_action(fill=0.1):
    return np.full(ACTION_SIZE, fill, dtype=np.float64)


def store_one(mem, obs, action=None, reward=1.0, thr=100.0, delay=0.005,
              viol=0.0, energy=0.01, step=0):
    if action is None:
        action = make_action()
    mem.store(obs, action, reward, thr, delay, viol, energy, step)


def test_empty_memory():
    mem = ExperienceMemory()
    assert len(mem) == 0
    assert mem.retrieve(make_obs()) == []


def test_store_increases_size():
    mem = ExperienceMemory()
    store_one(mem, make_obs(0.1), step=0)
    store_one(mem, make_obs(0.2), step=1)
    assert len(mem) == 2


def test_retrieve_identical_observation():
    mem = ExperienceMemory()
    obs = make_obs(0.5)
    action = make_action(0.2)
    store_one(mem, obs, action=action, reward=3.0, thr=170.0, delay=0.004,
              viol=0.0, energy=0.012, step=7)
    hits = mem.retrieve(obs)
    assert len(hits) == 1
    exp, dist = hits[0]
    assert dist == 0.0
    assert exp["reward"] == 3.0
    assert exp["throughput_mbps"] == 170.0
    assert exp["urllc_delay_s"] == 0.004
    assert exp["urllc_viol_frac"] == 0.0
    assert exp["energy_j"] == 0.012
    assert exp["step"] == 7
    assert np.array_equal(exp["action"], action)


def test_retrieve_similar_observations():
    mem = ExperienceMemory()
    #three nearby observations and one far away
    store_one(mem, make_obs(0.0), reward=1.0, step=0)
    store_one(mem, make_obs(0.1), reward=2.0, step=1)
    store_one(mem, make_obs(0.2), reward=3.0, step=2)
    store_one(mem, make_obs(5.0), reward=99.0, step=3)
    hits = mem.retrieve(make_obs(0.05), k=3)
    assert len(hits) == 3
    rewards = [e["reward"] for e, _ in hits]
    #the far observation should not be among the three closest
    assert 99.0 not in rewards


def test_distance_ordering():
    mem = ExperienceMemory()
    store_one(mem, make_obs(1.0), reward=1.0, step=0)
    store_one(mem, make_obs(3.0), reward=3.0, step=1)
    store_one(mem, make_obs(2.0), reward=2.0, step=2)
    query = make_obs(0.0)
    hits = mem.retrieve(query, k=3)
    distances = [d for _, d in hits]
    assert distances == sorted(distances)
    #closest should be fill=1.0, then 2.0, then 3.0
    assert [e["reward"] for e, _ in hits] == [1.0, 2.0, 3.0]
    #check Euclidean distance against a direct calculation
    expected = np.linalg.norm(query - make_obs(1.0))
    assert np.isclose(hits[0][1], expected)


def test_top_k_default_and_override():
    mem = ExperienceMemory(top_k=5)
    for i in range(10):
        store_one(mem, make_obs(i * 0.1), reward=float(i), step=i)
    assert len(mem.retrieve(make_obs())) == 5
    assert len(mem.retrieve(make_obs(), k=3)) == 3
    #asking for more than what is stored just returns everything
    small = ExperienceMemory()
    store_one(small, make_obs(0.0), step=0)
    store_one(small, make_obs(1.0), step=1)
    assert len(small.retrieve(make_obs(), k=5)) == 2


def test_fifo_replacement():
    mem = ExperienceMemory(capacity=3)
    for i in range(3):
        store_one(mem, make_obs(float(i)), reward=float(i), step=i)
    assert len(mem) == 3
    store_one(mem, make_obs(9.0), reward=9.0, step=9)
    assert len(mem) == 3
    rewards = [e["reward"] for e in mem.entries]
    #oldest reward 0 was removed, newest is 9
    assert rewards == [1.0, 2.0, 9.0]


def test_max_capacity():
    mem = ExperienceMemory(capacity=2)
    store_one(mem, make_obs(0.0), step=0)
    store_one(mem, make_obs(1.0), step=1)
    store_one(mem, make_obs(2.0), step=2)
    assert len(mem) == 2
    assert mem.capacity == 2


def test_clear_memory():
    mem = ExperienceMemory()
    store_one(mem, make_obs(0.3), step=0)
    store_one(mem, make_obs(0.4), step=1)
    mem.clear()
    assert len(mem) == 0
    assert mem.retrieve(make_obs(0.3)) == []


def test_invalid_inputs():
    with pytest.raises(ValueError):
        ExperienceMemory(capacity=0)
    with pytest.raises(ValueError):
        ExperienceMemory(top_k=0)
    mem = ExperienceMemory()
    with pytest.raises(ValueError):
        mem.store(np.zeros(5), make_action(), 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    with pytest.raises(ValueError):
        mem.store(make_obs(), np.zeros(3), 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    with pytest.raises(ValueError):
        mem.store(np.full(OBS_SIZE, np.nan), make_action(), 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    with pytest.raises(ValueError):
        mem.store(make_obs(), make_action(), np.inf, 0.0, 0.0, 0.0, 0.0, 0)
    with pytest.raises(ValueError):
        mem.store(make_obs(), make_action(), 0.0, 0.0, 0.0, 0.0, 0.0, -1)
    with pytest.raises(ValueError):
        mem.retrieve(np.zeros(4))
    with pytest.raises(ValueError):
        mem.retrieve(make_obs(), k=0)
    with pytest.raises(ValueError):
        mem.retrieve(make_obs(), max_distance=-1.0)


def test_array_copying():
    mem = ExperienceMemory()
    obs = make_obs(0.7)
    action = make_action(0.3)
    store_one(mem, obs, action=action, step=0)
    #changing the originals must not change what is stored
    obs[:] = 0.0
    action[:] = 0.0
    exp = mem.entries[0]
    assert np.allclose(exp["obs"], make_obs(0.7))
    assert np.allclose(exp["action"], make_action(0.3))


def test_unsuccessful_experiences_are_stored():
    #bad outcomes are kept too, so the controller can avoid repeating them later
    mem = ExperienceMemory()
    store_one(mem, make_obs(1.0), reward=-5.0, thr=20.0, delay=0.05,
              viol=1.0, energy=0.02, step=10)
    hits = mem.retrieve(make_obs(1.0))
    assert len(hits) == 1
    exp, dist = hits[0]
    assert dist == 0.0
    assert exp["reward"] < 0.0
    assert exp["urllc_viol_frac"] == 1.0


def test_distance_threshold_filtering():
    mem = ExperienceMemory()
    store_one(mem, make_obs(0.0), reward=1.0, step=0)
    store_one(mem, make_obs(1.0), reward=2.0, step=1)
    store_one(mem, make_obs(4.0), reward=3.0, step=2)
    query = make_obs(0.0)
    #distance to fill=1.0 is sqrt(22 * 1^2), distance to fill=4.0 is larger
    near = np.linalg.norm(query - make_obs(1.0))
    hits = mem.retrieve(query, k=5, max_distance=near)
    rewards = [e["reward"] for e, _ in hits]
    assert 1.0 in rewards
    assert 2.0 in rewards
    assert 3.0 not in rewards
    #threshold of zero only keeps exact matches
    exact = mem.retrieve(query, max_distance=0.0)
    assert len(exact) == 1 and exact[0][0]["reward"] == 1.0


def test_compatible_with_network_env():
    #store real observations and actions from NetworkEnv and retrieve them again
    env = NetworkEnv()
    obs, _ = env.reset(seed=42)
    assert obs.shape == (OBS_SIZE,)
    action = fixed_action(env.cfg)
    assert action.shape == (ACTION_SIZE,)
    next_obs, reward, _, _, info = env.step(action)

    mem = ExperienceMemory()
    mem.store(obs, action, reward, info["throughput_mbps"], info["urllc_delay_s"],
              info["urllc_viol_frac"], info["energy_j"], step=0)
    assert len(mem) == 1

    hits = mem.retrieve(obs)
    assert len(hits) == 1
    exp, dist = hits[0]
    assert dist == 0.0
    assert np.allclose(exp["obs"], obs)
    assert np.allclose(exp["action"], action)
    assert exp["throughput_mbps"] == info["throughput_mbps"]
    assert exp["urllc_delay_s"] == info["urllc_delay_s"]
    assert exp["urllc_viol_frac"] == info["urllc_viol_frac"]
    assert exp["energy_j"] == info["energy_j"]

    #a later observation should still return a finite distance
    later = mem.retrieve(next_obs, k=1)
    assert len(later) == 1
    assert np.isfinite(later[0][1])
    assert later[0][1] >= 0.0
