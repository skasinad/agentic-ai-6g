#basic correctness tests for the network environment
#run them from the project folder with  python -m pytest tests

import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from network_env import NetworkEnv, load_config, shannon_rate, limit_fracs

TOL = 1e-9
FIXED = np.array([0.15, 0.75, 0.05, 0.15, 0.75, 0.05, 0.15, 0.6, 0.05])


def run(env, seed, action=None, policy_seed=None):
    #plays a whole episode and returns the info dict of every step
    #with no action given it uses random actions scaled so they often go over budget
    rng = np.random.default_rng(policy_seed)
    env.reset(seed=seed)
    infos = []
    done = False
    while not done:
        a = action if action is not None else rng.uniform(0, 1, 9)
        obs, reward, terminated, truncated, info = env.step(a)
        info["reward"] = reward
        info["obs"] = obs
        infos.append(info)
        done = terminated or truncated
    return infos


def test_full_episode():
    env = NetworkEnv()
    obs, info = env.reset(seed=0)
    assert isinstance(info, dict)
    assert env.observation_space.contains(obs)
    steps = 0
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float)
        assert terminated is False
        steps += 1
        done = terminated or truncated
    assert steps == env.episode_steps
    assert truncated is True


def test_gym_interface():
    env = NetworkEnv()
    assert env.action_space.shape == (9,)
    assert env.action_space.low.min() == 0.0 and env.action_space.high.max() == 1.0
    assert env.observation_space.shape == (22,)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (22,) and obs.dtype == np.float32
    out = env.step(env.action_space.sample())
    assert len(out) == 5


def test_sb3_checker():
    from stable_baselines3.common.env_checker import check_env
    #the checker only warns that the action space is not symmetric around zero
    #we keep 0 to 1 on purpose because the actions are resource fractions
    check_env(NetworkEnv(), warn=False)


def test_budgets_respected():
    env = NetworkEnv()
    #random actions usually sum to more than 1 so this exercises the normalization
    for info in run(env, seed=2, policy_seed=2):
        assert info["class_bw_hz"].sum() <= env.total_bw * (1 + TOL)
        assert info["class_power_w"].sum() <= env.total_power * (1 + TOL)
        assert info["class_compute_hz"].sum() <= env.cpu_cap * (1 + TOL)
        assert info["user_bw_hz"].sum() <= env.total_bw * (1 + TOL)
        assert info["user_power_w"].sum() <= env.total_power * (1 + TOL)
        #cycles really used can never be more than what the server has in one step
        assert info["cpu_energy_j"] <= env.cpu_cap * env.dt * env.e_cycle * (1 + TOL)
        assert info["tx_energy_j"] <= env.total_power * env.dt * (1 + TOL)


def test_small_fractions_not_normalized():
    f = limit_fracs(np.array([0.1, 0.2, 0.3]))
    assert np.allclose(f, [0.1, 0.2, 0.3])
    f = limit_fracs(np.array([1.0, 1.0, 1.0]))
    assert np.isclose(f.sum(), 1.0)
    env = NetworkEnv()
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.full(9, 0.1))
    assert np.allclose(info["class_bw_hz"], 0.1 * env.total_bw)
    assert np.allclose(info["class_power_w"], 0.1 * env.total_power)
    assert np.allclose(info["class_compute_hz"], 0.1 * env.cpu_cap)


def test_nothing_negative_and_all_finite():
    env = NetworkEnv(scenario="channel_degradation")
    for info in run(env, seed=3, policy_seed=3):
        for key in ["user_bw_hz", "user_power_w", "user_rate_bps", "user_served_bits",
                    "user_queue_bits", "user_delay_s", "class_queue_bits"]:
            assert np.all(info[key] >= 0), key
            assert np.all(np.isfinite(info[key])), key
        for key in ["throughput_mbps", "urllc_delay_s", "energy_j", "reward"]:
            assert np.isfinite(info[key]), key
        assert np.all(np.isfinite(info["obs"]))
        #a user can never be served more than its radio link could carry
        assert np.all(info["user_served_bits"] <= info["user_rate_bps"] * env.dt + 1e-6)


def test_zero_resources_give_zero_rate():
    assert shannon_rate(0.0, 1.0, 1e-10, 4e-21) == 0.0
    assert shannon_rate(1e6, 0.0, 1e-10, 4e-21) == 0.0
    env = NetworkEnv()
    infos = run(env, seed=4, action=np.zeros(9))
    assert all(i["throughput_mbps"] == 0.0 for i in infos)
    assert all(i["energy_j"] == 0.0 for i in infos)
    #nothing is served so everything that arrived is still queued and URLLC is violating
    assert infos[-1]["class_queue_bits"].sum() == sum(i["class_arrivals_bits"].sum() for i in infos)
    assert infos[-1]["urllc_viol_frac"] == 1.0


def test_shannon_rate_value():
    #10 MHz with an SNR of exactly 15 should give 10e6 * log2(16) = 40 Mbps
    noise_psd = 1e-20
    bw = 10e6
    power = 15 * noise_psd * bw
    assert np.isclose(shannon_rate(bw, power, 1.0, noise_psd), 40e6)
    #more bandwidth or more power should both help
    assert shannon_rate(2 * bw, power, 1.0, noise_psd) > shannon_rate(bw, power, 1.0, noise_psd)
    assert shannon_rate(bw, 2 * power, 1.0, noise_psd) > shannon_rate(bw, power, 1.0, noise_psd)


def test_reproducible():
    a = run(NetworkEnv(), seed=7, policy_seed=11)
    b = run(NetworkEnv(), seed=7, policy_seed=11)
    c = run(NetworkEnv(), seed=8, policy_seed=11)
    for x, y in zip(a, b):
        assert x["reward"] == y["reward"]
        assert np.array_equal(x["obs"], y["obs"])
        assert np.array_equal(x["user_queue_bits"], y["user_queue_bits"])
    assert any(x["reward"] != y["reward"] for x, y in zip(a, c))


def test_compute_held_between_updates():
    env = NetworkEnv()
    env.reset(seed=5)
    rng = np.random.default_rng(5)
    held = None
    for t in range(35):
        a = rng.uniform(0, 0.3, 9)
        obs, _, _, _, info = env.step(a)
        if t % env.comp_interval == 0:
            held = a[6:9] * env.cpu_cap
        assert np.allclose(info["class_compute_hz"], held)
        #the flag in the observation says whether the next step may change compute
        assert obs[19] == (1.0 if (t + 1) % env.comp_interval == 0 else 0.0)


def test_surge_increases_arrivals():
    normal = run(NetworkEnv(scenario="normal"), seed=9, action=FIXED)
    surge = run(NetworkEnv(scenario="urllc_surge"), seed=9, action=FIXED)
    change = load_config()["scenarios"]["change_step"]
    n_before = sum(i["class_arrivals_bits"][0] for i in normal[:change])
    s_before = sum(i["class_arrivals_bits"][0] for i in surge[:change])
    n_after = sum(i["class_arrivals_bits"][0] for i in normal[change:])
    s_after = sum(i["class_arrivals_bits"][0] for i in surge[change:])
    #same seed so nothing differs until the surge starts
    assert n_before == s_before
    #the default surge factor is 4 so arrivals should be several times bigger
    assert s_after > 3 * n_after


def test_higher_traffic_config_increases_arrivals():
    cfg = load_config()
    big = copy.deepcopy(cfg)
    big["traffic"]["embb"]["pkts_per_step"] *= 2
    a = run(NetworkEnv(cfg), seed=10, action=FIXED)
    b = run(NetworkEnv(big), seed=10, action=FIXED)
    assert sum(i["class_arrivals_bits"][1] for i in b) > 1.5 * sum(i["class_arrivals_bits"][1] for i in a)


def test_worse_channel_lowers_rate():
    #direct check on the rate equation
    assert shannon_rate(5e6, 0.1, 1e-11, 2e-20) < shannon_rate(5e6, 0.1, 1e-10, 2e-20)

    #same seed and same actions, the only difference is the extra loss after the change step
    #zero arrivals would make no user active, so compare the rates of users that are active in both runs
    normal = run(NetworkEnv(scenario="normal"), seed=12, action=FIXED)
    bad = run(NetworkEnv(scenario="channel_degradation"), seed=12, action=FIXED)
    change = load_config()["scenarios"]["change_step"]
    assert np.array_equal(normal[change - 1]["user_rate_bps"], bad[change - 1]["user_rate_bps"])
    n = normal[change]
    b = bad[change]
    hit = b["user_gain"] < n["user_gain"]
    assert hit.sum() == 10
    both = hit & (n["user_bw_hz"] > 0) & (b["user_bw_hz"] == n["user_bw_hz"])
    assert both.any()
    assert np.all(b["user_rate_bps"][both] < n["user_rate_bps"][both])
    assert sum(i["throughput_mbps"] for i in bad[change:]) < sum(i["throughput_mbps"] for i in normal[change:])


def test_congestion_raises_delay():
    #starving URLLC of bandwidth should give worse delay than a generous allocation
    poor = FIXED.copy()
    poor[0] = 0.005
    good = run(NetworkEnv(), seed=13, action=FIXED)
    bad = run(NetworkEnv(), seed=13, action=poor)
    assert np.mean([i["urllc_delay_s"] for i in bad]) > np.mean([i["urllc_delay_s"] for i in good])
    assert np.mean([i["urllc_viol_frac"] for i in bad]) > np.mean([i["urllc_viol_frac"] for i in good])


def test_other_user_counts():
    for counts in [{"urllc": 3, "embb": 7, "mmtc": 5}, {"urllc": 6, "embb": 14, "mmtc": 10}]:
        cfg = load_config()
        cfg["n_users"] = counts
        env = NetworkEnv(cfg)
        infos = run(env, seed=14, policy_seed=14)
        assert len(infos[-1]["user_queue_bits"]) == sum(counts.values())
        assert env.observation_space.contains(infos[-1]["obs"])


def test_bad_inputs_rejected():
    env = NetworkEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(np.zeros(5))
    with pytest.raises(ValueError):
        env.step(np.full(9, np.nan))
    with pytest.raises(ValueError):
        NetworkEnv(scenario="not_a_scenario")
    #values outside 0 to 1 are clipped instead of crashing
    _, _, _, _, info = env.step(np.array([-1, 2, 0, -1, 2, 0, -1, 2, 0]))
    assert np.isclose(info["class_bw_hz"].sum(), env.total_bw)
    assert info["class_bw_hz"].min() >= 0
