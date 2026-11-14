#simplified 6G edge network simulation for ECE 527 group 7
#one base station, one edge server and three service classes sharing bandwidth, power and compute
#the environment follows the Gymnasium API so PPO from Stable-Baselines3 can use it later

import json
import os

import numpy as np
import gymnasium as gym
from gymnasium import spaces

CLASSES = ["urllc", "embb", "mmtc"]
SCENARIOS = ["normal", "urllc_surge", "channel_degradation"]

#observations get clipped to this value so they always fit the declared space
OBS_MAX = 5.0

#channel gains in dB are mapped from this range into 0 to 1 for the observation
GAIN_DB_LOW = -150.0
GAIN_DB_HIGH = -70.0


def load_config(path=None):
    #reads config.json sitting next to this file unless another path is given
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    with open(path) as f:
        return json.load(f)


def shannon_rate(bw_hz, power_w, gain, noise_psd_w_hz):
    #Shannon capacity R = B * log2(1 + SNR) in bits per second
    #no bandwidth or no power means nothing can be sent
    if bw_hz <= 0 or power_w <= 0:
        return 0.0
    #noise power grows with bandwidth so it is the density times B
    snr = power_w * gain / (noise_psd_w_hz * bw_hz)
    return bw_hz * np.log2(1.0 + snr)


def limit_fracs(fracs):
    #scales the three fractions down only when they ask for more than the whole budget
    #anything that already sums to 1 or less is left alone so resources can stay unused
    fracs = np.clip(fracs, 0.0, 1.0)
    total = fracs.sum()
    if total > 1.0:
        fracs = fracs / total
    return fracs


class NetworkEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config=None, scenario=None):
        super().__init__()

        #config can be a dict, a path to a json file, or left empty for the default file
        if config is None or isinstance(config, str):
            config = load_config(config)
        self.cfg = config

        if scenario is None:
            scenario = config["scenario"]
        if scenario not in SCENARIOS:
            raise ValueError("unknown scenario " + str(scenario))
        self.scenario = scenario

        self.n_per_class = np.array([int(config["n_users"][c]) for c in CLASSES])
        if np.any(self.n_per_class < 0) or self.n_per_class.sum() == 0:
            raise ValueError("user counts must be nonnegative with at least one user")
        self.n_users = int(self.n_per_class.sum())

        #class index of every user, 0 is URLLC, 1 is eMBB and 2 is mMTC
        self.cls = np.repeat(np.arange(3), self.n_per_class)

        self.total_bw = float(config["total_bw_hz"])
        self.total_power = float(config["total_power_w"])
        self.cpu_cap = float(config["cpu_capacity_hz"])
        self.dt = float(config["step_s"])
        self.episode_steps = int(config["episode_steps"])
        self.comp_interval = int(config["compute_update_interval"])
        self.e_cycle = float(config["energy_per_cycle_j"])
        self.delay_target = float(config["urllc_delay_target_s"])
        self.fixed_delay = float(config["fixed_delay_s"])
        self.max_delay = float(config["max_delay_s"])

        if min(self.total_bw, self.total_power, self.cpu_cap, self.dt) <= 0:
            raise ValueError("bandwidth, power, cpu capacity and step time must be positive")
        if self.episode_steps < 1 or self.comp_interval < 1:
            raise ValueError("episode_steps and compute_update_interval must be at least 1")

        #thermal noise density plus receiver noise figure, converted from dBm/Hz to W/Hz
        noise_dbm = config["noise_psd_dbm_hz"] + config["noise_figure_db"]
        self.noise_psd = 10.0 ** ((noise_dbm - 30.0) / 10.0)

        #per user traffic settings copied from the class they belong to
        tr = config["traffic"]
        self.pkt_bits = np.array([tr[CLASSES[c]]["pkt_bits"] for c in self.cls], dtype=float)
        self.pkts_per_step = np.array([tr[CLASSES[c]]["pkts_per_step"] for c in self.cls], dtype=float)
        self.active_prob = np.array([tr[CLASSES[c]]["active_prob"] for c in self.cls], dtype=float)
        self.cyc_per_bit = np.array([config["cycles_per_bit"][c] for c in CLASSES], dtype=float)
        if np.any(self.cyc_per_bit <= 0) or np.any(self.pkt_bits <= 0) or np.any(self.pkts_per_step < 0):
            raise ValueError("traffic and cycles_per_bit settings must be positive")

        #average offered load of each class in bits per step, used to normalize things
        mean_bits = self.pkt_bits * self.pkts_per_step * self.active_prob
        self.ref_bits = np.array([mean_bits[self.cls == c].sum() for c in range(3)])
        self.ref_bits = np.maximum(self.ref_bits, 1.0)
        self.ref_total = self.ref_bits.sum()

        #most energy one step can cost, which is full power plus a fully busy server
        self.max_energy = self.total_power * self.dt + self.cpu_cap * self.dt * self.e_cycle

        #9 actions, fractions of bandwidth then power then compute for URLLC, eMBB, mMTC
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(9,), dtype=np.float32)
        #22 observations, see _get_obs for what each one is
        self.observation_space = spaces.Box(low=0.0, high=OBS_MAX, shape=(22,), dtype=np.float32)

        self.t = 0
        self.queue = np.zeros(self.n_users)
        self.comp_frac = np.zeros(3)

    def reset(self, seed=None, options=None):
        #this seeds self.np_random, every random number in the env comes from it
        super().reset(seed=seed)
        ch = self.cfg["channel"]

        #drop users at random distances and compute their average path loss
        #PL = 128.1 + 37.6 * log10(d in km), the usual 3GPP macro cell formula
        dist_m = self.np_random.uniform(ch["min_dist_m"], ch["max_dist_m"], self.n_users)
        self.pl_db = ch["pl_at_1km_db"] + ch["pl_slope_db"] * np.log10(dist_m / 1000.0)

        #shadowing in dB starts at a random value and then drifts slowly every step
        self.shadow_db = self.np_random.normal(0.0, ch["shadow_sigma_db"], self.n_users)

        #pick which users get hit in the channel degradation scenario
        #this is drawn in every scenario so the same seed gives the same random stream
        n_bad = int(round(self.cfg["scenarios"]["degraded_user_frac"] * self.n_users))
        self.bad_users = np.zeros(self.n_users)
        self.bad_users[self.np_random.permutation(self.n_users)[:n_bad]] = 1.0

        self.gain = 10.0 ** (-(self.pl_db + self.shadow_db) / 10.0)

        self.t = 0
        self.queue = np.zeros(self.n_users)
        self.comp_frac = np.zeros(3)

        #measurements from the previous step, all zero before anything has happened
        self.last_arrivals = np.zeros(3)
        self.last_served = np.zeros(3)
        self.last_delay = np.zeros(3)
        self.last_viol = 0.0
        self.last_energy = 0.0

        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).flatten()
        if action.shape != (9,):
            raise ValueError("action must have 9 values")
        if not np.all(np.isfinite(action)):
            raise ValueError("action has NaN or inf in it")

        bw_frac = limit_fracs(action[0:3])
        pw_frac = limit_fracs(action[3:6])
        #compute can only be changed every few steps, otherwise the old split is kept
        if self.t % self.comp_interval == 0:
            self.comp_frac = limit_fracs(action[6:9])

        bw_hz = bw_frac * self.total_bw
        pw_w = pw_frac * self.total_power
        comp_hz = self.comp_frac * self.cpu_cap

        sc = self.cfg["scenarios"]
        changed = self.t >= sc["change_step"]
        surge = changed and self.scenario == "urllc_surge"
        degraded = changed and self.scenario == "channel_degradation"

        #channel update, shadowing is an AR(1) process so it changes smoothly over time
        ch = self.cfg["channel"]
        rho = ch["shadow_corr"]
        noise = self.np_random.normal(0.0, ch["shadow_sigma_db"], self.n_users)
        self.shadow_db = rho * self.shadow_db + np.sqrt(1.0 - rho ** 2) * noise
        loss_db = self.pl_db + self.shadow_db
        if degraded:
            loss_db = loss_db + sc["degradation_loss_db"] * self.bad_users
        self.gain = 10.0 ** (-loss_db / 10.0)

        #traffic arrivals, each user is on or off this step and sends a Poisson number of packets
        mean_pkts = self.pkts_per_step.copy()
        if surge:
            mean_pkts[self.cls == 0] *= sc["urllc_surge_factor"]
        is_on = self.np_random.random(self.n_users) < self.active_prob
        pkts = self.np_random.poisson(mean_pkts) * is_on
        arrivals = pkts * self.pkt_bits
        self.queue = self.queue + arrivals

        user_bw = np.zeros(self.n_users)
        user_pw = np.zeros(self.n_users)
        rate = np.zeros(self.n_users)
        served = np.zeros(self.n_users)
        cap_bits = np.zeros(self.n_users)
        tx_power_used = 0.0
        cycles_used = 0.0

        for c in range(3):
            #active users are the ones in this class with data waiting
            busy = np.where((self.cls == c) & (self.queue > 0))[0]
            if len(busy) == 0:
                continue

            #equal split of the class bandwidth and power between its active users
            user_bw[busy] = bw_hz[c] / len(busy)
            user_pw[busy] = pw_w[c] / len(busy)
            for u in busy:
                rate[u] = shannon_rate(user_bw[u], user_pw[u], self.gain[u], self.noise_psd)
            radio_bits = rate[busy] * self.dt

            #what each user could send over the air this step, limited by its queue
            want = np.minimum(self.queue[busy], radio_bits)

            #bits the edge server can process for this class in one step
            comp_bits = comp_hz[c] * self.dt / self.cyc_per_bit[c]

            if want.sum() > 0:
                #compute is shared in proportion to what each user wants to send
                comp_share = comp_bits * want / want.sum()
                #a user is limited by the smaller of its radio and compute capacity
                cap_bits[busy] = np.minimum(radio_bits, comp_share)
                served[busy] = np.minimum(self.queue[busy], cap_bits[busy])

            cycles_used += served[busy].sum() * self.cyc_per_bit[c]
            #power only counts as spent if the class actually had a band to transmit on
            if bw_hz[c] > 0:
                tx_power_used += pw_w[c]

        #simplified delay estimate, time to drain the backlog at the current service rate
        #plus a small fixed delay, capped so it stays finite when a user gets no service
        delay = np.full(self.n_users, self.fixed_delay)
        waiting = self.queue > 0
        has_cap = waiting & (cap_bits > 0)
        delay[has_cap] += self.queue[has_cap] / (cap_bits[has_cap] / self.dt)
        delay[waiting & (cap_bits <= 0)] = self.max_delay
        delay = np.minimum(delay, self.max_delay)

        #max is only there to hide tiny negative values from float rounding
        self.queue = np.maximum(self.queue - served, 0.0)

        is_urllc = self.cls == 0
        if is_urllc.any():
            urllc_delay = float(delay[is_urllc].mean())
            viol_frac = float((delay[is_urllc] > self.delay_target).mean())
        else:
            urllc_delay = 0.0
            viol_frac = 0.0

        tx_energy = tx_power_used * self.dt
        cpu_energy = cycles_used * self.e_cycle
        energy = tx_energy + cpu_energy

        #reward, every term is scaled to be roughly between 0 and 1 before weighting
        rw = self.cfg["reward"]
        thr_term = served.sum() / self.ref_total
        energy_term = energy / self.max_energy
        queue_term = min(self.queue.sum() / (self.ref_total * rw["queue_ref_steps"]), 1.0)
        reward = (rw["w_throughput"] * thr_term
                  - rw["w_sla"] * viol_frac
                  - rw["w_energy"] * energy_term
                  - rw["w_queue"] * queue_term)

        #per class numbers, used for the next observation and for logging
        arr_c = np.zeros(3)
        served_c = np.zeros(3)
        queue_c = np.zeros(3)
        delay_c = np.zeros(3)
        for c in range(3):
            m = self.cls == c
            if m.any():
                arr_c[c] = arrivals[m].sum()
                served_c[c] = served[m].sum()
                queue_c[c] = self.queue[m].sum()
                delay_c[c] = delay[m].mean()

        self.last_arrivals = arr_c
        self.last_served = served_c
        self.last_delay = delay_c
        self.last_viol = viol_frac
        self.last_energy = energy

        self.t += 1
        #the episode only ends because of the time limit, so it is truncated and never terminated
        truncated = self.t >= self.episode_steps

        info = {
            "throughput_mbps": float(served.sum() / self.dt / 1e6),
            "class_throughput_mbps": served_c / self.dt / 1e6,
            "class_arrivals_bits": arr_c,
            "class_queue_bits": queue_c,
            "class_delay_s": delay_c,
            "urllc_delay_s": urllc_delay,
            "urllc_viol_frac": viol_frac,
            "energy_j": float(energy),
            "tx_energy_j": float(tx_energy),
            "cpu_energy_j": float(cpu_energy),
            "served_bits": float(served.sum()),
            "class_bw_hz": bw_hz,
            "class_power_w": pw_w,
            "class_compute_hz": comp_hz,
            "user_bw_hz": user_bw,
            "user_power_w": user_pw,
            "user_rate_bps": rate,
            "user_served_bits": served,
            "user_queue_bits": self.queue.copy(),
            "user_delay_s": delay,
            "user_gain": self.gain.copy(),
        }
        return self._get_obs(), float(reward), False, bool(truncated), info

    def _get_obs(self):
        rw = self.cfg["reward"]

        #average channel gain of each class in dB, squeezed into 0 to 1
        chan = np.zeros(3)
        queue_c = np.zeros(3)
        for c in range(3):
            m = self.cls == c
            if m.any():
                gain_db = 10.0 * np.log10(self.gain[m]).mean()
                chan[c] = (gain_db - GAIN_DB_LOW) / (GAIN_DB_HIGH - GAIN_DB_LOW)
                queue_c[c] = self.queue[m].sum()
        chan = np.clip(chan, 0.0, 1.0)

        #1 means the compute part of the next action will be applied, 0 means it is ignored
        steps_left = (-self.t) % self.comp_interval
        can_update = 1.0 if steps_left == 0 else 0.0

        obs = np.concatenate([
            self.last_arrivals / self.ref_bits,                       #0-2 traffic that arrived last step
            queue_c / (self.ref_bits * rw["queue_ref_steps"]),        #3-5 queue sizes
            chan,                                                     #6-8 average channel quality
            self.last_served / self.ref_bits,                         #9-11 throughput last step
            self.last_delay / self.max_delay,                         #12-14 average delay last step
            [self.last_viol],                                         #15 URLLC violation fraction
            self.comp_frac,                                           #16-18 compute split in use now
            [can_update],                                             #19 compute update allowed flag
            [steps_left / self.comp_interval],                        #20 time until the next update
            [self.last_energy / self.max_energy],                     #21 energy used last step
        ])
        obs = np.clip(obs, 0.0, OBS_MAX)
        return obs.astype(np.float32)
