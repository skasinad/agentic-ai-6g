#self-evolving agentic controller for 6G resource allocation
#perception, memory, planning, verification and reflection around a frozen PPO policy

import os

import numpy as np
from stable_baselines3 import PPO

from memory import ExperienceMemory, OBS_SIZE, ACTION_SIZE
from network_env import load_config, limit_fracs

#default model chosen by evaluate.py (highest validation reward among the tuned runs)
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "models", "ppo_b_normal_best.zip")

#weights used when scoring a candidate from current observations only
#URLLC gets the largest weight because the env reward also prioritizes SLA
W_URLLC = 2.0
W_EMBB = 1.0
W_MMTC = 0.2

#how strongly past rewards shift a candidate's score
#kept near 1.0 so memory nudges decisions without always overpowering PPO/demand
W_MEMORY = 1.0
#two actions are treated as the same past decision if their Euclidean distance is at most this
ACTION_MATCH = 0.15
#ignore stored observations farther than this from the current observation
MAX_OBS_DISTANCE = 2.0


class AgenticController:
    def __init__(self, model=None, model_path=None, cfg=None, use_memory=True,
                 memory_capacity=500, top_k=5, memory_weight=None,
                 action_match=None, max_obs_distance=None):
        #cfg can be a dict or a path, and it defaults to the project config.json
        if cfg is None or isinstance(cfg, str):
            cfg = load_config(cfg)
        self.cfg = cfg
        self.use_memory = bool(use_memory)

        #configurable scoring knobs (defaults are the module constants above)
        self.memory_weight = float(W_MEMORY if memory_weight is None else memory_weight)
        self.action_match = float(ACTION_MATCH if action_match is None else action_match)
        self.max_obs_distance = float(MAX_OBS_DISTANCE if max_obs_distance is None else max_obs_distance)
        if self.memory_weight < 0 or self.action_match < 0 or self.max_obs_distance < 0:
            raise ValueError("memory_weight, action_match and max_obs_distance must be nonnegative")

        #load the frozen PPO model unless the caller already passed one in
        if model is None:
            if model_path is None:
                model_path = DEFAULT_MODEL
            model = PPO.load(model_path, device="cpu")
        self.model = model
        #evaluation mode only, we never call learn() on this model
        self.model.policy.set_training_mode(False)

        self.memory = ExperienceMemory(capacity=memory_capacity, top_k=top_k)
        #fallback allocation from the rule-based baseline proportions
        b = cfg["baseline"]
        self.fallback = np.array(b["bw_frac"] + b["power_frac"] + b["compute_frac"],
                                 dtype=np.float64)

        self.reset()

    def reset(self):
        #clear the episode state, memory is also cleared so each episode starts fresh
        self.memory.clear()
        self.last_obs = None
        self.last_action = None
        self.last_compute = np.array(self.fallback[6:9], dtype=np.float64)
        self.decision_step = 0
        self.last_choice = None

    def perceive(self, obs):
        #turn the 22 observation values into named fields for planning
        #index layout matches NetworkEnv._get_obs
        obs = np.asarray(obs, dtype=np.float64).flatten()
        if obs.shape != (OBS_SIZE,):
            raise ValueError("obs must have %d values" % OBS_SIZE)
        return {
            "arrivals": obs[0:3].copy(),
            "queues": obs[3:6].copy(),
            "channels": obs[6:9].copy(),
            "throughput": obs[9:12].copy(),
            "delays": obs[12:15].copy(),
            "sla_viol": float(obs[15]),
            "compute": obs[16:19].copy(),
            "can_update_compute": bool(obs[19] >= 0.5),
            "energy": float(obs[21]),
        }

    def select_action(self, obs):
        #perceive, retrieve, plan and then verify
        obs = np.asarray(obs, dtype=np.float64).flatten()
        if obs.shape != (OBS_SIZE,):
            raise ValueError("obs must have %d values" % OBS_SIZE)
        if not np.all(np.isfinite(obs)):
            raise ValueError("obs has NaN or inf in it")

        perception = self.perceive(obs)
        hits = []
        if self.use_memory:
            hits = self.memory.retrieve(obs, max_distance=self.max_obs_distance)

        action, choice = self._plan(obs, perception, hits)
        #commit compute only for the action we actually return
        action = self._verify(action, perception, commit_compute=True)

        #remember this decision so reflect() can store the matching outcome
        self.last_obs = obs.copy()
        self.last_action = action.copy()
        self.last_choice = choice
        self.decision_step += 1
        return action

    def reflect(self, reward, info, step=None):
        #store the last decision together with the real outcome from the environment
        if self.last_obs is None or self.last_action is None:
            return
        if step is None:
            step = max(self.decision_step - 1, 0)

        #prefer the allocation the environment actually used when info is complete
        action = self._action_from_info(info)
        if action is None:
            action = self.last_action

        if self.use_memory:
            self.memory.store(
                self.last_obs,
                action,
                reward,
                info["throughput_mbps"],
                info["urllc_delay_s"],
                info["urllc_viol_frac"],
                info["energy_j"],
                step,
            )

        #clear the pending decision so a second reflect without a new action is a no-op
        self.last_obs = None
        self.last_action = None

    def _plan(self, obs, perception, hits):
        #build a small list of candidate actions and pick the highest scoring one
        candidates = []

        #1) frozen PPO suggestion
        ppo_action, _ = self.model.predict(obs.astype(np.float32), deterministic=True)
        candidates.append(("ppo", np.asarray(ppo_action, dtype=np.float64)))

        #2) demand-adjusted allocation from the current observation only
        candidates.append(("demand", self._demand_action(perception)))

        #3) actions from nearby past experiences (empty when memory is disabled)
        for exp, _dist in hits:
            candidates.append(("memory", exp["action"]))

        best_name = None
        best_action = None
        best_score = -np.inf
        for name, action in candidates:
            #do not update last_compute while only scoring candidates
            checked = self._verify(action, perception, commit_compute=False)
            #every source uses the same score, including matched past rewards
            score = self._score(checked, perception, hits)
            if score > best_score:
                best_score = score
                best_action = checked
                best_name = name

        return best_action, best_name

    def _score(self, action, perception, hits=None):
        #heuristic from the current observation, plus optional matched past rewards
        bw = action[0:3]
        pw = action[3:6]
        cp = action[6:9]

        #pressure uses only values visible in the current observation
        urllc_pressure = perception["queues"][0] + perception["delays"][0] + perception["sla_viol"]
        urllc_pressure = urllc_pressure + perception["arrivals"][0]
        embb_pressure = perception["queues"][1] + perception["arrivals"][1]
        mmtc_pressure = perception["queues"][2] + perception["arrivals"][2]

        urllc_share = bw[0] + pw[0] + cp[0]
        embb_share = bw[1] + pw[1] + cp[1]
        mmtc_share = bw[2] + pw[2] + cp[2]

        score = (W_URLLC * urllc_share * urllc_pressure
                 + W_EMBB * embb_share * embb_pressure
                 + W_MMTC * mmtc_share * mmtc_pressure)

        #small preference for using resources when there is demand, so idle budgets lose
        total_demand = urllc_pressure + embb_pressure + mmtc_pressure
        used = float(bw.sum() + pw.sum() + cp.sum()) / 3.0
        if total_demand > 0.05:
            score = score + 0.1 * used

        #same historical term for every candidate that matches past actions
        score = score + self._memory_term(action, hits)
        return float(score)

    def _memory_term(self, action, hits):
        #look through retrieved experiences for similar actions
        #use the env reward directly (it already includes the SLA penalty)
        #similarity weighted average, sum(sim * reward) / n_matches
        #so a single distant match counts less than an identical match
        if not hits:
            return 0.0

        total = 0.0
        n_matches = 0
        for exp, obs_dist in hits:
            act_dist = float(np.linalg.norm(action - exp["action"]))
            if act_dist > self.action_match:
                continue
            #closer observations count more, similarity = 1 / (1 + distance)
            sim = 1.0 / (1.0 + float(obs_dist))
            total += sim * float(exp["reward"])
            n_matches += 1

        if n_matches == 0:
            return 0.0
        return self.memory_weight * (total / n_matches)

    def _demand_action(self, perception):
        #simple explainable planner that gives more resources to classes with more demand
        demand = perception["arrivals"] + perception["queues"]
        #if URLLC is already violating or delayed, boost its share
        if perception["sla_viol"] > 0.0 or perception["delays"][0] > 0.1:
            demand = demand.copy()
            demand[0] = demand[0] * 2.0
        if demand.sum() <= 1e-12:
            #no measured demand yet, fall back to the fixed baseline proportions
            return self.fallback.copy()

        shares = demand / demand.sum()
        #use the same class split for bandwidth, power and compute
        return np.concatenate([shares, shares, shares])

    def _verify(self, action, perception, commit_compute=True):
        #make the action safe before it is sent to NetworkEnv
        action = np.asarray(action, dtype=np.float64).flatten()
        if action.shape != (ACTION_SIZE,) or not np.all(np.isfinite(action)):
            action = self.fallback.copy()

        action = np.clip(action, 0.0, 1.0)
        bw = limit_fracs(action[0:3])
        pw = limit_fracs(action[3:6])

        #compute only changes when the observation says an update is allowed
        if perception["can_update_compute"]:
            cp = limit_fracs(action[6:9])
            if commit_compute:
                self.last_compute = cp.copy()
        else:
            cp = self.last_compute.copy()

        return np.concatenate([bw, pw, cp])

    def _action_from_info(self, info):
        #rebuild the fractions the environment actually applied this step
        #returns None if the needed fields are missing
        needed = ["class_bw_hz", "class_power_w", "class_compute_hz"]
        if any(k not in info for k in needed):
            return None
        bw = np.asarray(info["class_bw_hz"], dtype=np.float64) / self.cfg["total_bw_hz"]
        pw = np.asarray(info["class_power_w"], dtype=np.float64) / self.cfg["total_power_w"]
        cp = np.asarray(info["class_compute_hz"], dtype=np.float64) / self.cfg["cpu_capacity_hz"]
        action = np.concatenate([bw, pw, cp])
        if action.shape != (ACTION_SIZE,) or not np.all(np.isfinite(action)):
            return None
        return action
