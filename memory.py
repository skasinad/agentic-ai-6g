#cache-based experience memory for the agentic controller
#stores past observations, actions and outcomes, and finds similar past cases with Euclidean distance

import numpy as np

#same sizes as NetworkEnv observation and action spaces
OBS_SIZE = 22
ACTION_SIZE = 9


class ExperienceMemory:
    def __init__(self, capacity=500, top_k=5):
        #capacity is the maximum number of experiences kept in the cache
        #top_k is the default number of similar experiences returned by retrieve
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be an integer of at least 1")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be an integer of at least 1")
        self.capacity = capacity
        self.top_k = top_k
        #list of experience dictionaries, oldest at the front
        self.entries = []

    def store(self, obs, action, reward, throughput_mbps, urllc_delay_s,
              urllc_viol_frac, energy_j, step):
        #save one experience from a decision step
        #metric names and units match NetworkEnv info / reward
        obs = self._check_vector(obs, OBS_SIZE, "obs")
        action = self._check_vector(action, ACTION_SIZE, "action")
        for name, value in [("reward", reward), ("throughput_mbps", throughput_mbps),
                            ("urllc_delay_s", urllc_delay_s), ("urllc_viol_frac", urllc_viol_frac),
                            ("energy_j", energy_j)]:
            if not np.isfinite(value):
                raise ValueError(name + " must be finite")
        if not isinstance(step, (int, np.integer)) or int(step) < 0:
            raise ValueError("step must be a nonnegative integer")

        #first in first out, so the oldest entry is dropped when the cache is full
        if len(self.entries) >= self.capacity:
            self.entries.pop(0)

        #copy arrays so later changes to the caller's arrays cannot alter the cache
        self.entries.append({
            "obs": obs.copy(),
            "action": action.copy(),
            "reward": float(reward),
            "throughput_mbps": float(throughput_mbps),
            "urllc_delay_s": float(urllc_delay_s),
            "urllc_viol_frac": float(urllc_viol_frac),
            "energy_j": float(energy_j),
            "step": int(step),
        })

    def retrieve(self, obs, k=None, max_distance=None):
        #find the k most similar past experiences using Euclidean distance on observations
        #returns a list of (experience, distance) pairs, closest first
        obs = self._check_vector(obs, OBS_SIZE, "obs")
        if k is None:
            k = self.top_k
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be an integer of at least 1")
        if max_distance is not None:
            if not np.isfinite(max_distance) or max_distance < 0:
                raise ValueError("max_distance must be a nonnegative finite number")

        if len(self.entries) == 0:
            return []

        #one distance per stored experience
        distances = np.array([np.linalg.norm(obs - e["obs"]) for e in self.entries])
        order = np.argsort(distances)

        results = []
        for i in order:
            dist = float(distances[i])
            if max_distance is not None and dist > max_distance:
                continue
            results.append((self.entries[int(i)], dist))
            if len(results) >= k:
                break
        return results

    def clear(self):
        #remove every stored experience
        self.entries = []

    def __len__(self):
        return len(self.entries)

    def _check_vector(self, values, size, name):
        #convert to a 1-D float array and reject wrong shapes or NaN/inf
        arr = np.asarray(values, dtype=np.float64).flatten()
        if arr.shape != (size,):
            raise ValueError("%s must have %d values" % (name, size))
        if not np.all(np.isfinite(arr)):
            raise ValueError(name + " has NaN or inf in it")
        return arr
