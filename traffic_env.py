"""
Simulated 4-way intersection with two signal phases.
  Phase 0 = North-South green, Phase 1 = East-West green.
One step = 5 seconds. Traffic demand changes during the episode
(NS-heavy -> balanced -> EW-heavy), so a fixed timer is never ideal.
"""
import numpy as np

STEP_SECONDS = 5
MIN_GREEN_STEPS = 2          # a phase must stay green at least this long
QUEUE_LEVELS = 8             # discretisation levels per direction
TIME_LEVELS = 4


def encode_state(q_ns, q_ew, phase, steps_in_phase):
    """Convert raw queue lengths into a single integer state for the Q-table."""
    a = min(int(q_ns) // 4, QUEUE_LEVELS - 1)
    b = min(int(q_ew) // 4, QUEUE_LEVELS - 1)
    t = min(int(steps_in_phase) // 2, TIME_LEVELS - 1)
    return ((a * QUEUE_LEVELS + b) * 2 + int(phase)) * TIME_LEVELS + t


N_STATES = QUEUE_LEVELS * QUEUE_LEVELS * 2 * TIME_LEVELS


class TrafficEnv:
    n_actions = 2            # 0 = keep current phase, 1 = switch phase
    n_states = N_STATES

    def __init__(self, episode_steps=360, discharge=3, seed=None):
        self.episode_steps = episode_steps
        self.discharge = discharge          # vehicles that can leave per green step
        self.rng = np.random.default_rng(seed)
        self.reset()

    def _arrival_rates(self):
        frac = self.t / self.episode_steps
        if frac < 1 / 3:
            return 1.2, 0.4                 # NS heavy (morning peak)
        if frac < 2 / 3:
            return 0.8, 0.8                 # balanced
        return 0.4, 1.2                     # EW heavy (evening peak)

    def reset(self):
        self.t = 0
        self.q = [0, 0]                     # queues: [NS, EW]
        self.phase = 0
        self.steps_in_phase = 0
        self.total_arrived = 0
        self.queue_steps = 0                # sum of queue length over all steps
        return self._state()

    def _state(self):
        return encode_state(self.q[0], self.q[1], self.phase, self.steps_in_phase)

    def step(self, action):
        yellow = False
        if action == 1 and self.steps_in_phase >= MIN_GREEN_STEPS:
            self.phase = 1 - self.phase
            self.steps_in_phase = 0
            yellow = True                   # switching wastes this step
        else:
            self.steps_in_phase += 1

        if not yellow:
            self.q[self.phase] -= min(self.q[self.phase], self.discharge)

        rate_ns, rate_ew = self._arrival_rates()
        arrivals = [self.rng.poisson(rate_ns), self.rng.poisson(rate_ew)]
        self.q[0] += arrivals[0]
        self.q[1] += arrivals[1]
        self.total_arrived += sum(arrivals)
        self.queue_steps += sum(self.q)

        reward = -sum(self.q) / 10.0
        self.t += 1
        done = self.t >= self.episode_steps
        return self._state(), reward, done

    # ---- metrics -------------------------------------------------------
    def avg_wait_seconds(self):
        """Average waiting time per vehicle (Little's law approximation)."""
        if self.total_arrived == 0:
            return 0.0
        return self.queue_steps * STEP_SECONDS / self.total_arrived

    def avg_queue(self):
        return self.queue_steps / self.t / 2   # per direction
