"""Environment wrapper for CrashOptimizer."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from crash_optimizer import CrashOptimizer


class CrashEnv:
    """Single-episode environment. Actions: 0=land, 1=skip, 2..n=land_backwards(1..max_e)."""

    DEFAULT_CFG = dict(
        num_craters=50,
        max_energy=5,
        starting_energy=1,
        energy_gain_interval=5,
        energy_gain_chance=0.5,
        # score_mean, score_range, energy_bonus_per_unit: omitted → randomized from seed
    )

    N_OBS_BASE = 11   # base features; total = N_OBS_BASE + max_energy

    def __init__(self, **overrides):
        self.cfg = {**self.DEFAULT_CFG, **overrides}
        self.max_energy = self.cfg['max_energy']
        self.n_actions = 2 + self.max_energy   # land, skip, back(1..max_energy)
        self.n_obs = self.N_OBS_BASE + self.max_energy
        self._game: CrashOptimizer | None = None

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def reset(self, seed=None):
        self._game = CrashOptimizer(**self.cfg, seed=seed)
        return self._obs().copy(), {}

    def step(self, action: int):
        assert self._game is not None and not self._game.game_over

        result = None
        if action == 0:
            result = self._game.land()
        elif action == 1:
            self._game.skip_crater()
        else:
            result = self._game.land_backwards(action - 1)

        done = self._game.game_over
        reward = result['real_score'] if done else 0.0
        obs = np.zeros(self.n_obs, dtype=np.float32) if done else self._obs()
        return obs, reward, done, {}

    # ── Observation ──────────────────────────────────────────────────────────

    def _obs(self) -> np.ndarray:
        g = self._game
        s = g.view()
        mps = g.max_possible_score or 1.0

        cur     = (s['current_crater_score'] or 0) / mps
        energy_f = s['energy'] / g.max_energy
        pos_f   = s['position'] / g.num_craters
        ahead_f = s['craters_ahead'] / g.num_craters
        at_mtn  = float(s['at_mountain'])
        # fraction of max_possible_score that a full energy bank is worth
        bonus_f = (g.max_energy * g.energy_bonus_per_unit) / mps

        hist = s['skipped_history']
        if hist:
            best_score = max(hist) / mps
            best_idx   = int(np.argmax(hist))
            best_dist  = (s['position'] - best_idx) / g.num_craters
            mean_sc    = float(np.mean(hist)) / mps
            seen_f     = len(hist) / g.num_craters
            affordable = float((s['position'] - best_idx) <= s['energy'])
        else:
            best_score = 0.0
            best_dist  = 0.0
            mean_sc    = 0.5   # neutral prior before any craters are seen
            seen_f     = 0.0
            affordable = 0.0

        # score at each possible land_backwards(n) target (0 if not yet passed)
        back_scores = np.zeros(g.max_energy, dtype=np.float32)
        for n in range(1, g.max_energy + 1):
            idx = s['position'] - n
            if 0 <= idx < len(hist):
                back_scores[n - 1] = hist[idx] / mps

        return np.array([
            cur, energy_f, pos_f, ahead_f, at_mtn,
            best_score, best_dist, mean_sc, seen_f, affordable, bonus_f,
            *back_scores,
        ], dtype=np.float32)

    def action_masks(self) -> np.ndarray:
        masks = np.zeros(self.n_actions, dtype=bool)
        if self._game is None or self._game.game_over:
            return masks
        s = self._game.view()
        masks[0] = True
        if not s['at_mountain']:
            masks[1] = True
        for n in range(1, self.max_energy + 1):
            if s['energy'] >= n and s['position'] >= n:
                masks[1 + n] = True
        return masks

    # ── Helpers ──────────────────────────────────────────────────────────────

    def action_name(self, action: int) -> str:
        if action == 0:
            return 'land'
        if action == 1:
            return 'skip'
        return f'land_backwards({action - 1})'
