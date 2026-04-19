import math
import random
from typing import Optional


class CrashOptimizer:
    """
    Crash Optimizer — turn-based spaceship emergency landing game.

    You command a spaceship forced to land on Mars. A sequence of craters lies
    ahead before the impassable mountain. Each crater has a landing score. You
    can skip craters, peek ahead with radar, or burn energy to fly back to a
    crater you already passed. The game ends when you land or hit the mountain.

    Energy rules
    ------------
    - You start with `starting_energy` units (max `max_energy`).
    - Every `energy_gain_interval` craters skipped, there is an
      `energy_gain_chance` probability of gaining 1 energy (capped at max).
    - Spending energy:
        radar(n)          — peek at the next n crater scores,   costs n energy
        land_backwards(n) — fly back n craters and land there,  costs n energy
    - On landing, each remaining energy unit adds `energy_bonus_per_unit` to
      your final score.
    """

    _MOUNTAIN_CRATER_SCORE = 0

    def __init__(
        self,
        num_craters: int = 50,
        score_mean: Optional[float] = None,
        score_range: Optional[float] = None,
        max_energy: int = 5,
        starting_energy: int = 1,
        energy_gain_interval: int = 5,
        energy_gain_chance: float = 0.5,
        energy_bonus_per_unit: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        if starting_energy > max_energy:
            raise ValueError("starting_energy cannot exceed max_energy.")

        self.num_craters = num_craters
        self.max_energy = max_energy
        self.energy_gain_interval = energy_gain_interval
        self.energy_gain_chance = energy_gain_chance

        self._rng = random.Random(seed)

        # Derive mean, range, and bonus from the seed when not explicitly provided.
        # Log-uniform for mean gives exponential density toward smaller values.
        if score_mean is None:
            score_mean = math.exp(self._rng.uniform(math.log(50), math.log(100_000)))
        if score_range is None:
            score_range = self._rng.uniform(0.05, 1.0) * score_mean
        if energy_bonus_per_unit is None:
            energy_bonus_per_unit = max(1, round(self._rng.uniform(0.05, 0.20) * score_mean))

        self.score_mean = score_mean
        self.score_range = score_range
        self.energy_bonus_per_unit = energy_bonus_per_unit

        # Normal distribution; score_range spans ~4 standard deviations (~95 %).
        score_std = score_range / 4.0
        self._craters: list[int] = [
            max(0, round(self._rng.gauss(score_mean, score_std)))
            for _ in range(num_craters)
        ]

        # Best achievable: highest crater in this map + full energy bank.
        self.max_possible_score = max(self._craters) + max_energy * energy_bonus_per_unit

        self.position: int = 0          # index of current crater (num_craters = mountain)
        self.energy: int = starting_energy
        self._skipped_count: int = 0

        self.game_over: bool = False
        self.final_score: Optional[int] = None
        self._landed_at: Optional[int] = None

    # ── Observation ──────────────────────────────────────────────────────────

    def view(self) -> dict:
        """
        Return the observable game state.

        Includes the current crater score (None at the mountain), energy,
        the scores of every crater already skipped (you saw them as you passed),
        and how many craters remain ahead.
        """
        self._require_active()
        at_mountain = self.position >= self.num_craters

        return {
            "position":             self.position,
            "at_mountain":          at_mountain,
            "current_crater_score": (
                self._craters[self.position] if not at_mountain else None
            ),
            "energy":               self.energy,
            "max_energy":           self.max_energy,
            "energy_bonus_per_unit": self.energy_bonus_per_unit,
            "craters_ahead":        max(0, self.num_craters - self.position - 1),
            "craters_behind":       self.position,
            "skipped_history":      list(self._craters[: self.position]),
            "total_craters":        self.num_craters,
            "max_possible_score":   self.max_possible_score,
        }

    # ── Actions ──────────────────────────────────────────────────────────────

    def skip_crater(self) -> dict:
        """
        Abandon the current crater and advance to the next one.

        Every `energy_gain_interval` skips a random energy-gain roll is made.
        If you skip past the last crater you arrive at the mountain, where
        you *must* land (call .land() or .land_backwards()).

        Returns a summary of the skip event.
        """
        self._require_active()
        if self.position >= self.num_craters:
            raise RuntimeError(
                "You are at the mountain — there is nowhere left to skip to. "
                "Call .land() or .land_backwards(n)."
            )

        skipped_score = self._craters[self.position]
        self._skipped_count += 1
        energy_gained = False

        self.position += 1

        # Trigger on arriving at every Nth crater (1-indexed: 5, 10, 15 …)
        if (self.position + 1) % self.energy_gain_interval == 0:
            if self.energy < self.max_energy and self._rng.random() < self.energy_gain_chance:
                self.energy += 1
                energy_gained = True
        at_mountain = self.position >= self.num_craters

        result: dict = {
            "skipped_position":  self.position - 1,
            "skipped_score":     skipped_score,
            "new_position":      self.position,
            "energy_gained":     energy_gained,
            "energy":            self.energy,
            "at_mountain":       at_mountain,
        }

        if at_mountain:
            result["new_crater_score"] = None
            result["message"] = (
                "You've reached the mountain! "
                "Call .land() to crash-land (crater score 0) "
                "or .land_backwards(n) to fly back n craters."
            )
        else:
            result["new_crater_score"] = self._craters[self.position]

        return result

    def land(self) -> dict:
        """
        Land on the current crater and end the game.

        If you are at the mountain the crater score is 0.
        Returns the final score breakdown.
        """
        self._require_active()
        crater_score = (
            self._craters[self.position]
            if self.position < self.num_craters
            else self._MOUNTAIN_CRATER_SCORE
        )
        return self._resolve_landing(self.position, crater_score)

    def radar(self, n: int) -> dict:
        """
        Spend n energy to peek at the scores of the next n craters ahead.

        Returns a mapping of {position: score} for up to n craters.
        If there are fewer than n craters before the mountain, only the
        available ones are returned.

        Raises ValueError if n < 1 or energy is insufficient.
        """
        self._require_active()
        self._validate_positive_int(n, "n")
        self._spend_energy(n)

        start = self.position + 1
        end = min(start + n, self.num_craters)
        lookahead = {pos: self._craters[pos] for pos in range(start, end)}

        return {
            "lookahead":        lookahead,
            "craters_revealed": len(lookahead),
            "reached_mountain": end < start + n,
            "energy_spent":     n,
            "energy_remaining": self.energy,
        }

    def land_backwards(self, n: int) -> dict:
        """
        Spend n energy to fly back n craters and land there.

        You must have skipped at least n craters (i.e. position >= n).
        Returns the final score breakdown.

        Raises ValueError if n < 1, energy is insufficient, or you haven't
        passed enough craters.
        """
        self._require_active()
        self._validate_positive_int(n, "n")

        target = self.position - n
        if target < 0:
            raise ValueError(
                f"Cannot go back {n} craters from position {self.position}: "
                f"only {self.position} crater(s) behind you."
            )

        self._spend_energy(n)
        self.position = target
        return self._resolve_landing(self.position, self._craters[self.position])

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _resolve_landing(self, position: int, crater_score: int) -> dict:
        energy_bonus = self.energy * self.energy_bonus_per_unit
        self.final_score = crater_score + energy_bonus
        self._landed_at = position
        self.game_over = True

        return {
            "landed_at":             position,
            "crater_score":          crater_score,
            "energy_remaining":      self.energy,
            "energy_bonus_per_unit": self.energy_bonus_per_unit,
            "energy_bonus":          energy_bonus,
            "final_score":           self.final_score,
            "max_possible_score":    self.max_possible_score,
            "real_score":            min(1.0, self.final_score / self.max_possible_score),
        }

    def _spend_energy(self, amount: int) -> None:
        if self.energy < amount:
            raise ValueError(
                f"Not enough energy: need {amount}, have {self.energy}."
            )
        self.energy -= amount

    def _require_active(self) -> None:
        if self.game_over:
            raise RuntimeError(
                f"Game is already over. Final score: {self.final_score}."
            )

    @staticmethod
    def _validate_positive_int(value: int, name: str) -> None:
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"'{name}' must be a positive integer, got {value!r}.")

    # ── Dunder helpers ───────────────────────────────────────────────────────

    def __repr__(self) -> str:
        if self.game_over:
            return f"CrashOptimizer(game_over=True, final_score={self.final_score})"
        at = "mountain" if self.position >= self.num_craters else f"crater {self.position}"
        return (
            f"CrashOptimizer(at={at}, energy={self.energy}, "
            f"craters_ahead={max(0, self.num_craters - self.position - 1)})"
        )
