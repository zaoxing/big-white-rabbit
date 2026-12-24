# Adapted from BigRabbit (python/bigrabbit/concurrency/aimd.py, Apache-2.0); see NOTICE.
"""AIMD: how many requests should decode together, found from decode speed alone.

Every move is judged against the target it left (the origin): a round at the new target
sits between two rounds at the origin and wins when it beats their mean, so a slow drift
of the load does not decide. The search starts at the ceiling, halves while halving wins,
then climbs or descends one size at a time. Two rounds in a row each more than a quarter
slower than the one before halve the target: the load itself got heavier.

Two things differ from the CUDA version. Targets are every count up to the ceiling, since
there are no captured graph sizes to snap to. And a round is 48 steps rather than 256:
a step here takes 15-100 ms with +-5% noise, so a 256-step round would need minutes to
settle a question a chat server asks in seconds.
"""

from __future__ import annotations

from collections import deque
from typing import Any

ROUND, SETTLE, DROP = 48, 4, 0.75


class Aimd:
    def __init__(self, cap: int, round_steps: int = ROUND) -> None:
        self.cap = max(1, cap)
        self.round = round_steps
        self.target = self.origin = self.cap
        self.probing, self.direction = True, -1
        self.candidate: int | None = None   # the target tried against the origin
        self.before = self.tried = 0.0      # tokens/s of the round before the try, the try's
        self.last: float | None = None
        self.steps = self.settle = self.over = 0
        self.tokens = self.seconds = 0.0
        self.demand = 0                     # running, queued and parked requests
        self.cut = False                    # park down to the target at the next decision
        self.rounds = self.halvings = 0
        self.slow = 0
        self.history: deque[dict[str, Any]] = deque(maxlen=32)

    def on_step(self, rows: int, seconds: float) -> None:
        """One decode step of `rows` tokens. Only full steps at the target count: with
        fewer requests than that there is nothing to learn about it."""
        if rows != self.target:
            self.over = self.over + 1 if rows > self.target else 0
            if self.over >= self.round:
                self.cut, self.over = True, 0
            return
        self.over = 0
        if self.settle < SETTLE:
            self.settle += 1
            return
        self.steps += 1
        self.tokens += rows
        self.seconds += seconds
        if self.steps == self.round:
            self._end_round(self.tokens / max(self.seconds, 1e-9))

    def _end_round(self, speed: float) -> None:
        self.rounds += 1
        slow = not self.probing and self.last is not None and speed < DROP * self.last
        self.slow, self.last = self.slow + 1 if slow else 0, speed
        if self.slow == 2:
            self.halvings, self.cut, self.direction, self.slow = self.halvings + 1, True, 1, 0
            origin = max(1, self.target // 2)
            self.history.append({"event": "halve", "target": self.target, "next": origin})
            self.origin, self.candidate, self.last = origin, None, None
            return self._set(origin)
        if self.target == self.candidate:
            self.tried = speed
            return self._set(self.origin)
        if self.candidate is not None:  # back at the origin after a try
            won = self.tried > (self.before + speed) / 2
            self.history.append({
                "phase": "probe" if self.probing else "climb", "origin": self.origin,
                "before": round(self.before, 1), "after": round(speed, 1),
                "tried": self.candidate, "tokens_per_s": round(self.tried, 1), "won": won})
            lost, self.candidate = self.candidate, None
            if won:  # a round of its own as the origin before the next try
                self.origin = lost
                return self._set(self.origin)
            if self.probing:  # the search ends; try the untried side first
                self.probing = False
                self.direction = -1 if self._neighbor(self.origin, -1) > lost else 1
            else:
                self.direction = -self.direction
        if self.probing and self.origin == 1:
            self.probing, self.direction = False, 1
        self.before = speed
        tried = max(1, self.origin // 2) if self.probing else self._neighbor(self.origin, self.direction)
        if tried == self.origin or tried > max(self.demand, self.origin):  # a bound: turn
            self.direction = -self.direction
            tried = self._neighbor(self.origin, self.direction)
        self.candidate = tried if tried != self.origin else None
        self._set(tried)

    def _neighbor(self, k: int, direction: int) -> int:
        return min(self.cap, max(1, k + direction))

    def _set(self, target: int) -> None:
        self.target = target
        self.steps = self.settle = 0
        self.tokens = self.seconds = 0.0

    def take_cut(self) -> bool:
        cut, self.cut = self.cut, False
        return cut

    def report(self) -> dict[str, Any]:
        return {"target": self.target, "origin": self.origin, "phase": "probe" if self.probing else "climb",
                "rounds": self.rounds, "halvings": self.halvings, "history": list(self.history)}
