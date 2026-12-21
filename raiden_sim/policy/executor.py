"""Plays a model's action chunks the way the stations' policy executor does.

A plan is a chunk of absolute joint targets ``(rows, 14)``: left arm, left
gripper, right arm, right gripper; row ``k`` is the target for the tick the
plan's frames were captured on plus ``k``, at 30 Hz. Two modes:

* ``dense``: a plan is requested every ``query_every`` ticks and arrives some
  ticks later; each tick's target is the mean of the newest ``ensemble_max``
  arrived plans covering it, weighted ``exp(ensemble_tau * j)`` with ``j = 0``
  the oldest. A tick no plan covers eases halfway toward the last plan's final
  row.
* ``chunk``: stop and go. ``exec_rows`` rows of each plan are played, then the
  next plan is made while the arms hold their last command.

Nothing is commanded before the first plan. The first ``ramp_ticks`` targets
blend linearly from the measured pose. Then, on the arm joints: a leash to the
measured joints, a low-pass, the e-stop on a target that jumps more than
``max_joint_delta`` in one tick (compared before the slew cap), and a slew cap
on what is sent.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

CONTROL_HZ = 30
#: Arm joint indices of the 14-D vector (the grippers are 6 and 13).
ARM = np.array([*range(6), *range(7, 13)])
GRIPPERS = (6, 13)


@dataclass(frozen=True)
class Settings:
    """How the stations' executor ran one model."""

    plan_mode: str = "dense"
    #: dense: ticks between plan requests, and from capture to arrival.
    query_every: int = 3
    latency: int = 3
    ensemble_max: int = 6
    ensemble_tau: float = 0.1
    #: chunk: rows played from each plan; the arms hold this long while the
    #: next plan is made.
    exec_rows: int = 32
    plan_pause_s: float = 0.0
    ramp_ticks: int = 15
    max_joint_delta: float = 0.2
    #: rad; 0 is off.
    leash: float = 0.0
    #: per-tick low-pass factor; 1 is off.
    lowpass: float = 1.0
    #: rad per tick; 0 is off.
    slew_cap: float = 0.0

    def __post_init__(self):
        if self.plan_mode not in ("dense", "chunk"):
            raise ValueError(
                f"plan_mode must be dense or chunk, not {self.plan_mode!r}"
            )


class EStop(RuntimeError):
    """A joint target jumped more than the executor allows in one tick."""

    def __init__(self, tick: int, jump: float):
        super().__init__(f"tick {tick}: joint target jumped {jump:.3f} rad")
        self.tick, self.jump = tick, jump


class Planner:
    """Plans by capture tick: the ensemble (or the newest plan) and the start ramp."""

    def __init__(self, ensemble_max: int = 6, tau: float = 0.1, ramp_ticks: int = 15):
        self.plans: list[tuple[int, int, np.ndarray]] = []  # (capture, arrival, rows)
        self.ensemble_max, self.tau, self.ramp_ticks = ensemble_max, tau, ramp_ticks
        self.first_tick: int | None = None
        self.start: np.ndarray | None = None

    def add(self, capture: int, arrival: int, plan: np.ndarray) -> None:
        self.plans.append((capture, arrival, plan))
        self.plans = self.plans[-(self.ensemble_max + 4) :]

    def target(self, tick: int, measured: np.ndarray, previous) -> np.ndarray | None:
        arrived = [(c, p) for c, a, p in self.plans if a <= tick]
        if not arrived:
            return None
        covering = [(c, p) for c, p in arrived if 0 <= tick - c < len(p)]
        covering = covering[-self.ensemble_max :]
        if covering:
            w = np.exp(self.tau * np.arange(len(covering)))
            target = sum(wi * p[tick - c] for wi, (c, p) in zip(w, covering)) / w.sum()
        else:
            target = previous + 0.5 * (arrived[-1][1][-1] - previous)
        if self.first_tick is None:
            self.first_tick, self.start = tick, measured.copy()
        i = tick - self.first_tick
        if i < self.ramp_ticks:
            target = self.start + (target - self.start) * (i + 1) / self.ramp_ticks
        return target


class Executor:
    """One episode's executor: plans in, one 14-D command per 30 Hz tick out."""

    def __init__(self, settings: Settings):
        self.settings = settings
        dense = settings.plan_mode == "dense"
        self.planner = Planner(
            settings.ensemble_max if dense else 1,
            settings.ensemble_tau,
            settings.ramp_ticks,
        )
        self.previous: np.ndarray | None = None  # the last command (grippers unclipped)
        self._guarded: np.ndarray | None = None  # the last target before the slew cap

    def query_due(self, tick: int) -> bool:
        s = self.settings
        return tick % (s.query_every if s.plan_mode == "dense" else s.exec_rows) == 0

    def add(self, capture: int, plan, arrival: int | None = None) -> None:
        """A plan made from the frames of tick ``capture``.

        It counts from ``arrival``; by default ``latency`` ticks later (dense)
        or at once (chunk).
        """
        if arrival is None:
            dense = self.settings.plan_mode == "dense"
            arrival = capture + (self.settings.latency if dense else 0)
        self.planner.add(capture, arrival, np.asarray(plan, dtype=float)[:, :14])

    def step(self, tick: int, measured: Callable[[], np.ndarray]) -> np.ndarray | None:
        """This tick's command, or None before the first plan.

        ``measured()`` reads the 14 joints; it is called once per tick and once
        more for the leash. Raises :class:`EStop`.
        """
        s = self.settings
        target = self.planner.target(tick, measured(), self.previous)
        if target is None:
            return None
        target = target.copy()
        if s.leash:
            now = measured()
            target[ARM] = np.clip(target[ARM], now[ARM] - s.leash, now[ARM] + s.leash)
        previous = self.previous
        if s.lowpass < 1 and previous is not None:
            target[ARM] = previous[ARM] + s.lowpass * (target[ARM] - previous[ARM])
        if self._guarded is not None:
            jump = float(np.abs(target - self._guarded)[ARM].max())
            if jump > s.max_joint_delta:
                raise EStop(tick, jump)
        self._guarded = target.copy()
        if s.slew_cap and previous is not None:
            step = np.clip(target[ARM] - previous[ARM], -s.slew_cap, s.slew_cap)
            target[ARM] = previous[ARM] + step
        self.previous = target
        return target


def arm_commands(command: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The left and right 7-vectors sent to the arms (grippers clipped to 0..1)."""
    left, right = command[:7].copy(), command[7:].copy()
    left[6], right[6] = np.clip(left[6], 0.0, 1.0), np.clip(right[6], 0.0, 1.0)
    return left, right
