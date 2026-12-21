"""A liquid spill as a depth field on a support surface, wiped by a cloth flex.

Neither MuJoCo nor any engine we use simulates a liquid soaking into cloth,
so CleanUpSpill's coffee is a field: litres per cell on a grid fixed to the
support (the mat), the size and resolution its ``spill_field`` material gives.
Each update (every ``EVERY`` control ticks) the cloth's flex vertices within
``contact_gap`` of the surface touch it:

* absorb: a touched cell loses ``1 - exp(-absorb_per_s * dt)`` of its liquid
  to the cloth until the cloth holds ``capacity_ml``;
* smear: each touching vertex drags ``smear`` of its cell's liquid (scaled by
  how many cells it moved) to the cell it moved to, so wiping can also spread.

Grounds are a second field absorbed more slowly. The field is drawn as the
texture of a visual plane on the support (``objects.field_decal``) and its
totals go into the station's provenance and state logs. All parameters are
the material's, so they can be fitted like any other.
"""

from __future__ import annotations

import math
import random
import threading

import mujoco
import numpy as np

EVERY = 5  # control ticks per field update (20 Hz at 100 Hz control)
_ML = 1e-6  # m^3 per millilitre


class SpillField:
    def __init__(self, world, name: str):
        self.name = name
        self.world = world
        info = world.fields[name]
        self.params = world.materials[name].params
        self.extent = np.asarray(info["extent"], dtype=float)
        self.nx, self.ny = info["cells"]
        self.cell = self.extent / np.array([self.nx, self.ny])
        self.height = float(info["height"])
        self.dry_rgb = np.asarray(info["dry_rgb"], dtype=float)  # the support's colour
        self.support = world.parts[info["support"]]
        cloth = world.parts[info["cloth"]]
        if cloth.flex < 0:
            raise ValueError(f"{name}: its cloth {info['cloth']} is not a flex")
        model = world.model
        self._cloth = slice(
            model.flex_vertadr[cloth.flex],
            model.flex_vertadr[cloth.flex] + model.flex_vertnum[cloth.flex],
        )
        self.liquid = np.zeros((self.ny, self.nx))  # ml per cell
        self.grounds = np.zeros((self.ny, self.nx))
        self.cloth_ml = 0.0
        self.initial_ml = 0.0
        self._previous: np.ndarray | None = None
        self._tick = 0
        self._lock = threading.Lock()
        self._texture = np.zeros((self.ny, self.nx, 4), dtype=np.uint8)
        self._version = 0
        self._paint()

    # -- frames ---------------------------------------------------------------------
    def _support_frame(self, data) -> tuple[np.ndarray, np.ndarray]:
        body = self.support.body
        return data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()

    def _to_cells(self, local_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ij = np.floor((local_xy + self.extent / 2) / self.cell).astype(int)
        return ij[:, 1], ij[:, 0]  # rows (y), columns (x)

    # -- episode --------------------------------------------------------------------
    def reset(self, placed, centre: np.ndarray, radius: float, *, seed: int) -> None:
        """A fresh puddle of seeded volume and outline around ``centre`` (world)."""
        model = self.world.model
        data = mujoco.MjData(model)
        data.qpos[:] = placed.qpos
        for obj, (pos, quat) in placed.mocap.items():
            slot = model.body_mocapid[self.world.parts[obj].body]
            data.mocap_pos[slot], data.mocap_quat[slot] = pos, quat
        mujoco.mj_kinematics(model, data)
        origin, R = self._support_frame(data)
        c = (np.asarray(centre) - origin) @ R
        rng = random.Random(f"{self.name}:{seed}")
        lo, hi = (float(v) for v in self.params["volume_ml"])
        volume = rng.uniform(lo, hi)
        # An irregular outline: radius modulated by a few random harmonics.
        if self.params.get("harmonics") is None:
            harmonics = [
                (k, rng.uniform(0, 0.35 / k), rng.uniform(0, 2 * math.pi))
                for k in (2, 3, 5)
            ]
        else:
            harmonics = [
                (int(k), rng.uniform(0, float(cap)), rng.uniform(0, 2 * math.pi))
                for k, cap in self.params["harmonics"]
            ]
        # Draws past the outline's come last, so materials without these parameters keep their exact puddles.
        if self.params.get("radius_lognormal") is not None:
            median, sigma, r_lo, r_hi = (
                float(v) for v in self.params["radius_lognormal"]
            )
            r_eq = min(max(median * math.exp(sigma * rng.gauss(0.0, 1.0)), r_lo), r_hi)
            # r = R (1 + sum a_k cos(k theta + phi_k)) encloses pi R^2 (1 + sum a_k^2 / 2)
            radius = r_eq / math.sqrt(1 + sum(a * a for _, a, _ in harmonics) / 2)
        if self.params.get("centre_jitter"):
            jitter = float(self.params["centre_jitter"])
            c = c + np.array([rng.gauss(0.0, jitter), rng.gauss(0.0, jitter), 0.0])
        xs = (np.arange(self.nx) + 0.5) * self.cell[0] - self.extent[0] / 2
        ys = (np.arange(self.ny) + 0.5) * self.cell[1] - self.extent[1] / 2
        X, Y = np.meshgrid(xs, ys)
        angle = np.arctan2(Y - c[1], X - c[0])
        edge = radius * (1 + sum(a * np.cos(k * angle + ph) for k, a, ph in harmonics))
        inside = np.hypot(X - c[0], Y - c[1]) <= edge
        if not inside.any():
            raise ValueError(f"{self.name}: the spill lies outside its support")
        if self.params.get("film_mm") is not None:
            f_lo, f_hi = (float(v) for v in self.params["film_mm"])
            area_m2 = float(inside.sum()) * float(self.cell[0] * self.cell[1])
            volume = area_m2 * rng.uniform(f_lo, f_hi) * 1e-3 / _ML
        share = float(self.params["grounds_share"])
        with self._lock:
            self.liquid[:] = 0
            self.grounds[:] = 0
            self.liquid[inside] = volume * (1 - share) / inside.sum()
            self.grounds[inside] = volume * share / inside.sum()
            self.cloth_ml = 0.0
            self.initial_ml = volume
            self._previous = None
            self._tick = 0
            self._paint()

    # -- physics hook ---------------------------------------------------------------
    def step(self, data) -> None:
        self._tick += 1
        if self._tick % EVERY:
            return
        dt = EVERY * float(self.world.task.effective_physics()["control_dt"])
        origin, R = self._support_frame(data)
        local = (data.flexvert_xpos[self._cloth] - origin) @ R
        touching = local[:, 2] - self.height < float(self.params["contact_gap"])
        previous, self._previous = self._previous, local.copy()
        if not touching.any():
            return
        rows, cols = self._to_cells(local[touching, :2])
        ok = (rows >= 0) & (rows < self.ny) & (cols >= 0) & (cols < self.nx)
        rows, cols = rows[ok], cols[ok]
        absorb = float(self.params["absorb_per_s"])
        rate = np.full(len(rows), absorb)
        grate = np.full(len(rows), float(self.params["grounds_absorb_per_s"]))
        wipe = float(self.params.get("wipe_speed", 0.0))
        if wipe > 0:
            # A towel takes the film up as it is wiped across it: a touching vertex absorbs at absorb_per_s once it
            # moves over the surface at wipe_speed, and only at rest_absorb_per_s (slow wicking) lying still.
            speed = np.zeros(len(rows))
            if previous is not None:
                speed = (
                    np.linalg.norm(
                        (local[touching] - previous[touching])[ok][:, :2], axis=1
                    )
                    / dt
                )
            share = np.minimum(1.0, speed / wipe)
            rest = float(self.params.get("rest_absorb_per_s", 0.0))
            rate = rest + (absorb - rest) * share
            grate = grate * (rate / absorb if absorb > 0 else share)
        with self._lock:
            # Each vertex wipes the cells within half a vertex spacing of it, at its rate (a cell takes the fastest).
            rmap = np.zeros_like(self.liquid)
            gmap = np.zeros_like(self.liquid)
            reach = max(1, int(round(0.6 * self._vertex_spacing() / self.cell.min())))
            for dr in range(-reach, reach + 1):
                for dc in range(-reach, reach + 1):
                    if dr * dr + dc * dc <= reach * reach:
                        r = np.clip(rows + dr, 0, self.ny - 1)
                        c = np.clip(cols + dc, 0, self.nx - 1)
                        np.maximum.at(rmap, (r, c), rate)
                        np.maximum.at(gmap, (r, c), grate)
            mask = rmap > 0
            room = max(0.0, float(self.params["capacity_ml"]) - self.cloth_ml)
            take = self.liquid[mask] * (1 - np.exp(-rmap[mask] * dt))
            grounds = self.grounds[mask] * (1 - np.exp(-gmap[mask] * dt))
            total = take.sum() + grounds.sum()
            scale = min(1.0, room / total) if total > 0 else 0.0
            self.liquid[mask] -= take * scale
            self.grounds[mask] -= grounds * scale
            self.cloth_ml += total * scale
            if previous is not None:
                self._smear(previous[touching][ok], local[touching][ok])
            self._paint()

    def _vertex_spacing(self) -> float:
        cloth = self.world.materials[self.world.fields[self.name]["cloth"]].params
        (sx, sy), (nx, ny) = cloth["size"][:2], cloth["count"][:2]
        return max(sx / (nx - 1), sy / (ny - 1))

    def _smear(self, before: np.ndarray, after: np.ndarray) -> None:
        share = float(self.params["smear"])
        if share <= 0:
            return
        r0, c0 = self._to_cells(before[:, :2])
        r1, c1 = self._to_cells(after[:, :2])
        moved = np.hypot(r1 - r0, c1 - c0)
        inside = (
            (r0 >= 0)
            & (r0 < self.ny)
            & (c0 >= 0)
            & (c0 < self.nx)
            & (r1 >= 0)
            & (r1 < self.ny)
            & (c1 >= 0)
            & (c1 < self.nx)
            & (moved > 0)
        )
        for field in (self.liquid, self.grounds):
            amount = (
                field[r0[inside], c0[inside]] * share * np.minimum(1.0, moved[inside])
            )
            np.subtract.at(field, (r0[inside], c0[inside]), amount)
            np.add.at(field, (r1[inside], c1[inside]), amount)
        np.maximum(self.liquid, 0, out=self.liquid)

    # -- outputs ----------------------------------------------------------------------
    def _paint(self) -> None:
        self._texture = self.texture_of(self.liquid + self.grounds)
        self._version += 1

    def texture_of(self, ml: np.ndarray) -> np.ndarray:
        """The texture of ``ml`` millilitres per cell, liquid and grounds together.

        State logs record that grid (``field_grid/<name>``), so a re-rendered
        log shows the field as it was.
        """
        depth_mm = ml * _ML / (self.cell[0] * self.cell[1]) * 1e3
        wet = np.clip(depth_mm / float(self.params["max_depth_mm"]), 0, 1)[..., None]
        # Thin films still show, but only above visible_mm: absorption is exponential and smear drags film along every
        # wipe, so without a threshold every cell a towel ever touched keeps ~1e-9 ml and is drawn at 35 % coffee
        # (a wiped spill would never look clean). 0 draws any film.
        seen = depth_mm[..., None] > float(self.params.get("visible_mm", 0.0))
        wet = np.where((wet > 0) & seen, np.maximum(wet, 0.35), 0)
        rgba = np.asarray(self.params["rgba"], dtype=float)
        colour = self.dry_rgb * (1 - wet * rgba[3]) + rgba[:3] * wet * rgba[3]
        texture = np.empty((self.ny, self.nx, 4), dtype=np.uint8)
        texture[..., :3] = np.clip(colour * 255, 0, 255).astype(np.uint8)
        texture[..., 3] = 255
        return texture

    @property
    def version(self) -> int:
        return self._version

    def overlay(self) -> np.ndarray:
        """The spill alone as RGBA, transparent where the surface is dry."""
        depth_mm = (
            (self.liquid + self.grounds) * _ML / (self.cell[0] * self.cell[1]) * 1e3
        )
        wet = np.clip(depth_mm / float(self.params["max_depth_mm"]), 0, 1)
        wet = np.where(
            (wet > 0) & (depth_mm > float(self.params.get("visible_mm", 0.0))),
            np.maximum(wet, 0.35),
            0,
        )
        rgba = np.asarray(self.params["rgba"], dtype=float)
        image = np.empty((self.ny, self.nx, 4), dtype=np.uint8)
        image[..., :3] = np.clip(rgba[:3] * 255, 0, 255).astype(np.uint8)
        image[..., 3] = np.clip(wet * rgba[3] * 255, 0, 255).astype(np.uint8)
        return image

    def texture(self) -> np.ndarray:
        """The field's current texture, rows from -y to +y of the support."""
        return self._texture

    def summary(self) -> dict:
        with self._lock:
            remaining = float(self.liquid.sum() + self.grounds.sum())
            wet = (self.liquid + self.grounds) > 1e-3
            return {
                "model": "spill_field",
                "initial_ml": round(self.initial_ml, 3),
                "remaining_ml": round(remaining, 3),
                "cloth_ml": round(float(self.cloth_ml), 3),
                "wet_area_cm2": round(float(wet.sum() * self.cell.prod() * 1e4), 2),
                "clean": remaining < float(self.params["clean_ml"]),
            }
