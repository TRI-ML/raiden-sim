"""Physics option ``thread_nut``: a screw thread as a constraint (BuildSprinkler's cap on the body).

The collision threads (convex pieces) jam a cap set down straight (it rests ~2 mm into the thread, tilted,
across turns) and let a cap with one turn engaged be knocked off by a 2-5 N push at its rim, where a real thread
holds it. With the constraint a cap set down on the thread's axis catches, and a caught cap holds against a rim
push.

The model. A hidden, massless-looking "nut" body on the parent object (the body) at the child's mount frame
(object.json ``mount``: the child screwed home), with a slide and a hinge about the thread axis coupled by an
equality, slide = pitch / 2pi * turn (0 = home, + = loosening), its range home .. the thread start (``engaged_turns``)
and a thread friction (frictionloss on the turn). The child (the cap) is welded to the nut while caught:
  catch    the child within ``catch_tilt_deg`` of the axis and ``catch_radial_mm`` of it, below the thread start: the
           nut is set to the helix turn closest to the child's height that matches its angle, and the weld goes on
           (the cap drops or rises < half a pitch into the thread, as a real cap finds it);
  release  unscrewed past the thread start, or the weld carrying more than ``break_n``.
While caught the child's own thread pieces stop colliding (the constraint is the thread). Nothing else changes.
Setting: true, or a dict overriding DEFAULTS.
"""

from __future__ import annotations

import json
from typing import Any

import mujoco
import numpy as np

DEFAULTS = {
    "friction": 0.03,  # N m, the thread's friction about its axis (~0.04 under a 2 N push)
    "break_n": 40.0,  # N, the weld force that pops a caught child off
    "catch_tilt_deg": 10.0,
    "catch_radial_mm": 1.5,
    "cooldown_s": 0.3,  # after a release, before it can catch again
}
_SOLREF, _SOLIMP = (
    [0.004, 1.0],
    [0.9999, 0.99999, 0.001, 0.5, 2.0],
)  # near-hard: the nut is light


def _settings(setting) -> dict[str, float]:
    return {**DEFAULTS, **(setting if isinstance(setting, dict) else {})}


def threaded_pairs(task, bundle) -> list[tuple[str, str, dict[str, Any]]]:
    """(child, parent, mount) for each task object whose asset screws onto another object's asset in the task."""
    by_asset = {o.asset: o.name for o in task.objects}
    out = []
    for obj in task.objects:
        comp = bundle.component("objects", obj.asset)
        meta_path = comp.root / "object.json"
        mount = (
            json.loads(meta_path.read_text()).get("mount")
            if meta_path.exists()
            else None
        )
        if mount and mount.get("thread") and mount.get("on") in by_asset:
            out.append((obj.name, by_asset[mount["on"]], mount))
    return out


def add_thread_nut(spec: mujoco.MjSpec, task, bundle, setting) -> list[str]:
    """Add the nut, its coupled joints and the (inactive) weld for each threaded pair. Returns the children."""
    cfg = _settings(setting)
    done = []
    for child, parent, mount in threaded_pairs(task, bundle):
        M = np.asarray(mount["T_parent_child"], float)
        pitch, turns = (
            float(mount["thread"]["pitch_m"]),
            float(mount["thread"]["engaged_turns"]),
        )
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, M[:3, :3].ravel())
        nut = spec.body(parent).add_body(
            name=f"{child}/thread_nut", pos=M[:3, 3], quat=q
        )
        nut.mass, nut.inertia, nut.explicitinertial = 0.002, [1e-7, 1e-7, 1e-7], True
        top = 2 * np.pi * (turns + 0.15)
        deg = 180 / np.pi if spec.compiler.degree else 1.0
        nut.add_joint(
            name=f"{child}/thread_slide",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[0, 0, 1],
            limited=True,
            range=[-1e-3, top * pitch / 2 / np.pi + 1e-3],
            armature=0.02,
        )
        nut.add_joint(
            name=f"{child}/thread_turn",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0, 0, 1],
            limited=True,
            range=[0.0, top * deg],
            frictionloss=float(cfg["friction"]),
            damping=1e-3,
            armature=1e-5,
        )
        e = spec.add_equality(
            type=mujoco.mjtEq.mjEQ_JOINT,
            name=f"{child}/thread_couple",
            name1=f"{child}/thread_slide",
            name2=f"{child}/thread_turn",
            solref=_SOLREF,
            solimp=_SOLIMP,
        )
        v = np.zeros(len(e.data))
        v[1] = pitch / 2 / np.pi
        e.data = v
        w = spec.add_equality(
            type=mujoco.mjtEq.mjEQ_WELD,
            name=f"{child}/thread_weld",
            name1=f"{child}/thread_nut",
            name2=child,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            active=False,
            solref=_SOLREF,
            solimp=_SOLIMP,
        )
        v = np.zeros(len(w.data))
        v[6] = v[10] = (
            1.0  # relpose identity: the child at the nut's frame; torquescale 1
        )
        w.data = v
        done.append(child)
    return done


class ThreadState:
    """Catch and release of each threaded child, stepped every control tick (Physics.on_step / on_reset)."""

    def __init__(
        self, world, data: mujoco.MjData, bundle, setting=True, control_dt: float = 0.01
    ):
        m = self.model = world.model
        self.data, self.cfg, self.dt = data, _settings(setting), control_dt
        self.pairs = []
        for child, parent, mount in threaded_pairs(world.task, bundle):
            M = np.asarray(mount["T_parent_child"], float)
            geoms = [
                g
                for g in range(m.ngeom)
                if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(
                    f"{child}/"
                )
                and "thread" in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            ]
            self.pairs.append(
                {
                    "child": child,
                    "body": m.body(child).id,
                    "parent": m.body(parent).id,
                    "M": M,
                    "pitch": float(mount["thread"]["pitch_m"]),
                    "turns": float(mount["thread"]["engaged_turns"]),
                    "weld": m.equality(f"{child}/thread_weld").id,
                    "qs": m.jnt_qposadr[m.joint(f"{child}/thread_slide").id],
                    "qt": m.jnt_qposadr[m.joint(f"{child}/thread_turn").id],
                    "vs": m.jnt_dofadr[m.joint(f"{child}/thread_slide").id],
                    "vt": m.jnt_dofadr[m.joint(f"{child}/thread_turn").id],
                    "geoms": geoms,
                    "contype": m.geom_contype[geoms].copy(),
                    "conaffinity": m.geom_conaffinity[geoms].copy(),
                    "cool": 0.0,
                }
            )
        self.events: list[tuple] = []

    def _collide(self, p, on: bool) -> None:
        g = p["geoms"]
        self.model.geom_contype[g] = p["contype"] if on else 0
        self.model.geom_conaffinity[g] = p["conaffinity"] if on else 0

    def reset(self) -> None:
        for p in self.pairs:
            self.data.eq_active[p["weld"]] = 0
            self._collide(p, True)
            p["cool"] = 0.0
        self.events = []

    def pose(self, p) -> tuple[float, float, float, float]:
        """The child against its mount: (height above home m, tilt deg, radial m, angle rad)."""
        d = self.data
        T_par, T_ch = np.eye(4), np.eye(4)
        T_par[:3, :3], T_par[:3, 3] = (
            d.xmat[p["parent"]].reshape(3, 3),
            d.xpos[p["parent"]],
        )
        T_ch[:3, :3], T_ch[:3, 3] = d.xmat[p["body"]].reshape(3, 3), d.xpos[p["body"]]
        rel = np.linalg.inv(T_par @ p["M"]) @ T_ch
        return (
            float(rel[2, 3]),
            float(np.degrees(np.arccos(np.clip(rel[2, 2], -1, 1)))),
            float(np.hypot(rel[0, 3], rel[1, 3])),
            float(np.arctan2(rel[1, 0], rel[0, 0])),
        )

    def _weld_force(self, p) -> float:
        d = self.data
        rows = (d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (
            d.efc_id[: d.nefc] == p["weld"]
        )
        return float(np.abs(d.efc_force[: d.nefc][rows]).max()) if rows.any() else 0.0

    def turns_out(self, child: str) -> float | None:
        """The caught child's turns out from home (None while not caught)."""
        for p in self.pairs:
            if p["child"] == child and self.data.eq_active[p["weld"]]:
                return float(self.data.qpos[p["qt"]] / 2 / np.pi)
        return None

    def step(self, data=None) -> None:
        d, c = self.data, self.cfg
        for p in self.pairs:
            p["cool"] = max(0.0, p["cool"] - self.dt)
            if d.eq_active[p["weld"]]:
                k, f = d.qpos[p["qt"]] / 2 / np.pi, self._weld_force(p)
                if k > p["turns"] + 0.1 or f > c["break_n"]:
                    d.eq_active[p["weld"]] = 0
                    self._collide(p, True)
                    p["cool"] = float(c["cooldown_s"])
                    self.events.append(
                        (
                            round(float(d.time), 3),
                            p["child"],
                            "release",
                            round(float(k), 2),
                            round(f, 1),
                        )
                    )
                continue
            if p["cool"] > 0:
                continue
            h, tilt, radial, ang = self.pose(p)
            if (
                tilt > c["catch_tilt_deg"]
                or radial > c["catch_radial_mm"] * 1e-3
                or h > (p["turns"] + 0.05) * p["pitch"]
            ):
                continue
            kk = ang / 2 / np.pi + np.arange(
                -1, int(p["turns"]) + 3
            )  # helix turns matching the child's angle
            kk = kk[(kk >= 0) & (kk <= p["turns"] + 0.05)]
            if not len(kk):
                continue
            k = float(kk[np.argmin(np.abs(kk - h / p["pitch"]))])
            d.qpos[p["qt"]], d.qpos[p["qs"]] = 2 * np.pi * k, k * p["pitch"]
            d.qvel[p["vt"]] = d.qvel[p["vs"]] = 0.0
            d.eq_active[p["weld"]] = 1
            self._collide(p, False)
            self.events.append(
                (
                    round(float(d.time), 3),
                    p["child"],
                    "catch",
                    round(k, 2),
                    round(h * 1e3, 2),
                )
            )
