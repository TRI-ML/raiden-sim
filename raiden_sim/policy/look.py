"""How the stations' cameras saw the scene: the look the policies were evaluated with.

The look (``policy/look.json`` in the asset bundle) was fitted to the
training videos' first frames. Before rendering it tints materials, sets the
robot's colours for the station, and Blender's film and lighting. After
rendering, each camera's frame goes through the task's exposure and white
balance in linear light, a highlight shoulder and the camera's response curve
(one lookup table), auto exposure toward the camera's mean brightness,
sharpening and a slight blur, in that order.

The station is rendered by Blender in layers and laid over the station's
Gaussian-splat room before that processing, as the room is part of what the
camera captures.
"""

from __future__ import annotations

import copy
import math

import cv2
import mujoco
import numpy as np


def srgb_to_linear(x):
    x = np.asarray(x, float)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, float), 0, None)
    return np.where(
        x <= 0.0031308, x * 12.92, 1.055 * np.minimum(x, 1.0) ** (1 / 2.4) - 0.055
    )


def _tint_for(name: str, tints: dict):
    if name in tints:
        return tints[name]
    side, _, rest = name.partition("/")
    if side in ("left", "right") and f"robot/{rest}" in tints:
        return tints[f"robot/{rest}"]
    if f"{side}/*" in tints:
        return tints[f"{side}/*"]
    return None


def tint_materials(model, look: dict, task, station: str | None) -> None:
    """Multiply each tinted material's base colour (texture, else rgba) by a linear gain, in place.

    ``asset_tints`` are keyed ``<asset>/<material>``, so every instance of an
    asset gets the same tint; ``tints`` by the task's material names, with
    ``<material>@<station>`` before ``<material>``. A texture shared by
    several materials is tinted once.
    """
    tints, asset_tints = look.get("tints", {}), look.get("asset_tints") or {}
    assets = {o.name: o.asset for o in task.objects if getattr(o, "asset", None)}
    done = set()
    for mat in range(model.nmat):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat) or ""
        obj, sep, rest = name.partition("/")
        key = f"{assets[obj]}/{rest}" if sep and obj in assets else None
        if station and f"{name}@{station}" in tints:
            gain = tints[f"{name}@{station}"]
        elif key and key in asset_tints:
            gain = asset_tints[key]
        else:
            gain = _tint_for(name, tints)
        if gain is None:
            continue
        gain = np.asarray(gain, float)
        tex = int(model.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB])
        if tex >= 0:
            if tex in done:
                continue
            done.add(tex)
            adr, c = model.tex_adr[tex], model.tex_nchannel[tex]
            n = model.tex_width[tex] * model.tex_height[tex] * c
            px = model.tex_data[adr : adr + n].reshape(-1, c).astype(float) / 255
            px[:, :3] = linear_to_srgb(srgb_to_linear(px[:, :3]) * gain)
            px = np.clip(px * 255, 0, 255).round().astype(np.uint8)
            model.tex_data[adr : adr + n] = px.reshape(-1)
        else:
            rgba = model.mat_rgba[mat, :3]
            model.mat_rgba[mat, :3] = linear_to_srgb(srgb_to_linear(rgba) * gain)


def brighten(model, prefix: str, factor: float) -> None:
    """Brighten the base-colour textures of materials ``<prefix>/...`` (linear factor), in place."""
    for mat in range(model.nmat):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat) or ""
        if not name.startswith(f"{prefix}/"):
            continue
        tex = model.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB]
        if tex < 0:
            continue
        adr = model.tex_adr[tex]
        n = model.tex_width[tex] * model.tex_height[tex] * model.tex_nchannel[tex]
        c = model.tex_nchannel[tex]
        px = model.tex_data[adr : adr + n].reshape(-1, c).astype(float) / 255
        px[:, :3] = np.clip(brighter(px[:, :3], factor), 0, 1)
        model.tex_data[adr : adr + n] = (px * 255).round().astype(np.uint8).reshape(-1)


def brighter(srgb, factor: float):
    """sRGB colours ``factor`` times brighter in linear light (clipped at white)."""
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    lin = lin * float(factor)
    return np.where(
        lin <= 0.0031308, lin * 12.92, 1.055 * np.clip(lin, 0, 1) ** (1 / 2.4) - 0.055
    )


def set_pads(model, look: dict) -> None:
    """The Fin Ray grip pads' colour (Blender reads it as linear)."""
    if not look.get("pad_rgba"):
        return
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.endswith("_grip_pad"):
            model.geom_rgba[g] = look["pad_rgba"]


def blender_profile(profile: dict, look: dict, station: str | None) -> dict:
    """The station's render profile with the look's film and the station's lighting."""
    out = copy.deepcopy(profile)
    out["film"] = {**out.get("film", {}), **look.get("film", {})}
    lighting = (look.get(f"lighting@{station}") if station else None) or look.get(
        "lighting"
    )
    if lighting:
        out["lighting"] = {**out.get("lighting", {}), **copy.deepcopy(lighting)}
    if look.get("cycles"):
        out["cycles"] = {**out.get("cycles", {}), **look["cycles"]}
    return out


def robot_appearance(look: dict, station: str | None, base: dict) -> dict:
    """The robot's appearance with the look's colours for the station."""
    out = copy.deepcopy(base)
    for name, finish in (
        (look.get("robot_appearance") or {}).get(station or "", {}).items()
    ):
        out[name] = {**out.get(name, {}), **finish}
    return out


def _shoulder(lin, knee=0.8):
    """Identity below the knee, then a tanh roll-off to 1."""
    lin = np.asarray(lin, float)
    k = float(knee)
    return np.where(lin <= k, lin, k + (1 - k) * np.tanh((lin - k) / (1 - k)))


def _curve(c: dict, xs, k: int):
    """One camera's response on channel k: a gain, then a monotone curve through knots."""
    g = float(np.asarray(c.get("gain", [1, 1, 1]), float)[k])
    return np.clip(
        np.interp(np.clip(xs * g, 0, 1), c["spline"]["x"], c["spline"]["y"]), 0, 1
    )


def camera_luts(look: dict, task: str) -> dict[str, np.ndarray]:
    """Per camera, a (1, 256, 3) RGB lookup table: the task's exposure and white balance, shoulder, response."""
    x = np.arange(256) / 255.0
    t = (look.get("tasks") or {}).get(task, {})
    gain = 2.0 ** float(t.get("exposure_ev", 0.0)) * np.asarray(
        t.get("white_balance", [1, 1, 1]), float
    )
    knee = float(look.get("shoulder", 0.8))
    out = {}
    for cam, c in (look.get("cameras") or {}).items():
        wb = (t.get("white_balance_cameras") or {}).get(cam, [1, 1, 1])
        g_cam = gain * np.asarray(wb, float)
        chans = []
        for k in range(3):
            xs = (
                linear_to_srgb(_shoulder(srgb_to_linear(x) * g_cam[k], knee))
                if t
                else x
            )
            chans.append(_curve(c, xs, k))
        out[cam] = (np.stack(chans, -1) * 255).round().astype(np.uint8)[None]
    return out


def _gain_lut(lut, gain):
    """A response table with an exposure gain in linear light before it; what passes white clips."""
    x = np.arange(256, dtype=np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) * gain
    lin = np.clip(lin, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    idx = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.intp)
    return np.ascontiguousarray(lut[:, idx, :])


def _mix_tables():
    """sRGB level -> linear (float32), and linear -> the nearest sRGB level in 2^16 bins.

    Each bin keeps its lower edge's level plus the one rounding point inside
    it (there is at most one: the points are at least 3e-4 apart).
    """
    x = np.arange(256) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    lin = lin.astype(np.float32)
    s = (np.arange(1, 256) - 0.5) / 255.0
    steps = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    n = 1 << 16
    lo = np.searchsorted(steps, np.arange(n) / n, side="right").astype(np.uint8)
    nxt = steps[np.minimum(lo.astype(int), 254)]
    th = np.where((lo < 255) & (nxt < (np.arange(n) + 1) / n), nxt, 2.0)
    return lin, lo, th.astype(np.float32), n


_MIX_LIN, _MIX_LO, _MIX_TH, _MIX_N = _mix_tables()


def room_mix(station_rgb: np.ndarray, alpha: np.ndarray, room_rgb: np.ndarray):
    """The station (RGB uint8, straight alpha) over the room's RGB, mixed in linear light."""
    a = alpha[..., None].astype(np.float32, copy=False)
    ls, lr = cv2.LUT(station_rgb, _MIX_LIN), cv2.LUT(room_rgb, _MIX_LIN)
    mixed = lr + (ls - lr) * a
    q = np.minimum(mixed * _MIX_N, _MIX_N - 1).astype(np.uint16)
    return _MIX_LO[q] + (mixed > _MIX_TH[q])


class CameraLook:
    """The per-camera processing after rendering, with each camera's auto exposure state."""

    def __init__(self, look: dict, task: str, station: str | None):
        self.look, self.station = look, station
        self.luts = camera_luts(look, task)
        self.exposure: dict[str, tuple[float, float]] = {}  # camera -> (gain, time)

    def reset(self) -> None:
        self.exposure = {}

    def apply(self, images: dict[str, np.ndarray], time_s: float) -> dict:
        """Process RGB frames rendered at simulation time ``time_s``, in place."""
        ae = self.look.get("auto_exposure") or {}
        for name, lut in self.luts.items():
            if name not in images:
                continue
            target = (ae.get("targets") or {}).get(name)
            if target is None:
                images[name] = cv2.LUT(images[name], lut)
                continue
            images[name] = self._expose(name, images[name], lut, target, ae, time_s)
        for name, sh in (self.look.get("sharpen") or {}).items():
            if name in images and float(sh.get("amount", 0)) > 0:
                im, amount = images[name], float(sh["amount"])
                blur = cv2.GaussianBlur(
                    im, (0, 0), float(sh["sigma_448"]) * im.shape[1] / 448.0
                )
                images[name] = cv2.addWeighted(im, 1 + amount, blur, -amount, 0)
        for name, sigma in (self.look.get(f"blur@{self.station}") or {}).items():
            if name in images and float(sigma) > 0:
                s = float(sigma) * images[name].shape[1] / 448.0
                images[name] = cv2.GaussianBlur(images[name], (0, 0), s)
        return images

    def _expose(self, name, raw, lut, target, ae, time_s):
        """Auto exposure: a gain in linear light before the response, steered so the
        frame's mean brightness approaches the camera's target; the first frame
        starts settled, later ones follow with time constant ``tau_s``."""
        lo, hi = ae.get("gain_range", [0.25, 8.0])
        prev = self.exposure.get(name)
        gain = prev[0] if prev else 1.0
        for _ in range(1 if prev else 8):
            out = cv2.LUT(raw, _gain_lut(lut, gain))
            small = cv2.resize(out, (112, 64), interpolation=cv2.INTER_AREA)
            mean = float(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).mean())
            if not prev:
                gain = float(np.clip(gain * (target / max(mean, 1.0)) ** 1.2, lo, hi))
        if prev:
            rate = 1.0 - math.exp(
                -max(time_s - prev[1], 0.0) / float(ae.get("tau_s", 0.3))
            )
            gain = float(np.clip(gain * (target / max(mean, 1.0)) ** rate, lo, hi))
        else:
            out = cv2.LUT(raw, _gain_lut(lut, gain))
        self.exposure[name] = (gain, time_s)
        return out
