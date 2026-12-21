"""Clients for the released Raiden models (Hugging Face collection ``TRI-ML/raiden``).

Each model is served with its own code (see its model card); a client sends it
an :class:`Observation` the way the stations did and returns its plan, an
``(rows, 14)`` array of absolute joint targets (left arm, left gripper, right
arm, right gripper; grippers 0..1, 1 = open), row 0 at the capture tick.

=========  ==========================================  ==================================
model      checkpoint                                  server
=========  ==========================================  ==================================
pi05       TRI-ML/pi05-raiden-multitask                openpi websocket (yam_openpi)
foundry    TRI-ML/foundry-raiden-multitask             msgpack websocket (reset, chunks)
flexpi     TRI-ML/flexpi-raiden-multitask              openpi-style websocket (flex-pi)
cosmos3    TRI-ML/cosmos3-raiden-multitask             HTTP ``/edge_policy/act``
=========  ==========================================  ==================================

:data:`SETTINGS` holds how the stations' executor ran each model.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from importlib import resources

import cv2
import numpy as np

from raiden_sim.policy.executor import Settings

#: The cameras a model sees, by observation key.
CAMERAS = {
    "observation/image_head": "ego_camera",
    "observation/image_left_wrist": "left_wrist_camera",
    "observation/image_right_wrist": "right_wrist_camera",
}
#: The task prompts the policies were run with.
PROMPTS = {
    "HangMugs": "Place a mug tree in the middle of the table with three mugs spread around it, then hang each mug onto a branch of the tree by its handle.",
    "ToastBread": "Place the slice of bread in the toaster then place it on the plate when it is done",
    "PlaceTeaBagInTeapot": "Place the teabag into the teapot",
    "SweepBeans": "Sweep up the beans using the hand broom and dustpan then return the tools back to the table",
    "CleanUpSpill": "Pick up the mug and place it off to the side then use the towel to clean up the spill, return the towel to the side when done",
    "MakeCoffee": "Place the cup into the coffee maker, close the lid and place the mug underneath the spout",
    "SortUtensils": "Pick up every utensil and place it into the tray, grouped by type — forks in one compartment, knives in another, spoons in a third.",
    "BuildSprinkler": "Assemble the sprinkler and place it back on the table",
    "BikeRotorToolUse": "Use the supplied tool to tighten the lock ring onto the bike rotor",
}


@dataclass
class Observation:
    """What a model is sent at one tick.

    ``images`` are RGB camera frames by camera name, the right wrist turned
    180 degrees as the stations send it. ``state`` is the 14 measured joints
    (the grippers as the station reads them). ``previous`` is the observation
    one tick earlier, for models that take two frames; ``right_eyes`` are the
    cameras' right stereo views (raw orientation), for depth.
    """

    images: dict[str, np.ndarray]
    state: np.ndarray
    prompt: str
    previous: Observation | None = None
    right_eyes: dict[str, np.ndarray] = field(default_factory=dict)
    #: Each camera's intrinsics (3 x 3) at its frame's size, for depth.
    intrinsics: dict[str, np.ndarray] = field(default_factory=dict)


def upright(name: str, image: np.ndarray) -> np.ndarray:
    """A camera frame as the stations send it: the right wrist camera is mounted upside down."""
    return image[::-1, ::-1] if name == "right_wrist_camera" else image


# -- msgpack with numpy arrays (openpi's msgpack_numpy) ------------------------------
def _pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]
        )
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(obj) -> bytes:
    import msgpack

    return msgpack.packb(obj, default=_pack_array)


def unpackb(data: bytes):
    import msgpack

    return msgpack.unpackb(data, object_hook=_unpack_array)


class _Websocket:
    """A websocket that reconnects when a busy server drops it."""

    def __init__(self, uri: str, timeout: float = 120.0, retries: int = 4):
        self.uri, self.timeout, self.retries = uri, timeout, retries
        self.ws = None

    def connect(self):
        """Open the connection."""
        from websockets.sync.client import connect

        self.close()
        # No keepalive pings: the client may be busy rendering between requests.
        self.ws = connect(
            self.uri,
            compression=None,
            max_size=None,
            ping_interval=None,
            open_timeout=60,
        )

    def recv(self):
        reply = self.ws.recv(timeout=self.timeout)
        if isinstance(reply, str):  # servers answer an exception with its text
            raise RuntimeError(f"Policy server error:\n{reply}")
        return reply

    def request(self, data: bytes, on_reconnect=None) -> bytes:
        from websockets.exceptions import ConnectionClosed

        for attempt in range(self.retries + 1):
            try:
                if self.ws is None:
                    self.connect()
                    if on_reconnect:
                        on_reconnect()
                self.ws.send(data)
                return self.recv()
            except (ConnectionClosed, OSError, TimeoutError) as error:
                if attempt == self.retries:
                    raise
                print(
                    f"[policy] {type(error).__name__}: {error}; reconnecting",
                    flush=True,
                )
                self.close()
                time.sleep(2 + 3 * attempt)
        raise AssertionError("unreachable")

    def close(self) -> None:
        ws, self.ws = self.ws, None
        if ws is not None:
            try:
                ws.close()
            except Exception:  # noqa: BLE001 - the peer may already be gone
                pass


class Client:
    """A model server: ``infer(observation)`` returns its plan.

    Clients are made with the server's ``host:port`` and the task's prompt.
    """

    #: Whether :attr:`Observation.right_eyes` are needed.
    needs_depth = False

    def reset(self) -> None:
        """A new episode."""

    def infer(self, obs: Observation) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass


class Pi05(Client):
    """TRI-ML/pi05-raiden-multitask: openpi websocket, as the stations' openpi client.

    The frames go as the training videos have them, 1280 x 720 squeezed to
    448 x 256; the server resizes them with padding to 224 x 224.
    """

    SQUEEZE = (448, 256)

    def __init__(self, server: str, prompt: str = ""):
        host, port = server.rsplit(":", 1)
        self.ws = _Websocket(f"ws://{host}:{int(port)}")
        self.metadata = self._connect()

    def _connect(self):
        self.ws.connect()
        return unpackb(self.ws.recv())

    def message(self, obs: Observation) -> dict:
        out = {}
        for key, cam in CAMERAS.items():
            image = cv2.resize(
                obs.images[cam], self.SQUEEZE, interpolation=cv2.INTER_AREA
            )
            out[key] = np.ascontiguousarray(image)
        out["observation/state"] = np.asarray(obs.state, np.float32)
        out["prompt"] = obs.prompt
        return {"method": "infer", "obs": out}

    def infer(self, obs: Observation) -> np.ndarray:
        data = packb(self.message(obs))
        reply = self.ws.request(data, on_reconnect=lambda: unpackb(self.ws.recv()))
        return np.asarray(unpackb(reply)["actions"], dtype=float)

    def close(self) -> None:
        self.ws.close()


def _foundry_enc(obj):
    if isinstance(obj, np.ndarray):
        obj = np.ascontiguousarray(obj)
        return {
            "__ndarray__": True,
            "dtype": str(obj.dtype),
            "shape": list(obj.shape),
            "data": obj.tobytes(),
        }
    return obj


def _foundry_dec(obj):
    if "__ndarray__" in obj:
        return np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(
            obj["shape"]
        )
    return obj


class Foundry(Client):
    """TRI-ML/foundry-raiden-multitask over the stations' websocket protocol.

    ``reset`` starts an episode and the server answers with its contract
    (cameras, frame history, chunk length, frame geometry). Each request sends
    every camera as ``[frame(t-1), frame(t)]``, one 30 Hz tick apart, shrunk to
    the server's geometry with Lanczos as the stations do, the state the same
    way, and 5 flow steps.
    """

    NUM_STEPS = 5

    def __init__(self, server: str, prompt: str = ""):
        host, _, port = server.rpartition(":")
        self.ws = _Websocket(f"ws://{host or 'localhost'}:{int(port)}")
        self.prompt = prompt
        self.info: dict = {}
        self.calls = 0
        self.ws.connect()
        self._handshake()

    def _io(self, msg: dict, handshake=True) -> dict:
        import msgpack

        data = msgpack.packb(msg, default=_foundry_enc, use_bin_type=True)
        reply = self.ws.request(
            data, on_reconnect=self._handshake if handshake else None
        )
        return msgpack.unpackb(reply, object_hook=_foundry_dec, raw=False)

    def _handshake(self) -> None:
        reply = self._io({"type": "reset", "prompt": self.prompt}, handshake=False)
        if reply.get("type") != "reset_ack":
            raise RuntimeError(f"Unexpected reset reply from {self.ws.uri}: {reply}")
        self.info = reply
        self.cameras = tuple(reply.get("camera_names") or CAMERAS.values())
        self.history = int(reply.get("image_history") or 0)
        self.action_dim = int(reply.get("action_dim") or 14)
        if int(reply.get("row0_offset") or 0) != 0:
            raise RuntimeError("The Foundry server's row 0 is not the capture tick")
        self.geometry = _geometry(reply.get("geometry"))

    def reset(self) -> None:
        """A new episode for the server too."""
        self._handshake()

    def infer(self, obs: Observation) -> np.ndarray:
        state = np.asarray(obs.state, np.float32).reshape(-1)[:14]
        previous = obs.previous or obs
        now = {c: _shrink(obs.images[c], self.geometry) for c in self.cameras}
        before = {c: _shrink(previous.images[c], self.geometry) for c in self.cameras}
        before_state = np.asarray(previous.state, np.float32).reshape(-1)[:14]
        images = {c: [before[c], now[c]] for c in self.cameras} if self.history else now
        msg = {
            "type": "infer_chunk",
            "images": images,
            "proprio": np.stack([before_state, state]).astype(np.float32),
            "prompt": obs.prompt,
            "tick": self.calls,
            "num_steps": self.NUM_STEPS,
        }
        reply = self._io(msg)
        if reply.get("type") != "chunk":
            raise RuntimeError(f"Foundry server error: {reply.get('error', reply)}")
        chunk = np.asarray(reply["chunk"], np.float32).reshape(-1, self.action_dim)
        if not np.all(np.isfinite(chunk)):
            raise RuntimeError("The Foundry server returned a non-finite chunk")
        self.calls += 1
        return chunk.astype(float)

    def close(self) -> None:
        self.ws.close()


def _geometry(text):
    """A Foundry server's ``<W>x<H>_<METHOD>`` frame geometry, or None."""
    if not text:
        return None
    size, _, method = str(text).partition("_")
    w, _, h = size.partition("x")
    if method not in ("CENTER_CROP", "RESIZE_FIT", "RESIZE_NO_CROP"):
        raise ValueError(f"Unknown Foundry geometry {text!r}")
    return int(w), int(h), method


def _shrink(rgb: np.ndarray, geometry) -> np.ndarray:
    """A frame shrunk to the Foundry geometry as the stations' client does (never enlarged)."""
    img = np.asarray(rgb, np.uint8)
    if geometry is None:
        return img
    w, h, method = geometry
    H0, W0 = img.shape[:2]
    if H0 * W0 <= h * w:
        return img
    if method == "CENTER_CROP":
        scale = max(w / W0, h / H0)
        nw, nh = int(W0 * scale), int(H0 * scale)
        out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        left, top = (nw - w) // 2, (nh - h) // 2
        out = out[top : top + h, left : left + w]
    elif method == "RESIZE_FIT":
        scale = min(w / W0, h / H0)
        nw, nh = int(W0 * scale), int(H0 * scale)
        out = np.zeros((h, w, img.shape[2]), dtype=img.dtype)
        px, py = (w - nw) // 2, (h - nh) // 2
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        out[py : py + nh, px : px + nw] = resized
    else:
        out = cv2.resize(img, (w, h), interpolation=cv2.INTER_LANCZOS4)
    return img if out.shape[:2] != (h, w) else np.ascontiguousarray(out)


class FlexPi(Client):
    """TRI-ML/flexpi-raiden-multitask: the flex-pi server's openpi-style websocket.

    The frames are stretched to the server's per-camera sizes; the state is the
    32-D end-effector vector (each arm's grasp site in its base frame, as
    position and the rotation's first two rows, the grippers, the joints). A
    server that wants depth (``depth_required``) gets each camera's TRI Stereo
    depth of the rendered stereo pair, as the stations computed it. The reply's
    joint channels are the plan.
    """

    CAMS = {
        "observation/image_head": "cam_high",
        "observation/image_left_wrist": "cam_left_wrist",
        "observation/image_right_wrist": "cam_right_wrist",
    }
    #: The stations' ZED stereo baselines (m).
    BASELINE_M = {
        "ego_camera": 0.1199,
        "left_wrist_camera": 0.0630,
        "right_wrist_camera": 0.0630,
    }

    def __init__(self, server: str, prompt: str = ""):
        import mujoco

        host, port = server.replace("ws://", "").rsplit(":", 1)
        self.ws = _Websocket(f"ws://{host}:{int(port)}", timeout=60.0, retries=3)
        self.ws.connect()
        self.metadata = unpackb(self.ws.recv())
        m = self.metadata
        if int(m.get("action_dim") or 32) != 32 or int(m.get("state_dim") or 32) != 32:
            raise RuntimeError(f"Expected a 32-D Flex-pi server, got {m}")
        self.cam_hw = {
            c: tuple(int(v) for v in hw) for c, hw in m["per_cam_hw"].items()
        }
        self.needs_depth = bool(m.get("depth_required"))
        self._stereo = None
        xml = (
            resources.files("raiden_sim") / "kinematics" / "raiden_yam_4310_linear.xml"
        )
        self._fk_model = mujoco.MjModel.from_xml_string(xml.read_text())
        self._fk_data = mujoco.MjData(self._fk_model)
        self._site = self._fk_model.site("grasp_site").id

    def check_depth(self) -> None:
        """Fail now, not at the first plan, when this server wants depth and TRI Stereo
        cannot run here (its runtime and weights are not part of the install)."""
        if not self.needs_depth:
            return
        missing = []
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            missing.append(
                "onnxruntime: uv pip install --python .venv/bin/python "
                "onnxruntime-gpu kornia (Raiden's tri-stereo extra)"
            )
        from raiden.depth.tri_stereo import (
            TRIStereoOnnxDepthPredictor,
            _resolve_checkpoint,
        )

        if not TRIStereoOnnxDepthPredictor.model_available("c64"):
            missing.append(
                "the TRI Stereo weights: stereo_c64.onnx and stereo_c64.onnx.data from "
                "Raiden's weights/tri_stereo/ (Git LFS: git lfs pull in a "
                f"clone), copied to {_resolve_checkpoint('c64', 'onnx').parent}/"
            )
        if missing:
            raise RuntimeError(
                "This Flex-pi server wants depth (depth_required), computed with "
                "Raiden's TRI Stereo, which needs\n  - "
                + "\n  - ".join(missing)
                + "\nor serve Flex-pi RGB only (--infer-present-pointmap false)."
            )

    def _fk(self, q6):
        import mujoco

        self._fk_data.qpos[:] = 0.0
        self._fk_data.qpos[:6] = q6
        mujoco.mj_kinematics(self._fk_model, self._fk_data)
        xyz = self._fk_data.site_xpos[self._site].astype(np.float32)
        xmat = self._fk_data.site_xmat[self._site].reshape(3, 3)
        return xyz, xmat[:2, :3].flatten().astype(np.float32)

    def state32(self, state14) -> np.ndarray:
        st = np.asarray(state14, np.float32).reshape(-1)
        s = np.empty(32, np.float32)
        s[0:3], s[3:9] = self._fk(st[0:6])
        s[9:12], s[12:18] = self._fk(st[7:13])
        s[18], s[19] = st[6], st[13]
        s[20:26], s[26:32] = st[0:6], st[7:13]
        return s

    def message(self, obs: Observation) -> dict:
        state = np.asarray(obs.state, np.float32).reshape(-1)
        req = {}
        for key, cam in self.CAMS.items():
            h, w = self.cam_hw[cam]
            req[f"observation/image_{cam}"] = _stretch(obs.images[CAMERAS[key]], h, w)
        if self.needs_depth:
            self._depth(req, obs)
        req["observation/state"] = self.state32(state)
        if obs.prompt:
            req["prompt"] = str(obs.prompt)
        return req

    def _depth(self, req: dict, obs: Observation) -> None:
        """TRI Stereo depth (uint16 mm) and intrinsics per camera, at the server's sizes."""
        if self._stereo is None:
            from raiden.depth.tri_stereo import TRIStereoOnnxDepthPredictor

            self._stereo = TRIStereoOnnxDepthPredictor(variant="c64", use_cuda=True)
        for key, cam in self.CAMS.items():
            name = CAMERAS[key]
            left = cv2.cvtColor(
                np.ascontiguousarray(upright(name, obs.images[name])), cv2.COLOR_RGB2BGR
            )
            right = cv2.cvtColor(
                np.ascontiguousarray(obs.right_eyes[name]), cv2.COLOR_RGB2BGR
            )
            H, W = left.shape[:2]
            K = np.asarray(obs.intrinsics[name], float)
            depth = self._stereo.predict(
                left, right, float(K[0, 0]), self.BASELINE_M[name]
            )
            depth = np.asarray(depth, np.float32)
            if depth.shape != (H, W):
                depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
            d_mm = (depth * 1000.0).clip(0, 65535).astype(np.uint16)
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            if name == "right_wrist_camera":  # turned with its frame
                d_mm = d_mm[::-1, ::-1]
                cx, cy = (W - 1) - cx, (H - 1) - cy
            h, w = self.cam_hw[cam]
            d, fx, fy, cx, cy = _resize_depth(d_mm, fx, fy, cx, cy, h, w)
            req[f"observation/depth_{cam}"] = np.ascontiguousarray(d)
            req[f"observation/intrinsics_{cam}"] = np.array(
                [fx, fy, cx, cy], np.float32
            )

    def infer(self, obs: Observation) -> np.ndarray:
        reply = unpackb(self.ws.request(packb(self.message(obs))))
        a = np.asarray(reply["actions"], np.float32).reshape(-1, 32)
        out = np.empty((a.shape[0], 14), np.float32)
        out[:, 0:6], out[:, 6] = a[:, 20:26], a[:, 18]
        out[:, 7:13], out[:, 13] = a[:, 26:32], a[:, 19]
        if not len(out) or not np.isfinite(out).all():
            raise RuntimeError(f"Flex-pi returned unusable actions {out.shape}")
        return out.astype(float)

    def close(self) -> None:
        self.ws.close()


def _stretch(img, h, w):
    """A plain (w, h) bilinear resize (PIL), no aspect padding."""
    img = np.asarray(img, np.uint8)
    if img.shape[:2] == (h, w):
        return np.ascontiguousarray(img)
    from PIL import Image

    resized = Image.fromarray(img).resize((w, h), Image.BILINEAR)
    return np.ascontiguousarray(np.asarray(resized, np.uint8))


def _resize_depth(depth_mm, fx, fy, cx, cy, target_h, target_w):
    """Nearest-neighbour depth resize and the intrinsics scaled per axis."""
    src_h, src_w = depth_mm.shape
    if (src_h, src_w) == (target_h, target_w):
        return depth_mm, fx, fy, cx, cy
    ys = np.linspace(0, src_h - 1, target_h).round().astype(np.int64)
    xs = np.linspace(0, src_w - 1, target_w).round().astype(np.int64)
    sx = (target_w - 1) / (src_w - 1) if src_w > 1 else 1.0
    sy = (target_h - 1) / (src_h - 1) if src_h > 1 else 1.0
    return depth_mm[ys[:, None], xs[None, :]], fx * sx, fy * sy, cx * sx, cy * sy


def _json_encode(o):
    """json_numpy encoding."""
    from numpy.lib.format import dtype_to_descr

    if isinstance(o, (np.ndarray, np.generic)):
        a = np.ascontiguousarray(o)
        return {
            "__numpy__": base64.b64encode(a.tobytes()).decode(),
            "dtype": dtype_to_descr(a.dtype),
            "shape": list(a.shape),
        }
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _json_decode(d):
    from numpy.lib.format import descr_to_dtype

    if "__numpy__" in d:
        a = np.frombuffer(base64.b64decode(d["__numpy__"]), descr_to_dtype(d["dtype"]))
        return a.reshape(d["shape"]) if d["shape"] else a[0]
    return d


class Cosmos3(Client):
    """TRI-ML/cosmos3-raiden-multitask: HTTP ``/edge_policy/act`` with json_numpy.

    The frames are fitted inside 180 x 320 (area resampling, aspect kept) and
    sent raw: the server turns the right wrist itself. 2 denoising steps.
    """

    NUM_STEPS = 2
    SIZE = (180, 320)

    def __init__(self, server: str, prompt: str = "", timeout=60.0, retries=3):
        base = server if "://" in server else f"http://{server}"
        self.url = base.rstrip("/") + "/edge_policy/act"
        self.timeout, self.retries = timeout, retries
        health = base.rstrip("/") + "/edge_policy/health"
        with urllib.request.urlopen(health, timeout=timeout) as r:
            self.health = json.load(r)
        h = self.health
        if h.get("status") != "ok" or h.get("action_dim") != 14:
            raise RuntimeError(
                f"Cosmos3 server at {server} is not a ready 14-D policy: {h}"
            )
        conv = h.get("camera_conventions") or {}
        if (
            not h.get("rotate180_applied_server_side")
            or conv.get("right_wrist_camera") != "rotate180"
            or conv.get("left_wrist_camera") != "raw"
        ):
            raise RuntimeError(
                f"Expected the server to turn the right wrist, got {conv}"
            )
        self.tick = 0

    def reset(self) -> None:
        self.tick = 0

    def message(self, obs: Observation) -> dict:
        payload = {
            "instruction": obs.prompt,
            "state": np.asarray(obs.state, np.float32).reshape(-1),
            "num_steps": self.NUM_STEPS,
            "tick": self.tick,
        }
        for cam in CAMERAS.values():
            img = upright(cam, obs.images[cam])  # back to the raw view
            payload[cam] = np.ascontiguousarray(_fit(img, self.SIZE))
        return payload

    def infer(self, obs: Observation) -> np.ndarray:
        body = json.dumps(self.message(obs), default=_json_encode).encode()
        req = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read(), object_hook=_json_decode)
                break
            except urllib.error.HTTPError as e:
                raise RuntimeError(
                    f"Cosmos3 server error {e.code}: {e.read()[:500]!r}"
                ) from e
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                if attempt == self.retries:
                    raise
                time.sleep(1.0 + attempt)
        if "error" in out:
            raise RuntimeError(f"Cosmos3 server error: {out['error']}")
        actions = np.asarray(out["actions"], np.float32).reshape(-1, 14)
        if not len(actions) or not np.isfinite(actions).all():
            raise RuntimeError(f"Cosmos3 returned unusable actions {actions.shape}")
        self.tick += 1
        return actions.astype(float)


def _fit(img: np.ndarray, hw) -> np.ndarray:
    """Fit inside (H, W) with area resampling; never enlarged, aspect kept."""
    h, w = img.shape[:2]
    scale = min(1.0, hw[0] / h, hw[1] / w)
    if scale == 1.0:
        return img
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


MODELS = {"pi05": Pi05, "foundry": Foundry, "flexpi": FlexPi, "cosmos3": Cosmos3}
#: How the stations' executor ran each model.
SETTINGS = {
    "pi05": Settings(query_every=3, latency=3),
    "foundry": Settings(query_every=4, latency=4, lowpass=0.15),
    "flexpi": Settings(
        plan_mode="chunk",
        exec_rows=32,
        plan_pause_s=0.35,
        max_joint_delta=0.3,
        slew_cap=0.2,
    ),
    "cosmos3": Settings(
        query_every=14,
        latency=13,
        leash=0.2,
        lowpass=0.4,
        slew_cap=0.1,
        max_joint_delta=0.5,
    ),
}
#: Models that are sent the frames one tick before each request too.
TWO_FRAMES = {"foundry"}


def connect(model: str, server: str, prompt: str) -> Client:
    """A client of ``model``'s server at ``host:port``."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; one of {', '.join(MODELS)}")
    return MODELS[model](server, prompt)
