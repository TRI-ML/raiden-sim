"""The ArUco markers of the stations' base boards, for ``rd calibrate --sim``.

Each YAM base carries a v3 board with a 3x3 grid of 6x6 ArUco markers (Raiden's
``raiden.calibration.boards``: IDs 217-225 on the right arm's board, 226-234 on
the left's). The station asset models the boards' shape only; this adds the
printed grid as a textured quad on each arm's base body, exactly where Raiden's
fidex solve assumes it is (``link_to_aruco_transform`` of the board's mount,
the left one mirrored as on the stations, moved from the calibration model's
base frame into the runtime one that the sim's base bodies use). So fidex
detects the markers in the sim's renders and solves the cameras' poses, which
the sim knows exactly. Off unless asked for (``--sim-markers true``; on in a
``raiden-sim station``), so other renders are unchanged.
"""

from __future__ import annotations

import cv2
import mujoco
import numpy as np

#: Texture size (pixels) of one board's grid: ~0.1 mm per pixel.
_PIXELS = 1024
#: Border printed around the grid, as a fraction of its side: none, the grid
#: fills the board's marker plate (the asset's ``board_<side>_markers``), as on
#: the stations, and the plate's bracket around it gives the outer markers
#: their contrast.
_MARGIN = 0.0
#: The quad floats this far in front of the board's face (m), clear of it.
_LIFT = 0.0004


def _raw_from_aruco(length: float) -> np.ndarray:
    """fidex's fixed board frame change (``fidex._board_raw_to_aruco``): the
    OpenCV board frame (corner origin, x right, y down the image, z into the
    board) from its centred 'aruco' frame (y and z flipped)."""
    M = np.eye(4)
    M[:3, :3] = np.diag([1.0, -1.0, -1.0])
    M[:3, 3] = [length / 2.0, length / 2.0, 0.0]
    return M


def board_markers() -> list[dict]:
    """Per arm: the grid image and its quad's pose in the arm's base frame."""
    from raiden.calibration.base_frame import LEGACY_TO_RUNTIME
    from raiden.calibration.boards import (
        BOARD_LENGTH,
        LEFT_BOARD,
        RIGHT_BOARD,
        board_grid,
        link_to_aruco_transform,
        load_bimanual_configs,
    )

    right, left = load_bimanual_configs(verbose=False)
    out = []
    for side, config, name in (
        ("right", right, RIGHT_BOARD),
        ("left", left, LEFT_BOARD),
    ):
        base_from_aruco = LEGACY_TO_RUNTIME @ link_to_aruco_transform(
            config.links[name]
        )
        base_from_raw = base_from_aruco @ np.linalg.inv(_raw_from_aruco(BOARD_LENGTH))
        margin = int(round(_PIXELS * _MARGIN))
        grid = board_grid(name).generateImage(
            (_PIXELS, _PIXELS), marginSize=0, borderBits=1
        )
        image = cv2.copyMakeBorder(
            grid, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255
        )
        out.append(
            {
                "side": side,
                "board": name,
                "base_from_raw": base_from_raw,
                "base_from_aruco": base_from_aruco,
                "length": BOARD_LENGTH,
                "extent": BOARD_LENGTH * (1 + 2 * _MARGIN),
                "offset": -BOARD_LENGTH * _MARGIN,
                "image": cv2.cvtColor(image, cv2.COLOR_GRAY2RGB),
            }
        )
    return out


def add_board_markers(spec: mujoco.MjSpec) -> None:
    """Add each base board's printed grid to ``spec`` (arm bodies ``<side>/arm``)."""
    for marker in board_markers():
        side, image = marker["side"], marker["image"]
        h, w = image.shape[:2]
        tex = spec.add_texture(
            name=f"calib_markers_{side}",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=w,
            height=h,
            nchannel=3,
        )
        # Rows top-down, as the quad's texcoords (v down the image) expect.
        tex.data = np.ascontiguousarray(image).tobytes()
        mat = spec.add_material(name=f"calib_markers_{side}")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"calib_markers_{side}"
        mat.specular, mat.shininess, mat.reflectance = 0.1, 0.1, 0.0
        # The quad, in the board's OpenCV frame: corners at the grid's margin,
        # lifted toward the viewer (-z), facing -z (so its winding is x, then y).
        o, e = marker["offset"], marker["extent"]
        corners = np.array(
            [[o, o], [o + e, o], [o + e, o + e], [o, o + e]], dtype=float
        )
        raw = np.column_stack([corners, np.full(4, -_LIFT)])
        T = marker["base_from_raw"]
        verts = (T[:3, :3] @ raw.T).T + T[:3, 3]
        uv = (corners - o) / e  # image x right, y down = OpenCV board x, y
        mesh = spec.add_mesh(name=f"calib_markers_{side}")
        mesh.uservert = verts.ravel().tolist()
        mesh.usertexcoord = uv.ravel().tolist()
        mesh.userface = [0, 3, 2, 0, 2, 1]
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        body = spec.body(f"{side}/arm")
        geom = body.add_geom(
            name=f"calib_markers_{side}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"calib_markers_{side}",
            material=f"calib_markers_{side}",
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
        geom.density = 0.0
