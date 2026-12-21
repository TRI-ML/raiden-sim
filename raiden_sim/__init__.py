"""Simulated YAM station for Raiden.

Install alongside Raiden and add ``--sim`` to any supported ``rd`` command.
The station's own controller, teleoperation, recorder, policy server and
converter run unchanged; this package only supplies simulated arms and
cameras (see :mod:`raiden_sim.backend`).
"""

import os as _os
import sys as _sys

# MuJoCo picks its OpenGL backend when it is first imported, and raiden_sim's
# modules import it, so the default is set here, before any of them (as raiden.cli
# does for rd). Set later, Linux gets GLFW, which needs a display: headless,
# `raiden-sim check`, `station` and `policy` failed with "gladLoadGL error".
# An explicit MUJOCO_GL still wins.
if _sys.platform == "darwin":
    _os.environ.setdefault("MUJOCO_GL", "cgl")
else:
    _os.environ.setdefault("MUJOCO_GL", "egl")
    _os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

__version__ = "0.4.0"
