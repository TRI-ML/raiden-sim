"""raiden-sim picks MuJoCo's offscreen OpenGL backend before MuJoCo is imported."""

import os
import subprocess
import sys
import unittest

_PROBE = """
import raiden_sim.backend  # imports mujoco
from mujoco.rendering.classic import gl_context
print(gl_context.GLContext.__module__)
"""


def _env(**extra):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "DISPLAY")
    }
    return {**env, **extra}


class GLDefaultTest(unittest.TestCase):
    def test_importing_the_backend_selects_the_offscreen_backend(self):
        out = subprocess.run(
            [sys.executable, "-c", _PROBE],
            capture_output=True,
            text=True,
            env=_env(),
            timeout=300,
        )
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        expected = "mujoco.cgl" if sys.platform == "darwin" else "mujoco.egl"
        self.assertEqual(out.stdout.strip().splitlines()[-1], expected)

    def test_an_explicit_choice_wins(self):
        choice = "glfw" if sys.platform == "darwin" else "osmesa"
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                "import os, raiden_sim; print(os.environ['MUJOCO_GL'])",
            ],
            capture_output=True,
            text=True,
            env=_env(MUJOCO_GL=choice),
            timeout=120,
        )
        self.assertEqual(out.stdout.strip(), choice)


if __name__ == "__main__":
    unittest.main()
