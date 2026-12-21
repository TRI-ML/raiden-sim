"""A short policy episode on a station of its own, with a stand-in model and no renderer."""

import unittest

import numpy as np

from tests._common import need_bundle


class Hold:
    """A model that plans to stay where the state says, its grippers closing."""

    needs_depth = False

    def __init__(self):
        self.states = []

    def reset(self):
        self.states = []

    def infer(self, obs):
        self.states.append(np.asarray(obs.state, float))
        assert obs.images["ego_camera"].shape == (720, 1280, 3)
        rows = np.tile(np.asarray(obs.state, float), (32, 1))
        rows[:, [6, 13]] = 0.2
        return rows

    def close(self):
        pass


class BlackCameras:
    key = None

    def start(self, fields):
        pass

    def render(self, data):
        names = (
            "scene_camera",
            "ego_camera",
            "left_wrist_camera",
            "right_wrist_camera",
        )
        return {n: np.zeros((720, 1280, 3), np.uint8) for n in names}

    def close(self):
        pass


@need_bundle
class EpisodeTest(unittest.TestCase):
    def episode(self, model="pi05"):
        from raiden_sim.policy.episode import Episode

        ep = Episode(
            "ToastBread", model, "-", renderer="mujoco", video=False, client=Hold()
        )
        ep.cameras = BlackCameras()
        return ep

    def test_an_episode_does_not_depend_on_the_ones_before(self):
        ep = self.episode()
        ep.run(1, seconds=0.5)
        first = ep.run(0, seconds=0.5)
        second = self.episode().run(0, seconds=0.5)
        self.assertEqual(first["query_ticks"], [0, 3, 6, 9, 12])
        self.assertEqual(first["trace"], second["trace"])
        self.assertIsNone(first["estop"])
        self.assertEqual(first["station"], "taro")
        commands = first["trace"]["command"]
        self.assertIsNone(commands[0])  # the first plan arrives at tick 3
        self.assertIsNotNone(commands[-1])
        states = ep.client.states  # since the episode's reset
        self.assertEqual(len(states), 5)
        self.assertTrue(all(s.shape == (14,) for s in states))

    def test_chunk_episode_holds_while_planning(self):
        ep = self.episode("flexpi")
        result = ep.run(1, seconds=0.4)
        self.assertEqual(result["query_ticks"], [0])
        self.assertIsNotNone(result["trace"]["command"][0])


if __name__ == "__main__":
    unittest.main()
