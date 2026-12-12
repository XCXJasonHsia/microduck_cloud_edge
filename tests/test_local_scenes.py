"""Run from the repo root with .venv/bin/python tests/test_local_scenes.py."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_scene as scenes


class LocalScenes(unittest.TestCase):
    def test_layouts(self):
        base = mj.MjModel.from_xml_path(str(scenes.ROBOT / "scene.xml"))
        with tempfile.TemporaryDirectory(dir=scenes.SCENES) as tmp:
            with patch.object(scenes, "OUTPUT", Path(tmp)):
                for name in scenes.available():
                    with self.subTest(layout=name):
                        model = mj.MjModel.from_xml_path(str(scenes.build(name)))
                        self.check_model(model, base, name)

    def check_model(self, model, base, name):
        self.assertEqual(model.nu, base.nu)
        np.testing.assert_array_equal(model.actuator_trnid, base.actuator_trnid)
        np.testing.assert_allclose(model.key_qpos[:, :base.nq], base.key_qpos)
        for key in model.key_qpos:
            np.testing.assert_allclose(key[base.nq:], model.qpos0[base.nq:])
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, model.key("STAND").id)
        mj.mj_forward(model, data)

        def height(x, y):
            d = mj.mj_ray(model, data, np.array([x, y, 2.]), np.array([0., 0., -1.]),
                          None, True, -1, None)
            return 2 - d

        if name in ("complete", "terrain_test"):
            self.assertAlmostEqual(height(1.0501, 0), 0, delta=.0001)
            self.assertAlmostEqual(height(1.55, 0), .5 * np.tan(np.deg2rad(3)), places=5)
            self.assertAlmostEqual(height(1.70, -1.9), .02, places=5)
            self.assertGreater(height(-1.7, -1.4), 0)
        if name in ("complete", "living_room"):
            self.assertAlmostEqual(height(-1.36, 1.10), .411, places=5)
        if name in ("complete", "playground", "pickup_test"):
            model.opt.timestep = .005
            mj.mj_step(model, data, nstep=200)
            self.assertTrue(np.isfinite(data.qpos).all())
            self.assertAlmostEqual(data.time, 1.)
            for toy in ("ball", "cube", "peg", "duck", "bone", "ring"):
                joint = model.joint(toy + "_free")
                self.assertEqual(joint.type[0], mj.mjtJoint.mjJNT_FREE)
                pos = data.body(toy).xpos
                self.assertGreater(pos[2], 0)
                self.assertLess(np.linalg.norm(pos - model.body(toy).pos), .005)
            start = data.body("ball").xpos.copy()
            data.joint("ball_free").qvel[0] = .4
            mj.mj_step(model, data, nstep=40)
            self.assertGreater(data.body("ball").xpos[0] - start[0], .01)


if __name__ == "__main__":
    unittest.main()
