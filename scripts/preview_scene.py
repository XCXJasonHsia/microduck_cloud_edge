"""Inspect the generated scene without ONNX. Space toggles physics, R resets."""
import argparse
import queue
import sys
import time

import mujoco
import mujoco.viewer

from build_scene import ROOT, available, build

sys.path.insert(0, str(ROOT / "src"))
from mjlab_microduck.sim.vision_monitor import add_camera_args, camera_overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", nargs="?", default="complete", choices=available())
    add_camera_args(parser)
    args = parser.parse_args()
    if not args.camera and (args.depth or args.tof):
        parser.error("--depth and --tof require the camera. Remove --no-camera.")
    model = mujoco.MjModel.from_xml_path(str(build(args.layout)))
    model.opt.timestep = .005
    data = mujoco.MjData(model)
    keys = queue.SimpleQueue()

    def reset():
        mujoco.mj_resetDataKeyframe(model, data, model.key("STAND").id)
        mujoco.mj_forward(model, data)

    reset()
    paused = True
    print("Preview paused. In viewer: Space = play/pause physics, R = reset. No policy.")
    with camera_overlay(model, data, args) as vision, \
         mujoco.viewer.launch_passive(model, data, key_callback=keys.put,
                                     show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            if args.layout != "pickup_test":
                viewer.cam.distance = 7.8
                viewer.cam.azimuth = 90
                viewer.cam.elevation = -62
        while viewer.is_running():
            start = time.monotonic()
            while not keys.empty():
                key = keys.get()
                if key == ord(" "):
                    paused = not paused
                elif key == ord("R"):
                    reset()
                    paused = True
            if not paused:
                mujoco.mj_step(model, data, nstep=4)
            if vision is not None:
                vision.update(data, viewer)
            viewer.sync()
            time.sleep(max(0, .02 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
