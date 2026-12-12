"""Local MuJoCo camera capture and viewer overlays, independent of policy inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
import time

import mujoco
import numpy as np

from .camera import FPS, HEIGHT, WIDTH, orient_head_camera
from .tof import COLS, MAX_RANGE, ROWS, STATUS_VALID, Tof


def add_camera_args(parser):
    parser.add_argument("--save_video", action="store_true",
                        help="Save synchronized MuJoCo and head RGB MP4s under results/.")
    parser.add_argument("--camera", action=argparse.BooleanOptionalAction, default=True,
                        help="Show the head RGB image in the viewer (default on).")
    parser.add_argument("--camera-fps", type=int, default=FPS, choices=range(1, 51), metavar="1-50",
                        help="Maximum capture rate for the camera overlays.")
    parser.add_argument("--depth", action="store_true", help="Show depth below RGB, white near to black at 4 m.")
    parser.add_argument("--tof", action="store_true", help="Show the simulated 8x8 ToF ranges below RGB.")


@contextmanager
def camera_overlay(model, data, args):
    if args.save_video and not args.camera:
        raise SystemExit("--save_video requires the head camera. Remove --no-camera.")
    if not args.camera:
        yield None
        return
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera") < 0:
        if args.save_video:
            raise SystemExit("--save_video requires a scene with head_camera.")
        print("WARNING: scene has no head_camera; skipping camera overlays.")
        yield None
        return
    monitor = VisionMonitor(model, depth=args.depth, tof=args.tof, fps=args.camera_fps,
                            save_video=args.save_video)
    try:
        mujoco.mj_camlight(model, data)
        print(f"Head camera: RGB {WIDTH}x{HEIGHT}, up to {args.camera_fps} fps (top right)")
        yield monitor
    finally:
        monitor.close()


@dataclass
class HeadFrame:
    time_s: float
    rgb: np.ndarray
    position_m: np.ndarray
    rotation: np.ndarray  # Camera to world. Forward is -rotation[:, 2].
    fovy_deg: float
    depth_m: np.ndarray | None = None
    tof_mm: np.ndarray | None = None
    tof_status: np.ndarray | None = None


class HeadCamera:
    """Synchronous capture for a MuJoCo model, owned by one rendering thread."""

    def __init__(self, model, *, depth=False, tof=False):
        self.camera_id = orient_head_camera(model)
        self.fovy = float(model.cam_fovy[self.camera_id])
        self.tof = Tof(model, model.site("tof").id) if tof else None
        self.depth = depth
        # Clip the lens housing without changing the main viewer or its depth mapping.
        render_model = copy(model)
        render_model.vis.map.znear = .025 / model.stat.extent
        self.renderer = mujoco.Renderer(render_model, height=HEIGHT, width=WIDTH)

    def close(self):
        self.renderer.close()

    def capture(self, data: mujoco.MjData) -> HeadFrame:
        """Read a frame after mj_forward or stepping the corrected model."""
        self.renderer.update_scene(data, camera=self.camera_id)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        frame = HeadFrame(
            data.time, self.renderer.render(), data.cam_xpos[self.camera_id].copy(),
            data.cam_xmat[self.camera_id].reshape(3, 3).copy(), self.fovy,
        )
        if self.depth:
            self.renderer.enable_depth_rendering()
            try:
                frame.depth_m = self.renderer.render()
            finally:
                self.renderer.disable_depth_rendering()
        if self.tof:
            distance, status = self.tof.frame(data)
            frame.tof_mm = np.asarray(distance, dtype=np.uint16).reshape(ROWS, COLS)
            frame.tof_status = np.asarray(status, dtype=np.uint8).reshape(ROWS, COLS)
        return frame


class VisionMonitor:
    """One in-flight frame at most. Keep GL operations off the control thread."""

    def __init__(self, model, *, depth=False, tof=False, fps=FPS, save_video=False):
        orient_head_camera(model)
        self.model = copy(model)
        self.data = mujoco.MjData(self.model)
        self.period = 1 / fps
        self.next_frame = 0.
        self.latest: HeadFrame | None = None
        self._label_shown = False
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="head-camera")
        # Do not race GLFW initialization with launch_passive.
        try:
            self.camera = self.worker.submit(HeadCamera, self.model, depth=depth, tof=tof).result()
        except BaseException:
            self.worker.shutdown()
            raise
        self.pending = None
        self.video = None
        self.video_fps = fps if save_video else None

    def close(self):
        end = time.monotonic()
        try:
            if self.pending is not None:
                self.pending.result()
        finally:
            try:
                if self.video is not None:
                    self.worker.submit(self.video.close, end).result()
            finally:
                self.worker.submit(self.camera.close).result()
                self.worker.shutdown()

    def _capture(self, timestamp, view_camera):
        mujoco.mj_forward(self.model, self.data)
        frame = self.camera.capture(self.data)
        if view_camera is not None:
            if self.video is None:
                from .video import VideoPair
                self.video = VideoPair(self.video_fps)
            renderer = self.camera.renderer
            renderer.update_scene(self.data, camera=view_camera)
            self.video.append(timestamp, renderer.render(), frame.rgb)
        return frame

    def update(self, data, viewer):
        """Copy poses only when the previous readback has finished."""
        if self.pending is not None:
            if not self.pending.done():
                return
            self.latest = self.pending.result()
            self.pending = None
            self._display(self.latest, viewer)
        now = time.monotonic()
        if now < self.next_frame:
            return
        self.next_frame = now + self.period
        self.data.time = data.time
        self.data.qpos[:] = data.qpos
        self.data.mocap_pos[:] = data.mocap_pos
        self.data.mocap_quat[:] = data.mocap_quat
        view_camera = None
        if self.video_fps:
            with viewer.lock():
                view_camera = copy(viewer.cam)
        self.pending = self.worker.submit(self._capture, now, view_camera)

    def _display(self, frame, viewer):
        """RGB, optional metric depth and ToF. Near is bright, far is dark."""
        view = viewer.viewport
        if view is None or view.width < 96 or view.height < 96:
            return
        # On WSLg with both side panels hidden, MuJoCo 3.10 can omit the
        # image-only overlay. A persistent text pass before images fixes it.
        if not self._label_shown:
            channels = ["RGB"]
            if frame.depth_m is not None:
                channels.append("Depth")
            if frame.tof_mm is not None:
                channels.append("ToF")
            viewer.set_texts((None, None, "Head camera   " + " / ".join(channels), ""))
            self._label_shown = True
        # Keep the centre free even on a small WSL desktop.
        scale = min(24, view.width // 48, (view.height - 32) // 32)
        width, height = 16 * scale, 9 * scale
        y = view.height - 8
        images = []

        def panel(pixels, w, h):
            nonlocal y
            rows = np.arange(h) * pixels.shape[0] // h
            cols = np.arange(w) * pixels.shape[1] // w
            small = pixels[rows[:, None], cols]
            if small.ndim == 2:
                gray = (255 * (1 - np.clip(small / MAX_RANGE, 0, 1))).astype(np.uint8)
                small = np.repeat(gray[:, :, None], 3, axis=2)
            # Border only the downsampled display, never the captured data.
            small[[0, -1], :] = 255
            small[:, [0, -1]] = 255
            rect = mujoco.MjrRect(view.width - w - 8, y - h, w, h)
            images.append((rect, small))
            y -= h + 6

        panel(frame.rgb, width, height)
        if frame.depth_m is not None:
            panel(frame.depth_m, width, height)
        if frame.tof_mm is not None:
            metres = np.where(frame.tof_status == STATUS_VALID, frame.tof_mm / 1000, MAX_RANGE)
            panel(metres, 8 * scale, 8 * scale)
        viewer.set_images(images)
