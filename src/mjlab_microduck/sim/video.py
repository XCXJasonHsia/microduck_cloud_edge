"""Encode two synchronized RGB streams on the camera worker."""

from datetime import datetime
from pathlib import Path
import subprocess

from .camera import HEIGHT, WIDTH


class VideoPair:
    def __init__(self, fps):
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        self.directory = Path("results") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.directory.mkdir(parents=True)
        self.fps = fps
        self.start = None
        self.count = 0
        self.previous = None
        self.encoders = []
        try:
            for name in ("mujoco.mp4", "camera.mp4"):
                self.encoders.append(subprocess.Popen([
                    exe, "-loglevel", "error", "-nostdin", "-f", "rawvideo",
                    "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
                    "-framerate", str(fps), "-i", "pipe:0", "-an",
                    "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast",
                    "-crf", "18", "-pix_fmt", "yuv420p", str(self.directory / name),
                ], stdin=subprocess.PIPE, start_new_session=True))
        except BaseException:
            self.close(0)
            raise
        print(f"Recording MuJoCo and head camera to {self.directory.resolve()}", flush=True)

    def _write_until(self, timestamp):
        # Hold the last pair when rendering misses a deadline. Never queue raw frames.
        target = round((timestamp - self.start) * self.fps)
        while self.count < target:
            for encoder, pixels in zip(self.encoders, self.previous):
                encoder.stdin.write(pixels)
            self.count += 1

    def append(self, timestamp, scene, rgb):
        if self.start is None:
            self.start = timestamp
        else:
            self._write_until(timestamp)
        self.previous = (scene, rgb)

    def close(self, timestamp):
        try:
            if self.previous is not None:
                self._write_until(max(timestamp, self.start + 1 / self.fps))
        finally:
            for encoder in self.encoders:
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass
            codes = [encoder.wait() for encoder in self.encoders]
        if any(codes):
            raise RuntimeError(f"Video encoding failed in {self.directory}: {codes}")
        if self.count:
            print(f"Saved {self.count} frames per video in {self.directory.resolve()}")
