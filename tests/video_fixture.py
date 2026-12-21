"""Generate three deterministic VP8 clips and truth, outside the static site."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def generate(out):
    out.mkdir(exist_ok=True, parents=True)
    width, height = 480, 270
    rng = np.random.default_rng(91611)
    for name, shade, blur in [
        ("sharp", 0.86, 1),
        ("shade", 0.58, 1),
        ("blur", 0.82, 11),
    ]:
        yy, xx = np.indices((height, width), dtype=float)
        grass = np.array([60.0, 131.0, 67.0]) + rng.normal(0, 5, (height, width, 3))
        grass[yy > 180] = np.array([146.0, 183.0, 190.0]) + rng.normal(
            0, 6, grass[yy > 180].shape
        )
        grass[:, 110:113, :] = 225
        truth = []
        command = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            "480x270",
            "-framerate",
            "48",
            "-i",
            "pipe:0",
            "-c:v",
            "libvpx",
            "-b:v",
            "900k",
            "-pix_fmt",
            "yuv420p",
            str(out / (name + ".webm")),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
            for i in range(48):
                f = i / 47
                x = 40 + 400 * f
                y = 71 + 182 * f * f
                r = 6.5 + 10 * f
                truth.append([x, y, r])
                a = (xx - x) / r
                b = (yy - y) / r
                d2 = a * a + b * b
                alpha = np.clip((1 - d2) * r * 0.5 + 0.5, 0, 1)
                depth = np.sqrt(np.clip(1 - d2, 0, 1))
                diffuse = np.maximum(0, depth * 0.76 - 0.53 * a - 0.34 * b)
                leather = np.array([30.0, 32.0, 216.0]) * (
                    shade + 0.48 * diffuse[..., None]
                )
                leather += 75 * diffuse[..., None] ** 10
                seam = (
                    np.abs(a * np.sin(f * 9) + b * np.cos(f * 9) - 0.12 * depth) < 0.065
                )
                leather[seam] = 0.50 * leather[seam] + 89
                rgb = grass * (1 - alpha[..., None]) + leather * alpha[..., None]
                if blur > 1:
                    kernel = np.zeros((blur, blur))
                    cv2.line(kernel, (0, 2), (blur - 1, 7), 1)
                    rgb = grass + cv2.filter2D(rgb - grass, -1, kernel / kernel.sum())
                enc.stdin.write(np.clip(rgb, 0, 255).astype("uint8").tobytes())
            enc.stdin.close()
            if enc.wait() != 0:
                raise RuntimeError("ffmpeg failed")
        (out / (name + ".json")).write_text(json.dumps(truth))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
