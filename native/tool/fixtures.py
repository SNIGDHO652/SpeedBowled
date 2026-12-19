"""Generate comparison images, a moving ball and a test-only ONNX network."""

import json
import os
import sys

import cv2
import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h

sys.path.insert(0, os.getcwd())
import app

os.makedirs("native/build/fixtures", exist_ok=True)
values = []
for i, (x, y, r, col) in enumerate(
    [
        (160, 90, 24, (20, 20, 195)),
        (225, 55, 29, (40, 15, 210)),
        (95, 96, 17, (150, 154, 150)),
        (8, 35, 12, (26, 32, 205)),
        (212, 174, 20, (135, 38, 36)),
    ]
):
    a = np.zeros((180, 320, 3), np.uint8)
    a[:] = (50, 110, 50)
    cv2.circle(a, (x, y), r, col, -1)
    cv2.imwrite(f"native/build/fixtures/a{i}.png", a)
    z = app.calibrate_image(a, x, y, 0.0725, 10, 40, 40)
    values.append([x, y, z["focal_length_px"], z["color"]["hsv"]])
print(values)
with open("native/build/fixtures/ref.json", "w") as dst:
    json.dump(values, dst)
w = cv2.VideoWriter(
    "native/build/fixtures/clip.avi", cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 180)
)
for i in range(35):
    a = np.zeros((180, 320, 3), np.uint8)
    a[:] = (50, 110, 50)
    cv2.circle(a, (27 + i * 7, 85), 9, (20, 20, 195), -1)
    w.write(a)
w.release()

x = h.make_tensor_value_info("input", T.FLOAT, [1, 3, 64, 64])
out = h.make_tensor_value_info("output", T.FLOAT, [1, 3])
w = h.make_tensor("W", T.FLOAT, [3, 3], [0.0] * 9)
b = h.make_tensor("b", T.FLOAT, [3], [0.0, 0.0, 0.22])
g = h.make_graph(
    [
        h.make_node("GlobalAveragePool", ["input"], ["f"]),
        h.make_node("Flatten", ["f"], ["t"]),
        h.make_node("Gemm", ["t", "W", "b"], ["output"]),
    ],
    "smoke",
    [x],
    [out],
    [w, b],
)
model = h.make_model(g, opset_imports=[h.make_opsetid("", 13)])
onnx.save(model, "native/build/fixtures/test.onnx")
