"""World-space triangles of a glTF scene, for checking a benchmark route against the walls. numpy only."""

import base64
import json
from pathlib import Path

import numpy as np

COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _buffers(doc, folder):
    out = []
    for buffer in doc["buffers"]:
        uri = buffer["uri"]
        if uri.startswith("data:"):
            out.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            out.append((folder / uri).read_bytes())
    return out


def _accessor(doc, buffers, index):
    accessor = doc["accessors"][index]
    view = doc["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(COMPONENT[accessor["componentType"]])
    width = WIDTH[accessor["type"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", dtype.itemsize * width)
    data = np.frombuffer(buffers[view["buffer"]], np.uint8, count=stride * (accessor["count"] - 1) + dtype.itemsize * width, offset=offset)
    rows = np.lib.stride_tricks.as_strided(data, (accessor["count"], dtype.itemsize * width), (stride, 1))
    return np.ascontiguousarray(rows).view(dtype).reshape(accessor["count"], width)


def _matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], np.float64).reshape(4, 4).T
    translation = node.get("translation", [0, 0, 0])
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    scale = node.get("scale", [1, 1, 1])
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation * np.array(scale)
    matrix[:3, 3] = translation
    return matrix


def load_triangles(file):
    """Every triangle of the default scene as an (n, 3, 3) float64 array, in world space."""
    file = Path(file)
    doc = json.loads(file.read_text(encoding="utf-8"))
    buffers = _buffers(doc, file.parent)
    triangles = []

    def visit(index, parent):
        node = doc["nodes"][index]
        world = parent @ _matrix(node)
        if "mesh" in node:
            for primitive in doc["meshes"][node["mesh"]]["primitives"]:
                if primitive.get("mode", 4) != 4:
                    continue
                positions = _accessor(doc, buffers, primitive["attributes"]["POSITION"]).astype(np.float64)
                positions = positions @ world[:3, :3].T + world[:3, 3]
                if "indices" in primitive:
                    indices = _accessor(doc, buffers, primitive["indices"]).reshape(-1).astype(np.int64)
                else:
                    indices = np.arange(len(positions))
                triangles.append(positions[indices.reshape(-1, 3)])
        for child in node.get("children", []):
            visit(child, world)

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4))
    return np.concatenate(triangles)
