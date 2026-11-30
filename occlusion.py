"""Finite UWB path intersection with scene mesh surfaces."""
from pathlib import Path

import numpy as np


def obj_triangles(path: Path):
    vertices, faces = [], []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        tokens = line.split("#", 1)[0].split()
        if tokens and tokens[0] == "v":
            vertices.append([float(value) for value in tokens[1:4]])
        elif tokens and tokens[0] == "f":
            if len(tokens) != 4:
                raise ValueError("遮挡计算需要三角面 OBJ，请在导出时勾选三角化。")
            indices = [int(token.split("/")[0]) for token in tokens[1:]]
            if 0 in indices or any(index < -len(vertices) for index in indices):
                raise ValueError("OBJ 含无效的顶点索引。")
            faces.append([index - 1 if index > 0 else len(vertices) + index for index in indices])
    if not faces:
        raise ValueError("模型只有线框或没有面。用于遮挡计算时请上传原始 FBX 或带三角面的 OBJ。")
    return np.asarray(vertices)[np.asarray(faces)]


def align(points, scale, offset, yaw_deg=0.0):
    angle = np.deg2rad(yaw_deg)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (points @ rotation.T) * scale + np.asarray(offset)


def blocked_links(trajectory, anchors, triangles):
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not np.isfinite(triangles).all():
        raise ValueError("模型含无效三角面。")
    points = np.vstack((trajectory, anchors))
    low, high = points.min(axis=0), points.max(axis=0)
    # Crop the intersection workload to the region reachable by UWB links.
    triangles = triangles[np.all((triangles.max(axis=1) >= low) &
                                   (triangles.min(axis=1) <= high), axis=1)]
    blocked = np.zeros((len(trajectory), len(anchors)), dtype=bool)
    if not len(triangles):
        return blocked
    lower, upper = triangles.min(axis=1), triangles.max(axis=1)
    for k, origin in enumerate(trajectory):
        for a, target in enumerate(anchors):
            ids = np.flatnonzero(np.all((upper >= np.minimum(origin, target)) &
                                       (lower <= np.maximum(origin, target)), axis=1))
            if not len(ids):
                continue
            tri = triangles[ids]
            direction = target - origin
            edge1, edge2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            cross = np.cross(direction, edge2)
            det = np.einsum("ij,ij->i", edge1, cross)
            inverse = np.divide(1., det, out=np.zeros_like(det), where=np.abs(det) > 1e-10)
            relative = origin - tri[:, 0]
            u = np.einsum("ij,ij->i", relative, cross) * inverse
            q = np.cross(relative, edge1)
            v = (q @ direction) * inverse
            t = np.einsum("ij,ij->i", edge2, q) * inverse
            blocked[k, a] = np.any((u >= -1e-9) & (v >= -1e-9) & (u+v <= 1+1e-9)
                                   & (t > 1e-6) & (t < 1-1e-6))
    return blocked
