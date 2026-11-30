"""Convert the supplied Y-up, centimetre FBX to a lightweight Z-up OBJ."""
from pathlib import Path

import numpy as np


def load_fbx_edges(source: Path, *, include_triangles=False):
    import assimp_py as assimp

    try:
        scene = assimp.import_file(
            str(source), assimp.Process_Triangulate
            | assimp.Process_PreTransformVertices | assimp.Process_JoinIdenticalVertices)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("无法读取 FBX 模型，请检查文件或先转换为 OBJ。") from exc

    parts = []
    bounds = []
    faces = []
    for mesh in scene.meshes:
        vertices = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
        bounds.append(np.stack((vertices.min(0), vertices.max(0))))
        if not mesh.num_faces or len(mesh.indices) != 3 * mesh.num_faces:
            continue
        triangle = np.asarray(mesh.indices).reshape(-1, 3)
        if include_triangles:
            faces.append(vertices[triangle])
        # Merge UV and normal seams before detecting silhouette and crease edges.
        welded, reverse = np.unique(np.round(vertices, 2), axis=0, return_inverse=True)
        triangle = reverse[triangle]
        points = welded[triangle]
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        norm = np.linalg.norm(normals, axis=1)
        good = norm > 1e-10
        triangle, normals = triangle[good], normals[good] / norm[good, None]
        pair = np.sort(triangle[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        order = np.lexsort((pair[:, 1], pair[:, 0]))
        pair = pair[order]
        if not len(pair):
            continue
        starts = np.r_[0, np.flatnonzero(np.any(np.diff(pair, axis=0), axis=1)) + 1]
        counts = np.diff(np.r_[starts, len(pair)])
        keep = counts != 2
        shared = starts[counts == 2]
        keep[counts == 2] = np.einsum("ij,ij->i", normals[order[shared] // 3],
                                      normals[order[shared + 1] // 3]) < np.cos(np.deg2rad(25))
        edges = welded[pair[starts[keep]]]
        if len(edges):
            parts.append(edges)

    if not parts:
        raise ValueError('FBX 未找到可显示的网格边。')
    edges = np.concatenate(parts)
    length = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    # Retain long outlines and distribute other details across the scene.
    if len(edges) > 25000:
        long = np.argpartition(length, -8000)[-8000:]
        remaining = np.ones(len(edges), dtype=bool)
        remaining[long] = False
        candidates = np.flatnonzero(remaining)
        rng = np.random.default_rng(20261130)
        weights = np.sqrt(length[candidates])
        sample = rng.choice(candidates, 17000, replace=False, p=weights / weights.sum())
        edges = edges[np.r_[long, sample]]
    limits = np.asarray(bounds)
    low, high = limits[:, 0].min(0), limits[:, 1].max(0)
    origin = np.array([(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2])
    def local_coordinates(points):
        local = ((points - origin) / 100)[..., [0, 2, 1]]
        local[..., 1] *= -1
        return local

    wireframe = local_coordinates(edges)
    if include_triangles:
        return wireframe, local_coordinates(np.concatenate(faces))
    return wireframe
