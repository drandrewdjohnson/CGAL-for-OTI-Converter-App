"""
OTI Converter — CGAL-backed geometry service.

Phase 1 endpoint: /offset-shell
  Builds a watertight denture-base shell from an intaglio (tissue) surface patch
  by voxel-SDF offset + reprojection, preserving the original intaglio topology
  so the browser-side pipeline (clearance / thickness / validation) is unchanged.

Why voxels: a per-vertex normal offset on an open, non-uniformly-tessellated
patch spikes and self-intersects. Offsetting through the signed distance field
of a *closed* volume is provably self-intersection-free; we then reproject the
original intaglio vertices onto the two offset isosurfaces so the output keeps
the exact [fit | polished | sidewall] vertex layout the client expects.
"""

import base64
from collections import defaultdict
from typing import List

import numpy as np
import trimesh
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

app = FastAPI(title="OTI CGAL Service")
# Permissive CORS so the browser app can call the service directly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Binary helpers (JSON-friendly transport: base64 of raw typed-array bytes)
# ---------------------------------------------------------------------------
def b64_to_arr(b64: str, dtype) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype=dtype).copy()


def arr_to_b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# Boundary loop tracing (edges used by exactly one triangle)
# ---------------------------------------------------------------------------
def boundary_loops(faces: np.ndarray) -> List[List[int]]:
    edge_count = defaultdict(int)
    for f in faces:
        for i in range(3):
            a, b = int(f[i]), int(f[(i + 1) % 3])
            edge_count[(min(a, b), max(a, b))] += 1
    adj = defaultdict(list)
    for (a, b), c in edge_count.items():
        if c == 1:
            adj[a].append(b)
            adj[b].append(a)
    loops = []
    visited = set()
    for start in adj:
        if start in visited:
            continue
        loop = [start]
        visited.add(start)
        if len(adj[start]) != 2:
            # Degenerate; skip
            continue
        prev, cur = start, adj[start][0]
        while cur != start and cur not in visited:
            loop.append(cur)
            visited.add(cur)
            nxts = [n for n in adj[cur] if n != prev]
            if not nxts:
                break
            prev, cur = cur, nxts[0]
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def close_mesh(patch: trimesh.Trimesh) -> trimesh.Trimesh:
    """Cap every boundary loop with a fan from its centroid -> watertight."""
    mesh = patch.copy()
    mesh.fill_holes()
    if mesh.is_watertight:
        return mesh
    loops = boundary_loops(mesh.faces)
    if not loops:
        return mesh
    verts = mesh.vertices.copy()
    new_faces = [mesh.faces]
    for loop in loops:
        centroid = verts[loop].mean(axis=0)
        c = len(verts)
        verts = np.vstack([verts, centroid])
        n = len(loop)
        for i in range(n):
            a, b = loop[i], loop[(i + 1) % n]
            new_faces.append([a, b, c])
    return trimesh.Trimesh(vertices=verts, faces=np.array(new_faces, dtype=np.int64), process=False)


# ---------------------------------------------------------------------------
# Core: voxel-SDF offset shell with topology-preserving reprojection
# ---------------------------------------------------------------------------
def offset_shell(positions: np.ndarray, indices: np.ndarray, tissue_dir: int,
                 relief: float, thickness: float):
    patch = trimesh.Trimesh(vertices=positions, faces=indices, process=False)

    # 1. Close the open patch into a watertight volume (cap on tissue side).
    closed = close_mesh(patch)

    # 2. Voxel pitch: ~0.25mm, but cap grid size to bound memory.
    bbox = closed.bounding_box.extents
    pitch = max(0.25, float(np.max(bbox)) / 300.0)

    vox = closed.voxelized(pitch=pitch).fill()
    matrix = vox.matrix
    origin = vox.origin

    # 3. Euclidean distance from each exterior voxel to the solid. EDT gives a
    #    smooth, self-intersection-free offset field (unlike binary dilation).
    dist_vox = distance_transform_edt(~matrix)
    relief_vox = relief / pitch
    pol_vox = (relief + thickness) / pitch

    # 4. Two offset isosurfaces: fit (at relief) and polished (at relief+thickness).
    solid_fit = (dist_vox <= relief_vox).astype(np.float32)
    solid_pol = (dist_vox <= pol_vox).astype(np.float32)
    fit_mesh = trimesh.voxel.matrix_to_marching_cubes(solid_fit, pitch=pitch, threshold=0.5)
    pol_mesh = trimesh.voxel.matrix_to_marching_cubes(solid_pol, pitch=pitch, threshold=0.5)
    fit_mesh.apply_translation(origin)
    pol_mesh.apply_translation(origin)

    # 5. Intaglio vertex normals oriented toward cameo (away from tissue).
    vn = patch.vertex_normals.copy()
    cameo_z = -tissue_dir
    if cameo_z != 0 and np.sign(vn[:, 2].mean()) != np.sign(cameo_z):
        vn = -vn

    # 6. Reproject each intaglio vertex onto the offset isosurfaces. The
    #    candidate (pos + normal*offset) sits on the cameo side, so the nearest
    #    voxel-surface vertex is the correct offset point — robust even with
    #    noisy normals. This preserves 1:1 fit<->polished correspondence.
    fit_tree = cKDTree(fit_mesh.vertices)
    pol_tree = cKDTree(pol_mesh.vertices)
    cand_fit = positions + vn * relief
    cand_pol = positions + vn * (relief + thickness)
    _, ifit = fit_tree.query(cand_fit)
    _, ipol = pol_tree.query(cand_pol)
    fit_pos = fit_mesh.vertices[ifit].astype(np.float32)
    pol_pos = pol_mesh.vertices[ipol].astype(np.float32)

    # 7. Assemble the shell in the [fit | polished | sidewall] layout the
    #    browser pipeline expects (matches src/lib/voxelOffsetShell.js).
    V = len(positions)
    shell_pos = np.concatenate([fit_pos, pol_pos], axis=0).astype(np.float32)
    fit_idx = indices.astype(np.uint32)
    pol_idx = (indices[:, [0, 2, 1]] + V).astype(np.uint32)  # reversed winding, offset
    loops = boundary_loops(indices)
    side = []
    for loop in loops:
        n = len(loop)
        for i in range(n):
            a, b = loop[i], loop[(i + 1) % n]
            side.append([a, b, b + V])
            side.append([a, b + V, a + V])
    side_idx = np.array(side, dtype=np.uint32) if side else np.zeros((0, 3), dtype=np.uint32)
    shell_idx = np.concatenate([fit_idx, pol_idx, side_idx], axis=0).reshape(-1).astype(np.uint32)

    intaglio_tri = len(fit_idx)
    cameo_tri = len(pol_idx) + len(side_idx)

    # 8. Orient the whole shell outward (positive signed volume) for rendering.
    if signed_volume(shell_pos, shell_idx) < 0:
        shell_idx = shell_idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1).astype(np.uint32)

    return shell_pos, shell_idx, intaglio_tri, cameo_tri


def signed_volume(pos: np.ndarray, idx: np.ndarray) -> float:
    idx = idx.reshape(-1, 3)
    v0 = pos[idx[:, 0]]
    v1 = pos[idx[:, 1]]
    v2 = pos[idx[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1 - v0, v2 - v0))) / 6.0)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
class OffsetRequest(BaseModel):
    positions: str = Field(..., description="base64(Float32Array) of intaglio vertex positions")
    indices: str = Field(..., description="base64(Uint32Array) of intaglio triangle indices")
    tissueDir: int = Field(..., description="-1 upper arch, +1 lower arch")
    relief: float = Field(..., ge=0, le=10)
    thickness: float = Field(..., ge=0, le=10)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/offset-shell")
def offset_shell_endpoint(req: OffsetRequest):
    positions = b64_to_arr(req.positions, np.float32).reshape(-1, 3)
    indices = b64_to_arr(req.indices, np.uint32).reshape(-1, 3)
    shell_pos, shell_idx, intaglio_tri, cameo_tri = offset_shell(
        positions, indices, req.tissueDir, req.relief, req.thickness
    )
    return {
        "positions": arr_to_b64(shell_pos),
        "indices": arr_to_b64(shell_idx),
        "intaglioTriCount": int(intaglio_tri),
        "cameoTriCount": int(cameo_tri),
    }
