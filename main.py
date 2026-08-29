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


def smooth_closed_loop(points: np.ndarray, sigma_mm: float = 25.0, sample_count: int = 400) -> np.ndarray:
    """Arc-length Gaussian smoothing of a closed 3D loop. sigma_mm is a
    physical distance (mm), converted to sample-space sigma via the uniform
    arc-length spacing. Resamples, applies a periodic Gaussian kernel,
    compensates centroid shrinkage, and interpolates back to the original
    vertex positions — removes jagged stair-stepping without shrinking or
    distorting the loop's overall shape."""
    n = len(points)
    if n < 6:
        return points.copy().astype(np.float32)
    pts = points.astype(np.float64)
    # 1. cumulative arc length around the closed loop
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    cum = np.zeros(n)
    for i in range(1, n):
        cum[i] = cum[i - 1] + seg[i - 1]
    total = cum[-1] + seg[-1]
    if total < 1e-9:
        return points.copy().astype(np.float32)
    # 2. resample at uniform arc-length spacing (periodic)
    s_sample = np.linspace(0, total, sample_count, endpoint=False)
    spacing = total / sample_count
    resampled = np.empty((sample_count, 3), dtype=np.float64)
    for d in range(3):
        resampled[:, d] = np.interp(s_sample, cum, pts[:, d], period=total)
    # 3. periodic Gaussian convolution (sigma in sample units)
    sigma_s = max(1.0, sigma_mm / spacing)
    half = max(1, int(sigma_s * 3))
    k = np.arange(-half, half + 1, dtype=np.float64)
    kernel = np.exp(-(k ** 2) / (2.0 * sigma_s ** 2))
    kernel /= kernel.sum()
    smoothed = np.empty_like(resampled)
    for d in range(3):
        padded = np.concatenate([resampled[-half:, d], resampled[:, d], resampled[:half, d]])
        smoothed[:, d] = np.convolve(padded, kernel, mode="valid")
    # 4. shrinkage compensation (preserve average radius from centroid)
    sm_centroid = smoothed.mean(axis=0)
    sm_r = np.mean(np.linalg.norm(smoothed - sm_centroid, axis=1))
    if sm_r > 1e-9:
        orig_r = np.mean(np.linalg.norm(resampled - resampled.mean(axis=0), axis=1))
        smoothed = sm_centroid + (smoothed - sm_centroid) * (orig_r / sm_r)
    # 5. interpolate back to original vertex arc-length positions
    s_sm = np.linspace(0, total, sample_count, endpoint=False)
    out = np.empty((n, 3), dtype=np.float32)
    for d in range(3):
        out[:, d] = np.interp(cum, s_sm, smoothed[:, d], period=total)
    return out


def global_smooth_submesh(positions: np.ndarray, indices: np.ndarray,
                           sigma_mm: float = 25.0, iters: int = 6, lam: float = 0.33) -> np.ndarray:
    """Port of the JS pipeline's globalSmoothSubmesh: arc-length Gaussian on
    every boundary loop, then vectorized Laplacian smoothing of interior
    vertices with the boundary held at its smoothed positions. Removes the
    original scan's tessellation jaggedness BEFORE voxelization so the SDF,
    isosurfaces, and reprojected vertices all inherit a clean, smooth patch.
    The base shell is manufactured geometry (an offset of the patch), not
    anatomical tissue, so this smoothing is safe and desirable here."""
    n = len(positions)
    loops = boundary_loops(indices)
    is_boundary = np.zeros(n, dtype=bool)
    for loop in loops:
        is_boundary[loop] = True
    pos = positions.astype(np.float64).copy()
    # 1. arc-length Gaussian on each boundary loop
    for loop in loops:
        if len(loop) < 6:
            continue
        pos[loop] = smooth_closed_loop(pos[loop], sigma_mm=sigma_mm)
    # 2. directed edges for vectorized neighbor accumulation
    f = np.asarray(indices, dtype=np.int64)
    edges = np.vstack([
        np.column_stack([f[:, 0], f[:, 1]]),
        np.column_stack([f[:, 1], f[:, 0]]),
        np.column_stack([f[:, 1], f[:, 2]]),
        np.column_stack([f[:, 2], f[:, 1]]),
        np.column_stack([f[:, 2], f[:, 0]]),
        np.column_stack([f[:, 0], f[:, 2]]),
    ])
    src = edges[:, 0]
    dst = edges[:, 1]
    interior = ~is_boundary
    cur = pos.copy()
    # 3. Laplacian smooth interior, boundary fixed
    for _ in range(iters):
        nbr_sum = np.zeros_like(cur)
        np.add.at(nbr_sum, src, cur[dst])
        nbr_cnt = np.zeros(n, dtype=np.float64)
        np.add.at(nbr_cnt, src, 1.0)
        safe = np.maximum(nbr_cnt, 1.0)[:, None]
        avg = nbr_sum / safe
        nxt = np.where(interior[:, None], cur + lam * (avg - cur), cur)
        cur = nxt
    return cur.astype(np.float32)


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
# Isotropic remeshing of the intaglio patch
# ---------------------------------------------------------------------------
def remesh_patch(positions: np.ndarray, indices: np.ndarray, target_edge: float = 1.2,
                  max_iters: int = 4, smooth_iters: int = 0):
    """Subdivide long edges until triangles are near-uniform, then relax with
    light Laplacian smoothing. Produces a clean, evenly-spaced boundary loop
    so the voxel offset inherits a smooth perimeter instead of the original
    scan's jagged tessellation."""
    mesh = trimesh.Trimesh(vertices=positions, faces=indices, process=False)
    for _ in range(max_iters):
        if len(mesh.faces) == 0:
            break
        f = mesh.faces
        v = mesh.vertices
        e0 = np.linalg.norm(v[f[:, 1]] - v[f[:, 0]], axis=1)
        e1 = np.linalg.norm(v[f[:, 2]] - v[f[:, 1]], axis=1)
        e2 = np.linalg.norm(v[f[:, 0]] - v[f[:, 2]], axis=1)
        max_edge = np.maximum(np.maximum(e0, e1), e2)
        long_faces = np.where(max_edge > target_edge * 1.5)[0]
        if len(long_faces) == 0:
            break
        mesh = mesh.subdivide(face_index=long_faces)
    # No Laplacian smoothing: it distorts the intaglio (tissue) anatomy and
    # shrinks the open boundary. Subdivision alone creates uniform triangles
    # (new vertices are edge midpoints, exactly on the surface) and a more
    # finely-sampled boundary loop without moving any existing vertex.
    return mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32)


# ---------------------------------------------------------------------------
# Core: voxel-SDF offset shell with topology-preserving reprojection
# ---------------------------------------------------------------------------
def offset_shell(positions: np.ndarray, indices: np.ndarray, tissue_dir: int,
                  relief: float, thickness: float):
    # Remesh the intaglio patch for uniform triangles and a clean boundary
    # before offsetting. The original scan tessellation is irregular, which
    # produces a jagged boundary loop and rough offset surfaces.
    positions, indices = remesh_patch(positions, indices)
    # Smooth the patch geometry (boundary arc-length Gaussian + interior
    # Laplacian with boundary fixed) BEFORE voxelization. This removes the
    # original scan's tessellation jaggedness so the SDF, isosurfaces, and
    # reprojected vertices all inherit a clean, smooth patch — matching the
    # JS fallback's globalSmoothSubmesh. The base shell is an offset
    # (manufactured geometry), not anatomical tissue, so smoothing is safe.
    positions = global_smooth_submesh(positions, indices)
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

    # 6.5. Smooth the boundary loops. The original scan tessellation is
    #      irregular, so the reprojected boundary vertices inherit a jagged,
    #      stair-stepped perimeter. Arc-length Gaussian smoothing removes
    #      that noise; the same displacement is applied to both the fit and
    #      polished boundaries so the sidewall stays parallel and constant-width.
    loops = boundary_loops(indices)
    fit_pos = fit_pos.copy()
    pol_pos = pol_pos.copy()
    for loop in loops:
        if len(loop) < 6:
            continue
        smoothed = smooth_closed_loop(fit_pos[loop], sigma_mm=3.0)
        disp = smoothed - fit_pos[loop]
        fit_pos[loop] = smoothed
        pol_pos[loop] = pol_pos[loop] + disp

    # 7. Assemble the shell in the [fit | polished | sidewall] layout the
    #    browser pipeline expects (matches src/lib/voxelOffsetShell.js).
    V = len(positions)
    shell_pos = np.concatenate([fit_pos, pol_pos], axis=0).astype(np.float32)
    fit_idx = indices.astype(np.uint32)
    pol_idx = (indices[:, [0, 2, 1]] + V).astype(np.uint32)  # reversed winding, offset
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


class RemeshRequest(BaseModel):
    positions: str = Field(..., description="base64(Float32Array) of vertex positions")
    indices: str = Field(..., description="base64(Uint32Array) of triangle indices")
    target_edge: float = Field(0.5, ge=0.1, le=3.0)


@app.post("/remesh")
def remesh_endpoint(req: RemeshRequest):
    positions = b64_to_arr(req.positions, np.float32).reshape(-1, 3)
    indices = b64_to_arr(req.indices, np.uint32).reshape(-1, 3)
    out_pos, out_idx = remesh_patch(positions, indices, target_edge=req.target_edge)
    return {
        "positions": arr_to_b64(out_pos),
        "indices": arr_to_b64(out_idx),
    }
