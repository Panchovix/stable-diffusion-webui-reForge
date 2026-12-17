"""Pure-PyTorch/NumPy 3D geometry extraction, vertex painting, GLB/PLY serialization, and artifact saving."""

from __future__ import annotations

from datetime import datetime
import json
import os
import struct
import uuid
from io import BytesIO
from typing import Any

import numpy as np
import torch


def voxel_to_mesh_basic(voxels: torch.Tensor, threshold: float = 0.6, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract exposed surface triangles from a binary occupancy voxel grid (normalized to [-1, 1])."""
    dev = device if device is not None else torch.device("cpu")
    grid = voxels.squeeze(0) if voxels.ndim == 4 else voxels
    grid = grid.to(dev)

    binary = (grid > float(threshold)).float()
    padded = torch.nn.functional.pad(binary, (1, 1, 1, 1, 1, 1), "constant", 0.0)
    d_dim, h_dim, w_dim = binary.shape

    neighbors = torch.tensor(
        [[0, 0, 1], [0, 0, -1], [0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0]],
        device=dev,
        dtype=torch.long,
    )
    z, y, x = torch.meshgrid(
        torch.arange(d_dim, device=dev),
        torch.arange(h_dim, device=dev),
        torch.arange(w_dim, device=dev),
        indexing="ij",
    )
    voxel_indices = torch.stack([z.flatten(), y.flatten(), x.flatten()], dim=1)
    solid_indices = voxel_indices[binary.flatten() > 0]
    if solid_indices.shape[0] == 0:
        return torch.zeros((0, 3), dtype=torch.float32), torch.zeros((0, 3), dtype=torch.long)

    corner_offsets = [
        torch.tensor([[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 1]], device=dev),
        torch.tensor([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], device=dev),
        torch.tensor([[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]], device=dev),
        torch.tensor([[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]], device=dev),
        torch.tensor([[1, 0, 1], [1, 1, 1], [1, 1, 0], [1, 0, 0]], device=dev),
        torch.tensor([[0, 1, 0], [0, 1, 1], [0, 0, 1], [0, 0, 0]], device=dev),
    ]

    all_vertices = []
    all_indices = []
    vertex_count = 0
    for face_idx, offset in enumerate(neighbors):
        padded_idx = solid_indices + offset + 1
        exposed = padded[padded_idx[:, 0], padded_idx[:, 1], padded_idx[:, 2]] == 0
        if not exposed.any():
            continue
        exposed_idx = solid_indices[exposed]
        face_verts = exposed_idx.unsqueeze(1) + corner_offsets[face_idx].unsqueeze(0)
        all_vertices.append(face_verts.reshape(-1, 3))
        n_faces = exposed_idx.shape[0]
        f_idx = torch.arange(vertex_count, vertex_count + 4 * n_faces, device=dev).reshape(-1, 4)
        all_indices.append(torch.stack([f_idx[:, 0], f_idx[:, 1], f_idx[:, 2]], dim=1))
        all_indices.append(torch.stack([f_idx[:, 0], f_idx[:, 2], f_idx[:, 3]], dim=1))
        vertex_count += 4 * n_faces

    if not all_vertices:
        return torch.zeros((0, 3), dtype=torch.float32), torch.zeros((0, 3), dtype=torch.long)

    vertices = torch.cat(all_vertices, dim=0).float()
    faces = torch.cat(all_indices, dim=0).long()
    v_max = float(max(d_dim, h_dim, w_dim))
    if v_max > 0:
        vertices = (vertices - v_max / 2.0) / (v_max / 2.0)
    return torch.fliplr(vertices).cpu(), faces.cpu()


def voxel_to_mesh_surfnet(voxels: torch.Tensor, threshold: float = 0.6, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized Surface Nets extraction from a scalar occupancy voxel grid (normalized to [-1, 1])."""
    dev = device if device is not None else torch.device("cpu")
    grid = voxels.squeeze(0) if voxels.ndim == 4 else voxels
    grid = grid.to(dev).float()
    d_dim, h_dim, w_dim = grid.shape

    padded = torch.nn.functional.pad(grid, (1, 1, 1, 1, 1, 1), "constant", 0.0)
    z, y, x = torch.meshgrid(
        torch.arange(d_dim, device=dev),
        torch.arange(h_dim, device=dev),
        torch.arange(w_dim, device=dev),
        indexing="ij",
    )
    cell_pos = torch.stack([z.flatten(), y.flatten(), x.flatten()], dim=1)

    corner_offsets = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
        device=dev,
        dtype=torch.long,
    )
    pos = cell_pos.unsqueeze(1) + corner_offsets.unsqueeze(0)
    corner_values = padded[pos[:, :, 0], pos[:, :, 1], pos[:, :, 2]]
    corner_signs = corner_values > float(threshold)
    surface_mask = torch.any(corner_signs, dim=1) & torch.any(~corner_signs, dim=1)

    active_cells = cell_pos[surface_mask]
    if active_cells.shape[0] == 0:
        return torch.zeros((0, 3), dtype=torch.float32), torch.zeros((0, 3), dtype=torch.long)

    active_signs = corner_signs[surface_mask]
    active_values = corner_values[surface_mask]
    n_active = active_cells.shape[0]

    edges = (
        (0, 1), (0, 2), (0, 4), (1, 3),
        (1, 5), (2, 3), (2, 6), (3, 7),
        (4, 5), (4, 6), (5, 7), (6, 7),
    )
    sum_pts = torch.zeros((n_active, 3), dtype=torch.float32, device=dev)
    cnt_pts = torch.zeros((n_active,), dtype=torch.int32, device=dev)
    corner_f = corner_offsets.float()

    for e1, e2 in edges:
        crossing = active_signs[:, e1] != active_signs[:, e2]
        if not crossing.any():
            continue
        idx = torch.nonzero(crossing, as_tuple=True)[0]
        v1 = active_values[idx, e1]
        v2 = active_values[idx, e2]
        denom = v2 - v1
        t = torch.where(denom != 0, (float(threshold) - v1) / torch.where(denom != 0, denom, torch.ones_like(denom)), torch.full_like(v1, 0.5))
        pts = corner_f[e1].unsqueeze(0) + t.unsqueeze(1) * (corner_f[e2] - corner_f[e1]).unsqueeze(0)
        sum_pts.index_add_(0, idx, pts)
        cnt_pts.index_add_(0, idx, torch.ones(idx.shape[0], dtype=torch.int32, device=dev))

    valid_mask = cnt_pts > 0
    if not valid_mask.any():
        return torch.zeros((0, 3), dtype=torch.float32), torch.zeros((0, 3), dtype=torch.long)

    valid_cells = active_cells[valid_mask]
    valid_signs = active_signs[valid_mask]
    final_vertices = sum_pts[valid_mask] / cnt_pts[valid_mask].float().unsqueeze(1) + valid_cells.float()

    inside_f = valid_signs.float()
    outside_f = (~valid_signs).float()
    inside_pos = (inside_f.unsqueeze(-1) * corner_f.unsqueeze(0)).sum(dim=1) / inside_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    outside_pos = (outside_f.unsqueeze(-1) * corner_f.unsqueeze(0)).sum(dim=1) / outside_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    gradients = inside_pos - outside_pos

    stride_h = w_dim
    stride_d = h_dim * w_dim
    valid_flat = valid_cells[:, 0] * stride_d + valid_cells[:, 1] * stride_h + valid_cells[:, 2]
    order = torch.argsort(valid_flat)
    sorted_flat = valid_flat[order]
    sorted_vids = order

    def _lookup_ids(coords_3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        in_bounds = (
            (coords_3[:, 0] >= 0) & (coords_3[:, 0] < d_dim)
            & (coords_3[:, 1] >= 0) & (coords_3[:, 1] < h_dim)
            & (coords_3[:, 2] >= 0) & (coords_3[:, 2] < w_dim)
        )
        q_flat = (
            coords_3[:, 0].clamp(0, d_dim - 1) * stride_d
            + coords_3[:, 1].clamp(0, h_dim - 1) * stride_h
            + coords_3[:, 2].clamp(0, w_dim - 1)
        )
        pos_idx = torch.searchsorted(sorted_flat, q_flat).clamp_max(sorted_flat.shape[0] - 1)
        hit = in_bounds & (sorted_flat[pos_idx] == q_flat)
        return sorted_vids[pos_idx], hit

    pos_dirs = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]], device=dev, dtype=torch.long)
    cross_products = [
        torch.linalg.cross(pos_dirs[i].float(), pos_dirs[j].float())
        for i in range(3)
        for j in range(i + 1, 3)
    ]

    v0_all = torch.arange(valid_cells.shape[0], device=dev, dtype=torch.long)
    faces_list = []
    for pair_idx, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        dir_i, dir_j = pos_dirs[i], pos_dirs[j]
        v1_all, hit1 = _lookup_ids(valid_cells + dir_i)
        v2_all, hit2 = _lookup_ids(valid_cells + dir_j)
        v3_all, hit3 = _lookup_ids(valid_cells + dir_i + dir_j)
        quad_ok = hit1 & hit2 & hit3
        if not quad_ok.any():
            continue
        v0 = v0_all[quad_ok]
        v1 = v1_all[quad_ok]
        v2 = v2_all[quad_ok]
        v3 = v3_all[quad_ok]
        align = torch.matmul(gradients[quad_ok], cross_products[pair_idx]) > 0

        pos_t1 = torch.stack([v0, v1, v3], dim=1)
        pos_t2 = torch.stack([v0, v3, v2], dim=1)
        neg_t1 = torch.stack([v0, v3, v1], dim=1)
        neg_t2 = torch.stack([v0, v2, v3], dim=1)
        t1 = torch.where(align.unsqueeze(1), pos_t1, neg_t1)
        t2 = torch.where(align.unsqueeze(1), pos_t2, neg_t2)
        faces_list.append(t1)
        faces_list.append(t2)

    faces = torch.cat(faces_list, dim=0) if faces_list else torch.zeros((0, 3), dtype=torch.long, device=dev)
    v_max = float(max(d_dim, h_dim, w_dim))
    if v_max > 0:
        final_vertices = (final_vertices - v_max / 2.0) / (v_max / 2.0)
    return torch.fliplr(final_vertices).cpu(), faces.cpu()


def compute_vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Compute area-weighted unit vertex normals in shape (N, 3)."""
    verts = vertices.detach().cpu().float()
    if faces.numel() == 0 or verts.shape[0] == 0:
        return torch.zeros_like(verts)
    tri = faces.detach().cpu().long()
    v0, v1, v2 = verts[tri[:, 0]], verts[tri[:, 1]], verts[tri[:, 2]]
    fn = torch.linalg.cross(v1 - v0, v2 - v0)
    vn = torch.zeros_like(verts)
    for k in range(3):
        vn.index_add_(0, tri[:, k], fn)
    norms = vn.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return vn / norms


def paint_mesh_with_voxels(
    vertices: torch.Tensor,
    voxel_coords: torch.Tensor,
    voxel_colors: torch.Tensor,
    resolution: int,
) -> torch.Tensor:
    """Assign linear RGB vertex colors in [0, 1] by nearest sparse voxel in [-0.5, 0.5]^3."""
    if voxel_coords.numel() == 0 or vertices.shape[0] == 0:
        return torch.zeros((vertices.shape[0], 3), dtype=torch.float32)

    coords = voxel_coords[:, 1:] if voxel_coords.ndim == 2 and voxel_coords.shape[-1] == 4 else voxel_coords
    voxel_pos = coords.detach().cpu().float() * (1.0 / float(resolution)) - 0.5
    verts = vertices.detach().cpu().float()

    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(voxel_pos.numpy())
        _, nearest_np = tree.query(verts.numpy(), k=1, workers=-1)
        nearest_idx = torch.from_numpy(nearest_np).long()
    except Exception:
        chunks = []
        vpos_dev = voxel_pos.to(device=vertices.device)
        v_dev = vertices.detach().float()
        step = 2048
        for start in range(0, v_dev.shape[0], step):
            dists = torch.cdist(v_dev[start : start + step], vpos_dev)
            chunks.append(dists.argmin(dim=1).cpu())
        nearest_idx = torch.cat(chunks, dim=0)

    rgb = voxel_colors.detach().cpu().float()[nearest_idx, :3].clamp(0.0, 1.0)
    return torch.pow(rgb, 2.2)


def _pad4_zeros(buf: bytes) -> bytes:
    rem = len(buf) % 4
    return buf if rem == 0 else buf + b"\x00" * (4 - rem)


def _pad4_spaces(buf: bytes) -> bytes:
    rem = len(buf) % 4
    return buf if rem == 0 else buf + b" " * (4 - rem)


def save_glb(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    filepath: str | None = None,
    *,
    vertex_colors: torch.Tensor | None = None,
    normals: torch.Tensor | None = None,
    uvs: torch.Tensor | None = None,
    texture_image=None,
    metallic_roughness_image=None,
    unlit: bool = False,
    metadata: dict[str, Any] | None = None,
) -> bytes | str:
    """Serialize mesh geometry and optional vertex colors/normals/textures as glTF 2.0 binary (.glb)."""
    verts_np = vertices.detach().cpu().numpy().astype(np.float32)
    faces_signed = faces.detach().cpu().numpy().astype(np.int64)
    if verts_np.shape[0] == 0:
        raise ValueError("save_glb: vertices tensor is empty")
    if faces_signed.size > 0 and (faces_signed.min() < 0 or faces_signed.max() >= verts_np.shape[0]):
        raise ValueError("save_glb: triangle index out of range")
    faces_np = faces_signed.astype(np.uint32)

    uvs_np = uvs.detach().cpu().numpy().astype(np.float32) if uvs is not None else None
    colors_np = vertex_colors.detach().cpu().numpy().astype(np.float32).clip(0.0, 1.0) if vertex_colors is not None else None
    normals_np = normals.detach().cpu().numpy().astype(np.float32) if normals is not None else None

    def _png_bytes(img) -> bytes:
        if img is None:
            return b""
        buf = BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    blobs = [
        ("vertices", verts_np.tobytes()),
        ("indices", faces_np.tobytes()),
        ("uvs", uvs_np.tobytes() if uvs_np is not None else b""),
        ("colors", colors_np.tobytes() if colors_np is not None else b""),
        ("normals", normals_np.tobytes() if normals_np is not None else b""),
        ("texture", _png_bytes(texture_image)),
        ("mr", _png_bytes(metallic_roughness_image)),
    ]
    offsets: dict[str, int] = {}
    lengths: dict[str, int] = {}
    parts: list[bytes] = []
    acc = 0
    for key, raw in blobs:
        padded = _pad4_zeros(raw)
        offsets[key] = acc
        lengths[key] = len(raw)
        acc += len(padded)
        parts.append(padded)
    bin_data = b"".join(parts)

    buffer_views = [
        {"buffer": 0, "byteOffset": offsets["vertices"], "byteLength": lengths["vertices"], "target": 34962},
        {"buffer": 0, "byteOffset": offsets["indices"], "byteLength": lengths["indices"], "target": 34963},
    ]
    accessors = [
        {
            "bufferView": 0,
            "byteOffset": 0,
            "componentType": 5126,
            "count": int(verts_np.shape[0]),
            "type": "VEC3",
            "max": verts_np.max(axis=0).tolist(),
            "min": verts_np.min(axis=0).tolist(),
        },
        {
            "bufferView": 1,
            "byteOffset": 0,
            "componentType": 5125,
            "count": int(faces_np.size),
            "type": "SCALAR",
        },
    ]
    attrs: dict[str, int] = {"POSITION": 0}

    if uvs_np is not None and len(uvs_np) > 0:
        buffer_views.append({"buffer": 0, "byteOffset": offsets["uvs"], "byteLength": lengths["uvs"], "target": 34962})
        attrs["TEXCOORD_0"] = len(accessors)
        accessors.append({"bufferView": len(buffer_views) - 1, "byteOffset": 0, "componentType": 5126, "count": int(len(uvs_np)), "type": "VEC2"})

    if colors_np is not None and len(colors_np) > 0:
        buffer_views.append({"buffer": 0, "byteOffset": offsets["colors"], "byteLength": lengths["colors"], "target": 34962})
        attrs["COLOR_0"] = len(accessors)
        accessors.append({
            "bufferView": len(buffer_views) - 1,
            "byteOffset": 0,
            "componentType": 5126,
            "count": int(len(colors_np)),
            "type": "VEC3" if colors_np.shape[1] == 3 else "VEC4",
        })

    if normals_np is not None and len(normals_np) > 0:
        buffer_views.append({"buffer": 0, "byteOffset": offsets["normals"], "byteLength": lengths["normals"], "target": 34962})
        attrs["NORMAL"] = len(accessors)
        accessors.append({"bufferView": len(buffer_views) - 1, "byteOffset": 0, "componentType": 5126, "count": int(len(normals_np)), "type": "VEC3"})

    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    samplers: list[dict[str, Any]] = []
    extensions_used: list[str] = []

    def _add_png_tex(key: str) -> int:
        buffer_views.append({"buffer": 0, "byteOffset": offsets[key], "byteLength": lengths[key]})
        images.append({"bufferView": len(buffer_views) - 1, "mimeType": "image/png"})
        if not samplers:
            samplers.append({"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071})
        textures.append({"source": len(images) - 1, "sampler": 0})
        return len(textures) - 1

    has_uv = "TEXCOORD_0" in attrs
    if unlit and lengths["texture"] == 0:
        materials = [{
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0},
            "extensions": {"KHR_materials_unlit": {}},
            "doubleSided": True,
        }]
        extensions_used.append("KHR_materials_unlit")
    else:
        has_tex = lengths["texture"] > 0 and has_uv
        has_color = has_tex or "COLOR_0" in attrs
        pbr: dict[str, Any] = {
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0 if has_color else 0.5,
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0] if has_color else [0.22, 0.22, 0.22, 1.0],
        }
        if has_tex:
            pbr["baseColorTexture"] = {"index": _add_png_tex("texture"), "texCoord": 0}
        if lengths["mr"] > 0 and has_uv:
            pbr["metallicRoughnessTexture"] = {"index": _add_png_tex("mr"), "texCoord": 0}
            pbr["metallicFactor"] = 1.0
            pbr["roughnessFactor"] = 1.0
        materials = [{"pbrMetallicRoughness": pbr, "doubleSided": True}]

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "reForge"},
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "meshes": [{"primitives": [{"attributes": attrs, "indices": 1, "mode": 4, "material": 0}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
        "materials": materials,
    }
    if images:
        gltf["images"] = images
    if samplers:
        gltf["samplers"] = samplers
    if textures:
        gltf["textures"] = textures
    if extensions_used:
        gltf["extensionsUsed"] = extensions_used
    if metadata:
        gltf["asset"]["extras"] = metadata

    json_padded = _pad4_spaces(json.dumps(gltf).encode("utf-8"))
    total_len = 12 + 8 + len(json_padded) + 8 + len(bin_data)
    glb = b"".join([
        struct.pack("<4sII", b"glTF", 2, total_len),
        struct.pack("<II", len(json_padded), 0x4E4F534A),
        json_padded,
        struct.pack("<II", len(bin_data), 0x004E4942),
        bin_data,
    ])
    if filepath is None:
        return glb
    from modules import model_dirs

    raw_filepath = os.fspath(filepath)
    if not isinstance(raw_filepath, str):
        raw_filepath = str(raw_filepath)
    raw_stripped = raw_filepath.strip()
    if not raw_stripped or model_dirs.is_foreign_or_uri_path(raw_stripped):
        model_dirs.validate_output_dir(raw_stripped, label="3D GLB output", create=True)
    if model_dirs.is_posix_double_slash_unc(raw_stripped):
        raw_parent = os.path.dirname(raw_stripped) or raw_stripped
        model_dirs.validate_output_dir(raw_parent, label="3D GLB output", create=True)
    norm_filepath = model_dirs.normalize_config_path(raw_stripped)
    parent = os.path.dirname(norm_filepath) or "."
    validated_dir = model_dirs.validate_output_dir(parent, label="3D GLB output", create=True).normalized
    target_path = os.path.normpath(os.path.join(validated_dir, os.path.basename(norm_filepath)))
    with open(target_path, "wb") as f:
        f.write(glb)
    return target_path


def gaussian_splat_to_ply_bytes(
    positions: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    opacities: torch.Tensor,
    sh: torch.Tensor,
) -> bytes:
    """Serialize activated Gaussian splat tensors as a standard binary little-endian 3DGS .ply file."""
    xyz = positions.detach().cpu().numpy().astype(np.float32)
    n = xyz.shape[0]
    if n == 0:
        raise ValueError("gaussian_splat_to_ply_bytes: gaussian splat is empty")
    normals = np.zeros_like(xyz)
    f = sh.detach().cpu().numpy().astype(np.float32)
    f_dc = f[:, 0, :]
    f_rest = f[:, 1:, :].transpose(0, 2, 1).reshape(n, -1)
    op = opacities.detach().cpu().numpy().astype(np.float32).reshape(n, 1).clip(1e-6, 1.0 - 1e-6)
    op_logit = np.log(op / (1.0 - op))
    log_scale = np.log(scales.detach().cpu().numpy().astype(np.float32).clip(min=1e-8))
    rot = rotations.detach().cpu().numpy().astype(np.float32)

    attrs = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    arr = np.concatenate([xyz, normals, f_dc, f_rest, op_logit, log_scale, rot], axis=1).astype("<f4")
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n"
    header += "".join(f"property float {a}\n" for a in attrs) + "end_header\n"
    return header.encode("ascii") + np.ascontiguousarray(arr).tobytes()


def validate_3d_api_outdir(outdir: str) -> str:
    """Validate an API-supplied 3D output directory against configured output roots."""
    if not isinstance(outdir, str) or not outdir.strip():
        raise ValueError("Invalid outdir")

    from modules import model_dirs, paths_internal, shared

    if getattr(getattr(shared, "cmd_opts", None), "hide_ui_dir_config", False):
        raise ValueError("Custom outdir is disabled when --hide-ui-dir-config is enabled")

    if model_dirs.is_foreign_or_uri_path(outdir.strip()):
        raise ValueError(f"Unsupported outdir path format: {outdir!r}")

    real_target = os.path.realpath(os.path.abspath(outdir))
    opts = getattr(shared, "opts", None)
    cmd_opts = getattr(shared, "cmd_opts", None)
    candidates: list[str] = []
    for val in (
        getattr(opts, "outdir_3d_samples", None),
        getattr(opts, "outdir_samples", None),
        getattr(paths_internal, "default_output_dir", None),
        os.path.join(paths_internal.data_path, "outputs") if getattr(paths_internal, "data_path", None) else None,
    ):
        if isinstance(val, str) and val.strip() and not model_dirs.is_foreign_or_uri_path(val.strip()):
            candidates.append(val)
    allowed_extra = getattr(cmd_opts, "gradio_allowed_path", None)
    if isinstance(allowed_extra, str) and allowed_extra.strip() and not model_dirs.is_foreign_or_uri_path(allowed_extra.strip()):
        candidates.append(allowed_extra)
    elif isinstance(allowed_extra, (list, tuple)):
        for item in allowed_extra:
            if isinstance(item, str) and item.strip() and not model_dirs.is_foreign_or_uri_path(item.strip()):
                candidates.append(item)

    allowed_roots: list[str] = []
    for c in candidates:
        abs_c = os.path.abspath(c)
        try:
            allowed_roots.append(os.path.realpath(abs_c))
        except OSError:
            allowed_roots.append(abs_c)
    for root in allowed_roots:
        try:
            if os.path.commonpath([root, real_target]) == root:
                return real_target
        except ValueError:
            continue

    raise ValueError(f"outdir {outdir!r} is outside allowed output directories")


def resolve_3d_outdir(outdir: str | None = None, *, create: bool = True) -> str:
    """Resolve output directory for 3D artifacts using Saving media settings."""
    from modules import model_dirs

    if outdir:
        target = outdir
    else:
        from modules import paths_internal, shared

        configured = getattr(getattr(shared, "opts", None), "outdir_3d_samples", None)
        shared_override = getattr(getattr(shared, "opts", None), "outdir_samples", None)
        target = shared_override or configured or os.path.join(paths_internal.default_output_dir, "3d")
    return model_dirs.validate_output_dir(target, label="3D output", create=create).normalized


def save_3d_artifact(data_bytes: bytes, ext: str, prefix: str, outdir: str | None = None) -> str:
    """Write a generated 3D asset (.glb, .ply, .mp4) to the resolved 3D outdir and return its path."""
    target_dir = resolve_3d_outdir(outdir)
    clean_ext = ext.lstrip(".")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}.{clean_ext}"
    out_path = os.path.join(target_dir, filename)
    with open(out_path, "wb") as f:
        f.write(data_bytes)
    return out_path
