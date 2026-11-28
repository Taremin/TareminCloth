# -*- coding: utf-8 -*-
"""ユーザー定義頂点グループウェイトの UV 空間転写共通ユーティリティ."""

from __future__ import annotations

from typing import Any, Iterable, Optional

import numpy as np

from ..pattern.build_types import transfer_vertex_weights_by_uv


def normalize_piece_uvs_local(
    uvs: np.ndarray,
    *,
    min_uv: np.ndarray,
    max_span: float,
) -> np.ndarray:
    """ピース内 UV を最小原点・等方スパン基準で [0, 1] に正規化する."""
    scale = max(float(max_span), 1e-6)
    return (uvs - min_uv) / scale


def capture_user_vertex_groups(
    obj,
    mesh,
    *,
    exclude_prefixes: tuple[str, ...] = ("Piece_",),
    exclude_names: Iterable[str] = (),
    uv_layer=None,
) -> Optional[tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray], dict[str, Any]]]:
    """トポロジー更新前にユーザー定義頂点グループウェイト、旧 UV 三角形データ、およびピース対応を退避する."""
    excluded = {str(n) for n in exclude_names if n}
    preserve_vgs = [
        vg
        for vg in obj.vertex_groups
        if not any(vg.name.startswith(pfx) for pfx in exclude_prefixes) and vg.name not in excluded
    ]
    if not preserve_vgs or len(mesh.vertices) == 0 or len(mesh.polygons) == 0:
        return None
    if uv_layer is None:
        uv_layer = mesh.uv_layers.active
    if uv_layer is None or len(uv_layer.data) == 0:
        return None

    mesh.calc_loop_triangles()
    lt_list = mesh.loop_triangles
    if not lt_list:
        return None

    n_old_verts = len(mesh.vertices)
    vg_idx_to_name = {vg.index: vg.name for vg in preserve_vgs}
    piece_vg_idx_to_name = {
        vg.index: vg.name[len("Piece_"):]
        for vg in obj.vertex_groups
        if vg.name.startswith("Piece_")
    }
    old_vert_pieces: list[Optional[str]] = [None] * n_old_verts
    old_vert_piece_w = np.zeros(n_old_verts, dtype=np.float32)

    vert_weights: dict[str, np.ndarray] = {
        vg.name: np.zeros(n_old_verts, dtype=np.float32) for vg in preserve_vgs
    }
    for v_idx, vert in enumerate(mesh.vertices):
        for g in vert.groups:
            name = vg_idx_to_name.get(g.group)
            if name is not None:
                vert_weights[name][v_idx] = float(g.weight)
            p_name = piece_vg_idx_to_name.get(g.group)
            if p_name is not None and float(g.weight) > old_vert_piece_w[v_idx] and float(g.weight) > 0.5:
                old_vert_piece_w[v_idx] = float(g.weight)
                old_vert_pieces[v_idx] = p_name

    active_names = [name for name, arr in vert_weights.items() if float(np.max(arr)) > 1e-6]
    if not active_names:
        return None

    n_tris = len(lt_list)
    old_tri_uvs = np.zeros((n_tris, 3, 2), dtype=np.float32)
    tri_vert_indices = np.zeros((n_tris, 3), dtype=np.int32)
    vert_uv_fallback = np.zeros((n_old_verts, 2), dtype=np.float32)
    old_tri_pieces: list[Optional[str]] = [None] * n_tris

    uv_data = uv_layer.data
    for t_i, lt in enumerate(lt_list):
        p_cands = []
        for k in range(3):
            vi = int(lt.vertices[k])
            li = int(lt.loops[k])
            u, v = uv_data[li].uv
            old_tri_uvs[t_i, k, 0] = u
            old_tri_uvs[t_i, k, 1] = v
            tri_vert_indices[t_i, k] = vi
            vert_uv_fallback[vi, 0] = u
            vert_uv_fallback[vi, 1] = v
            if old_vert_pieces[vi] is not None:
                p_cands.append(old_vert_pieces[vi])
        if p_cands and len(set(p_cands)) == 1:
            old_tri_pieces[t_i] = p_cands[0]

    old_tri_weights = {name: vert_weights[name][tri_vert_indices] for name in active_names}
    old_point_weights = {name: vert_weights[name] for name in active_names}
    piece_meta = {
        "vert_pieces": old_vert_pieces,
        "tri_pieces": old_tri_pieces,
    }
    return (old_tri_uvs, old_tri_weights, vert_uv_fallback, old_point_weights, piece_meta)


def apply_transferred_user_vertex_groups(
    dst_obj,
    *,
    captured_weights: tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray], dict[str, Any]],
    piece_vertex_map: dict[str, list[int]],
    new_vert_uvs: np.ndarray,
    has_face_uv: np.ndarray,
    n_new_verts: int,
    piece_vert_uvs: Optional[dict[str, dict[int, np.ndarray]]] = None,
) -> None:
    """退避したユーザー定義頂点グループを UV 空間転写で新トポロジーへ復元する."""
    old_tri_uvs, old_tri_weights, old_pt_uvs, old_pt_weights, piece_meta = captured_weights
    transferred: dict[str, np.ndarray] = {
        name: np.zeros(n_new_verts, dtype=np.float32) for name in old_tri_weights
    }
    handled_mask = np.zeros(n_new_verts, dtype=bool)

    old_vert_pieces = piece_meta.get("vert_pieces", [])
    old_tri_pieces = piece_meta.get("tri_pieces", [])
    for p_name, v_indices in piece_vertex_map.items():
        p_uv_map = piece_vert_uvs.get(p_name) if piece_vert_uvs is not None else None
        if p_uv_map is not None:
            target_verts = [int(vi) for vi in v_indices if 0 <= int(vi) < n_new_verts and int(vi) in p_uv_map]
        else:
            target_verts = [int(vi) for vi in v_indices if 0 <= int(vi) < n_new_verts and has_face_uv[int(vi)]]
        if not target_verts:
            continue
        old_t_idx = [i for i, tp in enumerate(old_tri_pieces) if tp == p_name]
        old_p_idx = [i for i, vp in enumerate(old_vert_pieces) if vp == p_name]
        if not old_t_idx and not old_p_idx:
            continue

        sub_new_uvs = (
            np.array([p_uv_map[vi] for vi in target_verts], dtype=np.float32)
            if p_uv_map is not None
            else new_vert_uvs[target_verts]
        )
        new_min = np.min(sub_new_uvs, axis=0)
        new_span = float(np.max(np.max(sub_new_uvs, axis=0) - new_min))
        norm_new_uvs = normalize_piece_uvs_local(sub_new_uvs, min_uv=new_min, max_span=new_span)

        if old_t_idx:
            sub_old_tris = old_tri_uvs[old_t_idx]
            old_tri_flat = sub_old_tris.reshape(-1, 2)
            old_min = np.min(old_tri_flat, axis=0)
            old_span = float(np.max(np.max(old_tri_flat, axis=0) - old_min))
            norm_old_tris = normalize_piece_uvs_local(sub_old_tris, min_uv=old_min, max_span=old_span)
            sub_tri_weights = {name: arr[old_t_idx] for name, arr in old_tri_weights.items()}
        else:
            norm_old_tris = np.empty((0, 3, 2), dtype=np.float32)
            sub_tri_weights = {name: np.empty((0, 3), dtype=np.float32) for name in old_tri_weights}
            old_pt_flat = old_pt_uvs[old_p_idx]
            old_min = np.min(old_pt_flat, axis=0)
            old_span = float(np.max(np.max(old_pt_flat, axis=0) - old_min))

        if old_p_idx:
            sub_old_pts = normalize_piece_uvs_local(
                old_pt_uvs[old_p_idx], min_uv=old_min, max_span=old_span
            )
            sub_pt_weights = {name: arr[old_p_idx] for name, arr in old_pt_weights.items()}
        else:
            sub_old_pts = None
            sub_pt_weights = None

        sub_transferred = transfer_vertex_weights_by_uv(
            old_tri_uvs=norm_old_tris,
            old_tri_weights=sub_tri_weights,
            new_uvs=norm_new_uvs,
            old_point_uvs=sub_old_pts,
            old_point_weights=sub_pt_weights,
        )
        for vg_name, w_sub in sub_transferred.items():
            transferred[vg_name][target_verts] = np.maximum(transferred[vg_name][target_verts], w_sub)
        handled_mask[target_verts] = True

    fallback_verts = np.flatnonzero(has_face_uv & (~handled_mask))
    if len(fallback_verts) > 0:
        fb_transferred = transfer_vertex_weights_by_uv(
            old_tri_uvs=old_tri_uvs,
            old_tri_weights=old_tri_weights,
            new_uvs=new_vert_uvs[fallback_verts],
            old_point_uvs=old_pt_uvs,
            old_point_weights=old_pt_weights,
        )
        for vg_name, w_fb in fb_transferred.items():
            transferred[vg_name][fallback_verts] = w_fb

    all_indices = list(range(n_new_verts))
    for vg_name, w_arr in transferred.items():
        vg = dst_obj.vertex_groups.get(vg_name)
        if vg is None:
            vg = dst_obj.vertex_groups.new(name=vg_name)
        elif all_indices:
            vg.remove(all_indices)
        for v_idx in np.flatnonzero(w_arr > 1e-4):
            vg.add([int(v_idx)], float(w_arr[v_idx]), 'REPLACE')
