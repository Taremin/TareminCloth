# -*- coding: utf-8 -*-
"""Document -> 3Dビルド -> シミュレーション -> 貫通監査 -> Quadリメッシュの実行パイプライン."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import taremin_cloth_core as core

from taremin_cloth import analysis
from taremin_cloth.engine.waypoint import WaypointManager
from taremin_cloth.pattern.build_types import build_garment_mesh_geometry
from taremin_cloth.pattern.document import Document
from taremin_cloth.pattern.session import BoneInfo3D
from taremin_cloth.utils.mesh_extract import compute_combined_inv_masses, extract_sewing_topology
from taremin_cloth.utils.quad_remesh_prep import (
    MergedQuadMeshResult,
    merge_island_outputs,
    prepare_quad_remesh_islands,
)
from taremin_cloth.utils.validation import detect_degenerate_faces, validate_sewing_topology

from .canvas_2d_pil import render_mesh_3d_image, render_quad_mesh_image
from .recorder import WorkflowRecorder


@dataclass
class GarmentSimSpec:
    """衣服ごとの物理シミュレーションおよびリメッシュパラメータ."""

    sim_frames: int = 36
    dt: float = 1.0 / 60.0
    substeps: int = 20
    thickness: float = 0.005
    stiffness: float = 1500.0
    compression_stiffness: float = 150.0
    shear_stiffness: float = 100.0
    bending_stiffness: float = 15.0
    air_damping: float = 1.0
    tension_damping: float = 5.0
    compression_damping: float = 5.0
    shear_damping: float = 5.0
    bending_damping: float = 0.5
    solver_iterations: int = 1
    coupled_collider: bool = False
    enable_pair_cache: bool = False
    sewing_shrink_speed: float = 1.0
    sewing_stiffness: float = 10000.0
    sewing_lock_distance: float = 0.02
    areal_density: float = 0.15
    collider_friction: float = 0.35
    collider_thickness: float = 0.005
    collider_restitution: float = 0.0
    waypoint_merge_dist: float = 0.015
    waypoint_pass_dist: float = 0.02
    target_quad_size: float = 0.01
    camera_pos: tuple[float, float, float] = (0.0, -1.35, 0.88)
    camera_target: tuple[float, float, float] = (0.0, 0.0, 0.85)
    back_camera_pos: tuple[float, float, float] = (0.0, 1.35, 0.88)
    sim_snapshots: tuple[int, ...] = (1, 10, 22, 36)
    pin_piece_names: tuple[str, ...] = ()
    pin_top_margin_m: float = 0.0


def _compute_garment_pin_weights(
    positions: np.ndarray,
    geom: Any,
    *,
    doc: Document,
    spec: GarmentSimSpec,
) -> np.ndarray:
    """仕様に基づき（Anchorまたは応急ピン対象ピース上端）のピンウェイトを算出する."""
    n_verts = len(positions)
    pin_weights = np.zeros(n_verts, dtype=np.float32)

    # 1. ドキュメント固有の pin_vertex_indices（Anchor由来等）
    for vi in getattr(geom, "pin_vertex_indices", []):
        if 0 <= int(vi) < n_verts:
            pin_weights[int(vi)] = 1.0

    # 2. ワークアラウンド用：エディタにAnchor作成ツールが無いため、指定ピース上端を軽量固定
    if spec.pin_piece_names and spec.pin_top_margin_m > 0.0:
        for piece in doc.pieces.values():
            if piece.name not in spec.pin_piece_names:
                continue
            v_indices = geom.piece_vertex_map.get(piece.id) or geom.piece_vertex_map.get(piece.name, [])
            if not v_indices:
                continue
            valid = [int(v) for v in v_indices if 0 <= int(v) < n_verts]
            if not valid:
                continue
            max_z = float(np.max(positions[valid, 2]))
            cutoff = max_z - float(spec.pin_top_margin_m)
            for vi in valid:
                if float(positions[vi, 2]) >= cutoff:
                    pin_weights[vi] = 1.0

    return pin_weights


def _save_tri_mesh_npz(
    recorder: WorkflowRecorder,
    *,
    filename: str,
    positions: np.ndarray,
    faces: np.ndarray,
    sewing_edges: np.ndarray,
    face_uvs: np.ndarray,
    face_piece_indices: Optional[np.ndarray] = None,
    face_layer_ids: Optional[np.ndarray] = None,
    self_isect_faces: Optional[np.ndarray] = None,
    col_isect_faces: Optional[np.ndarray] = None,
    self_isect_segments: Optional[np.ndarray] = None,
    col_isect_segments: Optional[np.ndarray] = None,
) -> str:
    """ビルド・シミュレーション・交差監査ステップ用の三角形メッシュデータを NPZ へ保存する."""
    rel_path = f"steps/{filename}"
    out_path = recorder.output_dir / rel_path
    payload: dict[str, Any] = {
        "kind": np.array("tri_mesh"),
        "positions": np.ascontiguousarray(positions, dtype=np.float32),
        "faces": np.ascontiguousarray(faces, dtype=np.uint32),
        "sewing_edges": (
            np.ascontiguousarray(sewing_edges, dtype=np.uint32)
            if len(sewing_edges) > 0
            else np.zeros((0, 2), dtype=np.uint32)
        ),
        "face_uvs": np.ascontiguousarray(face_uvs, dtype=np.float32),
    }
    if face_piece_indices is not None:
        payload["face_piece_indices"] = np.ascontiguousarray(face_piece_indices, dtype=np.int32)
    if face_layer_ids is not None:
        payload["face_layer_ids"] = np.ascontiguousarray(face_layer_ids, dtype=np.int32)
    if self_isect_faces is not None:
        payload["self_isect_faces"] = np.ascontiguousarray(self_isect_faces, dtype=np.int32)
    if col_isect_faces is not None:
        payload["col_isect_faces"] = np.ascontiguousarray(col_isect_faces, dtype=np.int32)
    if self_isect_segments is not None:
        payload["self_isect_segments"] = np.ascontiguousarray(self_isect_segments, dtype=np.float32).reshape((-1, 2, 3))
    if col_isect_segments is not None:
        payload["col_isect_segments"] = np.ascontiguousarray(col_isect_segments, dtype=np.float32).reshape((-1, 2, 3))
    np.savez_compressed(out_path, **payload)
    return rel_path


def _save_quad_mesh_npz(
    recorder: WorkflowRecorder,
    *,
    filename: str,
    remesh_mode: str,
    merged: MergedQuadMeshResult,
) -> str:
    """Quad リメッシュ結果を NPZ へ保存する."""
    rel_path = f"steps/{filename}"
    out_path = recorder.output_dir / rel_path
    loose = (
        np.asarray(merged.loose_edges, dtype=np.uint32)
        if merged.loose_edges
        else np.zeros((0, 2), dtype=np.uint32)
    )
    np.savez_compressed(
        out_path,
        kind=np.array("quad_mesh"),
        remesh_mode=np.array(remesh_mode),
        positions=np.ascontiguousarray(merged.positions_3d, dtype=np.float32),
        quads=np.ascontiguousarray(merged.quads, dtype=np.uint32),
        triangles=np.ascontiguousarray(merged.triangles, dtype=np.uint32),
        loose_edges=np.ascontiguousarray(loose, dtype=np.uint32),
        quad_corner_uvs=np.ascontiguousarray(merged.quad_corner_uvs, dtype=np.float32),
        tri_corner_uvs=np.ascontiguousarray(merged.tri_corner_uvs, dtype=np.float32),
    )
    return rel_path


def _run_quad_remesh_mode(
    scene: Any,
    *,
    target_quad_size: float,
    mode: str,
) -> tuple[MergedQuadMeshResult, dict[str, Any]]:
    """準備済みアイランド群を Rust Quad リメッシャーで再構成し、指定モードで統合する."""
    island_outputs: list[dict[str, Any]] = []
    boundary_mismatches = 0
    for island in scene.islands:
        res = core.remesh_cloth_to_quad_3d_ext(
            sim_positions_3d=np.ascontiguousarray(island.positions_3d, dtype=np.float32),
            sim_uvs_2d=np.ascontiguousarray(island.uvs_2d, dtype=np.float32),
            sim_triangles=np.ascontiguousarray(island.triangles, dtype=np.uint32),
            boundary_loop_2d=np.ascontiguousarray(island.boundary_loop_2d, dtype=np.float32),
            hole_loops_2d=[np.ascontiguousarray(h, dtype=np.float32) for h in island.hole_loops_2d],
            target_quad_size=float(target_quad_size),
            boundary_belt_loops=1,
            smoothing_iterations=10,
            keep_structured_when_possible=True,
            target_size_in_3d=True,
        )
        island_outputs.append(res)
        bnd_len = len(res.get("boundary_vertex_indices", []))
        if bnd_len == 0:
            boundary_mismatches += 1

    merged = merge_island_outputs(scene, island_outputs, mode=mode)
    n_quads = int(len(merged.quads))
    n_tris = int(len(merged.triangles))
    total_faces = n_quads + n_tris
    quad_ratio = float(n_quads / total_faces) if total_faces > 0 else 0.0
    stats = {
        "mode": mode,
        "islands": int(len(scene.islands)),
        "vertices": int(len(merged.positions_3d)),
        "quads": n_quads,
        "triangles": n_tris,
        "quad_ratio": round(quad_ratio, 4),
        "loose_edges": int(len(merged.loose_edges)),
        "empty_boundary_islands": boundary_mismatches,
    }
    return merged, stats


def run_build_sim_remesh(
    recorder: WorkflowRecorder,
    *,
    bones: dict[str, BoneInfo3D],
    collider_tris: Optional[np.ndarray],
    spec: GarmentSimSpec,
    step_callback: Optional[Callable[[str, dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """3Dビルド -> 縫合トポロジ検証 -> 物理シミュ -> 貫通監査 -> Quadリメッシュを実行しステップ記録する."""
    doc = recorder.doc

    # 1. 3Dビルド
    geom = build_garment_mesh_geometry(doc, bones=bones)
    positions = np.asarray(geom.vertices_3d, dtype=np.float32).copy()
    faces = np.asarray(geom.faces, dtype=np.uint32)
    sewing_edges = [(int(a), int(b)) for (a, b) in geom.sewing_edges]
    face_uvs = np.asarray(geom.face_uvs, dtype=np.float32).reshape((len(faces), 3, 2))
    face_piece_indices = np.asarray(geom.face_piece_indices, dtype=np.int32)
    face_layer_ids = np.asarray(geom.face_layer_ids, dtype=np.int32)

    if len(positions) == 0 or len(faces) == 0:
        raise RuntimeError(f"{recorder.garment_id}: 3Dビルド結果が空です (verts={len(positions)}, faces={len(faces)})")

    face_vertex_set = set(int(v) for tri in faces for v in tri)
    sew_report = validate_sewing_topology(sewing_edges, face_vertex_set)
    degen_report = detect_degenerate_faces(positions, faces)
    simple_sewing, waypoint_seams = extract_sewing_topology(
        sewing_edges,
        faces_2d=faces,
        positions=positions,
    )
    all_sewing: list[tuple[int, int]] = list(simple_sewing)
    for ws in waypoint_seams:
        all_sewing.append((int(ws.vert_a), int(ws.waypoint_indices[0])))
        for k in range(len(ws.waypoint_indices) - 1):
            all_sewing.append((int(ws.waypoint_indices[k]), int(ws.waypoint_indices[k + 1])))
        all_sewing.append((int(ws.vert_b), int(ws.waypoint_indices[-1])))
    sew_arr = (
        np.asarray(all_sewing, dtype=np.uint32)
        if all_sewing
        else np.zeros((0, 2), dtype=np.uint32)
    )
    direct_sewing_pairs: list[tuple[int, int]] = list(simple_sewing) + [
        (int(ws.vert_a), int(ws.vert_b)) for ws in waypoint_seams
    ]
    direct_sew_arr = (
        np.asarray(direct_sewing_pairs, dtype=np.uint32)
        if direct_sewing_pairs
        else np.zeros((0, 2), dtype=np.uint32)
    )

    if sew_report.has_issues:
        issue_msgs = "; ".join(f"{iss.issue_type}: {iss.message}" for iss in sew_report.branching_issues[:5])
        recorder.record_gap(
            category="SEAMING",
            severity="HIGH",
            title="ビルド後の縫合トポロジで分岐/自己結合を検出",
            detail=f"validate_sewing_topology が問題を報告: {issue_msgs}",
            workaround="コーナー合流部で縫合範囲を1頂点手前で止める、またはセグメント端を調整して分岐回避。",
            source_location="python/taremin_cloth/pattern/build_types.py:_build_document_sewing_loose_edges",
        )

    build_self_pairs, _ = analysis.find_triangle_intersection_segments(
        positions,
        faces,
        ignore_adjacent=True,
        sewing_springs=direct_sew_arr if len(direct_sew_arr) > 0 else None,
    )
    if collider_tris is not None and len(collider_tris) > 0:
        build_col_pairs, _ = analysis.find_mesh_collider_intersections(positions, faces, collider_tris)
    else:
        build_col_pairs = []

    build_metrics = {
        "vertices": int(len(positions)),
        "triangles": int(len(faces)),
        "raw_sewing_edges": int(len(sewing_edges)),
        "simple_sewing_edges": int(len(simple_sewing)),
        "waypoint_seams": int(len(waypoint_seams)),
        "degenerate_tris": int(degen_report.degenerate_tri_count),
        "topology_issues": int(len(sew_report.branching_issues)),
        "build_self_intersections": int(len(build_self_pairs)),
        "build_collider_intersections": int(len(build_col_pairs)),
    }
    build_npz = _save_tri_mesh_npz(
        recorder,
        filename=f"step_{recorder.next_step_index:02d}_mesh.npz",
        positions=positions,
        faces=faces,
        sewing_edges=sew_arr,
        face_uvs=face_uvs,
        face_piece_indices=face_piece_indices,
        face_layer_ids=face_layer_ids,
    )
    build_img = (
        render_mesh_3d_image(
            positions,
            faces,
            sewing_springs=sew_arr if len(sew_arr) > 0 else None,
            collider_tris=collider_tris,
            width=recorder.image_width,
            height=recorder.image_height,
            camera_pos=spec.camera_pos,
            camera_target=spec.camera_target,
        )
        if recorder.render_images
        else None
    )
    recorder.capture_step(
        phase="BUILD",
        title="3Dビルド (CDT三角形分割＆縫合生成)",
        description=(
            f"build_garment_mesh_geometry により {len(positions)}頂点 / {len(faces)}三角形 / "
            f"縫合{len(simple_sewing)}本 (Waypoint {len(waypoint_seams)}本) を生成。"
        ),
        operations=["build_garment_mesh_geometry(doc, bones=bones)", "validate_sewing_topology(...)"],
        custom_3d_image=build_img,
        mesh_npz_path=build_npz,
        metrics=build_metrics,
    )
    if step_callback:
        step_callback("BUILD", build_metrics)

    # 2. 物理シミュレーション準備
    edge_set: set[tuple[int, int]] = set()
    for t in faces:
        v0, v1, v2 = int(t[0]), int(t[1]), int(t[2])
        for a, b in ((v0, v1), (v1, v2), (v2, v0)):
            edge_set.add((min(a, b), max(a, b)))
    edges_arr = np.asarray(sorted(edge_set), dtype=np.uint32)

    pin_weights = _compute_garment_pin_weights(positions, geom, doc=doc, spec=spec)
    inv_masses = compute_combined_inv_masses(
        positions,
        faces,
        pin_weights=pin_weights,
        areal_density=spec.areal_density,
    )
    for ws in waypoint_seams:
        for wp_idx in ws.waypoint_indices:
            if wp_idx < len(inv_masses):
                inv_masses[wp_idx] = 0.0

    vertex_layer_ids = np.zeros(len(positions), dtype=np.uint32)
    for fi, tri in enumerate(faces):
        lid = max(0, int(face_layer_ids[fi])) if fi < len(face_layer_ids) else 0
        for v in tri:
            vertex_layer_ids[int(v)] = max(int(vertex_layer_ids[int(v)]), lid)

    sim = core.ClothSimulator(
        positions=np.ascontiguousarray(positions, dtype=np.float32),
        edges=np.ascontiguousarray(edges_arr, dtype=np.uint32),
        faces=np.ascontiguousarray(faces, dtype=np.uint32),
        inv_masses=np.ascontiguousarray(inv_masses, dtype=np.float32),
        sewing_springs=np.ascontiguousarray(sew_arr, dtype=np.uint32),
        layer_ids=np.ascontiguousarray(vertex_layer_ids, dtype=np.uint32),
        thickness=float(spec.thickness),
        stiffness=float(spec.stiffness),
        compression_stiffness=float(spec.compression_stiffness),
        shear_stiffness=float(spec.shear_stiffness),
        bending_stiffness=float(spec.bending_stiffness),
        sewing_shrink_speed=float(spec.sewing_shrink_speed),
        sewing_stiffness=float(spec.sewing_stiffness),
        enable_sewing_lock=True,
        sewing_lock_distance=float(spec.sewing_lock_distance),
        areal_density=float(spec.areal_density),
        enable_pair_cache=bool(spec.enable_pair_cache),
        self_collision_algorithm=1 if spec.enable_pair_cache else 0,
    )
    sim.set_damping(float(spec.air_damping))
    sim.set_damping_all(
        float(spec.tension_damping),
        float(spec.compression_damping),
        float(spec.shear_damping),
        float(spec.bending_damping),
    )
    sim.set_enable_self_collision(True)
    sim.set_self_collision_options(
        relief_factor=1.0,
        max_displacement_ratio=0.5,
        exclude_neighbors=True,
        enable_normal_untangling=True,
        max_iterations=512 if len(positions) >= 2000 else 256,
    )
    sim.set_coupled_self_collision_options(0, 0)
    sim.set_coupled_collider(bool(spec.coupled_collider))
    sim.set_sewing_priority_options(True, 0.85, 0.015, 5, 180)
    if collider_tris is not None and len(collider_tris) > 0:
        sim.set_mesh_collider_triangles(
            np.ascontiguousarray(collider_tris.reshape((-1, 3, 3)), dtype=np.float32),
            float(spec.collider_friction),
            float(spec.collider_thickness),
            float(spec.collider_restitution),
            True,
        )

    wp_mgr = WaypointManager(
        waypoint_seams,
        inv_masses,
        merge_dist=float(spec.waypoint_merge_dist),
        pass_dist=float(spec.waypoint_pass_dist),
    )

    edge_pair_to_sim_idx = {
        (int(a), int(b)): idx
        for idx, (a, b) in enumerate(edges_arr)
    }
    resolved_elastic_bands: list[tuple[Any, np.ndarray]] = []
    for eb in getattr(geom, "elastic_bands", ()):
        if not getattr(eb, "enabled", True):
            continue
        sim_indices = [
            edge_pair_to_sim_idx[(min(int(u), int(v)), max(int(u), int(v)))]
            for (u, v) in eb.edge_vertex_pairs
            if (min(int(u), int(v)), max(int(u), int(v))) in edge_pair_to_sim_idx
        ]
        if sim_indices:
            resolved_elastic_bands.append((eb, np.array(sim_indices, dtype=np.uint32)))
    elastic_prev_scales: dict[int, float] = {}

    coords = positions.copy()
    snapshot_set = {f for f in spec.sim_snapshots if 1 <= f <= spec.sim_frames}
    snapshot_set.add(spec.sim_frames)
    has_nan = False
    closure_ratio = 1.0 if len(sew_arr) == 0 else 0.0
    released_band_ids: set[str] = set()

    for frame_idx in range(1, spec.sim_frames + 1):
        if resolved_elastic_bands:
            edge_scale_map: dict[int, float] = {}
            edge_mult_map: dict[int, float] = {}
            edge_rate_map: dict[int, float] = {}
            for eb_idx, (eb, sim_idx_arr) in enumerate(resolved_elastic_bands):
                wait_thr = max(0.0, min(1.0, float(getattr(eb, "wait_sewing_closure", 0.0))))
                rate = max(0.005, min(1.0, float(getattr(eb, "shrink_rate", 0.2))))
                band_key = getattr(eb, "band_id", "") or f"idx:{eb_idx}:{getattr(eb, 'name', '')}"
                if wait_thr > 0.0 and band_key not in released_band_ids:
                    if closure_ratio >= wait_thr:
                        released_band_ids.add(band_key)
                        eff_scale = float(getattr(eb, "scale", 1.0))
                        eff_mult = max(0.001, float(getattr(eb, "stiffness_multiplier", 1.0)))
                    else:
                        eff_scale = 1.0
                        eff_mult = 1.0
                else:
                    eff_scale = float(getattr(eb, "scale", 1.0))
                    eff_mult = max(0.001, float(getattr(eb, "stiffness_multiplier", 1.0)))
                for e_idx in sim_idx_arr.tolist():
                    edge_scale_map[e_idx] = eff_scale
                    edge_mult_map[e_idx] = eff_mult
                    edge_rate_map[e_idx] = rate

            all_e_indices = list(edge_scale_map.keys())
            cur_scales = []
            cur_mults = []
            for e_idx in all_e_indices:
                prev_s = elastic_prev_scales.get(e_idx, 1.0)
                target_s = edge_scale_map[e_idx]
                rate = edge_rate_map[e_idx]
                curr_s = prev_s + (target_s - prev_s) * rate
                if abs(curr_s - target_s) < 1e-4:
                    curr_s = target_s
                elastic_prev_scales[e_idx] = curr_s
                cur_scales.append(curr_s)
                cur_mults.append(edge_mult_map[e_idx])

            if all_e_indices:
                idx_arr = np.array(all_e_indices, dtype=np.uint32)
                sim.set_edge_rest_length_scales(idx_arr, np.array(cur_scales, dtype=np.float32))
                sim.set_edge_stiffness_multipliers(idx_arr, np.array(cur_mults, dtype=np.float32))

        sim.update_sewing_priority(np.ascontiguousarray(coords, dtype=np.float32))
        sim.step(float(spec.dt), int(spec.substeps), int(spec.solver_iterations))
        flat_out = np.empty(len(positions) * 3, dtype=np.float32)
        sim.get_positions(flat_out)
        coords = flat_out.reshape((-1, 3)).copy()
        if not np.all(np.isfinite(coords)):
            has_nan = True
            break
        wp_mgr.update(coords, sim=sim)
        closure_ratio = float(sim.get_sewing_closure_ratio())

        if frame_idx in snapshot_set:
            sim_metrics = {
                "frame": frame_idx,
                "total_frames": spec.sim_frames,
                "sewing_closure_ratio": round(closure_ratio, 4),
                "pin_vertices": int(np.sum(pin_weights > 0.5)),
            }
            sim_npz = _save_tri_mesh_npz(
                recorder,
                filename=f"step_{recorder.next_step_index:02d}_mesh.npz",
                positions=coords,
                faces=faces,
                sewing_edges=sew_arr,
                face_uvs=face_uvs,
                face_piece_indices=face_piece_indices,
                face_layer_ids=face_layer_ids,
            )
            sim_img = (
                render_mesh_3d_image(
                    coords,
                    faces,
                    sewing_springs=sew_arr if len(sew_arr) > 0 else None,
                    collider_tris=collider_tris,
                    width=recorder.image_width,
                    height=recorder.image_height,
                    camera_pos=spec.camera_pos,
                    camera_target=spec.camera_target,
                )
                if recorder.render_images
                else None
            )
            recorder.capture_step(
                phase="SIMULATION",
                title=f"物理シミュレーション (Frame {frame_idx}/{spec.sim_frames})",
                description=(
                    f"XPBD物理シミュレーション実行中。縫合完了率 {closure_ratio * 100.0:.1f}%、"
                    f"ピン固定頂点 {int(np.sum(pin_weights > 0.5))} 個。"
                ),
                operations=[f"sim.step(dt={spec.dt:.4f}, substeps={spec.substeps}) x {frame_idx}"],
                custom_3d_image=sim_img,
                mesh_npz_path=sim_npz,
                metrics=sim_metrics,
            )

    if has_nan:
        raise RuntimeError(f"{recorder.garment_id}: シミュレーション中に NaN が発生しました")

    # 3. 貫通・交差監査 (前面・背面)
    self_pairs, self_segs = analysis.find_triangle_intersection_segments(
        coords,
        faces,
        ignore_adjacent=True,
        sewing_springs=direct_sew_arr if len(direct_sew_arr) > 0 else None,
    )
    if collider_tris is not None and len(collider_tris) > 0:
        col_pairs, col_segs = analysis.find_mesh_collider_intersections(coords, faces, collider_tris)
    else:
        col_pairs, col_segs = [], np.empty((0, 2, 3), dtype=np.float32)

    self_isect_faces = np.asarray(sorted({int(f) for pair in self_pairs for f in pair}), dtype=np.int32)
    col_isect_faces = np.asarray(sorted({int(f) for pair in col_pairs for f in pair}), dtype=np.int32)

    seam_gaps = [float(np.linalg.norm(coords[a] - coords[b])) for a, b in direct_sewing_pairs]
    max_seam_gap_m = max(seam_gaps) if seam_gaps else 0.0
    wp_closed = sum(1 for st in wp_mgr.states if st.is_fully_closed)
    audit_metrics = {
        "self_intersections": int(len(self_pairs)),
        "collider_intersections": int(len(col_pairs)),
        "sewing_closure_ratio": round(closure_ratio, 4),
        "max_seam_gap_m": round(max_seam_gap_m, 5),
        "waypoint_seams_closed": int(wp_closed),
        "waypoint_seams_total": int(len(waypoint_seams)),
    }

    audit_npz = _save_tri_mesh_npz(
        recorder,
        filename=f"step_{recorder.next_step_index:02d}_mesh.npz",
        positions=coords,
        faces=faces,
        sewing_edges=direct_sew_arr,
        face_uvs=face_uvs,
        face_piece_indices=face_piece_indices,
        face_layer_ids=face_layer_ids,
        self_isect_faces=self_isect_faces,
        col_isect_faces=col_isect_faces,
        self_isect_segments=self_segs,
        col_isect_segments=col_segs,
    )
    audit_front_img = (
        render_mesh_3d_image(
            coords,
            faces,
            sewing_springs=direct_sew_arr if len(direct_sew_arr) > 0 else None,
            collider_tris=collider_tris,
            width=recorder.image_width,
            height=recorder.image_height,
            camera_pos=spec.camera_pos,
            camera_target=spec.camera_target,
            color_by="intersections",
        )
        if recorder.render_images
        else None
    )
    recorder.capture_step(
        phase="AUDIT",
        title="交差・貫通監査 (前面ビュー)",
        description=(
            f"find_triangle_intersection_segments / find_mesh_collider_intersections による検証。"
            f"自己交差 {len(self_pairs)} ペア、コライダー貫通 {len(col_pairs)} ペア。"
        ),
        operations=["find_triangle_intersection_segments(...)", "find_mesh_collider_intersections(...)"],
        custom_3d_image=audit_front_img,
        mesh_npz_path=audit_npz,
        metrics=audit_metrics,
    )
    audit_back_img = (
        render_mesh_3d_image(
            coords,
            faces,
            sewing_springs=direct_sew_arr if len(direct_sew_arr) > 0 else None,
            collider_tris=collider_tris,
            width=recorder.image_width,
            height=recorder.image_height,
            camera_pos=spec.back_camera_pos,
            camera_target=spec.camera_target,
            color_by="intersections",
        )
        if recorder.render_images
        else None
    )
    recorder.capture_step(
        phase="AUDIT",
        title="交差・貫通監査 (背面ビュー)",
        description="背面視点からの自己交差・コライダー貫通確認。",
        operations=["render_mesh_3d_image(color_by='intersections', back_camera)"],
        custom_3d_image=audit_back_img,
        mesh_npz_path=audit_npz,
        metrics=audit_metrics,
    )

    # 4. Quad リメッシュ (STATIC_MERGED & KEEP_PATTERN)
    # シミュレーション完了後のため、解放済みで落下した BONE_WRAP ウェイポイント頂点を参照しないよう
    # 直接シーム端同士のペアのみを渡す（KEEP_PATTERN での遠方飛び出し線を防止）
    post_sim_sewing_edges: list[tuple[int, int]] = direct_sewing_pairs
    scene = prepare_quad_remesh_islands(
        coords,
        faces,
        triangle_uvs=face_uvs,
        loose_edges=post_sim_sewing_edges,
        triangle_piece_ids=face_piece_indices,
        vertex_cloth_layers=vertex_layer_ids,
        vertex_pin_weights=pin_weights,
    )
    merged_static, static_stats = _run_quad_remesh_mode(
        scene,
        target_quad_size=spec.target_quad_size,
        mode="STATIC_MERGED",
    )
    merged_keep, keep_stats = _run_quad_remesh_mode(
        scene,
        target_quad_size=spec.target_quad_size,
        mode="KEEP_PATTERN",
    )

    if static_stats["empty_boundary_islands"] > 0:
        recorder.record_gap(
            category="REMESH",
            severity="HIGH",
            title="Quadリメッシュで境界抽出欠落アイランドを検出",
            detail=f"{static_stats['empty_boundary_islands']} 個のアイランドで boundary_vertex_indices が空になりました。",
            workaround="該当ピースのトポロジおよび target_quad_size を確認してください。",
            source_location="crates/cloth_core/src/quad_remesh.rs",
        )

    static_npz = _save_quad_mesh_npz(
        recorder,
        filename=f"step_{recorder.next_step_index:02d}_quad.npz",
        remesh_mode="STATIC_MERGED",
        merged=merged_static,
    )
    quad_front_img = (
        render_quad_mesh_image(
            merged_static,
            collider_tris=collider_tris,
            width=recorder.image_width,
            height=recorder.image_height,
            camera_pos=spec.camera_pos,
            camera_target=spec.camera_target,
        )
        if recorder.render_images
        else None
    )
    recorder.capture_step(
        phase="QUAD_REMESH",
        title="Quadリメッシュ (STATIC_MERGED・前面)",
        description=(
            f"remesh_cloth_to_quad_3d_ext により型紙シームを結合統合。"
            f"Quad {static_stats['quads']}枚 / Tri {static_stats['triangles']}枚 "
            f"(Quad率 {static_stats['quad_ratio'] * 100.0:.1f}%)。"
        ),
        operations=[
            "prepare_quad_remesh_islands(...)",
            f"remesh_cloth_to_quad_3d_ext(target_quad_size={spec.target_quad_size:.3f})",
            "merge_island_outputs(mode='STATIC_MERGED')",
        ],
        custom_3d_image=quad_front_img,
        mesh_npz_path=static_npz,
        metrics=static_stats,
    )
    quad_back_img = (
        render_quad_mesh_image(
            merged_static,
            collider_tris=collider_tris,
            width=recorder.image_width,
            height=recorder.image_height,
            camera_pos=spec.back_camera_pos,
            camera_target=spec.camera_target,
        )
        if recorder.render_images
        else None
    )
    recorder.capture_step(
        phase="QUAD_REMESH",
        title="Quadリメッシュ (STATIC_MERGED・背面)",
        description="STATIC_MERGED 統合済み Quad トポロジの背面確認（対角線なしQuad格子表示）。",
        operations=["render_quad_mesh_image(merged_static, back_camera)"],
        custom_3d_image=quad_back_img,
        mesh_npz_path=static_npz,
        metrics=static_stats,
    )
    keep_npz = _save_quad_mesh_npz(
        recorder,
        filename=f"step_{recorder.next_step_index:02d}_quad.npz",
        remesh_mode="KEEP_PATTERN",
        merged=merged_keep,
    )
    quad_keep_img = (
        render_quad_mesh_image(
            merged_keep,
            collider_tris=collider_tris,
            width=recorder.image_width,
            height=recorder.image_height,
            camera_pos=spec.camera_pos,
            camera_target=spec.camera_target,
        )
        if recorder.render_images
        else None
    )
    recorder.capture_step(
        phase="QUAD_REMESH",
        title="Quadリメッシュ (KEEP_PATTERN 検証)",
        description=(
            f"パターン分割維持・縫合Loose Edge再構築モードの検証。"
            f"Quad {keep_stats['quads']}枚 / Tri {keep_stats['triangles']}枚 / "
            f"再構築縫合辺 {keep_stats['loose_edges']}本。"
        ),
        operations=["merge_island_outputs(mode='KEEP_PATTERN')"],
        custom_3d_image=quad_keep_img,
        mesh_npz_path=keep_npz,
        metrics=keep_stats,
    )

    if step_callback:
        step_callback("QUAD_REMESH", static_stats)

    return {
        "build": build_metrics,
        "simulation": {
            "frames": spec.sim_frames,
            "sewing_closure_ratio": round(closure_ratio, 4),
            "pin_vertices": int(np.sum(pin_weights > 0.5)),
        },
        "audit": audit_metrics,
        "quad_remesh_static": static_stats,
        "quad_remesh_keep_pattern": keep_stats,
        "sim_spec": {
            "substeps": int(spec.substeps),
            "solver_iterations": int(spec.solver_iterations),
            "thickness": float(spec.thickness),
            "areal_density": float(spec.areal_density),
            "stiffness": float(spec.stiffness),
            "compression_stiffness": float(spec.compression_stiffness),
            "shear_stiffness": float(spec.shear_stiffness),
            "bending_stiffness": float(spec.bending_stiffness),
            "air_damping": float(spec.air_damping),
            "tension_damping": float(spec.tension_damping),
            "compression_damping": float(spec.compression_damping),
            "shear_damping": float(spec.shear_damping),
            "bending_damping": float(spec.bending_damping),
            "coupled_collider": bool(spec.coupled_collider),
            "enable_pair_cache": bool(spec.enable_pair_cache),
            "sewing_shrink_speed": float(spec.sewing_shrink_speed),
            "sewing_stiffness": float(spec.sewing_stiffness),
            "sewing_lock_distance": float(spec.sewing_lock_distance),
            "collider_friction": float(spec.collider_friction),
            "collider_thickness": float(spec.collider_thickness),
            "collider_restitution": float(spec.collider_restitution),
        },
    }
