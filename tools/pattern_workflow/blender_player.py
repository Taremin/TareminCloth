# -*- coding: utf-8 -*-
"""Blender 3Dビューポート＋Nパネル上で動作する工程アニメーション再生ツール."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Optional

import bpy
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup, UIList
import gpu
from gpu_extras.batch import batch_for_shader
import numpy as np

from taremin_cloth.ops.pattern import is_pattern_editor_active
from taremin_cloth.pattern.canvas import PatternCanvasRenderer
from taremin_cloth.pattern.document import Document, EdgeRange
from taremin_cloth.pattern.editor import EditorController
from taremin_cloth.pattern.geometry import triangulate_polygon_2d
from taremin_cloth.pattern.placement import project_piece_world2d_to_3d
from taremin_cloth.pattern.session import BoneInfo3D
from taremin_cloth.utils.view3d import (
    extract_armature_bones_for_canvas,
    get_viewport_overlay_offsets,
    tag_redraw_view3d,
)

from .body_data import get_siroino_bones, load_siroino_collider
from .garments import GARMENT_BUILDERS, run_garment_workflow


_WORKFLOW_COLLECTION_NAME = "Workflow_Showcase"
_OBJ_COLLIDER = "Workflow_Collider"
_OBJ_PREVIEW_3D = "Workflow_Preview_3D"
_OBJ_GARMENT = "Workflow_Garment"
_OBJ_QUAD = "Workflow_Garment_Quad"


class _BlenderWorkflowSession:
    """Blender プロセス内で保持されるワークフロー再生セッション状態."""

    def __init__(self) -> None:
        self.manifest_dir: Optional[Path] = None
        self.garments: list[dict[str, Any]] = []
        self.garment_idx: int = 0
        self.step_idx: int = 0
        self.is_playing: bool = False
        self.last_tick_time: float = 0.0
        self.applying_step: bool = False

        self.temp_live_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        self.controller: Optional[EditorController] = None
        self.canvas: Optional[PatternCanvasRenderer] = None
        self.draw_handler_2d: Any = None
        self.draw_handler_3d: Any = None
        self.draw_handler_isect: Any = None
        self.shader_3d: Any = None

        self.overlay_2d_visible: bool = False
        self.overlay_3d_visible: bool = False
        self.self_isect_segments: np.ndarray = np.zeros((0, 2, 3), dtype=np.float32)
        self.col_isect_segments: np.ndarray = np.zeros((0, 2, 3), dtype=np.float32)
        self.current_bones: dict[str, BoneInfo3D] = {}

    def current_garment(self) -> Optional[dict[str, Any]]:
        if 0 <= self.garment_idx < len(self.garments):
            return self.garments[self.garment_idx]
        return None

    def current_step(self) -> Optional[dict[str, Any]]:
        g = self.current_garment()
        if not g:
            return None
        steps = g.get("steps", [])
        if 0 <= self.step_idx < len(steps):
            return steps[self.step_idx]
        return None


_SESSION = _BlenderWorkflowSession()


# ----------------------------------------------------------------------
# ビューポート描画ハンドラー管理（既存パターンエディタと安全に共存）
# ----------------------------------------------------------------------
def _fit_controller_view_to_doc(
    controller: EditorController,
    *,
    width: int,
    height: int,
    left_offset: float,
    right_offset: float,
) -> None:
    """現在の 3D ビューポート領域（Nパネル除く左中央領域）に 2D パターン全体を収める."""
    pts: list[tuple[float, float]] = []
    for piece in controller.doc.pieces.values():
        outer = piece.paths.get(piece.outer_path_id)
        if outer is None:
            continue
        for pt in outer.sample_outline_points(steps_per_segment=8):
            pts.append(piece.transform.apply(pt))

    avail_w = max(240.0, float(width) - left_offset - right_offset - 80.0)
    avail_h = max(240.0, float(height) - 180.0)
    center_sx = left_offset + avail_w * 0.38
    center_sy = float(height) * 0.50

    if not pts:
        controller.view.zoom = 750.0
        controller.view.pan_x = center_sx
        controller.view.pan_y = center_sy
        return

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 0.25)
    span_y = max(max_y - min_y, 0.25)
    zoom = min(avail_w * 0.72 / span_x, avail_h * 0.78 / span_y)
    zoom = max(180.0, min(1100.0, zoom))
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    controller.view.zoom = zoom
    controller.view.pan_x = center_sx - cx * zoom
    controller.view.pan_y = center_sy - cy * zoom


def _draw_workflow_2d_callback(context: Any) -> None:
    """Blender 3D ビューポート上へのパターンエディタ 2D GPU オーバーレイ描画."""
    if not _SESSION.overlay_2d_visible or _SESSION.canvas is None or _SESSION.controller is None:
        return
    if is_pattern_editor_active():
        return
    region = getattr(context, "region", None)
    area = getattr(context, "area", None)
    if region is None or region.width <= 0 or region.height <= 0:
        return
    lo, ro, to, bo = get_viewport_overlay_offsets(area=area)
    _SESSION.controller.screen_size = (region.width, region.height)
    _SESSION.controller.left_offset = lo
    _SESSION.controller.right_offset = ro
    _SESSION.controller.top_offset = to
    _SESSION.controller.bottom_offset = bo
    _fit_controller_view_to_doc(
        _SESSION.controller,
        width=region.width,
        height=region.height,
        left_offset=lo,
        right_offset=ro,
    )
    _SESSION.canvas.draw_callback(context)


def _draw_workflow_3d_callback(context: Any) -> None:
    """Blender 3D ビューポートへの配置・縫合線プレビュー GPU 描画."""
    if not _SESSION.overlay_3d_visible or _SESSION.canvas is None or _SESSION.controller is None:
        return
    if is_pattern_editor_active():
        return
    _SESSION.canvas.draw_callback_3d(context)


def _draw_workflow_isect_callback(_context: Any) -> None:
    """AUDIT ステップの自己交差線分（黄）とコライダー貫通線分（赤）を X-ray 強調描画する."""
    if is_pattern_editor_active():
        return
    self_segs = _SESSION.self_isect_segments
    col_segs = _SESSION.col_isect_segments
    if len(self_segs) == 0 and len(col_segs) == 0:
        return

    if _SESSION.shader_3d is None:
        _SESSION.shader_3d = gpu.shader.from_builtin("UNIFORM_COLOR")
    shader = _SESSION.shader_3d
    orig_depth = gpu.state.depth_test_get()
    try:
        gpu.state.depth_test_set("NONE")
        gpu.state.line_width_set(3.2)
        shader.bind()
        if len(self_segs) > 0:
            pts_self = [(float(p[0]), float(p[1]), float(p[2])) for seg in self_segs for p in seg]
            shader.uniform_float("color", (1.0, 0.92, 0.15, 0.98))
            batch_for_shader(shader, "LINES", {"pos": pts_self}).draw(shader)
        if len(col_segs) > 0:
            pts_col = [(float(p[0]), float(p[1]), float(p[2])) for seg in col_segs for p in seg]
            shader.uniform_float("color", (1.0, 0.16, 0.16, 0.98))
            batch_for_shader(shader, "LINES", {"pos": pts_col}).draw(shader)
        gpu.state.line_width_set(1.0)
    finally:
        gpu.state.depth_test_set(orig_depth)


def _ensure_draw_handlers() -> None:
    """ビューポート描画ハンドラーを冪等に登録する."""
    space_v3d = bpy.types.SpaceView3D
    if _SESSION.draw_handler_2d is None:
        _SESSION.draw_handler_2d = space_v3d.draw_handler_add(
            _draw_workflow_2d_callback,
            (bpy.context,),
            "WINDOW",
            "POST_PIXEL",
        )
    if _SESSION.draw_handler_3d is None:
        _SESSION.draw_handler_3d = space_v3d.draw_handler_add(
            _draw_workflow_3d_callback,
            (bpy.context,),
            "WINDOW",
            "POST_VIEW",
        )
    if _SESSION.draw_handler_isect is None:
        _SESSION.draw_handler_isect = space_v3d.draw_handler_add(
            _draw_workflow_isect_callback,
            (bpy.context,),
            "WINDOW",
            "POST_VIEW",
        )


def _remove_draw_handlers() -> None:
    """登録済みのビューポート描画ハンドラーをすべて解除する."""
    space_v3d = bpy.types.SpaceView3D
    for attr in ("draw_handler_2d", "draw_handler_3d", "draw_handler_isect"):
        handle = getattr(_SESSION, attr, None)
        if handle is not None:
            try:
                space_v3d.draw_handler_remove(handle, "WINDOW")
            except Exception:
                pass
            setattr(_SESSION, attr, None)
    _SESSION.overlay_2d_visible = False
    _SESSION.overlay_3d_visible = False
    _SESSION.self_isect_segments = np.zeros((0, 2, 3), dtype=np.float32)
    _SESSION.col_isect_segments = np.zeros((0, 2, 3), dtype=np.float32)


# ----------------------------------------------------------------------
# Blender シーンオブジェクト＆マテリアル構築ユーティリティ
# ----------------------------------------------------------------------
def _get_or_create_workflow_collection(scene: bpy.types.Scene) -> bpy.types.Collection:
    col = bpy.data.collections.get(_WORKFLOW_COLLECTION_NAME)
    if col is None:
        col = bpy.data.collections.new(_WORKFLOW_COLLECTION_NAME)
        scene.collection.children.link(col)
    elif col.name not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def _set_obj_visibility(obj: Optional[bpy.types.Object], *, visible: bool) -> None:
    if obj is None:
        return
    obj.hide_set(not visible)
    obj.hide_viewport = not visible


def _ensure_material(name: str, rgba: tuple[float, float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.diffuse_color = rgba
    if mat.use_nodes and mat.node_tree:
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None and "Base Color" in bsdf.inputs:
            bsdf.inputs["Base Color"].default_value = rgba
    return mat


def _upsert_mesh_object(
    collection: bpy.types.Collection,
    *,
    name: str,
    vertices: list[tuple[float, float, float]],
    edges: list[tuple[int, int]],
    faces: list[list[int]],
) -> bpy.types.Object:
    mesh = bpy.data.meshes.get(f"{name}_Mesh")
    if mesh is None:
        mesh = bpy.data.meshes.new(f"{name}_Mesh")
    else:
        mesh.clear_geometry()

    mesh.from_pydata(vertices, edges, faces)
    mesh.update()

    obj = bpy.data.objects.get(name)
    if obj is None:
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
    else:
        if obj.data != mesh:
            obj.data = mesh
        if obj.name not in collection.objects:
            collection.objects.link(obj)
    return obj


def _has_existing_body_mesh_in_scene(scene: bpy.types.Scene) -> bool:
    """SiroinoSotai.blend 等の素体メッシュが既にシーン内に存在するかを返す."""
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        if obj.name in (_OBJ_COLLIDER, _OBJ_PREVIEW_3D, _OBJ_GARMENT, _OBJ_QUAD, "Garment_Cloth"):
            continue
        if not obj.hide_viewport:
            return True
    return False


def _ensure_collider_object(
    scene: bpy.types.Scene,
    collection: bpy.types.Collection,
) -> None:
    """シーンに既存素体メッシュが無い場合のみ SiroinoSotai コライダーオブジェクトを生成する."""
    existing = bpy.data.objects.get(_OBJ_COLLIDER)
    if _has_existing_body_mesh_in_scene(scene):
        if existing is not None:
            _set_obj_visibility(existing, visible=False)
        return

    verts, faces, _ = load_siroino_collider()
    obj = _upsert_mesh_object(
        collection,
        name=_OBJ_COLLIDER,
        vertices=[tuple(map(float, v)) for v in verts.tolist()],
        edges=[],
        faces=[list(map(int, f)) for f in faces.tolist()],
    )
    mat = _ensure_material("WF_Collider_Mat", (0.58, 0.62, 0.68, 1.0))
    if not obj.data.materials:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat
    obj.show_wire = False
    _set_obj_visibility(obj, visible=True)


def _update_preview_3d_object(
    collection: bpy.types.Collection,
    doc: Document,
    *,
    bones: dict[str, BoneInfo3D],
) -> Optional[bpy.types.Object]:
    """PLACEMENT / SEAMING 等で 3D カメラ回転中も確認できる配置済みピース＋縫合線の実オブジェクトを更新する."""
    verts: list[tuple[float, float, float]] = []
    faces: list[list[int]] = []
    edges: list[tuple[int, int]] = []
    v_offset = 0
    centroid_cache: dict[str, tuple[float, float]] = {}

    def project_pts(piece_id: str, pts_2d: list[tuple[float, float]]) -> list[tuple[float, float, float]]:
        if piece_id not in doc.pieces:
            return []
        return [
            project_piece_world2d_to_3d(
                doc,
                piece_id,
                world_pt_2d=(float(pt[0]), float(pt[1])),
                bones=bones,
                centroid_cache=centroid_cache,
            )
            for pt in pts_2d
        ]

    has_any_placement = bool(doc.placements)
    for pid, piece in doc.pieces.items():
        # 配置未実施の最初期ステップでも見やすいよう、未配置時は配置スキップまたは手前仮配置
        if has_any_placement and pid not in doc.placements:
            continue
        outer = piece.paths.get(piece.outer_path_id)
        if outer is None:
            continue
        poly_local = outer.sample_outline_points(steps_per_segment=8)
        if len(poly_local) < 3:
            continue
        poly_world2d = [piece.transform.apply(pt) for pt in poly_local]
        tris = triangulate_polygon_2d(poly_world2d)
        if not tris:
            continue
        pts3 = project_pts(pid, poly_world2d)
        verts.extend(pts3)
        for i0, i1, i2 in tris:
            faces.append([v_offset + i0, v_offset + i1, v_offset + i2])
        v_offset += len(pts3)

    if has_any_placement:
        for seam in doc.seams.values():
            try:
                wa0, wamid, wa1, wb0, wbmid, wb1 = doc.get_seam_geometry(seam)
            except Exception:
                continue
            edges_a = seam.chain_a if seam.chain_a else [seam.a]
            edges_b = seam.chain_b if seam.chain_b else [seam.b]
            pids_a = [
                edges_a[0].piece_id,
                edges_a[len(edges_a) // 2].piece_id,
                edges_a[-1].piece_id,
            ]
            if seam.reverse:
                pids_b = [
                    edges_b[-1].piece_id,
                    edges_b[len(edges_b) // 2].piece_id,
                    edges_b[0].piece_id,
                ]
            else:
                pids_b = [
                    edges_b[0].piece_id,
                    edges_b[len(edges_b) // 2].piece_id,
                    edges_b[-1].piece_id,
                ]
            if any(pid not in doc.pieces for pid in (*pids_a, *pids_b)):
                continue
            pts_a = [project_pts(pid, [pt])[0] for pid, pt in zip(pids_a, (wa0, wamid, wa1))]
            pts_b = [project_pts(pid, [pt])[0] for pid, pt in zip(pids_b, (wb0, wbmid, wb1))]
            for pa, pb in zip(pts_a, pts_b):
                ia = len(verts)
                verts.append(pa)
                ib = len(verts)
                verts.append(pb)
                edges.append((ia, ib))

    if not verts:
        existing = bpy.data.objects.get(_OBJ_PREVIEW_3D)
        _set_obj_visibility(existing, visible=False)
        return existing

    obj = _upsert_mesh_object(
        collection,
        name=_OBJ_PREVIEW_3D,
        vertices=verts,
        edges=edges,
        faces=faces,
    )
    mat = _ensure_material("WF_Preview3D_Mat", (0.28, 0.78, 0.96, 1.0))
    if not obj.data.materials:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat
    obj.show_wire = True
    _set_obj_visibility(obj, visible=True)
    return obj


def _apply_uv_to_tri_mesh(mesh: bpy.types.Mesh, face_uvs: np.ndarray) -> None:
    if len(face_uvs) != len(mesh.polygons):
        return
    uv_layer = mesh.uv_layers.get("UVMap_Pattern") or mesh.uv_layers.new(name="UVMap_Pattern")
    uv_data = uv_layer.data
    for f_idx, poly in enumerate(mesh.polygons):
        for k in range(min(3, poly.loop_total)):
            li = poly.loop_start + k
            uv_data[li].uv = (float(face_uvs[f_idx, k, 0]), float(face_uvs[f_idx, k, 1]))


def _apply_uv_to_quad_mesh(
    mesh: bpy.types.Mesh,
    *,
    quad_corner_uvs: np.ndarray,
    tri_corner_uvs: np.ndarray,
    n_quads: int,
) -> None:
    uv_layer = mesh.uv_layers.get("UVMap_Pattern") or mesh.uv_layers.new(name="UVMap_Pattern")
    uv_data = uv_layer.data
    for f_idx, poly in enumerate(mesh.polygons):
        if f_idx < n_quads and f_idx < len(quad_corner_uvs):
            for k in range(min(4, poly.loop_total)):
                uv_data[poly.loop_start + k].uv = (
                    float(quad_corner_uvs[f_idx, k, 0]),
                    float(quad_corner_uvs[f_idx, k, 1]),
                )
        else:
            t_idx = f_idx - n_quads
            if 0 <= t_idx < len(tri_corner_uvs):
                for k in range(min(3, poly.loop_total)):
                    uv_data[poly.loop_start + k].uv = (
                        float(tri_corner_uvs[t_idx, k, 0]),
                        float(tri_corner_uvs[t_idx, k, 1]),
                    )


def _update_tri_mesh_object(
    collection: bpy.types.Collection,
    npz_path: Path,
    *,
    is_audit: bool,
) -> bpy.types.Object:
    """BUILD / SIMULATION / AUDIT 用の NPZ から Workflow_Garment を構築・色分けする."""
    with np.load(npz_path) as data:
        pos = np.asarray(data["positions"], dtype=np.float32)
        faces = np.asarray(data["faces"], dtype=np.uint32)
        sew = np.asarray(data["sewing_edges"], dtype=np.uint32) if "sewing_edges" in data else np.zeros((0, 2), dtype=np.uint32)
        face_uvs = np.asarray(data["face_uvs"], dtype=np.float32) if "face_uvs" in data else np.zeros((0, 3, 2), dtype=np.float32)
        self_isect_faces_list = data["self_isect_faces"].tolist() if (is_audit and "self_isect_faces" in data) else []
        col_isect_faces_list = data["col_isect_faces"].tolist() if (is_audit and "col_isect_faces" in data) else []
        self_isect_segs_arr = (
            np.asarray(data["self_isect_segments"], dtype=np.float32).reshape((-1, 2, 3))
            if (is_audit and "self_isect_segments" in data)
            else np.zeros((0, 2, 3), dtype=np.float32)
        )
        col_isect_segs_arr = (
            np.asarray(data["col_isect_segments"], dtype=np.float32).reshape((-1, 2, 3))
            if (is_audit and "col_isect_segments" in data)
            else np.zeros((0, 2, 3), dtype=np.float32)
        )

    obj = _upsert_mesh_object(
        collection,
        name=_OBJ_GARMENT,
        vertices=[tuple(map(float, p)) for p in pos.tolist()],
        edges=[(int(a), int(b)) for (a, b) in sew.tolist()],
        faces=[list(map(int, f)) for f in faces.tolist()],
    )
    _apply_uv_to_tri_mesh(obj.data, face_uvs)

    mats = [
        _ensure_material("WF_Cloth_Normal", (0.90, 0.93, 0.97, 1.0)),
        _ensure_material("WF_Cloth_SelfIsect", (0.95, 0.16, 0.85, 1.0)),
        _ensure_material("WF_Cloth_ColIsect", (1.00, 0.50, 0.08, 1.0)),
        _ensure_material("WF_Cloth_BothIsect", (0.88, 0.08, 0.22, 1.0)),
    ]
    obj.data.materials.clear()
    for m in mats:
        obj.data.materials.append(m)

    if is_audit:
        self_faces = set(int(i) for i in self_isect_faces_list)
        col_faces = set(int(i) for i in col_isect_faces_list)
        for fi, poly in enumerate(obj.data.polygons):
            s = fi in self_faces
            c = fi in col_faces
            if s and c:
                poly.material_index = 3
            elif s:
                poly.material_index = 1
            elif c:
                poly.material_index = 2
            else:
                poly.material_index = 0
        _SESSION.self_isect_segments = self_isect_segs_arr
        _SESSION.col_isect_segments = col_isect_segs_arr
    else:
        for poly in obj.data.polygons:
            poly.material_index = 0
        _SESSION.self_isect_segments = np.zeros((0, 2, 3), dtype=np.float32)
        _SESSION.col_isect_segments = np.zeros((0, 2, 3), dtype=np.float32)

    obj.show_wire = True
    _set_obj_visibility(obj, visible=True)
    return obj


def _update_quad_mesh_object(
    collection: bpy.types.Collection,
    npz_path: Path,
) -> bpy.types.Object:
    """QUAD_REMESH 用の NPZ から Workflow_Garment_Quad を構築し格子表示を有効化する."""
    with np.load(npz_path) as data:
        pos = np.asarray(data["positions"], dtype=np.float32)
        quads = np.asarray(data["quads"], dtype=np.uint32)
        tris = np.asarray(data["triangles"], dtype=np.uint32)
        loose = np.asarray(data["loose_edges"], dtype=np.uint32) if "loose_edges" in data else np.zeros((0, 2), dtype=np.uint32)
        q_uvs = np.asarray(data["quad_corner_uvs"], dtype=np.float32) if "quad_corner_uvs" in data else np.zeros((0, 4, 2), dtype=np.float32)
        t_uvs = np.asarray(data["tri_corner_uvs"], dtype=np.float32) if "tri_corner_uvs" in data else np.zeros((0, 3, 2), dtype=np.float32)

    polys = [list(map(int, q)) for q in quads.tolist()] + [list(map(int, t)) for t in tris.tolist()]
    obj = _upsert_mesh_object(
        collection,
        name=_OBJ_QUAD,
        vertices=[tuple(map(float, p)) for p in pos.tolist()],
        edges=[(int(a), int(b)) for (a, b) in loose.tolist()],
        faces=polys,
    )
    _apply_uv_to_quad_mesh(
        obj.data,
        quad_corner_uvs=q_uvs,
        tri_corner_uvs=t_uvs,
        n_quads=len(quads),
    )

    mat_q = _ensure_material("WF_Quad_Face", (0.86, 0.92, 0.98, 1.0))
    mat_t = _ensure_material("WF_Quad_ResidualTri", (1.00, 0.65, 0.24, 1.0))
    obj.data.materials.clear()
    obj.data.materials.append(mat_q)
    obj.data.materials.append(mat_t)
    n_quads = len(quads)
    for fi, poly in enumerate(obj.data.polygons):
        poly.material_index = 0 if fi < n_quads else 1

    obj.show_wire = True
    obj.show_all_edges = True
    _set_obj_visibility(obj, visible=True)
    return obj


# ----------------------------------------------------------------------
# セッションへのデータロード＆ステップ適用
# ----------------------------------------------------------------------
def _resolve_scene_bones(scene: bpy.types.Scene) -> dict[str, BoneInfo3D]:
    extracted = extract_armature_bones_for_canvas(scene)
    if extracted:
        return extracted
    return get_siroino_bones()


def _sync_ui_collections(context: Any) -> None:
    """Blender プロパティリスト (UIList用) を現在のセッションデータで更新する."""
    scene = getattr(context, "scene", None)
    if scene is None or not hasattr(scene, "taremin_workflow_player"):
        return
    props = scene.taremin_workflow_player
    g = _SESSION.current_garment()

    props.steps.clear()
    props.gaps.clear()
    if g is None:
        return

    for st in g.get("steps", []):
        item = props.steps.add()
        item.step_index = int(st.get("index", 0))
        item.phase = str(st.get("phase", ""))
        item.title = str(st.get("title", ""))
        item.gap_count = len(st.get("gap_ids", []))

    for gp in g.get("gaps", []):
        gitem = props.gaps.add()
        gitem.gap_id = str(gp.get("gap_id", ""))
        gitem.severity = str(gp.get("severity", ""))
        gitem.category = str(gp.get("category", ""))
        gitem.step_index = int(gp.get("step_index", 1))
        gitem.title = str(gp.get("title", ""))
        gitem.detail = str(gp.get("detail", ""))
        gitem.workaround = str(gp.get("workaround", ""))
        gitem.source_location = str(gp.get("source_location", ""))

    _SESSION.applying_step = True
    try:
        props.active_step_index = max(0, min(len(props.steps) - 1, _SESSION.step_idx))
        if len(props.gaps) > 0:
            props.active_gap_index = max(0, min(len(props.gaps) - 1, props.active_gap_index))
        else:
            props.active_gap_index = 0
    finally:
        _SESSION.applying_step = False


def apply_workflow_step(context: Any, *, step_idx: int) -> bool:
    """指定インデックスの工程を Blender シーン・オーバーレイ・3Dオブジェクトへ反映する."""
    g = _SESSION.current_garment()
    if g is None:
        return False
    steps = g.get("steps", [])
    if not steps:
        return False

    idx = max(0, min(len(steps) - 1, int(step_idx)))
    _SESSION.step_idx = idx
    step = steps[idx]

    scene = context.scene
    props = getattr(scene, "taremin_workflow_player", None)
    raw_out = g.get("output_dir", "")
    rel_dir = Path(raw_out) if raw_out else Path()
    if (not raw_out or not rel_dir.is_absolute() or not rel_dir.exists()) and _SESSION.manifest_dir is not None:
        rel_dir = _SESSION.manifest_dir / g.get("rel_dir", g.get("garment_id", ""))

    # 1. Document JSON を読み込み、scene.taremin_pattern_document へ同期
    doc_rel = step.get("doc_json_path", "")
    doc_file = rel_dir / doc_rel if doc_rel else None
    if doc_file is not None and doc_file.exists():
        raw_json = doc_file.read_text(encoding="utf-8")
        doc = Document.from_json(raw_json)
        if hasattr(scene, "taremin_pattern_document"):
            scene.taremin_pattern_document = raw_json
    else:
        doc = Document(name=g.get("garment_name", "Workflow"))

    bones = _resolve_scene_bones(scene)
    _SESSION.current_bones = bones

    ctrl = EditorController(doc=doc)
    ctrl.bones = bones
    ed_state = step.get("editor_state", {})
    if ed_state.get("active_tool") in ctrl.tools:
        ctrl.set_active_tool(str(ed_state["active_tool"]))
    for pid in ed_state.get("selected_piece_ids", []):
        ctrl.selection.select_piece(pid, add=True)
    for sid in ed_state.get("selected_seam_ids", []):
        ctrl.selection.select_seam(sid, add=True)
    for nid in ed_state.get("selected_node_ids", []):
        for piece in doc.pieces.values():
            if any(nd.id == nid for path in piece.paths.values() for nd in path.nodes):
                ctrl.selection.select_node(piece.id, nid, add=True)
                break
    for ntid in ed_state.get("selected_notch_ids", []):
        nt = doc.notches.get(ntid)
        if nt is not None:
            ctrl.selection.select_notch(nt.piece_id, ntid, add=True)

    _SESSION.controller = ctrl
    _SESSION.canvas = PatternCanvasRenderer(ctrl)
    _ensure_draw_handlers()

    # 2. 表示モード決定
    phase = str(step.get("phase", ""))
    mode = props.overlay_mode if props is not None else "AUTO"
    is_2d_phase = phase in ("DRAFTING", "SHAPING", "DETAILING", "SEAMING")
    is_place_phase = phase == "PLACEMENT"
    is_tri_phase = phase in ("BUILD", "SIMULATION", "AUDIT")
    is_quad_phase = phase == "QUAD_REMESH"

    if mode == "BOTH_2D_3D":
        _SESSION.overlay_2d_visible = True
        _SESSION.overlay_3d_visible = is_2d_phase or is_place_phase
    elif mode == "3D_ONLY":
        _SESSION.overlay_2d_visible = False
        _SESSION.overlay_3d_visible = is_2d_phase or is_place_phase
    elif mode == "2D_ONLY":
        _SESSION.overlay_2d_visible = True
        _SESSION.overlay_3d_visible = False
    else:  # AUTO
        _SESSION.overlay_2d_visible = is_2d_phase
        _SESSION.overlay_3d_visible = is_2d_phase or is_place_phase

    # 3. コレクション内 3D オブジェクト更新
    col = _get_or_create_workflow_collection(scene)
    _ensure_collider_object(scene, col)

    _SESSION.self_isect_segments = np.zeros((0, 2, 3), dtype=np.float32)
    _SESSION.col_isect_segments = np.zeros((0, 2, 3), dtype=np.float32)

    obj_preview = bpy.data.objects.get(_OBJ_PREVIEW_3D)
    obj_garment = bpy.data.objects.get(_OBJ_GARMENT)
    obj_quad = bpy.data.objects.get(_OBJ_QUAD)

    if mode == "2D_ONLY":
        _set_obj_visibility(obj_preview, visible=False)
        _set_obj_visibility(obj_garment, visible=False)
        _set_obj_visibility(obj_quad, visible=False)
    elif is_2d_phase or is_place_phase:
        _set_obj_visibility(obj_garment, visible=False)
        _set_obj_visibility(obj_quad, visible=False)
        _update_preview_3d_object(col, doc, bones=bones)
    elif is_tri_phase:
        _set_obj_visibility(obj_preview, visible=False)
        _set_obj_visibility(obj_quad, visible=False)
        npz_rel = step.get("mesh_npz_path", "")
        npz_path = rel_dir / npz_rel if npz_rel else None
        if npz_path is not None and npz_path.exists():
            _update_tri_mesh_object(col, npz_path, is_audit=(phase == "AUDIT"))
        else:
            _set_obj_visibility(obj_garment, visible=False)
    elif is_quad_phase:
        _set_obj_visibility(obj_preview, visible=False)
        _set_obj_visibility(obj_garment, visible=False)
        npz_rel = step.get("mesh_npz_path", "")
        npz_path = rel_dir / npz_rel if npz_rel else None
        if npz_path is not None and npz_path.exists():
            _update_quad_mesh_object(col, npz_path)
        else:
            _set_obj_visibility(obj_quad, visible=False)

    # 4. タイムライン連動時、シーンフレームを 1-based へ合わせる
    if props is not None:
        _SESSION.applying_step = True
        try:
            props.active_step_index = idx
            if props.sync_with_timeline:
                target_frame = idx + 1
                if scene.frame_current != target_frame:
                    scene.frame_current = target_frame
        finally:
            _SESSION.applying_step = False

    tag_redraw_view3d(context)
    return True


def load_manifest_into_session(
    context: Any,
    *,
    manifest_path: Path,
    garment_id: Optional[str] = None,
) -> bool:
    """workflow_manifest.json を読み込んでセッションおよびUIを更新する."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return False

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    garments = raw.get("garments", [])
    if not garments:
        return False

    _SESSION.manifest_dir = manifest_path.parent
    _SESSION.garments = garments
    _SESSION.garment_idx = 0
    if garment_id:
        for i, g in enumerate(garments):
            if g.get("garment_id") == garment_id:
                _SESSION.garment_idx = i
                break
    _SESSION.step_idx = 0
    _SESSION.is_playing = False

    scene = context.scene
    props = getattr(scene, "taremin_workflow_player", None)
    if props is not None:
        props.manifest_path = str(manifest_path)
        g_cur = _SESSION.current_garment()
        if g_cur and g_cur.get("garment_id") in GARMENT_BUILDERS:
            _SESSION.applying_step = True
            try:
                props.garment_id = g_cur["garment_id"]
            finally:
                _SESSION.applying_step = False

    _sync_ui_collections(context)
    return apply_workflow_step(context, step_idx=0)


def run_live_garment_into_session(
    context: Any,
    *,
    garment_id: str,
    sim_frames: int = 24,
) -> bool:
    """Blender 内からパターンエディタ手順をライブ実行し、その結果をセッションへ読み込む."""
    if _SESSION.temp_live_dir is not None:
        try:
            _SESSION.temp_live_dir.cleanup()
        except Exception:
            pass
    _SESSION.temp_live_dir = tempfile.TemporaryDirectory(prefix="taremin_wf_live_")
    out_dir = Path(_SESSION.temp_live_dir.name)

    bones = _resolve_scene_bones(context.scene)
    _, _, collider_tris = load_siroino_collider()
    res = run_garment_workflow(
        garment_id,
        output_dir=out_dir / garment_id,
        bones=bones,
        collider_tris=collider_tris,
        sim_frames=int(sim_frames),
        render_images=False,
    )
    d = res.to_dict()
    d["rel_dir"] = garment_id

    _SESSION.manifest_dir = out_dir
    _SESSION.garments = [d]
    _SESSION.garment_idx = 0
    _SESSION.step_idx = 0
    _SESSION.is_playing = False
    _sync_ui_collections(context)
    return apply_workflow_step(context, step_idx=0)


def clear_workflow_session(context: Optional[Any] = None) -> None:
    """ワークフロー再生の描画ハンドラ・生成メッシュ・一時ファイルをすべて安全に破棄する."""
    _SESSION.is_playing = False
    _remove_draw_handlers()
    _SESSION.garments = []
    _SESSION.controller = None
    _SESSION.canvas = None

    for obj_name in (_OBJ_COLLIDER, _OBJ_PREVIEW_3D, _OBJ_GARMENT, _OBJ_QUAD):
        obj = bpy.data.objects.get(obj_name)
        if obj is not None:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if isinstance(mesh, bpy.types.Mesh) and mesh.users == 0:
                bpy.data.meshes.remove(mesh)

    col = bpy.data.collections.get(_WORKFLOW_COLLECTION_NAME)
    if col is not None and len(col.objects) == 0:
        bpy.data.collections.remove(col)

    for mat in list(bpy.data.materials):
        if mat.name.startswith("WF_") and mat.users == 0:
            bpy.data.materials.remove(mat)

    if _SESSION.temp_live_dir is not None:
        try:
            _SESSION.temp_live_dir.cleanup()
        except Exception:
            pass
        _SESSION.temp_live_dir = None

    if context is not None and getattr(context, "scene", None) is not None:
        scene = context.scene
        if hasattr(scene, "taremin_workflow_player"):
            _SESSION.applying_step = True
            try:
                scene.taremin_workflow_player.steps.clear()
                scene.taremin_workflow_player.gaps.clear()
                scene.taremin_workflow_player.active_step_index = 0
                scene.taremin_workflow_player.active_gap_index = 0
            finally:
                _SESSION.applying_step = False
        tag_redraw_view3d(context)


# ----------------------------------------------------------------------
# タイマー再生 & タイムライン連動
# ----------------------------------------------------------------------
def _playback_timer() -> Optional[float]:
    if not _SESSION.is_playing:
        return None
    ctx = bpy.context
    scene = getattr(ctx, "scene", None)
    if scene is None or not hasattr(scene, "taremin_workflow_player"):
        _SESSION.is_playing = False
        return None
    g = _SESSION.current_garment()
    if g is None or not g.get("steps"):
        _SESSION.is_playing = False
        return None

    props = scene.taremin_workflow_player
    now = time.monotonic()
    if now - _SESSION.last_tick_time >= float(props.play_interval):
        _SESSION.last_tick_time = now
        total = len(g["steps"])
        next_idx = _SESSION.step_idx + 1
        if next_idx >= total:
            if props.loop_play:
                next_idx = 0
            else:
                _SESSION.is_playing = False
                tag_redraw_view3d(ctx)
                return None
        apply_workflow_step(ctx, step_idx=next_idx)
    return 0.05


def start_playback(context: Any) -> None:
    g = _SESSION.current_garment()
    if g is None or not g.get("steps"):
        return
    if _SESSION.step_idx >= len(g["steps"]) - 1:
        apply_workflow_step(context, step_idx=0)
    _SESSION.is_playing = True
    _SESSION.last_tick_time = time.monotonic()
    if not bpy.app.timers.is_registered(_playback_timer):
        bpy.app.timers.register(_playback_timer, first_interval=0.05)


def stop_playback() -> None:
    _SESSION.is_playing = False
    try:
        if bpy.app.timers.is_registered(_playback_timer):
            bpy.app.timers.unregister(_playback_timer)
    except Exception:
        pass


@persistent
def _on_frame_change_post(scene: bpy.types.Scene, _depsgraph: Any = None) -> None:  # audit: allow-positional
    if _SESSION.applying_step:
        return
    if not hasattr(scene, "taremin_workflow_player"):
        return
    props = scene.taremin_workflow_player
    if not props.sync_with_timeline:
        return
    g = _SESSION.current_garment()
    if not g or not g.get("steps"):
        return
    target_idx = max(0, min(len(g["steps"]) - 1, int(scene.frame_current) - 1))
    if target_idx != _SESSION.step_idx:
        apply_workflow_step(bpy.context, step_idx=target_idx)


@persistent
def _on_load_pre(_dummy: Any = None) -> None:
    stop_playback()
    _remove_draw_handlers()


# ----------------------------------------------------------------------
# PropertyGroup コールバック
# ----------------------------------------------------------------------
def _on_active_step_changed(self: Any, context: Any) -> None:
    if _SESSION.applying_step:
        return
    stop_playback()
    apply_workflow_step(context, step_idx=int(self.active_step_index))


def _on_garment_changed(self: Any, context: Any) -> None:
    if _SESSION.applying_step:
        return
    if not _SESSION.garments:
        return
    stop_playback()
    for i, g in enumerate(_SESSION.garments):
        if g.get("garment_id") == self.garment_id:
            _SESSION.garment_idx = i
            _SESSION.step_idx = 0
            _sync_ui_collections(context)
            apply_workflow_step(context, step_idx=0)
            return
    cur = _SESSION.current_garment()
    if cur is not None and hasattr(self, "garment_id"):
        _SESSION.applying_step = True
        try:
            self.garment_id = str(cur.get("garment_id", ""))
        finally:
            _SESSION.applying_step = False


def _on_overlay_mode_changed(_self: Any, context: Any) -> None:
    if _SESSION.applying_step or not _SESSION.garments:
        return
    apply_workflow_step(context, step_idx=_SESSION.step_idx)


def _on_timeline_sync_changed(self: Any, context: Any) -> None:
    if _SESSION.applying_step:
        return
    g = _SESSION.current_garment()
    if self.sync_with_timeline and g and g.get("steps"):
        scene = context.scene
        scene.frame_start = 1
        scene.frame_end = len(g["steps"])
        _SESSION.applying_step = True
        try:
            scene.frame_current = _SESSION.step_idx + 1
        finally:
            _SESSION.applying_step = False


# ----------------------------------------------------------------------
# Blender データ構造 (PropertyGroup / UIList)
# ----------------------------------------------------------------------
class TAREMIN_PG_workflow_step_item(PropertyGroup):
    """工程リスト 1行分の表示プロパティ."""

    step_index: IntProperty(name="工程番号", default=1)
    phase: StringProperty(name="フェーズ", default="")
    title: StringProperty(name="タイトル", default="")
    gap_count: IntProperty(name="GAP数", default=0)


class TAREMIN_PG_workflow_gap_item(PropertyGroup):
    """検出された機能不足 1件分の表示プロパティ."""

    gap_id: StringProperty(name="ID", default="")
    severity: StringProperty(name="重大度", default="")
    category: StringProperty(name="分類", default="")
    step_index: IntProperty(name="発生工程", default=1)
    title: StringProperty(name="課題", default="")
    detail: StringProperty(name="詳細", default="")
    workaround: StringProperty(name="回避策", default="")
    source_location: StringProperty(name="該当箇所", default="")


class TAREMIN_PG_workflow_player(PropertyGroup):
    """シーン単位のワークフロー再生設定・状態コンテナ."""

    garment_id: EnumProperty(
        name="衣服モデル",
        description="検証・再生する衣服パターン種別",
        items=[
            ("tshirt", "半袖Tシャツ", "半袖クルーネックTシャツ"),
            ("pants", "パンツ", "ダーツ入りテーパードパンツ"),
            ("shirt", "Yシャツ", "襟付きボタンダウンシャツ"),
            ("hoodie", "パーカー", "カンガルーポケット付きパーカー"),
        ],
        default="tshirt",
        update=_on_garment_changed,
    )
    manifest_path: StringProperty(
        name="マニフェスト",
        description="workflow_manifest.json のファイルパス",
        subtype="FILE_PATH",
        default="scratch/pattern_workflow_showcase/workflow_manifest.json",
    )
    sim_frames_live: IntProperty(
        name="ライブシミュフレーム数",
        description="Blender内ライブ生成時に実行する物理シミュレーションフレーム数",
        default=24,
        min=4,
        max=120,
    )
    play_interval: FloatProperty(
        name="再生間隔(秒)",
        description="アニメーション自動送り時の1ステップ待機時間",
        default=0.95,
        min=0.1,
        max=5.0,
    )
    loop_play: BoolProperty(
        name="ループ再生",
        description="最終工程まで到達したら最初に戻る",
        default=True,
    )
    sync_with_timeline: BoolProperty(
        name="タイムライン同期",
        description="Blender タイムラインのフレーム番号を工程番号 (1..N) に連動させる",
        default=False,
        update=_on_timeline_sync_changed,
    )
    overlay_mode: EnumProperty(
        name="表示モード",
        description="2Dパターンオーバーレイと3Dメッシュの表示切替",
        items=[
            ("AUTO", "自動 (工程別)", "作図/縫合は2D+3D、ビルド以降は実3Dメッシュを表示"),
            ("BOTH_2D_3D", "2D + 3D 常時", "2Dパターンと3Dモデルを両方表示"),
            ("3D_ONLY", "3D のみ", "2Dオーバーレイを隠し3Dビューのみ表示"),
            ("2D_ONLY", "2D のみ", "3Dモデルを隠し2Dパターンキャンバスのみ表示"),
        ],
        default="AUTO",
        update=_on_overlay_mode_changed,
    )
    steps: CollectionProperty(type=TAREMIN_PG_workflow_step_item)
    active_step_index: IntProperty(
        name="選択中工程",
        default=0,
        update=_on_active_step_changed,
    )
    gaps: CollectionProperty(type=TAREMIN_PG_workflow_gap_item)
    active_gap_index: IntProperty(
        name="選択中機能不足",
        default=0,
    )


class TAREMIN_UL_workflow_steps(UIList):
    """ワークフロー全工程のタイムラインリスト表示."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            row.label(text=f"{item.step_index:02d}. [{item.phase}] {item.title}")
            if item.gap_count > 0:
                row.label(text=f"GAP:{item.gap_count}", icon="ERROR")
        elif self.layout_type == "GRID":
            layout.label(text=f"{item.step_index:02d}")


class TAREMIN_UL_workflow_gaps(UIList):
    """検出された機能不足リスト表示."""

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            row = layout.row(align=True)
            ic = "CANCEL" if item.severity in ("HIGH", "CRITICAL") else "ERROR"
            row.label(text=f"[{item.severity}] {item.title}", icon=ic)
            row.label(text=f"Step {item.step_index}")
        elif self.layout_type == "GRID":
            layout.label(text=item.gap_id)


# ----------------------------------------------------------------------
# Blender オペレーター群
# ----------------------------------------------------------------------
class TAREMIN_OT_workflow_run_live(Operator):
    """Blender 上で選択衣服のパターン編集・ビルド・シミュ・Quadリメッシュを即時実行して再生準備する."""

    bl_idname = "taremin_cloth.workflow_run_live"
    bl_label = "ライブ生成して読込"
    bl_description = "パターンエディタ公式操作を1工程ずつ実行・記録し、そのままBlender上で再生確認します"

    def execute(self, context):
        props = context.scene.taremin_workflow_player
        ok = run_live_garment_into_session(
            context,
            garment_id=props.garment_id,
            sim_frames=int(props.sim_frames_live),
        )
        if not ok:
            self.report({"ERROR"}, "ライブワークフロー生成に失敗しました")
            return {"CANCELLED"}
        self.report({"INFO"}, f"{props.garment_id} の全工程を生成しました")
        return {"FINISHED"}


class TAREMIN_OT_workflow_load_manifest(Operator):
    """事前生成済み workflow_manifest.json を読み込む."""

    bl_idname = "taremin_cloth.workflow_load_manifest"
    bl_label = "記録ファイルを読込"
    bl_description = "CLI等で生成した workflow_manifest.json を読み込んでアニメーション再生します"

    def execute(self, context):
        props = context.scene.taremin_workflow_player
        raw_path = bpy.path.abspath(props.manifest_path)
        path = Path(raw_path)
        if not path.exists():
            # リポジトリルート基準パスもフォールバック検索
            repo_rel = Path(__file__).resolve().parents[2] / props.manifest_path
            if repo_rel.exists():
                path = repo_rel
        ok = load_manifest_into_session(context, manifest_path=path, garment_id=props.garment_id)
        if not ok:
            self.report({"ERROR"}, f"マニフェストを読めませんでした: {path}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"ワークフロー記録を読み込みました ({len(_SESSION.garments)}種)")
        return {"FINISHED"}


class TAREMIN_OT_workflow_step_nav(Operator):
    """工程を先頭/前/次/末尾へ移動する."""

    bl_idname = "taremin_cloth.workflow_step_nav"
    bl_label = "工程移動"
    bl_description = "ワークフロー工程をコマ送りまたは先頭・末尾へ移動します"

    action: EnumProperty(
        name="移動方向",
        items=[
            ("FIRST", "最初", "最初の工程へ移動"),
            ("PREV", "戻る", "前の工程へ移動"),
            ("NEXT", "次へ", "次の工程へ移動"),
            ("LAST", "最後", "最後の工程へ移動"),
        ],
        default="NEXT",
    )

    def execute(self, context):
        g = _SESSION.current_garment()
        if not g or not g.get("steps"):
            return {"CANCELLED"}
        stop_playback()
        n = len(g["steps"])
        cur = _SESSION.step_idx
        if self.action == "FIRST":
            nxt = 0
        elif self.action == "LAST":
            nxt = n - 1
        elif self.action == "PREV":
            nxt = max(0, cur - 1)
        else:
            nxt = min(n - 1, cur + 1)
        apply_workflow_step(context, step_idx=nxt)
        return {"FINISHED"}


class TAREMIN_OT_workflow_play_toggle(Operator):
    """ワークフロー工程アニメーションの再生・一時停止を切り替える."""

    bl_idname = "taremin_cloth.workflow_play_toggle"
    bl_label = "再生 / 一時停止"
    bl_description = "1工程ずつタイマー送りアニメーションを再生または停止します"

    def execute(self, context):
        if _SESSION.is_playing:
            stop_playback()
        else:
            start_playback(context)
        tag_redraw_view3d(context)
        return {"FINISHED"}


class TAREMIN_OT_workflow_jump_gap(Operator):
    """選択中の機能不足 (Gap) が発生した工程へ直接ジャンプする."""

    bl_idname = "taremin_cloth.workflow_jump_gap"
    bl_label = "発生工程へ移動"
    bl_description = "選択中の機能不足が検出された工程へ移動します"

    def execute(self, context):
        props = context.scene.taremin_workflow_player
        if not (0 <= props.active_gap_index < len(props.gaps)):
            return {"CANCELLED"}
        gap_item = props.gaps[props.active_gap_index]
        stop_playback()
        apply_workflow_step(context, step_idx=max(0, int(gap_item.step_index) - 1))
        return {"FINISHED"}


class TAREMIN_OT_workflow_open_in_pattern_editor(Operator):
    """現在表示中ステップの型紙を本物のパターンエディタ（モーダル）で開く."""

    bl_idname = "taremin_cloth.workflow_open_in_pattern_editor"
    bl_label = "この工程をパターンエディタで開く"
    bl_description = "再生オーバーレイを非表示にし、現在のDocument状態で公式パターンエディタを起動します"

    def execute(self, context):
        stop_playback()
        _SESSION.overlay_2d_visible = False
        _SESSION.overlay_3d_visible = False
        apply_ok = apply_workflow_step(context, step_idx=_SESSION.step_idx)
        _SESSION.overlay_2d_visible = False
        _SESSION.overlay_3d_visible = False
        if not apply_ok:
            return {"CANCELLED"}
        try:
            bpy.ops.taremin_cloth.pattern_editor("INVOKE_DEFAULT")
        except Exception as exc:
            self.report({"WARNING"}, f"パターンエディタを起動できませんでした: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class TAREMIN_OT_workflow_clear(Operator):
    """ワークフロー再生のオーバーレイ・一時オブジェクトをクリーンアップする."""

    bl_idname = "taremin_cloth.workflow_clear"
    bl_label = "表示をクリア"
    bl_description = "Workflow_Showcase オブジェクトおよびオーバーレイ描画をすべて削除します"

    def execute(self, context):
        clear_workflow_session(context)
        self.report({"INFO"}, "ワークフロー表示をクリアしました")
        return {"FINISHED"}


# ----------------------------------------------------------------------
# N パネル UI
# ----------------------------------------------------------------------
class TAREMIN_PT_workflow_player(Panel):
    """3Dビュー Nパネル内の工程アニメーション再生・機能チェックパネル."""

    bl_label = "型紙工程アニメ再生 (Workflow)"
    bl_idname = "TAREMIN_PT_workflow_player"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Taremin Cloth"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        props = getattr(scene, "taremin_workflow_player", None)
        if props is None:
            return

        box_src = layout.box()
        box_src.label(text="ソース選択・生成", icon="FILE_FOLDER")
        box_src.prop(props, "garment_id", text="衣服")
        row_live = box_src.row(align=True)
        row_live.prop(props, "sim_frames_live", text="シミュF")
        row_live.operator("taremin_cloth.workflow_run_live", icon="PLAY_SOUND")
        box_src.prop(props, "manifest_path", text="記録JSON")
        row_load = box_src.row(align=True)
        row_load.operator("taremin_cloth.workflow_load_manifest", icon="IMPORT")
        row_load.operator("taremin_cloth.workflow_clear", text="", icon="TRASH")

        g = _SESSION.current_garment()
        step = _SESSION.current_step()
        if g is None or step is None:
            layout.label(text="記録を読み込むか「ライブ生成」を押してください。", icon="INFO")
            return

        # 再生コントロール
        box_play = layout.box()
        total = len(g.get("steps", []))
        box_play.label(
            text=f"再生コントロール ({_SESSION.step_idx + 1:02d} / {total:02d})",
            icon="TIME",
        )
        row_ctrl = box_play.row(align=True)
        op_first = row_ctrl.operator("taremin_cloth.workflow_step_nav", text="", icon="REW")
        op_first.action = "FIRST"
        op_prev = row_ctrl.operator("taremin_cloth.workflow_step_nav", text="", icon="FRAME_PREV")
        op_prev.action = "PREV"
        play_icon = "PAUSE" if _SESSION.is_playing else "PLAY"
        play_text = "一時停止" if _SESSION.is_playing else "再生"
        row_ctrl.operator("taremin_cloth.workflow_play_toggle", text=play_text, icon=play_icon, depress=_SESSION.is_playing)
        op_next = row_ctrl.operator("taremin_cloth.workflow_step_nav", text="", icon="FRAME_NEXT")
        op_next.action = "NEXT"
        op_last = row_ctrl.operator("taremin_cloth.workflow_step_nav", text="", icon="FF")
        op_last.action = "LAST"

        row_opt = box_play.row(align=True)
        row_opt.prop(props, "play_interval", text="秒/工程")
        row_opt.prop(props, "loop_play", text="ループ", toggle=True)
        row_opt.prop(props, "sync_with_timeline", text="TL連動", toggle=True)
        box_play.prop(props, "overlay_mode", text="表示")

        # 工程リスト
        layout.template_list(
            "TAREMIN_UL_workflow_steps",
            "",
            props,
            "steps",
            props,
            "active_step_index",
            rows=5,
        )

        # 現在工程詳細
        box_det = layout.box()
        box_det.label(text=f"[{step.get('phase', '')}] {step.get('title', '')}", icon="INFO")
        desc = str(step.get("description", ""))
        if desc:
            for chunk in _wrap_text(desc, width=38):
                box_det.label(text=chunk)
        ops = step.get("operations", [])
        if ops:
            box_det.label(text="操作API: " + ", ".join(ops[:3]), icon="SCRIPT")

        m = step.get("metrics", {})
        metric_parts = [
            f"ピース:{m.get('pieces', '-')}",
            f"縫合:{m.get('seams', '-')}",
        ]
        if "self_intersections" in m:
            metric_parts.append(f"自己交差:{m['self_intersections']}")
            metric_parts.append(f"素体貫通:{m['collider_intersections']}")
        if "quads" in m:
            metric_parts.append(f"Quad:{m['quads']} ({m.get('quad_ratio', 0.0) * 100:.1f}%)")
        box_det.label(text=" / ".join(metric_parts))
        box_det.operator("taremin_cloth.workflow_open_in_pattern_editor", icon="EDITMODE_HLT")

        # 機能不足 (WorkflowGap)
        if len(props.gaps) > 0:
            box_gap = layout.box()
            box_gap.label(text=f"検出された機能不足 ({len(props.gaps)}件)", icon="ERROR")
            box_gap.template_list(
                "TAREMIN_UL_workflow_gaps",
                "",
                props,
                "gaps",
                props,
                "active_gap_index",
                rows=4,
            )
            if 0 <= props.active_gap_index < len(props.gaps):
                gp = props.gaps[props.active_gap_index]
                box_gap.label(text=f"{gp.gap_id} ({gp.category})", icon="BOOKMARKS")
                for line in _wrap_text(gp.detail, width=38):
                    box_gap.label(text=line)
                for line in _wrap_text("回避策: " + gp.workaround, width=38):
                    box_gap.label(text=line)
                box_gap.operator("taremin_cloth.workflow_jump_gap", icon="TRACKING_FORWARDS")


def _wrap_text(text: str, *, width: int = 38) -> list[str]:
    out: list[str] = []
    cur = text.strip()
    while len(cur) > width:
        out.append(cur[:width])
        cur = cur[width:]
    if cur:
        out.append(cur)
    return out


# ----------------------------------------------------------------------
# 登録・解除
# ----------------------------------------------------------------------
_CLASSES = (
    TAREMIN_PG_workflow_step_item,
    TAREMIN_PG_workflow_gap_item,
    TAREMIN_PG_workflow_player,
    TAREMIN_UL_workflow_steps,
    TAREMIN_UL_workflow_gaps,
    TAREMIN_OT_workflow_run_live,
    TAREMIN_OT_workflow_load_manifest,
    TAREMIN_OT_workflow_step_nav,
    TAREMIN_OT_workflow_play_toggle,
    TAREMIN_OT_workflow_jump_gap,
    TAREMIN_OT_workflow_open_in_pattern_editor,
    TAREMIN_OT_workflow_clear,
    TAREMIN_PT_workflow_player,
)

_IS_REGISTERED = False


def register() -> None:
    """Blender アドオン/ツールクラスとハンドラを登録する."""
    global _IS_REGISTERED
    if _IS_REGISTERED:
        return
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.taremin_workflow_player = bpy.props.PointerProperty(
        type=TAREMIN_PG_workflow_player
    )
    if _on_frame_change_post not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_on_frame_change_post)
    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)
    _IS_REGISTERED = True


def unregister() -> None:
    """登録したクラス・プロパティ・描画ハンドラ・タイマーをすべて安全に解除する."""
    global _IS_REGISTERED
    if not _IS_REGISTERED:
        return
    stop_playback()
    _remove_draw_handlers()
    _SESSION.garments.clear()
    _SESSION.controller = None
    _SESSION.canvas = None
    if _SESSION.temp_live_dir is not None:
        try:
            _SESSION.temp_live_dir.cleanup()
        except Exception:
            pass
        _SESSION.temp_live_dir = None

    if _on_frame_change_post in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(_on_frame_change_post)
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)

    if hasattr(bpy.types.Scene, "taremin_workflow_player"):
        del bpy.types.Scene.taremin_workflow_player

    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    _IS_REGISTERED = False
