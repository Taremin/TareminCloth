# -*- coding: utf-8 -*-
"""型紙ドキュメントからBlenderメッシュへの非破壊3D統合ビルド (build.py)."""

from __future__ import annotations

from typing import Any, Optional
import bpy

import numpy as np

from ..engine import clear_simulators
from ..utils.weight_transfer import apply_transferred_user_vertex_groups, capture_user_vertex_groups
from .build_types import build_garment_mesh_geometry
from .document import Document


def _normalize_piece_uvs_local(uvs: np.ndarray, *, min_uv: np.ndarray, max_span: float) -> np.ndarray:
    """ピース内 UV を最小原点・等方スパン基準で [0, 1] に正規化する."""
    scale = max(float(max_span), 1e-6)
    return (uvs - min_uv) / scale


def _capture_user_vertex_groups_for_transfer(
    obj: bpy.types.Object,
    mesh: bpy.types.Mesh,
) -> Optional[tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray], dict[str, Any]]]:
    """トポロジー更新前に非 Piece_* 頂点グループウェイト、旧 UV 三角形データ、およびピース対応を退避する."""
    return capture_user_vertex_groups(obj, mesh, exclude_prefixes=("Piece_",))


def build_garment_mesh_in_place(
    doc: Document,
    *,
    target_object_name: str = "Garment_Cloth",
    scene: Optional[bpy.types.Scene] = None,
) -> Optional[bpy.types.Object]:
    """Document から3D衣服メッシュを構築し、既存オブジェクトが存在する場合は非破壊にIn-Place更新する.
    
    オブジェクトを削除・再生成せず、clear_simulators() 後に mesh.clear_geometry() と
    from_pydata() を用いることで、マテリアルやモディファイア、物理設定を保持する.
    """
    sc = scene or bpy.context.scene

    bones = None
    if sc is not None:
        try:
            from ..utils.view3d import extract_armature_bones_for_canvas
            bones = extract_armature_bones_for_canvas(sc)
        except Exception:
            pass

    # 1. 幾何データの構築 (Blender非依存コア)
    geom = build_garment_mesh_geometry(doc, bones=bones)
    if not geom.vertices_3d or not geom.faces:
        return None

    # シミュレーターキャッシュおよび縫合描画キャッシュのクリア（トポロジー変更対応）
    clear_simulators()
    try:
        from ..utils.drawing import clear_sewing_cache
        clear_sewing_cache()
    except Exception:
        pass

    # 2. オブジェクトおよびメッシュの取得または作成
    obj = sc.objects.get(target_object_name)
    captured_weights = None
    if obj is None or obj.type != 'MESH':
        mesh = bpy.data.meshes.new(name=f"{target_object_name}_Mesh")
        obj = bpy.data.objects.new(name=target_object_name, object_data=mesh)
        sc.collection.objects.link(obj)
    else:
        mesh = obj.data
        captured_weights = _capture_user_vertex_groups_for_transfer(obj, mesh)

    # 3. ジオメトリの In-Place 非破壊更新
    mesh.clear_geometry()
    # 面と縫合Loose Edgeを同時に登録
    mesh.from_pydata(geom.vertices_3d, geom.sewing_edges, geom.faces)
    mesh.update()

    # 4. UVレイヤーの設定
    uv_layer = mesh.uv_layers.active
    if uv_layer is None:
        uv_layer = mesh.uv_layers.new(name="UVMap")

    if uv_layer and geom.face_uvs:
        # loop_triangles または loops への書き込み
        for i, loop in enumerate(mesh.loops):
            if i < len(geom.face_uvs):
                uv_layer.data[i].uv = geom.face_uvs[i]

    # 5. 面属性 (Attributes) の登録
    # pattern_piece_index
    attr_piece = mesh.attributes.get("pattern_piece_index")
    if attr_piece is None:
        attr_piece = mesh.attributes.new(name="pattern_piece_index", type='INT', domain='FACE')
    for i, p_idx in enumerate(geom.face_piece_indices):
        if i < len(attr_piece.data):
            attr_piece.data[i].value = p_idx

    # cloth_layer
    attr_layer = mesh.attributes.get("cloth_layer")
    if attr_layer is None:
        attr_layer = mesh.attributes.new(name="cloth_layer", type='INT', domain='FACE')
    for i, l_id in enumerate(geom.face_layer_ids):
        if i < len(attr_layer.data):
            attr_layer.data[i].value = l_id

    # 6. 頂点グループの作成・更新
    # 既存の Piece_* 頂点グループをクリアして再作成
    for vg_name in list(obj.vertex_groups.keys()):
        if vg_name.startswith("Piece_") or vg_name == "Cloth_Pin":
            obj.vertex_groups.remove(obj.vertex_groups[vg_name])

    for p_name, v_indices in geom.piece_vertex_map.items():
        vg = obj.vertex_groups.new(name=f"Piece_{p_name}")
        if v_indices:
            vg.add(v_indices, 1.0, 'REPLACE')

    # 再ビルド前に退避したユーザー定義頂点グループ（および手描き Cloth_Pin）を UV 転写で復元
    # Loose 縫合中継点（面を持たない頂点）は誤転写を防ぐため対象外とし、
    # ピース対応が取れる箇所はピースローカル正規化 UV で別ピース混入やリパックずれを防ぐ。
    if captured_weights is not None and geom.face_uvs:
        n_new_verts = len(geom.vertices_3d)
        new_vert_uvs = np.zeros((n_new_verts, 2), dtype=np.float32)
        has_face_uv = np.zeros(n_new_verts, dtype=bool)
        for f_i, tri in enumerate(geom.faces):
            for k in range(3):
                l_idx = f_i * 3 + k
                if l_idx < len(geom.face_uvs):
                    v_i = int(tri[k])
                    new_vert_uvs[v_i] = geom.face_uvs[l_idx]
                    has_face_uv[v_i] = True
        apply_transferred_user_vertex_groups(
            obj,
            captured_weights=captured_weights,
            piece_vertex_map=geom.piece_vertex_map,
            new_vert_uvs=new_vert_uvs,
            has_face_uv=has_face_uv,
            n_new_verts=n_new_verts,
        )

    if geom.pin_vertex_indices:
        vg_pin = obj.vertex_groups.get("Cloth_Pin") or obj.vertex_groups.new(name="Cloth_Pin")
        vg_pin.add(geom.pin_vertex_indices, 1.0, 'REPLACE')
        # アドオン設定の pin_vertex_group に自動指定
        if hasattr(obj, "taremin_cloth"):
            obj.taremin_cloth.pin_vertex_group = "Cloth_Pin"

    # 7. アドオンの布シミュレーション設定を有効化
    if hasattr(obj, "taremin_cloth"):
        obj.taremin_cloth.is_cloth = True
        if geom.sewing_edges:
            obj.taremin_cloth.enable_sewing = True

        # 型紙 ElasticBand / Seam.shrink 由来の伸縮グループを非破壊同期（手動作成グループは保護）
        if hasattr(obj.taremin_cloth, "elastic_groups"):
            pair_to_mesh_edge_idx = {
                (min(int(e.vertices[0]), int(e.vertices[1])), max(int(e.vertices[0]), int(e.vertices[1]))): int(e.index)
                for e in mesh.edges
            }
            active_source_ids: set[str] = set()
            resolved_groups: list[tuple[str, Any, list[int]]] = []
            for eb in getattr(geom, "elastic_bands", ()):
                source_key = eb.band_id if eb.band_id.startswith("seam_shrink:") else f"elastic:{eb.band_id}"
                edge_indices = [
                    pair_to_mesh_edge_idx[(min(int(u), int(v)), max(int(u), int(v)))]
                    for (u, v) in eb.edge_vertex_pairs
                    if (min(int(u), int(v)), max(int(u), int(v))) in pair_to_mesh_edge_idx
                ]
                if edge_indices:
                    active_source_ids.add(source_key)
                    resolved_groups.append((source_key, eb, edge_indices))

            groups = obj.taremin_cloth.elastic_groups
            seen_src_ids: set[str] = set()
            for idx in range(len(groups) - 1, -1, -1):
                src_id = getattr(groups[idx], "pattern_source_id", "")
                if src_id:
                    if src_id not in active_source_ids or src_id in seen_src_ids:
                        groups.remove(idx)
                    else:
                        seen_src_ids.add(src_id)

            existing_by_src = {
                getattr(g, "pattern_source_id", ""): g
                for g in groups
                if getattr(g, "pattern_source_id", "")
            }
            for source_key, eb, edge_indices in resolved_groups:
                grp = existing_by_src.get(source_key)
                if grp is None:
                    grp = groups.add()
                grp.name = eb.name
                grp.scale = float(eb.scale)
                grp.stiffness_multiplier = float(eb.stiffness_multiplier)
                grp.shrink_rate = float(eb.shrink_rate)
                grp.wait_sewing_closure = float(eb.wait_sewing_closure)
                grp.enabled = bool(eb.enabled)
                if len(eb.color) >= 4:
                    grp.color = tuple(float(c) for c in eb.color[:4])
                grp.pattern_source_id = source_key
                grp.set_edge_indices(edge_indices)

            if len(groups) == 0:
                obj.taremin_cloth.active_elastic_group_index = 0
            elif obj.taremin_cloth.active_elastic_group_index >= len(groups):
                obj.taremin_cloth.active_elastic_group_index = len(groups) - 1

    return obj


def collect_missing_target_bones(
    doc: Document,
    bones: Optional[dict[str, Any]],
) -> list[tuple[str, str]]:
    """ドキュメント内で対象アーマチュアに存在しない target_bone を持つ (piece_name, bone_name) 一覧を返す."""
    missing: list[tuple[str, str]] = []
    for pid, piece in doc.pieces.items():
        pl = doc.placements.get(pid)
        if pl and pl.target_bone and (not bones or pl.target_bone not in bones):
            missing.append((piece.name, pl.target_bone))
    return missing
