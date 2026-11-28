"""
taremin_cloth シミュレーション キャッシュ・状態管理モジュール
レストポーズ座標、トポロジーシグネチャ、シミュレータインスタンス等のグローバル状態を一元管理する。
"""

from typing import Optional

import bpy
import numpy as np
from ..utils import topology
from ..utils.logger import logger
from .simconfig import collect_sim_config, sim_config_signature, purge_applied_signature

# シミュレータインスタンスを保持するグローバルキャッシュ (obj_name -> (sim, coords))
_simulators = {}
# レストポーズ（初期頂点座標）を保持するグローバルキャッシュ
_rest_positions = {}
# 伸縮グループの直前スケールキャッシュ（急激な変化の平滑化用）
_prev_elastic_scales = {}
# 伸縮グループの直前剛性倍率キャッシュ
_prev_elastic_multipliers = {}
# 伸縮グループの縫合完了待機解除済みキーキャッシュ (obj_name -> set[group_key])
_elastic_wait_released = {}
# 紐パーツの直前スケールキャッシュ（引き絞りの平滑化用）
_prev_string_scales = {}
# タイムライン再生用フレーム座標キャッシュ (obj_name -> { frame_num: np.ndarray })
_timeline_frame_cache = {}
# タイムライン再生用 紐(Curve)制御点キャッシュ (obj_name -> { frame_num: list[(curve_obj_name, np.ndarray)] })
_timeline_curve_cache = {}
# シミュレータ生成時トポロジー署名キャッシュ (obj_name -> (n_verts, n_edges, n_polys, n_sim_verts))
_simulator_topology_signatures = {}
# バッファリング開始フレーム番号 (obj_name -> start_frame)
_buffered_start_frames = {}
# 布パラメータシグネチャキャッシュ (obj_name -> params_tuple)
_cloth_param_signatures = {}
# アタッチメントピンの頂点インデックス・ウェイト一覧キャッシュ (cache_key -> list[(vert_idx, weight)])
_attachment_pin_indices_cache = {}
# アタッチメントピンの前回ローカルターゲット位置キャッシュ (obj_name -> target_signature)
_prev_attachment_pin_targets = {}
# アタッチメントピンで設定した前回頂点インデックス集合 (obj_name -> set[int])
_prev_attachment_pin_indices = {}
# 中継点縫合コントローラーキャッシュ (obj_name -> WaypointManager)
_waypoint_managers = {}
# 縫合クラスタマップキャッシュ (obj_name -> dict[int, list[int]])
_seam_cluster_maps = {}
# メッシュエッジ -> シミュレーションエッジ対応表キャッシュ (obj_name -> dict[int, int])
_mesh_edge_to_sim_edge_maps = {}
# 紐パーツランタイムデータキャッシュ (obj_name -> list[CurvePartRuntimeData])
_curve_parts_runtime_cache = {}


def get_mesh_edge_to_sim_edge_map(obj_name: str) -> Optional[dict[int, int]]:
    """オブジェクトの mesh.edges インデックス -> sim_edge インデックス対応表を取得する"""
    return _mesh_edge_to_sim_edge_maps.get(obj_name)


def set_mesh_edge_to_sim_edge_map(obj_name: str, edge_map: Optional[dict[int, int]]):
    """オブジェクトの mesh.edges インデックス -> sim_edge インデックス対応表を登録する"""
    if edge_map is not None:
        _mesh_edge_to_sim_edge_maps[obj_name] = edge_map
    else:
        _mesh_edge_to_sim_edge_maps.pop(obj_name, None)


def get_curve_parts_runtime(obj_name: str) -> list:
    """オブジェクトの紐パーツランタイムデータ一覧を取得する"""
    return _curve_parts_runtime_cache.get(obj_name, [])


def set_curve_parts_runtime(obj_name: str, parts: list):
    """オブジェクトの紐パーツランタイムデータをキャッシュに登録する"""
    if parts:
        _curve_parts_runtime_cache[obj_name] = parts
    else:
        _curve_parts_runtime_cache.pop(obj_name, None)


def get_seam_cluster_map(obj_name: str) -> dict[int, list[int]]:
    """オブジェクトの縫合クラスタマップ (頂点 -> パートナー頂点群) を取得する"""
    return _seam_cluster_maps.get(obj_name, {})


def set_seam_cluster_map(obj_name: str, cluster_map: dict[int, list[int]]):
    """オブジェクトの縫合クラスタマップをキャッシュに登録する"""
    if cluster_map:
        _seam_cluster_maps[obj_name] = cluster_map
    else:
        _seam_cluster_maps.pop(obj_name, None)


def _get_mesh_topology_signature(mesh):
    """メッシュのトポロジーシグネチャ (頂点数, 辺数, 面数) を取得する"""
    return (len(mesh.vertices), len(mesh.edges), len(mesh.polygons))


def cache_rest_positions(obj, *, force=False):
    """メッシュのレストポーズ（初期頂点座標）をキャッシュする
    - 初回
    - トポロジー（頂点数、辺数、面数）が変更された場合 (Dirty)
    - シミュレーションによる変形が起きていない初期状態（_taremin_cloth_is_deformed が False）の場合 (Dirty: ユーザーによる頂点移動編集)
    - force=True の場合
    にキャッシュを最新のメッシュ形状で更新する。
    """
    if not obj or obj.type != 'MESH':
        return

    mesh = obj.data
    sig = _get_mesh_topology_signature(mesh)
    n_verts = len(mesh.vertices)

    has_cache = "_taremin_cloth_rest_positions" in obj
    is_deformed = obj.get("_taremin_cloth_is_deformed", False)

    # シミュレーションによる変形が起きている最中は、force=Trueであっても変形座標でレストポーズを汚染しないよう上書きを拒否
    if is_deformed:
        logger.debug(f"[Cache] Refusing to cache rest positions for deformed object '{obj.name}' (is_deformed=True)")
        return

    cached_sig = None
    if "_taremin_cloth_rest_signature" in obj:
        try:
            cached_sig = tuple(obj["_taremin_cloth_rest_signature"])
        except Exception:
            cached_sig = None

    need_update = False
    if not has_cache or force:
        need_update = True
    elif cached_sig != sig:
        need_update = True
    elif not is_deformed:
        need_update = True

    logger.debug(
        f"[Cache] cache_rest_positions: obj='{obj.name}', force={force}, "
        f"has_cache={has_cache}, is_deformed={is_deformed}, sig={sig}, cached_sig={cached_sig}, need_update={need_update}"
    )

    if need_update:
        coords = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", coords)
        if "_taremin_cloth_rest_positions" in obj:
            del obj["_taremin_cloth_rest_positions"]
        obj["_taremin_cloth_rest_positions"] = coords.tobytes()
        obj["_taremin_cloth_rest_signature"] = list(sig)
        obj["_taremin_cloth_is_deformed"] = False

        settings = getattr(obj, "taremin_cloth", None)
        string_parts = getattr(settings, "string_parts", None) if settings else None
        if string_parts:
            from ..utils.curve_extract import extract_curve_polyline
            for sp in string_parts:
                curve_obj = getattr(sp, "curve_object", None)
                if curve_obj:
                    c_local, _, _ = extract_curve_polyline(curve_obj, apply_world_matrix=False)
                    if len(c_local) > 0:
                        if "_taremin_cloth_rest_positions" in curve_obj:
                            del curve_obj["_taremin_cloth_rest_positions"]
                        curve_obj["_taremin_cloth_rest_positions"] = c_local.astype(np.float32).tobytes()

        logger.info(f"[Cache] Cached rest positions for '{obj.name}' ({n_verts} verts, sig={sig})")
    else:
        logger.debug(f"[Cache] Rest positions update skipped for '{obj.name}'")


def _restore_curve_parts_rest_positions(obj, *, clear=False):
    """布オブジェクトに関連付けられた紐（Curve）オブジェクトの制御点座標を初期状態に復元する"""
    settings = getattr(obj, "taremin_cloth", None)
    string_parts = getattr(settings, "string_parts", None) if settings else None
    if not string_parts:
        return

    from ..utils.curve_extract import apply_coords_to_curve
    for sp in string_parts:
        curve_obj = getattr(sp, "curve_object", None)
        if not curve_obj:
            continue
        if "_taremin_cloth_rest_positions" in curve_obj:
            try:
                raw_c_rest = curve_obj["_taremin_cloth_rest_positions"]
                c_local = np.frombuffer(raw_c_rest, dtype=np.float32).reshape((-1, 3))
                apply_coords_to_curve(curve_obj, c_local, is_world_coords=False)
            except Exception as e:
                logger.warning(f"[Reset] Failed to restore curve rest positions for '{curve_obj.name}': {e}")
        if clear and "_taremin_cloth_rest_positions" in curve_obj:
            del curve_obj["_taremin_cloth_rest_positions"]


def restore_rest_positions(obj, *, clear=False, clear_timeline=True):
    """メッシュの頂点座標・トポロジーをレストポーズ（シミュレーション前の初期状態）に安全に復元する"""
    if not obj or obj.type != 'MESH':
        return

    logger.info(f"[Reset] restore_rest_positions called: obj='{obj.name}', clear={clear}, clear_timeline={clear_timeline}")
    clear_simulator_for_object(obj.name, clear_timeline=clear_timeline)

    # 1. 十字分割オブジェクトであり、メッシュが編集されていない場合はバックアップからQuad復元
    restore_fn = getattr(topology, "restore_pre_subdivision_mesh", None)
    if restore_fn and restore_fn(obj):
        logger.info(f"[Reset] Successfully restored topology & coordinates from pre-subdivision backup for '{obj.name}'")
        _restore_curve_parts_rest_positions(obj, clear=False)
        cache_rest_positions(obj, force=True)
        if clear:
            clear_backup_fn = getattr(topology, "clear_pre_subdivision_backup", None)
            if clear_backup_fn:
                clear_backup_fn(obj)
            if "_taremin_cloth_rest_positions" in obj:
                del obj["_taremin_cloth_rest_positions"]
            if "_taremin_cloth_rest_signature" in obj:
                del obj["_taremin_cloth_rest_signature"]
            if "_taremin_cloth_is_deformed" in obj:
                del obj["_taremin_cloth_is_deformed"]
            _restore_curve_parts_rest_positions(obj, clear=True)
        else:
            obj["_taremin_cloth_is_deformed"] = False
            obj.update_tag()
        return

    # 2. バックアップがない場合でも、十字分割の自己修復が可能な場合
    if getattr(topology, "is_cross_subdivided", None) and topology.is_cross_subdivided(obj):
        logger.info(f"[Reset] Self-healing: Dissolving center vertices to restore Quad mesh for '{obj.name}'")
        restore_quads_fn = getattr(topology, "restore_original_quads", None)
        if restore_quads_fn:
            restore_quads_fn(obj)

    # 3. レストポーズ座標の復元
    mesh = obj.data
    if "_taremin_cloth_rest_positions" in obj:
        initial_coords = np.frombuffer(obj["_taremin_cloth_rest_positions"], dtype=np.float32)
        mesh_verts = len(mesh.vertices)
        cache_verts = len(initial_coords) // 3
        logger.debug(f"[Reset] Coordinate restoration check for '{obj.name}': Mesh verts={mesh_verts}, Cache verts={cache_verts}")
        if mesh_verts == cache_verts:
            mesh.vertices.foreach_set("co", initial_coords)
            mesh.update()
            logger.info(f"[Reset] Restored {mesh_verts} vertex coordinates to rest positions for '{obj.name}'")
        else:
            logger.warning(
                f"[Reset] Vertex count mismatch for '{obj.name}': Mesh={mesh_verts}, Cache={cache_verts}. "
                f"Skipping coordinate restoration to preserve user mesh edits."
            )
            if not obj.get("_taremin_cloth_is_deformed", False):
                cache_rest_positions(obj, force=True)

    _restore_curve_parts_rest_positions(obj, clear=clear)

    if clear:
        clear_backup_fn = getattr(topology, "clear_pre_subdivision_backup", None)
        if clear_backup_fn:
            clear_backup_fn(obj)
        if "_taremin_cloth_rest_positions" in obj:
            del obj["_taremin_cloth_rest_positions"]
        if "_taremin_cloth_rest_signature" in obj:
            del obj["_taremin_cloth_rest_signature"]
        if "_taremin_cloth_is_deformed" in obj:
            del obj["_taremin_cloth_is_deformed"]
        logger.info(f"[Reset] Cleared all rest caches for '{obj.name}'")
    else:
        obj["_taremin_cloth_is_deformed"] = False
        obj.update_tag()


def clear_attachment_pin_cache(*, obj_name=None):
    """アタッチメントピン探索・ターゲット座標キャッシュを破棄する"""
    global _attachment_pin_indices_cache, _prev_attachment_pin_targets, _prev_attachment_pin_indices
    if obj_name is None:
        _attachment_pin_indices_cache.clear()
        _prev_attachment_pin_targets.clear()
        _prev_attachment_pin_indices.clear()
        return
    _prev_attachment_pin_targets.pop(obj_name, None)
    _prev_attachment_pin_indices.pop(obj_name, None)
    for k in list(_attachment_pin_indices_cache.keys()):
        if isinstance(k, tuple) and k[0] == obj_name:
            _attachment_pin_indices_cache.pop(k, None)


def clear_simulator_for_object(obj_name, *, clear_timeline=True):
    """特定オブジェクトに対応するシミュレータおよび関連キャッシュを破棄する"""
    global _simulators, _simulator_topology_signatures
    global _prev_elastic_scales, _prev_elastic_multipliers, _prev_string_scales, _waypoint_managers, _seam_cluster_maps, _mesh_edge_to_sim_edge_maps, _curve_parts_runtime_cache
    entry = _simulators.pop(obj_name, None)
    _simulator_topology_signatures.pop(obj_name, None)
    had_sim = entry is not None
    if had_sim:
        from .collider import clear_collider_cache_for_sim, clear_collider_motion_cache
        sim = entry[0] if isinstance(entry, tuple) else entry
        clear_collider_motion_cache(sim=sim)
        clear_collider_cache_for_sim(sim)
    _prev_elastic_scales.pop(obj_name, None)
    _prev_elastic_multipliers.pop(obj_name, None)
    _elastic_wait_released.pop(obj_name, None)
    _prev_string_scales.pop(obj_name, None)
    _waypoint_managers.pop(obj_name, None)
    _seam_cluster_maps.pop(obj_name, None)
    _mesh_edge_to_sim_edge_maps.pop(obj_name, None)
    _curve_parts_runtime_cache.pop(obj_name, None)
    purge_applied_signature(obj_name)
    from .params import clear_wrinkle_signature_cache
    clear_wrinkle_signature_cache(obj_name)
    clear_attachment_pin_cache(obj_name=obj_name)
    if clear_timeline:
        _timeline_frame_cache.pop(obj_name, None)
        _timeline_curve_cache.pop(obj_name, None)
        _buffered_start_frames.pop(obj_name, None)
        _cloth_param_signatures.pop(obj_name, None)
    if had_sim:
        logger.debug(f"[Simulator] Cleared simulator and caches for '{obj_name}'")


def clear_simulators():
    """全シミュレータインスタンスおよび各種キャッシュを破棄する"""
    from .collider import clear_collider_cache, clear_collider_motion_cache
    from .runner import restore_fast_playback
    global _simulators, _simulator_topology_signatures
    global _prev_elastic_scales, _prev_elastic_multipliers, _elastic_wait_released, _prev_string_scales, _timeline_frame_cache, _timeline_curve_cache, _buffered_start_frames, _cloth_param_signatures
    global _attachment_pin_indices_cache, _prev_attachment_pin_targets, _waypoint_managers, _seam_cluster_maps, _mesh_edge_to_sim_edge_maps, _curve_parts_runtime_cache
    restore_fast_playback()
    clear_collider_cache()
    clear_collider_motion_cache()
    purge_applied_signature(None)
    from .params import clear_wrinkle_signature_cache
    clear_wrinkle_signature_cache(None)
    count = len(_simulators)
    _simulators.clear()
    _simulator_topology_signatures.clear()
    _prev_elastic_scales.clear()
    _prev_elastic_multipliers.clear()
    _elastic_wait_released.clear()
    _prev_string_scales.clear()
    _timeline_frame_cache.clear()
    _timeline_curve_cache.clear()
    _buffered_start_frames.clear()
    _cloth_param_signatures.clear()
    clear_attachment_pin_cache(obj_name=None)
    _waypoint_managers.clear()
    _curve_parts_runtime_cache.clear()
    _seam_cluster_maps.clear()
    _mesh_edge_to_sim_edge_maps.clear()
    logger.debug(f"[Simulator] Cleared all {count} simulators and caches")


def get_cloth_params_signature(obj, *, scene=None):
    """布オブジェクトのシミュレーション物理パラメータシグネチャを生成する"""
    settings = getattr(obj, "taremin_cloth", None)
    if not settings or not getattr(settings, "is_cloth", False):
        return None

    elastic_tuples = ()
    if hasattr(settings, "elastic_groups"):
        elastic_tuples = tuple(
            (
                g.name,
                g.enabled,
                round(float(g.scale), 4),
                round(float(g.stiffness_multiplier), 4),
                round(float(getattr(g, "shrink_rate", 0.2)), 4),
                round(float(getattr(g, "wait_sewing_closure", 0.0)), 4),
                str(getattr(g, "pattern_source_id", "")),
                str(g.edge_indices_str),
            )
            for g in settings.elastic_groups
        )

    string_tuples = ()
    if hasattr(settings, "string_parts"):
        string_tuples = tuple(
            (
                bool(getattr(sp, "enabled", True)),
                getattr(sp.curve_object, "name", "") if getattr(sp, "curve_object", None) else "",
                int(getattr(sp, "tail_vert_count_left", 8)),
                int(getattr(sp, "tail_vert_count_right", 8)),
                int(getattr(sp, "eyelet_stride", 3)),
                round(float(getattr(sp, "linear_density", 0.015)), 5),
                round(float(getattr(sp, "radius", 0.003)), 5),
                round(float(getattr(sp, "pull_length", 0.0)), 5),
                round(float(getattr(sp, "pull_offset_left", 0.0)), 5),
                round(float(getattr(sp, "pull_offset_right", 0.0)), 5),
                str(getattr(sp, "guide_vert_indices_str", "")),
                str(getattr(sp, "seam_bridge_pairs_str", "")),
            )
            for sp in settings.string_parts
        )

    pin_obj_name = settings.pin_target_object.name if getattr(settings, "pin_target_object", None) else ""
    wrinkle_col_name = settings.wrinkle_collection.name if getattr(settings, "wrinkle_collection", None) else ""
    wrinkle_arm_name = settings.wrinkle_armature.name if getattr(settings, "wrinkle_armature", None) else ""
    sc = scene if scene is not None else getattr(getattr(bpy, "context", None), "scene", None)
    # 前半: トポロジー・再構築キー（SimConfigに含まれないBlender側構成キー）
    # 後半: Live物理キー（engine.simconfig の Single Source of Truth に完全委譲）
    return (
        str(getattr(settings, "pin_vertex_group", "")),
        pin_obj_name,
        str(getattr(settings, "pin_target_bone", "")),
        bool(getattr(settings, "enable_sewing", False)),
        round(float(getattr(settings, "thickness", 0.005)), 5),
        bool(getattr(settings, "enable_coarse_constraints", False)),
        str(getattr(settings, "self_collision_purpose", "STANDARD")),
        int(getattr(settings, "substeps", 20)),
        int(getattr(settings, "layer_id", 0)),
        str(getattr(settings, "triangulation_mode", "QUAD")),
        bool(getattr(settings, "use_wrinkle_field", False)),
        round(float(getattr(settings, "wrinkle_global_strength", 1.0)), 4),
        str(getattr(settings, "wrinkle_bone_name", "")),
        round(float(getattr(settings, "wrinkle_bone_radius", 0.0)), 5),
        round(float(getattr(settings, "wrinkle_valley_depth", 0.015)), 5),
        round(float(getattr(settings, "wrinkle_crest_depth", 0.020)), 5),
        wrinkle_col_name,
        wrinkle_arm_name,
        elastic_tuples,
        string_tuples,
        sim_config_signature(collect_sim_config(settings, scene=sc)),
    )


def check_and_update_params_signature(obj, *, scene=None):
    """パラメータが変更されていればキャッシュを自動破棄し、Trueを返す"""
    if not obj:
        return False
    new_sig = get_cloth_params_signature(obj, scene=scene)
    if new_sig is None:
        return False

    old_sig = _cloth_param_signatures.get(obj.name)
    if old_sig is not None and old_sig != new_sig:
        logger.info(f"[Cache] Cloth parameters changed for '{obj.name}'. Invaliding timeline cache & simulator.")
        clear_simulator_for_object(obj.name)
        _cloth_param_signatures[obj.name] = new_sig
        return True

    _cloth_param_signatures[obj.name] = new_sig
    return False


def get_timeline_cache_info(obj_name):
    """指定オブジェクトのタイムラインキャッシュ情報を取得する"""
    cache = _timeline_frame_cache.get(obj_name, {})
    count = len(cache)
    if count == 0:
        return {
            "count": 0,
            "range_str": "Empty",
            "size_kb": 0.0,
            "min_frame": 0,
            "max_frame": 0,
        }

    frames = sorted(cache.keys())
    min_f, max_f = frames[0], frames[-1]
    range_str = f"{min_f} - {max_f}" if count > 1 else str(min_f)
    sample = next(iter(cache.values()))
    size_kb = (len(sample) * 4 * count) / 1024.0
    return {
        "count": count,
        "range_str": range_str,
        "size_kb": size_kb,
        "min_frame": min_f,
        "max_frame": max_f,
    }


def clear_timeline_cache(obj_name=None):
    """タイムラインフレームキャッシュを破棄する"""
    if obj_name:
        _timeline_frame_cache.pop(obj_name, None)
        _timeline_curve_cache.pop(obj_name, None)
    else:
        _timeline_frame_cache.clear()
        _timeline_curve_cache.clear()


def is_object_baked(obj):
    """指定Clothオブジェクトがベイク済み（2フレーム以上のキャッシュが存在する）かを返す"""
    if not obj:
        return False
    cache = _timeline_frame_cache.get(obj.name, {})
    return len(cache) >= 2


def is_scene_baked(scene):
    """シーン内のいずれかのClothオブジェクトがベイク済みかを返す"""
    if not scene:
        return False
    for obj in scene.objects:
        if getattr(obj, "taremin_cloth", None) and obj.taremin_cloth.is_cloth and getattr(obj.taremin_cloth, "enabled", True):
            if is_object_baked(obj):
                return True
    return False


def free_object_bake(obj):
    """指定Clothオブジェクトのベイクデータを破棄し、初期レストポーズに復元する"""
    if not obj or obj.type != 'MESH':
        return
    clear_timeline_cache(obj.name)
    clear_simulator_for_object(obj.name, clear_timeline=True)
    restore_rest_positions(obj, clear=False, clear_timeline=True)
    obj.update_tag()
    logger.info(f"[Bake] Freed bake cache and restored rest shape for '{obj.name}'")


def free_scene_bake(scene):
    """シーン内すべてのClothオブジェクトのベイクデータを破棄し、初期レストポーズに復元する"""
    if not scene:
        return
    for obj in scene.objects:
        if getattr(obj, "taremin_cloth", None) and obj.taremin_cloth.is_cloth:
            free_object_bake(obj)
    clear_simulators()
    logger.info(f"[Bake] Freed all bake caches for scene '{scene.name}'")

