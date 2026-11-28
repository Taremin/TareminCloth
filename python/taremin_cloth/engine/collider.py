"""
taremin_cloth コライダー同期モジュール
Blenderシーン内のコライダーオブジェクト（Sphere, Plane, Capsule, Mesh）を検出し、
ワールド座標変換を行ってGPUシミュレータに差分同期する。
"""

import math
import bpy
import numpy as np
try:
    import mathutils
except ImportError:
    mathutils = None
from ..utils.args_guard import allow_positional
from ..utils.logger import logger
from ..utils.validation import close_open_boundary_loops_numpy
from .sdf_baker import (
    get_or_bake_bone_sdf_for_object,
    get_or_bake_mesh_sdf_for_object,
    get_armature_modifier,
    BoneSdfBakeResult,
    MeshSdfBakeResult,
    extract_dynamic_sdf_setup_data,
    _last_sdf_bake_info,
    DEFAULT_MESH_SDF_MAX_VRAM_MB,
)

_collider_cache = {}
_bone_sdf_cache = {}
_bone_sdf_signatures = {}
_bone_sdf_multi_warned = set()
_scene_mesh_collider_cache = {}
MAX_SCENE_MESH_CACHE_ENTRIES = 64
_bone_pose_signatures = {}
# コライダーおよびボーンSDFの移動量追跡キャッシュ（CFL適応サブステップの外部変位通知用）
# clear_collider_cache()（設定変更時のみ）では消去せず、シミュレータ破棄時のみ消去する。
_collider_motion_locs_cache = {}
# 直近のコライダー同期のSDF取得元 {sim_id: {"sdf_source": "baked"|"disk"|"memory"|"failed"|"none"}}
# 起動サマリー表示用。Blenderはシングルスレッド逐次実行のため、呼び出し直後の参照で安全。
_last_sync_info = {}

COLLIDER_IGNORED_MODIFIER_TYPES = {'SUBSURF', 'SOLIDIFY', 'MULTIRES', 'BEVEL'}


def get_collider_eval_mesh(obj, depsgraph):
    """
    コライダー用評価メッシュを取得する。
    LATTICEやARMATUREなどのデフォーマーは反映するが、
    頂点・面を増殖・二重化するSUBSURFやSOLIDIFY等は一時無効化して取得する。
    戻り値: (mesh, eval_obj, disabled_mods)
    """
    disabled_mods = []
    for mod in getattr(obj, "modifiers", []):
        if mod.type in COLLIDER_IGNORED_MODIFIER_TYPES and getattr(mod, "show_viewport", False):
            mod.show_viewport = False
            disabled_mods.append(mod)

    eval_obj = None
    try:
        if disabled_mods:
            if depsgraph is not None:
                depsgraph.update()
            else:
                try:
                    depsgraph = bpy.context.evaluated_depsgraph_get()
                except Exception:
                    depsgraph = None
        eval_obj = obj.evaluated_get(depsgraph) if depsgraph else obj
        mesh = eval_obj.to_mesh() if depsgraph else obj.data
        return mesh, eval_obj, disabled_mods
    except Exception as e:
        logger.warning(f"[Collider Sync] 評価メッシュ取得失敗、obj.dataにフォールバックします: {e}")
        return getattr(obj, "data", None), None, disabled_mods


def cleanup_collider_eval_mesh(eval_obj, disabled_mods):
    """get_collider_eval_mesh で取得した評価メッシュとモディファイア状態を解放・復元する"""
    if eval_obj is not None:
        try:
            eval_obj.to_mesh_clear()
        except Exception:
            pass
    for mod in disabled_mods:
        mod.show_viewport = True


def clear_collider_cache():
    global _collider_cache, _bone_sdf_cache, _bone_sdf_signatures, _bone_sdf_multi_warned
    global _scene_mesh_collider_cache, _bone_pose_signatures
    _collider_cache.clear()
    _bone_sdf_cache.clear()
    _scene_mesh_collider_cache.clear()
    _bone_pose_signatures.clear()
    _bone_sdf_signatures.clear()
    _bone_sdf_multi_warned.clear()
    _last_sync_info.clear()
    try:
        from .runner import clear_collider_armature_cache
        clear_collider_armature_cache()
    except Exception:
        pass


def clear_collider_cache_for_sim(sim):
    """特定シミュレータインスタンスに紐づく `id(sim)` 単位のコライダー・SDFキャッシュを破棄する。"""
    if sim is None:
        return
    sim_id = id(sim)
    _collider_cache.pop(sim_id, None)
    _bone_sdf_cache.pop(sim_id, None)
    _bone_sdf_signatures.pop(sim_id, None)
    _last_sync_info.pop(sim_id, None)
    stale_warn = [
        k for k in _bone_sdf_multi_warned
        if isinstance(k, tuple) and len(k) > 0 and k[0] == sim_id
    ]
    for k in stale_warn:
        _bone_sdf_multi_warned.discard(k)


def _resolve_scene_object(name_or_obj, scene):
    """オブジェクト名（または後方互換のためオブジェクト本体）から生存中のシーンオブジェクトを解決する。"""
    if name_or_obj is None:
        return None
    if not isinstance(name_or_obj, str):
        return name_or_obj
    data_objs = getattr(getattr(bpy, "data", None), "objects", None)
    if data_objs is not None and hasattr(data_objs, "get"):
        found = data_objs.get(name_or_obj)
        if found is not None:
            return found
    for obj in getattr(scene, "objects", []):
        if getattr(obj, "name", None) == name_or_obj:
            return obj
    return None


def _extract_world_scale(col_obj, world_mat):
    """ワールド変換行列（またはオブジェクト）から各軸スケール絶対値を取得する。"""
    if hasattr(world_mat, "to_scale"):
        try:
            s = world_mat.to_scale()
            return (abs(float(s[0])), abs(float(s[1])), abs(float(s[2])))
        except Exception:
            pass
    try:
        mat_np = np.asarray(world_mat, dtype=np.float64)
        if mat_np.ndim == 2 and mat_np.shape[0] >= 3 and mat_np.shape[1] >= 3:
            sx = float(np.linalg.norm(mat_np[:3, 0]))
            sy = float(np.linalg.norm(mat_np[:3, 1]))
            sz = float(np.linalg.norm(mat_np[:3, 2]))
            return (sx, sy, sz)
    except Exception:
        pass
    obj_scale = getattr(col_obj, "scale", (1.0, 1.0, 1.0))
    try:
        return (abs(float(obj_scale[0])), abs(float(obj_scale[1])), abs(float(obj_scale[2])))
    except Exception:
        return (1.0, 1.0, 1.0)


def _extract_primitive_collider_data(col_obj, col_settings):
    """解析コライダー (SPHERE/PLANE/CAPSULE) のワールド座標・法線・端点・半径を共通算出する。"""
    world_mat = col_obj.matrix_world
    if hasattr(world_mat, "translation"):
        loc = world_mat.translation
        loc_xyz = [float(loc[0]), float(loc[1]), float(loc[2])]
    else:
        mat_np = np.asarray(world_mat, dtype=np.float64)
        loc_xyz = [float(mat_np[0, 3]), float(mat_np[1, 3]), float(mat_np[2, 3])]

    restitution = float(getattr(col_settings, "restitution", 0.0))
    friction = float(getattr(col_settings, "friction", 0.5))
    ctype = col_settings.collider_type

    if ctype == 'SPHERE':
        sx, sy, sz = _extract_world_scale(col_obj, world_mat)
        radius = float(col_settings.radius) * max(sx, sy, sz, 1e-6)
        return {
            "collider_type": 0,
            "friction": friction,
            "restitution": restitution,
            "point_a": loc_xyz,
            "radius": radius,
            "point_b": [0.0, 0.0, 0.0],
        }

    if ctype == 'PLANE':
        normal = [0.0, 0.0, 1.0]
        converted = False
        if mathutils is not None and hasattr(world_mat, "to_3x3"):
            try:
                mat3 = world_mat.to_3x3()
                if hasattr(mat3, "inverted_safe"):
                    n_vec = (mat3.inverted_safe().transposed() @ mathutils.Vector((0.0, 0.0, 1.0))).normalized()
                else:
                    n_vec = (mat3 @ mathutils.Vector((0.0, 0.0, 1.0))).normalized()
                if getattr(n_vec, "length", 0.0) > 1e-8:
                    normal = [float(n_vec.x), float(n_vec.y), float(n_vec.z)]
                    converted = True
            except Exception:
                converted = False
        if not converted:
            try:
                mat3_np = np.asarray(world_mat, dtype=np.float64)[:3, :3]
                inv_t = np.linalg.pinv(mat3_np).T
                n_np = inv_t @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                n_len = float(np.linalg.norm(n_np))
                if n_len > 1e-8:
                    normal = [float(x) for x in (n_np / n_len)]
            except Exception:
                pass
        return {
            "collider_type": 2,
            "friction": friction,
            "restitution": restitution,
            "point_a": loc_xyz,
            "radius": 0.0,
            "point_b": normal,
        }

    if ctype == 'CAPSULE':
        base_r = float(col_settings.radius)
        sx, sy, _sz = _extract_world_scale(col_obj, world_mat)
        world_radius = base_r * max(sx, sy, 1e-6)
        pt_a = None
        pt_b = None
        if mathutils is not None:
            try:
                va = world_mat @ mathutils.Vector((0.0, 0.0, -base_r))
                vb = world_mat @ mathutils.Vector((0.0, 0.0, base_r))
                pt_a = [float(va[0]), float(va[1]), float(va[2])]
                pt_b = [float(vb[0]), float(vb[1]), float(vb[2])]
            except Exception:
                pt_a = None
        if pt_a is None or pt_b is None:
            try:
                mat4 = np.asarray(world_mat, dtype=np.float64)
                pa_h = mat4 @ np.array([0.0, 0.0, -base_r, 1.0], dtype=np.float64)
                pb_h = mat4 @ np.array([0.0, 0.0, base_r, 1.0], dtype=np.float64)
                pt_a = [float(pa_h[0]), float(pa_h[1]), float(pa_h[2])]
                pt_b = [float(pb_h[0]), float(pb_h[1]), float(pb_h[2])]
            except Exception:
                pt_a = [loc_xyz[0], loc_xyz[1], loc_xyz[2] - base_r]
                pt_b = [loc_xyz[0], loc_xyz[1], loc_xyz[2] + base_r]
        return {
            "collider_type": 1,
            "friction": friction,
            "restitution": restitution,
            "point_a": pt_a,
            "radius": world_radius,
            "point_b": pt_b,
        }

    return None


def _extract_active_joint_mesh_triangles(obj, col_settings, *, arm_mod, bake_res, depsgraph):
    """BONE_SDF (STATIC) ハイブリッドモード用に関節部の動的アクティブ三角形を抽出する。"""
    if not getattr(col_settings, "enable_joint_mesh", True) or bake_res is None:
        return None, None, None
    if len(getattr(bake_res, "joint_face_indices", ())) == 0:
        return None, None, None

    rot_threshold_deg = float(getattr(col_settings, "joint_rotation_threshold", 2.0))
    rot_threshold_rad = math.radians(rot_threshold_deg)

    active_indices = None
    if rot_threshold_deg <= 0.0 or not bake_res.joint_faces_by_pair:
        active_indices = bake_res.joint_face_indices
    else:
        arm_obj = getattr(arm_mod, "object", None)
        active_pair_faces = []
        if arm_obj and getattr(arm_obj, "pose", None):
            for (_p_name, c_name), p_faces in bake_res.joint_faces_by_pair.items():
                pb_c = arm_obj.pose.bones.get(c_name)
                if not pb_c:
                    continue
                delta_angle = 0.0
                rot_mode = pb_c.rotation_mode
                if rot_mode == 'QUATERNION':
                    q = pb_c.rotation_quaternion
                    delta_angle = 2.0 * math.acos(min(abs(float(q[0])), 1.0))
                elif rot_mode == 'AXIS_ANGLE':
                    delta_angle = abs(float(pb_c.rotation_axis_angle[0]))
                else:
                    e = pb_c.rotation_euler
                    delta_angle = math.sqrt(float(e.x)**2 + float(e.y)**2 + float(e.z)**2)

                if delta_angle >= rot_threshold_rad:
                    active_pair_faces.append(p_faces)

        if active_pair_faces:
            active_indices = np.unique(np.concatenate(active_pair_faces))
        else:
            active_indices = np.empty(0, dtype=np.int32)

    if active_indices is None or len(active_indices) == 0:
        return None, None, None

    mesh, eval_obj, disabled_mods = get_collider_eval_mesh(obj, depsgraph)
    try:
        target_obj = eval_obj if eval_obj else obj
        return _extract_mesh_collider_triangles(
            mesh, target_obj, col_settings, triangle_indices=active_indices
        )
    finally:
        cleanup_collider_eval_mesh(eval_obj, disabled_mods)


def clear_collider_motion_cache(*, sim=None):
    """シミュレータ破棄時にコライダー移動量追跡キャッシュを破棄する。"""
    if sim is None:
        _collider_motion_locs_cache.clear()
    else:
        _collider_motion_locs_cache.pop(id(sim), None)


def _measure_and_update_motion(sim_id: int, *, key: str, pos_arr: np.ndarray) -> float:
    """対象コライダー（またはボーン群）の前フレームからの最大変位量を計算し、履歴を更新する。"""
    per_sim = _collider_motion_locs_cache.setdefault(sim_id, {})
    cur = np.asarray(pos_arr, dtype=np.float32)
    prev = per_sim.get(key)
    per_sim[key] = cur.copy()
    if prev is None or prev.shape != cur.shape or cur.size == 0:
        return 0.0
    diff = cur - prev
    if diff.ndim == 1:
        return float(np.linalg.norm(diff))
    return float(np.max(np.linalg.norm(diff, axis=1)))


@allow_positional
def _extract_mesh_collider_triangles(mesh, target_obj, col_settings, triangle_indices=None):
    """
    メッシュおよびコライダー設定からワールド座標系三角形配列、属性ブロック、および辞書リストを抽出する。
    戻り値: (tri_coords, attr_block, dict_list) または (None, None, None)
    """
    if not mesh:
        return None, None, None

    mesh.calc_loop_triangles()
    n_verts = len(mesh.vertices)
    n_tris = len(mesh.loop_triangles)

    if n_verts == 0 or n_tris == 0:
        return None, None, None

    raw_coords = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", raw_coords)
    v_local = raw_coords.reshape((n_verts, 3))

    mat_np = np.array(target_obj.matrix_world, dtype=np.float32)
    ones = np.ones((n_verts, 1), dtype=np.float32)
    v_homo = np.hstack([v_local, ones])
    v_world = (v_homo @ mat_np.T)[:, :3]

    tri_indices = np.empty(n_tris * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri_indices)
    tri_indices_2d = tri_indices.reshape((n_tris, 3))

    if triangle_indices is not None:
        valid_idx = triangle_indices[triangle_indices < n_tris]
        if len(valid_idx) == 0:
            return None, None, None
        tri_coords = v_world[tri_indices_2d[valid_idx]]
        selected_count = len(valid_idx)
    else:
        if bool(getattr(col_settings, "close_open_boundaries", True)):
            v_world, tri_indices_2d, _ = close_open_boundary_loops_numpy(v_world, tri_indices_2d)
        tri_coords = v_world[tri_indices_2d]
        selected_count = len(tri_indices_2d)

    cur_friction = float(col_settings.friction)
    cur_thickness = float(col_settings.thickness)
    cur_restitution = float(getattr(col_settings, "restitution", 0.0))
    is_single = bool(getattr(col_settings, "single_sided", True))
    is_recovery = bool(getattr(col_settings, "enable_single_sided_recovery", True))
    cur_flags = 0.0
    if is_single:
        cur_flags += 1.0
        if not is_recovery:
            cur_flags += 2.0

    attr_row = np.array([cur_friction, cur_thickness, cur_restitution, cur_flags], dtype=np.float32)
    attr_block = np.tile(attr_row, (selected_count, 1))

    dict_list = [
        {
            "p0": [float(tri[0][0]), float(tri[0][1]), float(tri[0][2])],
            "p1": [float(tri[1][0]), float(tri[1][1]), float(tri[1][2])],
            "p2": [float(tri[2][0]), float(tri[2][1]), float(tri[2][2])],
            "friction": cur_friction,
            "thickness": cur_thickness,
            "restitution": cur_restitution,
            "flags": int(cur_flags),
        }
        for tri in tri_coords
    ]

    return tri_coords, attr_block, dict_list


def extract_all_scene_colliders(*, scene=None, depsgraph=None):
    """
    シーン内のすべてのコライダー（球、平面、カプセル、一般メッシュ、および BONE_SDF の関節メッシュ）を抽出する。
    Blender In-process (sync_colliders) および Taremin Cloth GUI (gui_client) の両方で使用され、完全な挙動一致を保証する。
    """
    import bpy
    if scene is None:
        scene = bpy.context.scene

    analytic_colliders = []
    mesh_triangles_data = []
    all_mesh_triangles = []
    all_mesh_attributes = []
    has_cluster_culling = False
    max_sweep_margin = 0.05

    for obj in getattr(scene, "objects", []):
        col_settings = getattr(obj, "taremin_cloth_collider", None)
        if not col_settings or not getattr(col_settings, "is_collider", False) or not getattr(col_settings, "enabled", True):
            continue

        if col_settings.collider_type in ('SPHERE', 'PLANE', 'CAPSULE'):
            pdata = _extract_primitive_collider_data(obj, col_settings)
            if pdata is not None:
                analytic_colliders.append(pdata)
        elif col_settings.collider_type == 'MESH' and obj.type == 'MESH':
            cur_friction = float(col_settings.friction)
            cur_thickness = float(col_settings.thickness)
            cur_restitution = float(getattr(col_settings, "restitution", 0.0))
            is_single = bool(getattr(col_settings, "single_sided", True))
            is_recovery = bool(getattr(col_settings, "enable_single_sided_recovery", True))
            cur_flags = 0.0
            if is_single:
                cur_flags += 1.0
                if not is_recovery:
                    cur_flags += 2.0

            if getattr(col_settings, "enable_cluster_culling", False):
                has_cluster_culling = True
            sweep_m = float(getattr(col_settings, "sweep_margin_offset", 0.05))
            if sweep_m > max_sweep_margin:
                max_sweep_margin = sweep_m

            mesh, eval_obj, disabled_mods = get_collider_eval_mesh(obj, depsgraph)
            try:
                target_obj = eval_obj if eval_obj else obj
                tri_coords, attr_block, dict_list = _extract_mesh_collider_triangles(mesh, target_obj, col_settings)
                if tri_coords is not None:
                    all_mesh_triangles.append(tri_coords)
                    all_mesh_attributes.append(attr_block)
                    mesh_triangles_data.extend(dict_list)
            finally:
                cleanup_collider_eval_mesh(eval_obj, disabled_mods)

        elif col_settings.collider_type == 'BONE_SDF':
            arm_mod = get_armature_modifier(obj)
            if not arm_mod or not arm_mod.object:
                continue

            update_mode = getattr(col_settings, "sdf_update_mode", "STATIC")
            # DYNAMIC_GPU の場合はGPU側でメッシュ変形に追従するため、関節メッシュハイブリッドの重いCPU to_mesh()評価はスキップ
            if update_mode == 'DYNAMIC_GPU':
                continue

            bake_res = get_or_bake_bone_sdf_for_object(obj, col_settings)
            if not bake_res or bake_res.depth == 0:
                continue

            # ハイブリッドモード: 関節部メッシュ三角形を抽出してメッシュコライダーに追加（動的アクティブ化対応）
            tri_coords, attr_block, dict_list = _extract_active_joint_mesh_triangles(
                obj,
                col_settings,
                arm_mod=arm_mod,
                bake_res=bake_res,
                depsgraph=depsgraph,
            )
            if tri_coords is not None:
                all_mesh_triangles.append(tri_coords)
                all_mesh_attributes.append(attr_block)
                mesh_triangles_data.extend(dict_list)

    return {
        "analytic_colliders": analytic_colliders,
        "mesh_triangles_data": mesh_triangles_data,
        "all_mesh_triangles": all_mesh_triangles,
        "all_mesh_attributes": all_mesh_attributes,
        "has_cluster_culling": has_cluster_culling,
        "max_sweep_margin": max_sweep_margin,
    }


def sync_colliders(sim, scene, *, depsgraph=None, force=False, cloth_obj=None):
    """
    Blender シーン内のすべてのコライダーオブジェクトの最新位置・姿勢を
    GpuClothSimulator コアに同期する。
    """
    collider_objs = []
    col_state = []
    has_active_anim = False
    has_bone_sdf = False

    for obj in scene.objects:
        col_settings = getattr(obj, "taremin_cloth_collider", None)
        if col_settings and col_settings.is_collider and getattr(col_settings, "enabled", True):
            collider_objs.append((obj, col_settings))
            anim_s = getattr(col_settings, "anim", None)
            if anim_s and anim_s.enabled:
                has_active_anim = True
            if col_settings.collider_type == 'BONE_SDF':
                has_bone_sdf = True
                update_mode = getattr(col_settings, "sdf_update_mode", "STATIC")
                # DYNAMIC_GPU の場合はGPU側で変形追従するため、CPU側で毎フレーム clear_colliders() や to_mesh() を回さない
                if update_mode != 'DYNAMIC_GPU' and getattr(col_settings, "enable_joint_mesh", True):
                    arm_mod = get_armature_modifier(obj)
                    if arm_mod is not None:
                        arm_o = getattr(arm_mod, "object", None)
                        if arm_o and ((arm_o.animation_data and arm_o.animation_data.action) or (getattr(arm_o, "data", None) and arm_o.data.animation_data and arm_o.data.animation_data.action)):
                            has_active_anim = True
                        elif not arm_o:
                            has_active_anim = True
                    elif obj.animation_data and obj.animation_data.action:
                        has_active_anim = True
            elif col_settings.collider_type == 'MESH_SDF' and obj.type == 'MESH':
                has_bone_sdf = True
                if obj.animation_data and obj.animation_data.action:
                    has_active_anim = True
            elif col_settings.collider_type == 'MESH' and obj.type == 'MESH':
                arm_mod = get_armature_modifier(obj)
                if arm_mod is not None:
                    arm_o = getattr(arm_mod, "object", None)
                    if arm_o and ((arm_o.animation_data and arm_o.animation_data.action) or (getattr(arm_o, "data", None) and arm_o.data.animation_data and arm_o.data.animation_data.action)):
                        has_active_anim = True
                    elif not arm_o:
                        has_active_anim = True
                elif obj.animation_data and obj.animation_data.action:
                    has_active_anim = True
                elif getattr(obj.data, "shape_keys", None) and obj.data.shape_keys.animation_data:
                    has_active_anim = True
                else:
                    for mod in getattr(obj, "modifiers", []):
                        if mod.type == 'LATTICE' and getattr(mod, "object", None):
                            lat_o = mod.object
                            if (lat_o.animation_data and lat_o.animation_data.action) or (
                                getattr(lat_o.data, "animation_data", None) and lat_o.data.animation_data.action
                            ):
                                has_active_anim = True
                                break

            mat = obj.matrix_world
            mat_tuple = (
                round(mat[0][0], 4), round(mat[0][1], 4), round(mat[0][2], 4), round(mat[0][3], 4),
                round(mat[1][0], 4), round(mat[1][1], 4), round(mat[1][2], 4), round(mat[1][3], 4),
                round(mat[2][0], 4), round(mat[2][1], 4), round(mat[2][2], 4), round(mat[2][3], 4),
            )
            v_len = len(obj.data.vertices) if obj.type == 'MESH' else 0
            col_state.append((
                obj.name,
                col_settings.collider_type,
                mat_tuple,
                v_len,
                round(col_settings.friction, 3),
                round(getattr(col_settings, "restitution", 0.0), 3),
                round(col_settings.radius, 4),
                round(col_settings.thickness, 4),
                bool(getattr(col_settings, "single_sided", True)),
                bool(getattr(col_settings, "enable_single_sided_recovery", True)),
                str(getattr(col_settings, "sdf_update_mode", "STATIC")),
                str(getattr(col_settings, "sdf_resolution", "64")),
                round(getattr(col_settings, "sdf_margin", 0.2), 3),
                round(getattr(col_settings, "weight_threshold", 0.02), 4),
                round(getattr(col_settings, "blend_k", 0.05), 4),
                bool(getattr(col_settings, "enable_joint_mesh", True)),
                round(getattr(col_settings, "joint_weight_threshold", 0.85), 2),
                round(getattr(col_settings, "joint_rotation_threshold", 2.0), 3),
                round(getattr(col_settings, "mesh_sdf_voxel_size", 0.004), 4),
                round(getattr(col_settings, "mesh_sdf_margin", 0.02), 4),
                int(getattr(col_settings, "mesh_sdf_max_vram_mb", DEFAULT_MESH_SDF_MAX_VRAM_MB)),
                bool(getattr(col_settings, "mesh_sdf_auto_scale", True)),
                bool(getattr(col_settings, "close_open_boundaries", True)),
            ))

    sim_id = id(sim)
    state_key = tuple(col_state)
    state_changed = force or has_active_anim or (_collider_cache.get(sim_id) != state_key)

    logger.debug(f"[Collider Sync] Frame {getattr(scene, 'frame_current', -1)}: state_changed={state_changed} (force={force}, has_active_anim={has_active_anim})")
    if state_changed:
        _collider_cache[sim_id] = state_key
        sim.clear_colliders()
        scene_cache_key = (getattr(scene, "name", ""), getattr(scene, "frame_current", 0), state_key)
        cached_mesh_data = _scene_mesh_collider_cache.get(scene_cache_key)
        use_cached_mesh = (cached_mesh_data is not None) and (not force) and (not has_active_anim)
        if use_cached_mesh:
            all_mesh_triangles, all_mesh_attributes, has_cluster_culling, max_sweep_margin = cached_mesh_data
        else:
            all_mesh_triangles = []
            all_mesh_attributes = []
            has_cluster_culling = False
            max_sweep_margin = 0.05
        sdf_sources = []
        sdf_assigned = False

        for obj, col_settings in collider_objs:
            if col_settings.collider_type in ('SPHERE', 'PLANE', 'CAPSULE'):
                pdata = _extract_primitive_collider_data(obj, col_settings)
                if pdata is not None:
                    if pdata["collider_type"] == 0:
                        sim.add_sphere_collider(
                            pdata["point_a"],
                            pdata["radius"],
                            pdata["friction"],
                            pdata["restitution"],
                        )
                    elif pdata["collider_type"] == 2:
                        sim.add_plane_collider(
                            pdata["point_a"],
                            pdata["point_b"],
                            pdata["friction"],
                            pdata["restitution"],
                        )
                    elif pdata["collider_type"] == 1:
                        sim.add_capsule_collider(
                            pdata["point_a"],
                            pdata["point_b"],
                            pdata["radius"],
                            pdata["friction"],
                            pdata["restitution"],
                        )
            elif col_settings.collider_type == 'MESH' and obj.type == 'MESH':
                if use_cached_mesh:
                    continue
                cur_friction = float(col_settings.friction)
                cur_thickness = float(col_settings.thickness)
                cur_restitution = float(getattr(col_settings, "restitution", 0.0))
                is_single = bool(getattr(col_settings, "single_sided", True))
                is_recovery = bool(getattr(col_settings, "enable_single_sided_recovery", True))
                cur_flags = 0.0
                if is_single:
                    cur_flags += 1.0
                    if not is_recovery:
                        cur_flags += 2.0

                if getattr(col_settings, "enable_cluster_culling", False):
                    has_cluster_culling = True
                sweep_m = float(getattr(col_settings, "sweep_margin_offset", 0.05))
                if sweep_m > max_sweep_margin:
                    max_sweep_margin = sweep_m

                mesh, eval_obj, disabled_mods = get_collider_eval_mesh(obj, depsgraph)
                try:
                    if mesh:
                        mesh.calc_loop_triangles()
                        n_verts = len(mesh.vertices)
                        n_tris = len(mesh.loop_triangles)

                        if n_verts > 0 and n_tris > 0:
                            raw_coords = np.empty(n_verts * 3, dtype=np.float32)
                            mesh.vertices.foreach_get("co", raw_coords)
                            v_local = raw_coords.reshape((n_verts, 3))

                            target_obj = eval_obj if eval_obj else obj
                            mat_np = np.array(target_obj.matrix_world, dtype=np.float32)
                            ones = np.ones((n_verts, 1), dtype=np.float32)
                            v_homo = np.hstack([v_local, ones])
                            v_world = (v_homo @ mat_np.T)[:, :3]

                            tri_indices = np.empty(n_tris * 3, dtype=np.int32)
                            mesh.loop_triangles.foreach_get("vertices", tri_indices)
                            tri_indices_2d = tri_indices.reshape((n_tris, 3))
                            if bool(getattr(col_settings, "close_open_boundaries", True)):
                                v_world, tri_indices_2d, _ = close_open_boundary_loops_numpy(v_world, tri_indices_2d)
                            all_mesh_triangles.append(v_world[tri_indices_2d])

                            attr_row = np.array([cur_friction, cur_thickness, cur_restitution, cur_flags], dtype=np.float32)
                            attr_block = np.tile(attr_row, (len(tri_indices_2d), 1))
                            all_mesh_attributes.append(attr_block)
                finally:
                    cleanup_collider_eval_mesh(eval_obj, disabled_mods)

            elif col_settings.collider_type == 'BONE_SDF':
                if sdf_assigned:
                    warn_key = (sim_id, obj.name, "BONE_SDF")
                    if warn_key not in _bone_sdf_multi_warned:
                        _bone_sdf_multi_warned.add(warn_key)
                        logger.warning(f"[Collider Sync] 1シミュレータにつきSDFコライダーは1件のみ有効です。'{obj.name}' (BONE_SDF) をスキップします。")
                    continue

                arm_mod = get_armature_modifier(obj)
                if not arm_mod or not getattr(arm_mod, "object", None):
                    logger.warning(f"[Collider Sync] '{obj.name}' にArmatureモディファイアがありません。BONE_SDFをスキップします。")
                    continue

                update_mode = getattr(col_settings, "sdf_update_mode", "STATIC")
                current_bone_sig = (
                    obj.name,
                    update_mode,
                    getattr(col_settings, "sdf_resolution", "64"),
                    round(float(getattr(col_settings, "sdf_margin", 0.2)), 4),
                    round(float(getattr(col_settings, "thickness", 0.005)), 5),
                    round(float(getattr(col_settings, "friction", 0.5)), 3),
                    round(float(getattr(col_settings, "restitution", 0.0)), 3),
                    round(float(getattr(col_settings, "weight_threshold", 0.02)), 4),
                    round(float(getattr(col_settings, "blend_k", 0.05)), 4),
                    bool(getattr(col_settings, "enable_joint_mesh", True)),
                    round(float(getattr(col_settings, "joint_weight_threshold", 0.85)), 2),
                    bool(getattr(col_settings, "close_open_boundaries", True)),
                )

                needs_rebake = (sim_id not in _bone_sdf_cache) or (_bone_sdf_signatures.get(sim_id) != current_bone_sig)

                if needs_rebake:
                    bake_res = get_or_bake_bone_sdf_for_object(obj, col_settings)
                    if bake_res and bake_res.depth > 0:
                        if _last_sdf_bake_info.get("bone", {}).get("cached", False):
                            sdf_sources.append("disk")
                        else:
                            sdf_sources.append("baked")
                        if update_mode == 'DYNAMIC_GPU':
                            dyn_data = extract_dynamic_sdf_setup_data(obj, arm_mod.object, bake_res)
                            update_interval = int(getattr(col_settings, "sdf_dynamic_update_interval", 1))
                            sim.setup_dynamic_bone_sdf(
                                bake_res.width,
                                bake_res.height,
                                bake_res.depth,
                                bake_res.res,
                                bake_res.bone_infos,
                                dyn_data["rest_verts"],
                                dyn_data["bone_indices"],
                                dyn_data["bone_weights"],
                                dyn_data["tri_sources"],
                                dyn_data["tri_weights"],
                                dyn_data["bone_bind_inv_matrices"],
                                update_interval,
                            )
                            _bone_sdf_cache[sim_id] = (
                                arm_mod.object.name,
                                bake_res,
                                'DYNAMIC_GPU',
                                dyn_data.get("bone_dependency_map", []),
                                None,
                            )
                            _bone_sdf_signatures[sim_id] = current_bone_sig
                            sdf_assigned = True
                            logger.info(f"[Collider Sync] フルGPU動的SDFコライダーを初期化/更新しました (interval={update_interval})")
                        else:
                            sim.set_bone_sdf_colliders(
                                bake_res.width,
                                bake_res.height,
                                bake_res.depth,
                                bake_res.texture_bytes,
                                bake_res.bone_infos,
                            )
                            _bone_sdf_cache[sim_id] = (arm_mod.object.name, bake_res, 'STATIC')
                            _bone_sdf_signatures[sim_id] = current_bone_sig
                            sdf_assigned = True
                            logger.info(f"[Collider Sync] ボーンSDFコライダーを設定/更新しました: {obj.name}")
                    else:
                        bake_res = None
                        _bone_sdf_cache.pop(sim_id, None)
                        _bone_sdf_signatures.pop(sim_id, None)
                        sdf_sources.append("failed")
                else:
                    cache_entry = _bone_sdf_cache[sim_id]
                    bake_res = cache_entry[1]
                    sdf_sources.append("memory")
                    sdf_assigned = True

                # DYNAMIC_GPU の場合はGPU側でメッシュ変形に追従するため、関節メッシュハイブリッドの重いCPU to_mesh()評価はスキップ
                if update_mode == 'DYNAMIC_GPU':
                    continue
                if not use_cached_mesh and bake_res is not None:
                    tri_coords, attr_block, _ = _extract_active_joint_mesh_triangles(
                        obj,
                        col_settings,
                        arm_mod=arm_mod,
                        bake_res=bake_res,
                        depsgraph=depsgraph,
                    )
                    if tri_coords is not None:
                        all_mesh_triangles.append(tri_coords)
                        all_mesh_attributes.append(attr_block)

            elif col_settings.collider_type == 'MESH_SDF' and obj.type == 'MESH':
                if sdf_assigned:
                    warn_key = (sim_id, obj.name, "MESH_SDF")
                    if warn_key not in _bone_sdf_multi_warned:
                        _bone_sdf_multi_warned.add(warn_key)
                        logger.warning(f"[Collider Sync] 1シミュレータにつきSDFコライダーは1件のみ有効です。'{obj.name}' (MESH_SDF) をスキップします。")
                    continue

                current_mesh_sig = (
                    obj.name,
                    round(float(getattr(col_settings, "mesh_sdf_voxel_size", 0.004)), 4),
                    round(float(getattr(col_settings, "mesh_sdf_margin", 0.02)), 4),
                    round(float(getattr(col_settings, "thickness", 0.005)), 5),
                    round(float(getattr(col_settings, "friction", 0.5)), 3),
                    round(float(getattr(col_settings, "restitution", 0.0)), 3),
                    int(getattr(col_settings, "mesh_sdf_max_vram_mb", DEFAULT_MESH_SDF_MAX_VRAM_MB)),
                    bool(getattr(col_settings, "mesh_sdf_auto_scale", True)),
                    bool(getattr(col_settings, "close_open_boundaries", True)),
                )
                needs_rebake = (sim_id not in _bone_sdf_cache) or (_bone_sdf_signatures.get(sim_id) != current_mesh_sig)
                if needs_rebake:
                    bake_res = get_or_bake_mesh_sdf_for_object(obj, col_settings)
                    if bake_res and bake_res.depth > 0:
                        if _last_sdf_bake_info.get("mesh", {}).get("cached", False):
                            sdf_sources.append("disk")
                        else:
                            sdf_sources.append("baked")
                        sim.set_bone_sdf_colliders(
                            bake_res.width,
                            bake_res.height,
                            bake_res.depth,
                            bake_res.texture_bytes,
                            bake_res.bone_infos,
                        )
                        _bone_sdf_cache[sim_id] = (obj.name, bake_res, 'MESH_SDF')
                        _bone_sdf_signatures[sim_id] = current_mesh_sig
                        sdf_assigned = True
                        logger.info(f"[Collider Sync] 単一メッシュ直方体SDFコライダーを設定/更新しました: {obj.name} ({bake_res.width}x{bake_res.height}x{bake_res.depth})")
                    else:
                        _bone_sdf_cache.pop(sim_id, None)
                        _bone_sdf_signatures.pop(sim_id, None)
                        sdf_sources.append("failed")
                else:
                    sdf_sources.append("memory")
                    sdf_assigned = True
                continue

        # SDF取得元の集約 (baked > failed > disk > memory > none の優先度)
        if "baked" in sdf_sources:
            sdf_source = "baked"
        elif "failed" in sdf_sources:
            sdf_source = "failed"
        elif "disk" in sdf_sources:
            sdf_source = "disk"
        elif "memory" in sdf_sources:
            sdf_source = "memory"
        else:
            sdf_source = "none"
        _last_sync_info[sim_id] = {"sdf_source": sdf_source}

        if not use_cached_mesh:
            while len(_scene_mesh_collider_cache) >= MAX_SCENE_MESH_CACHE_ENTRIES:
                _scene_mesh_collider_cache.pop(next(iter(_scene_mesh_collider_cache)))
            _scene_mesh_collider_cache[scene_cache_key] = (all_mesh_triangles, all_mesh_attributes, has_cluster_culling, max_sweep_margin)
        if all_mesh_triangles:
            tri_array = np.vstack(all_mesh_triangles) if len(all_mesh_triangles) > 1 else all_mesh_triangles[0]
            attr_array = np.vstack(all_mesh_attributes) if len(all_mesh_attributes) > 1 else all_mesh_attributes[0]
            sim.set_mesh_collider_triangles(
                tri_array,
                attributes=attr_array,
            )
            logger.debug(f"[Collider Sync] sim.set_mesh_collider_triangles 実行: {len(tri_array)} 面")
        else:
            logger.debug("[Collider Sync] all_mesh_triangles は空です (0面)")

        if hasattr(sim, "set_collider_options"):
            sim.set_collider_options(
                enable_cluster_culling=has_cluster_culling,
                enable_single_sided_recovery=True,
                sweep_margin=max_sweep_margin,
            )

    # SDFコライダーが0件になった、またはベイク失敗/アーマチュア喪失等で再割当されなかった場合は即時クリア
    if (
        not has_bone_sdf or (state_changed and not sdf_assigned)
    ) and (
        sim_id in _bone_sdf_cache
        or sim_id in _bone_sdf_signatures
        or (hasattr(sim, "bone_sdf_enabled") and sim.bone_sdf_enabled())
    ):
        if hasattr(sim, "clear_bone_sdf_colliders"):
            sim.clear_bone_sdf_colliders()
        _bone_sdf_cache.pop(sim_id, None)
        _bone_sdf_signatures.pop(sim_id, None)

    # コライダーおよびボーンSDFの前フレームからの移動量を追跡し、CFL適応サブステップへ通知する
    active_motion_keys = set()
    max_col_disp = 0.0
    for col_obj, _col_settings in collider_objs:
        mkey = f"obj:{col_obj.name}"
        active_motion_keys.add(mkey)
        eval_col = col_obj.evaluated_get(depsgraph) if depsgraph else col_obj
        col_loc = eval_col.matrix_world.translation
        disp = _measure_and_update_motion(
            sim_id,
            key=mkey,
            pos_arr=np.array([col_loc.x, col_loc.y, col_loc.z], dtype=np.float32),
        )
        if disp > max_col_disp:
            max_col_disp = disp

    # 毎フレームのボーン変換行列更新 (BONE_SDF / MESH_SDF)
    if sim_id in _bone_sdf_cache:
        cache_entry = _bone_sdf_cache[sim_id]
        target_obj = _resolve_scene_object(cache_entry[0], scene)
        bake_res = cache_entry[1]
        mode = cache_entry[2] if len(cache_entry) >= 3 else 'STATIC'

        if target_obj is None:
            _bone_sdf_cache.pop(sim_id, None)
            _bone_sdf_signatures.pop(sim_id, None)
            if hasattr(sim, "clear_bone_sdf_colliders"):
                sim.clear_bone_sdf_colliders()
        elif mode == 'MESH_SDF':
            # 単一メッシュSDF: オブジェクトのワールド行列を1つの変換行列として同期
            eval_obj = target_obj.evaluated_get(depsgraph) if depsgraph else target_obj
            mat_world = np.array(eval_obj.matrix_world, dtype=np.float32)
            w_arr_row = mat_world.reshape(1, 4, 4)
            try:
                inv_arr_row = np.linalg.inv(w_arr_row)
            except np.linalg.LinAlgError:
                inv_arr_row = np.eye(4, dtype=np.float32).reshape(1, 4, 4)

            w_arr_col = np.ascontiguousarray(np.transpose(w_arr_row, (0, 2, 1)), dtype=np.float32)
            inv_arr_col = np.ascontiguousarray(np.transpose(inv_arr_row, (0, 2, 1)), dtype=np.float32)
            sim.update_bone_transforms(w_arr_col, inv_arr_col)

            mkey = f"meshsdf:{target_obj.name}"
            active_motion_keys.add(mkey)
            disp = _measure_and_update_motion(sim_id, key=mkey, pos_arr=w_arr_row[:, :3, 3])
            if disp > max_col_disp:
                max_col_disp = disp

        elif target_obj and getattr(target_obj, "pose", None):
            eval_arm = target_obj.evaluated_get(depsgraph) if depsgraph else target_obj
            mat_arm_world = np.array(eval_arm.matrix_world, dtype=np.float32)
            world_mats = []
            for b_name in bake_res.bone_names:
                pbone = eval_arm.pose.bones.get(b_name)
                if pbone is not None:
                    p_mat = np.array(pbone.matrix, dtype=np.float32)
                    w_mat = mat_arm_world @ p_mat
                else:
                    w_mat = np.eye(4, dtype=np.float32)
                world_mats.append(w_mat)

            if world_mats:
                # [N, 4, 4] 配列として一括スタック
                w_arr_row = np.stack(world_mats)
                try:
                    # NumPy BLAS による一括バッチ逆行列計算 (個別ループより約10倍高速)
                    inv_arr_row = np.linalg.inv(w_arr_row)
                except np.linalg.LinAlgError:
                    inv_arr_row = np.tile(np.eye(4, dtype=np.float32), (len(world_mats), 1, 1))

                # WGSL mat4x4<f32> (Column-Major) に合わせて軸(1, 2)を一括転置
                w_arr_col = np.ascontiguousarray(np.transpose(w_arr_row, (0, 2, 1)), dtype=np.float32)
                inv_arr_col = np.ascontiguousarray(np.transpose(inv_arr_row, (0, 2, 1)), dtype=np.float32)

                dirty_bone_indices = None
                if len(cache_entry) >= 4 and cache_entry[2] == 'DYNAMIC_GPU':
                    dep_map = cache_entry[3]
                    prev_pose_mats = cache_entry[4] if len(cache_entry) >= 5 else None

                    # 各ボーンのポーズ行列（アーマチュアローカル空間）をスタック
                    # ※ワールド全体の平行移動・回転のみではローカルSDFは変化しないため、p_matの変化を検出
                    pose_mats_list = []
                    for b_name in bake_res.bone_names:
                        pbone = eval_arm.pose.bones.get(b_name)
                        if pbone is not None:
                            pose_mats_list.append(np.array(pbone.matrix, dtype=np.float32))
                        else:
                            pose_mats_list.append(np.eye(4, dtype=np.float32))
                    pose_mats_row = np.stack(pose_mats_list)

                    if prev_pose_mats is not None and prev_pose_mats.shape == pose_mats_row.shape:
                        diff = np.abs(pose_mats_row - prev_pose_mats)
                        bone_diff_max = np.max(diff, axis=(1, 2))
                        moved_mask = bone_diff_max > 1e-4
                        if not np.any(moved_mask):
                            # ポーズ変化なし -> Dirtyボーン 0本（SDFベイク・コピー完全スキップ: 0ms）
                            dirty_bone_indices = np.empty(0, dtype=np.uint32)
                        else:
                            moved_set = set(np.where(moved_mask)[0])
                            dirty_set = set()
                            for b_idx, deps in enumerate(dep_map):
                                for dep in deps:
                                    if dep in moved_set:
                                        dirty_set.add(b_idx)
                                        break
                            dirty_bone_indices = np.array(sorted(list(dirty_set)), dtype=np.uint32)
                    else:
                        # 初回フレーム: 全ボーン Dirty (None = 全ベイク)
                        dirty_bone_indices = None

                    # キャッシュを最新の pose_mats で更新
                    _bone_sdf_cache[sim_id] = (
                        cache_entry[0],
                        cache_entry[1],
                        cache_entry[2],
                        dep_map,
                        pose_mats_row,
                    )

                sim.update_bone_transforms(w_arr_col, inv_arr_col, dirty_bone_indices)

                mkey = f"bonesdf:{target_obj.name}"
                active_motion_keys.add(mkey)
                disp = _measure_and_update_motion(sim_id, key=mkey, pos_arr=w_arr_row[:, :3, 3])
                if disp > max_col_disp:
                    max_col_disp = disp

    # 無効化または削除されたコライダーの移動追跡履歴を掃除（再有効化時の誤爆防止）
    per_sim_motion = _collider_motion_locs_cache.get(sim_id)
    if per_sim_motion is not None:
        for stale_key in list(per_sim_motion.keys()):
            if stale_key not in active_motion_keys:
                del per_sim_motion[stale_key]

    if max_col_disp > 1e-5 and hasattr(sim, "note_external_displacement"):
        sim.note_external_displacement(float(max_col_disp))

