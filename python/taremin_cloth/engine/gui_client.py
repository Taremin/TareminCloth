"""
taremin_cloth GUI クライアントモジュール
Taremin Cloth GUI (taremin_cloth_gui[.exe]) とローカルTCPソケット経由で通信し、
シーン初期化、パラメータ同期、およびノンブロッキングな最新変形座標の取得を行う。
"""

import base64
import json
import socket
import struct
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


from ..utils import allow_positional
from ..utils.logger import logger
from ..utils.mesh_extract import extract_cloth_mesh_data

_global_client: Optional['ClothGuiClient'] = None


def get_gui_client() -> 'ClothGuiClient':
    """グローバルな ClothGuiClient インスタンスを取得する"""
    global _global_client
    if _global_client is None:
        _global_client = ClothGuiClient()
    return _global_client


def extract_scene_colliders(*, scene=None, depsgraph=None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    シーン内の全コライダー（アナリティックコライダー、メッシュコライダー、および BONE_SDF の関節メッシュ）を抽出する。
    collider.extract_all_scene_colliders を直接利用して Blender In-process との 100% のパリティを保証する。
    """
    from .collider import extract_all_scene_colliders
    try:
        import bpy
        if depsgraph is None:
            try:
                depsgraph = bpy.context.evaluated_depsgraph_get()
            except Exception:
                depsgraph = None
    except Exception:
        pass

    col_data = extract_all_scene_colliders(scene=scene, depsgraph=depsgraph)
    return col_data["analytic_colliders"], col_data["mesh_triangles_data"]


def extract_bone_sdf_data(scene=None) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[List[float]], List[List[float]]]:
    """
    シーン内のBONE_SDFまたはMESH_SDFコライダーを検出し、
    (bone_sdf_dict, joint_mesh_triangles, voxels_list, lines_list) を返す。
    """
    try:
        import bpy
    except ImportError:
        return None, [], [], []

    if scene is None:
        try:
            scene = bpy.context.scene
        except Exception:
            return None, [], [], []

    from .collider import (
        get_armature_modifier,
        get_or_bake_bone_sdf_for_object,
        get_or_bake_mesh_sdf_for_object,
    )
    from ..mesh_renderer import extract_sdf_surface_voxels, transform_sdf_voxels_to_world

    bone_sdf_dict = None
    joint_mesh_triangles = []
    voxels_list = []
    extra_lines = []

    for obj in getattr(scene, "objects", []):
        col_settings = getattr(obj, "taremin_cloth_collider", None)
        if not col_settings or not getattr(col_settings, "is_collider", False) or not getattr(col_settings, "enabled", True):
            continue

        if col_settings.collider_type == 'BONE_SDF':
            arm_mod = get_armature_modifier(obj)
            if not arm_mod or not arm_mod.object:
                continue
            arm_obj = arm_mod.object

            bake_res = get_or_bake_bone_sdf_for_object(obj, col_settings)
            if bake_res and bake_res.depth > 0:
                tex_b64 = base64.b64encode(bake_res.texture_bytes).decode('ascii')
                bone_infos_list = [[float(x) for x in info] for info in bake_res.bone_infos]
                bone_sdf_dict = {
                    "width": int(bake_res.width),
                    "height": int(bake_res.height),
                    "depth": int(bake_res.depth),
                    "texture_base64": tex_b64,
                    "bone_infos": bone_infos_list,
                }

                # ボーンワールド行列の収集 (collider.py と完全一致させる)
                bone_world_mats = {}
                bone_transforms = []
                mat_arm_world = np.array(arm_obj.matrix_world, dtype=np.float32)
                for bname in bake_res.bone_names:
                    pbone = arm_obj.pose.bones.get(bname) if arm_obj.pose else None
                    if pbone:
                        w_mat = mat_arm_world @ np.array(pbone.matrix, dtype=np.float32)
                    else:
                        w_mat = mat_arm_world
                    bone_world_mats[bname] = w_mat
                    bone_transforms.append(w_mat.T.tolist())

                bone_sdf_dict["bone_transforms"] = bone_transforms

                # 1. SDF表面ボクセルの抽出
                try:
                    bone_voxels = extract_sdf_surface_voxels(bake_res, stride=2, adaptive=True)
                    world_vox = transform_sdf_voxels_to_world(bone_voxels, bone_world_mats)
                    if world_vox is not None and len(world_vox) > 0:
                        w_copy = world_vox.copy()
                        if np.max(w_copy[:, 4:7]) > 1.0:
                            w_copy[:, 4:7] /= 255.0
                        voxels_list.extend(w_copy.tolist())
                except Exception as e:
                    logger.warning(f"[GuiClient] Failed to extract SDF voxels: {e}")

                # 2. SDF BBOX枠線（12エッジ）の抽出
                try:
                    for b_idx, bname in enumerate(bake_res.bone_names):
                        info = bake_res.bone_infos[b_idx]
                        min_pt = np.array(info[0:3], dtype=np.float32)
                        max_pt = np.array(info[4:7], dtype=np.float32)
                        b_mat = bone_world_mats.get(bname, np.eye(4, dtype=np.float32))

                        corners_local = np.array([
                            [min_pt[0], min_pt[1], min_pt[2]],
                            [max_pt[0], min_pt[1], min_pt[2]],
                            [max_pt[0], max_pt[1], min_pt[2]],
                            [min_pt[0], max_pt[1], min_pt[2]],
                            [min_pt[0], min_pt[1], max_pt[2]],
                            [max_pt[0], min_pt[1], max_pt[2]],
                            [max_pt[0], max_pt[1], max_pt[2]],
                            [min_pt[0], max_pt[1], max_pt[2]],
                        ], dtype=np.float32)
                        corners_homo = np.hstack([corners_local, np.ones((8, 1), dtype=np.float32)])
                        corners_world = (corners_homo @ b_mat.T)[:, :3]

                        edges = [
                            (0, 1), (1, 2), (2, 3), (3, 0),
                            (4, 5), (5, 6), (6, 7), (7, 4),
                            (0, 4), (1, 5), (2, 6), (3, 7)
                        ]
                        col = [0.2, 0.8, 1.0] # シアン
                        for e0, e1 in edges:
                            p0 = corners_world[e0].tolist()
                            p1 = corners_world[e1].tolist()
                            extra_lines.append(p0 + p1 + col)
                except Exception as e:
                    logger.warning(f"[GuiClient] Failed to generate BBOX lines: {e}")

                break

        elif col_settings.collider_type == 'MESH_SDF':
            bake_res = get_or_bake_mesh_sdf_for_object(obj, col_settings)
            if bake_res and bake_res.depth > 0:
                tex_b64 = base64.b64encode(bake_res.texture_bytes).decode('ascii')
                bone_infos_list = [[float(x) for x in info] for info in bake_res.bone_infos]
                w_mat = np.array(obj.matrix_world, dtype=np.float32)
                bone_sdf_dict = {
                    "width": int(bake_res.width),
                    "height": int(bake_res.height),
                    "depth": int(bake_res.depth),
                    "texture_base64": tex_b64,
                    "bone_infos": bone_infos_list,
                    "bone_transforms": [w_mat.T.tolist()],
                }
                break

    return bone_sdf_dict, joint_mesh_triangles, voxels_list, extra_lines


def extract_self_collision_data(settings) -> Optional[Dict[str, Any]]:
    """自己衝突オプションを抽出する (engine.simconfig.collect_sim_config が正本)"""
    if not settings:
        return None

    from .simconfig import collect_sim_config
    cfg = collect_sim_config(settings)
    return {
        "enabled": bool(cfg["enable_self_collision"]),
        "self_collision_algorithm": int(cfg.get("self_collision_algorithm", 0)),
        "coupled_mode": int(cfg["coupled_mode"]),
        "coupled_collider": bool(cfg.get("coupled_collider", False)),
        "post_relaxation_iters": int(cfg["post_relaxation_iters"]),
        "relief_factor": float(cfg["relief_factor"]),
        "max_displacement_ratio": float(cfg["max_displacement_ratio"]),
        "max_iterations": int(cfg["self_collision_max_iterations"]),
        "exclude_neighbors": bool(cfg["exclude_neighbors"]),
        "enable_normal_untangling": bool(cfg["enable_normal_untangling"]),
        "substep_interval": int(cfg["substep_interval"]),
        "ee_substep_interval": int(cfg.get("ee_substep_interval", 1)),
        "enable_edge_collision": bool(cfg["enable_edge_collision"]),
        "edge_margin_scale": float(cfg["edge_margin_scale"]),
        "edge_margin_offset": float(cfg["edge_margin_offset"]),
        "enable_pair_cache": bool(cfg["enable_pair_cache"]),
        "pair_cache_margin_mode": int(cfg["pair_margin_mode"]),
        "pair_cache_safety_margin": float(cfg["pair_safety_margin"]),
        "pair_cache_horizon_scale": float(cfg["pair_horizon_scale"]),
        "pair_cache_max_horizon": float(cfg["pair_max_horizon"]),
        "pair_cache_max_pairs": int(cfg["pair_max_pairs"]),
        "enable_pair_cache_final_fallback": bool(cfg["enable_pair_final_fallback"]),
    }


def extract_elastic_bands_data(
    obj,
    *,
    mesh_edge_to_sim_edge: Optional[Dict[int, int]] = None,
) -> Optional[Dict[str, Any]]:
    """伸縮グループ設定を抽出する"""
    settings = getattr(obj, "taremin_cloth", None)
    if not settings or not getattr(settings, "elastic_groups", None):
        return None

    edge_scale_map = {}
    for g in settings.elastic_groups:
        if not getattr(g, "enabled", True):
            continue
        edges = g.get_edge_indices()
        scale = float(g.scale)
        for raw_e_idx in edges:
            e_idx = int(raw_e_idx)
            if mesh_edge_to_sim_edge is not None:
                sim_e_idx = mesh_edge_to_sim_edge.get(e_idx)
                if sim_e_idx is None:
                    continue
            else:
                sim_e_idx = e_idx
            edge_scale_map[sim_e_idx] = scale

    if not edge_scale_map:
        return None

    indices = list(edge_scale_map.keys())
    scales = [edge_scale_map[idx] for idx in indices]
    return {
        "edge_indices": indices,
        "scales": scales,
    }



def _json_numpy_default(obj):
    """NumPyの型をPython標準型に変換してJSONシリアライズを可能にする"""
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class ClothGuiClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 9055, *, timeout_scale: float = 1.0):
        self.host = host
        self.port = port
        self._timeout_scale = max(1.0, float(timeout_scale))
        self.sock: Optional[socket.socket] = None
        self._is_connected = False
        self._last_frame_seq = 0
        self._last_physics_fps = 0.0
        self._last_render_fps = 0.0
        self._last_step_ms = 0.0
        self._last_sent_params = None
        self._recv_buf = bytearray()
        self._mesh_edge_to_sim_edge: Dict[str, Dict[int, int]] = {}

    @property
    def render_fps(self) -> float:
        return self._last_render_fps

    @property
    def physics_fps(self) -> float:
        return self._last_physics_fps

    @property
    def is_connected(self) -> bool:
        return self._is_connected and self.sock is not None

    def connect(self, timeout: float = 3.0) -> bool:
        """GUIサーバーにTCPソケット接続する"""
        if self.is_connected:
            return True

        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(float(timeout) * self._timeout_scale)
            sock.connect((self.host, self.port))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setblocking(False)
            self.sock = sock
            self._is_connected = True
            self._recv_buf.clear()
            logger.info(f"[GuiClient] Connected to Taremin Cloth GUI at {self.host}:{self.port}")
            return True
        except Exception as e:
            logger.warning(f"[GuiClient] Failed to connect to {self.host}:{self.port}: {e}")
            self.disconnect()
            return False

    def disconnect(self):
        """ソケットを切断する"""
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
        self.sock = None
        self._is_connected = False
        self._last_sent_params = None
        self._recv_buf.clear()
        logger.info("[GuiClient] Disconnected")

    def _send_packet(self, data_dict: Dict[str, Any], *, timeout: float = 15.0) -> bool:
        """4バイト長さプレフィックス付きJSONパケットを送信する（非ブロッキング部分送信・リトライ対応）"""
        if not self.is_connected or not self.sock:
            return False

        try:
            payload = json.dumps(data_dict, default=_json_numpy_default).encode("utf-8")
            header = struct.pack(">I", len(payload))
            packet = header + payload
            view = memoryview(packet)
            total = len(packet)
            sent = 0
            eff_timeout = float(timeout) * self._timeout_scale
            deadline = time.perf_counter() + eff_timeout

            while sent < total:
                try:
                    n = self.sock.send(view[sent:])
                    if n == 0:
                        raise ConnectionResetError("Socket closed during send")
                    sent += n
                except (BlockingIOError, InterruptedError):
                    if time.perf_counter() > deadline:
                        logger.error(f"[GuiClient] Send timeout after {eff_timeout}s ({sent}/{total} bytes)")
                        self.disconnect()
                        return False
                    time.sleep(0.001)
            return True
        except Exception as e:
            logger.error(f"[GuiClient] Send error: {e}")
            self.disconnect()
            return False

    def _recv_packet(self, timeout: float = 0.5) -> Optional[Dict[str, Any]]:
        """パケットを1つ受信する（ノンブロッキング対応・タイムアウト時の読みかけデータ保持）"""
        if not self.is_connected or not self.sock:
            return None

        max_packet_bytes = 128 * 1024 * 1024
        deadline = time.perf_counter() + float(timeout)

        def _fill_until(target_len: int) -> bool:
            while len(self._recv_buf) < target_len:
                try:
                    need = max(4096, min(target_len - len(self._recv_buf), 65536))
                    chunk = self.sock.recv(need)
                    if not chunk:
                        self.disconnect()
                        return False
                    self._recv_buf.extend(chunk)
                except (BlockingIOError, InterruptedError):
                    if time.perf_counter() > deadline:
                        return False
                    time.sleep(0.001)
                except Exception as e:
                    logger.error(f"[GuiClient] Recv error: {e}")
                    self.disconnect()
                    return False
            return True

        if not _fill_until(4):
            return None

        length = struct.unpack_from(">I", self._recv_buf, 0)[0]
        if length > max_packet_bytes:
            logger.error(f"[GuiClient] Rejecting oversized IPC packet: {length} bytes")
            self.disconnect()
            return None

        if not _fill_until(4 + length):
            return None

        payload_bytes = bytes(self._recv_buf[4:4 + length])
        del self._recv_buf[:4 + length]

        try:
            return json.loads(payload_bytes.decode("utf-8"))
        except Exception as e:
            logger.error(f"[GuiClient] JSON parse error: {e}")
            return None

    def send_init_scene(self, obj, *, scene=None) -> bool:
        """Blenderオブジェクトからメッシュデータ、全物理パラメータ、全コライダー、SDFを抽出してGUIサーバーに初期化送信する"""
        try:
            import bpy
            if scene is None:
                scene = bpy.context.scene
        except Exception:
            scene = None

        settings = getattr(obj, "taremin_cloth", None)
        cloth_data = extract_cloth_mesh_data(obj, settings=settings)
        positions = cloth_data.positions.tolist()
        faces = cloth_data.faces.tolist() if cloth_data.faces is not None else []
        normal_edges = cloth_data.normal_edges.tolist()
        sewing_springs = cloth_data.sewing_edges.tolist() if cloth_data.sewing_edges is not None else None
        inv_masses = cloth_data.inv_masses.tolist()

        # 全物理パラメータ収集 (単一経路: engine.simconfig)
        from .simconfig import collect_sim_config
        cfg = collect_sim_config(settings, scene=scene) if settings else {}

        # 重力ベクトル & 重力倍率 (コレクタ算出値を使用)
        gravity = [float(v) for v in cfg.get("gravity", [0.0, 0.0, -9.81])]
        scale = float(cfg.get("gravity_scale", 1.0))

        # コライダー抽出
        colliders, mesh_triangles = extract_scene_colliders(scene=scene)

        # ボーンSDF & デバッグ可視化データ抽出
        bone_sdf_dict, joint_tris, voxels, extra_lines = extract_bone_sdf_data(scene)
        if joint_tris:
            mesh_triangles.extend(joint_tris)

        # 自己衝突オプション
        self_col = extract_self_collision_data(settings)

        # 伸縮グループ
        edge_map = dict(cloth_data.mesh_edge_to_sim_edge or {})
        self._mesh_edge_to_sim_edge[obj.name] = edge_map
        elastic_bands = extract_elastic_bands_data(
            obj,
            mesh_edge_to_sim_edge=edge_map,
        )

        data = {
            "type": "InitScene",
            "data": {
                "object_name": obj.name,
                "positions": positions,
                "faces": faces,
                "edges": normal_edges,
                "sewing_springs": sewing_springs,
                "inv_masses": inv_masses,
                "layer_ids": cloth_data.layer_ids.tolist() if cloth_data.layer_ids is not None else None,
                "layer_id": int(getattr(settings, "layer_id", 0)) if settings else 0,
                "thickness": float(getattr(settings, "thickness", 0.005)) if settings else 0.005,
                "areal_density": float(cfg.get("areal_density", 0.15)),
                "enable_coarse_constraints": bool(getattr(settings, "enable_coarse_constraints", False)) if settings else False,
                "stiffness": float(cfg.get("tension_stiffness", 100.0)),
                "compression_stiffness": float(cfg.get("compression_stiffness", 100.0)),
                "shear_stiffness": float(cfg.get("shear_stiffness", 50.0)),
                "bending_stiffness": float(cfg.get("bending_stiffness", 1.0)),
                "air_damping": float(cfg.get("damping", 0.01)),
                "tension_damping": float(cfg.get("tension_damping", 0.0)),
                "compression_damping": float(cfg.get("compression_damping", 0.0)),
                "shear_damping": float(cfg.get("shear_damping", 0.0)),
                "bending_damping": float(cfg.get("bending_damping", 0.0)),
                "gravity": gravity,
                "gravity_scale": scale,
                "sewing_shrink_speed": float(cfg.get("sewing_shrink_speed", 0.5)),
                "sewing_stiffness": float(cfg.get("sewing_stiffness", 10000.0)),
                "enable_sewing_lock": bool(cfg.get("enable_sewing_lock", True)),
                "sewing_lock_distance": float(cfg.get("sewing_lock_distance", 0.02)),
                "sewing_priority_enabled": bool(cfg.get("sewing_priority_enabled", False)),
                "sewing_priority_threshold": float(cfg.get("sewing_priority_threshold", 0.9)),
                "sewing_priority_merge_dist": float(cfg.get("sewing_priority_merge_dist", 0.005)),
                "sewing_priority_ramp_frames": int(cfg.get("sewing_priority_ramp_frames", 3)),
                "sewing_priority_max_frames": int(cfg.get("sewing_priority_max_frames", 600)),
                "workgroup_size": int(cfg.get("workgroup_size", 32)),
                "solver_mode": int(cfg.get("solver_mode", 0)),
                "solver_iterations": int(cfg.get("solver_iterations", 10)),
                "substeps": int(getattr(settings, "substeps", 20)) if settings else 20,
                "enable_adaptive_substep": bool(cfg.get("enable_adaptive_substep", False)),
                "min_substeps": int(cfg.get("min_substeps", 1)),
                "max_substeps": int(cfg.get("max_substeps", 40)),
                "auto_coupled_on_low_substeps": bool(cfg.get("auto_coupled_on_low_substeps", True)),
                "auto_compensate_iterations": bool(cfg.get("auto_compensate_iterations", True)),
                "enable_strain_adaptive": bool(cfg.get("enable_strain_adaptive", True)),
                "strain_tolerance": float(cfg.get("strain_tolerance", 0.008)),
                "fps": float(scene.render.fps) if scene and hasattr(scene, "render") else 60.0,
                "self_collision": self_col,
                "bone_sdf": bone_sdf_dict,
                "colliders": colliders,
                "mesh_triangles": mesh_triangles,
                "elastic_bands": elastic_bands,
                "voxels": voxels,
                "extra_lines": extra_lines,
            }
        }

        if not self._send_packet(data):
            return False

        resp = self._recv_packet(timeout=30.0 * self._timeout_scale)
        return resp is not None and resp.get("type") == "Ack"

    def send_update_colliders(self, scene=None) -> bool:
        """シーン内のコライダー位置・姿勢の最新状態をGUIサーバーに更新送信する"""
        colliders, mesh_triangles = extract_scene_colliders(scene=scene)
        return self.send_command("UpdateColliders", {
            "colliders": colliders,
            "mesh_triangles": mesh_triangles,
        })

    def send_update_bone_transforms(self, transforms_or_scene=None) -> bool:
        """ボーン変換行列を送信する（直接リストまたはBlender scene）"""
        if transforms_or_scene is not None and isinstance(transforms_or_scene, (list, tuple)):
            return self.send_command("UpdateBoneTransforms", {"transforms": list(transforms_or_scene)})

        try:
            import bpy
            from .collider import get_armature_modifier, get_or_bake_bone_sdf_for_object
            scene = transforms_or_scene if transforms_or_scene is not None else bpy.context.scene
        except Exception:
            return False

        transforms = []
        for obj in getattr(scene, "objects", []):
            col_settings = getattr(obj, "taremin_cloth_collider", None)
            if not col_settings or not getattr(col_settings, "is_collider", False):
                continue

            if col_settings.collider_type == 'BONE_SDF':
                arm_mod = get_armature_modifier(obj)
                if not arm_mod or not arm_mod.object:
                    continue
                arm_obj = arm_mod.object
                bake_res = get_or_bake_bone_sdf_for_object(obj, col_settings)
                if bake_res and arm_obj.pose:
                    mat_arm_world = np.array(arm_obj.matrix_world, dtype=np.float32)
                    for bname in bake_res.bone_names:
                        pbone = arm_obj.pose.bones.get(bname)
                        if pbone is not None:
                            w_mat = mat_arm_world @ np.array(pbone.matrix, dtype=np.float32)
                        else:
                            w_mat = mat_arm_world
                        transforms.append(w_mat.T.tolist())
                    break

            elif col_settings.collider_type == 'MESH_SDF':
                w_mat = np.array(obj.matrix_world, dtype=np.float32)
                transforms.append(w_mat.T.tolist())
                break

        if not transforms:
            return True
        return self.send_command("UpdateBoneTransforms", {"transforms": transforms})

    @allow_positional
    def send_update_elastic_scales(self, edge_indices_or_obj, scales=None) -> bool:
        """伸縮グループの最新スケールを送信する（直接リストまたはBlender obj）"""
        if scales is not None:
            return self.send_command("UpdateElasticScales", {
                "edge_indices": list(edge_indices_or_obj),
                "scales": list(scales),
            })

        obj_name = getattr(edge_indices_or_obj, "name", "")
        edge_map = self._mesh_edge_to_sim_edge.get(obj_name) if obj_name else None
        if edge_map is None and obj_name:
            from .cache import get_mesh_edge_to_sim_edge_map
            edge_map = get_mesh_edge_to_sim_edge_map(obj_name)
        eb = extract_elastic_bands_data(
            edge_indices_or_obj,
            mesh_edge_to_sim_edge=edge_map,
        )
        if not eb:
            return True
        return self.send_command("UpdateElasticScales", eb)

    @allow_positional
    def send_update_pins(self, indices_or_obj, positions=None, weights=None, *, scene=None) -> bool:
        """アタッチメントピンの最新位置を送信する（直接リストまたはBlender obj）"""
        if positions is not None and weights is not None:
            return self.send_command("UpdatePins", {
                "vertex_indices": list(indices_or_obj),
                "positions": list(positions),
                "weights": list(weights),
            })

        from .params import compute_attachment_pin_targets
        res = compute_attachment_pin_targets(indices_or_obj)
        if res is None:
            return True
        v_indices, pos_list, weight_list, _ = res
        return self.send_command("UpdatePins", {
            "vertex_indices": v_indices,
            "positions": pos_list,
            "weights": weight_list,
        })

    def send_params(self, **kwargs) -> bool:
        """物理パラメータの動的更新コマンドを送信する"""
        params = {}
        for k, v in kwargs.items():
            if v is not None:
                if isinstance(v, (list, tuple)):
                    params[k] = list(v)
                elif isinstance(v, bool):
                    params[k] = bool(v)
                elif isinstance(v, int):
                    params[k] = int(v)
                elif isinstance(v, float):
                    params[k] = float(v)
                else:
                    params[k] = v

        return self.send_command("SetParams", params)

    def send_update_params_from_settings(self, obj, *, scene=None) -> bool:
        """Blenderオブジェクトおよびシーンの現在の設定をGUIへ同期送信する (差分検知付き)"""
        settings = getattr(obj, "taremin_cloth", None)
        if not settings:
            return False

        from .simconfig import collect_sim_config
        cfg = collect_sim_config(settings, scene=scene)

        params = {
            "gravity": [float(v) for v in cfg["gravity"]],
            "gravity_scale": float(cfg["gravity_scale"]),
            "air_damping": float(cfg["damping"]),
            "tension_damping": float(cfg["tension_damping"]),
            "compression_damping": float(cfg["compression_damping"]),
            "shear_damping": float(cfg["shear_damping"]),
            "bending_damping": float(cfg["bending_damping"]),
            "stiffness": float(cfg["tension_stiffness"]),
            "compression_stiffness": float(cfg["compression_stiffness"]),
            "shear_stiffness": float(cfg["shear_stiffness"]),
            "bending_stiffness": float(cfg["bending_stiffness"]),
            "solver_iterations": int(cfg["solver_iterations"]),
            "substeps": int(getattr(settings, "substeps", 20)) if settings else 20,
            "target_fps": float(scene.render.fps) if scene and hasattr(scene, "render") else 60.0,
            "sewing_priority_enabled": bool(cfg["sewing_priority_enabled"]),
            "sewing_priority_threshold": float(cfg["sewing_priority_threshold"]),
            "sewing_priority_merge_dist": float(cfg["sewing_priority_merge_dist"]),
            "sewing_priority_ramp_frames": int(cfg["sewing_priority_ramp_frames"]),
            "sewing_priority_max_frames": int(cfg["sewing_priority_max_frames"]),
            "sewing_lock_distance": float(cfg["sewing_lock_distance"]),
            "enable_adaptive_substep": bool(cfg.get("enable_adaptive_substep", False)),
            "min_substeps": int(cfg.get("min_substeps", 1)),
            "max_substeps": int(cfg.get("max_substeps", 40)),
            # 自己衝突
            "enable_self_collision": bool(cfg.get("enable_self_collision", True)),
            "self_collision_algorithm": int(cfg.get("self_collision_algorithm", 0)),
            "coupled_mode": int(cfg.get("coupled_mode", 0)),
            "coupled_collider": bool(cfg.get("coupled_collider", False)),
            "post_relaxation_iters": int(cfg.get("post_relaxation_iters", 1)),
            "relief_factor": float(cfg.get("relief_factor", 0.2)),
            "max_displacement_ratio": float(cfg.get("max_displacement_ratio", 0.2)),
            "exclude_neighbors": bool(cfg.get("exclude_neighbors", True)),
            "enable_normal_untangling": bool(cfg.get("enable_normal_untangling", True)),
            "self_collision_max_iterations": int(cfg.get("self_collision_max_iterations", 128)),
            "substep_interval": int(cfg.get("substep_interval", 1)),
            "ee_substep_interval": int(cfg.get("ee_substep_interval", 1)),
            "enable_edge_collision": bool(cfg.get("enable_edge_collision", False)),
            "edge_margin_scale": float(cfg.get("edge_margin_scale", 1.0)),
            "edge_margin_offset": float(cfg.get("edge_margin_offset", 0.0)),
            "enable_pair_cache": bool(cfg.get("enable_pair_cache", False)),
            "pair_margin_mode": int(cfg.get("pair_margin_mode", 1)),
            "pair_safety_margin": float(cfg.get("pair_safety_margin", 0.005)),
            "pair_horizon_scale": float(cfg.get("pair_horizon_scale", 1.3)),
            "pair_max_horizon": float(cfg.get("pair_max_horizon", 0.02)),
            "pair_max_pairs": int(cfg.get("pair_max_pairs", 65536)),
            "enable_pair_final_fallback": bool(cfg.get("enable_pair_final_fallback", True)),
            # ソルバー & ひずみ適応 & その他
            "solver_mode": int(cfg.get("solver_mode", 0)),
            "workgroup_size": int(cfg.get("workgroup_size", 32)),
            "auto_coupled_on_low_substeps": bool(cfg.get("auto_coupled_on_low_substeps", True)),
            "auto_compensate_iterations": bool(cfg.get("auto_compensate_iterations", True)),
            "enable_strain_adaptive": bool(cfg.get("enable_strain_adaptive", True)),
            "strain_tolerance": float(cfg.get("strain_tolerance", 0.008)),
            "sewing_stiffness": float(cfg.get("sewing_stiffness", 10000.0)),
            "sewing_shrink_speed": float(cfg.get("sewing_shrink_speed", 1.0)),
            "enable_sewing_lock": bool(cfg.get("enable_sewing_lock", True)),
            "areal_density": float(cfg.get("areal_density", 0.15)),
        }

        # 差分検知: 前回送信したパラメータと完全一致している場合はスキップ
        if self._last_sent_params == params:
            return True

        if self.send_params(**params):
            self._last_sent_params = params
            return True
        return False



    def get_latest_coords(self, timeout: float = 0.5) -> Optional[Tuple[int, np.ndarray, float, float]]:
        """最新の変形座標を取得する (seq, flat_numpy_coords, fps, ms)"""
        if not self._send_packet({"type": "GetLatestCoords"}):
            return None

        eff_timeout = float(timeout) * self._timeout_scale
        start = time.perf_counter()
        resp = None
        while time.perf_counter() - start < eff_timeout:
            resp = self._recv_packet(timeout=min(0.5, eff_timeout))
            if resp and resp.get("type") == "Coords":
                break

        if not resp or resp.get("type") != "Coords":
            return None

        data = resp.get("data", {})
        seq = data.get("frame_seq", 0)
        fps = data.get("physics_fps", 0.0)
        ms = data.get("step_time_ms", 0.0)
        pos_list = data.get("positions", [])

        if not pos_list:
            return None

        self._last_frame_seq = seq
        self._last_physics_fps = fps
        self._last_render_fps = data.get("render_fps", 0.0)
        self._last_step_ms = ms

        arr = np.array(pos_list, dtype=np.float32).flatten()
        return seq, arr, fps, ms

    def get_status(self, timeout: float = 0.5) -> Optional[dict]:
        """軽量シミュレーションステータスを取得する (GPUリードバックなし)"""
        if not self._send_packet({"type": "GetStatus"}):
            return None

        eff_timeout = float(timeout) * self._timeout_scale
        start = time.perf_counter()
        resp = None
        while time.perf_counter() - start < eff_timeout:
            resp = self._recv_packet(timeout=min(0.5, eff_timeout))
            if resp and resp.get("type") == "Status":
                break

        if not resp or resp.get("type") != "Status":
            return None

        data = resp.get("data", {})
        self._last_frame_seq = data.get("current_frame", 0)
        self._last_physics_fps = data.get("physics_fps", 0.0)
        self._last_render_fps = data.get("render_fps", 0.0)
        self._last_step_ms = data.get("step_time_ms", 0.0)
        return data

    def apply_pose(self, *, timeout: float = 5.0) -> Optional[np.ndarray]:
        """確定ポーズの座標を取得する"""
        if not self._send_packet({"type": "ApplyPose"}):
            return None

        eff_timeout = float(timeout) * self._timeout_scale
        start = time.perf_counter()
        resp = None
        while time.perf_counter() - start < eff_timeout:
            resp = self._recv_packet(timeout=min(1.0, eff_timeout))
            if resp and resp.get("type") == "AppliedPose":
                break

        if not resp or resp.get("type") != "AppliedPose":
            return None

        data = resp.get("data", {})
        pos_list = data.get("positions", [])
        if not pos_list:
            return None

        return np.array(pos_list, dtype=np.float32).flatten()

    @allow_positional
    def send_command(self, cmd_type: str, data: Optional[Dict[str, Any]] = None, *, timeout: float = 1.0) -> bool:
        packet: Dict[str, Any] = {"type": cmd_type}
        if data is not None:
            packet["data"] = data
        if not self._send_packet(packet):
            return False
        resp = self._recv_packet(timeout=float(timeout) * self._timeout_scale)
        return resp is not None and resp.get("type") == "Ack"

    def play(self) -> bool:
        return self.send_command("Play")

    def pause(self) -> bool:
        return self.send_command("Pause")

    def reset(self) -> bool:
        return self.send_command("Reset")

    def step(self, *, dt: float = 1.0 / 60.0, substeps: int = 15, solver_iterations: int = 2, timeout: float = 5.0) -> bool:
        return self.send_command("Step", {"dt": dt, "substeps": substeps, "solver_iterations": solver_iterations}, timeout=timeout)
