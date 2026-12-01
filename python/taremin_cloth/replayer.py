"""
Blender非依存の完全再現リプレイヤー (ClothReplayer)
v4 デバッグログ (.jsonl.gz: Header + Asset + Frame) を読み込み、
Rust コア `ReplaySession` を通じて 100% 同一条件で再実行・解析を行います。
"""

import gzip
import json
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple
import numpy as np

try:
    import taremin_cloth_core
except ImportError:
    from . import taremin_cloth_core

try:
    from .utils import allow_positional
except ImportError:
    try:
        from taremin_cloth.utils import allow_positional
    except ImportError:
        def allow_positional(fn):
            return fn


EXPECTED_LOG_VERSION = 4


def read_header(log_path: str) -> Dict[str, Any]:
    """v4 ログファイル (.jsonl.gz) の1行目から Header レコードを読み取ります。"""
    with gzip.open(log_path, "rt", encoding="utf-8") as f:
        first_line = f.readline()
        if not first_line:
            raise ValueError(f"ログファイルが空です: {log_path}")
        data = json.loads(first_line)
        if data.get("record_type") != "header":
            raise ValueError(
                f"未対応のログ形式です (v{EXPECTED_LOG_VERSION} Header のみ対応): "
                f"record_type={data.get('record_type')!r}"
            )
        ver = data.get("version")
        if ver != EXPECTED_LOG_VERSION:
            raise ValueError(
                f"未対応のログバージョンです: version={ver!r} "
                f"(version={EXPECTED_LOG_VERSION} のみ対応)"
            )
        return data


def read_assets(log_path: str) -> Dict[str, Dict[str, Any]]:
    """ログ内の全 Asset レコードを {asset_id: payload} 辞書として読み取ります。"""
    assets: Dict[str, Dict[str, Any]] = {}
    with gzip.open(log_path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                data = json.loads(s)
            except json.JSONDecodeError:
                break
            rtype = data.get("record_type")
            if rtype == "asset":
                aid = data.get("id")
                payload = data.get("payload")
                if isinstance(aid, str) and isinstance(payload, dict):
                    assets[aid] = payload
            elif rtype == "frame":
                # Header -> Asset -> Frame の順だが念のため走査してもよい。
                # 全行に Asset が後置されない前提で早期終了しない場合も十分軽量。
                continue
    return assets


def read_metadata(log_path: str) -> Dict[str, Any]:
    """v4 Header から解析・描画向けの統合メタデータ辞書を構築して返します。"""
    header = read_header(log_path)
    init_spec = header.get("init_spec") or {}
    init_cp = header.get("initial_checkpoint") or {}
    cfg = init_spec.get("initial_config") or init_cp.get("config") or {}
    positions = init_spec.get("positions") or []
    faces = init_spec.get("faces") or []
    orig_edges = init_spec.get("edges") or []
    mesh_edges = header.get("mesh_edges") or orig_edges
    sewing_springs = init_spec.get("sewing_springs") or []

    return {
        "version": header.get("version", EXPECTED_LOG_VERSION),
        "created_at": header.get("created_at", ""),
        "object_name": init_spec.get("object_name", "Cloth"),
        "num_vertices": len(positions),
        "num_edges": len(mesh_edges),
        "num_faces": len(faces),
        "positions": positions,
        "initial_positions": positions,
        "edges": mesh_edges,
        "original_edges": orig_edges,
        "initial_rest_lengths": header.get("initial_rest_lengths") or [],
        "faces": faces,
        "inv_masses": init_spec.get("inv_masses") or [],
        "sewing_springs": sewing_springs if sewing_springs else None,
        "layer_ids": init_spec.get("layer_ids") or [],
        "thicknesses": init_spec.get("thicknesses") or [],
        "thickness": float(init_spec.get("default_thickness", 0.005)),
        "enable_coarse_constraints": bool(init_spec.get("enable_coarse_constraints", False)),
        "config": cfg,
        "gravity": cfg.get("gravity", [0.0, 0.0, -9.81]),
        "damping": cfg.get("damping", 1.0),
        "enable_self_collision": cfg.get("enable_self_collision", True),
        "self_collision_relief_factor": cfg.get("relief_factor", 1.0),
        "sewing_shrink_speed": cfg.get("sewing_shrink_speed", 1.0),
        "init_spec": init_spec,
        "initial_checkpoint": init_cp,
    }


def iter_frames(log_path: str) -> Generator[Dict[str, Any], None, None]:
    """ログファイルを行単位でストリーミング走査し、各 Frame レコードを生成します。"""
    with gzip.open(log_path, "rt", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            try:
                data = json.loads(s)
            except json.JSONDecodeError:
                break
            if line_idx == 0:
                if data.get("record_type") != "header" or data.get("version") != EXPECTED_LOG_VERSION:
                    raise ValueError(
                        f"未対応のログ形式です (version={data.get('version')!r}): {log_path}"
                    )
                continue
            if data.get("record_type") == "frame":
                yield data


def get_frame(log_path: str, target_frame_idx: int) -> Optional[Dict[str, Any]]:
    """指定フレーム番号の Frame レコードを返します（未存在時は None）。"""
    for frame in iter_frames(log_path):
        if frame.get("frame_index") == target_frame_idx:
            return frame
    return None


def frame_has_positions(frame: Optional[Dict[str, Any]]) -> bool:
    """フレームがフルチェックポイント座標を持つか判定します。"""
    if not isinstance(frame, dict):
        return False
    cp = frame.get("checkpoint")
    if not isinstance(cp, dict):
        return False
    pos = cp.get("positions")
    return isinstance(pos, list) and len(pos) > 0


def frame_positions(frame: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    """Frame のチェックポイントから頂点座標 (N, 3) を返します。"""
    if not frame_has_positions(frame):
        return None
    return np.array(frame["checkpoint"]["positions"], dtype=np.float32).reshape((-1, 3))


def frame_velocities(frame: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    """Frame のチェックポイントから頂点速度 (N, 3) を返します。"""
    if not isinstance(frame, dict):
        return None
    cp = frame.get("checkpoint")
    if not isinstance(cp, dict):
        return None
    vels = cp.get("velocities")
    if isinstance(vels, list) and len(vels) > 0:
        return np.array(vels, dtype=np.float32).reshape((-1, 3))
    return None


def frame_pins(frame: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Frame に含まれるピンリストを返します (チェックポイント優先、なければコマンド列参照)。"""
    if not isinstance(frame, dict):
        return []
    cp = frame.get("checkpoint")
    if isinstance(cp, dict) and isinstance(cp.get("pins"), list):
        return cp["pins"]
    for cmd in reversed(frame.get("commands") or []):
        if cmd.get("cmd") == "set_pins":
            return cmd.get("pins") or []
    return []


def frame_step_params(frame: Optional[Dict[str, Any]]) -> Tuple[float, int]:
    """Frame 内の時間発展コマンドから (dt, substeps) を抽出します。"""
    if isinstance(frame, dict):
        for cmd in reversed(frame.get("commands") or []):
            cname = cmd.get("cmd")
            if cname == "step":
                return float(cmd.get("dt", 1.0 / 60.0)), int(cmd.get("substeps", 10))
            if cname == "step_single_substep":
                return float(cmd.get("dt_sub", 1.0 / 60.0)), 1
            if cname == "instant_drape":
                subs = int(cmd.get("total_substeps", 40))
                return float(subs) * 0.001666667, subs
    return 1.0 / 60.0, 10


def frame_colliders_for_render(
    frame: Optional[Dict[str, Any]],
    *,
    assets: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """mesh_renderer.convert_colliders_to_mesh 互換のコライダー辞書リストを構築します。"""
    if not isinstance(frame, dict):
        return []
    cp = frame.get("checkpoint")
    if not isinstance(cp, dict):
        return []
    cols: List[Dict[str, Any]] = list(cp.get("primitive_colliders") or [])
    mesh_id = cp.get("mesh_collider_asset")
    if isinstance(mesh_id, str) and assets and mesh_id in assets:
        payload = assets[mesh_id]
        if payload.get("kind") == "mesh_collider":
            for grp in payload.get("groups") or []:
                cols.append({
                    "type": "mesh",
                    "triangles": grp.get("triangles") or [],
                    "friction": float(grp.get("friction", 0.3)),
                    "thickness": float(grp.get("thickness", 0.005)),
                    "restitution": float(grp.get("restitution", 0.0)),
                    "single_sided": bool(grp.get("single_sided", True)),
                    "flags": grp.get("flags"),
                })
    return cols


def count_full_frames(log_path: str) -> Tuple[int, int]:
    """(全保存数, フル数) を返します。"""
    total = 0
    full = 0
    for f in iter_frames(log_path):
        total += 1
        if frame_has_positions(f):
            full += 1
    return total, full


def nearest_full_frame(
    log_path: str,
    target_frame_idx: int,
    *,
    frames: Optional[Iterable[Dict[str, Any]]] = None,
) -> Optional[int]:
    """指定番号に最も近いフルチェックポイントフレーム番号を返します (過去方向優先、Rust ReplaySession と同仕様)。"""
    source = list(frames if frames is not None else iter_frames(log_path))
    best_past = None
    best_past_dist = None
    best_future = None
    best_future_dist = None
    for f in source:
        if not frame_has_positions(f):
            continue
        idx = int(f.get("frame_index", -1))
        if idx <= target_frame_idx:
            d = target_frame_idx - idx
            if best_past is None or d < best_past_dist:
                best_past = idx
                best_past_dist = d
        else:
            d = idx - target_frame_idx
            if best_future is None or d < best_future_dist:
                best_future = idx
                best_future_dist = d
    return best_past if best_past is not None else best_future


@allow_positional
def config_at_frame(
    log_path: str,
    metadata: Dict[str, Any],
    target_frame_idx: int,
    *,
    frames: Optional[Iterable[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """指定フレーム時点の有効な SimConfig 辞書を返します。"""
    base = metadata.get("config") or {}
    current: Dict[str, Any] = dict(base)
    source = frames if frames is not None else iter_frames(log_path)
    for f in source:
        idx = int(f.get("frame_index", -1))
        if idx > target_frame_idx:
            break
        cp = f.get("checkpoint")
        if isinstance(cp, dict) and isinstance(cp.get("config"), dict):
            current = dict(cp["config"])
            continue
        for cmd in f.get("commands") or []:
            if cmd.get("cmd") == "apply_config" and isinstance(cmd.get("config"), dict):
                current = dict(cmd["config"])
    return current


class ClothReplayer:
    """v4 ログから Rust ReplaySession を通じて決定論的に再実行・解析するクラス。"""

    def __init__(self, log_path: str):
        self.log_path = log_path
        self.header = read_header(log_path)
        self.metadata = read_metadata(log_path)
        self.assets = read_assets(log_path)
        self.session = taremin_cloth_core.ReplaySession(log_path)
        self.sim: Any = None
        raw_edges = self.metadata.get("original_edges") or self.metadata.get("edges", [])
        self.edges = np.array(raw_edges, dtype=np.uint32)
        self.faces = np.array(self.metadata.get("faces", []), dtype=np.uint32)
        self.num_vertices = int(self.metadata.get("num_vertices", 0))
        self._frames_by_idx: Optional[Dict[int, Dict[str, Any]]] = None
        self._ordered_indices: Optional[List[int]] = None
        self._ordered_frames: Optional[List[Dict[str, Any]]] = None

    def _ensure_frames_loaded(self) -> None:
        if self._frames_by_idx is not None:
            return
        ordered = list(iter_frames(self.log_path))
        self._ordered_frames = ordered
        self._ordered_indices = [int(f["frame_index"]) for f in ordered]
        self._frames_by_idx = {int(f["frame_index"]): f for f in ordered}

    def get_frames_dict(self) -> Dict[int, Dict[str, Any]]:
        self._ensure_frames_loaded()
        return self._frames_by_idx or {}

    def get_ordered_frames(self) -> List[Dict[str, Any]]:
        self._ensure_frames_loaded()
        return self._ordered_frames or []

    def get_ordered_frame_indices(self) -> List[int]:
        self._ensure_frames_loaded()
        return self._ordered_indices or []

    @allow_positional
    def create_simulator(
        self, initial_positions: Optional[np.ndarray] = None
    ) -> taremin_cloth_core.ClothSimulator:
        """init_spec から独立の ClothSimulator を生成します (カスタム設定テスト向け)。"""
        sim = taremin_cloth_core.ClothSimulator.from_init_spec_json(
            json.dumps(self.header["init_spec"])
        )
        if initial_positions is not None:
            pos = np.ascontiguousarray(
                np.asarray(initial_positions, dtype=np.float32).reshape((-1, 3))
            )
            sim.set_positions_and_velocities(pos)
        self.sim = sim
        return sim

    def apply_frame_inputs(self, frame_data: Dict[str, Any]) -> None:
        """カスタム ClothSimulator に対してフレームのピン・コライダー入力のみを適用します。"""
        if self.sim is None:
            raise RuntimeError("Simulator is not initialized")

        pins = frame_pins(frame_data)
        self.sim.clear_pins()
        if pins:
            indices = [int(p["vertex_idx"]) for p in pins]
            targets = np.ascontiguousarray(
                np.array([p["target_pos"] for p in pins], dtype=np.float32)
            )
            weights = [float(p.get("weight", 1.0)) for p in pins]
            self.sim.set_pins_batch(indices, targets, weights)

        cols = frame_colliders_for_render(frame_data, assets=self.assets)
        self.sim.clear_colliders()
        mesh_tris_parts = []
        mesh_attrs_parts = []
        for col in cols:
            ctype = col.get("type")
            fric = float(col.get("friction", 0.2))
            rest = float(col.get("restitution", 0.0))
            if ctype == "sphere":
                self.sim.add_sphere_collider(
                    [float(v) for v in col["center"]],
                    float(col["radius"]),
                    fric,
                    rest,
                )
            elif ctype == "capsule":
                self.sim.add_capsule_collider(
                    [float(v) for v in col["point_a"]],
                    [float(v) for v in col["point_b"]],
                    float(col["radius"]),
                    fric,
                    rest,
                )
            elif ctype == "plane":
                self.sim.add_plane_collider(
                    [float(v) for v in col["point"]],
                    [float(v) for v in col["normal"]],
                    fric,
                    rest,
                )
            elif ctype == "mesh":
                raw_tris = col.get("triangles") or []
                if raw_tris:
                    tris = np.ascontiguousarray(
                        np.array(raw_tris, dtype=np.float32).reshape((-1, 3, 3))
                    )
                    thick = float(col.get("thickness", 0.005))
                    raw_flags = col.get("flags")
                    flag_val = float(
                        raw_flags
                        if raw_flags is not None
                        else (1 if bool(col.get("single_sided", True)) else 0)
                    )
                    attrs = np.empty((len(tris), 4), dtype=np.float32)
                    attrs[:, 0] = fric
                    attrs[:, 1] = thick
                    attrs[:, 2] = rest
                    attrs[:, 3] = flag_val
                    mesh_tris_parts.append(tris)
                    mesh_attrs_parts.append(attrs)
        if mesh_tris_parts:
            all_tris = np.ascontiguousarray(np.concatenate(mesh_tris_parts, axis=0))
            all_attrs = np.ascontiguousarray(np.concatenate(mesh_attrs_parts, axis=0))
            self.sim.set_mesh_collider_triangles(all_tris, attributes=all_attrs)

    @allow_positional
    def initialize_at_frame(
        self,
        frame_idx: Optional[int] = None,
        *,
        force_enable_pair_cache: bool = False,
        force_pair_cache: Optional[bool] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """指定チェックポイント (None=initial_checkpoint) からセッションを初期化します。"""
        force = (
            bool(force_pair_cache)
            if force_pair_cache is not None
            else (True if force_enable_pair_cache else None)
        )
        init_pos = np.asarray(
            self.session.initialize_at_frame(frame_idx, force),
            dtype=np.float32,
        ).reshape((-1, 3))
        self.sim = self.session
        if frame_idx is not None:
            fdata = self.get_frames_dict().get(frame_idx) or {}
        else:
            fdata = {
                "frame_index": -1,
                "commands": [],
                "checkpoint": self.header.get("initial_checkpoint"),
            }
        return init_pos, fdata

    def get_active_pairs(self) -> Dict[str, Any]:
        """現在のリプレイセッション状態の収集ペアを読戻します。"""
        target = self.sim if self.sim is not None else self.session
        vt_count, ee_count, vt_pairs, ee_pairs = target.get_active_pairs()
        return {
            "vt_count": int(vt_count),
            "ee_count": int(ee_count),
            "vt_pairs": np.asarray(vt_pairs, dtype=np.uint32).reshape((-1, 4)),
            "ee_pairs": np.asarray(ee_pairs, dtype=np.uint32).reshape((-1, 4)),
        }

    @allow_positional
    def replay_range(
        self,
        start_frame_idx: Optional[int],
        end_frame_idx: int,
        *,
        compare: bool = True,
        force_enable_pair_cache: bool = False,
        force_pair_cache: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """指定されたフレーム区間を Rust ReplaySession で完全再現します。"""
        frames = self.get_frames_dict()
        ordered = self.get_ordered_frame_indices()
        self.initialize_at_frame(
            start_frame_idx,
            force_enable_pair_cache=force_enable_pair_cache,
            force_pair_cache=force_pair_cache,
        )

        results = []
        for f_idx in ordered:
            if start_frame_idx is not None and f_idx <= start_frame_idx:
                continue
            if f_idx > end_frame_idx:
                break
            fdata = frames[f_idx]
            self.session.step_frame(f_idx)
            sim_pos = np.asarray(self.session.get_positions(), dtype=np.float32).reshape(
                (-1, 3)
            )

            max_diff = 0.0
            compared = False
            if compare and frame_has_positions(fdata):
                log_pos = frame_positions(fdata)
                max_diff = float(np.max(np.abs(sim_pos - log_pos)))
                compared = True

            results.append({
                "frame_index": f_idx,
                "max_diff": max_diff,
                "compared": compared,
                "positions": sim_pos.copy(),
            })

        return results

    def trace_substeps(self, target_frame_idx: int) -> List[Dict[str, Any]]:
        """問題フレーム直前状態から 1 サブステップ刻みで詳細トレースします。"""
        prev_idx = target_frame_idx - 1
        frames = self.get_frames_dict()
        f_prev = frames.get(prev_idx)
        f_curr = frames.get(target_frame_idx)
        if f_curr is None:
            raise ValueError(f"Frame {target_frame_idx} がログに存在しません")
        if prev_idx >= 0 and f_prev is not None:
            if not frame_has_positions(f_prev) or not frame_has_positions(f_curr):
                near = nearest_full_frame(
                    self.log_path, target_frame_idx, frames=self._ordered_frames
                )
                hint = f" (近傍フル: Frame {near})" if near is not None else ""
                raise ValueError(
                    f"trace_substepsには前後フレームのフル座標が必要です{hint}。"
                    "スタブ区間は full_stride=1 で再記録するかフル区間で実行してください"
                )
            init_pos, _ = self.initialize_at_frame(prev_idx)
        else:
            if not frame_has_positions(f_curr):
                raise ValueError(f"Frame {target_frame_idx} はスタブのためトレースできません")
            init_pos, _ = self.initialize_at_frame(None)

        dt, substeps = self.session.prepare_frame_before_step(target_frame_idx)
        dt_sub = float(np.float32(dt) / np.float32(substeps)) if substeps > 0 else 0.0

        substep_traces = []
        prev_sub_pos = init_pos.copy()

        for s in range(substeps):
            self.session.step_single_substep(dt_sub=dt_sub)
            curr_sub_pos = np.asarray(
                self.session.get_positions(), dtype=np.float32
            ).reshape((-1, 3)).copy()

            disps = np.linalg.norm(curr_sub_pos - prev_sub_pos, axis=1) * 1000.0
            max_d = float(np.max(disps)) if len(disps) else 0.0
            max_v = int(np.argmax(disps)) if len(disps) else 0
            entry: Dict[str, Any] = {
                "substep": s + 1,
                "dt_sub": dt_sub,
                "max_disp_mm": max_d,
                "max_disp_vert": max_v,
                "positions": curr_sub_pos,
            }
            try:
                vt, ee, max_vt, max_ee = self.session.get_pair_cache_stats()
                entry["vt_count"] = int(vt)
                entry["ee_count"] = int(ee)
                entry["vt_saturated"] = bool(vt >= max_vt or ee >= max_ee)
            except Exception:
                pass

            substep_traces.append(entry)
            prev_sub_pos = curr_sub_pos

        return substep_traces

    @allow_positional
    def replay_until(
        self,
        start_frame_idx: Optional[int],
        end_frame_idx: int,
        *,
        stop_on=None,
        stride: int = 1,
    ) -> Optional[Dict[str, Any]]:
        """条件付きブレークポイント付きリプレイ。"""
        frames = self.get_frames_dict()
        init_pos, prev_fdata = self.initialize_at_frame(start_frame_idx)
        prev_pos = init_pos.copy()
        ordered = self.get_ordered_frame_indices()
        curr_pins_count = len(frame_pins(prev_fdata))

        for f_idx in ordered:
            if start_frame_idx is not None and f_idx <= start_frame_idx:
                continue
            if f_idx > end_frame_idx:
                break

            base = start_frame_idx if start_frame_idx is not None else -1
            if stride > 1 and ((f_idx - base) % stride != 0) and f_idx != end_frame_idx:
                evaluate = False
            else:
                evaluate = True

            fdata = frames[f_idx]
            self.session.step_frame(f_idx)
            sim_pos = np.asarray(
                self.session.get_positions(), dtype=np.float32
            ).reshape((-1, 3)).copy()

            max_diff = 0.0
            compared = False
            if frame_has_positions(fdata):
                log_pos = frame_positions(fdata)
                max_diff = float(np.max(np.abs(sim_pos - log_pos)))
                compared = True

            disps = np.linalg.norm(sim_pos - prev_pos, axis=1) * 1000.0
            max_disp_mm = float(np.max(disps)) if len(disps) else 0.0

            vt_count = 0
            ee_count = 0
            vt_saturated = False
            try:
                vt, ee, max_vt, max_ee = self.session.get_pair_cache_stats()
                vt_count, ee_count = int(vt), int(ee)
                vt_saturated = bool(vt >= max_vt or ee >= max_ee)
            except Exception:
                pass
            try:
                config_hash = int(self.session.get_config_hash())
            except Exception:
                config_hash = 0

            cmds = fdata.get("commands") or []
            config_changed = any(c.get("cmd") == "apply_config" for c in cmds)
            if frame_has_positions(fdata):
                curr_pins_count = len(frame_pins(fdata))
            else:
                for c in cmds:
                    if c.get("cmd") == "set_pins":
                        curr_pins_count = len(c.get("pins") or [])
                    elif c.get("cmd") == "reset":
                        curr_pins_count = 0

            ctx: Dict[str, Any] = {
                "frame_index": f_idx,
                "pos": sim_pos,
                "prev_pos": prev_pos.copy(),
                "max_disp_mm": max_disp_mm,
                "max_diff": max_diff,
                "compared": compared,
                "config_changed": config_changed,
                "vt_count": vt_count,
                "ee_count": ee_count,
                "vt_saturated": vt_saturated,
                "config_hash": config_hash,
                "num_pins": curr_pins_count,
                "stats": fdata.get("stats", {}),
                "log_frame": fdata,
            }
            prev_pos = sim_pos.copy()

            if evaluate and stop_on is not None:
                try:
                    hit = stop_on(ctx)
                except Exception:
                    hit = False
                if hit:
                    reason = hit if isinstance(hit, str) else "predicate matched"
                    ctx["reason"] = reason
                    ctx["positions"] = sim_pos
                    return ctx
        return None


def build_stop_predicate(
    *,
    disp_mm: Optional[float] = None,
    intersections: bool = False,
    faces=None,
    vt_saturated: bool = False,
    watch_verts: Optional[List[int]] = None,
    watch_vert_disp_mm: float = 2.0,
    max_diff_m: Optional[float] = None,
    config_changed: bool = False,
):
    """log_tools watch 用の簡易述語ビルダー。真時は理由文字列を返します。"""
    watch_set = set(int(v) for v in (watch_verts or []))

    def _pred(ctx: Dict[str, Any]):
        if disp_mm is not None and float(ctx.get("max_disp_mm", 0.0)) > float(disp_mm):
            return f"disp {ctx['max_disp_mm']:.2f}mm > {disp_mm}mm @F{ctx['frame_index']}"
        if (
            max_diff_m is not None
            and bool(ctx.get("compared", True))
            and float(ctx.get("max_diff", 0.0)) > float(max_diff_m)
        ):
            return f"replay divergence {ctx['max_diff']:.6f}m @F{ctx['frame_index']}"
        if config_changed and bool(ctx.get("config_changed", False)):
            return f"config changed @F{ctx['frame_index']}"
        if vt_saturated and bool(ctx.get("vt_saturated", False)):
            return f"pair saturated vt={ctx.get('vt_count')} ee={ctx.get('ee_count')} @F{ctx['frame_index']}"
        stats = ctx.get("stats", {}) or {}
        if vt_saturated and bool(stats.get("vt_saturated", False)):
            return f"log vt_saturated @F{ctx['frame_index']}"
        if stats.get("has_nan_or_inf", False):
            return f"log NaN/Inf @F{ctx['frame_index']}"
        if watch_set:
            try:
                pos = ctx["pos"]
                prev = ctx["prev_pos"]
                for vid in watch_set:
                    if 0 <= vid < len(pos):
                        d = float(np.linalg.norm(pos[vid] - prev[vid]) * 1000.0)
                        if d > float(watch_vert_disp_mm):
                            return f"vert {vid} disp {d:.2f}mm @F{ctx['frame_index']}"
            except Exception:
                pass
        if intersections:
            try:
                if faces is not None and len(faces) > 0:
                    try:
                        from . import analysis as _ana
                    except ImportError:
                        from taremin_cloth import analysis as _ana  # type: ignore
                    pairs = _ana.find_triangle_intersections(
                        np.asarray(ctx.get("pos")), np.asarray(faces)
                    )
                    if len(pairs) > 0:
                        return f"intersections={len(pairs)} @F{ctx['frame_index']}"
            except Exception:
                pass
        return False

    return _pred


@allow_positional
def build_release_persist_predicate(
    base_pred=None,
    *,
    persist: int = 1,
    require_release: bool = False,
):
    """リリースゲート＋持続条件付きの状態付き述語を構築します。"""
    persist = max(1, int(persist))
    state: Dict[str, Any] = {
        "armed": not require_release,
        "prev_pins": None,
        "run": 0,
        "release_frame": None,
    }

    def _pred(ctx: Dict[str, Any]):
        if "num_pins" in ctx:
            pins = int(ctx["num_pins"])
        else:
            pins = len(frame_pins(ctx.get("log_frame")))
        prev = state["prev_pins"]
        if prev is not None and pins < prev:
            state["armed"] = True
            state["run"] = 0
            state["release_frame"] = ctx.get("frame_index")
        state["prev_pins"] = pins

        if not state["armed"]:
            return False
        try:
            hit = base_pred(ctx) if base_pred is not None else True
        except Exception:
            hit = False
        if hit:
            state["run"] += 1
            if state["run"] >= persist:
                reason = hit if isinstance(hit, str) else "predicate matched"
                if state["release_frame"] is not None:
                    return f"{reason} (released at F{state['release_frame']})"
                return reason
            return False
        state["run"] = 0
        return False

    _pred.state = state  # type: ignore[attr-defined]
    return _pred
