# -*- coding: utf-8 -*-
"""パターンエディタ操作のラッパー・工程キャプチャ・機能不足 (WorkflowGap) 記録モジュール."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image

from taremin_cloth.pattern.document import (
    Document,
    EdgeRange,
    ElasticBand,
    Node,
    NodeKind,
    Notch,
    NotchKind,
    Path as PatternPath,
    PathRole,
    Piece,
    Seam,
    SeamRouting,
)
from taremin_cloth.pattern.editor import EditorController, EditorEvent
from taremin_cloth.pattern.layout import compute_hud_layout
from taremin_cloth.pattern.session import BoneInfo3D

from .canvas_2d_pil import render_3d_preview_from_document, render_pattern_editor_2d_image


@dataclass
class WorkflowGap:
    """パターンエディタの機能不足・不具合・制約の記録レコード."""

    gap_id: str
    garment: str
    step_index: int
    category: str
    severity: str
    title: str
    detail: str
    workaround: str
    source_location: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "gap_id": self.gap_id,
            "garment": self.garment,
            "step_index": self.step_index,
            "category": self.category,
            "severity": self.severity,
            "title": self.title,
            "detail": self.detail,
            "workaround": self.workaround,
            "source_location": self.source_location,
        }


@dataclass
class WorkflowStep:
    """1工程分のスナップショットとメタデータ."""

    index: int
    garment: str
    phase: str
    title: str
    description: str
    operations: list[str] = field(default_factory=list)
    image_2d_path: str = ""
    image_3d_path: str = ""
    doc_json_path: str = ""
    mesh_npz_path: str = ""
    editor_state: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    gap_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "garment": self.garment,
            "phase": self.phase,
            "title": self.title,
            "description": self.description,
            "operations": list(self.operations),
            "image_2d_path": self.image_2d_path,
            "image_3d_path": self.image_3d_path,
            "doc_json_path": self.doc_json_path,
            "mesh_npz_path": self.mesh_npz_path,
            "editor_state": dict(self.editor_state),
            "metrics": dict(self.metrics),
            "gap_ids": list(self.gap_ids),
        }


@dataclass
class GarmentWorkflowResult:
    """1着の衣服ワークフロー全体の結果コンテナ."""

    garment_id: str
    garment_name: str
    output_dir: str
    document: Document
    steps: list[WorkflowStep] = field(default_factory=list)
    gaps: list[WorkflowGap] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    doc_json_path: str = ""
    apng_path: str = ""
    blend_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "garment_id": self.garment_id,
            "garment_name": self.garment_name,
            "output_dir": self.output_dir,
            "doc_json_path": self.doc_json_path,
            "apng_path": self.apng_path,
            "blend_path": self.blend_path,
            "summary": dict(self.summary),
            "steps": [s.to_dict() for s in self.steps],
            "gaps": [g.to_dict() for g in self.gaps],
        }


_SLIDER_PIECE_FIELDS = frozenset(
    {
        "bone_t",
        "bone_angle_deg",
        "surface_offset",
        "pattern_up_angle_deg",
        "bone_tilt_deg",
        "offset_3d_x",
        "offset_3d_y",
        "offset_3d_z",
        "euler_3d_x",
        "euler_3d_y",
        "euler_3d_z",
    }
)


class WorkflowRecorder:
    """EditorController を正規操作（イベント・HUD・メソッド）で駆動し、全工程を撮影・記録する."""

    def __init__(
        self,
        *,
        garment_id: str,
        garment_name: str,
        output_dir: Path,
        bones: dict[str, BoneInfo3D],
        collider_tris: Optional[np.ndarray] = None,
        screen_size: tuple[int, int] = (1280, 720),
        image_width: int = 760,
        image_height: int = 620,
        render_images: bool = True,
    ) -> None:
        self.garment_id = garment_id
        self.garment_name = garment_name
        self.output_dir = Path(output_dir)
        self.frames_dir = self.output_dir / "frames"
        self.steps_dir = self.output_dir / "steps"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.steps_dir.mkdir(parents=True, exist_ok=True)

        self.bones = bones
        self.collider_tris = collider_tris
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.render_images = bool(render_images)

        self.doc = Document(name=garment_name)
        self.controller = EditorController(doc=self.doc)
        self.controller.screen_size = screen_size
        self.controller.bones = bones
        self.controller._snap_settings.enabled = False
        self.controller.view.pan_x = screen_size[0] * 0.5
        self.controller.view.pan_y = screen_size[1] * 0.5
        self.controller.view.zoom = 900.0

        self.steps: list[WorkflowStep] = []
        self.gaps: list[WorkflowGap] = []
        self._gap_by_key: dict[str, WorkflowGap] = {}
        self._pending_gap_ids: list[str] = []

        self._camera_pos: tuple[float, float, float] = (0.0, -1.35, 0.88)
        self._camera_target: tuple[float, float, float] = (0.0, 0.0, 0.85)

    def set_preview_camera(
        self,
        *,
        camera_pos: tuple[float, float, float],
        camera_target: tuple[float, float, float],
    ) -> None:
        """3Dプレビュー撮影用の既定カメラ位置を更新する."""
        self._camera_pos = camera_pos
        self._camera_target = camera_target

    def set_snap(
        self,
        *,
        enabled: bool,
        snap_grid: bool = True,
        snap_nodes: bool = True,
        grid_size: float = 0.01,
    ) -> None:
        """スナップ設定を変更する."""
        self.controller._snap_settings.enabled = enabled
        self.controller._snap_settings.snap_grid = snap_grid
        self.controller._snap_settings.snap_nodes = snap_nodes
        self.controller._snap_settings.grid_size = grid_size

    def record_gap(
        self,
        *,
        category: str,
        severity: str,
        title: str,
        detail: str,
        workaround: str,
        source_location: str = "",
        dedup_key: Optional[str] = None,
    ) -> WorkflowGap:
        """パターンエディタの機能不足・制約を 1 件記録する."""
        key = dedup_key or f"{category}:{title}"
        existing = self._gap_by_key.get(key)
        if existing is not None:
            if existing.gap_id not in self._pending_gap_ids:
                self._pending_gap_ids.append(existing.gap_id)
            return existing

        gap_id = f"{self.garment_id.upper()}-GAP-{len(self.gaps) + 1:02d}"
        gap = WorkflowGap(
            gap_id=gap_id,
            garment=self.garment_id,
            step_index=len(self.steps) + 1,
            category=category,
            severity=severity,
            title=title,
            detail=detail,
            workaround=workaround,
            source_location=source_location,
        )
        self._gap_by_key[key] = gap
        self.gaps.append(gap)
        self._pending_gap_ids.append(gap_id)
        return gap

    # ------------------------------------------------------------------
    # 低レベルイベント送信
    # ------------------------------------------------------------------
    def _send_world(
        self,
        world_pos: tuple[float, float],
        *,
        is_press: bool = False,
        is_release: bool = False,
        is_move: bool = False,
        is_double_click: bool = False,
        button: str = "LEFT",
        shift: bool = False,
        ctrl: bool = False,
        alt: bool = False,
    ) -> bool:
        s_pos = self.controller.view.world_to_screen(world_pos)
        ev = EditorEvent(
            screen_pos=s_pos,
            world_pos=world_pos,
            is_press=is_press,
            is_release=is_release,
            is_move=is_move,
            is_double_click=is_double_click,
            button=button,
            shift=shift,
            ctrl=ctrl,
            alt=alt,
        )
        return self.controller.handle_event(ev)

    def _send_screen(
        self,
        screen_pos: tuple[float, float],
        *,
        is_press: bool = False,
        is_release: bool = False,
        is_move: bool = False,
        button: str = "LEFT",
    ) -> bool:
        w_pos = self.controller.view.screen_to_world(screen_pos)
        ev = EditorEvent(
            screen_pos=screen_pos,
            world_pos=w_pos,
            is_press=is_press,
            is_release=is_release,
            is_move=is_move,
            button=button,
        )
        return self.controller.handle_event(ev)

    def _send_key(
        self,
        key: str,
        *,
        unicode: str = "",
        shift: bool = False,
        ctrl: bool = False,
        alt: bool = False,
    ) -> bool:
        ev = EditorEvent(
            key=key,
            unicode=unicode,
            shift=shift,
            ctrl=ctrl,
            alt=alt,
        )
        return self.controller.handle_event(ev)

    def _focus_view_on_doc(
        self,
        *,
        extra_points: Sequence[tuple[float, float]] = (),
    ) -> None:
        """ヒットテストのピクセル許容幅が安定するよう適切なズーム・パンへ調整する."""
        pts: list[tuple[float, float]] = list(extra_points)
        for piece in self.doc.pieces.values():
            for path in piece.paths.values():
                for nd in path.nodes:
                    pts.append(piece.transform.apply(nd.position))
        if not pts:
            self.controller.view.pan_x = self.controller.screen_size[0] * 0.5
            self.controller.view.pan_y = self.controller.screen_size[1] * 0.5
            self.controller.view.zoom = 800.0
            return
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        span = max(max(xs) - min(xs), max(ys) - min(ys), 0.35)
        sw, sh = self.controller.screen_size
        usable = min(sw - 340.0, sh - 120.0)
        zoom = max(250.0, min(1400.0, usable / (span * 1.25)))
        self.controller.view.zoom = zoom
        self.controller.view.pan_x = sw * 0.45 - cx * zoom
        self.controller.view.pan_y = sh * 0.5 - cy * zoom

    # ------------------------------------------------------------------
    # パターンエディタ正規ツール操作
    # ------------------------------------------------------------------
    def draw_rectangle(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
    ) -> Piece:
        """RectangleTool を使って長方形ピースを作成する."""
        before = set(self.doc.pieces.keys())
        self._focus_view_on_doc(extra_points=(p0, p1))
        self.controller.set_active_tool("RECTANGLE")
        self._send_world(p0, is_press=True)
        self._send_world(p1, is_move=True)
        self._send_world(p1, is_release=True)
        after = set(self.doc.pieces.keys()) - before
        if len(after) != 1:
            raise RuntimeError(f"RectangleTool でピース作成に失敗しました (new={after})")
        pid = next(iter(after))
        return self.doc.pieces[pid]

    def draw_polygon(
        self,
        points: Sequence[tuple[float, float]],
    ) -> Piece:
        """PolygonTool を使って多角形ピースを作成する."""
        if len(points) < 3:
            raise ValueError("PolygonTool には3点以上が必要です")
        before = set(self.doc.pieces.keys())
        self._focus_view_on_doc(extra_points=points)
        self.controller.set_active_tool("POLYGON")
        for pt in points:
            self._send_world(pt, is_move=True)
            self._send_world(pt, is_press=True)
            self._send_world(pt, is_release=True)
        # 開始点をクリック（または ENTER）して閉じる
        self._send_world(points[0], is_move=True)
        self._send_world(points[0], is_press=True)
        self._send_world(points[0], is_release=True)
        if not (set(self.doc.pieces.keys()) - before):
            self._send_key("ENTER")
        after = set(self.doc.pieces.keys()) - before
        if len(after) != 1:
            raise RuntimeError(f"PolygonTool でピース作成に失敗しました (new={after})")
        pid = next(iter(after))
        return self.doc.pieces[pid]

    def draw_ellipse(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
    ) -> Piece:
        """EllipseTool を使って楕円ピースを作成する."""
        before = set(self.doc.pieces.keys())
        self._focus_view_on_doc(extra_points=(p0, p1))
        self.controller.set_active_tool("ELLIPSE")
        self._send_world(p0, is_press=True)
        self._send_world(p1, is_move=True)
        self._send_world(p1, is_release=True)
        after = set(self.doc.pieces.keys()) - before
        if len(after) != 1:
            raise RuntimeError(f"EllipseTool でピース作成に失敗しました (new={after})")
        pid = next(iter(after))
        return self.doc.pieces[pid]

    def draw_internal_line(
        self,
        piece_id: str,
        points: Sequence[tuple[float, float]],
        *,
        as_hole: bool = False,
        close_loop: bool = False,
    ) -> PatternPath:
        """InternalLineTool を使って内部線または繰り抜き穴を作成する."""
        if piece_id not in self.doc.pieces:
            raise KeyError(f"存在しないピースIDです: {piece_id}")
        self._focus_view_on_doc()
        before_paths = set(self.doc.pieces[piece_id].paths.keys())
        self.controller.selection.select_piece(piece_id)
        self.controller.set_active_tool("INTERNAL_LINE")
        for pt in points:
            self._send_world(pt, is_move=True)
            self._send_world(pt, is_press=True)
            self._send_world(pt, is_release=True)
        if close_loop and len(points) >= 3:
            self._send_world(points[0], is_move=True)
            self._send_world(points[0], is_press=True)
            self._send_world(points[0], is_release=True)
        if not (set(self.doc.pieces[piece_id].paths.keys()) - before_paths):
            self._send_key("ENTER")
        after_paths = set(self.doc.pieces[piece_id].paths.keys()) - before_paths
        if len(after_paths) != 1:
            raise RuntimeError(
                f"InternalLineTool でパス作成に失敗しました (piece={piece_id}, new={after_paths})"
            )
        new_path_id = next(iter(after_paths))
        new_path = self.doc.pieces[piece_id].paths[new_path_id]
        if as_hole and new_path.role != PathRole.HOLE:
            # 内部線を辺として選択し、エディタ公式トグルメソッドで穴へ変換
            if len(new_path.nodes) >= 2:
                self.controller.selection.select_edge(
                    EdgeRange(
                        piece_id=piece_id,
                        path_id=new_path_id,
                        start_node_id=new_path.nodes[0].id,
                        end_node_id=new_path.nodes[1].id,
                    )
                )
                self.controller.toggle_selected_internal_hole()
        return new_path

    def add_notch(
        self,
        edge_world_pos: tuple[float, float],
        *,
        kind: NotchKind = NotchKind.V,
    ) -> Notch:
        """NotchTool を使って指定座標付近の辺へノッチを追加する."""
        self._focus_view_on_doc()
        before = set(self.doc.notches.keys())
        self.controller.set_active_tool("NOTCH")
        notch_tool = self.controller.tools.get("NOTCH")
        if notch_tool is not None and hasattr(notch_tool, "default_kind"):
            notch_tool.default_kind = kind
        self._send_world(edge_world_pos, is_move=True)
        self._send_world(edge_world_pos, is_press=True)
        self._send_world(edge_world_pos, is_release=True)
        after = set(self.doc.notches.keys()) - before
        if len(after) != 1:
            raise RuntimeError(f"NotchTool でノッチ追加に失敗しました (pos={edge_world_pos})")
        return self.doc.notches[next(iter(after))]

    def split_edge_at(self, edge_world_pos: tuple[float, float]) -> str:
        """SplitEdgeTool を使って辺上にノードを追加分割する."""
        self._focus_view_on_doc()
        before_nodes = {
            nd.id
            for pc in self.doc.pieces.values()
            for pt in pc.paths.values()
            for nd in pt.nodes
        }
        self.controller.set_active_tool("SPLIT_EDGE")
        self._send_world(edge_world_pos, is_move=True)
        self._send_world(edge_world_pos, is_press=True)
        self._send_world(edge_world_pos, is_release=True)
        after_nodes = {
            nd.id
            for pc in self.doc.pieces.values()
            for pt in pc.paths.values()
            for nd in pt.nodes
        }
        diff = after_nodes - before_nodes
        if len(diff) != 1:
            raise RuntimeError(f"SplitEdgeTool で辺分割に失敗しました (pos={edge_world_pos}, diff={diff})")
        return next(iter(diff))

    def subdivide_edge(self, edge_range: EdgeRange, *, ratio: float = 0.5) -> str:
        """選択中辺に対する公式 subdivide_selected_edge を実行し、追加されたノードIDを返す."""
        before_nodes = {
            nd.id
            for pt in self.doc.pieces[edge_range.piece_id].paths.values()
            for nd in pt.nodes
        }
        self.controller.selection.select_edge(edge_range)
        ok = self.controller.subdivide_selected_edge(ratio=ratio)
        if not ok:
            raise RuntimeError(f"subdivide_selected_edge が失敗しました ({edge_range})")
        after_nodes = {
            nd.id
            for pt in self.doc.pieces[edge_range.piece_id].paths.values()
            for nd in pt.nodes
        }
        diff = after_nodes - before_nodes
        return next(iter(diff))

    def cut_piece(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
    ) -> list[Piece]:
        """CutTool を使ってピースを直線カット分割する."""
        self._focus_view_on_doc()
        before = set(self.doc.pieces.keys())
        self.controller.set_active_tool("CUT")
        self._send_world(p0, is_move=True)
        self._send_world(p0, is_press=True)
        self._send_world(p1, is_move=True)
        self._send_world(p1, is_release=True)
        # CutTool が 2クリック式の場合も考慮し、変化が無ければ2点目を press
        if set(self.doc.pieces.keys()) == before:
            self._send_world(p1, is_press=True)
            self._send_world(p1, is_release=True)
        after = set(self.doc.pieces.keys()) - before
        if not after:
            raise RuntimeError(f"CutTool でピース分割に失敗しました ({p0} -> {p1})")
        return [self.doc.pieces[pid] for pid in sorted(after)]

    def add_dart(
        self,
        edge_world_pos: tuple[float, float],
        apex_world_pos: tuple[float, float],
        *,
        width_cm: Optional[float] = None,
    ) -> list[str]:
        """DartTool を使って外周辺へダーツ（切り込み折り畳み）を追加する."""
        self._focus_view_on_doc()
        before_nodes = {
            nd.id
            for pc in self.doc.pieces.values()
            for pt in pc.paths.values()
            for nd in pt.nodes
        }
        self.controller.set_active_tool("DART")
        if width_cm is not None:
            self.controller.selection.clear()
            layout = compute_hud_layout(*self.controller.screen_size)
            rect = layout.card_fields.get("dart_width")
            if rect is None:
                raise RuntimeError("HUD layout に 'dart_width' フィールドが見つかりません")
            cx = rect.x + rect.w * 0.5
            cy = rect.y + rect.h * 0.5
            self._send_screen((cx, cy), is_press=True)
            for _ in range(12):
                self._send_key("BACKSPACE")
            for ch in f"{float(width_cm):.2f}":
                self._send_key(ch, unicode=ch)
            self._send_key("ENTER")
        self._send_world(edge_world_pos, is_move=True)
        self._send_world(edge_world_pos, is_press=True)
        self._send_world(edge_world_pos, is_release=True)
        self._send_world(apex_world_pos, is_move=True)
        self._send_world(apex_world_pos, is_press=True)
        self._send_world(apex_world_pos, is_release=True)
        after_nodes = {
            nd.id
            for pc in self.doc.pieces.values()
            for pt in pc.paths.values()
            for nd in pt.nodes
        }
        created = sorted(after_nodes - before_nodes)
        if not created:
            raise RuntimeError(f"DartTool でダーツ作成に失敗しました ({edge_world_pos} -> {apex_world_pos})")
        return created

    def create_seam(
        self,
        edge_points_a: Sequence[tuple[float, float]],
        edge_points_b: Sequence[tuple[float, float]],
        *,
        flip: bool = False,
        routing: SeamRouting = SeamRouting.DIRECT,
        match_side: Optional[str] = None,
    ) -> Seam:
        """SewTool をクリック操作して単一または連鎖チェーン縫合を作成する."""
        if not edge_points_a or not edge_points_b:
            raise ValueError("縫合の両側に1点以上の辺ワールド座標が必要です")
        self._focus_view_on_doc()
        before = set(self.doc.seams.keys())
        self.controller.set_active_tool("SEW")
        # 前回の中途半端なチェーン・片側選択状態を確実にリセットする
        self._send_key("ESCAPE")

        # Side A: 複数辺チェーン時は全辺を Shift+クリック後に ENTER、単一辺時は通常クリック
        use_chain_a = len(edge_points_a) > 1
        for pt in edge_points_a:
            self._send_world(pt, is_move=True)
            self._send_world(pt, is_press=True, shift=use_chain_a)
            self._send_world(pt, is_release=True, shift=use_chain_a)
        if use_chain_a:
            self._send_key("ENTER")

        # Side B: 複数辺チェーン時は全辺を Shift+クリック後に ENTER、単一辺時は通常クリック
        use_chain_b = len(edge_points_b) > 1
        for pt in edge_points_b:
            self._send_world(pt, is_move=True)
            self._send_world(pt, is_press=True, shift=use_chain_b)
            self._send_world(pt, is_release=True, shift=use_chain_b)
        if set(self.doc.seams.keys()) == before:
            self._send_key("ENTER")

        after = set(self.doc.seams.keys()) - before
        if len(after) != 1:
            self._send_key("ESCAPE")
            raise RuntimeError(
                f"SewTool で縫合作成に失敗しました (before={len(before)}, new={after}, a={edge_points_a}, b={edge_points_b})"
            )
        sid = next(iter(after))
        seam = self.doc.seams[sid]
        self.controller.selection.select_seam(sid)
        if flip:
            self.controller.flip_selected_seams()
        if routing == SeamRouting.BONE_WRAP and seam.routing != SeamRouting.BONE_WRAP:
            self.controller.toggle_selected_seams_routing()
        if match_side in ("A", "B"):
            self.controller.match_selected_seam(source_side=match_side)
        return seam

    def set_seam_shrink(self, seam_id: str, shrink: float) -> Seam:
        """公式HUDのインライン入力欄 (seam_shrink) 経由で Seam.shrink を設定する."""
        self.controller.selection.select_seam(seam_id)
        layout = compute_hud_layout(*self.controller.screen_size)
        rect = layout.card_fields.get("seam_shrink")
        if rect is None:
            raise RuntimeError("HUD layout に 'seam_shrink' フィールドが見つかりません")
        cx = rect.x + rect.w * 0.5
        cy = rect.y + rect.h * 0.5
        self._send_screen((cx, cy), is_press=True)
        if self.controller.editing_field != "seam_shrink":
            raise RuntimeError(
                f"HUD 'seam_shrink' の編集モードへ遷移できませんでした: {self.controller.editing_field}"
            )
        for _ in range(12):
            self._send_key("BACKSPACE")
        for ch in f"{float(shrink) * 100.0:.1f}%":
            self._send_key(ch, unicode=ch)
        self._send_key("ENTER")
        return self.doc.seams[seam_id]

    def add_elastic_band_on_edges(
        self,
        edge_points: Sequence[tuple[float, float]],
        *,
        name: Optional[str] = None,
        scale: float = 0.85,
        stiffness_multiplier: float = 0.05,
        shrink_rate: float = 0.08,
        wait_sewing_closure: float = 0.85,
    ) -> ElasticBand:
        """SelectTool で辺を選択し、公式HUD経由で型紙伸縮バンドを追加・設定する."""
        if not edge_points:
            raise ValueError("伸縮バンドを作成する辺座標が1点以上必要です")
        self._focus_view_on_doc()
        self.controller.set_active_tool("SELECT")
        self.controller.selection.clear()
        sw, sh = self.controller.screen_size
        zoom = 1400.0
        for idx, pt in enumerate(edge_points):
            # 大判配置や短いダーツ左右辺でも端点ノードへ誤ヒットしないよう対象座標へズームインしてクリックする
            self.controller.view.zoom = zoom
            self.controller.view.pan_x = sw * 0.45 - float(pt[0]) * zoom
            self.controller.view.pan_y = sh * 0.5 - float(pt[1]) * zoom
            self._send_world(pt, is_move=True)
            self._send_world(pt, is_press=True, shift=(idx > 0))
            self._send_world(pt, is_release=True, shift=(idx > 0))

        self._focus_view_on_doc()
        if len(self.controller.selection.edge_ranges) != len(edge_points):
            raise RuntimeError(
                f"伸縮バンド用の辺選択数が一致しません: expected={len(edge_points)}, "
                f"actual={len(self.controller.selection.edge_ranges)}, points={edge_points}"
            )

        layout = compute_hud_layout(*self.controller.screen_size)
        toggle_rect = layout.card_fields.get("edge_elastic_toggle")
        if toggle_rect is None:
            raise RuntimeError("HUD layout に 'edge_elastic_toggle' フィールドが見つかりません")

        active_er = self.controller.selection.get_active_edge_range()
        if active_er is None or self.doc.find_elastic_band_for_edge(active_er) is None:
            self._send_screen(
                (toggle_rect.x + toggle_rect.w * 0.5, toggle_rect.y + toggle_rect.h * 0.5),
                is_press=True,
            )

        def _edit_elastic_field(f_name: str, text_val: str) -> None:
            f_rect = layout.card_fields.get(f_name)
            if f_rect is None:
                raise RuntimeError(f"HUD layout に '{f_name}' フィールドが見つかりません")
            self._send_screen((f_rect.x + f_rect.w * 0.5, f_rect.y + f_rect.h * 0.5), is_press=True)
            if self.controller.editing_field != f_name:
                raise RuntimeError(f"HUD '{f_name}' の編集モードへ遷移できませんでした")
            for _ in range(max(len(self.controller.editing_buffer) + 2, 16)):
                self._send_key("BACKSPACE")
            for ch in text_val:
                self._send_key(ch, unicode=ch)
            self._send_key("ENTER")

        if name is not None:
            _edit_elastic_field("elastic_name", str(name))
        _edit_elastic_field("elastic_scale", f"{float(scale) * 100.0:.1f}%")
        _edit_elastic_field("elastic_stiffness", f"{float(stiffness_multiplier):.3f}")
        _edit_elastic_field("elastic_shrink_rate", f"{float(shrink_rate) * 100.0:.1f}%")
        _edit_elastic_field("elastic_wait_closure", f"{float(wait_sewing_closure) * 100.0:.1f}%")

        band = self.doc.find_elastic_band_for_edge(active_er)
        if band is None:
            raise RuntimeError("HUD 経由での型紙伸縮バンド作成に失敗しました")
        return band

    def set_node_position(
        self,
        piece_id: str,
        *,
        node_id: str,
        new_world_pos: tuple[float, float],
    ) -> None:
        """SELECT + start_modal_transform('MOVE') でノードを移動する."""
        piece = self.doc.pieces[piece_id]
        node = next(
            nd
            for path in piece.paths.values()
            for nd in path.nodes
            if nd.id == node_id
        )
        old_pos = piece.transform.apply(node.position)
        self._focus_view_on_doc()
        self.controller.set_active_tool("SELECT")
        self.controller.selection.select_node(piece_id, node_id)
        ok = self.controller.start_modal_transform(mode="MOVE", cursor_world=old_pos)
        if not ok:
            raise RuntimeError(f"start_modal_transform('MOVE') に失敗しました ({piece_id}/{node_id})")
        self._send_world(new_world_pos, is_move=True)
        self._send_world(new_world_pos, is_press=True)

    def convert_node_bezier(
        self,
        piece_id: str,
        node_id: str,
        *,
        kind: NodeKind = NodeKind.SMOOTH,
        in_handle: Optional[tuple[float, float]] = None,
        out_handle: Optional[tuple[float, float]] = None,
    ) -> None:
        """SelectTool と HUD 単一ノードカード（種別ボタン・ハンドル数値欄）でベジェ化する."""
        piece = self.doc.pieces[piece_id]
        node: Optional[Node] = None
        for path in piece.paths.values():
            for nd in path.nodes:
                if nd.id == node_id:
                    node = nd
                    break
        if node is None:
            raise KeyError(f"ノードが見つかりません: {piece_id}/{node_id}")

        self._focus_view_on_doc()
        self.controller.set_active_tool("SELECT")
        self.controller.selection.select_node(piece_id, node_id)

        layout = compute_hud_layout(*self.controller.screen_size)
        kind_field = {
            NodeKind.CORNER: "node_kind_corner",
            NodeKind.SMOOTH: "node_kind_smooth",
            NodeKind.AUTO: "node_kind_auto",
        }[kind]
        btn_rect = layout.card_fields.get(kind_field)
        if btn_rect is None:
            raise RuntimeError(f"HUD layout に '{kind_field}' フィールドが見つかりません")
        self._send_screen((btn_rect.x + btn_rect.w * 0.5, btn_rect.y + btn_rect.h * 0.5), is_press=True)

        def _edit_handle_field(f_name: str, val_m: float) -> None:
            f_rect = layout.card_fields.get(f_name)
            if f_rect is None:
                raise RuntimeError(f"HUD layout に '{f_name}' フィールドが見つかりません")
            self._send_screen((f_rect.x + f_rect.w * 0.5, f_rect.y + f_rect.h * 0.5), is_press=True)
            for _ in range(16):
                self._send_key("BACKSPACE")
            for ch in f"{float(val_m) * 100.0:.4f}":
                self._send_key(ch, unicode=ch)
            self._send_key("ENTER")

        if in_handle is not None:
            _edit_handle_field("node_in_handle_x", in_handle[0])
            _edit_handle_field("node_in_handle_y", in_handle[1])
        if out_handle is not None:
            _edit_handle_field("node_out_handle_x", out_handle[0])
            _edit_handle_field("node_out_handle_y", out_handle[1])
        self.controller.is_dirty = True

    def unfold_edge(self, edge_range: EdgeRange) -> Piece:
        """公式 unfold_selected を呼び出して対称展開する."""
        self.controller.selection.select_edge(edge_range)
        ok = self.controller.unfold_selected()
        if not ok:
            raise RuntimeError(f"unfold_selected が失敗しました ({edge_range})")
        return self.doc.pieces[edge_range.piece_id]

    def mirror_duplicate_edge(self, edge_range: EdgeRange) -> Piece:
        """公式 mirror_duplicate_selected を呼び出して辺対称の別ピースを複製作成する."""
        before = set(self.doc.pieces.keys())
        self.controller.selection.select_edge(edge_range)
        ok = self.controller.mirror_duplicate_selected()
        if not ok:
            raise RuntimeError(f"mirror_duplicate_selected が失敗しました ({edge_range})")
        diff = set(self.doc.pieces.keys()) - before
        if len(diff) != 1:
            raise RuntimeError(f"mirror_duplicate_selected の出力ピース数が不正です: {diff}")
        return self.doc.pieces[next(iter(diff))]

    def duplicate_piece(
        self,
        piece_id: str,
        *,
        mirror_horizontal: bool = False,
    ) -> Piece:
        """公式 duplicate_selected_pieces を呼び出してピースを複製する."""
        before = set(self.doc.pieces.keys())
        self.controller.selection.select_piece(piece_id)
        ok = self.controller.duplicate_selected_pieces(mirror_horizontal=mirror_horizontal)
        diff = set(self.doc.pieces.keys()) - before
        if not ok or len(diff) != 1:
            raise RuntimeError(f"duplicate_selected_pieces が失敗しました ({piece_id}, ok={ok}, diff={diff})")
        return self.doc.pieces[next(iter(diff))]

    def flip_piece(
        self,
        piece_id: str,
        *,
        direction: str = "HORIZONTAL",
    ) -> Piece:
        """公式 flip_selected_pieces を呼び出してピースを反転する."""
        self.controller.selection.select_piece(piece_id)
        ok = self.controller.flip_selected_pieces(direction=direction)
        if not ok:
            raise RuntimeError(f"flip_selected_pieces が失敗しました ({piece_id}, {direction})")
        return self.doc.pieces[piece_id]

    def translate_piece(
        self,
        piece_id: str,
        delta_xy: tuple[float, float],
    ) -> None:
        """公式モーダル移動 (MOVE) でピースを2Dキャンバス上で移動する."""
        self._focus_view_on_doc()
        self.controller.selection.select_piece(piece_id)
        origin = (0.0, 0.0)
        ok = self.controller.start_modal_transform(mode="MOVE", cursor_world=origin)
        if not ok:
            raise RuntimeError(f"start_modal_transform('MOVE') に失敗しました ({piece_id})")
        self._send_world(delta_xy, is_move=True)
        self._send_world(delta_xy, is_press=True)

    def rename_piece(self, piece_id: str, new_name: str) -> Piece:
        """公式HUDのインライン入力欄 (piece_name) 経由で Piece.name をリネームする."""
        self.set_piece_hud_field(piece_id, field_name="piece_name", value_text=new_name)
        return self.doc.pieces[piece_id]

    # ------------------------------------------------------------------
    # HUD カード経由の3D配置・シミュレーションパラメータ設定
    # ------------------------------------------------------------------
    def set_piece_target_bone(self, piece_id: str, bone_name: str) -> None:
        """HUDカード「Target Bone」クリック -> Pick Bone モードでターゲットボーンを設定する."""
        if bone_name not in self.bones:
            raise KeyError(f"存在しないボーン名です: {bone_name}")
        self.controller.selection.select_piece(piece_id)
        layout = compute_hud_layout(*self.controller.screen_size)
        rect = layout.card_fields.get("target_bone")
        if rect is None:
            raise RuntimeError("HUD layout に 'target_bone' フィールドが見つかりません")
        cx = rect.x + rect.w * 0.5
        cy = rect.y + rect.h * 0.5
        self._send_screen((cx, cy), is_press=True)
        if not self.controller.picking_bone:
            raise RuntimeError("HUD 'target_bone' クリック後も picking_bone が有効になりませんでした")
        self.controller.hovered_bone = bone_name
        self._send_screen((cx, cy), is_press=True)
        pl = self.doc.placements.get(piece_id)
        if pl is None or pl.target_bone != bone_name:
            raise RuntimeError(f"Pick Bone による target_bone 設定に失敗しました: expected={bone_name}")

    def set_piece_hud_field(
        self,
        piece_id: str,
        *,
        field_name: str,
        value_text: str,
    ) -> None:
        """HUDカードのインライン入力モード経由でピースの配置・解像度・レイヤー値を設定する."""
        self.controller.selection.select_piece(piece_id)
        layout = compute_hud_layout(*self.controller.screen_size)
        rect = layout.card_fields.get(field_name)
        if rect is None:
            raise RuntimeError(f"HUD layout に '{field_name}' フィールドが見つかりません")

        cx = rect.x + rect.w * 0.5
        cy = rect.y + rect.h * 0.5
        self._send_screen((cx, cy), is_press=True)
        if field_name in _SLIDER_PIECE_FIELDS:
            # スライダー対象項目は 3px 以内でのリリースでインライン直接入力モードへ遷移する
            self._send_screen((cx, cy), is_release=True)

        if self.controller.editing_field != field_name:
            raise RuntimeError(
                f"HUD '{field_name}' のインライン編集モードに遷移できませんでした "
                f"(editing_field={self.controller.editing_field})"
            )

        clear_count = max(len(self.controller.editing_buffer) + 2, 12)
        for _ in range(clear_count):
            self._send_key("BACKSPACE")
        for ch in value_text:
            self._send_key(ch, unicode=ch)
        self._send_key("ENTER")

    def configure_piece_placement(
        self,
        piece_id: str,
        *,
        target_bone: Optional[str] = None,
        bone_t: Optional[float] = None,
        bone_angle_deg: Optional[float] = None,
        surface_offset_cm: Optional[float] = None,
        pattern_up_angle_deg: Optional[float] = None,
        bone_tilt_deg: Optional[float] = None,
        target_edge_length_cm: Optional[float] = None,
        layer_id: Optional[int] = None,
        offset_3d_cm: Optional[tuple[float, float, float]] = None,
        euler_3d_deg: Optional[tuple[float, float, float]] = None,
    ) -> None:
        """公式HUDインライン編集を通じてピースの3D配置・メッシュ解像度・レイヤーを一括設定する."""
        if target_bone is not None:
            self.set_piece_target_bone(piece_id, target_bone)
        if bone_t is not None:
            self.set_piece_hud_field(piece_id, field_name="bone_t", value_text=f"{bone_t * 100.0:.1f}%")
        if bone_angle_deg is not None:
            self.set_piece_hud_field(piece_id, field_name="bone_angle_deg", value_text=f"{bone_angle_deg:.1f}")
        if surface_offset_cm is not None:
            self.set_piece_hud_field(piece_id, field_name="surface_offset", value_text=f"{surface_offset_cm:.2f}")
        if pattern_up_angle_deg is not None:
            self.set_piece_hud_field(piece_id, field_name="pattern_up_angle_deg", value_text=f"{pattern_up_angle_deg:.1f}")
        if bone_tilt_deg is not None:
            self.set_piece_hud_field(piece_id, field_name="bone_tilt_deg", value_text=f"{bone_tilt_deg:.1f}")
        if target_edge_length_cm is not None:
            self.set_piece_hud_field(piece_id, field_name="target_edge_length", value_text=f"{target_edge_length_cm:.2f}")
        if layer_id is not None:
            self.set_piece_hud_field(piece_id, field_name="layer_id", value_text=str(int(layer_id)))
        if offset_3d_cm is not None:
            for axis_field, val in zip(("offset_3d_x", "offset_3d_y", "offset_3d_z"), offset_3d_cm):
                self.set_piece_hud_field(piece_id, field_name=axis_field, value_text=f"{val:.2f}")
        if euler_3d_deg is not None:
            for axis_field, val in zip(("euler_3d_x", "euler_3d_y", "euler_3d_z"), euler_3d_deg):
                self.set_piece_hud_field(piece_id, field_name=axis_field, value_text=f"{val:.1f}")

    # ------------------------------------------------------------------
    # エッジレンジ・座標取得ヘルパー（レシピ作成用）
    # ------------------------------------------------------------------
    @staticmethod
    def find_outer_edge_range(piece: Piece, edge_index: int) -> EdgeRange:
        """ピース外周の i 番目辺に対応する EdgeRange を返す."""
        path = piece.paths[piece.outer_path_id]
        n = len(path.nodes)
        a = path.nodes[edge_index % n]
        b = path.nodes[(edge_index + 1) % n]
        return EdgeRange(
            piece_id=piece.id,
            path_id=path.id,
            start_node_id=a.id,
            end_node_id=b.id,
        )

    @staticmethod
    def find_edge_point_by_node_ids(
        piece: Piece,
        *,
        start_node_id: str,
        end_node_id: str,
        path_id: Optional[str] = None,
        t: float = 0.5,
    ) -> tuple[float, float]:
        """2つの隣接ノード間のセグメント上の指定比率点のワールド座標を返す."""
        pid = path_id or piece.outer_path_id
        path = piece.paths[pid]
        n = len(path.nodes)
        idx_map = {nd.id: i for i, nd in enumerate(path.nodes)}
        i0 = idx_map[start_node_id]
        i1 = idx_map[end_node_id]
        if i1 == (i0 + 1) % n:
            seg_idx = i0
            t_eval = float(t)
        elif i0 == (i1 + 1) % n:
            seg_idx = i1
            t_eval = 1.0 - float(t)
        else:
            raise ValueError(
                f"隣接していないノード間の辺評価が要求されました: piece={piece.name}, i0={i0}, i1={i1}, n={n}"
            )
        c0, c1, c2, c3 = path.get_segment_controls(seg_idx)
        p0 = np.array(c0, dtype=np.float64)
        p1 = np.array(c1, dtype=np.float64)
        p2 = np.array(c2, dtype=np.float64)
        p3 = np.array(c3, dtype=np.float64)
        u = 1.0 - t_eval
        pt = (u**3) * p0 + 3.0 * (u**2) * t_eval * p1 + 3.0 * u * (t_eval**2) * p2 + (t_eval**3) * p3
        if not np.all(np.isfinite(pt)):
            raise ValueError(f"非有限の辺評価点が得られました: piece={piece.name}, seg={seg_idx}, pt={pt}")
        return piece.transform.apply((float(pt[0]), float(pt[1])))

    @staticmethod
    def outer_edge_midpoint(piece: Piece, edge_index: int, *, t: float = 0.5) -> tuple[float, float]:
        """ピース外周の edge_index 番目辺の中点（または t 位置）ワールド座標を返す."""
        path = piece.paths[piece.outer_path_id]
        n = len(path.nodes)
        a = path.nodes[edge_index % n]
        b = path.nodes[(edge_index + 1) % n]
        return WorkflowRecorder.find_edge_point_by_node_ids(
            piece,
            start_node_id=a.id,
            end_node_id=b.id,
            path_id=path.id,
            t=t,
        )

    # ------------------------------------------------------------------
    # 工程スナップショット撮影
    # ------------------------------------------------------------------
    @property
    def next_step_index(self) -> int:
        """次に記録されるステップ番号（1始まり）を返す."""
        return len(self.steps) + 1

    def capture_step(
        self,
        *,
        phase: str,
        title: str,
        description: str,
        operations: Optional[list[str]] = None,
        custom_3d_image: Optional[Image.Image] = None,
        mesh_npz_path: str = "",
        metrics: Optional[dict[str, Any]] = None,
    ) -> WorkflowStep:
        """現時点の Document JSON / 編集状態、および必要に応じた 2D/3D 画像を記録する."""
        step_idx = len(self.steps) + 1
        rel_doc = f"steps/step_{step_idx:02d}_doc.json"
        (self.output_dir / rel_doc).write_text(self.doc.to_json(), encoding="utf-8")

        sel = self.controller.selection
        editor_state: dict[str, Any] = {
            "active_tool": str(self.controller.active_tool_name),
            "selected_piece_ids": sorted(sel.piece_ids),
            "selected_seam_ids": sorted(sel.seam_ids),
            "selected_node_ids": sorted(sel.node_ids),
            "selected_notch_ids": sorted(sel.notch_ids),
            "picking_bone": bool(self.controller.picking_bone),
        }

        rel_2d = ""
        rel_3d = ""
        if self.render_images:
            img_2d = render_pattern_editor_2d_image(
                self.doc,
                self.controller,
                width=self.image_width,
                height=self.image_height,
                auto_fit=True,
                title_override=f"{self.garment_name} | Step {step_idx:02d}: {title}",
            )
            if custom_3d_image is not None:
                img_3d = custom_3d_image
            else:
                img_3d = render_3d_preview_from_document(
                    self.doc,
                    bones=self.bones,
                    collider_tris=self.collider_tris,
                    width=self.image_width,
                    height=self.image_height,
                    camera_pos=self._camera_pos,
                    camera_target=self._camera_target,
                )

            rel_2d = f"frames/step_{step_idx:02d}_2d.png"
            rel_3d = f"frames/step_{step_idx:02d}_3d.png"
            img_2d.save(self.output_dir / rel_2d)
            img_3d.save(self.output_dir / rel_3d)

        merged_metrics: dict[str, Any] = {
            "pieces": len(self.doc.pieces),
            "seams": len(self.doc.seams),
            "notches": len(self.doc.notches),
        }
        if metrics:
            merged_metrics.update(metrics)

        step = WorkflowStep(
            index=step_idx,
            garment=self.garment_id,
            phase=phase,
            title=title,
            description=description,
            operations=list(operations or []),
            image_2d_path=rel_2d,
            image_3d_path=rel_3d,
            doc_json_path=rel_doc,
            mesh_npz_path=mesh_npz_path,
            editor_state=editor_state,
            metrics=merged_metrics,
            gap_ids=list(self._pending_gap_ids),
        )
        self._pending_gap_ids.clear()
        self.steps.append(step)
        return step

    def build_result(
        self,
        *,
        summary: Optional[dict[str, Any]] = None,
        apng_path: str = "",
        blend_path: str = "",
    ) -> GarmentWorkflowResult:
        """最終 Document JSON を保存し、GarmentWorkflowResult を構築して返す."""
        doc_path = self.output_dir / f"{self.garment_id}_document.json"
        doc_path.write_text(self.doc.to_json(), encoding="utf-8")
        return GarmentWorkflowResult(
            garment_id=self.garment_id,
            garment_name=self.garment_name,
            output_dir=str(self.output_dir),
            document=self.doc,
            steps=list(self.steps),
            gaps=list(self.gaps),
            summary=dict(summary or {}),
            doc_json_path=doc_path.name,
            apng_path=apng_path,
            blend_path=blend_path,
        )
