# -*- coding: utf-8 -*-
"""型紙エディタの描画コマンド生成モジュール (Blender非依存)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from .cards import format_selection_card_lines
from .document import Document, NodeKind, NotchKind, NotchSnapKind, PathRole, SeamRouting
from .editor import EditorController
from .placement import is_seam_likely_twisted_3d
from .session import EdgePointPreviewState, NotchPreviewState
from .symmetry import SymmetryMode, find_link_for_piece, resolve_selection_symmetry_ui_state
from .geometry import (
    build_arc_table,
    evaluate_cubic,
    point_at_arc_length,
    arc_length_at_t,
)
from .layout import compute_hud_layout
from .strings import get_tool_guide, get_tool_name
from .theme import DEFAULT_THEME, ColorRGBA, ThemeColors
from .transform_ops import summarize_multi_node_info
from .units import format_cm
from ..i18n import trans


def _estimate_hud_text_width(text: str, *, font_size: int = 11) -> float:
    """ASCII/全角混在テキストのHUD表示幅(px)を概算する."""
    return sum((font_size * 0.58 if ord(ch) < 128 else font_size * 1.05) for ch in text)


def _truncate_hud_text_to_width(text: str, *, max_width: float, font_size: int = 11) -> str:
    """推定表示幅が max_width を超える場合に末尾 '...' で切り詰める."""
    if _estimate_hud_text_width(text, font_size=font_size) <= max_width:
        return text
    ellipsis = "..."
    ell_w = _estimate_hud_text_width(ellipsis, font_size=font_size)
    avail = max(0.0, max_width - ell_w)
    cur = 0.0
    chars: list[str] = []
    for ch in text:
        w = font_size * (0.58 if ord(ch) < 128 else 1.05)
        if cur + w > avail:
            break
        cur += w
        chars.append(ch)
    return "".join(chars) + ellipsis


class DrawCommandKind(str, Enum):
    """描画コマンド種別."""
    LINE = "LINE"
    POLYLINE = "POLYLINE"
    POLYGON = "POLYGON"
    CIRCLE = "CIRCLE"
    RECT = "RECT"
    TEXT = "TEXT"
    IMAGE = "IMAGE"


@dataclass
class DrawCommand:
    """単一の2D描画コマンド (スクリーンピクセル座標系)."""
    kind: DrawCommandKind
    color: ColorRGBA
    points: list[tuple[float, float]] = field(default_factory=list)
    width: float = 1.0
    radius: float = 4.0
    filled: bool = True
    text: str = ""
    font_size: int = 12
    image_path: str = ""


def _compute_notch_shape_local(
    ctrls: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]],
    t: float,
    *,
    kind: NotchKind,
    depth: float,
    width: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], list[tuple[float, float]]]:
    """ノッチのローカル座標・接線・内向き法線・形状頂点列を算出する."""
    c0, c1, c2, c3 = ctrls
    clamped_t = max(0.0, min(1.0, t))
    p_loc = evaluate_cubic(c0, c1, c2, c3, clamped_t)

    dt = 0.001
    if clamped_t + dt <= 1.0:
        p_forward = evaluate_cubic(c0, c1, c2, c3, clamped_t + dt)
        tx, ty = p_forward[0] - p_loc[0], p_forward[1] - p_loc[1]
    else:
        p_backward = evaluate_cubic(c0, c1, c2, c3, clamped_t - dt)
        tx, ty = p_loc[0] - p_backward[0], p_loc[1] - p_backward[1]

    t_len = math.hypot(tx, ty)
    if t_len > 1e-6:
        tx /= t_len
        ty /= t_len
    else:
        tx, ty = 1.0, 0.0

    # 反時計回り（CCW）外周における内向き法線: (-ty, tx)
    nx, ny = -ty, tx
    hw = width * 0.5

    if kind == NotchKind.SLIT:
        shape_loc = [p_loc, (p_loc[0] + nx * depth, p_loc[1] + ny * depth)]
    elif kind == NotchKind.U:
        shape_loc = [
            (p_loc[0] - tx * hw, p_loc[1] - ty * hw),
            (p_loc[0] - tx * hw + nx * depth, p_loc[1] - ty * hw + ny * depth),
            (p_loc[0] + tx * hw + nx * depth, p_loc[1] + ty * hw + ny * depth),
            (p_loc[0] + tx * hw, p_loc[1] + ty * hw),
        ]
    else:  # NotchKind.V
        shape_loc = [
            (p_loc[0] - tx * hw, p_loc[1] - ty * hw),
            (p_loc[0] + nx * depth, p_loc[1] + ny * depth),
            (p_loc[0] + tx * hw, p_loc[1] + ty * hw),
        ]

    return (p_loc, (tx, ty), (nx, ny), shape_loc)


def _should_skip_dim_subsegment(
    edge_pv: Optional[EdgePointPreviewState],
    *,
    is_pv_seg: bool,
    t_start: float,
    t_end: float,
) -> bool:
    """辺上プレビュー（ノッチ・分割）と重複する通常分割区間寸法テキストをスキップすべきか判定する."""
    if not is_pv_seg or edge_pv is None:
        return False
    if getattr(edge_pv, "target_kind", "NOTCH") == "SPLIT":
        return True
    eps = 1e-4
    if edge_pv.mode == "CREATE" and edge_pv.existing_notch_id is None:
        return (
            abs(t_start - edge_pv.left_t_range[0]) < eps
            and abs(t_end - edge_pv.right_t_range[1]) < eps
        )
    # MOVE モードおよび EXISTING ハイライト時: プレビュー側が左右両区間長を描画するため両方抑止
    match_left = (
        abs(t_start - edge_pv.left_t_range[0]) < eps
        and abs(t_end - edge_pv.left_t_range[1]) < eps
    )
    match_right = (
        abs(t_start - edge_pv.right_t_range[0]) < eps
        and abs(t_end - edge_pv.right_t_range[1]) < eps
    )
    return match_left or match_right


def _append_edge_preview_commands(
    commands: list[DrawCommand],
    controller: EditorController,
    *,
    theme: ThemeColors,
) -> None:
    """ノッチ追加・移動および辺分割中のプレビュー形状・スナップ種別・左右分割弧長テキストを描画する."""
    pv = getattr(controller, "edge_preview", None)
    if pv is None:
        pv = getattr(controller, "notch_preview", None)
    if pv is None:
        return

    doc = controller.doc
    view = controller.view
    piece = doc.pieces.get(pv.piece_id)
    if not piece:
        return
    path = piece.paths.get(pv.path_id)
    if not path or len(path.nodes) < 2:
        return

    n_nodes = len(path.nodes)
    num_segs = n_nodes if path.closed else n_nodes - 1
    seg_idx = next((i for i in range(num_segs) if path.nodes[i].id == pv.segment_start_id), None)
    if seg_idx is None:
        return

    is_split_pv = (getattr(pv, "target_kind", "NOTCH") == "SPLIT")
    ctrls = path.get_segment_controls(seg_idx)
    table = build_arc_table(*ctrls)
    p_loc, _, (nx, ny), shape_loc = _compute_notch_shape_local(
        ctrls,
        pv.t,
        kind=pv.kind,
        depth=pv.depth,
        width=pv.width,
    )

    color_map = {
        NotchSnapKind.MIDPOINT: theme.notch_snap_midpoint,
        NotchSnapKind.CLIPBOARD: theme.notch_snap_reference,
        NotchSnapKind.SEAM_PARTNER: theme.notch_snap_reference,
        NotchSnapKind.EXISTING: theme.notch if is_split_pv else theme.notch_selected,
    }
    default_col = theme.split_preview if is_split_pv else theme.notch_preview
    accent_col = color_map.get(pv.snap_kind, default_col)

    s_base = view.world_to_screen(piece.transform.transform_point(p_loc))
    s_tip = view.world_to_screen(
        piece.transform.transform_point((p_loc[0] + nx * pv.depth, p_loc[1] + ny * pv.depth))
    )

    if is_split_pv:
        # 辺に直交する法線方向ガイド線（±8px）＋頂点ドット＋強調リング
        ndx = s_tip[0] - s_base[0]
        ndy = s_tip[1] - s_base[1]
        nlen = math.hypot(ndx, ndy)
        if nlen > 1e-6:
            unx, uny = ndx / nlen, ndy / nlen
        else:
            unx, uny = 0.0, 1.0
        commands.append(DrawCommand(
            kind=DrawCommandKind.LINE,
            color=accent_col,
            points=[
                (s_base[0] - unx * 8.0, s_base[1] - uny * 8.0),
                (s_base[0] + unx * 8.0, s_base[1] + uny * 8.0),
            ],
            width=2.0,
        ))
        commands.append(DrawCommand(
            kind=DrawCommandKind.CIRCLE,
            color=accent_col,
            points=[s_base],
            radius=4.5,
            filled=True,
        ))
        commands.append(DrawCommand(
            kind=DrawCommandKind.CIRCLE,
            color=accent_col,
            points=[s_base],
            radius=7.5,
            filled=False,
            width=1.8,
        ))
    elif pv.mode == "CREATE":
        if pv.existing_notch_id is not None:
            commands.append(DrawCommand(
                kind=DrawCommandKind.CIRCLE,
                color=theme.notch_selected,
                points=[s_base],
                radius=6.0,
                filled=False,
                width=2.0,
            ))
        else:
            s_shape_pts = [view.world_to_screen(piece.transform.transform_point(pt)) for pt in shape_loc]
            commands.append(DrawCommand(
                kind=DrawCommandKind.POLYLINE,
                color=accent_col,
                points=s_shape_pts,
                width=2.2,
            ))
            commands.append(DrawCommand(
                kind=DrawCommandKind.CIRCLE,
                color=accent_col,
                points=[s_base],
                radius=3.5,
                filled=True,
            ))
    else:  # "MOVE"
        commands.append(DrawCommand(
            kind=DrawCommandKind.CIRCLE,
            color=accent_col,
            points=[s_base],
            radius=5.5,
            filled=False,
            width=2.0,
        ))

    # スナップ種別バッジ（基準点から外向きに14pxオフセット）
    badge_text = ""
    if pv.snap_kind == NotchSnapKind.EXISTING:
        badge_text = trans("Notch") if is_split_pv else trans("Select")
    elif pv.snap_kind == NotchSnapKind.MIDPOINT:
        badge_text = trans("Mid")
    elif pv.snap_kind == NotchSnapKind.CLIPBOARD:
        badge_text = f"{trans('Clip')} ({format_cm(pv.ref_length)})" if pv.ref_length is not None else trans("Clip")
    elif pv.snap_kind == NotchSnapKind.SEAM_PARTNER:
        badge_text = f"{trans('Seam')} ({format_cm(pv.ref_length)})" if pv.ref_length is not None else trans("Seam")
    elif pv.snap_kind == NotchSnapKind.FREE:
        badge_text = trans("Free")

    if badge_text:
        ox = s_base[0] - s_tip[0]
        oy = s_base[1] - s_tip[1]
        olen = math.hypot(ox, oy)
        if olen > 1e-6:
            ox /= olen
            oy /= olen
        else:
            ox, oy = 0.0, 1.0
        commands.append(DrawCommand(
            kind=DrawCommandKind.TEXT,
            color=accent_col,
            points=[(s_base[0] + ox * 14.0, s_base[1] + oy * 14.0)],
            text=badge_text,
            font_size=10,
        ))

    # 左右分割区間の実寸弧長テキスト
    text_col = (
        accent_col
        if pv.snap_kind in (NotchSnapKind.MIDPOINT, NotchSnapKind.CLIPBOARD, NotchSnapKind.SEAM_PARTNER)
        else theme.notch_preview_text
    )
    for t_range, sub_len in ((pv.left_t_range, pv.split_left_len), (pv.right_t_range, pv.split_right_len)):
        if sub_len <= 0.0005:
            continue
        s0 = arc_length_at_t(table, t_range[0])
        s1 = arc_length_at_t(table, t_range[1])
        pt_mid, _ = point_at_arc_length(table, 0.5 * (s0 + s1))
        s_mid = view.world_to_screen(piece.transform.transform_point(pt_mid))
        commands.append(DrawCommand(
            kind=DrawCommandKind.TEXT,
            color=text_col,
            points=[(s_mid[0] + 4.0, s_mid[1] + 4.0)],
            text=format_cm(sub_len),
            font_size=11,
        ))


def _append_transform_session_commands(
    commands: list[DrawCommand],
    controller: EditorController,
    *,
    sw: int,
    sh: int,
    theme: ThemeColors,
) -> None:
    """モーダル変形 (G / R / S) 中の軸/法線ガイドライン・ピボット・ラバーバンド線を描画する."""
    session = getattr(controller, "transform_session", None)
    if session is None:
        return

    view = controller.view
    ref_world = session.snap_reference_world or session.snapshot.pivot_world
    ref_scr = view.world_to_screen(ref_world)

    if session.axis_lock == "X":
        axis_x_col = getattr(theme, "origin_axis_x", (0.95, 0.35, 0.35, 0.8))
        commands.append(DrawCommand(
            kind=DrawCommandKind.LINE,
            color=axis_x_col,
            points=[(0.0, ref_scr[1]), (float(sw), ref_scr[1])],
            width=1.5,
        ))
    elif session.axis_lock == "Y":
        axis_y_col = getattr(theme, "origin_axis_y", (0.35, 0.90, 0.40, 0.8))
        commands.append(DrawCommand(
            kind=DrawCommandKind.LINE,
            color=axis_y_col,
            points=[(ref_scr[0], 0.0), (ref_scr[0], float(sh))],
            width=1.5,
        ))
    elif session.axis_lock in ("NORMAL", "NORMAL_ACTIVE") and session.snapshot.active_edge_normal is not None:
        nx, ny = session.snapshot.active_edge_normal
        span_w = max(float(sw), float(sh), 800.0) / max(view.zoom, 1e-3)
        p_neg = view.world_to_screen((ref_world[0] - nx * span_w, ref_world[1] - ny * span_w))
        p_pos = view.world_to_screen((ref_world[0] + nx * span_w, ref_world[1] + ny * span_w))
        commands.append(DrawCommand(
            kind=DrawCommandKind.LINE,
            color=(0.25, 0.88, 0.95, 0.85),
            points=[p_neg, p_pos],
            width=1.5,
        ))

    if session.mode in ("ROTATE", "SCALE"):
        p_scr = view.world_to_screen(session.snapshot.pivot_world)
        c_scr = view.world_to_screen(session.current_cursor_world)
        accent_col = (1.0, 0.85, 0.25, 0.95)
        commands.append(DrawCommand(
            kind=DrawCommandKind.CIRCLE,
            color=accent_col,
            points=[p_scr],
            radius=5.0,
            filled=True,
        ))
        commands.append(DrawCommand(
            kind=DrawCommandKind.LINE,
            color=(1.0, 0.85, 0.25, 0.75),
            points=[p_scr, c_scr],
            width=1.2,
        ))


def _append_align_buttons_commands(
    commands: list[DrawCommand],
    card_fields: dict[str, Any],
    *,
    theme: ThemeColors,
) -> None:
    """複数頂点整列カード用の [Min][Ctr][Avg][Max] ボタングループを描画する."""
    mode_labels = (
        ("min", "Min"),
        ("center", "Ctr"),
        ("avg", "Avg"),
        ("max", "Max"),
    )
    for axis_k in ("x", "y"):
        for mode_k, btn_text in mode_labels:
            key = f"align_{axis_k}_{mode_k}"
            f_rect = card_fields.get(key)
            if not f_rect:
                continue
            commands.append(DrawCommand(
                kind=DrawCommandKind.RECT,
                color=(0.22, 0.25, 0.30, 0.90),
                points=[(f_rect.x, f_rect.y), (f_rect.right, f_rect.top)],
                filled=True,
            ))
            commands.append(DrawCommand(
                kind=DrawCommandKind.RECT,
                color=(0.38, 0.45, 0.55, 0.95),
                points=[(f_rect.x, f_rect.y), (f_rect.right, f_rect.top)],
                filled=False,
                width=1.0,
            ))
            commands.append(DrawCommand(
                kind=DrawCommandKind.TEXT,
                color=theme.hud_text,
                points=[(f_rect.x + 5.0, f_rect.y + 3.0)],
                text=btn_text,
                font_size=10,
            ))


def _append_node_kind_buttons_commands(
    commands: list[DrawCommand],
    card_fields: dict[str, Any],
    *,
    active_kind: NodeKind,
    theme: ThemeColors,
) -> None:
    """単一頂点選択カード用の [Corner][Smooth][Auto] 種別切替ボタングループを描画する."""
    kind_buttons = (
        (NodeKind.CORNER, "corner", trans("Corner")),
        (NodeKind.SMOOTH, "smooth", trans("Smooth")),
        (NodeKind.AUTO, "auto", trans("Auto")),
    )
    for kind_enum, key_suffix, btn_text in kind_buttons:
        f_rect = card_fields.get(f"node_kind_{key_suffix}")
        if not f_rect:
            continue
        is_active = (kind_enum == active_kind)
        bg_col = (0.22, 0.45, 0.58, 0.95) if is_active else (0.22, 0.25, 0.30, 0.90)
        bd_col = (0.35, 0.85, 1.0, 1.0) if is_active else (0.38, 0.45, 0.55, 0.95)
        commands.append(DrawCommand(
            kind=DrawCommandKind.RECT,
            color=bg_col,
            points=[(f_rect.x, f_rect.y), (f_rect.right, f_rect.top)],
            filled=True,
        ))
        commands.append(DrawCommand(
            kind=DrawCommandKind.RECT,
            color=bd_col,
            points=[(f_rect.x, f_rect.y), (f_rect.right, f_rect.top)],
            filled=False,
            width=1.2 if is_active else 1.0,
        ))
        commands.append(DrawCommand(
            kind=DrawCommandKind.TEXT,
            color=theme.hud_text,
            points=[(f_rect.x + 6.0, f_rect.y + 3.0)],
            text=btn_text,
            font_size=10,
        ))


def _append_piece_symmetry_buttons_commands(
    commands: list[DrawCommand],
    card_fields: dict[str, Any],
    *,
    doc: Document,
    piece_ids: list[str],
    theme: ThemeColors,
) -> None:
    """ピース選択カード用の対称リンクアクション・トグルボタングループを描画する."""
    def _draw_btn(rect: Any, label: str, *, active: bool = False, danger: bool = False) -> None:
        if danger:
            bg = (0.42, 0.22, 0.24, 0.92)
            bd = (0.80, 0.40, 0.42, 0.95)
        elif active:
            bg = (0.22, 0.45, 0.58, 0.95)
            bd = (0.35, 0.85, 1.0, 1.0)
        else:
            bg = (0.22, 0.25, 0.30, 0.90)
            bd = (0.38, 0.45, 0.55, 0.95)
        commands.append(DrawCommand(
            kind=DrawCommandKind.RECT,
            color=bg,
            points=[(rect.x, rect.y), (rect.right, rect.top)],
            filled=True,
        ))
        commands.append(DrawCommand(
            kind=DrawCommandKind.RECT,
            color=bd,
            points=[(rect.x, rect.y), (rect.right, rect.top)],
            filled=False,
            width=1.2 if active else 1.0,
        ))
        commands.append(DrawCommand(
            kind=DrawCommandKind.TEXT,
            color=theme.hud_text,
            points=[(rect.x + 5.0, rect.y + 3.0)],
            text=label,
            font_size=10,
        ))

    ui_state, active_link = resolve_selection_symmetry_ui_state(doc, piece_ids)
    if ui_state == "CAN_DUP":
        r_l = card_fields.get("piece_sym_action_left")
        r_r = card_fields.get("piece_sym_action_right")
        if r_l:
            _draw_btn(r_l, trans("Sym Dup LR"))
        if r_r:
            _draw_btn(r_r, trans("Sym Dup FB"))
        return
    if ui_state == "CAN_LINK":
        r_l = card_fields.get("piece_sym_action_left")
        r_r = card_fields.get("piece_sym_action_right")
        if r_l:
            _draw_btn(r_l, trans("Link LR"))
        if r_r:
            _draw_btn(r_r, trans("Link FB"))
        return

    if ui_state == "LINKED" and active_link is not None:
        r_un = card_fields.get("piece_sym_unlink")
        if r_un:
            _draw_btn(r_un, trans("Unlink"), danger=True)
        for key_suffix, flag_attr, lbl in (
            ("shape", "sync_shape", trans("Shape")),
            ("placement", "sync_placement", trans("3D")),
            ("seams", "sync_seams", trans("Seam")),
        ):
            r_tog = card_fields.get(f"piece_sym_sync_{key_suffix}")
            if r_tog:
                _draw_btn(r_tog, lbl, active=bool(getattr(active_link, flag_attr)))


def build_render_commands(
    doc: Document,
    controller: EditorController,
    *,
    screen_size: tuple[int, int],
    theme: Optional[ThemeColors] = None,
) -> list[DrawCommand]:
    """エディタの全可視要素（グリッド、ピース、輪郭、ノード、縫合、HUD）の描画コマンド列を構築して返す."""
    th = theme or DEFAULT_THEME
    view = controller.view
    sw, sh = screen_size
    commands: list[DrawCommand] = []

    # 0.5. 参考下絵画像（Reference Image）の描画（不透明度が高くてもグリッドが見えるよう最背面に配置）
    ref_corners: Optional[list[tuple[float, float]]] = None
    if doc.reference_image and doc.reference_image.visible and doc.reference_image.image_path:
        ref_img = doc.reference_image
        rx, ry = ref_img.offset
        rw = max(0.01, float(ref_img.width))
        aspect = max(1e-4, float(getattr(ref_img, "aspect_ratio", 1.0)))
        rh = rw * aspect
        # 4隅のワールド座標（左下・右下・右上・左上）
        c_p0 = view.world_to_screen((rx, ry))
        c_p1 = view.world_to_screen((rx + rw, ry))
        c_p2 = view.world_to_screen((rx + rw, ry + rh))
        c_p3 = view.world_to_screen((rx, ry + rh))
        ref_corners = [c_p0, c_p1, c_p2, c_p3]
        alpha = max(0.0, min(1.0, float(ref_img.opacity)))
        img_col: ColorRGBA = (1.0, 1.0, 1.0, alpha)
        commands.append(DrawCommand(
            kind=DrawCommandKind.IMAGE,
            color=img_col,
            points=ref_corners,
            image_path=ref_img.image_path,
        ))

    # 1. グリッド線の生成
    # 画面四隅のワールド座標を逆算
    w_min_x, w_min_y = view.screen_to_world((0.0, 0.0))
    w_max_x, w_max_y = view.screen_to_world((float(sw), float(sh)))
    w_left, w_right = min(w_min_x, w_max_x), max(w_min_x, w_max_x)
    w_bottom, w_top = min(w_min_y, w_max_y), max(w_min_y, w_max_y)

    grid_step = 0.05  # 5cm刻み
    if view.zoom < 300.0:
        grid_step = 0.1  # ズームアウト時は10cm
    elif view.zoom > 3000.0:
        grid_step = 0.01  # ズームイン時は1cm

    start_x = math.floor(w_left / grid_step) * grid_step
    end_x = math.ceil(w_right / grid_step) * grid_step
    x_val = start_x
    while x_val <= end_x:
        s_p0 = view.world_to_screen((x_val, w_bottom))
        s_p1 = view.world_to_screen((x_val, w_top))
        is_major = abs(round(x_val / (grid_step * 2.0)) * (grid_step * 2.0) - x_val) < 1e-5
        col = th.grid_major if is_major else th.grid_minor
        commands.append(DrawCommand(
            kind=DrawCommandKind.LINE,
            color=col,
            points=[s_p0, s_p1],
            width=1.0,
        ))
        x_val += grid_step

    start_y = math.floor(w_bottom / grid_step) * grid_step
    end_y = math.ceil(w_top / grid_step) * grid_step
    y_val = start_y
    while y_val <= end_y:
        s_p0 = view.world_to_screen((w_left, y_val))
        s_p1 = view.world_to_screen((w_right, y_val))
        is_major = abs(round(y_val / (grid_step * 2.0)) * (grid_step * 2.0) - y_val) < 1e-5
        col = th.grid_major if is_major else th.grid_minor
        commands.append(DrawCommand(
            kind=DrawCommandKind.LINE,
            color=col,
            points=[s_p0, s_p1],
            width=1.0,
        ))
        y_val += grid_step

    # 1.5. 参考下絵画像の枠線（グリッドの上に表示して境界を視認可能にする）
    if ref_corners is not None:
        commands.append(DrawCommand(
            kind=DrawCommandKind.POLYLINE,
            color=(0.4, 0.7, 1.0, 0.4),
            points=[ref_corners[0], ref_corners[1], ref_corners[2], ref_corners[3], ref_corners[0]],
            width=1.0,
        ))

    # 2. ピースの面塗りつぶし・輪郭線・ノード
    linked_partner_ids: set[str] = set()
    for sel_pid in controller.selection.piece_ids:
        lk = find_link_for_piece(doc, sel_pid)
        if lk is not None:
            partner_id = lk.other_piece_id(sel_pid)
            if partner_id and partner_id not in controller.selection.piece_ids:
                linked_partner_ids.add(partner_id)

    for piece_id, piece in doc.pieces.items():
        is_piece_selected = controller.selection.is_piece_selected(piece_id)
        is_linked_partner = piece_id in linked_partner_ids
        if is_piece_selected:
            fill_col = th.piece_fill_selected
            outline_col = th.piece_outline_selected
        elif is_linked_partner:
            fill_col = th.piece_fill_linked
            outline_col = th.piece_outline_linked
        else:
            fill_col = th.piece_fill
            outline_col = th.piece_outline

        # ピース外周のポリゴン塗りつぶし (ベジェ曲線サンプリング対応)
        outer_path = piece.paths.get(piece.outer_path_id)
        if outer_path and len(outer_path.nodes) >= 3:
            sampled_outline = outer_path.sample_outline_points(steps_per_segment=16)
            s_poly_pts: list[tuple[float, float]] = []
            for loc_pt in sampled_outline:
                w_pt = piece.transform.transform_point(loc_pt)
                s_poly_pts.append(view.world_to_screen(w_pt))
            commands.append(DrawCommand(
                kind=DrawCommandKind.POLYGON,
                color=fill_col,
                points=s_poly_pts,
                filled=True,
            ))

            piece_lk = find_link_for_piece(doc, piece_id)
            if piece_lk is not None and sampled_outline:
                xs_lk = [pt[0] for pt in sampled_outline]
                ys_lk = [pt[1] for pt in sampled_outline]
                cx_lk = sum(xs_lk) / len(xs_lk)
                cy_lk = sum(ys_lk) / len(ys_lk)
                s_badge = view.world_to_screen(piece.transform.transform_point((cx_lk, cy_lk)))
                badge_txt = "[LR]" if piece_lk.mode == SymmetryMode.MIRROR_LR else "[FB]"
                commands.append(DrawCommand(
                    kind=DrawCommandKind.TEXT,
                    color=th.piece_outline_linked,
                    points=[(s_badge[0] + 6.0, s_badge[1] + 6.0)],
                    text=badge_txt,
                    font_size=10,
                ))

            # ボーン追従配置ピースには2D上の「ボーン上方向 (+ez)」矢印インジケーターを描画
            pl = doc.placements.get(piece.id)
            if pl and pl.target_bone and sampled_outline:
                xs = [pt[0] for pt in sampled_outline]
                ys = [pt[1] for pt in sampled_outline]
                cx_loc = sum(xs) / len(xs)
                cy_loc = sum(ys) / len(ys)
                span_min = min(max(xs) - min(xs), max(ys) - min(ys))
                arrow_len = max(0.02, min(0.06, 0.3 * span_min))
                phi = math.radians(pl.pattern_up_angle_deg)
                dir_x = math.sin(phi)
                dir_y = math.cos(phi)
                tip_loc = (cx_loc + dir_x * arrow_len, cy_loc + dir_y * arrow_len)
                s_center = view.world_to_screen(piece.transform.transform_point((cx_loc, cy_loc)))
                s_tip = view.world_to_screen(piece.transform.transform_point(tip_loc))
                up_col = (0.3, 1.0, 0.5, 0.9)
                commands.append(DrawCommand(
                    kind=DrawCommandKind.LINE,
                    color=up_col,
                    points=[s_center, s_tip],
                    width=2.0,
                ))
                head_len = arrow_len * 0.35
                for ang_off in (2.5, -2.5):
                    hx = dir_x * math.cos(ang_off) - dir_y * math.sin(ang_off)
                    hy = dir_x * math.sin(ang_off) + dir_y * math.cos(ang_off)
                    head_pt = (tip_loc[0] + hx * head_len, tip_loc[1] + hy * head_len)
                    s_head = view.world_to_screen(piece.transform.transform_point(head_pt))
                    commands.append(DrawCommand(
                        kind=DrawCommandKind.LINE,
                        color=up_col,
                        points=[s_tip, s_head],
                        width=2.0,
                    ))

        # パス輪郭線・穴領域および内部線（ベジェ曲線の分割サンプリング）
        for path_id, path in piece.paths.items():
            n_nodes = len(path.nodes)
            if n_nodes < 2:
                continue

            is_hole = (path.role == PathRole.HOLE)
            is_internal = (path.role == PathRole.INTERNAL)
            if is_hole:
                line_col = (1.0, 0.45, 0.35, 1.0) if is_piece_selected else (0.95, 0.3, 0.3, 0.9)
                line_w = 2.2 if is_piece_selected else 1.6
                if path.closed and n_nodes >= 3:
                    hole_world_pts = path.sample_outline_points(steps_per_segment=12)
                    if len(hole_world_pts) >= 3:
                        s_hole_pts = [
                            view.world_to_screen(piece.transform.transform_point(pt))
                            for pt in hole_world_pts
                        ]
                        commands.append(DrawCommand(
                            kind=DrawCommandKind.POLYGON,
                            color=(0.9, 0.25, 0.25, 0.14),
                            points=s_hole_pts,
                            filled=True,
                        ))
            elif is_internal:
                line_col = th.internal_line_selected if is_piece_selected else th.internal_line
                line_w = 1.8 if is_piece_selected else 1.2
            else:
                line_col = outline_col
                line_w = 2.5 if is_piece_selected else 1.5

            num_segs = n_nodes if path.closed else n_nodes - 1
            for i in range(num_segs):
                n0 = path.nodes[i]
                n1 = path.nodes[(i + 1) % n_nodes]
                ctrls = path.get_segment_controls(i)
                table = build_arc_table(*ctrls)

                s_seg_pts: list[tuple[float, float]] = []
                for pt in table.points:
                    w_pt = piece.transform.transform_point(pt)
                    s_seg_pts.append(view.world_to_screen(w_pt))

                is_edge_sel = controller.selection.is_edge_selected(
                    piece.id, path.id, start_node_id=n0.id, end_node_id=n1.id
                )
                seg_col = th.edge_selected if is_edge_sel else line_col
                seg_w = 3.5 if is_edge_sel else line_w

                commands.append(DrawCommand(
                    kind=DrawCommandKind.POLYLINE,
                    color=seg_col,
                    points=s_seg_pts,
                    width=seg_w,
                ))

                # 寸法線テキスト（Lキーでトグル、5mm以上のセグメント/部分区間に表示）
                edge_pv = getattr(controller, "edge_preview", None)
                if edge_pv is None:
                    edge_pv = getattr(controller, "notch_preview", None)
                is_pv_seg = (
                    edge_pv is not None
                    and edge_pv.piece_id == piece.id
                    and edge_pv.path_id == path.id
                    and edge_pv.segment_start_id == n0.id
                    and (not is_internal or getattr(edge_pv, "target_kind", "NOTCH") == "SPLIT")
                )
                if getattr(controller, "show_lengths", True) and table.total_length > 0.005:
                    bps = doc.get_segment_notch_breakpoints(piece.id, n0.id, path_id=path.id) if not is_internal else [0.0, 1.0]
                    if len(bps) > 2:
                        for k in range(len(bps) - 1):
                            t_start = bps[k]
                            t_end = bps[k + 1]
                            if _should_skip_dim_subsegment(
                                edge_pv,
                                is_pv_seg=is_pv_seg,
                                t_start=t_start,
                                t_end=t_end,
                            ):
                                continue
                            s_start = arc_length_at_t(table, t_start)
                            s_end = arc_length_at_t(table, t_end)
                            sub_len = abs(s_end - s_start)
                            if sub_len > 0.005:
                                t_mid = (t_start + t_end) * 0.5
                                pt_mid = evaluate_cubic(ctrls[0], ctrls[1], ctrls[2], ctrls[3], t_mid)
                                w_mid = piece.transform.transform_point(pt_mid)
                                s_mid = view.world_to_screen(w_mid)
                                commands.append(DrawCommand(
                                    kind=DrawCommandKind.TEXT,
                                    color=th.dimension_text,
                                    points=[(s_mid[0] + 4.0, s_mid[1] + 4.0)],
                                    text=format_cm(sub_len),
                                    font_size=10,
                                ))
                    elif not is_pv_seg:
                        mid_pt, _ = point_at_arc_length(table, table.total_length * 0.5)
                        w_mid = piece.transform.transform_point(mid_pt)
                        s_mid = view.world_to_screen(w_mid)
                        len_str = format_cm(table.total_length)
                        commands.append(DrawCommand(
                            kind=DrawCommandKind.TEXT,
                            color=th.dimension_text,
                            points=[(s_mid[0] + 4.0, s_mid[1] + 4.0)],
                            text=len_str,
                            font_size=10,
                        ))

            # ノード描画
            for nd in path.nodes:
                w_pt = piece.transform.transform_point(nd.position)
                s_pt = view.world_to_screen(w_pt)
                is_node_sel = controller.selection.is_node_selected(nd.id)

                if is_internal:
                    node_col = th.node_selected if is_node_sel else th.internal_line
                    node_rad = 4.0 if is_node_sel else 2.5
                else:
                    if is_node_sel:
                        node_col = th.node_selected
                    elif nd.kind == NodeKind.SMOOTH:
                        node_col = th.node_smooth
                    elif nd.kind == NodeKind.AUTO:
                        node_col = th.node_auto
                    else:
                        node_col = th.node_corner
                    node_rad = 5.0 if is_node_sel else 3.5

                commands.append(DrawCommand(
                    kind=DrawCommandKind.CIRCLE,
                    color=node_col,
                    points=[s_pt],
                    radius=node_rad,
                    filled=True,
                ))

                # 選択中ノードのハンドル描画
                if is_node_sel and (
                    nd.kind != NodeKind.CORNER or nd.in_handle is not None or nd.out_handle is not None
                ):
                    if nd.in_handle is not None:
                        h_pos = (nd.position[0] + nd.in_handle[0], nd.position[1] + nd.in_handle[1])
                        w_h = piece.transform.transform_point(h_pos)
                        s_h = view.world_to_screen(w_h)
                        commands.append(DrawCommand(
                            kind=DrawCommandKind.LINE,
                            color=th.handle_line,
                            points=[s_pt, s_h],
                            width=1.0,
                        ))
                        commands.append(DrawCommand(
                            kind=DrawCommandKind.CIRCLE,
                            color=th.handle_point,
                            points=[s_h],
                            radius=3.0,
                            filled=True,
                        ))
                    if nd.out_handle is not None:
                        h_pos = (nd.position[0] + nd.out_handle[0], nd.position[1] + nd.out_handle[1])
                        w_h = piece.transform.transform_point(h_pos)
                        s_h = view.world_to_screen(w_h)
                        commands.append(DrawCommand(
                            kind=DrawCommandKind.LINE,
                            color=th.handle_line,
                            points=[s_pt, s_h],
                            width=1.0,
                        ))
                        commands.append(DrawCommand(
                            kind=DrawCommandKind.CIRCLE,
                            color=th.handle_point,
                            points=[s_h],
                            radius=3.0,
                            filled=True,
                        ))

    # 2.45 型紙伸縮バンド (Elastic Bands) のハイライト描画
    for eb in doc.elastic_bands.values():
        if not eb.enabled:
            continue
        col = tuple(float(c) for c in eb.color[:4]) if len(eb.color) >= 4 else (0.2, 0.7, 1.0, 1.0)
        for er in eb.edge_ranges:
            _, _, _, w_pts = doc.evaluate_edge_range_geometry(er, steps=16)
            if len(w_pts) >= 2:
                s_pts = [view.world_to_screen(pt) for pt in w_pts]
                commands.append(DrawCommand(
                    kind=DrawCommandKind.POLYLINE,
                    color=col,
                    points=s_pts,
                    width=2.8,
                ))

    # 2.5 ノッチ (Notches) の描画
    for notch_id, notch in doc.notches.items():
        piece = doc.pieces.get(notch.piece_id)
        if not piece:
            continue
        path = piece.paths.get(notch.path_id)
        if not path or len(path.nodes) < 2:
            continue

        n_nodes = len(path.nodes)
        num_segs = n_nodes if path.closed else n_nodes - 1
        for i in range(num_segs):
            n0 = path.nodes[i]
            if n0.id == notch.segment_start_id:
                ctrls = path.get_segment_controls(i)
                _, _, _, shape_loc = _compute_notch_shape_local(
                    ctrls,
                    notch.t,
                    kind=notch.kind,
                    depth=notch.depth,
                    width=notch.width,
                )

                is_notch_sel = controller.selection.is_notch_selected(notch.id)
                n_col = th.notch_selected if is_notch_sel else th.notch
                s_shape_pts = [view.world_to_screen(piece.transform.transform_point(pt)) for pt in shape_loc]
                commands.append(DrawCommand(
                    kind=DrawCommandKind.POLYLINE,
                    color=n_col,
                    points=s_shape_pts,
                    width=2.5 if is_notch_sel else 1.8,
                ))
                break

    # 2.6 ノッチ追加・ドラッグ移動および辺分割プレビューの描画
    _append_edge_preview_commands(commands, controller, theme=th)

    # 3. 縫合線 (Seams) の描画（中心ではなく両端を線で結び、方向性を可視化）
    bones_map = getattr(controller, "bones", None)
    seam_centroid_cache: dict[str, tuple[float, float]] = {}
    for seam in doc.seams.values():
        _, _, mismatch = doc.compute_seam_lengths(seam.id)
        is_selected = (seam.id in controller.selection.seam_ids)
        is_twisted = is_seam_likely_twisted_3d(
            doc, seam, bones=bones_map, centroid_cache=seam_centroid_cache
        )
        is_bone_wrap = (seam.routing == SeamRouting.BONE_WRAP)
        if is_selected:
            seam_col = (1.0, 0.85, 0.2, 1.0)
            line_width = 2.5
        elif is_twisted:
            seam_col = th.seam_mismatch
            line_width = 2.2
        elif mismatch > 0.15:
            seam_col = th.seam_mismatch
            line_width = 1.8
        elif is_bone_wrap:
            seam_col = th.seam_wrap
            line_width = 2.0
        else:
            seam_col = th.seam_line
            line_width = 1.8

        p_a = doc.pieces.get(seam.a.piece_id)
        p_b = doc.pieces.get(seam.b.piece_id)
        if p_a and p_b:
            w_a0, mid_a, w_a1, match_b0, mid_b, match_b1 = doc.get_seam_geometry(seam)
            s_a0 = view.world_to_screen(w_a0)
            s_a1 = view.world_to_screen(w_a1)
            s_b0 = view.world_to_screen(match_b0)
            s_b1 = view.world_to_screen(match_b1)

            # 端点ペア0を結ぶ主縫合線 (始点側)
            commands.append(DrawCommand(
                kind=DrawCommandKind.LINE,
                color=seam_col,
                points=[s_a0, s_b0],
                width=line_width,
            ))
            # 端点ペア1を結ぶ主縫合線 (終点側)
            commands.append(DrawCommand(
                kind=DrawCommandKind.LINE,
                color=seam_col,
                points=[s_a1, s_b1],
                width=line_width,
            ))

            # 中央を結ぶ薄い補助線（面同士の接続ガイド）
            s_mid_a = view.world_to_screen(mid_a)
            s_mid_b = view.world_to_screen(mid_b)
            guide_col = (seam_col[0], seam_col[1], seam_col[2], seam_col[3] * (0.75 if is_bone_wrap else 0.35))
            commands.append(DrawCommand(
                kind=DrawCommandKind.LINE,
                color=guide_col,
                points=[s_mid_a, s_mid_b],
                width=1.4 if is_bone_wrap else 1.0,
            ))
            if is_bone_wrap:
                s_wrap_center = ((s_mid_a[0] + s_mid_b[0]) * 0.5, (s_mid_a[1] + s_mid_b[1]) * 0.5)
                commands.append(DrawCommand(
                    kind=DrawCommandKind.CIRCLE,
                    color=seam_col,
                    points=[s_wrap_center],
                    radius=5.0,
                    filled=False,
                    width=1.6,
                ))

            # 始点マーカー（小さなドット）でペア0を識別可能にする
            marker_r = 4.0 if (is_selected or is_twisted) else 3.5
            for s_marker in (s_a0, s_b0):
                commands.append(DrawCommand(
                    kind=DrawCommandKind.CIRCLE,
                    color=seam_col,
                    points=[s_marker],
                    radius=marker_r,
                    filled=True,
                ))
                if is_selected or is_twisted:
                    ring_col = th.seam_mismatch if is_twisted else seam_col
                    commands.append(DrawCommand(
                        kind=DrawCommandKind.CIRCLE,
                        color=ring_col,
                        points=[s_marker],
                        radius=marker_r + 2.5,
                        filled=False,
                        width=1.4,
                    ))

    # 4. 縫合候補ハイライト (ベジェ曲線サンプリング対応)
    for er in controller.preview_seam_candidates:
        _, _, _, w_pts = doc.evaluate_edge_range_geometry(er, steps=16)
        if len(w_pts) >= 2:
            s_pts = [view.world_to_screen(pt) for pt in w_pts]
            commands.append(DrawCommand(
                kind=DrawCommandKind.POLYLINE,
                color=th.seam_candidate,
                points=s_pts,
                width=3.5,
            ))

    # 5. 作図中プレビュー線
    if len(controller.preview_points) >= 2:
        if controller.active_tool_name == "RECTANGLE":
            p0 = controller.preview_points[0]
            p1 = controller.preview_points[1]
            rect_pts = [
                view.world_to_screen((p0[0], p0[1])),
                view.world_to_screen((p1[0], p0[1])),
                view.world_to_screen((p1[0], p1[1])),
                view.world_to_screen((p0[0], p1[1])),
                view.world_to_screen((p0[0], p0[1])),
            ]
            commands.append(DrawCommand(
                kind=DrawCommandKind.POLYLINE,
                color=th.preview_line,
                points=rect_pts,
                width=1.5,
            ))
        else:
            s_pts = [view.world_to_screen(pt) for pt in controller.preview_points]
            commands.append(DrawCommand(
                kind=DrawCommandKind.POLYLINE,
                color=th.preview_line,
                points=s_pts,
                width=1.5,
            ))

    # 5.5 モーダル変形（G / R / S）中の軸・法線ガイドライン、ピボット、ラバーバンド描画
    _append_transform_session_commands(commands, controller, sw=sw, sh=sh, theme=th)

    # 6. HUD UI 要素の描画
    layout = compute_hud_layout(
        sw,
        sh,
        left_offset=getattr(controller, "left_offset", 0.0),
        right_offset=getattr(controller, "right_offset", 0.0),
        top_offset=getattr(controller, "top_offset", 0.0),
        bottom_offset=getattr(controller, "bottom_offset", 0.0),
    )

    # ヘッダーバー
    commands.append(DrawCommand(
        kind=DrawCommandKind.RECT,
        color=th.hud_bg,
        points=[(layout.header_bar.x, layout.header_bar.y), (layout.header_bar.right, layout.header_bar.top)],
        filled=True,
    ))
    tool_label = get_tool_name(controller.active_tool_name)
    left_header_text = f"{doc.name} | {trans('Tool')}: {tool_label}"
    commands.append(DrawCommand(
        kind=DrawCommandKind.TEXT,
        color=th.hud_text,
        points=[(layout.header_bar.x + 12.0, layout.header_bar.y + 8.0)],
        text=left_header_text,
        font_size=13,
    ))

    arm_status = getattr(controller, "armature_status", "NONE")
    arm_name = getattr(controller, "armature_name", "")
    cand_count = int(getattr(controller, "armature_candidate_count", 0))
    if arm_status == "EXPLICIT" and arm_name:
        arm_label = f"{trans('Armature')}: {arm_name}"
        arm_color = th.hud_text_dim
    elif arm_status == "AUTO" and arm_name:
        arm_label = f"{trans('Armature')}: {trans('Auto')} ({arm_name})"
        arm_color = th.hud_text_dim
    elif arm_status == "AMBIGUOUS":
        arm_label = f"! {trans('Armature')}: {trans('Select in N-Panel')} ({cand_count})"
        arm_color = (1.0, 0.72, 0.25, 1.0)
    elif bones_map:
        arm_label = f"{trans('Armature')}: ({len(bones_map)})"
        arm_color = th.hud_text_dim
    else:
        arm_label = f"{trans('Armature')}: {trans('None')}"
        arm_color = th.hud_text_dim

    left_w = _estimate_hud_text_width(left_header_text, font_size=13)
    min_arm_x = layout.header_bar.x + 12.0 + left_w + 16.0
    avail_arm_w = layout.header_bar.right - 12.0 - min_arm_x
    if avail_arm_w >= 56.0:
        arm_display = _truncate_hud_text_to_width(arm_label, max_width=avail_arm_w, font_size=11)
        arm_w = _estimate_hud_text_width(arm_display, font_size=11)
        arm_x = max(min_arm_x, layout.header_bar.right - arm_w - 12.0)
        commands.append(DrawCommand(
            kind=DrawCommandKind.TEXT,
            color=arm_color,
            points=[(arm_x, layout.header_bar.y + 9.0)],
            text=arm_display,
            font_size=11,
        ))

    # 左ツールレール
    commands.append(DrawCommand(
        kind=DrawCommandKind.RECT,
        color=th.hud_bg,
        points=[(layout.left_rail.x, layout.left_rail.y), (layout.left_rail.right, layout.left_rail.top)],
        filled=True,
    ))

    tool_short_labels: dict[str, str] = {
        "SELECT": "Sel",
        "RECTANGLE": "Rect",
        "POLYGON": "Poly",
        "ELLIPSE": "Ellip",
        "INTERNAL_LINE": "IntLn",
        "NOTCH": "Notch",
        "SEW": "Sew",
        "CUT": "Cut",
        "DART": "Dart",
        "SPLIT_EDGE": "Split",
    }

    for t_name, btn in layout.tool_buttons.items():
        is_active = (controller.active_tool_name == t_name)
        btn_col: ColorRGBA = (0.28, 0.42, 0.65, 0.95) if is_active else (0.22, 0.24, 0.27, 0.85)
        commands.append(DrawCommand(
            kind=DrawCommandKind.RECT,
            color=btn_col,
            points=[(btn.x, btn.y), (btn.right, btn.top)],
            filled=True,
        ))
        if is_active:
            commands.append(DrawCommand(
                kind=DrawCommandKind.RECT,
                color=th.piece_outline_selected,
                points=[(btn.x, btn.y), (btn.right, btn.top)],
                filled=False,
                width=1.5,
            ))
        short_txt = tool_short_labels.get(t_name, t_name[:4])
        commands.append(DrawCommand(
            kind=DrawCommandKind.TEXT,
            color=th.hud_text if is_active else th.hud_text_dim,
            points=[(btn.x + 6.0, btn.y + 11.0)],
            text=short_txt,
            font_size=11,
        ))

    # フッターバー（操作ガイド）
    commands.append(DrawCommand(
        kind=DrawCommandKind.RECT,
        color=th.hud_bg,
        points=[(layout.footer_bar.x, layout.footer_bar.y), (layout.footer_bar.right, layout.footer_bar.top)],
        filled=True,
    ))
    session = getattr(controller, "transform_session", None)
    if session is not None and getattr(controller, "status_message", ""):
        hint = (
            trans("X/Y/N: Axis | Enter/LMB: Confirm | Esc/RMB: Cancel")
            if session.mode == "MOVE"
            else trans("X/Y: Axis | Enter/LMB: Confirm | Esc/RMB: Cancel")
        )
        guide_text = f"{controller.status_message}  [{hint}]"
        text_color = getattr(th, "hud_accent", th.hud_text)
    elif getattr(controller, "status_message", ""):
        guide_text = controller.status_message
        text_color = getattr(th, "hud_accent", th.hud_text)
    elif controller.picking_bone:
        guide_text = trans("Pick Bone Mode: Click bone in 3D View [RMB/Esc: Cancel, X: Clear]")
        text_color = th.hud_text_dim
    elif controller.sliding_field is not None:
        guide_text = trans("Slider Drag: Move mouse left/right [Shift: Fine tuning]")
        text_color = th.hud_text_dim
    else:
        guide_text = get_tool_guide(controller.active_tool_name)
        text_color = th.hud_text_dim
    commands.append(DrawCommand(
        kind=DrawCommandKind.TEXT,
        color=text_color,
        points=[(layout.footer_bar.x + 12.0, layout.footer_bar.y + 8.0)],
        text=guide_text,
        font_size=12,
    ))

    # フッター右側アクションボタン: Build 3D
    commands.append(DrawCommand(
        kind=DrawCommandKind.RECT,
        color=(0.18, 0.48, 0.28, 0.95),
        points=[(layout.build_button.x, layout.build_button.y), (layout.build_button.right, layout.build_button.top)],
        filled=True,
    ))
    commands.append(DrawCommand(
        kind=DrawCommandKind.RECT,
        color=(0.3, 0.8, 0.45, 1.0),
        points=[(layout.build_button.x, layout.build_button.y), (layout.build_button.right, layout.build_button.top)],
        filled=False,
        width=1.5,
    ))
    commands.append(DrawCommand(
        kind=DrawCommandKind.TEXT,
        color=(1.0, 1.0, 1.0, 1.0),
        points=[(layout.build_button.x + 24.0, layout.build_button.y + 7.0)],
        text=trans("Build 3D"),
        font_size=12,
    ))

    # フッター右側アクションボタン: Close
    commands.append(DrawCommand(
        kind=DrawCommandKind.RECT,
        color=(0.38, 0.22, 0.22, 0.9),
        points=[(layout.close_button.x, layout.close_button.y), (layout.close_button.right, layout.close_button.top)],
        filled=True,
    ))
    commands.append(DrawCommand(
        kind=DrawCommandKind.RECT,
        color=(0.65, 0.35, 0.35, 1.0),
        points=[(layout.close_button.x, layout.close_button.y), (layout.close_button.right, layout.close_button.top)],
        filled=False,
        width=1.0,
    ))
    commands.append(DrawCommand(
        kind=DrawCommandKind.TEXT,
        color=(1.0, 1.0, 1.0, 1.0),
        points=[(layout.close_button.x + 22.0, layout.close_button.y + 7.0)],
        text=trans("Close"),
        font_size=12,
    ))

    # 選択情報カード
    clip_dict = getattr(controller, "edge_clipboard", None)
    card_lines = format_selection_card_lines(
        doc,
        controller.selection,
        shape_match_mode=getattr(controller, "shape_match_mode", "SIMILAR"),
        shape_match_reverse=getattr(controller, "shape_match_reverse", True),
        shape_match_flip_curvature=getattr(controller, "shape_match_flip_curvature", False),
        shape_match_apply_endpoint_offset=getattr(controller, "shape_match_apply_endpoint_offset", False),
        shape_match_ease_value=getattr(controller, "shape_match_ease_value", 0.0),
        shape_match_ease_is_ratio=getattr(controller, "shape_match_ease_is_ratio", False),
        has_edge_clipboard=bool(clip_dict),
        clipboard_length=clip_dict["length"] if clip_dict else 0.0,
        bones=bones_map,
        armature_status=arm_status,
        active_tool_name=controller.active_tool_name,
        dart_width=getattr(controller, "dart_width", 0.02),
    )
    if card_lines:
        commands.append(DrawCommand(
            kind=DrawCommandKind.RECT,
            color=th.hud_bg,
            points=[(layout.info_card.x, layout.info_card.y), (layout.info_card.right, layout.info_card.top)],
            filled=True,
        ))

        # スライダー進行バーおよびボーン選択枠の背景描画
        if (
            controller.active_tool_name != "DART"
            and not controller.selection.notch_ids
            and not controller.selection.seam_ids
            and not controller.selection.edge_ranges
            and len(controller.selection.piece_ids) >= 1
        ):
            sel_pid = controller.selection.get_active_piece_id()
            pl = doc.placements.get(sel_pid) if sel_pid else None
            if pl:
                slider_ratios = {
                    "bone_t": max(0.0, min(1.0, pl.bone_t)),
                    "bone_angle_deg": max(0.0, min(1.0, (pl.bone_angle_deg + 180.0) / 360.0)),
                    "surface_offset": max(0.0, min(1.0, pl.surface_offset / 0.2)),
                    "pattern_up_angle_deg": max(0.0, min(1.0, (pl.pattern_up_angle_deg + 180.0) / 360.0)),
                    "bone_tilt_deg": max(0.0, min(1.0, (getattr(pl, "bone_tilt_deg", 0.0) + 180.0) / 360.0)),
                }
                for f_name, ratio in slider_ratios.items():
                    if f_name in layout.card_fields:
                        f_rect = layout.card_fields[f_name]
                        is_active_slider = (controller.sliding_field == f_name)
                        bar_color = (0.22, 0.45, 0.55, 0.65) if is_active_slider else (0.16, 0.28, 0.35, 0.4)
                        commands.append(DrawCommand(
                            kind=DrawCommandKind.RECT,
                            color=bar_color,
                            points=[(f_rect.x, f_rect.y), (f_rect.x + f_rect.w * ratio, f_rect.top)],
                            filled=True,
                        ))

            # Pick Bone モード中の target_bone 行ハイライト枠 / 未解決ボーン警告枠
            if controller.picking_bone and "target_bone" in layout.card_fields:
                tb_rect = layout.card_fields["target_bone"]
                commands.append(DrawCommand(
                    kind=DrawCommandKind.RECT,
                    color=(0.2, 0.85, 1.0, 1.0),
                    points=[(tb_rect.x, tb_rect.y), (tb_rect.right, tb_rect.top)],
                    filled=False,
                    width=1.5,
                ))
            else:
                has_missing_bone = any(
                    (pl_i := doc.placements.get(pid)) is not None
                    and bool(pl_i.target_bone)
                    and (not bones_map or pl_i.target_bone not in bones_map)
                    for pid in controller.selection.piece_ids
                )
                if has_missing_bone and "target_bone" in layout.card_fields:
                    tb_rect = layout.card_fields["target_bone"]
                    commands.append(DrawCommand(
                        kind=DrawCommandKind.RECT,
                        color=(1.0, 0.55, 0.2, 0.95),
                        points=[(tb_rect.x, tb_rect.y), (tb_rect.right, tb_rect.top)],
                        filled=False,
                        width=1.2,
                    ))

            # [List] ボーン一覧検索ボタン描画
            if "target_bone_list" in layout.card_fields:
                list_rect = layout.card_fields["target_bone_list"]
                has_bones = bool(bones_map)
                commands.append(DrawCommand(
                    kind=DrawCommandKind.RECT,
                    color=(0.20, 0.30, 0.42, 0.90) if has_bones else (0.18, 0.19, 0.21, 0.65),
                    points=[(list_rect.x, list_rect.y), (list_rect.right, list_rect.top)],
                    filled=True,
                ))
                commands.append(DrawCommand(
                    kind=DrawCommandKind.RECT,
                    color=(0.45, 0.65, 0.85, 0.90) if has_bones else (0.35, 0.37, 0.40, 0.65),
                    points=[(list_rect.x, list_rect.y), (list_rect.right, list_rect.top)],
                    filled=False,
                    width=1.0,
                ))
                commands.append(DrawCommand(
                    kind=DrawCommandKind.TEXT,
                    color=th.hud_text if has_bones else th.hud_text_dim,
                    points=[(list_rect.x + 6.0, list_rect.y + 5.0)],
                    text=trans("List"),
                    font_size=10,
                ))

        # 未選択・下絵あり時のスライダー進行バー背景描画
        if (
            controller.active_tool_name != "DART"
            and not controller.selection.has_any_selection()
            and doc.reference_image is not None
        ):
            ref_img = doc.reference_image
            ref_slider_ratios = {
                "ref_opacity": max(0.0, min(1.0, float(ref_img.opacity))),
                "ref_width": max(0.0, min(1.0, float(ref_img.width) / 3.0)),
            }
            for f_name, ratio in ref_slider_ratios.items():
                if f_name in layout.card_fields:
                    f_rect = layout.card_fields[f_name]
                    is_active_slider = (controller.sliding_field == f_name)
                    bar_color = (0.22, 0.45, 0.55, 0.65) if is_active_slider else (0.16, 0.28, 0.35, 0.4)
                    commands.append(DrawCommand(
                        kind=DrawCommandKind.RECT,
                        color=bar_color,
                        points=[(f_rect.x, f_rect.y), (f_rect.x + f_rect.w * ratio, f_rect.top)],
                        filled=True,
                    ))

        # ノード種別ボタン（1点選択時）および複数頂点整列カード時の X / Y 整列ボタングループ描画
        if (
            controller.active_tool_name != "DART"
            and not controller.selection.notch_ids
            and not controller.selection.seam_ids
            and not controller.selection.edge_ranges
            and not controller.selection.piece_ids
            and controller.selection.node_ids
        ):
            nodes_info, _ = summarize_multi_node_info(doc, controller.selection)
            if len(nodes_info) == 1:
                _append_node_kind_buttons_commands(
                    commands,
                    layout.card_fields,
                    active_kind=nodes_info[0][1].kind,
                    theme=th,
                )
            elif len(nodes_info) >= 2:
                _append_align_buttons_commands(commands, layout.card_fields, theme=th)

        # ピース選択カード用 対称リンクボタングループ描画
        if (
            controller.active_tool_name != "DART"
            and not controller.selection.notch_ids
            and not controller.selection.seam_ids
            and not controller.selection.edge_ranges
            and len(controller.selection.piece_ids) >= 1
        ):
            _append_piece_symmetry_buttons_commands(
                commands,
                layout.card_fields,
                doc=doc,
                piece_ids=controller._ordered_selected_piece_ids(),
                theme=th,
            )

        y_cursor = layout.info_card.top - 20.0
        for line in card_lines:
            commands.append(DrawCommand(
                kind=DrawCommandKind.TEXT,
                color=th.hud_text,
                points=[(layout.info_card.x + 10.0, y_cursor)],
                text=line,
                font_size=11,
            ))
            y_cursor -= 18.0

        # 角度コンパス (Compass Widget) の描画
        if (
            controller.active_tool_name != "DART"
            and not controller.selection.notch_ids
            and not controller.selection.seam_ids
            and not controller.selection.edge_ranges
            and len(controller.selection.piece_ids) >= 1
        ):
            sel_pid = controller.selection.get_active_piece_id()
            pl = doc.placements.get(sel_pid) if sel_pid else None
            if pl and layout.compass_rect:
                c_rect = layout.compass_rect
                cx = c_rect.x + c_rect.w * 0.5
                cy = c_rect.y + c_rect.h * 0.5
                r = min(c_rect.w, c_rect.h) * 0.36

                # コンパス背景パネル
                commands.append(DrawCommand(
                    kind=DrawCommandKind.RECT,
                    color=(0.14, 0.16, 0.19, 0.9),
                    points=[(c_rect.x, c_rect.y), (c_rect.right, c_rect.top)],
                    filled=True,
                ))
                commands.append(DrawCommand(
                    kind=DrawCommandKind.RECT,
                    color=(0.28, 0.32, 0.38, 0.7),
                    points=[(c_rect.x, c_rect.y), (c_rect.right, c_rect.top)],
                    filled=False,
                    width=1.0,
                ))

                # ボーン断面円（外枠と中心点）
                commands.append(DrawCommand(
                    kind=DrawCommandKind.CIRCLE,
                    color=(0.3, 0.35, 0.42, 0.8),
                    points=[(cx, cy)],
                    radius=r,
                    filled=False,
                    width=1.5,
                ))
                commands.append(DrawCommand(
                    kind=DrawCommandKind.CIRCLE,
                    color=(0.5, 0.55, 0.65, 0.9),
                    points=[(cx, cy)],
                    radius=3.0,
                    filled=True,
                ))

                # 角度針 (法線ベクトル方向)
                # 上が 0° (Front), 右が 90° (Right), 下が 180° (Back), 左が -90° (Left)
                theta_rad = math.radians(pl.bone_angle_deg)
                nx = math.sin(theta_rad)
                ny = math.cos(theta_rad)
                tip = (cx + r * nx, cy + r * ny)

                commands.append(DrawCommand(
                    kind=DrawCommandKind.LINE,
                    color=(0.2, 0.85, 1.0, 1.0),
                    points=[(cx, cy), tip],
                    width=2.5,
                ))
                commands.append(DrawCommand(
                    kind=DrawCommandKind.CIRCLE,
                    color=(0.2, 0.85, 1.0, 1.0),
                    points=[tip],
                    radius=4.0,
                    filled=True,
                ))

                # 接線バー (型紙平面の向き)
                tx, ty = -ny, nx
                bar_len = r * 0.75
                p_bar_a = (tip[0] - tx * bar_len, tip[1] - ty * bar_len)
                p_bar_b = (tip[0] + tx * bar_len, tip[1] + ty * bar_len)
                commands.append(DrawCommand(
                    kind=DrawCommandKind.LINE,
                    color=(1.0, 1.0, 1.0, 0.95),
                    points=[p_bar_a, p_bar_b],
                    width=2.0,
                ))

                # 角度テキスト表示
                deg_label = f"{int(pl.bone_angle_deg)}°"
                up_label = f"{int(round(pl.pattern_up_angle_deg))}°"
                commands.append(DrawCommand(
                    kind=DrawCommandKind.TEXT,
                    color=(0.9, 0.9, 0.9, 0.9),
                    points=[(c_rect.x + 8.0, c_rect.y + 6.0)],
                    text=f"{trans('Angle')}: {deg_label} / {trans('Up')}: {up_label}",
                    font_size=10,
                ))

        # インライン編集中の枠線・カーソル描画
        if controller.editing_field and controller.editing_field in layout.card_fields:
            f_rect = layout.card_fields[controller.editing_field]
            commands.append(DrawCommand(
                kind=DrawCommandKind.RECT,
                color=(0.15, 0.18, 0.22, 0.95),
                points=[(f_rect.x, f_rect.y), (f_rect.right, f_rect.top)],
                filled=True,
            ))
            commands.append(DrawCommand(
                kind=DrawCommandKind.RECT,
                color=(1.0, 0.8, 0.2, 1.0),
                points=[(f_rect.x, f_rect.y), (f_rect.right, f_rect.top)],
                filled=False,
                width=1.5,
            ))
            label_map = {
                "piece_name": trans("Piece"),
                "dart_width": trans("Dart Width"),
                "target_edge_length": trans("Resolution"),
                "layer_id": trans("Layer"),
                "target_bone": trans("Bone"),
                "bone_t": trans("Bone Pos"),
                "bone_angle_deg": trans("Bone Angle"),
                "surface_offset": trans("Bone Offset"),
                "pattern_up_angle_deg": trans("Pattern Up (T)"),
                "bone_tilt_deg": trans("Bone Tilt"),
                "node_in_handle_x": trans("In Handle X"),
                "node_in_handle_y": trans("In Handle Y"),
                "node_out_handle_x": trans("Out Handle X"),
                "node_out_handle_y": trans("Out Handle Y"),
                "offset_3d_x": trans("3D Pos X"),
                "offset_3d_y": trans("3D Pos Y"),
                "offset_3d_z": trans("3D Pos Z"),
                "euler_3d_x": trans("3D Rot X"),
                "euler_3d_y": trans("3D Rot Y"),
                "euler_3d_z": trans("3D Rot Z"),
                "notch_from_start": trans("From Start"),
                "notch_ratio": trans("Ratio"),
                "shape_match_ease": trans("Ease"),
                "seam_match_ease": trans("Ease"),
                "seam_shrink": trans("Shrink"),
                "elastic_name": trans("Elastic"),
                "elastic_scale": trans("Elastic Scale"),
                "elastic_stiffness": trans("Elastic Stiff"),
                "elastic_shrink_rate": trans("Shrink Rate"),
                "elastic_wait_closure": trans("Wait Sewing"),
                "ref_opacity": trans("Opacity"),
                "ref_width": trans("Width"),
                "ref_offset_x": trans("Offset X"),
                "ref_offset_y": trans("Offset Y"),
            }
            label = label_map.get(controller.editing_field, controller.editing_field)
            commands.append(DrawCommand(
                kind=DrawCommandKind.TEXT,
                color=(1.0, 0.9, 0.3, 1.0),
                points=[(layout.info_card.x + 10.0, f_rect.y + 5.0)],
                text=f"{label}: {controller.editing_buffer}|",
                font_size=11,
            ))

    return commands
