# -*- coding: utf-8 -*-
"""Blender非依存のパターンエディタ2D描画・3Dプレビュー・Quad可視化レンダリングモジュール."""

from __future__ import annotations

import math
import os
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from taremin_cloth import mesh_renderer
from taremin_cloth.pattern.build_types import _euler_to_rotation_matrix
from taremin_cloth.pattern.document import Document, SeamRouting
from taremin_cloth.pattern.editor import EditorController
from taremin_cloth.pattern.geometry import compute_bounding_box, triangulate_polygon_2d
from taremin_cloth.pattern.placement import (
    compute_piece_outline_centroid_2d,
    compute_tubular_waypoints_for_pair,
    project_2d_points_to_bone_plane,
    resolve_seam_bone_wrap_target,
)
from taremin_cloth.pattern.renderer import DrawCommandKind, build_render_commands
from taremin_cloth.pattern.session import ViewTransform2D

_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_FONT_CANDIDATES: tuple[str, ...] = (
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/YuGothM.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _get_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(8, int(font_size))
    cached = _FONT_CACHE.get(size)
    if cached is not None:
        return cached
    for path in _FONT_CANDIDATES:
        if os.path.isfile(path):
            try:
                font = ImageFont.truetype(path, size=size)
                _FONT_CACHE[size] = font
                return font
            except Exception:
                continue
    fallback = ImageFont.load_default()
    _FONT_CACHE[size] = fallback
    return fallback


def _rgba_to_255(col: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    return (
        max(0, min(255, int(round(col[0] * 255.0)))),
        max(0, min(255, int(round(col[1] * 255.0)))),
        max(0, min(255, int(round(col[2] * 255.0)))),
        max(0, min(255, int(round(col[3] * 255.0)))),
    )


def _compute_auto_fit_view(
    doc: Document,
    *,
    width: int,
    height: int,
) -> ViewTransform2D:
    """全ピースが左ツールレール・右上情報カードを避けて中央に収まる ViewTransform2D を算出する."""
    world_pts: list[tuple[float, float]] = []
    for piece in doc.pieces.values():
        outer = piece.get_outer_path()
        if not outer or not outer.nodes:
            continue
        for pt in outer.sample_outline_points(steps_per_segment=8):
            world_pts.append(piece.transform.transform_point(pt))

    # HUD領域を考慮した有効キャンバス矩形（左下原点 px）
    area_x0 = 78.0
    area_x1 = max(area_x0 + 120.0, float(width) - 270.0)
    area_y0 = 56.0
    area_y1 = max(area_y0 + 120.0, float(height) - 56.0)
    avail_w = area_x1 - area_x0
    avail_h = area_y1 - area_y0
    cx_scr = 0.5 * (area_x0 + area_x1)
    cy_scr = 0.5 * (area_y0 + area_y1)

    if not world_pts:
        return ViewTransform2D(pan_x=cx_scr, pan_y=cy_scr, zoom=450.0)

    b_min, b_max = compute_bounding_box(world_pts)
    span_x = max(0.15, b_max[0] - b_min[0])
    span_y = max(0.15, b_max[1] - b_min[1])
    zoom = min((avail_w * 0.84) / span_x, (avail_h * 0.84) / span_y)
    zoom = max(80.0, min(2500.0, zoom))
    mid_x = 0.5 * (b_min[0] + b_max[0])
    mid_y = 0.5 * (b_min[1] + b_max[1])
    pan_x = cx_scr - mid_x * zoom
    pan_y = cy_scr - mid_y * zoom
    return ViewTransform2D(pan_x=pan_x, pan_y=pan_y, zoom=zoom)


def render_pattern_editor_2d_image(
    doc: Document,
    controller: EditorController,
    *,
    width: int = 760,
    height: int = 620,
    auto_fit: bool = True,
    title_override: Optional[str] = None,
) -> Image.Image:
    """パターンエディタの build_render_commands 出力をそのまま PIL RGB 画像へレンダリングする."""
    orig_view = controller.view
    orig_screen = controller.screen_size
    orig_offsets = (
        controller.left_offset,
        controller.right_offset,
        controller.top_offset,
        controller.bottom_offset,
    )
    orig_name = doc.name

    try:
        controller.screen_size = (width, height)
        controller.left_offset = 0.0
        controller.right_offset = 0.0
        controller.top_offset = 0.0
        controller.bottom_offset = 0.0
        if auto_fit:
            controller.view = _compute_auto_fit_view(doc, width=width, height=height)
        if title_override:
            doc.name = title_override
        commands = build_render_commands(doc, controller, screen_size=(width, height))
    finally:
        controller.view = orig_view
        controller.screen_size = orig_screen
        (
            controller.left_offset,
            controller.right_offset,
            controller.top_offset,
            controller.bottom_offset,
        ) = orig_offsets
        doc.name = orig_name

    img = Image.new("RGBA", (width, height), (28, 30, 34, 255))

    def to_pil(pt: tuple[float, float]) -> tuple[float, float]:
        return (float(pt[0]), float(height) - float(pt[1]))

    for cmd in commands:
        layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer, "RGBA")
        col = _rgba_to_255(cmd.color)

        if cmd.kind == DrawCommandKind.LINE and len(cmd.points) >= 2:
            line_w = max(1, int(round(cmd.width)))
            pts = [to_pil(p) for p in cmd.points]
            for idx in range(0, len(pts) - 1, 2):
                draw.line([pts[idx], pts[idx + 1]], fill=col, width=line_w)

        elif cmd.kind == DrawCommandKind.POLYLINE and len(cmd.points) >= 2:
            line_w = max(1, int(round(cmd.width)))
            pts = [to_pil(p) for p in cmd.points]
            draw.line(pts, fill=col, width=line_w)

        elif cmd.kind == DrawCommandKind.POLYGON and len(cmd.points) >= 3:
            pts = [to_pil(p) for p in cmd.points]
            tris = triangulate_polygon_2d(pts)
            if tris:
                for i0, i1, i2 in tris:
                    draw.polygon([pts[i0], pts[i1], pts[i2]], fill=col)
            else:
                draw.polygon(pts, fill=col)

        elif cmd.kind == DrawCommandKind.RECT and len(cmd.points) >= 2:
            p0 = to_pil(cmd.points[0])
            p1 = to_pil(cmd.points[1])
            rx0, rx1 = min(p0[0], p1[0]), max(p0[0], p1[0])
            ry0, ry1 = min(p0[1], p1[1]), max(p0[1], p1[1])
            if cmd.filled:
                draw.rectangle([rx0, ry0, rx1, ry1], fill=col)
            else:
                draw.rectangle([rx0, ry0, rx1, ry1], outline=col, width=max(1, int(round(cmd.width))))

        elif cmd.kind == DrawCommandKind.CIRCLE and len(cmd.points) >= 1:
            cx, cy = to_pil(cmd.points[0])
            r = max(1.0, float(cmd.radius))
            bbox = [cx - r, cy - r, cx + r, cy + r]
            if cmd.filled:
                draw.ellipse(bbox, fill=col)
            else:
                draw.ellipse(bbox, outline=col, width=max(1, int(round(cmd.width))))

        elif cmd.kind == DrawCommandKind.TEXT and len(cmd.points) >= 1 and cmd.text:
            tx, ty = to_pil(cmd.points[0])
            font = _get_font(cmd.font_size)
            # BLF のベースライン座標を PIL 左上座標へ補正
            draw.text((tx, ty - float(cmd.font_size) * 1.05), cmd.text, fill=col, font=font)

        img = Image.alpha_composite(img, layer)

    return img.convert("RGB")


def render_3d_preview_from_document(
    doc: Document,
    *,
    bones: dict[str, Any],
    collider_tris: Optional[np.ndarray] = None,
    width: int = 760,
    height: int = 620,
    camera_pos: tuple[float, float, float] = (0.0, -1.35, 0.88),
    camera_target: tuple[float, float, float] = (0.0, 0.0, 0.85),
) -> Image.Image:
    """ビルド前の Document 状態から 2D ピースの 3D プレビュー配置と縫合線をレンダリングする."""
    verts_3d: list[np.ndarray] = []
    faces_3d: list[tuple[int, int, int]] = []
    face_cols: list[tuple[int, int, int, int]] = []
    extra_lines: list[list[float]] = []

    v_offset = 0
    piece_centroid_cache: dict[str, tuple[float, float]] = {}

    def project_piece_pts(piece_id: str, local_pts: Sequence[tuple[float, float]]) -> np.ndarray:
        piece = doc.pieces[piece_id]
        pl = doc.placements.get(piece_id)
        if piece_id not in piece_centroid_cache:
            piece_centroid_cache[piece_id] = compute_piece_outline_centroid_2d(piece)
        centroid = piece_centroid_cache[piece_id]
        pts_arr = np.asarray(local_pts, dtype=np.float32)
        if len(pts_arr) == 0:
            return np.zeros((0, 3), dtype=np.float32)

        bone_info = bones.get(pl.target_bone) if (bones and pl and pl.target_bone) else None
        if bone_info is not None and pl is not None:
            return project_2d_points_to_bone_plane(
                pts_arr,
                head_3d=bone_info.head_3d,
                tail_3d=bone_info.tail_3d,
                bone_t=pl.bone_t,
                bone_angle_deg=pl.bone_angle_deg,
                surface_offset=pl.surface_offset,
                pattern_up_angle_deg=pl.pattern_up_angle_deg,
                bone_tilt_deg=pl.bone_tilt_deg,
                centroid_2d=centroid,
            )
        offset_3d = np.array(pl.offset_3d if pl else (0.0, 0.0, 0.0), dtype=np.float32)
        euler_3d = pl.euler_3d if pl else (0.0, 0.0, 0.0)
        R = _euler_to_rotation_matrix(euler_3d)
        du = pts_arr[:, 0] - centroid[0]
        dv = pts_arr[:, 1] - centroid[1]
        local_3d = np.column_stack([du, np.zeros(len(pts_arr), dtype=np.float32), dv])
        return (local_3d @ R.T) + offset_3d

    for pid, piece in doc.pieces.items():
        outer = piece.get_outer_path()
        if not outer or len(outer.nodes) < 3:
            continue
        pts_2d = outer.sample_outline_points(steps_per_segment=10)
        tris = triangulate_polygon_2d(pts_2d)
        if not tris:
            continue
        p3d = project_piece_pts(pid, pts_2d)
        verts_3d.append(p3d)

        # 外枠の強調線（シアン系）
        n_pts = len(p3d)
        for i in range(n_pts):
            a = p3d[i]
            b = p3d[(i + 1) % n_pts]
            extra_lines.append([
                float(a[0]), float(a[1]), float(a[2]),
                float(b[0]), float(b[1]), float(b[2]),
                90.0, 210.0, 255.0,
            ])

        f_col = (210, 230, 245, 255) if piece.layer_id == 0 else (235, 225, 195, 255)
        for i0, i1, i2 in tris:
            faces_3d.append((v_offset + i0, v_offset + i1, v_offset + i2))
            face_cols.append(f_col)
        v_offset += len(p3d)

    # 縫合ガイド線の3D描画
    for seam in doc.seams.values():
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

        w_a0, w_am, w_a1, w_b0, w_bm, w_b1 = doc.get_seam_geometry(seam)
        p3_a: list[np.ndarray] = []
        p3_b: list[np.ndarray] = []
        valid_seam = True
        for pid_a, pt_a, pid_b, pt_b in zip(pids_a, (w_a0, w_am, w_a1), pids_b, (w_b0, w_bm, w_b1)):
            piece_a = doc.pieces.get(pid_a)
            piece_b = doc.pieces.get(pid_b)
            if not piece_a or not piece_b:
                valid_seam = False
                break
            p3_a.append(project_piece_pts(pid_a, [piece_a.transform.inverse_apply(pt_a)])[0])
            p3_b.append(project_piece_pts(pid_b, [piece_b.transform.inverse_apply(pt_b)])[0])
        if not valid_seam:
            continue

        bone_info, pl_ref = (None, None)
        if seam.routing == SeamRouting.BONE_WRAP:
            bone_info, pl_ref = resolve_seam_bone_wrap_target(doc, seam, bones=bones)

        for pa, pb in zip(p3_a, p3_b):
            if bone_info is not None and pl_ref is not None:
                wp1, wp2 = compute_tubular_waypoints_for_pair(
                    pa,
                    pb,
                    head_3d=bone_info.head_3d,
                    tail_3d=bone_info.tail_3d,
                    bone_t=pl_ref.bone_t,
                    bone_angle_deg=pl_ref.bone_angle_deg,
                    surface_offset=pl_ref.surface_offset,
                )
                chain = [pa, wp1, wp2, pb]
                for idx in range(len(chain) - 1):
                    c0, c1 = chain[idx], chain[idx + 1]
                    extra_lines.append([
                        float(c0[0]), float(c0[1]), float(c0[2]),
                        float(c1[0]), float(c1[1]), float(c1[2]),
                        60.0, 240.0, 140.0,
                    ])
            else:
                extra_lines.append([
                    float(pa[0]), float(pa[1]), float(pa[2]),
                    float(pb[0]), float(pb[1]), float(pb[2]),
                    255.0, 200.0, 60.0,
                ])

    if not faces_3d:
        # ピース未作成時は素体だけを見せるダミー極小三角形で安全に描画
        pos_arr = np.array([[0.0, 0.0, -5.0], [0.001, 0.0, -5.0], [0.0, 0.001, -5.0]], dtype=np.float32)
        face_arr = np.array([[0, 1, 2]], dtype=np.uint32)
        fc_arr = None
    else:
        pos_arr = np.concatenate(verts_3d, axis=0).astype(np.float32)
        face_arr = np.array(faces_3d, dtype=np.uint32)
        fc_arr = np.array(face_cols, dtype=np.uint8)

    lines_arr = np.array(extra_lines, dtype=np.float32) if extra_lines else None
    return mesh_renderer.render_scene_to_image(
        pos_arr,
        face_arr,
        mesh_colliders=collider_tris,
        extra_lines=lines_arr,
        face_colors=fc_arr,
        width=width,
        height=height,
        camera_pos=camera_pos,
        camera_target=camera_target,
        draw_wireframe=False,
        extra_line_width=1.4,
    )


def render_mesh_3d_image(
    positions: np.ndarray,
    faces: np.ndarray,
    *,
    sewing_springs: Optional[np.ndarray] = None,
    collider_tris: Optional[np.ndarray] = None,
    width: int = 760,
    height: int = 620,
    camera_pos: tuple[float, float, float] = (0.0, -1.35, 0.88),
    camera_target: tuple[float, float, float] = (0.0, 0.0, 0.85),
    color_by: str = "none",
    draw_wireframe: bool = True,
    wire_width: float = 0.8,
) -> Image.Image:
    """ビルド済みまたはシミュレーション中の 3D 布メッシュをレンダリングする."""
    if color_by == "intersections":
        ov = mesh_renderer.compute_intersection_overlay(
            positions,
            faces,
            mesh_colliders=collider_tris,
            sewing_springs=sewing_springs,
            exclude_sewn_adjacent=True,
        )
        return mesh_renderer.render_scene_to_image(
            positions,
            faces,
            sewing_springs=None,
            mesh_colliders=collider_tris,
            face_colors=ov["face_colors"],
            front_color=ov["front_color"],
            back_color=ov["back_color"],
            extra_lines=ov["lines"],
            extra_line_width=ov["line_width"],
            width=width,
            height=height,
            camera_pos=camera_pos,
            camera_target=camera_target,
            draw_wireframe=draw_wireframe,
            wire_width=wire_width,
        )

    return mesh_renderer.render_scene_to_image(
        positions,
        faces,
        sewing_springs=sewing_springs,
        mesh_colliders=collider_tris,
        width=width,
        height=height,
        camera_pos=camera_pos,
        camera_target=camera_target,
        draw_wireframe=draw_wireframe,
        wire_width=wire_width,
    )


def render_quad_mesh_image(
    merged: Any,
    *,
    collider_tris: Optional[np.ndarray] = None,
    width: int = 760,
    height: int = 620,
    camera_pos: tuple[float, float, float] = (0.0, -1.35, 0.88),
    camera_target: tuple[float, float, float] = (0.0, 0.0, 0.85),
) -> Image.Image:
    """Quadリメッシュ結果を、Quad外周4辺のみ（対角線なし）の格子ワイヤー付きで描画する."""
    pos = np.asarray(merged.positions_3d, dtype=np.float32)
    quads = np.asarray(merged.quads, dtype=np.uint32)
    tris = np.asarray(merged.triangles, dtype=np.uint32)

    tri_chunks: list[np.ndarray] = []
    color_chunks: list[np.ndarray] = []
    wire_edges: set[tuple[int, int]] = set()

    if len(quads) > 0:
        q_t1 = quads[:, [0, 1, 2]]
        q_t2 = quads[:, [0, 2, 3]]
        q_tris = np.vstack([q_t1, q_t2]).astype(np.uint32)
        tri_chunks.append(q_tris)
        q_col = np.tile(np.array([235, 242, 250, 255], dtype=np.uint8), (len(q_tris), 1))
        color_chunks.append(q_col)
        for q in quads:
            v0, v1, v2, v3 = int(q[0]), int(q[1]), int(q[2]), int(q[3])
            for a, b in ((v0, v1), (v1, v2), (v2, v3), (v3, v0)):
                wire_edges.add((min(a, b), max(a, b)))

    if len(tris) > 0:
        tri_chunks.append(tris)
        t_col = np.tile(np.array([255, 165, 60, 255], dtype=np.uint8), (len(tris), 1))
        color_chunks.append(t_col)
        for t in tris:
            v0, v1, v2 = int(t[0]), int(t[1]), int(t[2])
            for a, b in ((v0, v1), (v1, v2), (v2, v0)):
                wire_edges.add((min(a, b), max(a, b)))

    if not tri_chunks:
        return render_mesh_3d_image(
            np.array([[0.0, 0.0, -5.0], [0.001, 0.0, -5.0], [0.0, 0.001, -5.0]], dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.uint32),
            collider_tris=collider_tris,
            width=width,
            height=height,
            camera_pos=camera_pos,
            camera_target=camera_target,
        )

    all_tris = np.vstack(tri_chunks).astype(np.uint32)
    face_colors = np.vstack(color_chunks).astype(np.uint8)

    lines_list: list[list[float]] = []
    for a, b in sorted(wire_edges):
        pa, pb = pos[a], pos[b]
        lines_list.append([
            float(pa[0]), float(pa[1]), float(pa[2]),
            float(pb[0]), float(pb[1]), float(pb[2]),
            45.0, 65.0, 95.0,
        ])
    lines_arr = np.array(lines_list, dtype=np.float32) if lines_list else None

    sew_arr = (
        np.asarray(merged.loose_edges, dtype=np.uint32)
        if getattr(merged, "loose_edges", None)
        else None
    )

    return mesh_renderer.render_scene_to_image(
        pos,
        all_tris,
        sewing_springs=sew_arr,
        mesh_colliders=collider_tris,
        face_colors=face_colors,
        extra_lines=lines_arr,
        extra_line_width=1.0,
        width=width,
        height=height,
        camera_pos=camera_pos,
        camera_target=camera_target,
        draw_wireframe=False,
    )


def compose_step_frame(
    img_2d: Image.Image,
    img_3d: Image.Image,
    *,
    header_text: str,
    footer_text: str,
    gap_count: int = 0,
) -> Image.Image:
    """APNGアニメーション出力用に2D画像と3D画像を横並び結合し、上下情報帯を付与する."""
    w2, h2 = img_2d.size
    w3, h3 = img_3d.size
    header_h = 40
    footer_h = 34
    total_w = w2 + w3
    total_h = max(h2, h3) + header_h + footer_h

    canvas = Image.new("RGB", (total_w, total_h), (20, 22, 26))
    canvas.paste(img_2d, (0, header_h))
    canvas.paste(img_3d, (w2, header_h))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, total_w, header_h], fill=(32, 36, 44))
    draw.rectangle([0, total_h - footer_h, total_w, total_h], fill=(26, 29, 35))
    draw.line([(w2, header_h), (w2, total_h - footer_h)], fill=(60, 66, 78), width=2)

    draw.text((14, 10), header_text, fill=(240, 244, 250), font=_get_font(15))
    if gap_count > 0:
        badge = f"GAP: {gap_count}件"
        draw.rectangle([total_w - 120, 7, total_w - 12, 33], fill=(180, 60, 45))
        draw.text((total_w - 110, 11), badge, fill=(255, 255, 255), font=_get_font(13))

    draw.text((14, total_h - footer_h + 9), footer_text, fill=(185, 200, 215), font=_get_font(12))
    return canvas
