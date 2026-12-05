# -*- coding: utf-8 -*-
"""パターンエディタのアーマチュア解決・検索UI・Missing警告・同期の単体テスト（Blender非起動スタンドアロン）."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from taremin_cloth.i18n import trans
from taremin_cloth.ops import pattern as pattern_ops
from taremin_cloth.pattern.build import collect_missing_target_bones
from taremin_cloth.pattern.cards import format_selection_card_lines
from taremin_cloth.pattern.document import Document, Placement
from taremin_cloth.pattern.editor import EditorController, EditorEvent
from taremin_cloth.pattern.layout import compute_hud_layout
from taremin_cloth.pattern.renderer import DrawCommandKind, build_render_commands
from taremin_cloth.pattern.session import BoneInfo3D, ViewTransform2D
from taremin_cloth.pattern.symmetry import SymmetryMode, link_existing_pieces
from taremin_cloth.utils.view3d import (
    extract_armature_bones_for_canvas,
    resolve_pattern_armature,
)


class _Vec3:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __sub__(self, other: _Vec3) -> _Vec3:
        return _Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    @property
    def length(self) -> float:
        return (self.x * self.x + self.y * self.y + self.z * self.z) ** 0.5


class _OffsetMat:
    def __init__(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> None:
        self.dx = dx
        self.dy = dy
        self.dz = dz

    def __matmul__(self, v: _Vec3) -> _Vec3:
        return _Vec3(v.x + self.dx, v.y + self.dy, v.z + self.dz)


def _make_armature(
    name: str,
    bones_spec: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]],
    *,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    use_pose: bool = True,
    hide_viewport: bool = False,
):
    data_bones = [
        SimpleNamespace(
            name=bname,
            head=_Vec3(*head),
            tail=_Vec3(*tail),
            head_radius=0.05,
            tail_radius=0.05,
        )
        for bname, head, tail in bones_spec
    ]
    pose_bones = (
        [
            SimpleNamespace(
                name=bname,
                head=_Vec3(*head),
                tail=_Vec3(*tail),
                bone=SimpleNamespace(head_radius=0.05, tail_radius=0.05),
                length=(_Vec3(*tail) - _Vec3(*head)).length,
            )
            for bname, head, tail in bones_spec
        ]
        if use_pose
        else []
    )
    return SimpleNamespace(
        name=name,
        type='ARMATURE',
        hide_viewport=hide_viewport,
        matrix_world=_OffsetMat(*offset),
        data=SimpleNamespace(bones=data_bones),
        pose=SimpleNamespace(bones=pose_bones) if use_pose else None,
    )


def _center(rect) -> tuple[float, float]:
    return (rect.x + rect.w * 0.5, rect.y + rect.h * 0.5)


class TestPatternArmatureResolution(unittest.TestCase):
    """アーマチュア解決・抽出・Controller・UI・同期の検証."""

    def test_resolve_pattern_armature_all_branches(self):
        arm_a = _make_armature("ArmA", [("Spine", (0, 0, 0), (0, 0, 1))])
        arm_b = _make_armature("ArmB", [("Spine", (0, 0, 2), (0, 0, 3))])
        mesh_obj = SimpleNamespace(name="Body", type='MESH')

        # 0体 -> NONE
        sc_none = SimpleNamespace(objects=[mesh_obj], taremin_pattern_armature=None)
        res_none = resolve_pattern_armature(sc_none)
        self.assertEqual(res_none.status, "NONE")
        self.assertIsNone(res_none.armature)
        self.assertEqual(resolve_pattern_armature(None).status, "NONE")

        # 1体のみ（非表示フラグがあってもカウント） -> AUTO
        arm_hidden = _make_armature("ArmHidden", [("Spine", (0, 0, 0), (0, 0, 1))], hide_viewport=True)
        sc_one = SimpleNamespace(objects=[mesh_obj, arm_hidden], taremin_pattern_armature=None)
        res_auto = resolve_pattern_armature(sc_one)
        self.assertEqual(res_auto.status, "AUTO")
        self.assertIs(res_auto.armature, arm_hidden)
        self.assertEqual(res_auto.armature_name, "ArmHidden")

        # 2体以上・未指定 -> AMBIGUOUS
        sc_two = SimpleNamespace(objects=[arm_a, arm_b], taremin_pattern_armature=None)
        res_amb = resolve_pattern_armature(sc_two)
        self.assertEqual(res_amb.status, "AMBIGUOUS")
        self.assertIsNone(res_amb.armature)
        self.assertEqual(res_amb.candidate_names, ("ArmA", "ArmB"))

        # 2体以上・明示指定 -> EXPLICIT
        sc_exp = SimpleNamespace(objects=[arm_a, arm_b], taremin_pattern_armature=arm_b)
        res_exp = resolve_pattern_armature(sc_exp)
        self.assertEqual(res_exp.status, "EXPLICIT")
        self.assertIs(res_exp.armature, arm_b)
        self.assertEqual(res_exp.armature_name, "ArmB")

        # 引数 armature_name 互換
        res_byname = resolve_pattern_armature(sc_two, armature_name="ArmA")
        self.assertEqual(res_byname.status, "EXPLICIT")
        self.assertIs(res_byname.armature, arm_a)

        # 孤立参照（scene.objects から消えたオブジェクト）や非アーマチュア指定は無視
        orphan_arm = _make_armature("OrphanArm", [])
        sc_orphan = SimpleNamespace(objects=[arm_a, arm_b], taremin_pattern_armature=orphan_arm)
        self.assertEqual(resolve_pattern_armature(sc_orphan).status, "AMBIGUOUS")

        sc_nonarm = SimpleNamespace(objects=[arm_a, mesh_obj], taremin_pattern_armature=mesh_obj)
        res_fallback_auto = resolve_pattern_armature(sc_nonarm)
        self.assertEqual(res_fallback_auto.status, "AUTO")
        self.assertIs(res_fallback_auto.armature, arm_a)

    def test_extract_armature_bones_for_canvas(self):
        arm_a = _make_armature("ArmA", [("Spine", (0, 0, 0), (0, 0, 1))], offset=(1.0, 0.0, 0.0))
        arm_b = _make_armature("ArmB", [("Chest", (0, 0, 1), (0, 0, 2))], use_pose=False)

        # AMBIGUOUS 時は空辞書
        sc_amb = SimpleNamespace(objects=[arm_a, arm_b], taremin_pattern_armature=None)
        self.assertEqual(extract_armature_bones_for_canvas(sc_amb), {})

        # EXPLICIT 時はワールド変換済み BoneInfo3D
        sc_exp = SimpleNamespace(objects=[arm_a, arm_b], taremin_pattern_armature=arm_a)
        bones_a = extract_armature_bones_for_canvas(sc_exp)
        self.assertIn("Spine", bones_a)
        self.assertEqual(bones_a["Spine"].head_3d, (1.0, 0.0, 0.0))
        self.assertEqual(bones_a["Spine"].tail_3d, (1.0, 0.0, 1.0))

        # armature_obj 直接指定（data.bones フォールバック）
        bones_b = extract_armature_bones_for_canvas(sc_amb, armature_obj=arm_b)
        self.assertIn("Chest", bones_b)
        self.assertEqual(bones_b["Chest"].head_3d, (0.0, 0.0, 1.0))

    def test_controller_armature_state_guards_list_search_and_symmetry_undo(self):
        doc = Document.new()
        p_l = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Sleeve_L")
        p_r = doc.add_rectangle_piece((-0.3, 0.0), (-0.1, 0.2), name="Sleeve_R")
        self.assertIsNotNone(
            link_existing_pieces(doc, piece_a_id=p_l.id, piece_b_id=p_r.id, mode=SymmetryMode.MIRROR_LR)
        )

        view = ViewTransform2D(pan_x=0.0, pan_y=0.0, zoom=1000.0)
        ctrl = EditorController(doc=doc, view=view)
        ctrl.screen_size = (1280, 720)
        ctrl.selection.select_piece(p_l.id)

        # 1. AMBIGUOUS 時は Pick Bone / [List] / Shift+B がブロックされ案内メッセージが出る
        changed = ctrl.set_armature_state(
            bones={},
            status="AMBIGUOUS",
            armature_name="",
            candidate_count=2,
        )
        self.assertTrue(changed)
        layout = compute_hud_layout(1280, 720)
        bone_rect = layout.card_fields["target_bone"]
        list_rect = layout.card_fields["target_bone_list"]

        ctrl.handle_event(EditorEvent(screen_pos=_center(bone_rect), is_press=True, button="LEFT"))
        self.assertFalse(ctrl.picking_bone)
        self.assertEqual(ctrl.status_message, trans("Multiple armatures found: select target armature in N-Panel"))

        ctrl.handle_event(EditorEvent(screen_pos=_center(list_rect), is_press=True, button="LEFT"))
        self.assertFalse(ctrl.request_bone_search)

        ctrl.handle_event(EditorEvent(key="B", shift=True))
        self.assertFalse(ctrl.request_bone_search)

        # 2. 同一状態での再呼び出しは False（不要な再描画なし）
        self.assertFalse(
            ctrl.set_armature_state(bones={}, status="AMBIGUOUS", armature_name="", candidate_count=2)
        )

        # 3. ボーンあり状態へ遷移し、[List] クリック / Shift+B で検索要求が立つこと
        bones = {
            "UpperArm.L": BoneInfo3D(name="UpperArm.L", head_3d=(0.2, 0, 1.3), tail_3d=(0.5, 0, 1.1)),
            "UpperArm.R": BoneInfo3D(name="UpperArm.R", head_3d=(-0.2, 0, 1.3), tail_3d=(-0.5, 0, 1.1)),
        }
        self.assertTrue(
            ctrl.set_armature_state(bones=bones, status="EXPLICIT", armature_name="HeroRig", candidate_count=2)
        )

        ctrl.handle_event(EditorEvent(screen_pos=_center(list_rect), is_press=True, button="LEFT"))
        self.assertTrue(ctrl.request_bone_search)
        ctrl.request_bone_search = False

        ctrl.handle_event(EditorEvent(key="B", shift=True))
        self.assertTrue(ctrl.request_bone_search)
        ctrl.request_bone_search = False

        # 4. assign_target_bone_to_selected_pieces で対称ボーン反転 + Undo/Redo が動くこと
        self.assertTrue(ctrl.assign_target_bone_to_selected_pieces("UpperArm.L"))
        self.assertEqual(ctrl.doc.placements[p_l.id].target_bone, "UpperArm.L")
        self.assertEqual(ctrl.doc.placements[p_r.id].target_bone, "UpperArm.R")

        # 同じボーンを再適用しても履歴を増やさない
        self.assertFalse(ctrl.assign_target_bone_to_selected_pieces("UpperArm.L"))

        # Undo -> 両側クリア、Redo -> 復元
        ctrl.handle_event(EditorEvent(ctrl=True, key="Z"))
        self.assertFalse(ctrl.doc.placements.get(p_l.id) and ctrl.doc.placements[p_l.id].target_bone)
        ctrl.handle_event(EditorEvent(ctrl=True, shift=True, key="Z"))
        self.assertEqual(ctrl.doc.placements[p_l.id].target_bone, "UpperArm.L")
        self.assertEqual(ctrl.doc.placements[p_r.id].target_bone, "UpperArm.R")

        # 5. ボーンが空になると picking_bone は安全に解除される
        ctrl.picking_bone = True
        ctrl.hovered_bone = "UpperArm.L"
        ctrl.set_armature_state(bones={}, status="NONE", armature_name="", candidate_count=0)
        self.assertFalse(ctrl.picking_bone)
        self.assertEqual(ctrl.hovered_bone, "")

    def test_cards_and_renderer_missing_bone_and_header_badges(self):
        doc = Document.new()
        p1 = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Front")
        p2 = doc.add_rectangle_piece((0.3, 0.0), (0.5, 0.2), name="Back")
        doc.placements[p1.id] = Placement(piece_id=p1.id, target_bone="MissingSpine")
        doc.placements[p2.id] = Placement(piece_id=p2.id, target_bone="MissingSpine")

        bones = {"Spine": BoneInfo3D(name="Spine", head_3d=(0, 0, 0), tail_3d=(0, 0, 1))}

        ctrl = EditorController(doc=doc)
        ctrl.screen_size = (1280, 720)
        ctrl.selection.select_piece(p1.id)

        # 単一選択: Missing 表示
        lines_single = format_selection_card_lines(
            doc,
            ctrl.selection,
            bones=bones,
            armature_status="AUTO",
        )
        self.assertTrue(any(f"MissingSpine ({trans('Missing')})" in ln for ln in lines_single))

        # 複数選択: Missing 表示
        ctrl.selection.toggle_piece(p2.id)
        lines_multi = format_selection_card_lines(
            doc,
            ctrl.selection,
            bones=bones,
            armature_status="AUTO",
        )
        self.assertTrue(any(f"MissingSpine ({trans('Missing')})" in ln for ln in lines_multi))

        # ヘッダーの AUTO / AMBIGUOUS 表示と [List] ボタン描画
        ctrl.set_armature_state(bones=bones, status="AUTO", armature_name="AvatarRig", candidate_count=1)
        cmds_auto = build_render_commands(doc, ctrl, screen_size=(1280, 720))
        texts_auto = [c.text for c in cmds_auto if c.kind == DrawCommandKind.TEXT]
        self.assertTrue(any(f"{trans('Armature')}: {trans('Auto')} (AvatarRig)" in t for t in texts_auto))
        self.assertTrue(any(t == trans("List") for t in texts_auto))

        ctrl.set_armature_state(bones={}, status="AMBIGUOUS", armature_name="", candidate_count=3)
        cmds_amb = build_render_commands(doc, ctrl, screen_size=(1280, 720))
        texts_amb = [c.text for c in cmds_amb if c.kind == DrawCommandKind.TEXT]
        self.assertTrue(any(f"{trans('Select in N-Panel')} (3)" in t for t in texts_amb))

    def test_collect_missing_target_bones_and_sync_helper(self):
        doc = Document.new()
        p1 = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Front")
        p2 = doc.add_rectangle_piece((0.3, 0.0), (0.5, 0.2), name="Sleeve")
        doc.placements[p1.id] = Placement(piece_id=p1.id, target_bone="Spine")
        doc.placements[p2.id] = Placement(piece_id=p2.id, target_bone="OldArm")

        bones = {"Spine": BoneInfo3D(name="Spine", head_3d=(0, 0, 0), tail_3d=(0, 0, 1))}
        self.assertEqual(collect_missing_target_bones(doc, bones), [("Sleeve", "OldArm")])
        self.assertEqual(
            collect_missing_target_bones(doc, {}),
            [("Front", "Spine"), ("Sleeve", "OldArm")],
        )

        # sync_active_pattern_editor_armature の差分判定確認
        arm = _make_armature("SoloRig", [("Spine", (0, 0, 0), (0, 0, 1))])
        sc = SimpleNamespace(objects=[arm], taremin_pattern_armature=None)
        ctrl = EditorController(doc=doc)
        fake_op = SimpleNamespace(
            _session_closed=False,
            _session_scene=sc,
            controller=ctrl,
            armature_obj=None,
            all_bones_data=[],
        )

        prev_op = pattern_ops._active_pattern_editor_op
        prev_canvas = pattern_ops._active_pattern_editor_canvas
        try:
            pattern_ops._active_pattern_editor_op = fake_op
            with patch.object(pattern_ops, "tag_redraw_view3d") as mock_redraw:
                # 初回同期は差分ありで True + tag_redraw 発火
                self.assertTrue(pattern_ops.sync_active_pattern_editor_armature(scene=sc))
                self.assertIs(fake_op.armature_obj, arm)
                self.assertEqual(ctrl.armature_status, "AUTO")
                self.assertEqual(len(fake_op.all_bones_data), 1)
                mock_redraw.assert_called_once()

                # 変化なしの2回目は False + tag_redraw スキップ
                mock_redraw.reset_mock()
                self.assertFalse(pattern_ops.sync_active_pattern_editor_armature(scene=sc))
                mock_redraw.assert_not_called()
        finally:
            pattern_ops._active_pattern_editor_op = prev_op
            pattern_ops._active_pattern_editor_canvas = prev_canvas

    def test_operator_registration_and_select_bone_lifecycle(self):
        from taremin_cloth import operators as ops_facade
        from taremin_cloth import ops as ops_pkg

        self.assertIn(pattern_ops.TAREMIN_OT_pattern_select_bone, ops_pkg.OPERATOR_CLASSES)
        self.assertIn("TAREMIN_OT_pattern_select_bone", ops_pkg.__all__)
        self.assertIn(pattern_ops.TAREMIN_OT_pattern_select_bone, ops_facade.classes)
        self.assertTrue(hasattr(ops_facade, "TAREMIN_OT_pattern_select_bone"))

        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Front")
        ctrl = EditorController(doc=doc)
        bones = {
            "Spine": BoneInfo3D(name="Spine", head_3d=(0, 0, 0), tail_3d=(0, 0, 1)),
            "Chest": BoneInfo3D(name="Chest", head_3d=(0, 0, 1), tail_3d=(0, 0, 2)),
        }

        prev_op = pattern_ops._active_pattern_editor_op
        prev_canvas = pattern_ops._active_pattern_editor_canvas
        try:
            # 未起動時は poll=False
            pattern_ops._active_pattern_editor_op = None
            self.assertFalse(pattern_ops.TAREMIN_OT_pattern_select_bone.poll(None))

            fake_op = SimpleNamespace(_session_closed=False, controller=ctrl)
            pattern_ops._active_pattern_editor_op = fake_op

            # ボーン空 / ピース未選択時は poll=False
            self.assertFalse(pattern_ops.TAREMIN_OT_pattern_select_bone.poll(None))
            ctrl.set_armature_state(bones=bones, status="AUTO", armature_name="Rig", candidate_count=1)
            self.assertFalse(pattern_ops.TAREMIN_OT_pattern_select_bone.poll(None))

            # 両方揃えば poll=True
            ctrl.selection.select_piece(p.id)
            self.assertTrue(pattern_ops.TAREMIN_OT_pattern_select_bone.poll(None))

            # _get_bone_search_items が __CLEAR__ + 全ボーンを返しキャッシュへ保持すること
            items = pattern_ops._get_bone_search_items(None, None)
            self.assertEqual(items[0][0], pattern_ops._BONE_SEARCH_CLEAR_ID)
            self.assertEqual([it[0] for it in items[1:]], ["Spine", "Chest"])
            self.assertEqual(pattern_ops._bone_search_items_cache, items)

            # invoke: invoke_search_popup があれば RUNNING_MODAL、無ければ CANCELLED
            op_inst = SimpleNamespace(bone_name="Spine")
            wm_ok = SimpleNamespace(invoke_search_popup=MagicMock())
            res_ok = pattern_ops.TAREMIN_OT_pattern_select_bone.invoke(
                op_inst, SimpleNamespace(window_manager=wm_ok), None
            )
            self.assertEqual(res_ok, {'RUNNING_MODAL'})
            wm_ok.invoke_search_popup.assert_called_once_with(op_inst)

            res_cancel = pattern_ops.TAREMIN_OT_pattern_select_bone.invoke(
                op_inst, SimpleNamespace(window_manager=None), None
            )
            self.assertEqual(res_cancel, {'CANCELLED'})

            # execute: 割当および __CLEAR__ 解除 + tag_redraw_view3d
            ctx = SimpleNamespace(scene=SimpleNamespace())
            with patch.object(pattern_ops, "tag_redraw_view3d") as mock_redraw:
                res_exec = pattern_ops.TAREMIN_OT_pattern_select_bone.execute(op_inst, ctx)
                self.assertEqual(res_exec, {'FINISHED'})
                self.assertEqual(ctrl.doc.placements[p.id].target_bone, "Spine")
                mock_redraw.assert_called_once_with(ctx)

                op_clear = SimpleNamespace(bone_name=pattern_ops._BONE_SEARCH_CLEAR_ID)
                res_clear = pattern_ops.TAREMIN_OT_pattern_select_bone.execute(op_clear, ctx)
                self.assertEqual(res_clear, {'FINISHED'})
                self.assertEqual(ctrl.doc.placements[p.id].target_bone, "")
        finally:
            pattern_ops._active_pattern_editor_op = prev_op
            pattern_ops._active_pattern_editor_canvas = prev_canvas

    def test_editor_invoke_modal_search_build_and_close_warnings(self):
        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Front")
        doc.placements[p.id] = Placement(piece_id=p.id, target_bone="MissingBone")

        arm_a = _make_armature("ArmA", [("Spine", (0, 0, 0), (0, 0, 1))])
        arm_b = _make_armature("ArmB", [("Spine", (0, 0, 1), (0, 0, 2))])
        scene = SimpleNamespace(
            name="Scene",
            objects=[arm_a, arm_b],
            taremin_pattern_armature=None,
            taremin_pattern_document=doc.to_json(),
            taremin_pattern_editor_active=False,
        )
        rv3d = SimpleNamespace(
            view_perspective="PERSP",
            view_rotation=SimpleNamespace(copy=lambda: "rot"),
            view_location=SimpleNamespace(copy=lambda: "loc"),
            view_distance=3.0,
        )
        space = SimpleNamespace(
            type="VIEW_3D",
            show_region_toolbar=False,
            show_region_tool_header=False,
            region_3d=rv3d,
        )
        area = SimpleNamespace(type="VIEW_3D", spaces=SimpleNamespace(active=space), regions=[])
        ctx = SimpleNamespace(
            scene=scene,
            area=area,
            space_data=space,
            region=SimpleNamespace(width=1280, height=720),
            region_data=rv3d,
            window_manager=SimpleNamespace(modal_handler_add=MagicMock()),
        )
        raw_ev = SimpleNamespace(
            type="MOUSEMOVE",
            value="NOTHING",
            mouse_region_x=100,
            mouse_region_y=100,
            mouse_x=100,
            mouse_y=100,
            shift=False,
            ctrl=False,
            alt=False,
            unicode="",
        )

        prev_op = pattern_ops._active_pattern_editor_op
        prev_canvas = pattern_ops._active_pattern_editor_canvas
        pattern_ops._active_pattern_editor_op = None
        pattern_ops._active_pattern_editor_canvas = None
        try:
            op = SimpleNamespace(report=MagicMock())
            op._modal_impl = lambda c, e: pattern_ops.TAREMIN_OT_pattern_editor._modal_impl(op, c, e)
            op._finish = lambda c: pattern_ops.TAREMIN_OT_pattern_editor._finish(op, c)

            # 1. invoke: AMBIGUOUS 時に警告 status_message が設定される
            with patch.object(pattern_ops, "is_interactive_active", return_value=False), \
                    patch.object(pattern_ops, "stop_animation"), \
                    patch.object(pattern_ops, "load_document_from_scene", return_value=doc), \
                    patch.object(pattern_ops, "sync_view2d_from_region_3d"), \
                    patch.object(pattern_ops, "get_viewport_overlay_offsets", return_value=(0.0, 0.0, 0.0, 0.0)), \
                    patch.object(pattern_ops, "PatternCanvasRenderer", return_value=MagicMock()), \
                    patch.object(pattern_ops, "tag_redraw_view3d"):
                res = pattern_ops.TAREMIN_OT_pattern_editor.invoke(op, ctx, raw_ev)
            self.assertEqual(res, {'RUNNING_MODAL'})
            self.assertEqual(op.controller.armature_status, "AMBIGUOUS")
            self.assertEqual(
                op.controller.status_message,
                trans("Multiple armatures found: select target armature in N-Panel"),
            )

            # 2. _modal_impl: request_bone_search 検知で pattern_select_bone('INVOKE_DEFAULT') 起動
            op.controller.request_bone_search = True
            with patch.object(pattern_ops.bpy.ops.taremin_cloth, "pattern_select_bone", create=True) as mock_search_op, \
                    patch.object(pattern_ops, "tag_redraw_view3d"):
                res_search = op._modal_impl(ctx, raw_ev)
            self.assertEqual(res_search, {'RUNNING_MODAL'})
            self.assertFalse(op.controller.request_bone_search)
            mock_search_op.assert_called_once_with('INVOKE_DEFAULT')

            # 3. _modal_impl: request_build 時の WARNING 通知
            scene.taremin_pattern_armature = arm_a
            op.controller.request_build = True
            op.report.reset_mock()
            with patch.object(pattern_ops, "save_document_to_scene"), \
                    patch.object(pattern_ops, "build_garment_mesh_in_place"), \
                    patch.object(pattern_ops, "tag_redraw_view3d"):
                res_build = op._modal_impl(ctx, raw_ev)
            self.assertEqual(res_build, {'RUNNING_MODAL'})
            self.assertEqual(op.report.call_args[0][0], {'WARNING'})
            self.assertIn("MissingBone", op.report.call_args[0][1])

            # 4. _finish 時の報告順序: INFO の後に WARNING（上書きされない）
            op.report.reset_mock()
            with patch.object(pattern_ops, "save_document_to_scene"), \
                    patch.object(pattern_ops, "build_garment_mesh_in_place"), \
                    patch.object(pattern_ops, "tag_redraw_view3d"):
                res_fin = op._finish(ctx)
            self.assertEqual(res_fin, {'FINISHED'})
            self.assertEqual(op.report.call_count, 2)
            self.assertEqual(op.report.call_args_list[0][0][0], {'INFO'})
            self.assertEqual(op.report.call_args_list[1][0][0], {'WARNING'})

            # 5. TAREMIN_OT_close_pattern_editor.execute の報告順序: INFO の後に WARNING
            pattern_ops._active_pattern_editor_op = SimpleNamespace(
                _session_closed=False,
                _session_scene=scene,
                _initial_doc_json=None,
                controller=EditorController(doc=doc),
                canvas=MagicMock(),
            )
            close_op = SimpleNamespace(report=MagicMock())
            with patch.object(pattern_ops, "save_document_to_scene"), \
                    patch.object(pattern_ops, "build_garment_mesh_in_place"), \
                    patch.object(pattern_ops, "tag_redraw_view3d"):
                res_close = pattern_ops.TAREMIN_OT_close_pattern_editor.execute(close_op, ctx)
            self.assertEqual(res_close, {'FINISHED'})
            self.assertEqual(close_op.report.call_count, 2)
            self.assertEqual(close_op.report.call_args_list[0][0][0], {'INFO'})
            self.assertEqual(close_op.report.call_args_list[1][0][0], {'WARNING'})

            # 6. TAREMIN_OT_build_garment.execute の INFO + WARNING
            build_op = SimpleNamespace(target_name="Garment_Cloth", report=MagicMock())
            with patch.object(pattern_ops, "load_document_from_scene", return_value=doc), \
                    patch.object(pattern_ops, "build_garment_mesh_in_place", return_value=SimpleNamespace(name="Garment_Cloth", select_set=MagicMock())), \
                    patch.object(pattern_ops, "tag_redraw_view3d"):
                res_bg = pattern_ops.TAREMIN_OT_build_garment.execute(build_op, ctx)
            self.assertEqual(res_bg, {'FINISHED'})
            self.assertEqual(build_op.report.call_count, 2)
            self.assertEqual(build_op.report.call_args_list[0][0][0], {'INFO'})
            self.assertEqual(build_op.report.call_args_list[1][0][0], {'WARNING'})
        finally:
            pattern_ops._active_pattern_editor_op = prev_op
            pattern_ops._active_pattern_editor_canvas = prev_canvas

    def test_depsgraph_frame_handlers_properties_callback_and_panel_ui(self):
        from taremin_cloth import panels, properties

        # 1. depsgraph_update_post / frame_change_post の登録・呼出・解除
        fake_handlers = SimpleNamespace(
            load_pre=[],
            load_post=[],
            depsgraph_update_post=[],
            frame_change_post=[],
        )
        prev_op = pattern_ops._active_pattern_editor_op
        prev_canvas = pattern_ops._active_pattern_editor_canvas
        try:
            pattern_ops._active_pattern_editor_op = None
            with patch.object(pattern_ops.bpy.app, "handlers", fake_handlers), \
                    patch.object(pattern_ops, "tag_redraw_view3d"):
                pattern_ops.register_pattern_editor_handlers()
                self.assertIn(pattern_ops._on_pattern_editor_depsgraph_update, fake_handlers.depsgraph_update_post)
                self.assertIn(pattern_ops._on_pattern_editor_frame_change, fake_handlers.frame_change_post)

                # 未起動時は同期を行わない
                with patch.object(pattern_ops, "sync_active_pattern_editor_armature") as mock_sync:
                    pattern_ops._on_pattern_editor_depsgraph_update(SimpleNamespace())
                    pattern_ops._on_pattern_editor_frame_change(SimpleNamespace())
                    mock_sync.assert_not_called()

                    # 起動中は sync_active_pattern_editor_armature が呼ばれる
                    sc_dummy = SimpleNamespace()
                    pattern_ops._active_pattern_editor_op = SimpleNamespace(_session_closed=False)
                    pattern_ops._on_pattern_editor_depsgraph_update(sc_dummy, None)
                    pattern_ops._on_pattern_editor_frame_change(sc_dummy, None)
                    self.assertEqual(mock_sync.call_count, 2)

                pattern_ops.unregister_pattern_editor_handlers()
                self.assertNotIn(pattern_ops._on_pattern_editor_depsgraph_update, fake_handlers.depsgraph_update_post)
                self.assertNotIn(pattern_ops._on_pattern_editor_frame_change, fake_handlers.frame_change_post)
        finally:
            pattern_ops._active_pattern_editor_op = prev_op
            pattern_ops._active_pattern_editor_canvas = prev_canvas

        # 2. properties の poll / update コールバック
        arm_obj = _make_armature("Hero", [("Spine", (0, 0, 0), (0, 0, 1))])
        mesh_obj = SimpleNamespace(name="Body", type='MESH')
        self.assertTrue(properties._poll_pattern_armature(None, arm_obj))
        self.assertFalse(properties._poll_pattern_armature(None, mesh_obj))
        self.assertFalse(properties._poll_pattern_armature(None, None))

        sc_owner = SimpleNamespace()
        ctx_prop = SimpleNamespace(scene=sc_owner)
        with patch.object(pattern_ops, "sync_active_pattern_editor_armature") as mock_sync_prop:
            properties._on_pattern_armature_updated(sc_owner, ctx_prop)
            mock_sync_prop.assert_called_once_with(context=ctx_prop, scene=sc_owner, force_redraw=True)

        # 3. panels._draw_pattern_drafting_box の AUTO / AMBIGUOUS 表示
        def _run_panel_draw(scene_obj):
            layout = MagicMock()
            ctx_panel = SimpleNamespace(scene=scene_obj)
            with patch.object(panels, "_get_panel_reference_image_info", return_value=None):
                panels._draw_pattern_drafting_box(layout, ctx_panel)
            return layout

        sc_auto = SimpleNamespace(
            objects=[arm_obj],
            taremin_pattern_armature=None,
            taremin_pattern_editor_active=False,
        )
        layout_auto = _run_panel_draw(sc_auto)
        box_auto = layout_auto.box.return_value
        prop_calls = [c.args for c in box_auto.row.return_value.prop.call_args_list]
        self.assertTrue(any(args[1] == "taremin_pattern_armature" for args in prop_calls))
        label_texts_auto = [c.kwargs.get("text", "") for c in box_auto.label.call_args_list]
        self.assertTrue(any(f"{trans('Auto')}: Hero" == txt for txt in label_texts_auto))

        arm_2 = _make_armature("Hero2", [])
        sc_amb = SimpleNamespace(
            objects=[arm_obj, arm_2],
            taremin_pattern_armature=None,
            taremin_pattern_editor_active=False,
        )
        layout_amb = _run_panel_draw(sc_amb)
        box_amb = layout_amb.box.return_value
        warn_row = box_amb.row.return_value
        self.assertTrue(warn_row.alert)
        warn_labels = [c.kwargs.get("text", "") for c in warn_row.label.call_args_list]
        self.assertIn(trans("Multiple armatures found: please select one"), warn_labels)

    def test_renderer_no_placement_highlight_truncation_and_mixed_missing(self):
        doc = Document.new()
        p1 = doc.add_rectangle_piece((0.0, 0.0), (0.2, 0.2), name="Front")
        p2 = doc.add_rectangle_piece((0.3, 0.0), (0.5, 0.2), name="Back")
        bones = {"Spine": BoneInfo3D(name="Spine", head_3d=(0, 0, 0), tail_3d=(0, 0, 1))}

        # 1. Placement 未作成ピースで picking_bone=True 時にシアン枠が描画される
        ctrl = EditorController(doc=doc)
        ctrl.screen_size = (1280, 720)
        ctrl.selection.select_piece(p1.id)
        ctrl.set_armature_state(bones=bones, status="AUTO", armature_name="Hero", candidate_count=1)
        ctrl.picking_bone = True
        cmds_pick = build_render_commands(doc, ctrl, screen_size=(1280, 720))
        cyan_rects = [c for c in cmds_pick if c.kind == DrawCommandKind.RECT and c.color == (0.2, 0.85, 1.0, 1.0)]
        self.assertEqual(len(cyan_rects), 1)

        # 2. アクティブピース(p1)に Placement 無し・非アクティブピース(p2)に Missing あり -> オレンジ警告枠描画
        ctrl.picking_bone = False
        doc.placements[p2.id] = Placement(piece_id=p2.id, target_bone="MissingBackBone")
        ctrl.selection.select_piece(p2.id, add=True)
        ctrl.selection.active_piece_id = p1.id
        cmds_miss = build_render_commands(doc, ctrl, screen_size=(1280, 720))
        warn_rects = [c for c in cmds_miss if c.kind == DrawCommandKind.RECT and c.color == (1.0, 0.55, 0.2, 0.95)]
        self.assertEqual(len(warn_rects), 1)

        # 3. 複数ピースで異なるボーン名かつ一部 Missing -> Mixed (Missing) 表示
        doc.placements[p1.id] = Placement(piece_id=p1.id, target_bone="Spine")
        lines_mixed = format_selection_card_lines(doc, ctrl.selection, bones=bones, armature_status="AUTO")
        self.assertTrue(
            any(f"{trans('Mixed')} ({trans('Missing')})" in ln for ln in lines_mixed)
        )

        # 4. 長大ボーン名（日本語・英語混在）でも (Missing) が欠落せず省略されること
        doc.placements[p1.id] = Placement(piece_id=p1.id, target_bone="非常に長い日本語ボーン名_SuperLongBoneName_01")
        ctrl.selection.select_piece(p1.id)
        lines_long = format_selection_card_lines(doc, ctrl.selection, bones=bones, armature_status="AUTO")
        bone_line = next(ln for ln in lines_long if ln.startswith(f"{trans('Bone')}: "))
        self.assertIn("...", bone_line)
        self.assertIn(f"({trans('Missing')})", bone_line)

        # 5. 狭い画面幅でヘッダー右側アーマチュア表示が左文字列と重ならず右端もはみ出さないこと
        doc.name = "非常に長い型紙ドキュメント名_GarmentPattern"
        ctrl.set_armature_state(
            bones=bones,
            status="EXPLICIT",
            armature_name="とても長いキャラクターアーマチュア名_Rig",
            candidate_count=2,
        )
        layout_narrow = compute_hud_layout(480, 400)
        cmds_narrow = build_render_commands(doc, ctrl, screen_size=(480, 400))
        header_texts = [
            c for c in cmds_narrow
            if c.kind == DrawCommandKind.TEXT and layout_narrow.header_bar.y <= c.points[0][1] <= layout_narrow.header_bar.top
        ]
        if len(header_texts) >= 2:
            left_cmd, right_cmd = header_texts[0], header_texts[1]
            self.assertGreater(right_cmd.points[0][0], left_cmd.points[0][0])
            self.assertLess(right_cmd.points[0][0], layout_narrow.header_bar.right)

        # 6. ボーン構成変化時の hovered_bone クリアおよび利用可能遷移時の案内クリア
        ctrl.set_armature_state(bones={}, status="AMBIGUOUS", armature_name="", candidate_count=2)
        ctrl.status_message = trans("Multiple armatures found: select target armature in N-Panel")
        ctrl.hovered_bone = "OldHover"
        ctrl.set_armature_state(bones=bones, status="EXPLICIT", armature_name="Hero", candidate_count=2)
        self.assertEqual(ctrl.hovered_bone, "")
        self.assertEqual(ctrl.status_message, "")


if __name__ == "__main__":
    unittest.main()
