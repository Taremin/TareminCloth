# -*- coding: utf-8 -*-
"""Milestone 4: 2D型紙オペレーター (pattern.py)."""

import math
from typing import Optional
import bpy
from bpy.types import Operator
from mathutils import Euler, Quaternion
try:
    from bpy_extras.io_utils import ExportHelper, ImportHelper
except Exception:
    class ExportHelper:
        filepath: str = ""
    class ImportHelper:
        filepath: str = ""

from .. import i18n
from .wrinkle import find_nearest_bone_to_mouse
from ..pattern.bridge import load_document_from_scene, save_document_to_scene
from ..pattern.build import build_garment_mesh_in_place, collect_missing_target_bones
from ..pattern.canvas import PatternCanvasRenderer
from ..pattern.document import Document
from ..pattern.editor import EditorController, EditorEvent
from ..pattern.keymap import resolve_tool_hotkey
from ..pattern.placement import sync_document_to_proxy_objects, sync_proxy_objects_to_document
from ..properties import FloatProperty, StringProperty, EnumProperty, BoolProperty
from ..utils.drawing import (
    clear_init_overlay_info,
    clear_overlay_caches,
    is_interactive_active,
    set_init_overlay_info,
    set_toast_overlay_info,
)
from ..utils.logger import logger
from ..utils.view3d import (
    extract_armature_bones_for_canvas,
    get_viewport_overlay_offsets,
    is_mouse_over_viewport_chrome,
    pan_region_3d_by_pixels,
    resolve_pattern_armature,
    stop_animation,
    sync_view2d_from_region_3d,
    tag_redraw_view3d,
    zoom_region_3d,
)

# 現在起動中の型紙エディタモーダルセッション参照（パネル等からの即時同期およびライフサイクル管理用）
_active_pattern_editor_op = None
_active_pattern_editor_canvas = None


def set_active_pattern_editor_op(op) -> None:
    """現在起動中の型紙エディタモーダルオペレーター（またはテスト用モック）を登録する."""
    global _active_pattern_editor_op, _active_pattern_editor_canvas
    _active_pattern_editor_op = op
    try:
        _active_pattern_editor_canvas = getattr(op, "canvas", None) if op is not None else None
    except ReferenceError:
        _active_pattern_editor_canvas = None


def clear_active_pattern_editor_op() -> None:
    """起動中の型紙エディタ参照をクリアする."""
    global _active_pattern_editor_op, _active_pattern_editor_canvas
    _active_pattern_editor_op = None
    _active_pattern_editor_canvas = None


def _is_pattern_editor_op_alive(op) -> bool:
    """渡された型紙エディタオペレータが生存中の有効なセッションかを返す."""
    if op is None:
        return False
    try:
        # MagicMock 等では _session_closed が Truthy なモックになるため厳密に `is True` で判定する
        if getattr(op, "_session_closed", False) is True:
            return False
        # Blender側でモーダルが破棄済みの場合は属性アクセス時に ReferenceError となる
        getattr(op, "controller", None)
        getattr(op, "canvas", None)
        return True
    except ReferenceError:
        return False
    except Exception:
        return False


def is_pattern_editor_active(*, scene=None) -> bool:
    """現在有効な2D型紙エディタセッションが稼働中かどうかを返す."""
    del scene  # シーン引数付き呼び出しの将来互換性を保持
    return _is_pattern_editor_op_alive(_active_pattern_editor_op)


def _sync_pattern_editor_active_flag(*, scene=None, active: bool) -> None:
    """シーン上の taremin_pattern_editor_active フラグをセッション状態と同期する."""
    target_state = bool(active)
    if scene is not None:
        try:
            if hasattr(scene, "taremin_pattern_editor_active"):
                scene.taremin_pattern_editor_active = target_state
        except (ReferenceError, AttributeError):
            pass
    if not target_state:
        scenes = getattr(getattr(bpy, "data", None), "scenes", None)
        if scenes is not None:
            try:
                for sc in scenes:
                    try:
                        if getattr(sc, "taremin_pattern_editor_active", False) is True:
                            sc.taremin_pattern_editor_active = False
                    except (ReferenceError, AttributeError):
                        pass
            except Exception:
                pass


def _resolve_editor_space_and_rv3d(op, *, context=None):
    """復元対象となる SpaceView3D と RegionView3D を安全に解決する."""
    area = None
    if op is not None:
        try:
            saved_area = getattr(op, "_editor_area", None)
            if saved_area is not None and getattr(saved_area, "type", "") == 'VIEW_3D':
                area = saved_area
        except (ReferenceError, AttributeError):
            area = None

    if area is None and context is not None:
        try:
            ctx_area = getattr(context, "area", None)
            if ctx_area is not None and getattr(ctx_area, "type", "") == 'VIEW_3D':
                area = ctx_area
        except (ReferenceError, AttributeError):
            area = None

    space = None
    rv3d = None
    if context is not None:
        try:
            ctx_space = getattr(context, "space_data", None)
            if ctx_space is not None and getattr(ctx_space, "type", "") == 'VIEW_3D':
                if area is None or getattr(area, "spaces", None) is None:
                    space = ctx_space
                else:
                    active_space = getattr(area.spaces, "active", None)
                    space = active_space or ctx_space
        except (ReferenceError, AttributeError):
            pass

    if space is None and area is not None:
        try:
            space = getattr(getattr(area, "spaces", None), "active", None)
        except (ReferenceError, AttributeError):
            space = None

    if space is not None:
        try:
            rv3d = getattr(space, "region_3d", None)
        except (ReferenceError, AttributeError):
            rv3d = None

    if rv3d is None and context is not None:
        try:
            rv3d = getattr(context, "region_data", None)
        except (ReferenceError, AttributeError):
            rv3d = None

    return space, rv3d


def _has_existing_garment_object(scene) -> bool:
    """シーン内に既存のビルド済み衣装オブジェクト（Garment_Cloth）が存在するかを返す."""
    if scene is None:
        return False
    objects = getattr(scene, "objects", None)
    if objects is None:
        return False
    try:
        return "Garment_Cloth" in objects
    except Exception:
        return False


def _is_same_scene(scene_a, scene_b) -> bool:
    """2つのシーン参照が同一Blenderシーンを指すかポインタ/比較で判定する."""
    if scene_a is scene_b:
        return True
    if scene_a is None or scene_b is None:
        return False
    ptr_a = getattr(scene_a, "as_pointer", None)
    ptr_b = getattr(scene_b, "as_pointer", None)
    if callable(ptr_a) and callable(ptr_b):
        try:
            return ptr_a() == ptr_b()
        except Exception:
            pass
    try:
        return scene_a == scene_b
    except Exception:
        return False


def _cleanup_pattern_editor_session(
    op,
    *,
    context=None,
    save_and_build: bool = False,
    save_doc_on_cancel: bool = False,
    reason: str = "",
) -> str:
    """型紙エディタセッションの後始末を一元的にかつ冪等に実行し、ビルド警告文があれば返す."""
    del reason  # 将来の診断ログ拡張用に理由識別子を受け取る
    global _active_pattern_editor_op, _active_pattern_editor_canvas

    already_closed = False
    ctrl = None
    canvas = None
    op_scene = None
    initial_doc_json = None
    build_warn_msg = ""

    if op is not None:
        try:
            already_closed = getattr(op, "_session_closed", False) is True
            op._session_closed = True
        except (ReferenceError, AttributeError):
            already_closed = False

        if not already_closed:
            try:
                ctrl = getattr(op, "controller", None)
            except (ReferenceError, AttributeError):
                ctrl = None
            try:
                canvas = getattr(op, "canvas", None)
            except (ReferenceError, AttributeError):
                canvas = None
            try:
                op_scene = getattr(op, "_session_scene", None)
            except (ReferenceError, AttributeError):
                op_scene = None
            try:
                initial_doc_json = getattr(op, "_initial_doc_json", None)
            except (ReferenceError, AttributeError):
                initial_doc_json = None

            # 1. ツールバー（Tパネル）およびツールヘッダー表示状態の復元
            try:
                space, rv3d = _resolve_editor_space_and_rv3d(op, context=context)
                if space is not None and getattr(space, "type", "") == 'VIEW_3D':
                    if hasattr(op, "_orig_show_toolbar"):
                        space.show_region_toolbar = op._orig_show_toolbar
                    if hasattr(op, "_orig_show_tool_header"):
                        space.show_region_tool_header = op._orig_show_tool_header

                # 2. 3Dビューポートカメラの復元
                if rv3d is not None and hasattr(op, "_orig_view_perspective"):
                    rv3d.view_perspective = op._orig_view_perspective
                    rv3d.view_rotation = op._orig_view_rotation
                    rv3d.view_location = op._orig_view_location
                    rv3d.view_distance = op._orig_view_distance
            except Exception:
                pass

    # 3. 描画ハンドラの解除（op 側が ReferenceError でも退避参照から重複なく確実に解除する）
    fallback_canvas = _active_pattern_editor_canvas
    targets = (canvas,) if fallback_canvas is canvas else (canvas, fallback_canvas)
    for target_canvas in targets:
        if target_canvas is not None:
            try:
                target_canvas.unregister_handler()
            except Exception:
                pass

    # 4. グローバル参照の解放
    if op is None or _active_pattern_editor_op is op or not _is_pattern_editor_op_alive(_active_pattern_editor_op):
        clear_active_pattern_editor_op()
    else:
        _active_pattern_editor_canvas = None

    # 5. シーンフラグの完全リセット
    ctx_scene = getattr(context, "scene", None) if context is not None else None
    _sync_pattern_editor_active_flag(scene=op_scene, active=False)
    _sync_pattern_editor_active_flag(scene=ctx_scene, active=False)

    # 6. 通常終了時はドキュメント保存および（変更時または未ビルド時）3D衣装メッシュの自動ビルドを実行
    #    Modal cancel 時も未保存編集がある場合はドキュメントのみ保存して編集ロストを防ぐ
    if not already_closed and ctrl is not None:
        target_scene = ctx_scene or op_scene
        if target_scene is not None:
            doc_changed = True
            if initial_doc_json is not None:
                try:
                    doc_changed = ctrl.doc.to_json() != initial_doc_json
                except Exception:
                    doc_changed = True

            if save_and_build:
                try:
                    save_document_to_scene(ctrl.doc, scene=target_scene)
                except Exception as exc:
                    logger.warning(f"[Pattern] Auto save on editor close error: {exc}")
                if doc_changed or not _has_existing_garment_object(target_scene):
                    try:
                        build_garment_mesh_in_place(ctrl.doc, scene=target_scene)
                        build_warn_msg = _build_missing_bone_warning_message(ctrl.doc, target_scene)
                    except Exception as exc:
                        logger.warning(f"[Pattern] Auto build on editor close error: {exc}")
            elif save_doc_on_cancel and doc_changed:
                try:
                    save_document_to_scene(ctrl.doc, scene=target_scene)
                except Exception as exc:
                    logger.warning(f"[Pattern] Auto save on editor cancel error: {exc}")

    # 7. 再描画要求
    if context is not None:
        try:
            tag_redraw_view3d(context)
        except Exception:
            pass
    return build_warn_msg


def get_active_pattern_editor_controller():
    """現在起動中の型紙エディタの EditorController を返す. 未起動・無効時は None."""
    op = _active_pattern_editor_op
    if op is None:
        return None
    try:
        if getattr(op, "_session_closed", False) is True:
            clear_active_pattern_editor_op()
            return None
        return getattr(op, "controller", None)
    except ReferenceError:
        clear_active_pattern_editor_op()
        return None


def _build_missing_bone_warning_message(doc: Document, scene) -> str:
    """ビルド対象の未解決ボーンまたは複数アーマチュア未選択に関する警告メッセージを返す."""
    if doc is None or scene is None:
        return ""
    res = resolve_pattern_armature(scene)
    bones = extract_armature_bones_for_canvas(scene, armature_obj=res.armature)
    missing = collect_missing_target_bones(doc, bones)
    if not missing:
        return ""

    if res.status == "AMBIGUOUS":
        return i18n.trans(
            "Multiple armatures found without selection; bone placement fell back to non-bone transform."
        )

    unique_bones = list(dict.fromkeys(b_name for _, b_name in missing))
    preview = ", ".join(unique_bones[:3])
    if len(unique_bones) > 3:
        preview = f"{preview} (+{len(unique_bones) - 3})"
    return f"{i18n.trans('Missing target bone(s) fell back to non-bone transform')}: {preview}"


def sync_active_pattern_editor_armature(
    *,
    context=None,
    scene=None,
    force_redraw: bool = False,
) -> bool:
    """起動中パターンエディタのアーマチュア参照とボーンキャッシュを最新状態に同期する."""
    op = _active_pattern_editor_op
    if op is None or not _is_pattern_editor_op_alive(op):
        return False
    try:
        if getattr(op, "_session_closed", False) is True:
            return False
        ctrl = getattr(op, "controller", None)
        if ctrl is None:
            return False

        op_scene = getattr(op, "_session_scene", None)
        if scene is not None and op_scene is not None and not _is_same_scene(scene, op_scene):
            return False
        target_scene = op_scene or scene or (getattr(context, "scene", None) if context is not None else None)
        if target_scene is None:
            return False

        res = resolve_pattern_armature(target_scene)
        bones = extract_armature_bones_for_canvas(target_scene, armature_obj=res.armature)
        op.armature_obj = res.armature
        changed = ctrl.set_armature_state(
            bones=bones,
            status=res.status,
            armature_name=res.armature_name,
            candidate_count=len(res.candidate_names),
        )
        if changed:
            op.all_bones_data = [b.to_overlay_tuple() for b in bones.values()]
        if changed or force_redraw:
            redraw_ctx = context or getattr(bpy, "context", None)
            if redraw_ctx is not None:
                tag_redraw_view3d(redraw_ctx)
        return changed
    except ReferenceError:
        clear_active_pattern_editor_op()
        return False
    except Exception as exc:
        logger.warning(f"[Pattern] Failed to sync active pattern editor armature: {exc}")
        return False


def get_active_pattern_canvas():
    """現在起動中の型紙エディタの PatternCanvasRenderer を返す. 未起動・無効時は None."""
    op = _active_pattern_editor_op
    if op is None:
        return None
    try:
        if getattr(op, "_session_closed", False) is True:
            clear_active_pattern_editor_op()
            return None
        return getattr(op, "canvas", None)
    except ReferenceError:
        clear_active_pattern_editor_op()
        return None


class TAREMIN_OT_edit_pattern_proxies_3d(Operator):
    """Document内の全型紙ピースに対する3D配置プロキシを生成・同期して編集可能にするオペレーター"""
    bl_idname = "taremin_cloth.edit_pattern_proxies_3d"
    bl_label = "Edit 3D Proxies"
    bl_description = "Generate or update 3D arrangement proxy wireframes for all pattern pieces"
    bl_translation_context = i18n.CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if is_interactive_active():
            return False
        scene = getattr(context, "scene", None)
        raw_doc = getattr(scene, "taremin_pattern_document", "") if scene else ""
        return bool(raw_doc and raw_doc.strip())

    def execute(self, context):
        doc = load_document_from_scene(context.scene)
        if not doc.pieces:
            self.report({'WARNING'}, i18n.trans("No pattern pieces found in document"))
            return {'CANCELLED'}

        proxies = sync_document_to_proxy_objects(context, doc)
        save_document_to_scene(doc, scene=context.scene, push_undo=False)

        if proxies:
            for o in getattr(context, "selected_objects", []):
                o.select_set(False)
            for p_obj in proxies:
                p_obj.select_set(True)
            view_layer = getattr(context, "view_layer", None)
            if view_layer is not None:
                view_layer.objects.active = proxies[0]
            try:
                bpy.ops.view3d.view_selected()
            except Exception:
                pass

        tag_redraw_view3d(context)
        self.report({'INFO'}, i18n.trans("Synced %d 3D pattern proxy object(s)") % len(proxies))
        return {'FINISHED'}


class TAREMIN_OT_sync_pattern_proxies_3d(Operator):
    """3D配置プロキシオブジェクトの移動・回転をDocument.placementsへ書き戻すオペレーター"""
    bl_idname = "taremin_cloth.sync_pattern_proxies_3d"
    bl_label = "Sync 3D Proxies"
    bl_description = "Apply 3D proxy object positions and rotations back to the pattern document"
    bl_translation_context = i18n.CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if is_interactive_active():
            return False
        scene = getattr(context, "scene", None)
        raw_doc = getattr(scene, "taremin_pattern_document", "") if scene else ""
        return bool(raw_doc and raw_doc.strip())

    def execute(self, context):
        doc = load_document_from_scene(context.scene)
        if not doc.pieces:
            self.report({'WARNING'}, i18n.trans("No pattern pieces found in document"))
            return {'CANCELLED'}

        modified = sync_proxy_objects_to_document(context, doc)
        active_ctrl = get_active_pattern_editor_controller()
        if active_ctrl is not None:
            if sync_proxy_objects_to_document(context, active_ctrl.doc):
                active_ctrl.is_dirty = True
                modified = True

        if modified:
            save_document_to_scene(doc, scene=context.scene)
            tag_redraw_view3d(context)
            self.report({'INFO'}, i18n.trans("Synced 3D proxy transforms to pattern document"))
        else:
            self.report({'INFO'}, i18n.trans("No 3D proxy changes detected"))
        return {'FINISHED'}


def _format_pattern_editor_active_diagnostics(context) -> str:
    """パターンエディタ既起動時および不整合検知時の診断文字列を組み立てる（副作用なし）."""
    scene = getattr(context, "scene", None)
    scene_name = getattr(scene, "name", None) if scene is not None else None
    active_flag = getattr(scene, "taremin_pattern_editor_active", None) if scene is not None else None
    area = getattr(context, "area", None)
    area_type = getattr(area, "type", None) if area is not None else None

    try:
        interactive_active = is_interactive_active()
    except Exception as exc:
        interactive_active = f"error({type(exc).__name__})"

    # 診断読み取りで _active_pattern_editor_op をクリアしないよう直接参照する
    op = _active_pattern_editor_op
    if op is None:
        op_state = "op_ref=None"
    else:
        try:
            # Blender側でモーダルが破棄済みの場合は属性アクセス時に ReferenceError となる
            ctrl = getattr(op, "controller", None)
            canvas = getattr(op, "canvas", None)
            closed = getattr(op, "_session_closed", False) is True
            if ctrl is not None:
                ctrl_state = (
                    f"controller(tool={getattr(ctrl, 'active_tool_name', None)!r}, "
                    f"modal_input={getattr(ctrl, 'is_modal_input_active', None)}, "
                    f"editing_field={getattr(ctrl, 'editing_field', None)!r}, "
                    f"picking_bone={getattr(ctrl, 'picking_bone', None)}, "
                    f"sliding_field={getattr(ctrl, 'sliding_field', None)!r}, "
                    f"has_transform={getattr(ctrl, 'transform_session', None) is not None}, "
                    f"request_close={getattr(ctrl, 'request_close', None)})"
                )
            else:
                ctrl_state = "controller=None"

            if canvas is not None:
                canvas_state = (
                    f"canvas(handler_2d={getattr(canvas, '_handler', None) is not None}, "
                    f"handler_3d={getattr(canvas, '_handler_3d', None) is not None})"
                )
            else:
                canvas_state = "canvas=None"

            op_state = f"op_ref=present, op_rna_alive=True, closed={closed}, {ctrl_state}, {canvas_state}"
        except ReferenceError:
            op_state = "op_ref=present, op_rna_alive=False(ReferenceError)"
        except Exception as exc:
            op_state = f"op_ref=present, op_inspect_error={type(exc).__name__}({exc})"

    return (
        f"scene={scene_name!r}, flag={active_flag!r}, area={area_type!r}, "
        f"interactive={interactive_active!r}, {op_state}"
    )


class TAREMIN_OT_pattern_editor(Operator):
    """2D型紙・縫合エディタを開くモーダルオペレーター"""
    bl_idname = "taremin_cloth.pattern_editor"
    bl_label = "Open Pattern Editor"
    bl_description = "Open the 2D garment pattern drafting and seam editing canvas"
    bl_translation_context = i18n.CONTEXT

    def invoke(self, context, event):
        scene = getattr(context, "scene", None)
        scene_flag = bool(getattr(scene, "taremin_pattern_editor_active", False))
        op_ref = _active_pattern_editor_op
        op_alive = _is_pattern_editor_op_alive(op_ref)

        if op_alive:
            try:
                diag = _format_pattern_editor_active_diagnostics(context)
            except Exception as exc:
                diag = f"diagnostics_error={type(exc).__name__}({exc})"
            if not scene_flag:
                # セッション実体が生存しているのにシーンフラグだけ False になった不整合を検出・修復
                logger.warning(
                    f"[Pattern] Detected active pattern editor session with False scene flag (syncing): {diag}"
                )
                _sync_pattern_editor_active_flag(scene=scene, active=True)
            else:
                logger.warning(f"[Pattern] Cannot open pattern editor (already active): {diag}")
            self.report({'WARNING'}, i18n.trans("Pattern editor is already active"))
            return {'CANCELLED'}

        # 生存セッション不在にもかかわらずフラグや参照が残っている不正状態を検出し、記録した上で復旧
        if scene_flag or op_ref is not None or _active_pattern_editor_canvas is not None:
            try:
                diag = _format_pattern_editor_active_diagnostics(context)
            except Exception as exc:
                diag = f"diagnostics_error={type(exc).__name__}({exc})"
            logger.warning(f"[Pattern] Detected stale pattern editor state (cleaning up): {diag}")
            _cleanup_pattern_editor_session(
                op_ref,
                context=context,
                save_and_build=False,
                reason="stale_state_recovery",
            )

        if is_interactive_active():
            self.report({'WARNING'}, i18n.trans("Cannot open pattern editor during interactive simulation"))
            return {'CANCELLED'}

        self._session_closed = False
        self._session_scene = scene
        self._editor_area = getattr(context, "area", None)
        self.controller = None
        self.canvas = None

        try:
            # タイムラインアニメーション再生中の場合は停止
            stop_animation(context)

            # 既存のSpaceView3D設定をバックアップし、被り防止のためTパネル（Toolbar）およびツールヘッダーを非表示化
            space = getattr(context, "space_data", None)
            if space and getattr(space, "type", "") == 'VIEW_3D':
                self._orig_show_toolbar = getattr(space, "show_region_toolbar", False)
                space.show_region_toolbar = False
                self._orig_show_tool_header = getattr(space, "show_region_tool_header", False)
                space.show_region_tool_header = False

            doc = load_document_from_scene(scene)
            if getattr(doc, "_load_failed", False):
                self.report(
                    {'WARNING'},
                    i18n.trans("Failed to parse saved pattern JSON. Started empty with save lock enabled."),
                )
            try:
                self._initial_doc_json = doc.to_json()
            except Exception:
                self._initial_doc_json = None
            self.controller = EditorController(doc=doc)
            region = getattr(context, "region", None)
            rv3d = getattr(context, "region_data", None)
            if region:
                self.controller.screen_size = (region.width, region.height)

            # 3Dビューポートカメラのバックアップと正面正投影 (Front Ortho) 設定
            if rv3d:
                try:
                    self._orig_view_perspective = rv3d.view_perspective
                    self._orig_view_rotation = rv3d.view_rotation.copy()
                    self._orig_view_location = rv3d.view_location.copy()
                    self._orig_view_distance = rv3d.view_distance
                    rv3d.view_perspective = 'ORTHO'
                    # 正面 (-Y から +Y を見る)
                    rv3d.view_rotation = Quaternion((0.7071068, 0.7071068, 0.0, 0.0))
                except Exception:
                    pass

            # シーン内アーマチュアから単一ルールで解決しボーン情報 (BoneInfo3D) を抽出
            arm_res = resolve_pattern_armature(scene)
            bones = extract_armature_bones_for_canvas(scene, armature_obj=arm_res.armature)
            self.armature_obj = arm_res.armature
            self.controller.set_armature_state(
                bones=bones,
                status=arm_res.status,
                armature_name=arm_res.armature_name,
                candidate_count=len(arm_res.candidate_names),
            )
            self.controller.is_dirty = False
            self.all_bones_data = [b.to_overlay_tuple() for b in self.controller.bones.values()]
            if arm_res.status == "AMBIGUOUS":
                self.controller.status_message = self.controller._armature_unavailable_message()

            # 3Dビューポートの投影スケールを2Dキャンバスへ1:1実寸同期
            if region and rv3d:
                sync_view2d_from_region_3d(region, rv3d, view_2d=self.controller.view)

            # 初期オフセットの算出
            lo, ro, to, bo = get_viewport_overlay_offsets(area=getattr(context, "area", None))
            self.controller.left_offset = lo
            self.controller.right_offset = ro
            self.controller.top_offset = to
            self.controller.bottom_offset = bo

            self.canvas = PatternCanvasRenderer(self.controller)
            self.canvas.register_handler()

            self._pan_dragging = False
            self._last_mouse = (float(event.mouse_region_x), float(event.mouse_region_y))

            context.window_manager.modal_handler_add(self)
            set_active_pattern_editor_op(self)
            _sync_pattern_editor_active_flag(scene=scene, active=True)
            tag_redraw_view3d(context)
            self.report({'INFO'}, i18n.trans("Opened Pattern Editor (Press Esc to close)"))
            return {'RUNNING_MODAL'}
        except Exception as exc:
            logger.error(f"[Pattern] Failed to open pattern editor: {exc}", exc_info=True)
            _cleanup_pattern_editor_session(
                self,
                context=context,
                save_and_build=False,
                reason="invoke_error",
            )
            self.report({'ERROR'}, f"Failed to open pattern editor: {exc}")
            return {'CANCELLED'}

    def modal(self, context, event):
        if getattr(self, "_session_closed", False) is True:
            return {'FINISHED'}
        try:
            return self._modal_impl(context, event)
        except Exception as exc:
            logger.error(f"[Pattern] Unhandled exception in pattern editor modal: {exc}", exc_info=True)
            _cleanup_pattern_editor_session(
                self,
                context=context,
                save_and_build=False,
                reason="modal_error",
            )
            self.report({'ERROR'}, f"Pattern editor stopped due to error: {exc}")
            return {'CANCELLED'}

    def _modal_impl(self, context, event):
        region = getattr(context, "region", None)
        rv3d = getattr(context, "region_data", None)
        if region:
            self.controller.screen_size = (region.width, region.height)

        # 各パネル（ヘッダー・ツールヘッダー・T/Nパネル）のオーバーレイ幅・高さを同期してHUDオフセット設定
        lo, ro, to, bo = get_viewport_overlay_offsets(area=getattr(context, "area", None))
        self.controller.left_offset = lo
        self.controller.right_offset = ro
        self.controller.top_offset = to
        self.controller.bottom_offset = bo

        mx = float(event.mouse_region_x)
        my = float(event.mouse_region_y)
        dx = mx - self._last_mouse[0]
        dy = my - self._last_mouse[1]
        self._last_mouse = (mx, my)

        # Nパネル・ヘッダー等のUIクローム上の操作はエディタのモーダル入力中でない限りBlender側へパススルー
        if (
            not self.controller.is_modal_input_active
            and not self._pan_dragging
            and is_mouse_over_viewport_chrome(
                getattr(context, "area", None),
                mouse_x=float(event.mouse_x),
                mouse_y=float(event.mouse_y),
            )
            and event.type in (
                'LEFTMOUSE',
                'SELECTMOUSE',
                'RIGHTMOUSE',
                'ACTIONMOUSE',
                'MIDDLEMOUSE',
                'WHEELUPMOUSE',
                'WHEELDOWNMOUSE',
                'WHEELINMOUSE',
                'WHEELOUTMOUSE',
                'MOUSEMOVE',
                'INBETWEEN_MOUSEMOVE',
            )
        ):
            return {'PASS_THROUGH'}

        # 中ボタンドラッグによる Pan 移動 (3Dビューポートと1:1連動)
        if event.type == 'MIDDLEMOUSE':
            if event.value == 'PRESS':
                self._pan_dragging = True
                return {'RUNNING_MODAL'}
            elif event.value == 'RELEASE':
                self._pan_dragging = False
                return {'RUNNING_MODAL'}

        if self._pan_dragging and event.type == 'MOUSEMOVE':
            if rv3d and region:
                pan_region_3d_by_pixels(rv3d, dx_px=dx, dy_px=dy, zoom_px_per_m=self.controller.view.zoom)
                sync_view2d_from_region_3d(region, rv3d, view_2d=self.controller.view)
            else:
                self.controller.view.pan_x += dx
                self.controller.view.pan_y += dy
            tag_redraw_view3d(context)
            return {'RUNNING_MODAL'}

        # マウスホイールによるズーム (3Dビューポートと1:1連動)
        if event.type in ('WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'WHEELINMOUSE', 'WHEELOUTMOUSE'):
            factor = 1.15 if event.type in ('WHEELUPMOUSE', 'WHEELINMOUSE') else 0.85
            if rv3d and region:
                zoom_region_3d(rv3d, factor=factor)
                if not sync_view2d_from_region_3d(region, rv3d, view_2d=self.controller.view):
                    self.controller.view.zoom_at((mx, my), factor)
            else:
                self.controller.view.zoom_at((mx, my), factor)
            tag_redraw_view3d(context)
            return {'RUNNING_MODAL'}

        # Pick Bone モード中のマウス移動によるホバーボーン検出（確定・解除・キャンセルは controller.handle_event へ委譲）
        if self.controller.picking_bone and event.type == 'MOUSEMOVE':
            b_name = find_nearest_bone_to_mouse(
                context,
                self.armature_obj,
                (float(event.mouse_x), float(event.mouse_y)),
                all_bones_data=self.all_bones_data,
            )
            if (b_name or "") != self.controller.hovered_bone:
                self.controller.hovered_bone = b_name or ""
                tag_redraw_view3d(context)

        # テンキー視点切り替え (正面: NUMPAD_1, 側面: NUMPAD_3, 上面: NUMPAD_7)
        if self.controller.editing_field is None and event.value == 'PRESS' and rv3d:
            if event.type == 'NUMPAD_1':
                e = Euler((math.radians(90.0), 0.0, math.radians(180.0) if event.ctrl else 0.0))
                rv3d.view_rotation = e.to_quaternion()
                if not event.ctrl and region:
                    sync_view2d_from_region_3d(region, rv3d, view_2d=self.controller.view)
                tag_redraw_view3d(context)
                return {'RUNNING_MODAL'}
            elif event.type == 'NUMPAD_3':
                e = Euler((math.radians(90.0), 0.0, math.radians(-90.0) if event.ctrl else math.radians(90.0)))
                rv3d.view_rotation = e.to_quaternion()
                tag_redraw_view3d(context)
                return {'RUNNING_MODAL'}
            elif event.type == 'NUMPAD_7':
                e = Euler((math.radians(180.0) if event.ctrl else 0.0, 0.0, 0.0))
                rv3d.view_rotation = e.to_quaternion()
                tag_redraw_view3d(context)
                return {'RUNNING_MODAL'}

        # ツール切替キーおよび寸法線トグル (keymap.resolve_tool_hotkey 委譲、数字キーのみ)
        if event.value == 'PRESS' and not event.ctrl and not event.alt and not event.shift:
            if not self.controller.is_modal_input_active:
                tool_name = resolve_tool_hotkey(event.type)
                if tool_name and tool_name in self.controller.tools:
                    self.controller.set_active_tool(tool_name)
                    tag_redraw_view3d(context)
                    return {'RUNNING_MODAL'}
                if event.type == 'L':
                    self.controller.show_lengths = not self.controller.show_lengths
                    tag_redraw_view3d(context)
                    return {'RUNNING_MODAL'}

        # 終了キー (ESC: モーダル操作・ドラッグ・変形中は中断せず controller 側でキャンセルさせる)
        if event.type == 'ESC' and event.value == 'PRESS' and not self.controller.is_modal_input_active:
            if self.controller.preview_points or self.controller.preview_seam_candidates:
                tool = self.controller.active_tool
                if tool:
                    tool.cancel(self.controller)
                tag_redraw_view3d(context)
                return {'RUNNING_MODAL'}
            return self._finish(context)

        # イベント配送
        is_mouse_button = event.type in ('LEFTMOUSE', 'SELECTMOUSE', 'RIGHTMOUSE', 'ACTIONMOUSE', 'MIDDLEMOUSE')
        is_double_click = (event.value == 'DOUBLE_CLICK' and is_mouse_button)
        is_press = (event.value in ('PRESS', 'DOUBLE_CLICK') and is_mouse_button)
        is_release = (event.value == 'RELEASE' and is_mouse_button)
        is_move = (event.type == 'MOUSEMOVE')
        button = "LEFT" if event.type in ('LEFTMOUSE', 'SELECTMOUSE') else "RIGHT" if event.type in ('RIGHTMOUSE', 'ACTIONMOUSE') else "MIDDLE" if event.type == 'MIDDLEMOUSE' else ""
        if event.value == 'PRESS' and not is_mouse_button:
            key = "ESCAPE" if event.type == 'ESC' else event.type
            unicode_char = getattr(event, "unicode", "") or ""
        else:
            key = ""
            unicode_char = ""

        ed_event = EditorEvent(
            screen_pos=(mx, my),
            is_press=is_press,
            is_release=is_release,
            is_move=is_move,
            is_double_click=is_double_click,
            button=button,
            shift=event.shift,
            ctrl=event.ctrl,
            alt=event.alt,
            key=key,
            unicode=unicode_char,
        )

        if key:
            logger.debug(f"[Pattern] Modal Key: key='{key}', ctrl={event.ctrl}, shift={event.shift}, alt={event.alt}")

        consumed = self.controller.handle_event(ed_event)
        if key:
            logger.debug(f"[Pattern] Modal handle_event returned: consumed={consumed}")

        if self.controller.request_bone_search:
            self.controller.request_bone_search = False
            try:
                bpy.ops.taremin_cloth.pattern_select_bone('INVOKE_DEFAULT')
            except Exception as exc:
                logger.warning(f"[Pattern] Failed to open bone search popup: {exc}")
            tag_redraw_view3d(context)
            return {'RUNNING_MODAL'}

        # Pick Bone モード開始直後の初期ホバーボーン設定
        if self.controller.picking_bone and not self.controller.hovered_bone:
            b_name = find_nearest_bone_to_mouse(
                context,
                self.armature_obj,
                (float(event.mouse_x), float(event.mouse_y)),
                all_bones_data=self.all_bones_data,
            )
            self.controller.hovered_bone = b_name or ""

        # HUDからのビルド要求または終了要求の即時処理
        if self.controller.request_build:
            self.controller.request_build = False
            save_document_to_scene(self.controller.doc, scene=context.scene)
            try:
                build_garment_mesh_in_place(self.controller.doc, scene=context.scene)
                warn_msg = _build_missing_bone_warning_message(self.controller.doc, context.scene)
                if warn_msg:
                    self.controller.status_message = warn_msg
                    self.report({'WARNING'}, warn_msg)
                else:
                    self.report({'INFO'}, i18n.trans("Built 3D garment mesh"))
            except Exception as e:
                self.report({'ERROR'}, f"Build failed: {e}")
            tag_redraw_view3d(context)
            return {'RUNNING_MODAL'}

        if self.controller.request_close:
            self.controller.request_close = False
            return self._finish(context)

        if self.controller.is_dirty:
            tag_redraw_view3d(context)
            self.controller.is_dirty = False

        if consumed:
            return {'RUNNING_MODAL'}

        if event.type == 'ESC' and event.value == 'PRESS':
            return self._finish(context)

        # 型紙エディタ起動中は、Blender 本体のショートカット（Cのサークル選択、Iのキーフレーム挿入等）の
        # 誤爆を防ぐため、単独キー押下イベントはすべて捕捉してパススルーしない
        if event.value == 'PRESS' and not event.ctrl and not event.alt:
            return {'RUNNING_MODAL'}

        return {'PASS_THROUGH'}

    def _finish(self, context):
        warn_msg = _cleanup_pattern_editor_session(
            self,
            context=context,
            save_and_build=True,
            reason="finished",
        )
        self.report({'INFO'}, i18n.trans("Closed Pattern Editor"))
        if warn_msg:
            self.report({'WARNING'}, warn_msg)
        return {'FINISHED'}

    def cancel(self, context):
        logger.info("[Pattern] Pattern editor modal cancelled by Blender")
        _cleanup_pattern_editor_session(
            self,
            context=context,
            save_and_build=False,
            save_doc_on_cancel=True,
            reason="cancelled",
        )


class TAREMIN_OT_close_pattern_editor(Operator):
    """起動中の2D型紙・縫合エディタを閉じるオペレーター"""
    bl_idname = "taremin_cloth.close_pattern_editor"
    bl_label = "Close Pattern Editor"
    bl_description = "Close the active 2D garment pattern drafting editor"
    bl_translation_context = i18n.CONTEXT

    @classmethod
    def poll(cls, context):
        scene = getattr(context, "scene", None)
        return is_pattern_editor_active(scene=scene) or bool(
            getattr(scene, "taremin_pattern_editor_active", False)
        )

    def execute(self, context):
        op_ref = _active_pattern_editor_op
        if _is_pattern_editor_op_alive(op_ref):
            warn_msg = _cleanup_pattern_editor_session(
                op_ref,
                context=context,
                save_and_build=True,
                reason="close_operator",
            )
            self.report({'INFO'}, i18n.trans("Closed Pattern Editor"))
            if warn_msg:
                self.report({'WARNING'}, warn_msg)
            return {'FINISHED'}

        try:
            diag = _format_pattern_editor_active_diagnostics(context)
        except Exception as exc:
            diag = f"diagnostics_error={type(exc).__name__}({exc})"
        logger.warning(f"[Pattern] Close requested without active session (cleaning up): {diag}")
        _cleanup_pattern_editor_session(
            op_ref,
            context=context,
            save_and_build=False,
            reason="close_stale",
        )
        self.report({'INFO'}, i18n.trans("Closed Pattern Editor"))
        return {'FINISHED'}


_BONE_SEARCH_CLEAR_ID = "__CLEAR__"
_bone_search_items_cache: list[tuple[str, str, str]] = []


def _get_bone_search_items(_self, context):
    """ボーン検索ポップアップ用の EnumProperty アイテム一覧を返す（GC 対策キャッシュ保持）."""
    global _bone_search_items_cache
    ctrl = get_active_pattern_editor_controller()
    if ctrl is not None and ctrl.bones:
        bone_names = list(ctrl.bones.keys())
    else:
        sc = getattr(context, "scene", None) if context is not None else None
        bones_map = extract_armature_bones_for_canvas(sc) if sc is not None else {}
        bone_names = list(bones_map.keys())

    items: list[tuple[str, str, str]] = [
        (
            _BONE_SEARCH_CLEAR_ID,
            i18n.trans("(None / Clear)"),
            i18n.trans("Clear target bone assignment"),
        )
    ]
    for name in bone_names:
        items.append((name, name, ""))
    _bone_search_items_cache = items
    return _bone_search_items_cache


class TAREMIN_OT_pattern_select_bone(Operator):
    """対象アーマチュアのボーン一覧から検索して選択中ピースへ割り当てるオペレーター"""

    bl_idname = "taremin_cloth.pattern_select_bone"
    bl_label = "Select Target Bone"
    bl_description = "Search and assign a target bone from the pattern armature to selected pieces"
    bl_translation_context = i18n.CONTEXT
    bl_property = "bone_name"

    bone_name: EnumProperty(
        name="Target Bone",
        description="Bone to assign to the selected pattern pieces",
        items=_get_bone_search_items,
    )

    @classmethod
    def poll(cls, context):
        ctrl = get_active_pattern_editor_controller()
        return bool(ctrl and ctrl.bones and ctrl.selection.piece_ids)

    def invoke(self, context, event):
        wm = getattr(context, "window_manager", None)
        if wm is not None and hasattr(wm, "invoke_search_popup"):
            wm.invoke_search_popup(self)
            return {'RUNNING_MODAL'}
        return {'CANCELLED'}

    def execute(self, context):
        ctrl = get_active_pattern_editor_controller()
        if ctrl is None:
            return {'CANCELLED'}
        target = "" if self.bone_name == _BONE_SEARCH_CLEAR_ID else str(self.bone_name or "")
        ctrl.assign_target_bone_to_selected_pieces(target)
        tag_redraw_view3d(context)
        return {'FINISHED'}


class TAREMIN_OT_build_garment(Operator):
    """型紙パーツ群から単一3D衣装メッシュを統合生成するオペレーター"""
    bl_idname = "taremin_cloth.build_garment"
    bl_label = "Build 3D Garment"
    bl_description = "Assemble all active 2D pattern pieces into a single 3D cloth simulation mesh"
    bl_translation_context = i18n.CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    target_name: StringProperty(
        name="Target Mesh Name",
        description="Name of the assembled garment mesh object",
        default="Garment_Cloth",
    )

    @classmethod
    def poll(cls, context):
        # シミュレーション実行中はトポロジー変更をロック
        if is_interactive_active():
            return False
        scene = getattr(context, "scene", None)
        raw_doc = getattr(scene, "taremin_pattern_document", "") if scene else ""
        return bool(raw_doc and raw_doc.strip())

    def execute(self, context):
        raw_doc = getattr(context.scene, "taremin_pattern_document", "")
        if not (raw_doc and raw_doc.strip()):
            self.report({'WARNING'}, i18n.trans("No active pattern pieces found in scene"))
            return {'CANCELLED'}

        doc = load_document_from_scene(context.scene)
        if not doc.pieces:
            self.report({'WARNING'}, i18n.trans("No active pattern pieces found in scene"))
            return {'CANCELLED'}

        # 3D配置プロキシがシーンに存在する場合は最新のトランスフォームをDocumentへ同期
        if hasattr(context.scene, "objects"):
            try:
                if sync_proxy_objects_to_document(context, doc):
                    save_document_to_scene(doc, scene=context.scene, push_undo=False)
            except Exception as exc:
                logger.warning(f"[Pattern] Proxy sync before build failed: {exc}")

        try:
            obj = build_garment_mesh_in_place(
                doc,
                target_object_name=self.target_name,
                scene=context.scene,
            )
            if not obj:
                self.report({'WARNING'}, i18n.trans("Failed to build garment mesh"))
                return {'CANCELLED'}

            for o in getattr(context, "selected_objects", []):
                o.select_set(False)
            obj.select_set(True)
            view_layer = getattr(context, "view_layer", None)
            if view_layer is not None:
                view_layer.objects.active = obj
            try:
                bpy.ops.view3d.view_selected()
            except Exception:
                pass
            tag_redraw_view3d(context)
            self.report({'INFO'}, i18n.trans("Successfully built garment mesh: %s") % obj.name)
            warn_msg = _build_missing_bone_warning_message(doc, context.scene)
            if warn_msg:
                self.report({'WARNING'}, warn_msg)
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'}, i18n.trans("Failed to build garment: %s") % str(e))
            return {'CANCELLED'}


def _reset_object_cloth_caches_after_remesh(obj, *, context=None) -> None:
    """replace_original=True 後に旧メッシュのシミュレータ・レスト座標・バックアップ・オーバーレイを一括破棄し再確定する"""
    from ..engine.cache import cache_rest_positions, clear_simulator_for_object
    from ..utils import topology

    clear_simulator_for_object(obj.name)
    topology.clear_pre_subdivision_backup(obj)
    for prop in (
        "_taremin_cloth_rest_positions",
        "_taremin_cloth_rest_signature",
        "_taremin_cloth_is_deformed",
        "_taremin_cloth_cross_subdiv_map",
    ):
        if prop in obj:
            try:
                del obj[prop]
            except Exception:
                pass
    cache_rest_positions(obj, force=True)
    clear_overlay_caches()
    if context is not None:
        tag_redraw_view3d(context)


def _copy_property_group_recursive(src_pg, dst_pg) -> None:
    """PropertyGroup（ネストした PointerProperty 含む、CollectionProperty 除外）を再帰コピーする"""
    for prop in src_pg.bl_rna.properties:
        pid = prop.identifier
        if pid == "rna_type" or prop.type == 'COLLECTION':
            continue
        if prop.type == 'POINTER' and hasattr(prop, "fixed_type"):
            try:
                sub_src = getattr(src_pg, pid, None)
                sub_dst = getattr(dst_pg, pid, None)
                if (
                    sub_src is not None
                    and sub_dst is not None
                    and isinstance(sub_src, bpy.types.PropertyGroup)
                    and isinstance(sub_dst, bpy.types.PropertyGroup)
                ):
                    _copy_property_group_recursive(sub_src, sub_dst)
                    continue
            except Exception:
                pass
        if prop.is_readonly:
            continue
        try:
            setattr(dst_pg, pid, getattr(src_pg, pid))
        except Exception:
            pass
    # 2パス目: enable_self_collision / self_collision_purpose / cross_subdivide 等の
    # update コールバックによる自動再計算を打ち消すため、非トリガー属性を元値へ復元する
    _skip_restore_callbacks = frozenset({
        "enable_self_collision",
        "self_collision_purpose",
        "self_collision_algorithm",
        "cross_subdivide",
    })
    for prop in src_pg.bl_rna.properties:
        pid = prop.identifier
        if (
            pid == "rna_type"
            or prop.is_readonly
            or pid in _skip_restore_callbacks
            or prop.type not in ('FLOAT', 'INT', 'BOOLEAN', 'ENUM')
        ):
            continue
        try:
            setattr(dst_pg, pid, getattr(src_pg, pid))
        except Exception:
            pass


def _copy_compatible_modifiers(src_obj, dst_obj) -> None:
    """トポロジー頂点番号に依存しない視覚・仕上げ用モディファイアを複製する"""
    compat_types = {'SOLIDIFY', 'SUBSURF', 'WEIGHTED_NORMAL'}
    for mod in src_obj.modifiers:
        if mod.type not in compat_types:
            continue
        try:
            new_mod = dst_obj.modifiers.new(name=mod.name, type=mod.type)
        except Exception:
            continue
        for prop in mod.bl_rna.properties:
            pid = prop.identifier
            if pid in ("rna_type", "name", "type") or prop.is_readonly:
                continue
            try:
                setattr(new_mod, pid, getattr(mod, pid))
            except Exception:
                pass


def _extract_quad_remesh_source_data(obj, mesh, *, uv_layer):
    """Blender メッシュから Quad リメッシュ用の三角形・コーナー UV・縫合線・属性・伸縮設定を抽出する"""
    import numpy as np
    from ..utils.mesh_extract import (
        extract_mesh_vertices_and_triangles,
        get_cloth_layer_ids,
        get_pin_weights,
    )
    from ..utils.weight_transfer import capture_user_vertex_groups

    positions_3d, tris = extract_mesh_vertices_and_triangles(mesh)
    if tris is None or len(tris) == 0:
        return None

    n_verts = len(positions_3d)
    mat_world = (
        np.array(obj.matrix_world, dtype=np.float32)
        if hasattr(obj, "matrix_world")
        else np.eye(4, dtype=np.float32)
    )
    is_identity_world = bool(
        mat_world.shape == (4, 4) and np.allclose(mat_world, np.eye(4, dtype=np.float32), atol=1e-6)
    )
    if is_identity_world:
        world_positions_3d = positions_3d
    else:
        world_positions_3d = ((positions_3d @ mat_world[:3, :3].T) + mat_world[:3, 3]).astype(np.float32)

    mesh.calc_loop_triangles()
    lt_list = mesh.loop_triangles
    n_tris = len(lt_list)

    tri_uvs = np.zeros((n_tris, 3, 2), dtype=np.float32)
    tri_mats = np.zeros(n_tris, dtype=np.int32)
    tri_smooth = np.zeros(n_tris, dtype=bool)
    uv_data = uv_layer.data
    polys = mesh.polygons

    attr_piece = mesh.attributes.get("pattern_piece_index")
    has_face_piece = bool(attr_piece and attr_piece.domain == 'FACE')
    tri_pieces = np.full(n_tris, -1, dtype=np.int32)

    for fi, lt in enumerate(lt_list):
        li0, li1, li2 = lt.loops[0], lt.loops[1], lt.loops[2]
        uv0 = uv_data[li0].uv
        uv1 = uv_data[li1].uv
        uv2 = uv_data[li2].uv
        tri_uvs[fi, 0, 0] = uv0[0]
        tri_uvs[fi, 0, 1] = uv0[1]
        tri_uvs[fi, 1, 0] = uv1[0]
        tri_uvs[fi, 1, 1] = uv1[1]
        tri_uvs[fi, 2, 0] = uv2[0]
        tri_uvs[fi, 2, 1] = uv2[1]

        poly_idx = lt.polygon_index
        poly = polys[poly_idx]
        tri_mats[fi] = poly.material_index
        tri_smooth[fi] = bool(poly.use_smooth)
        if has_face_piece:
            tri_pieces[fi] = int(attr_piece.data[poly_idx].value)

    # 面に含まれない孤立エッジ（縫合線・BONE_WRAP 中継パス）を抽出
    face_edge_keys = set()
    for poly in polys:
        pverts = poly.vertices
        m = len(pverts)
        for k in range(m):
            a = pverts[k]
            b = pverts[(k + 1) % m]
            face_edge_keys.add((a, b) if a < b else (b, a))

    loose_edges = []
    for edge in mesh.edges:
        a, b = edge.vertices[0], edge.vertices[1]
        key = (a, b) if a < b else (b, a)
        if key not in face_edge_keys:
            loose_edges.append((int(a), int(b)))

    settings = getattr(obj, "taremin_cloth", None)
    vertex_layers = get_cloth_layer_ids(obj, settings=settings, n_verts=n_verts, faces_2d=tris)
    if vertex_layers is None:
        vertex_layers = np.zeros(n_verts, dtype=np.int32)
    else:
        vertex_layers = np.asarray(vertex_layers, dtype=np.int32)

    vertex_pins = get_pin_weights(obj, settings=settings, n_verts=n_verts)
    if vertex_pins is None:
        vertex_pins = np.zeros(n_verts, dtype=np.float32)

    # 元 Piece_* 頂点グループ名を引き継ぐための頂点別マップ
    piece_vg_by_vert: dict[int, list[str]] = {}
    piece_vgs = [vg for vg in obj.vertex_groups if vg.name.startswith("Piece_")]
    if piece_vgs:
        vg_idx_to_name = {vg.index: vg.name for vg in piece_vgs}
        for v in mesh.vertices:
            names = [vg_idx_to_name[g.group] for g in v.groups if g.group in vg_idx_to_name and g.weight > 0.0]
            if names:
                piece_vg_by_vert[v.index] = names

    pin_vg_name = str(getattr(settings, "pin_vertex_group", "") or "") if settings else ""
    user_vg_captured = capture_user_vertex_groups(
        obj,
        mesh,
        exclude_prefixes=("Piece_",),
        exclude_names={"Pin", "Cloth_Pin", pin_vg_name},
        uv_layer=uv_layer,
    )

    # 伸縮グループおよび元レスト座標の退避（QR-03）
    is_deformed = bool(obj.get("_taremin_cloth_is_deformed", False))
    rest_world_positions = None
    if "_taremin_cloth_rest_positions" in obj:
        try:
            raw_rest = obj["_taremin_cloth_rest_positions"]
            if len(raw_rest) == n_verts * 3 * 4:
                rest_local = np.frombuffer(raw_rest, dtype=np.float32).reshape((n_verts, 3)).copy()
                if is_identity_world:
                    rest_world_positions = rest_local
                else:
                    rest_world_positions = ((rest_local @ mat_world[:3, :3].T) + mat_world[:3, 3]).astype(np.float32)
        except Exception:
            rest_world_positions = None

    raw_elastic_groups = []
    if settings and hasattr(settings, "elastic_groups") and len(settings.elastic_groups) > 0:
        n_edges = len(mesh.edges)
        for g in settings.elastic_groups:
            valid_pairs = []
            curr_len = 0.0
            rest_len = 0.0 if rest_world_positions is not None else None
            for e_idx in g.get_edge_indices():
                if 0 <= int(e_idx) < n_edges:
                    me = mesh.edges[int(e_idx)]
                    u, v = int(me.vertices[0]), int(me.vertices[1])
                    valid_pairs.append((u, v))
                    curr_len += float(np.linalg.norm(world_positions_3d[v] - world_positions_3d[u]))
                    if rest_len is not None:
                        rest_len += float(np.linalg.norm(rest_world_positions[v] - rest_world_positions[u]))
            col = tuple(float(c) for c in getattr(g, "color", (0.2, 0.7, 1.0, 1.0))[:4])
            if len(col) < 4:
                col = (0.2, 0.7, 1.0, 1.0)
            raw_elastic_groups.append({
                "name": str(getattr(g, "name", "Elastic Group")),
                "scale": float(getattr(g, "scale", 1.0)),
                "stiffness_multiplier": float(getattr(g, "stiffness_multiplier", 1.0)),
                "shrink_rate": float(getattr(g, "shrink_rate", 0.2)),
                "wait_sewing_closure": float(getattr(g, "wait_sewing_closure", 0.0)),
                "pattern_source_id": str(getattr(g, "pattern_source_id", "") or ""),
                "enabled": bool(getattr(g, "enabled", True)),
                "color": col,
                "orig_edge_pairs": valid_pairs,
                "orig_curr_total_len": curr_len,
                "orig_rest_total_len": rest_len,
            })

    has_string_parts = bool(
        settings and getattr(settings, "string_parts", None) and len(settings.string_parts) > 0
    )

    return {
        "positions_3d": positions_3d,
        "world_positions_3d": world_positions_3d,
        "matrix_world": mat_world,
        "is_identity_world": is_identity_world,
        "tris": tris,
        "tri_uvs": tri_uvs,
        "tri_mats": tri_mats,
        "tri_smooth": tri_smooth,
        "tri_pieces": tri_pieces if has_face_piece else None,
        "loose_edges": loose_edges,
        "vertex_layers": vertex_layers,
        "vertex_pins": vertex_pins,
        "piece_vg_by_vert": piece_vg_by_vert,
        "pin_vg_name": pin_vg_name,
        "user_vg_captured": user_vg_captured,
        "is_deformed": is_deformed,
        "raw_elastic_groups": raw_elastic_groups,
        "has_string_parts": has_string_parts,
    }


def _build_elastic_transfer_specs(scene, *, raw_elastic_groups: list[dict]) -> list:
    """PreparedQuadScene のアイランド UV 対応を用いて ElasticGroupTransferSpec 列を構築する"""
    from ..utils.quad_remesh_prep import ElasticGroupTransferSpec

    if not raw_elastic_groups:
        return []

    island_uv_maps: list[dict[int, object]] = []
    for isl in scene.islands:
        uv_map = {}
        for lv, orig_vi_raw in enumerate(isl.local_to_orig_vi):
            orig_vi = int(orig_vi_raw)
            if orig_vi not in uv_map:
                uv_map[orig_vi] = isl.uvs_2d[lv]
        island_uv_maps.append(uv_map)

    specs: list[ElasticGroupTransferSpec] = []
    for raw in raw_elastic_groups:
        edge_uvs = []
        for u, v in raw["orig_edge_pairs"]:
            matched_uv = None
            for isl, uv_map in zip(scene.islands, island_uv_maps):
                if u in uv_map and v in uv_map:
                    matched_uv = (isl.island_id, uv_map[u], uv_map[v])
                    break
            edge_uvs.append(matched_uv)
        specs.append(
            ElasticGroupTransferSpec(
                name=raw["name"],
                scale=raw["scale"],
                stiffness_multiplier=raw["stiffness_multiplier"],
                shrink_rate=raw["shrink_rate"],
                wait_sewing_closure=raw["wait_sewing_closure"],
                pattern_source_id=raw["pattern_source_id"],
                enabled=raw["enabled"],
                color=raw["color"],
                orig_edge_pairs=raw["orig_edge_pairs"],
                orig_edge_uvs=edge_uvs,
                orig_curr_total_len=raw["orig_curr_total_len"],
                orig_rest_total_len=raw["orig_rest_total_len"],
            )
        )
    return specs


def _apply_merged_quad_mesh_attributes(
    src_obj,
    dst_obj,
    *,
    src_mesh,
    merged,
    scene,
    uv_layer_name: str,
    piece_vg_by_vert: dict[int, list[str]],
    island_smooth_map: Optional[dict[int, bool]] = None,
    user_vg_captured=None,
    pin_vg_name: str = "",
) -> None:
    """統合済み Quad メッシュにループ UV・マテリアル・スムーズ・属性・頂点グループを反映する"""
    import numpy as np
    from ..utils.weight_transfer import apply_transferred_user_vertex_groups

    dst_mesh = dst_obj.data

    # 1. マテリアルスロットとポリゴン別 material_index / use_smooth
    if src_mesh is not None:
        dst_mesh.materials.clear()
        for mat in src_mesh.materials:
            dst_mesh.materials.append(mat)

    n_quads = len(merged.quads)
    n_tris = len(merged.triangles)
    n_faces = len(dst_mesh.polygons)

    if n_faces > 0 and n_faces == (n_quads + n_tris):
        face_mats = np.concatenate([merged.quad_material_indices, merged.tri_material_indices]).astype(np.int32)
        if len(dst_mesh.materials) > 0:
            face_mats = np.clip(face_mats, 0, len(dst_mesh.materials) - 1)
            dst_mesh.polygons.foreach_set("material_index", face_mats)

        if island_smooth_map:
            face_islands = np.concatenate([merged.quad_island_ids, merged.tri_island_ids])
            face_smooth = np.array([bool(island_smooth_map.get(int(iid), False)) for iid in face_islands], dtype=bool)
            dst_mesh.polygons.foreach_set("use_smooth", face_smooth)

        # 2. ループ単位 UV 書き込み（UVシーム結合時もコーナーUVを完全維持）
        new_uv_layer = dst_mesh.uv_layers.new(name=uv_layer_name)
        flat_q_uv = merged.quad_corner_uvs.reshape(-1, 2) if n_quads > 0 else np.zeros((0, 2), dtype=np.float32)
        flat_t_uv = merged.tri_corner_uvs.reshape(-1, 2) if n_tris > 0 else np.zeros((0, 2), dtype=np.float32)
        flat_uvs = np.concatenate([flat_q_uv, flat_t_uv], axis=0).astype(np.float32).ravel()
        if len(flat_uvs) == len(new_uv_layer.data) * 2:
            new_uv_layer.data.foreach_set("uv", flat_uvs)
        else:
            all_uv_faces = list(merged.quad_corner_uvs) + list(merged.tri_corner_uvs)
            for poly, f_uvs in zip(dst_mesh.polygons, all_uv_faces):
                for li, uv in zip(poly.loop_indices, f_uvs):
                    new_uv_layer.data[li].uv = (float(uv[0]), float(uv[1]))

        # 3. pattern_piece_index / cloth_layer 面属性
        face_pieces = np.concatenate([merged.quad_piece_indices, merged.tri_piece_indices]).astype(np.int32)
        attr_piece = dst_mesh.attributes.get("pattern_piece_index") or dst_mesh.attributes.new(
            name="pattern_piece_index", type='INT', domain='FACE'
        )
        attr_piece.data.foreach_set("value", face_pieces)

        face_layers = np.concatenate([merged.quad_cloth_layers, merged.tri_cloth_layers]).astype(np.int32)
        attr_layer = dst_mesh.attributes.get("cloth_layer") or dst_mesh.attributes.new(
            name="cloth_layer", type='INT', domain='FACE'
        )
        attr_layer.data.foreach_set("value", face_layers)

    # 4. 既存の Piece_* / Pin 頂点グループを再構築（カスタム Pin 名も含めてクリア）
    pin_clear_names = {"Cloth_Pin", "Pin"}
    if pin_vg_name:
        pin_clear_names.add(pin_vg_name)
    for vg in list(dst_obj.vertex_groups):
        if vg.name.startswith("Piece_") or vg.name in pin_clear_names:
            dst_obj.vertex_groups.remove(vg)

    # アイランドごとの代表 Piece_* 名を決定
    island_to_piece_name: dict[int, str] = {}
    for isl in scene.islands:
        name_counts: dict[str, int] = {}
        for orig_vi in isl.local_to_orig_vi:
            for nm in piece_vg_by_vert.get(int(orig_vi), ()):
                name_counts[nm] = name_counts.get(nm, 0) + 1
        if name_counts:
            island_to_piece_name[isl.island_id] = max(name_counts, key=name_counts.get)
        elif isl.dominant_piece_index >= 0:
            island_to_piece_name[isl.island_id] = f"Piece_{isl.dominant_piece_index}"

    piece_name_to_verts: dict[str, list[int]] = {}
    for vi, isl_set in enumerate(merged.vertex_island_ids):
        for isl_id in isl_set:
            p_name = island_to_piece_name.get(isl_id)
            if p_name:
                piece_name_to_verts.setdefault(p_name, []).append(vi)

    for p_name, verts in piece_name_to_verts.items():
        if verts:
            vg = dst_obj.vertex_groups.get(p_name) or dst_obj.vertex_groups.new(name=p_name)
            vg.add(verts, 1.0, 'REPLACE')

    # Pin 頂点グループ引き継ぎ
    pin_weights = merged.vertex_pin_weights
    if len(pin_weights) == len(dst_mesh.vertices) and float(np.max(pin_weights)) > 1e-6:
        eff_pin_name = pin_vg_name
        if not eff_pin_name and hasattr(src_obj, "taremin_cloth"):
            eff_pin_name = getattr(src_obj.taremin_cloth, "pin_vertex_group", "") or ""
        if not eff_pin_name:
            eff_pin_name = "Cloth_Pin"
        vg_pin = dst_obj.vertex_groups.get(eff_pin_name) or dst_obj.vertex_groups.new(name=eff_pin_name)
        for vi, w in enumerate(pin_weights):
            fw = float(w)
            if fw > 1e-6:
                vg_pin.add([vi], fw, 'REPLACE')

    # 5. 非 Piece_* / 非 Pin ユーザー定義頂点グループを UV 空間転写で復元
    if user_vg_captured is not None and len(dst_mesh.vertices) > 0:
        n_new_verts = len(dst_mesh.vertices)
        new_vert_uvs = np.zeros((n_new_verts, 2), dtype=np.float32)
        has_face_uv = np.zeros(n_new_verts, dtype=bool)
        short_piece_vert_uvs: dict[str, dict[int, np.ndarray]] = {}

        def _accum_new_uvs(polys: np.ndarray, *, corner_uvs: np.ndarray, isl_ids: np.ndarray) -> None:
            for poly, p_uv, isl_raw in zip(polys, corner_uvs, isl_ids):
                p_name = island_to_piece_name.get(int(isl_raw))
                short_name = (
                    (p_name[len("Piece_"):] if p_name.startswith("Piece_") else p_name)
                    if p_name
                    else ""
                )
                uv_dict = short_piece_vert_uvs.setdefault(short_name, {}) if short_name else None
                for k, vi_raw in enumerate(poly):
                    vi = int(vi_raw)
                    if 0 <= vi < n_new_verts:
                        new_vert_uvs[vi] = p_uv[k]
                        has_face_uv[vi] = True
                        if uv_dict is not None and vi not in uv_dict:
                            uv_dict[vi] = p_uv[k]

        if n_quads > 0:
            _accum_new_uvs(merged.quads, corner_uvs=merged.quad_corner_uvs, isl_ids=merged.quad_island_ids)
        if n_tris > 0:
            _accum_new_uvs(merged.triangles, corner_uvs=merged.tri_corner_uvs, isl_ids=merged.tri_island_ids)
        short_piece_map = {
            (k[len("Piece_"):] if k.startswith("Piece_") else k): v
            for k, v in piece_name_to_verts.items()
        }
        apply_transferred_user_vertex_groups(
            dst_obj,
            captured_weights=user_vg_captured,
            piece_vertex_map=short_piece_map,
            new_vert_uvs=new_vert_uvs,
            has_face_uv=has_face_uv,
            n_new_verts=n_new_verts,
            piece_vert_uvs=short_piece_vert_uvs,
        )


def _apply_remapped_elastic_and_string_settings(
    op,
    dst_obj,
    *,
    remapped_elastics: list,
    had_string_parts: bool,
) -> None:
    """再マッピングされた伸縮バンド群を残余スケール付きで反映し、紐パーツ設定を安全にクリアする"""
    dst_s = getattr(dst_obj, "taremin_cloth", None)
    if dst_s is None:
        return

    if hasattr(dst_s, "elastic_groups"):
        dst_s.elastic_groups.clear()
        adjusted_names: list[str] = []
        skipped_names: list[str] = []
        fallback_names: list[str] = []
        for item in remapped_elastics:
            if not item.edge_indices:
                skipped_names.append(item.spec.name)
                continue
            grp = dst_s.elastic_groups.add()
            grp.name = item.spec.name
            grp.scale = float(item.effective_scale)
            grp.stiffness_multiplier = float(item.spec.stiffness_multiplier)
            grp.shrink_rate = float(item.spec.shrink_rate)
            grp.wait_sewing_closure = float(item.spec.wait_sewing_closure)
            grp.pattern_source_id = item.spec.pattern_source_id
            grp.enabled = bool(item.spec.enabled)
            grp.color = tuple(item.spec.color)
            grp.set_edge_indices(item.edge_indices)
            if item.used_fallback_without_rest:
                fallback_names.append(item.spec.name)
            elif item.was_scale_adjusted:
                adjusted_names.append(item.spec.name)

        if len(dst_s.elastic_groups) == 0:
            dst_s.active_elastic_group_index = 0
        else:
            dst_s.active_elastic_group_index = min(
                max(0, int(getattr(dst_s, "active_elastic_group_index", 0))),
                len(dst_s.elastic_groups) - 1,
            )

        if adjusted_names:
            op.report(
                {'INFO'},
                i18n.trans("Adjusted elastic scale to residual target for: %s") % ", ".join(adjusted_names),
            )
        if fallback_names:
            op.report(
                {'WARNING'},
                i18n.trans("Reset elastic scale to 1.0 (rest positions unavailable) for: %s") % ", ".join(fallback_names),
            )
        if skipped_names:
            op.report(
                {'WARNING'},
                i18n.trans("Skipped elastic group with no matching edges: %s") % ", ".join(skipped_names),
            )

    if had_string_parts and hasattr(dst_s, "string_parts"):
        dst_s.string_parts.clear()
        dst_s.active_string_part_index = 0
        op.report(
            {'WARNING'},
            i18n.trans("Cleared drawstring parts after quad remesh (topology changed)"),
        )


def _copy_taremin_cloth_settings(src_obj, dst_obj) -> None:
    """taremin_cloth プロパティグループの設定値をコピーする"""
    if not hasattr(src_obj, "taremin_cloth") or not hasattr(dst_obj, "taremin_cloth"):
        return
    _copy_property_group_recursive(src_obj.taremin_cloth, dst_obj.taremin_cloth)


class TAREMIN_OT_remesh_to_quad(Operator):
    """シミュレーション済み布メッシュをプロダクションQuadトポロジーに変換するオペレーター"""
    bl_idname = "taremin_cloth.remesh_to_quad"
    bl_label = "Remesh to Quad"
    bl_description = "Convert simulated cloth mesh to production-quality quad topology via barycentric inverse mapping"
    bl_translation_context = i18n.CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    target_quad_size: FloatProperty(
        name="Target Quad Size",
        description="Target grid size for production quad elements",
        default=0.010,
        min=0.002,
        max=0.100,
        unit='LENGTH',
    )
    remesh_mode: EnumProperty(
        name="Merge Mode",
        description="How seams and UV islands are handled in the remeshed garment",
        items=[
            (
                'STATIC_MERGED',
                "Static Merged",
                "Merge seam clusters and UV seams into a single welded 3D mesh without sewing edges",
            ),
            (
                'KEEP_PATTERN',
                "Keep Pattern",
                "Keep UV islands separated and rebuild sewing loose edges",
            ),
        ],
        default='STATIC_MERGED',
    )
    keep_structured_grid: BoolProperty(
        name="Structured Rectangular Grid",
        description="Use pure structured quad grid on convex rectangular pattern islands when aspect fits",
        default=True,
    )
    replace_original: BoolProperty(
        name="Replace Original",
        description="Replace the active cloth object mesh in-place instead of creating a new object",
        default=False,
    )

    @classmethod
    def poll(cls, context):
        if is_interactive_active():
            return False
        obj = context.active_object
        return bool(obj and obj.type == 'MESH' and hasattr(obj, "taremin_cloth") and obj.taremin_cloth.is_cloth)

    def invoke(self, context, event):
        self._from_ui = True
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):
        layout = self.layout
        col = layout.column()
        col.prop(self, "remesh_mode")
        col.prop(self, "target_quad_size")
        col.prop(self, "keep_structured_grid")
        col.prop(self, "replace_original")

    def _prepare_remesh_job(self, context, obj):
        """入力検証・ソース抽出・アイランド分割を実行し、ジョブ辞書を返す"""
        try:
            import taremin_cloth_core as core
        except ImportError:
            self.report({'ERROR'}, i18n.trans("Core engine taremin_cloth_core is not available"))
            return None

        if not hasattr(core, "remesh_cloth_to_quad_3d_ext"):
            self.report({'ERROR'}, i18n.trans("Quad remeshing is not supported in current core module"))
            return None

        from ..engine.cache import _waypoint_managers
        from ..utils.quad_remesh_prep import prepare_quad_remesh_islands

        mesh = obj.data
        uv_layer = (
            mesh.uv_layers.get("UVMap")
            or mesh.uv_layers.get("UVMap_Pattern")
            or mesh.uv_layers.active
        )
        if not uv_layer:
            self.report({'ERROR'}, i18n.trans("No UV map found for 2D pattern inverse mapping"))
            return None

        src = _extract_quad_remesh_source_data(obj, mesh, uv_layer=uv_layer)
        if src is None:
            self.report({'WARNING'}, i18n.trans("Mesh contains no triangles to remesh"))
            return None

        wp_runtime_states = None
        wp_mgr = _waypoint_managers.get(obj.name)
        if wp_mgr is not None and getattr(wp_mgr, "states", None):
            wp_runtime_states = [
                (
                    frozenset((int(st.seam.vert_a), int(st.seam.vert_b))),
                    frozenset(int(x) for x in st.seam.waypoint_indices),
                    bool(st.is_fully_closed),
                    {int(x) for x in st.released_indices},
                )
                for st in wp_mgr.states
            ]

        thickness = float(getattr(getattr(obj, "taremin_cloth", None), "thickness", 0.005) or 0.005)
        wp_merge_dist = max(0.015, thickness * 3.0)

        scene = prepare_quad_remesh_islands(
            src["world_positions_3d"],
            src["tris"],
            triangle_uvs=src["tri_uvs"],
            loose_edges=src["loose_edges"],
            triangle_piece_ids=src["tri_pieces"],
            triangle_material_indices=src["tri_mats"],
            triangle_use_smooth=src["tri_smooth"],
            vertex_cloth_layers=src["vertex_layers"],
            vertex_pin_weights=src["vertex_pins"],
            waypoint_runtime_states=wp_runtime_states,
            waypoint_merge_dist=wp_merge_dist,
            is_deformed=src["is_deformed"],
        )

        # アイランドごとの元スムーズシェーディング過半数マップを取得（前処理時に O(T) 集計済み）
        island_smooth_map: dict[int, bool] = {
            isl.island_id: bool(isl.dominant_use_smooth) for isl in scene.islands
        }

        elastic_specs = _build_elastic_transfer_specs(scene, raw_elastic_groups=src["raw_elastic_groups"])

        return {
            "core": core,
            "obj": obj,
            "mesh": mesh,
            "uv_layer_name": uv_layer.name,
            "src": src,
            "scene": scene,
            "island_smooth_map": island_smooth_map,
            "elastic_specs": elastic_specs,
            "island_outputs": [],
            "next_island_idx": 0,
        }

    def _run_island_step(self, job, island_idx: int) -> None:
        """単一アイランドに対して Rust Quad リメッシュを実行する"""
        import numpy as np

        core = job["core"]
        island = job["scene"].islands[island_idx]
        kwargs = {}
        if len(island.internal_points_2d) > 0:
            kwargs["internal_points_2d"] = island.internal_points_2d
            kwargs["internal_segments_2d"] = island.internal_segments_2d
        out = core.remesh_cloth_to_quad_3d_ext(
            sim_positions_3d=island.positions_3d,
            sim_uvs_2d=island.uvs_2d,
            sim_triangles=island.triangles.astype(np.uint32),
            boundary_loop_2d=island.boundary_loop_2d,
            hole_loops_2d=island.hole_loops_2d,
            target_quad_size=self.target_quad_size,
            boundary_belt_loops=1,
            smoothing_iterations=10,
            keep_structured_when_possible=self.keep_structured_grid,
            target_size_in_3d=True,
            **kwargs,
        )
        job["island_outputs"].append(out)

    def _finalize_remesh_job(self, context, job) -> str:
        """全アイランド出力を統合し、Blenderメッシュ・属性・キャッシュ・設定を確定する"""
        import numpy as np
        from ..utils.quad_remesh_prep import merge_island_outputs, remap_elastic_groups_to_quad_mesh

        obj = job["obj"]
        mesh = job["mesh"]
        src = job["src"]
        scene = job["scene"]
        merged = merge_island_outputs(scene, job["island_outputs"], mode=self.remesh_mode)

        # ワールド座標で計算した出力をローカル座標へ戻す
        if not src["is_identity_world"] and len(merged.positions_3d) > 0:
            inv_mat = np.linalg.inv(src["matrix_world"]).astype(np.float32)
            local_pos = ((merged.positions_3d @ inv_mat[:3, :3].T) + inv_mat[:3, 3]).astype(np.float32)
        else:
            local_pos = merged.positions_3d

        quad_mesh = bpy.data.meshes.new(f"{obj.name}_Quad_Mesh")
        polys = [list(q) for q in merged.quads.tolist()] + [list(t) for t in merged.triangles.tolist()]
        quad_mesh.from_pydata(local_pos.tolist(), merged.loose_edges, polys)
        quad_mesh.update()

        mesh_edge_pairs = {
            (min(int(e.vertices[0]), int(e.vertices[1])), max(int(e.vertices[0]), int(e.vertices[1]))): int(e.index)
            for e in quad_mesh.edges
        }
        remapped_elastics = remap_elastic_groups_to_quad_mesh(
            merged,
            specs=job["elastic_specs"],
            mesh_edge_pairs=mesh_edge_pairs,
            is_deformed=src["is_deformed"],
        )

        is_keep = self.remesh_mode == 'KEEP_PATTERN'
        has_loose = len(merged.loose_edges) > 0

        if self.replace_original:
            old_mesh = obj.data
            obj.data = quad_mesh
            _apply_merged_quad_mesh_attributes(
                obj,
                obj,
                src_mesh=old_mesh,
                merged=merged,
                scene=scene,
                uv_layer_name=job["uv_layer_name"],
                piece_vg_by_vert=src["piece_vg_by_vert"],
                island_smooth_map=job["island_smooth_map"],
                user_vg_captured=src["user_vg_captured"],
                pin_vg_name=src["pin_vg_name"],
            )
            if hasattr(obj, "taremin_cloth"):
                obj.taremin_cloth.is_cloth = bool(is_keep)
                obj.taremin_cloth.enable_sewing = bool(is_keep and has_loose)
                if is_keep:
                    obj.taremin_cloth.auto_triangulate_on_stop = False
            _apply_remapped_elastic_and_string_settings(
                self,
                obj,
                remapped_elastics=remapped_elastics,
                had_string_parts=src["has_string_parts"],
            )
            _reset_object_cloth_caches_after_remesh(obj, context=context)
            if old_mesh is not None and old_mesh.users == 0:
                bpy.data.meshes.remove(old_mesh)
            msg = i18n.trans("Created quad mesh: %s") % obj.name
            self.report({'INFO'}, msg)
            return msg

        quad_obj = bpy.data.objects.new(f"{obj.name}_Quad", quad_mesh)
        if obj.users_collection:
            for col in obj.users_collection:
                col.objects.link(quad_obj)
        else:
            context.collection.objects.link(quad_obj)

        if obj.parent is not None:
            quad_obj.parent = obj.parent
            quad_obj.parent_type = obj.parent_type
            quad_obj.parent_bone = obj.parent_bone
            quad_obj.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
            quad_obj.rotation_mode = obj.rotation_mode
            quad_obj.matrix_basis = obj.matrix_basis.copy()
        else:
            quad_obj.matrix_world = obj.matrix_world.copy()

        _copy_taremin_cloth_settings(obj, quad_obj)
        _copy_compatible_modifiers(obj, quad_obj)
        _apply_merged_quad_mesh_attributes(
            obj,
            quad_obj,
            src_mesh=mesh,
            merged=merged,
            scene=scene,
            uv_layer_name=job["uv_layer_name"],
            piece_vg_by_vert=src["piece_vg_by_vert"],
            island_smooth_map=job["island_smooth_map"],
            user_vg_captured=src["user_vg_captured"],
            pin_vg_name=src["pin_vg_name"],
        )
        if hasattr(quad_obj, "taremin_cloth"):
            quad_obj.taremin_cloth.is_cloth = bool(is_keep)
            quad_obj.taremin_cloth.enable_sewing = bool(is_keep and has_loose)
            if is_keep:
                quad_obj.taremin_cloth.auto_triangulate_on_stop = False

        if is_keep and hasattr(obj, "taremin_cloth"):
            obj.taremin_cloth.is_cloth = False
            self.report(
                {'INFO'},
                i18n.trans("Disabled cloth simulation on source object: %s") % obj.name,
            )

        _apply_remapped_elastic_and_string_settings(
            self,
            quad_obj,
            remapped_elastics=remapped_elastics,
            had_string_parts=src["has_string_parts"],
        )

        for o in context.selected_objects:
            o.select_set(False)
        quad_obj.select_set(True)
        context.view_layer.objects.active = quad_obj

        msg = i18n.trans("Created quad mesh: %s") % quad_obj.name
        self.report({'INFO'}, msg)
        return msg

    def _cleanup_modal(self, context) -> None:
        wm = getattr(context, "window_manager", None)
        timer = getattr(self, "_timer", None)
        if wm and timer is not None:
            try:
                wm.event_timer_remove(timer)
            except Exception:
                pass
            self._timer = None

        if wm and getattr(self, "_progress_active", False):
            try:
                wm.progress_end()
            except Exception:
                pass
            self._progress_active = False

        if wm and getattr(self, "_cursor_wait_set", False):
            try:
                cursor_restore = getattr(wm, "cursor_modal_restore", None)
                if callable(cursor_restore):
                    cursor_restore()
            except Exception:
                pass
            self._cursor_wait_set = False

        if hasattr(context, "workspace") and hasattr(context.workspace, "status_text_set"):
            context.workspace.status_text_set(None)

        clear_init_overlay_info()
        tag_redraw_view3d(context)

    def _update_modal_progress(self, context, *, step: int, total: int, msg_text: str) -> None:
        wm = getattr(context, "window_manager", None)
        if wm and getattr(self, "_progress_active", False):
            try:
                wm.progress_update(step)
            except Exception:
                pass
        set_init_overlay_info(msg_text, step, total, can_cancel=True)
        if hasattr(context, "workspace") and hasattr(context.workspace, "status_text_set"):
            cancel_txt = i18n.trans("[Esc] Cancel")
            context.workspace.status_text_set(f"{msg_text} ({step}/{total})  |  {cancel_txt}")
        tag_redraw_view3d(context)

    def modal(self, context, event):
        if event.type == 'ESC':
            self._cleanup_modal(context)
            self._remesh_job = None
            self.report({'INFO'}, i18n.trans("Quad remesh cancelled"))
            return {'CANCELLED'}

        if event.type != 'TIMER':
            return {'RUNNING_MODAL'}

        job = getattr(self, "_remesh_job", None)
        if job is None:
            self._cleanup_modal(context)
            return {'CANCELLED'}

        n_islands = len(job["scene"].islands)
        total_steps = n_islands + 2
        idx = job["next_island_idx"]

        try:
            if idx < n_islands:
                self._run_island_step(job, idx)
                job["next_island_idx"] = idx + 1
                msg = i18n.trans("Remeshing pattern island %d / %d...") % (idx + 1, n_islands)
                self._update_modal_progress(context, step=idx + 1, total=total_steps, msg_text=msg)
                return {'RUNNING_MODAL'}

            self._update_modal_progress(
                context,
                step=total_steps - 1,
                total=total_steps,
                msg_text=i18n.trans("Merging quad mesh and transferring attributes..."),
            )
            msg = self._finalize_remesh_job(context, job)
            self._cleanup_modal(context)
            self._remesh_job = None
            set_toast_overlay_info(msg, duration=2.0)
            tag_redraw_view3d(context)
            return {'FINISHED'}
        except Exception as e:
            self._cleanup_modal(context)
            self._remesh_job = None
            self.report({'ERROR'}, i18n.trans("Quad remesh failed: %s") % str(e))
            return {'CANCELLED'}

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != 'MESH':
            return {'CANCELLED'}

        if context.mode != 'OBJECT':
            if bpy.ops.object.mode_set.poll():
                bpy.ops.object.mode_set(mode='OBJECT')
            else:
                self.report({'WARNING'}, i18n.trans("Please switch to Object Mode before remeshing"))
                return {'CANCELLED'}

        use_modal = bool(getattr(self, "_from_ui", False) and not getattr(bpy.app, "background", False))
        self._from_ui = False

        try:
            job = self._prepare_remesh_job(context, obj)
        except Exception as e:
            self.report({'ERROR'}, i18n.trans("Quad remesh failed: %s") % str(e))
            return {'CANCELLED'}
        if job is None:
            return {'CANCELLED'}

        if use_modal:
            wm = context.window_manager
            total_steps = len(job["scene"].islands) + 2
            self._remesh_job = job
            self._timer = None
            self._progress_active = False
            self._cursor_wait_set = False
            try:
                wm.progress_begin(0, total_steps)
                self._progress_active = True
            except Exception:
                pass
            try:
                cursor_set = getattr(wm, "cursor_modal_set", None)
                if callable(cursor_set):
                    cursor_set('WAIT')
                    self._cursor_wait_set = True
            except Exception:
                pass

            self._update_modal_progress(
                context,
                step=0,
                total=total_steps,
                msg_text=i18n.trans("Preparing quad remesh..."),
            )
            self._timer = wm.event_timer_add(0.001, window=context.window)
            wm.modal_handler_add(self)
            return {'RUNNING_MODAL'}

        try:
            for idx in range(len(job["scene"].islands)):
                self._run_island_step(job, idx)
            msg = self._finalize_remesh_job(context, job)
        except Exception as e:
            self.report({'ERROR'}, i18n.trans("Quad remesh failed: %s") % str(e))
            return {'CANCELLED'}

        set_toast_overlay_info(msg, duration=2.0)
        tag_redraw_view3d(context)
        return {'FINISHED'}


class TAREMIN_OT_export_pattern_json(Operator, ExportHelper):
    """型紙データを外部JSONファイルにエクスポートする"""
    bl_idname = "taremin_cloth.export_pattern_json"
    bl_label = "Export Pattern JSON"
    bl_description = "Save current 2D pattern drafting document to an external JSON file"
    bl_translation_context = i18n.CONTEXT

    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={'HIDDEN'})

    def execute(self, context):
        active_ctrl = get_active_pattern_editor_controller()
        doc = active_ctrl.doc if active_ctrl is not None else load_document_from_scene(context.scene)
        try:
            doc.save_to_file(self.filepath)
            self.report({'INFO'}, i18n.trans("Exported pattern to: %s") % self.filepath)
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'}, i18n.trans("Failed to export pattern: %s") % str(e))
            return {'CANCELLED'}


class TAREMIN_OT_import_pattern_json(Operator, ImportHelper):
    """外部JSONファイルから型紙データをインポートする"""
    bl_idname = "taremin_cloth.import_pattern_json"
    bl_label = "Import Pattern JSON"
    bl_description = "Load a 2D pattern drafting document from an external JSON file"
    bl_translation_context = i18n.CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={'HIDDEN'})

    def execute(self, context):
        try:
            from ..pattern.document import Document
            doc = Document.load_from_file(self.filepath)
            active_ctrl = get_active_pattern_editor_controller()
            if active_ctrl is not None:
                active_ctrl.replace_document_in_place(doc, description="Import Pattern JSON")
                active_canvas = get_active_pattern_canvas()
                if active_canvas is not None:
                    active_canvas.clear_image_cache()
                save_document_to_scene(active_ctrl.doc, scene=context.scene, push_undo=False)
            else:
                save_document_to_scene(doc, scene=context.scene)
            build_garment_mesh_in_place(doc, scene=context.scene)
            tag_redraw_view3d(context)
            self.report({'INFO'}, i18n.trans("Imported pattern from: %s") % self.filepath)
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'}, i18n.trans("Failed to import pattern: %s") % str(e))
            return {'CANCELLED'}


class TAREMIN_OT_set_reference_image(Operator, ImportHelper):
    """キャンバス背景に下絵画像（参考画像）を設定する"""
    bl_idname = "taremin_cloth.set_reference_image"
    bl_label = "Set Reference Image"
    bl_description = "Load a background reference image for 2D drafting canvas"
    bl_translation_context = i18n.CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".png"
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg;*.bmp", options={'HIDDEN'})

    def execute(self, context):
        import bpy
        aspect = 1.0
        try:
            img = bpy.data.images.load(self.filepath, check_existing=True)
            if hasattr(img, "reload"):
                try:
                    img.reload()
                except Exception:
                    pass
            if img.size[0] > 0 and img.size[1] > 0:
                aspect = float(img.size[1]) / float(img.size[0])
        except Exception:
            pass
        from ..pattern.document import ReferenceImage
        ref = ReferenceImage(
            image_path=self.filepath,
            width=1.0,
            opacity=0.5,
            visible=True,
            aspect_ratio=aspect,
        )
        active_ctrl = get_active_pattern_editor_controller()
        if active_ctrl is not None:
            active_ctrl.set_reference_image(ref, description="Set Reference Image")
            active_canvas = get_active_pattern_canvas()
            if active_canvas is not None:
                active_canvas.clear_image_cache(image_path=self.filepath)
            save_document_to_scene(active_ctrl.doc, scene=context.scene, push_undo=False)
        else:
            doc = load_document_from_scene(context.scene)
            doc.reference_image = ref
            save_document_to_scene(doc, scene=context.scene)
        tag_redraw_view3d(context)
        self.report({'INFO'}, i18n.trans("Loaded reference image: %s") % self.filepath)
        return {'FINISHED'}


class TAREMIN_OT_toggle_reference_image(Operator):
    """下絵画像の表示・非表示を切り替える"""
    bl_idname = "taremin_cloth.toggle_reference_image"
    bl_label = "Toggle Reference Image"
    bl_description = "Show or hide the background reference image on the 2D drafting canvas"
    bl_translation_context = i18n.CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        active_ctrl = get_active_pattern_editor_controller()
        if active_ctrl is not None:
            if not active_ctrl.toggle_reference_image_visible():
                return {'CANCELLED'}
            save_document_to_scene(active_ctrl.doc, scene=context.scene, push_undo=False)
        else:
            doc = load_document_from_scene(context.scene)
            if doc.reference_image is None:
                return {'CANCELLED'}
            doc.reference_image.visible = not doc.reference_image.visible
            save_document_to_scene(doc, scene=context.scene)
        tag_redraw_view3d(context)
        return {'FINISHED'}


class TAREMIN_OT_clear_reference_image(Operator):
    """設定されている下絵画像を削除する"""
    bl_idname = "taremin_cloth.clear_reference_image"
    bl_label = "Clear Reference Image"
    bl_description = "Remove the background reference image from the 2D drafting canvas"
    bl_translation_context = i18n.CONTEXT
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        active_ctrl = get_active_pattern_editor_controller()
        if active_ctrl is not None:
            if not active_ctrl.clear_reference_image():
                return {'CANCELLED'}
            active_canvas = get_active_pattern_canvas()
            if active_canvas is not None:
                active_canvas.clear_image_cache()
            save_document_to_scene(active_ctrl.doc, scene=context.scene, push_undo=False)
        else:
            doc = load_document_from_scene(context.scene)
            if doc.reference_image is None:
                return {'CANCELLED'}
            doc.reference_image = None
            save_document_to_scene(doc, scene=context.scene)
        tag_redraw_view3d(context)
        return {'FINISHED'}


def _persistent(func):
    """Blender環境では@persistentを適用し、モックテスト環境では元の関数をそのまま返す."""
    app = getattr(bpy, "app", None)
    handlers = getattr(app, "handlers", None)
    persistent_fn = getattr(handlers, "persistent", None)
    if (
        callable(persistent_fn)
        and "Mock" not in type(persistent_fn).__name__
        and not hasattr(persistent_fn, "_mock_name")
    ):
        return persistent_fn(func)
    return func


@_persistent
def _on_pattern_editor_load_pre(_dummy=None) -> None:
    """ファイル読み込み前に稼働中パターンエディタセッションを安全に解放する."""
    op = _active_pattern_editor_op
    if op is not None or _active_pattern_editor_canvas is not None:
        logger.info("[Pattern] Cleaning up pattern editor session before file load")
        _cleanup_pattern_editor_session(
            op,
            context=getattr(bpy, "context", None),
            save_and_build=False,
            reason="load_pre",
        )


@_persistent
def _on_pattern_editor_load_post(_dummy=None) -> None:
    """ファイル読み込み後に過去の .blend に残った状態フラグや参照を初期化する."""
    stale_scenes = []
    scenes = getattr(getattr(bpy, "data", None), "scenes", None)
    if scenes is not None:
        try:
            for sc in scenes:
                if getattr(sc, "taremin_pattern_editor_active", False) is True:
                    stale_scenes.append(getattr(sc, "name", "?"))
        except Exception:
            pass
    if stale_scenes or _active_pattern_editor_op is not None or _active_pattern_editor_canvas is not None:
        logger.warning(
            f"[Pattern] Resetting stale pattern editor state after file load (scenes={stale_scenes!r})"
        )
    _cleanup_pattern_editor_session(
        _active_pattern_editor_op,
        context=getattr(bpy, "context", None),
        save_and_build=False,
        reason="load_post",
    )


@_persistent
def _on_pattern_editor_depsgraph_update(scene, _depsgraph=None) -> None:  # audit: allow-positional
    """Depsgraph更新時に起動中パターンエディタのアーマチュア・ポーズ情報を追従同期する."""
    if _active_pattern_editor_op is None:
        return
    try:
        sync_active_pattern_editor_armature(scene=scene)
    except Exception as exc:
        logger.warning(f"[Pattern] Depsgraph armature sync error: {exc}")


@_persistent
def _on_pattern_editor_frame_change(scene, _depsgraph=None) -> None:  # audit: allow-positional
    """フレーム変更時に起動中パターンエディタのボーン姿勢を追従同期する."""
    if _active_pattern_editor_op is None:
        return
    try:
        sync_active_pattern_editor_armature(scene=scene)
    except Exception as exc:
        logger.warning(f"[Pattern] Frame change armature sync error: {exc}")


def register_pattern_editor_handlers() -> None:
    """パターンエディタのファイル読込前後および同期ハンドラを登録する."""
    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers:
        for attr_name, fn in (
            ("load_pre", _on_pattern_editor_load_pre),
            ("load_post", _on_pattern_editor_load_post),
            ("depsgraph_update_post", _on_pattern_editor_depsgraph_update),
            ("frame_change_post", _on_pattern_editor_frame_change),
        ):
            handler_list = getattr(handlers, attr_name, None)
            if handler_list is not None and hasattr(handler_list, "append"):
                try:
                    if fn not in handler_list:
                        handler_list.append(fn)
                except Exception:
                    pass
    _sync_pattern_editor_active_flag(
        scene=getattr(getattr(bpy, "context", None), "scene", None),
        active=False,
    )


def unregister_pattern_editor_handlers() -> None:
    """パターンエディタのアクティブセッションを終了し、登録済みハンドラを解除する."""
    _cleanup_pattern_editor_session(
        _active_pattern_editor_op,
        context=getattr(bpy, "context", None),
        save_and_build=False,
        reason="unregister",
    )
    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers:
        for attr_name, fn in (
            ("load_pre", _on_pattern_editor_load_pre),
            ("load_post", _on_pattern_editor_load_post),
            ("depsgraph_update_post", _on_pattern_editor_depsgraph_update),
            ("frame_change_post", _on_pattern_editor_frame_change),
        ):
            handler_list = getattr(handlers, attr_name, None)
            if handler_list is not None and hasattr(handler_list, "remove"):
                try:
                    if fn in handler_list:
                        handler_list.remove(fn)
                except Exception:
                    pass


classes = (
    TAREMIN_OT_pattern_editor,
    TAREMIN_OT_close_pattern_editor,
    TAREMIN_OT_pattern_select_bone,
    TAREMIN_OT_export_pattern_json,
    TAREMIN_OT_import_pattern_json,
    TAREMIN_OT_set_reference_image,
    TAREMIN_OT_toggle_reference_image,
    TAREMIN_OT_clear_reference_image,
    TAREMIN_OT_edit_pattern_proxies_3d,
    TAREMIN_OT_sync_pattern_proxies_3d,
    TAREMIN_OT_build_garment,
    TAREMIN_OT_remesh_to_quad,
)


def register():
    for cls in classes:
        try:
            bpy.utils.register_class(cls)
        except ValueError:
            pass
    register_pattern_editor_handlers()


def unregister():
    unregister_pattern_editor_handlers()
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
