"""
taremin_cloth operators ファサードモジュール
後方互換性のために、engine および ops パッケージの全機能・クラスを再エクスポートします。
"""

import bpy
from .engine.cache import (
    _simulators,
    _rest_positions,
    _prev_elastic_scales,
    _timeline_frame_cache,
    _buffered_start_frames,
    _get_mesh_topology_signature,
    cache_rest_positions,
    restore_rest_positions,
    clear_simulator_for_object,
    clear_simulators,
    get_timeline_cache_info,
    clear_timeline_cache,
    is_object_baked,
    is_scene_baked,
    free_object_bake,
    free_scene_bake,
)
from .engine.collider import (
    _collider_cache,
    clear_collider_cache,
    sync_colliders,
)
from .engine.params import (
    sync_cloth_parameters,
    sync_elastic_groups,
    sync_attachment_pins,
)
from .engine.runner import (
    _fast_playback_saved_mods,
    apply_fast_playback,
    restore_fast_playback,
    get_or_create_simulator,
    get_effective_substeps,
    step_cloth_object,
    step_cloth_scene,
    cloth_frame_handler,
    on_load_pre,
    on_undo_post,
    bake_cloth_simulation,
)
from .ops import (
    OPERATOR_CLASSES,
    TAREMIN_CLOTH_OT_toggle_cloth,
    TAREMIN_CLOTH_OT_reset_selected,
    TAREMIN_CLOTH_OT_reset_all,
    TAREMIN_CLOTH_OT_reset_simulation,
    TAREMIN_CLOTH_OT_apply_rest_shape,
    TAREMIN_CLOTH_OT_save_as_shape_key,
    TAREMIN_CLOTH_OT_create_pin_group,
    TAREMIN_CLOTH_OT_toggle_weight_paint,
    TAREMIN_CLOTH_OT_clear_cache,
    TAREMIN_CLOTH_OT_apply_gpu_settings,
    TAREMIN_CLOTH_OT_bake,
    TAREMIN_CLOTH_OT_free_bake,
    TAREMIN_CLOTH_OT_interactive,
    TAREMIN_CLOTH_OT_confirm_debug_save,
    TAREMIN_CLOTH_OT_benchmark_fps,
    TAREMIN_CLOTH_OT_create_seam,
    TAREMIN_CLOTH_OT_add_elastic_group,
    TAREMIN_CLOTH_OT_remove_elastic_group,
    TAREMIN_CLOTH_OT_assign_elastic_edges,
    TAREMIN_CLOTH_OT_select_elastic_edges,
    TAREMIN_CLOTH_OT_apply_cross_subdivision,
    TAREMIN_CLOTH_OT_apply_post_process,
    TAREMIN_CLOTH_OT_apply_dynamic_diagonal,
    TAREMIN_CLOTH_OT_restore_quad_topology,
    TAREMIN_CLOTH_OT_record_pose,
    TAREMIN_CLOTH_OT_apply_pose_preview,
    TAREMIN_CLOTH_OT_select_object,
    TAREMIN_CLOTH_OT_auto_fit_thickness,
    TAREMIN_CLOTH_OT_clear_bone_sdf_cache,
    TAREMIN_CLOTH_OT_rebake_bone_sdf,
    TAREMIN_CLOTH_OT_auto_detect_collider,
    TAREMIN_CLOTH_OT_auto_fit_self_collision,
    TAREMIN_CLOTH_OT_launch_gui,
    TAREMIN_CLOTH_OT_connect_gui,
    TAREMIN_CLOTH_OT_gui_preview,
    TAREMIN_CLOTH_OT_stop_gui_preview,
    TAREMIN_CLOTH_OT_apply_gui_pose,
    TAREMIN_CLOTH_OT_sync_gui_colliders,
    TAREMIN_OT_close_pattern_editor,
    TAREMIN_OT_pattern_select_bone,
    is_gui_preview_running,
    get_gui_fps_stats,
    FPSCounter,
    is_interactive_running,
    stop_interactive_if_running,
    get_interactive_cloth_object_name,
    is_pattern_editor_active,
    register_pattern_editor_handlers,
    unregister_pattern_editor_handlers,
    resolve_debug_filepath,
    get_pending_debug_save,
    clear_pending_debug_save,
    discard_pending_debug_recording,
    format_bytes,
    estimate_debug_file_bytes,
    estimate_debug_raw_bytes,
)

# 従来互換用のクラス一覧
classes = OPERATOR_CLASSES


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    register_pattern_editor_handlers()
    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers:
        if hasattr(handlers, "frame_change_post") and handlers.frame_change_post is not None:
            if cloth_frame_handler not in handlers.frame_change_post:
                handlers.frame_change_post.append(cloth_frame_handler)
        if hasattr(handlers, "load_pre") and handlers.load_pre is not None:
            if on_load_pre not in handlers.load_pre:
                handlers.load_pre.append(on_load_pre)
        if hasattr(handlers, "undo_post") and handlers.undo_post is not None:
            if on_undo_post not in handlers.undo_post:
                handlers.undo_post.append(on_undo_post)


def unregister():
    handlers = getattr(getattr(bpy, "app", None), "handlers", None)
    if handlers:
        if hasattr(handlers, "undo_post") and handlers.undo_post is not None:
            if on_undo_post in handlers.undo_post:
                handlers.undo_post.remove(on_undo_post)
        if hasattr(handlers, "load_pre") and handlers.load_pre is not None:
            if on_load_pre in handlers.load_pre:
                handlers.load_pre.remove(on_load_pre)
        if hasattr(handlers, "frame_change_post") and handlers.frame_change_post is not None:
            if cloth_frame_handler in handlers.frame_change_post:
                handlers.frame_change_post.remove(cloth_frame_handler)
    unregister_pattern_editor_handlers()
    clear_simulators()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
