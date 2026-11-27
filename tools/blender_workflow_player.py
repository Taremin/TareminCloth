# -*- coding: utf-8 -*-
"""Blender 上で型紙ワークフロー工程アニメーション再生パネルを起動するスクリプト兼アドオン."""

from __future__ import annotations

bl_info = {
    "name": "Taremin Cloth Pattern Workflow Player",
    "author": "Taremin",
    "version": (0, 1, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > Taremin Cloth",
    "description": "パターンエディタの衣服制作ワークフローをBlender上で1工程ずつアニメーション再生・検査するツール",
    "category": "Physics",
}

import argparse
from pathlib import Path
import sys
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

import bpy  # noqa: E402
from mathutils import Euler  # noqa: E402

import taremin_cloth  # noqa: E402
from tools.pattern_workflow import blender_player  # noqa: E402


def register() -> None:
    """本体アドオン未登録なら登録し、ワークフロープレイヤーパネルを登録する."""
    if not getattr(taremin_cloth, "_is_registered", False):
        taremin_cloth.register()
    blender_player.register()


def unregister() -> None:
    """ワークフロープレイヤーパネルを登録解除する."""
    blender_player.unregister()


def _configure_view3d_ui() -> None:
    """Nパネルを開き、正面から素体＋衣装全体が見やすいカメラ向きを設定する."""
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type != "VIEW_3D":
                    continue
                space.show_region_ui = True
                rv3d = getattr(space, "region_3d", None)
                if rv3d is not None:
                    rv3d.view_location = (0.0, 0.0, 0.85)
                    rv3d.view_distance = 1.65
                    rv3d.view_rotation = Euler((1.48, 0.0, 0.0), "XYZ").to_quaternion()


def _parse_cli_args() -> Optional[argparse.Namespace]:
    if "--" not in sys.argv:
        return None
    idx = sys.argv.index("--")
    argv = sys.argv[idx + 1 :]
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--manifest", type=str, default="")
    parser.add_argument("--garment", type=str, default="tshirt")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--sim-frames", type=int, default=24)
    parser.add_argument("--autoplay", action="store_true")
    ns, _unknown = parser.parse_known_args(argv)
    return ns


def main() -> None:
    register()
    _configure_view3d_ui()
    ns = _parse_cli_args()
    if ns is None:
        return

    scene = bpy.context.scene
    props = getattr(scene, "taremin_workflow_player", None)
    if props is not None and ns.garment in ("tshirt", "pants", "shirt", "hoodie"):
        props.garment_id = ns.garment

    loaded = False
    if ns.manifest:
        mpath = Path(ns.manifest)
        if mpath.exists():
            loaded = blender_player.load_manifest_into_session(
                bpy.context,
                manifest_path=mpath,
                garment_id=ns.garment,
            )
    elif ns.live:
        loaded = blender_player.run_live_garment_into_session(
            bpy.context,
            garment_id=ns.garment,
            sim_frames=int(ns.sim_frames),
        )

    if loaded and ns.autoplay:
        blender_player.start_playback(bpy.context)


if __name__ == "__main__":
    main()
