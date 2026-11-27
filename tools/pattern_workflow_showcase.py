# -*- coding: utf-8 -*-
"""パターンエディタ衣服制作ワークフロー検証＆工程アニメーション再生 CLI エントリポイント."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import webbrowser
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from tools.pattern_workflow import (  # noqa: E402
    GARMENT_BUILDERS,
    GarmentWorkflowResult,
    export_apng_animation,
    generate_html_player,
    generate_markdown_report,
    get_siroino_bones,
    load_siroino_collider,
    run_garment_workflow,
)


def _export_to_blend(results: list[GarmentWorkflowResult], *, output_dir: Path) -> None:
    """Blender 5.2 をバックグラウンド実行し、型紙・コライダー・物理設定付きの .blend を書き出す."""
    from tools.blender_manager import resolve_blender

    blender_exe = resolve_blender("5.2")
    siroino_blend = _REPO_ROOT / "tests" / "fixtures" / "bodies" / "siroino" / "SiroinoSotai.blend"
    helper_py = output_dir / "_export_blend_helper.py"
    helper_code = """
import json
import sys
from pathlib import Path

import bpy

repo_root = Path(sys.argv[-3])
python_dir = repo_root / "python"
if str(python_dir) not in sys.path:
    sys.path.insert(0, str(python_dir))

import taremin_cloth
from taremin_cloth.engine.cache import clear_simulators
from taremin_cloth.pattern.bridge import save_document_to_scene
from taremin_cloth.pattern.build import build_garment_mesh_in_place
from taremin_cloth.pattern.document import Document

taremin_cloth.register()

# PC 素体と Armature のみを残し、Mobile や未適用ミラー版は削除する
for obj in list(bpy.data.objects):
    if obj.name not in ("Armature", "SiroinoSotai_PC"):
        bpy.data.objects.remove(obj, do_unlink=True)
for mesh in list(bpy.data.meshes):
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)

pc_obj = bpy.data.objects.get("SiroinoSotai_PC")
if pc_obj is not None:
    pc_obj.hide_viewport = False
    try:
        pc_obj.hide_set(False)
    except Exception:
        pass

manifest_path = Path(sys.argv[-2])
blend_out_dir = Path(sys.argv[-1])
data = json.loads(manifest_path.read_text(encoding="utf-8"))
for g in data["garments"]:
    gid = g["garment_id"]
    doc_path = Path(g["output_dir"]) / g["doc_json_path"]
    if not doc_path.exists():
        doc_path = manifest_path.parent / g.get("rel_dir", gid) / g["doc_json_path"]
    doc = Document.from_json(doc_path.read_text(encoding="utf-8"))
    scene = bpy.context.scene

    # シーンへ型紙ドキュメントを埋め込み、型紙エディタ起動時にそのまま開けるようにする
    save_document_to_scene(doc, scene=scene, push_undo=False)
    obj = build_garment_mesh_in_place(doc, target_object_name="Garment_Cloth", scene=scene)
    sp = (g.get("summary") or {}).get("sim_spec") or {}

    # PC 素体へ MESH コライダー設定を適用（CUSTOM を先に設定し自動検出上書きを防止）
    if pc_obj is not None and hasattr(pc_obj, "taremin_cloth_collider"):
        col = pc_obj.taremin_cloth_collider
        col.is_collider = True
        col.enabled = True
        col.collider_purpose = 'CUSTOM'
        col.collider_type = 'MESH'
        col.thickness = float(sp.get("collider_thickness", 0.005))
        col.friction = float(sp.get("collider_friction", 0.35))
        col.restitution = float(sp.get("collider_restitution", 0.0))
        col.single_sided = True
        col.enable_single_sided_recovery = True

    # 衣装メッシュへ物理・縫合・自己衝突パラメータを適用
    if obj is not None and hasattr(obj, "taremin_cloth"):
        s = obj.taremin_cloth
        s.is_cloth = True
        s.enabled = True
        s.gravity = 1.0
        s.substeps = int(sp.get("substeps", 20))
        s.solver_iterations = int(sp.get("solver_iterations", 1))
        s.thickness = float(sp.get("thickness", 0.005))
        s.areal_density = float(sp.get("areal_density", 0.15))
        s.tension_stiffness = float(sp.get("stiffness", 1500.0))
        s.stiffness = float(sp.get("stiffness", 1500.0))
        s.compression_stiffness = float(sp.get("compression_stiffness", 150.0))
        s.shear_stiffness = float(sp.get("shear_stiffness", 100.0))
        s.bending_stiffness = float(sp.get("bending_stiffness", 15.0))
        s.air_damping = float(sp.get("air_damping", 1.0))
        s.tension_damping = float(sp.get("tension_damping", 5.0))
        s.compression_damping = float(sp.get("compression_damping", 5.0))
        s.shear_damping = float(sp.get("shear_damping", 5.0))
        s.bending_damping = float(sp.get("bending_damping", 0.5))
        s.sewing_shrink_speed = float(sp.get("sewing_shrink_speed", 1.0))
        s.sewing_stiffness = float(sp.get("sewing_stiffness", 10000.0))
        s.enable_sewing_lock = True
        s.sewing_lock_distance = float(sp.get("sewing_lock_distance", 0.02))
        s.enable_sewing_priority = True
        s.sewing_priority_threshold = 0.85
        s.sewing_priority_merge_dist = 0.015
        s.sewing_priority_ramp_frames = 5
        s.sewing_priority_max_frames = 180

        # CUSTOM を先に指定して _on_enable_self_collision_updated による上書きを抑止
        s.self_collision_purpose = 'CUSTOM'
        s.enable_self_collision = True
        use_pair_cache = bool(sp.get("enable_pair_cache", False))
        s.self_collision_algorithm = 'PAIR_CACHE' if use_pair_cache else 'DIRECT'
        s.enable_pair_cache = use_pair_cache
        s.self_collision_relief_factor = 1.0
        s.self_collision_max_displacement_ratio = 0.5
        s.self_collision_max_iterations = '512' if len(obj.data.vertices) >= 2000 else '256'
        s.self_collision_exclude_neighbors = True
        s.enable_normal_untangling = True
        s.coupled_self_collision_mode = 'OFF'
        s.coupled_collider_mode = bool(sp.get("coupled_collider", False))

        for sel_o in bpy.data.objects:
            sel_o.select_set(sel_o == obj)
        bpy.context.view_layer.objects.active = obj

    out_blend = blend_out_dir / f"{gid}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))

    clear_simulators()
    if obj is not None:
        mesh_data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh_data is not None and mesh_data.users == 0:
            bpy.data.meshes.remove(mesh_data)
    scene.taremin_pattern_document = ""
"""
    helper_py.write_text(helper_code.strip(), encoding="utf-8")
    blend_dir = output_dir / "blend_exports"
    blend_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "workflow_manifest.json"
    cmd = [str(blender_exe), "--background"]
    if siroino_blend.exists():
        cmd.append(str(siroino_blend))
    cmd.extend([
        "--python",
        str(helper_py),
        "--",
        str(_REPO_ROOT),
        str(manifest_path),
        str(blend_dir),
    ])
    try:
        subprocess.run(cmd, check=True)
    finally:
        helper_py.unlink(missing_ok=True)
    for res in results:
        candidate = blend_dir / f"{res.garment_id}.blend"
        if candidate.exists():
            res.blend_path = str(candidate)


def _launch_blender_player(
    *,
    manifest_path: Path,
    garment_id: str,
    autoplay: bool,
) -> None:
    """Blender 5.2 GUI を起動し、Nパネルのワークフロー工程再生プレイヤーを開く."""
    from tools.blender_manager import resolve_blender

    blender_exe = resolve_blender("5.2")
    siroino_blend = _REPO_ROOT / "tests" / "fixtures" / "bodies" / "siroino" / "SiroinoSotai.blend"
    player_script = _REPO_ROOT / "tools" / "blender_workflow_player.py"

    cmd = [str(blender_exe)]
    if siroino_blend.exists():
        cmd.append(str(siroino_blend))
    cmd.extend([
        "--python",
        str(player_script),
        "--",
        "--manifest",
        str(manifest_path.resolve()),
        "--garment",
        str(garment_id),
    ])
    if autoplay:
        cmd.append("--autoplay")
    print(f"Blender 再生ツールを起動します: {' '.join(cmd)}")
    subprocess.Popen(cmd)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="パターンエディタの公式機能のみを用いて検証用衣服4種を制作・シミュレーション・Quadリメッシュし、Blender再生データおよびHTMLレポートを生成します。",
    )
    parser.add_argument(
        "--garment",
        choices=[*GARMENT_BUILDERS.keys(), "all"],
        default="all",
        help="生成する衣服種別 (既定: all)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("scratch/pattern_workflow_showcase"),
        help="出力ディレクトリ (既定: scratch/pattern_workflow_showcase)",
    )
    parser.add_argument(
        "--sim-frames",
        type=int,
        default=None,
        help="物理シミュレーションフレーム数を上書き指定",
    )
    parser.add_argument(
        "--quad-size",
        type=float,
        default=None,
        help="Quadリメッシュ目標辺長 (m) を上書き指定",
    )
    parser.add_argument(
        "--edge-length-cm",
        type=float,
        default=None,
        help="型紙3Dビルドの目標エッジ長 (cm) を上書き指定 (既定: 1.0)",
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="PIL 2D/3D PNG レンダリングを省略し、Blender再生用の JSON/NPZ のみを高速生成する",
    )
    parser.add_argument(
        "--apng",
        action="store_true",
        help="各衣服の工程アニメーションを APNG ファイルとして書き出す",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=None,
        help="検証＆機能不足レポートの Markdown 出力先 (既定: <output>/gap_report.md)",
    )
    parser.add_argument(
        "--export-blend",
        action="store_true",
        help="Blender 5.2 経由で .blend ファイルを書き出す",
    )
    parser.add_argument(
        "--open-html",
        action="store_true",
        help="生成後に HTML プレイヤーを既定ブラウザで開く",
    )
    parser.add_argument(
        "--play",
        "--blender",
        dest="play_blender",
        action="store_true",
        help="生成後に Blender 5.2 GUI を起動してワークフロー再生パネルを開く",
    )
    parser.add_argument(
        "--autoplay",
        action="store_true",
        help="--play/--blender 起動時に即座に自動再生を開始する",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, _, collider_tris = load_siroino_collider()
    bones = get_siroino_bones()

    targets = list(GARMENT_BUILDERS.keys()) if args.garment == "all" else [args.garment]
    results: list[GarmentWorkflowResult] = []
    render_images = not bool(args.no_images)

    for gid in targets:
        print(f"[{gid}] ワークフロー検証開始...")
        res = run_garment_workflow(
            gid,
            output_dir=output_dir / gid,
            bones=bones,
            collider_tris=collider_tris,
            sim_frames=args.sim_frames,
            quad_size=args.quad_size,
            edge_length_cm=args.edge_length_cm,
            render_images=render_images,
        )
        if args.apng and render_images:
            apng_rel = export_apng_animation(
                res,
                output_path=Path(res.output_dir) / f"{gid}_workflow.png",
            )
            res.apng_path = apng_rel
        results.append(res)
        print(
            f"[{gid}] 完了: {len(res.steps)}工程 / "
            f"自己交差={res.summary['audit']['self_intersections']} / "
            f"コライダー貫通={res.summary['audit']['collider_intersections']} / "
            f"最大縫合ギャップ={res.summary['audit']['max_seam_gap_m'] * 100.0:.2f}cm / "
            f"Quad={res.summary['quad_remesh_static']['quads']} "
            f"({res.summary['quad_remesh_static']['quad_ratio'] * 100.0:.1f}%) / "
            f"Gap={len(res.gaps)}件"
        )

    index_path = generate_html_player(results, output_dir=output_dir)
    manifest_path = output_dir / "workflow_manifest.json"
    report_path = args.report_md or (output_dir / "gap_report.md")
    generate_markdown_report(results, output_path=report_path)

    if args.export_blend:
        _export_to_blend(results, output_dir=output_dir)
        generate_html_player(results, output_dir=output_dir)
        generate_markdown_report(results, output_path=report_path)

    print(f"\nマニフェスト生成完了: {manifest_path}")
    print(f"HTML プレイヤー生成完了: {index_path}")
    print(f"検証レポート出力完了: {report_path}")

    if args.open_html:
        webbrowser.open(index_path.resolve().as_uri())

    if args.play_blender:
        _launch_blender_player(
            manifest_path=manifest_path,
            garment_id=targets[0],
            autoplay=bool(args.autoplay),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
