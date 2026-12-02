# -*- coding: utf-8 -*-
# parallel: gpu
"""スタンドアロン向けパターンエディタ衣服制作ワークフロー＆出力アセットのスモークテスト."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

from PIL import Image

from tests import is_software_gpu

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from taremin_cloth.pattern.document import Document  # noqa: E402
from tools.pattern_workflow import (  # noqa: E402
    export_apng_animation,
    generate_html_player,
    generate_markdown_report,
    get_siroino_bones,
    load_siroino_collider,
    run_garment_workflow,
)


class TestPatternWorkflowShowcase(unittest.TestCase):
    """パターンエディタ衣服制作ワークフロー基盤のエンドツーエンド検証."""

    def test_tshirt_end_to_end_and_outputs(self) -> None:
        bones = get_siroino_bones()
        _, _, collider_tris = load_siroino_collider()
        self.assertIn("Chest", bones)
        self.assertGreater(len(collider_tris), 100)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = run_garment_workflow(
                "tshirt",
                output_dir=root / "tshirt",
                bones=bones,
                collider_tris=collider_tris,
                sim_frames=6,
                quad_size=0.018,
                edge_length_cm=2.2,
                render_images=True,
            )

            self.assertGreaterEqual(len(res.steps), 8)
            self.assertEqual(len(res.gaps), 0)
            self.assertGreaterEqual(res.summary["audit"]["waypoint_seams_total"], 8)
            self.assertGreater(res.summary["quad_remesh_static"]["quads"], 0)
            self.assertGreater(res.summary["quad_remesh_keep_pattern"]["quads"], 0)

            out_dir = Path(res.output_dir)
            doc_file = out_dir / res.doc_json_path
            self.assertTrue(doc_file.exists())
            restored = Document.from_json(doc_file.read_text(encoding="utf-8"))
            self.assertEqual(len(restored.pieces), len(res.document.pieces))
            self.assertEqual(len(restored.seams), len(res.document.seams))

            # 全ステップの doc JSON・画像・(メッシュ系では) npz 出力確認
            for step in res.steps:
                self.assertTrue((out_dir / step.doc_json_path).exists())
                p2 = out_dir / step.image_2d_path
                p3 = out_dir / step.image_3d_path
                self.assertTrue(p2.exists())
                self.assertTrue(p3.exists())
                with Image.open(p2) as im2, Image.open(p3) as im3:
                    self.assertGreater(im2.width, 100)
                    self.assertGreater(im3.height, 100)
                if step.phase in ("BUILD", "SIMULATION", "AUDIT", "QUAD_REMESH"):
                    self.assertTrue(step.mesh_npz_path)
                    self.assertTrue((out_dir / step.mesh_npz_path).exists())

            # APNG・HTML・Markdown の書き出し確認
            apng_name = export_apng_animation(
                res,
                output_path=out_dir / "tshirt_workflow.png",
                frame_duration_ms=500,
            )
            self.assertTrue(apng_name)
            self.assertTrue((out_dir / apng_name).exists())
            res.apng_path = apng_name

            html_path = generate_html_player([res], output_dir=root)
            manifest_path = root / "workflow_manifest.json"
            report_path = root / "gap_report.md"
            generate_markdown_report([res], output_path=report_path)

            self.assertTrue(html_path.exists())
            self.assertTrue(manifest_path.exists())
            self.assertTrue(report_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["garments"]), 1)
            report_text = report_path.read_text(encoding="utf-8")
            self.assertIn("Tシャツ", report_text)
            self.assertIn("![", report_text)
            self.assertIn("tshirt/tshirt_workflow.png", report_text)
            self.assertIn("tshirt/frames/step_", report_text)
            img_paths = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", report_text)
            self.assertGreater(len(img_paths), 0)
            for rel_img in img_paths:
                self.assertTrue(
                    (root / rel_img).is_file(),
                    f"gap_report.md 内の画像パスが見つかりません: {rel_img}",
                )

    def test_pants_waist_elastic_band_workflow(self) -> None:
        if is_software_gpu():
            self.skipTest("高密度60F本生産シミュレーションは物理GPU必須のためソフトウェアGPUではスキップ")
        bones = get_siroino_bones()
        _, _, collider_tris = load_siroino_collider()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = run_garment_workflow(
                "pants",
                output_dir=root / "pants",
                bones=bones,
                collider_tris=collider_tris,
                sim_frames=60,
                quad_size=0.01,
                render_images=False,
            )

            self.assertEqual(len(res.gaps), 0)
            self.assertEqual(len(res.document.elastic_bands), 1)
            band = next(iter(res.document.elastic_bands.values()))
            self.assertEqual(band.name, "Pants_Waist")
            self.assertEqual(len(band.edge_ranges), 8)
            band_piece_names = {
                res.document.pieces[er.piece_id].name
                for er in band.edge_ranges
                if er.piece_id in res.document.pieces
            }
            self.assertEqual(
                band_piece_names,
                {"Pants_Front_L", "Pants_Front_R", "Pants_Back_L", "Pants_Back_R"},
            )
            self.assertGreaterEqual(res.summary["build"]["vertices"], 2500)
            self.assertEqual(res.summary["build"]["degenerate_tris"], 0)
            self.assertEqual(res.summary["build"]["topology_issues"], 0)
            self.assertLess(res.summary["audit"]["max_seam_gap_m"], 0.01)
            self.assertEqual(res.summary["audit"]["self_intersections"], 0)
            self.assertEqual(res.summary["audit"]["collider_intersections"], 0)
            self.assertGreaterEqual(res.summary["quad_remesh_static"]["quads"], 2500)
            self.assertGreaterEqual(res.summary["quad_remesh_static"]["quad_ratio"], 0.95)

    def test_tshirt_bone_wrap_sleeve_closure(self) -> None:
        if is_software_gpu():
            self.skipTest("高密度42F本生産シミュレーションは物理GPU必須のためソフトウェアGPUではスキップ")
        bones = get_siroino_bones()
        _, _, collider_tris = load_siroino_collider()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = run_garment_workflow(
                "tshirt",
                output_dir=root / "tshirt",
                bones=bones,
                collider_tris=collider_tris,
                sim_frames=42,
                quad_size=0.01,
                render_images=False,
            )

            self.assertEqual(len(res.gaps), 0)
            self.assertGreaterEqual(res.summary["build"]["vertices"], 2500)
            self.assertGreaterEqual(res.summary["audit"]["waypoint_seams_total"], 20)
            self.assertEqual(
                res.summary["audit"]["waypoint_seams_closed"],
                res.summary["audit"]["waypoint_seams_total"],
            )
            self.assertLess(res.summary["audit"]["max_seam_gap_m"], 0.01)
            self.assertEqual(res.summary["audit"]["self_intersections"], 0)
            self.assertEqual(res.summary["audit"]["collider_intersections"], 0)

    def test_shirt_and_hoodie_workflow_smoke_and_build_metrics(self) -> None:
        """shirt / hoodie の実行・BUILD交差メトリクス・canvas_2d_pil bone_tilt反映・HTMLエスケープを検証."""
        from taremin_cloth.pattern.document import Placement
        from tools.pattern_workflow.canvas_2d_pil import render_3d_preview_from_document

        bones = get_siroino_bones()
        _, _, collider_tris = load_siroino_collider()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for gid in ("shirt", "hoodie"):
                res = run_garment_workflow(
                    gid,
                    output_dir=root / gid,
                    bones=bones,
                    collider_tris=collider_tris,
                    sim_frames=4,
                    quad_size=0.025,
                    edge_length_cm=2.5,
                    render_images=False,
                )
                self.assertEqual(len(res.gaps), 0)
                build_step = next(st for st in res.steps if st.phase == "BUILD")
                self.assertIn("build_self_intersections", build_step.metrics)
                self.assertIn("build_collider_intersections", build_step.metrics)
                self.assertGreater(res.summary["quad_remesh_static"]["quads"], 0)

            # HTML 出力に escapeHtml ヘルパーが含まれ、特殊文字を含むデータでも生のタグ展開を行わないこと
            res.steps[0].title = "Test<img src=x onerror=alert(1)>"
            html_path = generate_html_player([res], output_dir=root)
            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("function escapeHtml(value)", html_text)
            self.assertIn("${escapeHtml(st.title)}", html_text)

        # canvas_2d_pil の 3D プレビューが bone_tilt_deg を反映して描画結果を変えること
        doc = Document.new()
        p = doc.add_rectangle_piece((0.0, 0.0), (0.16, 0.24), name="TiltPanel")
        doc.placements[p.id] = Placement(
            piece_id=p.id, target_bone="Chest", bone_t=0.5, bone_angle_deg=0.0, surface_offset=0.12, bone_tilt_deg=0.0
        )
        im0 = render_3d_preview_from_document(doc, bones=bones, collider_tris=None, width=256, height=256)
        doc.placements[p.id].bone_tilt_deg = 35.0
        im35 = render_3d_preview_from_document(doc, bones=bones, collider_tris=None, width=256, height=256)
        import numpy as np
        self.assertGreater(int(np.sum(np.asarray(im0) != np.asarray(im35))), 0)


if __name__ == "__main__":
    unittest.main()
