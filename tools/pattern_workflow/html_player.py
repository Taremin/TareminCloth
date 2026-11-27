# -*- coding: utf-8 -*-
"""自己完結型 HTML アニメーション再生ビューア・APNG・Markdown レポート生成モジュール."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from .canvas_2d_pil import compose_step_frame
from .recorder import GarmentWorkflowResult, WorkflowGap


def export_apng_animation(
    result: GarmentWorkflowResult,
    *,
    output_path: Path,
    frame_duration_ms: int = 950,
) -> str:
    """1着分の工程ステップ画像を結合して APNG アニメーションを書き出す."""
    out_dir = Path(result.output_dir)
    composed_frames: list[Image.Image] = []
    total = len(result.steps)

    for step in result.steps:
        p2 = out_dir / step.image_2d_path
        p3 = out_dir / step.image_3d_path
        if not p2.exists() or not p3.exists():
            continue
        with Image.open(p2) as im2_raw, Image.open(p3) as im3_raw:
            im2 = im2_raw.convert("RGB")
            im3 = im3_raw.convert("RGB")
        header = f"{result.garment_name}  |  Step {step.index:02d}/{total:02d}  [{step.phase}]  {step.title}"
        ops_str = ", ".join(step.operations[:2]) if step.operations else ""
        footer = f"{step.description}   ({ops_str})"
        if len(footer) > 135:
            footer = footer[:132] + "..."
        frame = compose_step_frame(
            im2,
            im3,
            header_text=header,
            footer_text=footer,
            gap_count=len(step.gap_ids),
        )
        composed_frames.append(frame)

    if not composed_frames:
        return ""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    composed_frames[0].save(
        output_path,
        format="PNG",
        save_all=True,
        append_images=composed_frames[1:],
        duration=int(frame_duration_ms),
        loop=0,
    )
    return str(output_path.name)


_SEVERITY_ORDER: dict[str, int] = {
    "CRITICAL": 0,
    "HIGH": 1,
    "MEDIUM": 2,
    "LOW": 3,
}


def _rel_posix_path(target_path: Path, *, base_dir: Path) -> str:
    """base_dir から見た target_path の POSIX 形式相対パスを返す."""
    return os.path.relpath(str(target_path.resolve()), str(base_dir.resolve())).replace("\\", "/")


def _escape_md_cell(text: str) -> str:
    """Markdown テーブルセル用に改行とパイプ文字をエスケープする."""
    return str(text).replace("|", "｜").replace("\r\n", " ").replace("\n", " ")


def _img_md(
    alt_text: str,
    *,
    target_path: Optional[Path],
    base_dir: Path,
) -> str:
    """対象画像が存在する場合のみ Markdown 画像記法を返し、無ければ '-' を返す."""
    if target_path is None or not target_path.is_file():
        return "-"
    safe_alt = alt_text.replace("|", "／").replace("[", "(").replace("]", ")")
    rel = _rel_posix_path(target_path, base_dir=base_dir)
    return f"![{safe_alt}]({rel})"


def _find_phase_steps(result: GarmentWorkflowResult, *, phase: str) -> list[Any]:
    """指定フェーズに一致する工程リストを返す."""
    return [st for st in result.steps if st.phase == phase]


def _group_unique_gaps(
    results: list[GarmentWorkflowResult],
) -> list[dict[str, Any]]:
    """全衣服から検出された WorkflowGap を (category, title) で集約し重要度順で返す."""
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for res in results:
        step_map = {st.index: st for st in res.steps}
        for gap in res.gaps:
            key = (gap.category, gap.title)
            entry = groups.get(key)
            occ = {
                "garment_id": res.garment_id,
                "garment_name": res.garment_name,
                "gap_id": gap.gap_id,
                "step_index": gap.step_index,
                "workaround": gap.workaround,
                "result": res,
                "step": step_map.get(gap.step_index),
            }
            if entry is None:
                groups[key] = {
                    "category": gap.category,
                    "severity": gap.severity,
                    "title": gap.title,
                    "detail": gap.detail,
                    "source_location": gap.source_location,
                    "occurrences": [occ],
                }
            else:
                if _SEVERITY_ORDER.get(gap.severity, 99) < _SEVERITY_ORDER.get(entry["severity"], 99):
                    entry["severity"] = gap.severity
                if not entry["source_location"] and gap.source_location:
                    entry["source_location"] = gap.source_location
                entry["occurrences"].append(occ)

    ordered = list(groups.values())
    ordered.sort(key=lambda item: _SEVERITY_ORDER.get(item["severity"], 99))
    return ordered


def generate_markdown_report(
    results: list[GarmentWorkflowResult],
    *,
    output_path: Path,
) -> str:
    """衣服制作ワークフローを通じて検出されたパターンエディタの検証レポート・画像付き工程ログを出力する."""
    output_path = Path(output_path)
    base_dir = output_path.resolve().parent

    lines: list[str] = [
        "# パターンエディタ 衣服制作ワークフロー検証＆機能不足レポート",
        "",
        "パターンエディタの既存公式機能（ツールイベント・HUDカード・配置・ビルド・シミュレーション・Quadリメッシュ）のみを使用して実際の衣服4種類を端から端まで制作し、操作性・品質・不足機能を検証した結果です。",
        "",
        "## 1. 衣服別サマリー & 完成ギャラリー",
        "",
        "| 衣服 | 工程数 | ピース / 縫合 | ビルド頂点 / 面 | 縫合完了率 | 自己交差 | コライダー貫通 | Quad数 / Quad率 (STATIC_MERGED) | KEEP_PATTERN 縫合辺 | 検出Gap数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for res in results:
        s = res.summary
        bld = s.get("build", {})
        sim = s.get("simulation", {})
        aud = s.get("audit", {})
        q_st = s.get("quad_remesh_static", {})
        q_kp = s.get("quad_remesh_keep_pattern", {})
        last_step = res.steps[-1] if res.steps else None
        pieces_cnt = last_step.metrics.get("pieces", "-") if last_step else "-"
        seams_cnt = last_step.metrics.get("seams", "-") if last_step else "-"
        lines.append(
            f"| {res.garment_name} (`{res.garment_id}`) | {len(res.steps)} | "
            f"{pieces_cnt} / {seams_cnt} | "
            f"{bld.get('vertices', '-')} / {bld.get('triangles', '-')} | "
            f"{sim.get('sewing_closure_ratio', 0.0) * 100.0:.1f}% | "
            f"{aud.get('self_intersections', '-')} | "
            f"{aud.get('collider_intersections', '-')} | "
            f"{q_st.get('quads', '-')} ({q_st.get('quad_ratio', 0.0) * 100.0:.1f}%) | "
            f"{q_kp.get('loose_edges', '-')} | "
            f"{len(res.gaps)} |"
        )

    lines.extend([
        "",
        "### 完成ビジュアル一覧",
        "",
        "| 衣服 | 2D最終型紙 | 3D配置 | 交差監査 (前面) | Quadリメッシュ (前面) |",
        "|---|---|---|---|---|",
    ])

    for res in results:
        res_dir = Path(res.output_dir)
        placement_steps = _find_phase_steps(res, phase="PLACEMENT")
        audit_steps = _find_phase_steps(res, phase="AUDIT")
        quad_steps = _find_phase_steps(res, phase="QUAD_REMESH")

        p2d_src = (res_dir / placement_steps[0].image_2d_path) if (placement_steps and placement_steps[0].image_2d_path) else None
        p3d_src = (res_dir / placement_steps[0].image_3d_path) if (placement_steps and placement_steps[0].image_3d_path) else None
        aud_src = (res_dir / audit_steps[0].image_3d_path) if (audit_steps and audit_steps[0].image_3d_path) else None
        quad_src = (res_dir / quad_steps[0].image_3d_path) if (quad_steps and quad_steps[0].image_3d_path) else None

        lines.append(
            f"| **{res.garment_name}**<br>(`{res.garment_id}`) | "
            f"{_img_md(f'{res.garment_id} 2D型紙', target_path=p2d_src, base_dir=base_dir)} | "
            f"{_img_md(f'{res.garment_id} 3D配置', target_path=p3d_src, base_dir=base_dir)} | "
            f"{_img_md(f'{res.garment_id} 交差監査', target_path=aud_src, base_dir=base_dir)} | "
            f"{_img_md(f'{res.garment_id} Quadリメッシュ', target_path=quad_src, base_dir=base_dir)} |"
        )

    lines.extend([
        "",
        "## 2. 確認された機能不足・課題一覧 (WorkflowGaps)",
        "",
    ])

    grouped_gaps = _group_unique_gaps(results)
    if not grouped_gaps:
        lines.append("機能不足は検出されませんでした。")
    else:
        lines.extend([
            "重複する課題を衣服横断で集約し、重要度順（`HIGH` → `MEDIUM` → `LOW`）に整理しています。",
            "",
            "| 重要度 | 分類 | 課題タイトル | 該当衣服・ステップ | 該当実装箇所 |",
            "|---|---|---|---|---|",
        ])
        for grp in grouped_gaps:
            occ_labels = ", ".join(f"`{o['garment_id']}` S{o['step_index']}" for o in grp["occurrences"])
            loc = f"`{grp['source_location']}`" if grp["source_location"] else "-"
            lines.append(
                f"| `{grp['severity']}` | `{grp['category']}` | "
                f"{_escape_md_cell(grp['title'])} | {occ_labels} | {loc} |"
            )
        lines.append("")

        for idx, grp in enumerate(grouped_gaps, start=1):
            occ_detail = " / ".join(
                f"{o['garment_name']} (`{o['gap_id']}`, Step {o['step_index']})"
                for o in grp["occurrences"]
            )
            lines.extend([
                f"### {idx}. [{grp['severity']}] {grp['title']}",
                f"- **分類**: `{grp['category']}`",
                f"- **該当**: {occ_detail}",
                f"- **詳細**: {grp['detail']}",
            ])
            unique_workarounds: list[tuple[str, str]] = []
            seen_wa: set[str] = set()
            for o in grp["occurrences"]:
                wa = str(o["workaround"]).strip()
                if wa and wa not in seen_wa:
                    seen_wa.add(wa)
                    unique_workarounds.append((o["garment_id"], wa))
            if len(unique_workarounds) == 1:
                lines.append(f"- **今回の回避策**: {unique_workarounds[0][1]}")
            elif unique_workarounds:
                joined_wa = " / ".join(f"{gid}: {wa}" for gid, wa in unique_workarounds)
                lines.append(f"- **今回の回避策**: {joined_wa}")
            if grp["source_location"]:
                lines.append(f"- **該当実装箇所**: `{grp['source_location']}`")

            first_occ = grp["occurrences"][0]
            first_step = first_occ["step"]
            if first_step is not None:
                first_dir = Path(first_occ["result"].output_dir)
                s2d = (first_dir / first_step.image_2d_path) if first_step.image_2d_path else None
                s3d = (first_dir / first_step.image_3d_path) if first_step.image_3d_path else None
                md2 = _img_md(f"{first_occ['garment_id']} Step {first_step.index} 2D", target_path=s2d, base_dir=base_dir)
                md3 = _img_md(f"{first_occ['garment_id']} Step {first_step.index} 3D", target_path=s3d, base_dir=base_dir)
                if md2 != "-" or md3 != "-":
                    lines.extend([
                        "",
                        f"| 発生場面 2Dキャンバス ({first_occ['garment_id']} Step {first_step.index}) | 発生場面 3Dプレビュー |",
                        "|---|---|",
                        f"| {md2} | {md3} |",
                    ])
            lines.append("")

    lines.extend([
        "## 3. 衣服別の工程アニメーション & 全工程ビジュアルログ",
        "",
    ])
    html_index = base_dir / "index.html"
    for res in results:
        res_dir = Path(res.output_dir)
        lines.append(f"### {res.garment_name} (`{res.garment_id}`)")
        doc_path = res_dir / res.doc_json_path if res.doc_json_path else None
        link_parts: list[str] = []
        if doc_path is not None and doc_path.is_file():
            rel_doc = _rel_posix_path(doc_path, base_dir=base_dir)
            link_parts.append(f"ドキュメントJSON: [{res.doc_json_path}]({rel_doc})")
        elif res.doc_json_path:
            link_parts.append(f"ドキュメントJSON: `{res.garment_id}/{res.doc_json_path}`")
        if html_index.is_file():
            link_parts.append("HTMLプレイヤー: [index.html](index.html)")
        if link_parts:
            lines.append("- " + " / ".join(link_parts))

        apng_file = (res_dir / res.apng_path) if res.apng_path else None
        if apng_file is not None and apng_file.is_file():
            lines.extend([
                "",
                f"![{res.garment_name} 工程アニメーション]({_rel_posix_path(apng_file, base_dir=base_dir)})",
            ])

        audit_steps = _find_phase_steps(res, phase="AUDIT")
        quad_steps = _find_phase_steps(res, phase="QUAD_REMESH")
        aud_f = (res_dir / audit_steps[0].image_3d_path) if len(audit_steps) >= 1 and audit_steps[0].image_3d_path else None
        aud_b = (res_dir / audit_steps[1].image_3d_path) if len(audit_steps) >= 2 and audit_steps[1].image_3d_path else None
        quad_f = (res_dir / quad_steps[0].image_3d_path) if len(quad_steps) >= 1 and quad_steps[0].image_3d_path else None
        quad_b = (res_dir / quad_steps[1].image_3d_path) if len(quad_steps) >= 2 and quad_steps[1].image_3d_path else None
        view_cells = [
            _img_md(f"{res.garment_id} 交差監査(前面)", target_path=aud_f, base_dir=base_dir),
            _img_md(f"{res.garment_id} 交差監査(背面)", target_path=aud_b, base_dir=base_dir),
            _img_md(f"{res.garment_id} Quad(前面)", target_path=quad_f, base_dir=base_dir),
            _img_md(f"{res.garment_id} Quad(背面)", target_path=quad_b, base_dir=base_dir),
        ]
        if any(cell != "-" for cell in view_cells):
            lines.extend([
                "",
                "#### 交差監査・Quadリメッシュ前後ビュー比較",
                "",
                "| 交差監査 (前面) | 交差監査 (背面) | Quadリメッシュ (前面) | Quadリメッシュ (背面) |",
                "|---|---|---|---|",
                "| " + " | ".join(view_cells) + " |",
            ])

        lines.extend([
            "",
            "#### 全工程ビジュアルログ",
            "",
            "| # | フェーズ / 工程タイトル | 2Dキャンバス | 3Dプレビュー / 結果 | 操作API・GAP |",
            "|---:|---|---|---|---|",
        ])
        for st in res.steps:
            ops = "<br>".join(f"`{op}`" for op in st.operations[:2]) if st.operations else "-"
            gap_str = "<br>GAP: " + ", ".join(f"`{gid}`" for gid in st.gap_ids) if st.gap_ids else ""
            p2 = (res_dir / st.image_2d_path) if st.image_2d_path else None
            p3 = (res_dir / st.image_3d_path) if st.image_3d_path else None
            img2_md = _img_md(f"{res.garment_id} Step {st.index:02d} 2D", target_path=p2, base_dir=base_dir)
            img3_md = _img_md(f"{res.garment_id} Step {st.index:02d} 3D", target_path=p3, base_dir=base_dir)
            title_cell = f"`{st.phase}`<br>**{_escape_md_cell(st.title)}**"
            lines.append(
                f"| {st.index} | {title_cell} | {img2_md} | {img3_md} | {ops}{gap_str} |"
            )
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return str(output_path)


def _to_manifest_dict(results: list[GarmentWorkflowResult], *, output_dir: Path) -> dict[str, Any]:
    """HTMLビューアおよび外部ツール向けのJSONマニフェスト辞書を構築する."""
    garments_payload: list[dict[str, Any]] = []
    for res in results:
        res_dir = Path(res.output_dir)
        try:
            rel_prefix = res_dir.relative_to(output_dir).as_posix()
        except ValueError:
            rel_prefix = res.garment_id
        d = res.to_dict()
        d["rel_dir"] = rel_prefix
        for st in d["steps"]:
            if st["image_2d_path"]:
                st["image_2d_url"] = f"{rel_prefix}/{st['image_2d_path']}"
            if st["image_3d_path"]:
                st["image_3d_url"] = f"{rel_prefix}/{st['image_3d_path']}"
            if st.get("doc_json_path"):
                st["doc_json_url"] = f"{rel_prefix}/{st['doc_json_path']}"
            if st.get("mesh_npz_path"):
                st["mesh_npz_url"] = f"{rel_prefix}/{st['mesh_npz_path']}"
        garments_payload.append(d)

    return {
        "title": "パターンエディタ 衣服制作ワークフロー工程再生ツール",
        "garments": garments_payload,
    }


def generate_html_player(
    results: list[GarmentWorkflowResult],
    *,
    output_dir: Path,
    title: str = "パターンエディタ 衣服制作ワークフロー工程再生ツール",
) -> Path:
    """1工程ずつアニメーション再生できる自己完結型 HTML プレイヤーを生成する."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = _to_manifest_dict(results, output_dir=output_dir)
    manifest["title"] = title
    manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2)
    (output_dir / "workflow_manifest.json").write_text(manifest_json, encoding="utf-8")

    embedded_json = manifest_json.replace("</", "<\\/")
    escaped_title = html.escape(title)

    html_text = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escaped_title}</title>
<style>
  :root {{
    --bg: #111419;
    --panel: #191e26;
    --panel2: #222936;
    --border: #313b4d;
    --text: #e6ecf5;
    --muted: #93a3ba;
    --accent: #4aa3ff;
    --warn: #e67e22;
    --danger: #e74c3c;
    --ok: #2ecc71;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: "Meiryo UI", "Yu Gothic UI", "Segoe UI", sans-serif;
    line-height: 1.5;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 20px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }}
  header h1 {{
    margin: 0;
    font-size: 17px;
    font-weight: 700;
  }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .tab-btn {{
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 14px;
    cursor: pointer;
    font-size: 13px;
  }}
  .tab-btn.active {{
    background: var(--accent);
    color: #0b1320;
    border-color: var(--accent);
    font-weight: 700;
  }}
  main {{
    padding: 16px 20px 28px;
    max-width: 1640px;
    margin: 0 auto;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    padding: 10px 14px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 14px;
  }}
  .btn {{
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 12px;
    cursor: pointer;
    font-size: 13px;
  }}
  .btn:hover {{ border-color: var(--accent); }}
  .btn.primary {{
    background: var(--accent);
    color: #09131e;
    border-color: var(--accent);
    font-weight: 700;
  }}
  .seek-wrap {{
    flex: 1 1 260px;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  input[type="range"] {{
    width: 100%;
    accent-color: var(--accent);
  }}
  select {{
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
  }}
  .viewport-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-bottom: 14px;
  }}
  @media (max-width: 1050px) {{
    .viewport-grid {{ grid-template-columns: 1fr; }}
  }}
  .pane {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }}
  .pane-head {{
    padding: 8px 12px;
    background: var(--panel2);
    border-bottom: 1px solid var(--border);
    font-size: 13px;
    font-weight: 600;
    display: flex;
    justify-content: space-between;
  }}
  .pane img {{
    display: block;
    width: 100%;
    height: auto;
    background: #14171d;
  }}
  .info-grid {{
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    gap: 14px;
  }}
  @media (max-width: 1050px) {{
    .info-grid {{ grid-template-columns: 1fr; }}
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
  }}
  .card h2 {{
    margin: 0 0 8px;
    font-size: 15px;
  }}
  .phase-pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    background: #273852;
    color: #9ed0ff;
    margin-right: 8px;
  }}
  .ops-list {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
  }}
  .op-chip {{
    background: #111620;
    border: 1px solid var(--border);
    padding: 3px 8px;
    border-radius: 5px;
    font-family: Consolas, monospace;
    font-size: 12px;
    color: #b8d8ff;
  }}
  .metrics-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(135px, 1fr));
    gap: 8px;
    margin-top: 10px;
  }}
  .metric-box {{
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 10px;
  }}
  .metric-k {{ font-size: 11px; color: var(--muted); }}
  .metric-v {{ font-size: 15px; font-weight: 700; }}
  .gap-item {{
    border-left: 4px solid var(--warn);
    background: rgba(230, 126, 34, 0.1);
    padding: 8px 12px;
    border-radius: 4px;
    margin-top: 8px;
    font-size: 13px;
  }}
  .gap-item.HIGH, .gap-item.CRITICAL {{
    border-left-color: var(--danger);
    background: rgba(231, 76, 60, 0.12);
  }}
  .step-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 14px;
  }}
  .step-chip {{
    background: var(--panel2);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 5px 9px;
    border-radius: 5px;
    font-size: 12px;
    cursor: pointer;
  }}
  .step-chip.active {{
    border-color: var(--accent);
    background: #233c5c;
    font-weight: 700;
  }}
  .step-chip.has-gap {{
    border-color: var(--warn);
  }}
  .hidden {{ display: none; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  th, td {{
    border: 1px solid var(--border);
    padding: 8px 10px;
    text-align: left;
  }}
  th {{ background: var(--panel2); }}
</style>
</head>
<body>
<header>
  <h1>{escaped_title}</h1>
  <div class="tabs" id="garmentTabs"></div>
</header>

<main>
  <section id="playerView">
    <div class="controls">
      <button class="btn" id="btnFirst" title="最初の工程">⏮ 最初</button>
      <button class="btn" id="btnPrev" title="前の工程 (←)">◀ 戻る</button>
      <button class="btn primary" id="btnPlay" title="再生 / 一時停止 (Space)">▶ 再生</button>
      <button class="btn" id="btnNext" title="次の工程 (→)">次へ ▶</button>
      <button class="btn" id="btnLast" title="最後の工程">最後 ⏭</button>
      <div class="seek-wrap">
        <span id="stepCounter" style="min-width:90px;font-weight:700;">Step 01/01</span>
        <input type="range" id="seekBar" min="0" max="0" value="0">
      </div>
      <label style="font-size:13px;">再生速度
        <select id="speedSelect">
          <option value="1600">0.6x (1.6秒)</option>
          <option value="950" selected>1.0x (0.95秒)</option>
          <option value="450">2.0x (0.45秒)</option>
        </select>
      </label>
    </div>

    <div class="viewport-grid">
      <div class="pane">
        <div class="pane-head">
          <span>2D パターンエディタ（作図・展開・曲線・縫合・HUD）</span>
          <span id="label2d"></span>
        </div>
        <img id="img2d" alt="2D Pattern View">
      </div>
      <div class="pane">
        <div class="pane-head">
          <span>3D 配置 / シミュレーション / 貫通監査 / Quad リメッシュ</span>
          <span id="label3d"></span>
        </div>
        <img id="img3d" alt="3D View">
      </div>
    </div>

    <div class="info-grid">
      <div class="card">
        <h2 id="stepTitle"></h2>
        <div id="stepDesc" style="color:var(--muted);font-size:14px;"></div>
        <div class="ops-list" id="opsList"></div>
        <div id="stepGaps"></div>
      </div>
      <div class="card">
        <h2>工程メトリクス / 縫合・交差・リメッシュ指標</h2>
        <div class="metrics-grid" id="metricsGrid"></div>
      </div>
    </div>

    <div class="card" style="margin-top:14px;">
      <h2>全工程タイムライン（オレンジ枠＝機能不足/Gap検出あり）</h2>
      <div class="step-strip" id="stepStrip"></div>
    </div>
  </section>

  <section id="gapsOverview" class="hidden">
    <div class="card" style="margin-bottom:14px;">
      <h2>全衣服 検証サマリー</h2>
      <table id="summaryTable"></table>
    </div>
    <div class="card">
      <h2>パターンエディタ 機能不足・課題一覧（クリックで該当ステップへ移動）</h2>
      <div id="allGapsList"></div>
    </div>
  </section>
</main>

<script>
window.__WORKFLOW_DATA__ = {embedded_json};
(function() {{
  const data = window.__WORKFLOW_DATA__;
  const garments = data.garments || [];
  let currentGarmentIdx = 0;
  let currentStepIdx = 0;
  let playing = false;
  let timer = null;
  let showGapTab = false;

  const tabsEl = document.getElementById("garmentTabs");
  const playerView = document.getElementById("playerView");
  const gapsOverview = document.getElementById("gapsOverview");
  const seekBar = document.getElementById("seekBar");
  const btnPlay = document.getElementById("btnPlay");
  const speedSelect = document.getElementById("speedSelect");

  function stopPlay() {{
    playing = false;
    if (timer) {{ clearInterval(timer); timer = null; }}
    btnPlay.textContent = "▶ 再生";
  }}

  function startPlay() {{
    const g = garments[currentGarmentIdx];
    if (!g || !g.steps.length) return;
    if (currentStepIdx >= g.steps.length - 1) currentStepIdx = 0;
    playing = true;
    btnPlay.textContent = "⏸ 一時停止";
    const intervalMs = parseInt(speedSelect.value, 10) || 950;
    if (timer) clearInterval(timer);
    timer = setInterval(() => {{
      const curG = garments[currentGarmentIdx];
      if (currentStepIdx < curG.steps.length - 1) {{
        currentStepIdx += 1;
        renderStep();
      }} else {{
        stopPlay();
      }}
    }}, intervalMs);
  }}

  function escapeHtml(value) {{
    return String(value ?? "").replace(/[&<>"']/g, ch => ({{
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }}[ch]));
  }}

  function sanitizeSeverity(sev) {{
    const s = String(sev ?? "").toUpperCase();
    return /^[A-Z0-9_-]+$/.test(s) ? s : "INFO";
  }}

  function renderTabs() {{
    tabsEl.innerHTML = "";
    garments.forEach((g, idx) => {{
      const b = document.createElement("button");
      b.className = "tab-btn" + (!showGapTab && idx === currentGarmentIdx ? " active" : "");
      b.textContent = `${{g.garment_name}} (${{g.steps.length}}工程 / Gap:${{g.gaps.length}})`;
      b.onclick = () => {{
        stopPlay();
        showGapTab = false;
        currentGarmentIdx = idx;
        currentStepIdx = 0;
        renderTabs();
        renderStep();
      }};
      tabsEl.appendChild(b);
    }});

    const totalGaps = garments.reduce((acc, g) => acc + g.gaps.length, 0);
    const gb = document.createElement("button");
    gb.className = "tab-btn" + (showGapTab ? " active" : "");
    gb.textContent = `機能不足・全体サマリー (${{totalGaps}}件)`;
    gb.onclick = () => {{
      stopPlay();
      showGapTab = true;
      renderTabs();
      renderOverview();
    }};
    tabsEl.appendChild(gb);
  }}

  function renderStep() {{
    playerView.classList.remove("hidden");
    gapsOverview.classList.add("hidden");
    const g = garments[currentGarmentIdx];
    if (!g || !g.steps.length) return;
    const st = g.steps[currentStepIdx];
    const gapMap = new Map((g.gaps || []).map(x => [x.gap_id, x]));

    document.getElementById("stepCounter").textContent = `Step ${{String(st.index).padStart(2, "0")}}/${{String(g.steps.length).padStart(2, "0")}}`;
    seekBar.max = String(g.steps.length - 1);
    seekBar.value = String(currentStepIdx);

    document.getElementById("img2d").src = st.image_2d_url || "";
    document.getElementById("img3d").src = st.image_3d_url || "";
    document.getElementById("label2d").textContent = st.phase;
    document.getElementById("label3d").textContent = st.title;

    const titleEl = document.getElementById("stepTitle");
    titleEl.innerHTML = `<span class="phase-pill">${{escapeHtml(st.phase)}}</span>${{escapeHtml(st.title)}}`;
    document.getElementById("stepDesc").textContent = st.description || "";

    const opsEl = document.getElementById("opsList");
    opsEl.innerHTML = "";
    (st.operations || []).forEach(op => {{
      const sp = document.createElement("span");
      sp.className = "op-chip";
      sp.textContent = op;
      opsEl.appendChild(sp);
    }});

    const gapsEl = document.getElementById("stepGaps");
    gapsEl.innerHTML = "";
    (st.gap_ids || []).forEach(gid => {{
      const gp = gapMap.get(gid);
      if (!gp) return;
      const dv = document.createElement("div");
      const sevClass = sanitizeSeverity(gp.severity);
      dv.className = "gap-item " + sevClass;
      dv.innerHTML = `<strong>[${{escapeHtml(sevClass)}}] ${{escapeHtml(gp.gap_id)}}: ${{escapeHtml(gp.title)}}</strong><br>${{escapeHtml(gp.detail)}}<br><span style="color:var(--muted)">回避策: ${{escapeHtml(gp.workaround)}}</span>`;
      gapsEl.appendChild(dv);
    }});

    const mGrid = document.getElementById("metricsGrid");
    mGrid.innerHTML = "";
    Object.entries(st.metrics || {{}}).forEach(([k, v]) => {{
      const box = document.createElement("div");
      box.className = "metric-box";
      box.innerHTML = `<div class="metric-k">${{escapeHtml(k)}}</div><div class="metric-v">${{escapeHtml(v)}}</div>`;
      mGrid.appendChild(box);
    }});

    const strip = document.getElementById("stepStrip");
    strip.innerHTML = "";
    g.steps.forEach((s, idx) => {{
      const chip = document.createElement("button");
      chip.className = "step-chip"
        + (idx === currentStepIdx ? " active" : "")
        + ((s.gap_ids && s.gap_ids.length > 0) ? " has-gap" : "");
      chip.textContent = `${{s.index}}. ${{s.title}}`;
      chip.onclick = () => {{
        stopPlay();
        currentStepIdx = idx;
        renderStep();
      }};
      strip.appendChild(chip);
    }});
  }}

  function renderOverview() {{
    playerView.classList.add("hidden");
    gapsOverview.classList.remove("hidden");

    const tbl = document.getElementById("summaryTable");
    tbl.innerHTML = `<tr>
      <th>衣服</th><th>工程数</th><th>ビルド頂点/面</th><th>縫合完了率</th>
      <th>自己交差</th><th>コライダー貫通</th><th>Quad数 (STATIC)</th><th>Quad率</th><th>Gap件数</th>
    </tr>`;
    garments.forEach(g => {{
      const s = g.summary || {{}};
      const b = s.build || {{}};
      const sim = s.simulation || {{}};
      const a = s.audit || {{}};
      const q = s.quad_remesh_static || {{}};
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${{escapeHtml(g.garment_name)}}</td>
        <td>${{escapeHtml(g.steps.length)}}</td>
        <td>${{escapeHtml(b.vertices ?? "-")}} / ${{escapeHtml(b.triangles ?? "-")}}</td>
        <td>${{((sim.sewing_closure_ratio || 0) * 100).toFixed(1)}}%</td>
        <td>${{escapeHtml(a.self_intersections ?? "-")}}</td>
        <td>${{escapeHtml(a.collider_intersections ?? "-")}}</td>
        <td>${{escapeHtml(q.quads ?? "-")}}</td>
        <td>${{((q.quad_ratio || 0) * 100).toFixed(1)}}%</td>
        <td>${{escapeHtml(g.gaps.length)}}</td>
      `;
      tbl.appendChild(tr);
    }});

    const list = document.getElementById("allGapsList");
    list.innerHTML = "";
    garments.forEach((g, gIdx) => {{
      (g.gaps || []).forEach(gp => {{
        const dv = document.createElement("div");
        const sevClass = sanitizeSeverity(gp.severity);
        dv.className = "gap-item " + sevClass;
        dv.style.cursor = "pointer";
        dv.innerHTML = `
          <strong>[${{escapeHtml(sevClass)}}] ${{escapeHtml(gp.gap_id)}}: ${{escapeHtml(gp.title)}}</strong>
          （対象: ${{escapeHtml(g.garment_name)}} Step ${{escapeHtml(gp.step_index)}} / ${{escapeHtml(gp.category)}}）<br>
          ${{escapeHtml(gp.detail)}}<br>
          <span style="color:var(--muted)">回避策: ${{escapeHtml(gp.workaround)}}</span>
        `;
        dv.onclick = () => {{
          showGapTab = false;
          currentGarmentIdx = gIdx;
          currentStepIdx = Math.max(0, Math.min(g.steps.length - 1, (gp.step_index || 1) - 1));
          renderTabs();
          renderStep();
        }};
        list.appendChild(dv);
      }});
    }});
  }}

  document.getElementById("btnFirst").onclick = () => {{ stopPlay(); currentStepIdx = 0; renderStep(); }};
  document.getElementById("btnLast").onclick = () => {{ stopPlay(); currentStepIdx = Math.max(0, garments[currentGarmentIdx].steps.length - 1); renderStep(); }};
  document.getElementById("btnPrev").onclick = () => {{ stopPlay(); if (currentStepIdx > 0) {{ currentStepIdx -= 1; renderStep(); }} }};
  document.getElementById("btnNext").onclick = () => {{
    stopPlay();
    const n = garments[currentGarmentIdx].steps.length;
    if (currentStepIdx < n - 1) {{ currentStepIdx += 1; renderStep(); }}
  }};
  btnPlay.onclick = () => {{ playing ? stopPlay() : startPlay(); }};
  seekBar.oninput = (e) => {{ stopPlay(); currentStepIdx = parseInt(e.target.value, 10) || 0; renderStep(); }};
  speedSelect.onchange = () => {{ if (playing) startPlay(); }};
  document.addEventListener("keydown", (e) => {{
    if (showGapTab) return;
    if (e.code === "Space") {{ e.preventDefault(); playing ? stopPlay() : startPlay(); }}
    else if (e.code === "ArrowLeft") {{ stopPlay(); if (currentStepIdx > 0) {{ currentStepIdx -= 1; renderStep(); }} }}
    else if (e.code === "ArrowRight") {{
      stopPlay();
      const n = garments[currentGarmentIdx].steps.length;
      if (currentStepIdx < n - 1) {{ currentStepIdx += 1; renderStep(); }}
    }}
  }});

  renderTabs();
  renderStep();
}})();
</script>
</body>
</html>
"""
    index_path = output_dir / "index.html"
    index_path.write_text(html_text, encoding="utf-8")
    return index_path
