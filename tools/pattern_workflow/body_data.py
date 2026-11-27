# -*- coding: utf-8 -*-
"""SiroinoSotai 素体コライダーメッシュおよび主要ボーン定義の読込ユーティリティ."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from taremin_cloth.pattern.session import BoneInfo3D
from taremin_cloth.utils.fixture_io import load_obj

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_COLLIDER_OBJ = (
    _REPO_ROOT / "tests" / "fixtures" / "bodies" / "siroino" / "SiroinoSotai_Mobile_collider.obj"
)


def load_siroino_collider(
    *,
    obj_path: Optional[Path] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SiroinoSotai コライダーOBJを読み込み、(verts, faces, tris_Nx3x3) を返す."""
    target = obj_path or _DEFAULT_COLLIDER_OBJ
    verts, faces = load_obj(str(target))
    tris = np.stack(
        [verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]],
        axis=1,
    ).astype(np.float32)
    return verts, faces, tris


def get_siroino_bones() -> dict[str, BoneInfo3D]:
    """Blender 5.2 で SiroinoSotai.blend から実測した主要ボーン座標辞書を返す."""
    raw_bones: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
        "Hips": ((0.000, -0.038, 0.740), (0.000, -0.038, 0.794)),
        "Spine": ((0.000, -0.038, 0.794), (0.000, -0.041, 0.889)),
        "Chest": ((0.000, -0.041, 0.889), (0.000, -0.009, 1.035)),
        "Neck": ((0.000, -0.009, 1.035), (0.000, -0.010, 1.104)),
        "Head": ((0.000, -0.010, 1.104), (0.000, -0.010, 1.175)),
        "Shoulder_L": ((0.014, -0.001, 1.018), (0.085, 0.006, 1.018)),
        "UpperArm_L": ((0.085, 0.006, 1.018), (0.278, 0.008, 1.018)),
        "LowerArm_L": ((0.278, 0.008, 1.018), (0.464, 0.006, 1.018)),
        "Shoulder_R": ((-0.014, -0.001, 1.018), (-0.085, 0.006, 1.018)),
        "UpperArm_R": ((-0.085, 0.006, 1.018), (-0.278, 0.008, 1.018)),
        "LowerArm_R": ((-0.278, 0.008, 1.018), (-0.464, 0.006, 1.018)),
        "UpperLeg_L": ((0.056, -0.015, 0.696), (0.056, -0.015, 0.414)),
        "LowerLeg_L": ((0.056, -0.015, 0.414), (0.056, 0.009, 0.084)),
        "UpperLeg_R": ((-0.056, -0.015, 0.696), (-0.056, -0.015, 0.414)),
        "LowerLeg_R": ((-0.056, -0.015, 0.414), (-0.056, 0.009, 0.084)),
    }
    return {
        name: BoneInfo3D(name=name, head_3d=head, tail_3d=tail)
        for name, (head, tail) in raw_bones.items()
    }
