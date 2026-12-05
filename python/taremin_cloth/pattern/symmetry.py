# -*- coding: utf-8 -*-
"""型紙ピース間の対称ライブリンク（左右鏡像・前後対向）同期ロジック (Blender非依存)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional, Sequence

from .geometry import build_arc_table, compute_bounding_box
from .ids import new_id

if TYPE_CHECKING:
    from .document import Document, EdgeRange, ElasticBand, Path, Piece, Seam


class SymmetryMode(str, Enum):
    """ピース対称リンクの種別."""
    MIRROR_LR = "MIRROR_LR"
    OPPOSITE_FB = "OPPOSITE_FB"


@dataclass
class PieceLink:
    """2つの型紙ピース間の対称ライブリンク定義とID対応マップ（すべて A -> B 方向で保持）."""
    id: str
    piece_a_id: str
    piece_b_id: str
    mode: SymmetryMode = SymmetryMode.MIRROR_LR
    sync_shape: bool = True
    sync_placement: bool = True
    sync_seams: bool = True
    mirror_origin_a: tuple[float, float] = (0.0, 0.0)
    mirror_origin_b: tuple[float, float] = (0.0, 0.0)
    mirror_normal: tuple[float, float] = (1.0, 0.0)
    path_map: dict[str, str] = field(default_factory=dict)
    node_map: dict[str, str] = field(default_factory=dict)
    notch_map: dict[str, str] = field(default_factory=dict)
    seam_map: dict[str, str] = field(default_factory=dict)
    band_map: dict[str, str] = field(default_factory=dict)

    def involves(self, piece_id: str) -> bool:
        """指定ピースがこのリンクの当事者であるか返す."""
        return piece_id == self.piece_a_id or piece_id == self.piece_b_id

    def other_piece_id(self, piece_id: str) -> Optional[str]:
        """指定ピースの相手側 piece_id を返す."""
        if piece_id == self.piece_a_id:
            return self.piece_b_id
        if piece_id == self.piece_b_id:
            return self.piece_a_id
        return None

    def get_axis_origins_from(
        self,
        source_piece_id: str,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """source_piece_id を基準とした (origin_src, origin_dst) を返す."""
        if source_piece_id == self.piece_a_id:
            return (self.mirror_origin_a, self.mirror_origin_b)
        return (self.mirror_origin_b, self.mirror_origin_a)

    def get_maps_from(self, source_piece_id: str) -> dict[str, dict[str, str]]:
        """source_piece_id -> target_piece_id 方向の全IDマップ辞書を返す."""
        if source_piece_id == self.piece_a_id:
            return {
                "path": dict(self.path_map),
                "node": dict(self.node_map),
                "notch": dict(self.notch_map),
                "seam": dict(self.seam_map),
                "band": dict(self.band_map),
            }
        return {
            "path": {v: k for k, v in self.path_map.items()},
            "node": {v: k for k, v in self.node_map.items()},
            "notch": {v: k for k, v in self.notch_map.items()},
            "seam": {v: k for k, v in self.seam_map.items()},
            "band": {v: k for k, v in self.band_map.items()},
        }

    def update_maps_from(
        self,
        source_piece_id: str,
        *,
        path_map: Optional[dict[str, str]] = None,
        node_map: Optional[dict[str, str]] = None,
        notch_map: Optional[dict[str, str]] = None,
        seam_map: Optional[dict[str, str]] = None,
        band_map: Optional[dict[str, str]] = None,
    ) -> None:
        """source_piece_id -> target_piece_id 方向のマップを A -> B 形式へ正規化して格納する."""
        is_a = (source_piece_id == self.piece_a_id)
        if path_map is not None:
            self.path_map = dict(path_map) if is_a else {v: k for k, v in path_map.items()}
        if node_map is not None:
            self.node_map = dict(node_map) if is_a else {v: k for k, v in node_map.items()}
        if notch_map is not None:
            self.notch_map = dict(notch_map) if is_a else {v: k for k, v in notch_map.items()}
        if seam_map is not None:
            self.seam_map = dict(seam_map) if is_a else {v: k for k, v in seam_map.items()}
        if band_map is not None:
            self.band_map = dict(band_map) if is_a else {v: k for k, v in band_map.items()}

    def set_mapping(
        self,
        kind: str,
        *,
        source_piece_id: str,
        src_id: str,
        dst_id: str,
    ) -> None:
        """単一IDペアを A -> B 方向へ正規化して登録する."""
        target_dict = getattr(self, f"{kind}_map")
        if source_piece_id == self.piece_a_id:
            target_dict[src_id] = dst_id
        else:
            target_dict[dst_id] = src_id

    def remove_mapping_by_any_id(self, kind: str, item_id: str) -> None:
        """A側またはB側のIDに一致するマップエントリを削除する."""
        target_dict: dict[str, str] = getattr(self, f"{kind}_map")
        for k, v in list(target_dict.items()):
            if k == item_id or v == item_id:
                del target_dict[k]

    def resolve_other_id(self, kind: str, item_id: str) -> Optional[str]:
        """指定マップから item_id に対応する相手側ID（どちら側でも可）を返す."""
        target_dict: dict[str, str] = getattr(self, f"{kind}_map")
        if item_id in target_dict:
            return target_dict[item_id]
        for k, v in target_dict.items():
            if v == item_id:
                return k
        return None

    def to_dict(self) -> dict[str, Any]:
        """辞書形式へ変換する."""
        data = asdict(self)
        data["mode"] = self.mode.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PieceLink:
        """辞書から PieceLink を復元する."""
        raw_mode = data.get("mode", SymmetryMode.MIRROR_LR.value)
        try:
            mode = SymmetryMode(raw_mode)
        except ValueError:
            mode = SymmetryMode.MIRROR_LR

        def _pair2(raw: Any, default: tuple[float, float]) -> tuple[float, float]:
            if isinstance(raw, (list, tuple)) and len(raw) >= 2:
                try:
                    x, y = float(raw[0]), float(raw[1])
                except (TypeError, ValueError):
                    return default
                if math.isfinite(x) and math.isfinite(y):
                    return (x, y)
            return default

        def _str_dict(raw: Any) -> dict[str, str]:
            if not isinstance(raw, dict):
                return {}
            return {str(k): str(v) for k, v in raw.items()}

        nx, ny = _pair2(data.get("mirror_normal"), (1.0, 0.0))
        nlen = math.hypot(nx, ny)
        if nlen < 1e-8:
            nx, ny = 1.0, 0.0
        else:
            nx, ny = nx / nlen, ny / nlen

        return cls(
            id=str(data.get("id", "")),
            piece_a_id=str(data.get("piece_a_id", "")),
            piece_b_id=str(data.get("piece_b_id", "")),
            mode=mode,
            sync_shape=bool(data.get("sync_shape", True)),
            sync_placement=bool(data.get("sync_placement", True)),
            sync_seams=bool(data.get("sync_seams", True)),
            mirror_origin_a=_pair2(data.get("mirror_origin_a"), (0.0, 0.0)),
            mirror_origin_b=_pair2(data.get("mirror_origin_b"), (0.0, 0.0)),
            mirror_normal=(nx, ny),
            path_map=_str_dict(data.get("path_map")),
            node_map=_str_dict(data.get("node_map")),
            notch_map=_str_dict(data.get("notch_map")),
            seam_map=_str_dict(data.get("seam_map")),
            band_map=_str_dict(data.get("band_map")),
        )


def _reflect_point_between(
    pt: tuple[float, float],
    *,
    origin_src: tuple[float, float],
    origin_dst: tuple[float, float],
    normal: tuple[float, float],
) -> tuple[float, float]:
    """origin_src を通る法線 normal 軸に対して反転し、origin_dst 基準へ写像する."""
    rx = pt[0] - origin_src[0]
    ry = pt[1] - origin_src[1]
    d = rx * normal[0] + ry * normal[1]
    return (
        origin_dst[0] + (rx - 2.0 * d * normal[0]),
        origin_dst[1] + (ry - 2.0 * d * normal[1]),
    )


def _reflect_vec(
    vec: Optional[tuple[float, float]],
    *,
    normal: tuple[float, float],
) -> Optional[tuple[float, float]]:
    """ハンドルベクトルを法線 normal 軸に対して鏡像反転する."""
    if vec is None:
        return None
    d = vec[0] * normal[0] + vec[1] * normal[1]
    return (vec[0] - 2.0 * d * normal[0], vec[1] - 2.0 * d * normal[1])


def _compute_piece_local_bbox_center(piece: Piece) -> tuple[float, float]:
    """ピース外周のローカルバウンディングボックス中心 (cx, cy) を返す."""
    outer = piece.get_outer_path()
    if not outer or not outer.nodes:
        return (0.0, 0.0)
    pts = outer.sample_outline_points(steps_per_segment=16)
    if not pts:
        return (0.0, 0.0)
    min_pt, max_pt = compute_bounding_box(pts)
    return (0.5 * (min_pt[0] + max_pt[0]), 0.5 * (min_pt[1] + max_pt[1]))


def find_link_for_piece(doc: Document, piece_id: str) -> Optional[PieceLink]:
    """指定ピースが所属する PieceLink を返す."""
    links = getattr(doc, "symmetry_links", None)
    if not links:
        return None
    for link in links.values():
        if link.involves(piece_id):
            return link
    return None


def find_link_between_pieces(
    doc: Document,
    *,
    piece_a_id: str,
    piece_b_id: str,
) -> Optional[PieceLink]:
    """2つのピースを結ぶ PieceLink があれば返す."""
    links = getattr(doc, "symmetry_links", None)
    if not links:
        return None
    for link in links.values():
        if {link.piece_a_id, link.piece_b_id} == {piece_a_id, piece_b_id}:
            return link
    return None


def resolve_selection_symmetry_ui_state(
    doc: Document,
    piece_ids: Sequence[str],
) -> tuple[str, Optional[PieceLink]]:
    """選択ピースID列に対する対称UI状態 ("LINKED" / "CAN_DUP" / "CAN_LINK" / "NONE") と対象リンクを返す."""
    valid_pids = [pid for pid in piece_ids if pid in doc.pieces]
    if len(valid_pids) == 1:
        lk = find_link_for_piece(doc, valid_pids[0])
        if lk is not None:
            return ("LINKED", lk)
        return ("CAN_DUP", None)
    if len(valid_pids) == 2:
        lk_pair = find_link_between_pieces(
            doc,
            piece_a_id=valid_pids[0],
            piece_b_id=valid_pids[1],
        )
        if lk_pair is not None:
            return ("LINKED", lk_pair)
        if (
            find_link_for_piece(doc, valid_pids[0]) is None
            and find_link_for_piece(doc, valid_pids[1]) is None
        ):
            return ("CAN_LINK", None)
        return ("NONE", None)
    return ("NONE", None)


def _build_local_self_contained_maps(
    doc: Document,
    *,
    source_piece_id: str,
    target_piece_id: str,
    mode: SymmetryMode,
    path_map: dict[str, str],
    node_map: dict[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """ピース内自己完結 Seam / ElasticBand を複製しつつマップを返す."""
    from .document import EdgeRange, ElasticBand, Seam, Waypoint

    src_piece = doc.pieces[source_piece_id]
    seam_map: dict[str, str] = {}
    band_map: dict[str, str] = {}

    def map_er(er: EdgeRange) -> EdgeRange:
        orig_p = src_piece.paths.get(er.path_id)
        new_path_id = path_map.get(er.path_id, er.path_id)
        if orig_p and orig_p.closed:
            return EdgeRange(
                piece_id=target_piece_id,
                path_id=new_path_id,
                start_node_id=node_map.get(er.end_node_id, er.end_node_id),
                end_node_id=node_map.get(er.start_node_id, er.start_node_id),
                t0=1.0 - float(er.t1),
                t1=1.0 - float(er.t0),
            )
        return EdgeRange(
            piece_id=target_piece_id,
            path_id=new_path_id,
            start_node_id=node_map.get(er.start_node_id, er.start_node_id),
            end_node_id=node_map.get(er.end_node_id, er.end_node_id),
            t0=float(er.t0),
            t1=float(er.t1),
        )

    for seam in list(doc.seams.values()):
        if all(er.piece_id == source_piece_id for er in seam.iter_unique_edge_ranges()):
            new_sid = new_id()
            new_chain_a = [map_er(er) for er in seam.chain_a] if seam.chain_a else []
            new_chain_b = [map_er(er) for er in seam.chain_b] if seam.chain_b else []
            orig_pa = src_piece.paths.get(seam.a.path_id)
            orig_pb = src_piece.paths.get(seam.b.path_id)
            a_flipped = bool(orig_pa and orig_pa.closed)
            b_flipped = bool(orig_pb and orig_pb.closed)
            if len(new_chain_a) > 1 and a_flipped:
                new_chain_a.reverse()
            if len(new_chain_b) > 1 and b_flipped:
                new_chain_b.reverse()
            new_a = new_chain_a[0] if new_chain_a else map_er(seam.a)
            new_b = new_chain_b[0] if new_chain_b else map_er(seam.b)
            mirror_reverse = bool(seam.reverse) ^ (a_flipped != b_flipped)
            doc.seams[new_sid] = Seam(
                id=new_sid,
                a=new_a,
                b=new_b,
                chain_a=new_chain_a,
                chain_b=new_chain_b,
                reverse=mirror_reverse,
                mode=seam.mode,
                shrink=seam.shrink,
                routing=seam.routing,
                waypoints=[
                    Waypoint(
                        id=new_id(),
                        position_3d=_transform_waypoint_pos(wp.position_3d, mode=mode),
                    )
                    for wp in seam.waypoints
                ],
            )
            seam_map[seam.id] = new_sid

    for eb in list(doc.elastic_bands.values()):
        if eb.edge_ranges and all(er.piece_id == source_piece_id for er in eb.edge_ranges):
            new_bid = new_id()
            doc.elastic_bands[new_bid] = ElasticBand(
                id=new_bid,
                name=doc._unique_elastic_band_name(eb.name),
                edge_ranges=[map_er(er) for er in eb.edge_ranges],
                scale=eb.scale,
                stiffness_multiplier=eb.stiffness_multiplier,
                shrink_rate=eb.shrink_rate,
                wait_sewing_closure=eb.wait_sewing_closure,
                enabled=eb.enabled,
                color=tuple(eb.color),
            )
            band_map[eb.id] = new_bid

    return seam_map, band_map


def create_linked_mirror_piece(
    doc: Document,
    piece_id: str,
    *,
    mode: SymmetryMode = SymmetryMode.MIRROR_LR,
    offset: Optional[tuple[float, float]] = None,
) -> Optional[tuple[Piece, PieceLink]]:
    """既存ピースから対称リンク付きの相方ピースを生成して登録する."""
    from .document import Anchor, Node, Notch, Path, Piece
    from .geometry import Affine2D
    from .placement import flip_bone_name_left_right

    orig = doc.pieces.get(piece_id)
    if not orig or find_link_for_piece(doc, piece_id) is not None:
        return None
    outer = orig.get_outer_path()
    if not outer:
        return None

    cx, _ = _compute_piece_local_bbox_center(orig)
    origin_a = (cx, 0.0)
    origin_b = (cx, 0.0)
    normal = (1.0, 0.0)

    if offset is None:
        sample_pts = outer.sample_outline_points(steps_per_segment=16)
        w_pts = [orig.transform.apply(p) for p in sample_pts]
        min_pt, max_pt = compute_bounding_box(w_pts)
        w = max_pt[0] - min_pt[0]
        h = max_pt[1] - min_pt[1]
        if mode == SymmetryMode.MIRROR_LR:
            dx = max(0.05, w + 0.05)
            dy = 0.0
        else:
            dx = 0.0
            dy = -max(0.05, h + 0.05)
    else:
        dx, dy = float(offset[0]), float(offset[1])

    new_pid = new_id()
    if mode == SymmetryMode.MIRROR_LR:
        new_name = doc._symmetric_name(orig.name)
    else:
        new_name = doc._opposite_fb_name(orig.name)

    path_map: dict[str, str] = {}
    node_map: dict[str, str] = {}
    notch_map: dict[str, str] = {}
    new_paths: dict[str, Path] = {}

    for p in orig.paths.values():
        new_path_id = new_id()
        path_map[p.id] = new_path_id
        new_nodes: list[Node] = []
        if p.closed:
            n_len = len(p.nodes)
            next_id_map = {p.nodes[i].id: p.nodes[(i + 1) % n_len].id for i in range(n_len)}
            for orig_n in reversed(p.nodes):
                nid = new_id()
                node_map[orig_n.id] = nid
                new_nodes.append(Node(
                    id=nid,
                    position=_reflect_point_between(
                        orig_n.position,
                        origin_src=origin_a,
                        origin_dst=origin_b,
                        normal=normal,
                    ),
                    kind=orig_n.kind,
                    in_handle=_reflect_vec(orig_n.out_handle, normal=normal),
                    out_handle=_reflect_vec(orig_n.in_handle, normal=normal),
                ))
            new_paths[new_path_id] = Path(id=new_path_id, role=p.role, nodes=new_nodes, closed=True)
            for notch in list(doc.notches.values()):
                if notch.piece_id == piece_id and notch.path_id == p.id:
                    mapped_start = node_map.get(next_id_map.get(notch.segment_start_id, ""))
                    if mapped_start:
                        new_nid = new_id()
                        doc.notches[new_nid] = Notch(
                            id=new_nid,
                            piece_id=new_pid,
                            path_id=new_path_id,
                            segment_start_id=mapped_start,
                            t=max(0.001, min(0.999, 1.0 - float(notch.t))),
                            kind=notch.kind,
                            depth=notch.depth,
                            width=notch.width,
                        )
                        notch_map[notch.id] = new_nid
        else:
            for orig_n in p.nodes:
                nid = new_id()
                node_map[orig_n.id] = nid
                new_nodes.append(Node(
                    id=nid,
                    position=_reflect_point_between(
                        orig_n.position,
                        origin_src=origin_a,
                        origin_dst=origin_b,
                        normal=normal,
                    ),
                    kind=orig_n.kind,
                    in_handle=_reflect_vec(orig_n.in_handle, normal=normal),
                    out_handle=_reflect_vec(orig_n.out_handle, normal=normal),
                ))
            new_paths[new_path_id] = Path(id=new_path_id, role=p.role, nodes=new_nodes, closed=False)
            for notch in list(doc.notches.values()):
                if notch.piece_id == piece_id and notch.path_id == p.id:
                    mapped_start = node_map.get(notch.segment_start_id)
                    if mapped_start:
                        new_nid = new_id()
                        doc.notches[new_nid] = Notch(
                            id=new_nid,
                            piece_id=new_pid,
                            path_id=new_path_id,
                            segment_start_id=mapped_start,
                            t=float(notch.t),
                            kind=notch.kind,
                            depth=notch.depth,
                            width=notch.width,
                        )
                        notch_map[notch.id] = new_nid

    for a in list(doc.anchors.values()):
        if a.piece_id == piece_id:
            new_aid = new_id()
            t_bone = (
                flip_bone_name_left_right(a.target_bone)
                if (mode == SymmetryMode.MIRROR_LR and a.target_bone)
                else a.target_bone
            )
            doc.anchors[new_aid] = Anchor(
                id=new_aid,
                piece_id=new_pid,
                position=_reflect_point_between(
                    a.position,
                    origin_src=origin_a,
                    origin_dst=origin_b,
                    normal=normal,
                ),
                kind=a.kind,
                target_object=a.target_object,
                target_bone=t_bone,
                weight=a.weight,
            )

    new_transform = Affine2D(
        tx=orig.transform.tx + dx,
        ty=orig.transform.ty + dy,
        rotation_rad=orig.transform.rotation_rad,
        sx=orig.transform.sx,
        sy=orig.transform.sy,
    )
    new_piece = Piece(
        id=new_pid,
        name=new_name,
        paths=new_paths,
        outer_path_id=path_map.get(orig.outer_path_id, ""),
        transform=new_transform,
        target_edge_length=orig.target_edge_length,
        layer_id=orig.layer_id,
    )
    doc.pieces[new_pid] = new_piece

    if piece_id in doc.placements:
        doc.placements[new_pid] = doc.placements[piece_id].copy_for_piece(
            new_pid,
            mirror_horizontal=(mode == SymmetryMode.MIRROR_LR),
            mirror_front_back=(mode == SymmetryMode.OPPOSITE_FB),
        )

    seam_map, band_map = _build_local_self_contained_maps(
        doc,
        source_piece_id=piece_id,
        target_piece_id=new_pid,
        mode=mode,
        path_map=path_map,
        node_map=node_map,
    )

    link = PieceLink(
        id=new_id(),
        piece_a_id=piece_id,
        piece_b_id=new_pid,
        mode=mode,
        sync_shape=True,
        sync_placement=True,
        sync_seams=True,
        mirror_origin_a=origin_a,
        mirror_origin_b=origin_b,
        mirror_normal=normal,
        path_map=path_map,
        node_map=node_map,
        notch_map=notch_map,
        seam_map=seam_map,
        band_map=band_map,
    )
    doc.symmetry_links[link.id] = link

    # 元ピースが他のリンク済みピースとの間に既に持っていた縫合があれば対称補完
    for sid in list(doc.seams.keys()):
        if sid not in seam_map:
            seam_obj = doc.seams.get(sid)
            if seam_obj and any(er.piece_id == piece_id for er in seam_obj.iter_unique_edge_ranges()):
                sync_seam_created(doc, sid)

    return (new_piece, link)


def register_link_from_mirror_duplicate(
    doc: Document,
    *,
    source_piece_id: str,
    target_piece_id: str,
    mode: SymmetryMode = SymmetryMode.MIRROR_LR,
    mirror_origin_a: tuple[float, float],
    mirror_origin_b: tuple[float, float],
    mirror_normal: tuple[float, float],
    path_map: dict[str, str],
    node_map: dict[str, str],
    notch_map: dict[str, str],
    seam_map: dict[str, str],
    band_map: dict[str, str],
) -> Optional[PieceLink]:
    """mirror_duplicate_across_edge で作成された2ピース間に PieceLink を登録する."""
    if (
        source_piece_id not in doc.pieces
        or target_piece_id not in doc.pieces
        or find_link_for_piece(doc, source_piece_id) is not None
        or find_link_for_piece(doc, target_piece_id) is not None
    ):
        return None
    link = PieceLink(
        id=new_id(),
        piece_a_id=source_piece_id,
        piece_b_id=target_piece_id,
        mode=mode,
        sync_shape=True,
        sync_placement=True,
        sync_seams=True,
        mirror_origin_a=mirror_origin_a,
        mirror_origin_b=mirror_origin_b,
        mirror_normal=mirror_normal,
        path_map=dict(path_map),
        node_map=dict(node_map),
        notch_map=dict(notch_map),
        seam_map=dict(seam_map),
        band_map=dict(band_map),
    )
    doc.symmetry_links[link.id] = link
    return link


def _try_build_existing_topology_maps(
    piece_a: Piece,
    piece_b: Piece,
    *,
    origin_a: tuple[float, float],
    origin_b: tuple[float, float],
    normal: tuple[float, float],
) -> Optional[tuple[dict[str, str], dict[str, str]]]:
    """既存2ピースのトポロジが一致する場合に path_map / node_map を構築する（不一致なら None）."""
    outer_a = piece_a.get_outer_path()
    outer_b = piece_b.get_outer_path()
    if not outer_a or not outer_b or outer_a.closed != outer_b.closed:
        return None
    n_outer = len(outer_a.nodes)
    if n_outer == 0 or len(outer_b.nodes) != n_outer:
        return None

    other_a = [p for p in piece_a.paths.values() if p.id != outer_a.id]
    other_b = [p for p in piece_b.paths.values() if p.id != outer_b.id]
    if len(other_a) != len(other_b):
        return None

    # 外周パス: 閉パスは反転順＋全巡回シフトの中から鏡像距離最小の対応を探索
    reflected_a = [
        _reflect_point_between(nd.position, origin_src=origin_a, origin_dst=origin_b, normal=normal)
        for nd in outer_a.nodes
    ]
    path_map: dict[str, str] = {outer_a.id: outer_b.id}
    node_map: dict[str, str] = {}

    if outer_a.closed:
        rev_b_nodes = list(reversed(outer_b.nodes))
        best_shift = 0
        best_err = float("inf")
        for shift in range(n_outer):
            err = 0.0
            for idx in range(n_outer):
                pb = rev_b_nodes[(idx + shift) % n_outer].position
                pa = reflected_a[idx]
                err += math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            if err < best_err:
                best_err = err
                best_shift = shift
        for idx in range(n_outer):
            node_map[outer_a.nodes[idx].id] = rev_b_nodes[(idx + best_shift) % n_outer].id
    else:
        for idx in range(n_outer):
            node_map[outer_a.nodes[idx].id] = outer_b.nodes[idx].id

    # 非外周パス: (role, closed, len(nodes)) 一致ペアを鏡像重心距離順に対応付け
    used_b: set[str] = set()
    for pa in other_a:
        pa_cx = sum(nd.position[0] for nd in pa.nodes) / max(1, len(pa.nodes))
        pa_cy = sum(nd.position[1] for nd in pa.nodes) / max(1, len(pa.nodes))
        pa_ref = _reflect_point_between(
            (pa_cx, pa_cy),
            origin_src=origin_a,
            origin_dst=origin_b,
            normal=normal,
        )
        candidates = [
            pb for pb in other_b
            if pb.id not in used_b
            and pb.role == pa.role
            and pb.closed == pa.closed
            and len(pb.nodes) == len(pa.nodes)
        ]
        if not candidates:
            return None
        best_pb = min(
            candidates,
            key=lambda pb: math.hypot(
                pa_ref[0] - sum(nd.position[0] for nd in pb.nodes) / max(1, len(pb.nodes)),
                pa_ref[1] - sum(nd.position[1] for nd in pb.nodes) / max(1, len(pb.nodes)),
            ),
        )
        used_b.add(best_pb.id)
        path_map[pa.id] = best_pb.id
        if pa.closed and len(pa.nodes) > 0:
            n_sub = len(pa.nodes)
            rev_sub = list(reversed(best_pb.nodes))
            ref_sub = [
                _reflect_point_between(nd.position, origin_src=origin_a, origin_dst=origin_b, normal=normal)
                for nd in pa.nodes
            ]
            best_s = min(
                range(n_sub),
                key=lambda s: sum(
                    math.hypot(ref_sub[i][0] - rev_sub[(i + s) % n_sub].position[0],
                               ref_sub[i][1] - rev_sub[(i + s) % n_sub].position[1])
                    for i in range(n_sub)
                ),
            )
            for i in range(n_sub):
                node_map[pa.nodes[i].id] = rev_sub[(i + best_s) % n_sub].id
        else:
            for i, nd in enumerate(pa.nodes):
                node_map[nd.id] = best_pb.nodes[i].id

    return path_map, node_map


def link_existing_pieces(
    doc: Document,
    *,
    piece_a_id: str,
    piece_b_id: str,
    mode: SymmetryMode = SymmetryMode.MIRROR_LR,
) -> Optional[PieceLink]:
    """既存の2ピースを対称リンクで結ぶ（形状一致時は全同期、不一致時は配置のみ同期）."""
    if piece_a_id == piece_b_id:
        return None
    piece_a = doc.pieces.get(piece_a_id)
    piece_b = doc.pieces.get(piece_b_id)
    if not piece_a or not piece_b:
        return None
    if find_link_for_piece(doc, piece_a_id) is not None or find_link_for_piece(doc, piece_b_id) is not None:
        return None

    cx_a, _ = _compute_piece_local_bbox_center(piece_a)
    cx_b, _ = _compute_piece_local_bbox_center(piece_b)
    origin_a = (cx_a, 0.0)
    origin_b = (cx_b, 0.0)
    normal = (1.0, 0.0)

    topo = _try_build_existing_topology_maps(
        piece_a,
        piece_b,
        origin_a=origin_a,
        origin_b=origin_b,
        normal=normal,
    )
    if topo is not None:
        path_map, node_map = topo
        sync_shape = True
        sync_seams = True
    else:
        path_map, node_map = {}, {}
        sync_shape = False
        sync_seams = False

    link = PieceLink(
        id=new_id(),
        piece_a_id=piece_a_id,
        piece_b_id=piece_b_id,
        mode=mode,
        sync_shape=sync_shape,
        sync_placement=True,
        sync_seams=sync_seams,
        mirror_origin_a=origin_a,
        mirror_origin_b=origin_b,
        mirror_normal=normal,
        path_map=path_map,
        node_map=node_map,
    )
    doc.symmetry_links[link.id] = link

    if sync_shape:
        sync_piece_from_source(
            doc,
            piece_a_id,
            sync_geometry=True,
            sync_placement=True,
            sync_props=True,
            sync_bands=True,
        )
    elif piece_a_id in doc.placements:
        sync_piece_from_source(
            doc,
            piece_a_id,
            sync_geometry=False,
            sync_placement=True,
            sync_props=False,
            sync_bands=False,
        )

    return link


def _is_existing_link_topology_bijective(pa: Piece, pb: Piece, *, link: PieceLink) -> bool:
    """既存の path_map / node_map が両ピースの全パス・全ノードの全単射かつ順序一致かを検証する."""
    if not link.path_map or not link.node_map:
        return False
    if set(link.path_map.keys()) != set(pa.paths.keys()):
        return False
    if set(link.path_map.values()) != set(pb.paths.keys()):
        return False
    nodes_a = {nd.id for p in pa.paths.values() for nd in p.nodes}
    nodes_b = {nd.id for p in pb.paths.values() for nd in p.nodes}
    if set(link.node_map.keys()) != nodes_a or set(link.node_map.values()) != nodes_b:
        return False
    for pid_a, pid_b in link.path_map.items():
        p_a = pa.paths[pid_a]
        p_b = pb.paths[pid_b]
        if p_a.closed != p_b.closed or len(p_a.nodes) != len(p_b.nodes):
            return False
        if not p_a.nodes:
            continue
        ids_b = [nd.id for nd in p_b.nodes]
        if p_a.closed:
            mapped_rev = [link.node_map[nd.id] for nd in reversed(p_a.nodes)]
            try:
                shift = ids_b.index(mapped_rev[0])
            except ValueError:
                return False
            if (ids_b[shift:] + ids_b[:shift]) != mapped_rev:
                return False
        else:
            if [link.node_map[nd.id] for nd in p_a.nodes] != ids_b:
                return False
    return True


def try_enable_link_topology_sync(doc: Document, link: PieceLink) -> bool:
    """リンクの path_map / node_map が有効またはトポロジ一致で再構築可能な場合のみ True を返す."""
    pa = doc.pieces.get(link.piece_a_id)
    pb = doc.pieces.get(link.piece_b_id)
    if pa is None or pb is None:
        return False
    if _is_existing_link_topology_bijective(pa, pb, link=link):
        return True

    topo = _try_build_existing_topology_maps(
        pa,
        pb,
        origin_a=link.mirror_origin_a,
        origin_b=link.mirror_origin_b,
        normal=link.mirror_normal,
    )
    if topo is None:
        return False
    link.path_map, link.node_map = topo
    return True


def unlink_piece(doc: Document, piece_id: str) -> bool:
    """指定ピースが所属する対称リンクを解除する."""
    link = find_link_for_piece(doc, piece_id)
    if link is None:
        return False
    doc.symmetry_links.pop(link.id, None)
    return True


def _find_subdivided_node_runs(
    old_paths_nodes: dict[str, tuple[bool, list[str]]],
    dst_piece: Piece,
) -> dict[tuple[str, str, str], tuple[list[str], list[float]]]:
    """旧ノード列の隣接 (u, v) が新ノード列で複数ノードに分割された区間と累積弧長比を抽出する."""
    splits: dict[tuple[str, str, str], tuple[list[str], list[float]]] = {}
    for path_id, (was_closed, old_ids) in old_paths_nodes.items():
        new_path = dst_piece.paths.get(path_id)
        if not new_path or len(old_ids) < 2 or len(new_path.nodes) <= len(old_ids):
            continue
        new_ids = [nd.id for nd in new_path.nodes]
        new_pos_by_id = {nid: idx for idx, nid in enumerate(new_ids)}
        n_old = len(old_ids)
        n_new = len(new_ids)
        num_old_segs = n_old if was_closed else n_old - 1
        old_set = set(old_ids)
        for i in range(num_old_segs):
            u = old_ids[i]
            v = old_ids[(i + 1) % n_old]
            idx_u = new_pos_by_id.get(u)
            idx_v = new_pos_by_id.get(v)
            if idx_u is None or idx_v is None:
                continue
            if not was_closed and idx_u >= idx_v:
                continue
            run: list[str] = []
            seg_indices: list[int] = []
            cur = idx_u
            steps = 0
            while steps < n_new:
                run.append(new_ids[cur])
                if cur == idx_v:
                    break
                if not was_closed and cur >= n_new - 1:
                    break
                seg_indices.append(cur)
                cur = (cur + 1) % n_new if was_closed else cur + 1
                steps += 1
            if len(run) >= 3 and run[-1] == v and all(mid_id not in old_set for mid_id in run[1:-1]):
                seg_lens = [
                    build_arc_table(*new_path.get_segment_controls(s_idx)).total_length
                    for s_idx in seg_indices
                ]
                tot = sum(seg_lens)
                cum_ratios = [0.0]
                if tot > 1e-9:
                    acc = 0.0
                    for sl in seg_lens[:-1]:
                        acc += sl
                        cum_ratios.append(acc / tot)
                else:
                    k_sub = len(seg_indices)
                    for j_sub in range(1, k_sub):
                        cum_ratios.append(j_sub / k_sub)
                cum_ratios.append(1.0)
                splits[(path_id, u, v)] = (run, cum_ratios)
    return splits


def _expand_split_edge_ranges(
    ranges: list[EdgeRange],
    *,
    piece_id: str,
    splits: dict[tuple[str, str, str], tuple[list[str], list[float]]],
) -> tuple[list[EdgeRange], bool]:
    """分割された旧セグメントを指す EdgeRange を弧長比率を保って新セグメント列へ展開する."""
    from .document import EdgeRange

    if not splits:
        return ranges, False
    out: list[EdgeRange] = []
    changed = False
    for er in ranges:
        if er.piece_id != piece_id:
            out.append(er)
            continue
        fwd_key = (er.path_id, er.start_node_id, er.end_node_id)
        rev_key = (er.path_id, er.end_node_id, er.start_node_id)
        if fwd_key in splits:
            run, cum = splits[fwd_key]
            is_fwd_seg = True
            t0_fwd = max(0.0, min(1.0, float(er.t0)))
            t1_fwd = max(0.0, min(1.0, float(er.t1)))
        elif rev_key in splits:
            run, cum = splits[rev_key]
            is_fwd_seg = False
            t0_fwd = 1.0 - max(0.0, min(1.0, float(er.t0)))
            t1_fwd = 1.0 - max(0.0, min(1.0, float(er.t1)))
        else:
            out.append(er)
            continue

        changed = True
        k = len(run) - 1
        min_t = min(t0_fwd, t1_fwd)
        max_t = max(t0_fwd, t1_fwd)
        is_rev_dir = t1_fwd < t0_fwd
        sub_items: list[EdgeRange] = []
        for j in range(k):
            r_a = cum[j]
            r_b = cum[j + 1]
            span = max(1e-9, r_b - r_a)
            ov_a = max(min_t, r_a)
            ov_b = min(max_t, r_b)
            if ov_b - ov_a <= 1e-5:
                continue
            loc_a = max(0.0, min(1.0, (ov_a - r_a) / span))
            loc_b = max(0.0, min(1.0, (ov_b - r_a) / span))
            if is_fwd_seg:
                s_nid, e_nid = run[j], run[j + 1]
                st0, st1 = (loc_b, loc_a) if is_rev_dir else (loc_a, loc_b)
            else:
                s_nid, e_nid = run[j + 1], run[j]
                st0, st1 = (1.0 - loc_b, 1.0 - loc_a) if is_rev_dir else (1.0 - loc_a, 1.0 - loc_b)
            sub_items.append(EdgeRange(
                piece_id=piece_id,
                path_id=er.path_id,
                start_node_id=s_nid,
                end_node_id=e_nid,
                t0=st0,
                t1=st1,
            ))
        if is_rev_dir:
            sub_items.reverse()
        if sub_items:
            out.extend(sub_items)
        else:
            out.append(er)
    return out, changed


def _sync_paths_and_notches(
    doc: Document,
    link: PieceLink,
    *,
    source_piece_id: str,
    target_piece_id: str,
) -> tuple[dict[tuple[str, str, str], tuple[list[str], list[float]]], set[str]]:
    """ソースピースのパス・ノード・ノッチを相手ピースへ UUID 保持で鏡像同期する."""
    from .document import Node, Notch, Path

    src_piece = doc.pieces[source_piece_id]
    dst_piece = doc.pieces[target_piece_id]
    origin_src, origin_dst = link.get_axis_origins_from(source_piece_id)
    normal = link.mirror_normal

    old_dst_nodes_by_path: dict[str, tuple[bool, list[str]]] = {
        pid: (p.closed, [nd.id for nd in p.nodes])
        for pid, p in dst_piece.paths.items()
    }
    old_dst_all_node_ids: set[str] = {
        nd.id for p in dst_piece.paths.values() for nd in p.nodes
    }

    maps = link.get_maps_from(source_piece_id)
    src_to_dst_path = maps["path"]
    src_to_dst_node = maps["node"]
    src_to_dst_notch = maps["notch"]

    new_path_map: dict[str, str] = {}
    new_node_map: dict[str, str] = {}
    new_dst_paths: dict[str, Path] = {}

    for src_path_id, src_path in src_piece.paths.items():
        dst_path_id = src_to_dst_path.get(src_path_id)
        if not dst_path_id:
            dst_path_id = new_id()
        new_path_map[src_path_id] = dst_path_id

        dst_nodes: list[Node] = []
        iter_nodes = reversed(src_path.nodes) if src_path.closed else src_path.nodes
        for src_n in iter_nodes:
            dst_nid = src_to_dst_node.get(src_n.id)
            if not dst_nid:
                dst_nid = new_id()
            new_node_map[src_n.id] = dst_nid
            if src_path.closed:
                in_h = _reflect_vec(src_n.out_handle, normal=normal)
                out_h = _reflect_vec(src_n.in_handle, normal=normal)
            else:
                in_h = _reflect_vec(src_n.in_handle, normal=normal)
                out_h = _reflect_vec(src_n.out_handle, normal=normal)
            dst_nodes.append(Node(
                id=dst_nid,
                position=_reflect_point_between(
                    src_n.position,
                    origin_src=origin_src,
                    origin_dst=origin_dst,
                    normal=normal,
                ),
                kind=src_n.kind,
                in_handle=in_h,
                out_handle=out_h,
            ))

        new_dst_paths[dst_path_id] = Path(
            id=dst_path_id,
            role=src_path.role,
            nodes=dst_nodes,
            closed=src_path.closed,
        )

    dst_piece.paths = new_dst_paths
    dst_piece.outer_path_id = new_path_map.get(src_piece.outer_path_id, "")

    new_dst_all_node_ids = {nd.id for p in dst_piece.paths.values() for nd in p.nodes}
    removed_dst_node_ids = old_dst_all_node_ids - new_dst_all_node_ids
    splits = _find_subdivided_node_runs(old_dst_nodes_by_path, dst_piece)

    # ノッチ同期
    new_notch_map: dict[str, str] = {}
    valid_dst_notches: set[str] = set()
    for src_notch in list(doc.notches.values()):
        if src_notch.piece_id != source_piece_id:
            continue
        src_path = src_piece.paths.get(src_notch.path_id)
        dst_path_id = new_path_map.get(src_notch.path_id)
        if not src_path or not dst_path_id:
            continue
        n_len = len(src_path.nodes)
        if n_len < 2:
            continue
        src_seg_idx = next(
            (i for i, nd in enumerate(src_path.nodes) if nd.id == src_notch.segment_start_id),
            None,
        )
        if src_seg_idx is None:
            continue

        if src_path.closed:
            next_src_id = src_path.nodes[(src_seg_idx + 1) % n_len].id
            dst_start_id = new_node_map.get(next_src_id)
            dst_t = max(0.001, min(0.999, 1.0 - float(src_notch.t)))
        else:
            dst_start_id = new_node_map.get(src_notch.segment_start_id)
            dst_t = float(src_notch.t)
        if not dst_start_id:
            continue

        dst_notch_id = src_to_dst_notch.get(src_notch.id)
        if not dst_notch_id:
            dst_notch_id = new_id()
        new_notch_map[src_notch.id] = dst_notch_id
        valid_dst_notches.add(dst_notch_id)
        doc.notches[dst_notch_id] = Notch(
            id=dst_notch_id,
            piece_id=target_piece_id,
            path_id=dst_path_id,
            segment_start_id=dst_start_id,
            t=dst_t,
            kind=src_notch.kind,
            depth=src_notch.depth,
            width=src_notch.width,
        )

    for nid in [
        k for k, n in doc.notches.items()
        if n.piece_id == target_piece_id and k not in valid_dst_notches
    ]:
        del doc.notches[nid]

    link.update_maps_from(
        source_piece_id,
        path_map=new_path_map,
        node_map=new_node_map,
        notch_map=new_notch_map,
    )
    return splits, removed_dst_node_ids


def _repair_unsynced_target_bands_after_topology_change(
    doc: Document,
    *,
    target_piece_id: str,
    splits: dict[tuple[str, str, str], tuple[list[str], list[float]]],
    removed_dst_node_ids: set[str],
    exclude_band_ids: set[str],
) -> None:
    """相手側参照を含む未同期 ElasticBand に対して辺分割・ノード削除を反映する."""
    if not splits and not removed_dst_node_ids:
        return
    for bid, eb in list(doc.elastic_bands.items()):
        if bid in exclude_band_ids:
            continue
        if not any(er.piece_id == target_piece_id for er in eb.edge_ranges):
            continue
        new_ranges, changed = _expand_split_edge_ranges(
            eb.edge_ranges,
            piece_id=target_piece_id,
            splits=splits,
        )
        if removed_dst_node_ids:
            filtered = [
                er for er in new_ranges
                if not (
                    er.piece_id == target_piece_id
                    and (er.start_node_id in removed_dst_node_ids or er.end_node_id in removed_dst_node_ids)
                )
            ]
            if len(filtered) != len(new_ranges):
                new_ranges = filtered
                changed = True
        if changed:
            if new_ranges:
                eb.edge_ranges = new_ranges
            else:
                del doc.elastic_bands[bid]


def _sync_piece_local_elastic_bands(
    doc: Document,
    link: PieceLink,
    *,
    source_piece_id: str,
    target_piece_id: str,
) -> set[str]:
    """ソースピース内自己完結 ElasticBand を相方へ同期し、同期済み相方バンドID集合を返す."""
    from .document import EdgeRange, ElasticBand

    src_piece = doc.pieces[source_piece_id]
    maps = link.get_maps_from(source_piece_id)
    path_map = maps["path"]
    node_map = maps["node"]
    band_map = dict(maps["band"])

    def map_local_er(er: EdgeRange) -> Optional[EdgeRange]:
        orig_p = src_piece.paths.get(er.path_id)
        dst_path_id = path_map.get(er.path_id)
        if not orig_p or not dst_path_id:
            return None
        if orig_p.closed:
            s_id = node_map.get(er.end_node_id)
            e_id = node_map.get(er.start_node_id)
            if not s_id or not e_id:
                return None
            return EdgeRange(
                piece_id=target_piece_id,
                path_id=dst_path_id,
                start_node_id=s_id,
                end_node_id=e_id,
                t0=1.0 - float(er.t1),
                t1=1.0 - float(er.t0),
            )
        s_id = node_map.get(er.start_node_id)
        e_id = node_map.get(er.end_node_id)
        if not s_id or not e_id:
            return None
        return EdgeRange(
            piece_id=target_piece_id,
            path_id=dst_path_id,
            start_node_id=s_id,
            end_node_id=e_id,
            t0=float(er.t0),
            t1=float(er.t1),
        )

    new_band_map: dict[str, str] = {}
    synced_dst_bands: set[str] = set()
    for eb in list(doc.elastic_bands.values()):
        if not eb.edge_ranges or not all(er.piece_id == source_piece_id for er in eb.edge_ranges):
            continue
        mapped_ranges = [m for er in eb.edge_ranges if (m := map_local_er(er)) is not None]
        if not mapped_ranges:
            continue
        dst_bid = band_map.get(eb.id)
        if not dst_bid or dst_bid not in doc.elastic_bands:
            dst_bid = new_id()
            dst_name = doc._unique_elastic_band_name(eb.name)
        else:
            dst_name = doc.elastic_bands[dst_bid].name
        new_band_map[eb.id] = dst_bid
        synced_dst_bands.add(dst_bid)
        doc.elastic_bands[dst_bid] = ElasticBand(
            id=dst_bid,
            name=dst_name,
            edge_ranges=mapped_ranges,
            scale=eb.scale,
            stiffness_multiplier=eb.stiffness_multiplier,
            shrink_rate=eb.shrink_rate,
            wait_sewing_closure=eb.wait_sewing_closure,
            enabled=eb.enabled,
            color=tuple(eb.color),
        )

    # ソースから削除された自己完結 ElasticBand を相方からも削除
    for src_bid, dst_bid in band_map.items():
        if src_bid not in new_band_map and dst_bid in doc.elastic_bands:
            del doc.elastic_bands[dst_bid]

    link.update_maps_from(source_piece_id, band_map=new_band_map)
    return synced_dst_bands


def map_edge_range_across_links(
    doc: Document,
    er: EdgeRange,
) -> tuple[Optional[EdgeRange], bool]:
    """EdgeRange をそのピースが所属するリンクの相手側ピースへ写像する.

    戻り値: (写像後の EdgeRange, パス反転したか flipped)
    """
    from .document import EdgeRange

    link = find_link_for_piece(doc, er.piece_id)
    if link is None or not link.sync_seams:
        return (None, False)
    dst_pid = link.other_piece_id(er.piece_id)
    if dst_pid is None or dst_pid not in doc.pieces:
        return (None, False)
    src_piece = doc.pieces.get(er.piece_id)
    if src_piece is None:
        return (None, False)
    src_path = src_piece.paths.get(er.path_id)
    if src_path is None:
        return (None, False)

    maps = link.get_maps_from(er.piece_id)
    dst_path_id = maps["path"].get(er.path_id)
    dst_start_id = maps["node"].get(er.start_node_id)
    dst_end_id = maps["node"].get(er.end_node_id)
    if not dst_path_id or not dst_start_id or not dst_end_id:
        return (None, False)

    if src_path.closed:
        return (
            EdgeRange(
                piece_id=dst_pid,
                path_id=dst_path_id,
                start_node_id=dst_end_id,
                end_node_id=dst_start_id,
                t0=1.0 - float(er.t1),
                t1=1.0 - float(er.t0),
            ),
            True,
        )
    return (
        EdgeRange(
            piece_id=dst_pid,
            path_id=dst_path_id,
            start_node_id=dst_start_id,
            end_node_id=dst_end_id,
            t0=float(er.t0),
            t1=float(er.t1),
        ),
        False,
    )


def _transform_waypoint_pos(
    pos_3d: tuple[float, float, float],
    *,
    mode: SymmetryMode,
) -> tuple[float, float, float]:
    """対称モードに応じて 3D ウェイポイント座標を変換する."""
    x, y, z = float(pos_3d[0]), float(pos_3d[1]), float(pos_3d[2])
    if mode == SymmetryMode.MIRROR_LR:
        return (-x, y, z)
    return (x, -y, z)


def _map_seam_chains_across_links(
    doc: Document,
    seam: Seam,
) -> Optional[tuple[list[EdgeRange], list[EdgeRange], bool, SymmetryMode]]:
    """Seam の A/B 両側チェーンをリンク相手側へ写像する.

    中心シーム（A側写像 == B側 かつ B側写像 == A側）や写像不可時は None を返す。
    """
    chain_a = seam.effective_a()
    chain_b = seam.effective_b()
    if not chain_a or not chain_b:
        return None

    mapped_a: list[EdgeRange] = []
    flips_a: list[bool] = []
    for er in chain_a:
        m_er, flipped = map_edge_range_across_links(doc, er)
        if m_er is None:
            return None
        mapped_a.append(m_er)
        flips_a.append(flipped)

    mapped_b: list[EdgeRange] = []
    flips_b: list[bool] = []
    for er in chain_b:
        m_er, flipped = map_edge_range_across_links(doc, er)
        if m_er is None:
            return None
        mapped_b.append(m_er)
        flips_b.append(flipped)

    # 同一辺リスト同士の比較用正規化キー
    def _chain_signature(ers: list[EdgeRange]) -> set[tuple[str, str, frozenset[str], float, float]]:
        sig: set[tuple[str, str, frozenset[str], float, float]] = set()
        for item in ers:
            sig.add((
                item.piece_id,
                item.path_id,
                frozenset({item.start_node_id, item.end_node_id}),
                round(min(float(item.t0), float(item.t1)), 4),
                round(max(float(item.t0), float(item.t1)), 4),
            ))
        return sig

    if _chain_signature(mapped_a) == _chain_signature(chain_b) and _chain_signature(mapped_b) == _chain_signature(chain_a):
        return None

    a_flipped = bool(flips_a[0]) if len(set(flips_a)) == 1 else False
    b_flipped = bool(flips_b[0]) if len(set(flips_b)) == 1 else False

    if len(mapped_a) > 1 and a_flipped:
        mapped_a.reverse()
    if len(mapped_b) > 1 and b_flipped:
        mapped_b.reverse()

    mirror_reverse = bool(seam.reverse) ^ (a_flipped != b_flipped)
    first_link = find_link_for_piece(doc, chain_a[0].piece_id)
    wp_mode = first_link.mode if first_link is not None else SymmetryMode.MIRROR_LR
    return (mapped_a, mapped_b, mirror_reverse, wp_mode)


def _involved_seam_links(doc: Document, seam: Seam) -> list[PieceLink]:
    """Seam に関与するすべてのユニークな PieceLink を返す."""
    links: list[PieceLink] = []
    seen: set[str] = set()
    for er in seam.iter_unique_edge_ranges():
        lk = find_link_for_piece(doc, er.piece_id)
        if lk is not None and lk.id not in seen:
            seen.add(lk.id)
            links.append(lk)
    return links


def _find_partner_seam_id(doc: Document, seam_id: str) -> Optional[str]:
    """関与リンクの seam_map から相方シーム ID を検索する."""
    seam = doc.seams.get(seam_id)
    if seam is not None:
        for lk in _involved_seam_links(doc, seam):
            other = lk.resolve_other_id("seam", seam_id)
            if other:
                return other
    for lk in doc.symmetry_links.values():
        other = lk.resolve_other_id("seam", seam_id)
        if other:
            return other
    return None


def _sync_linked_seams_after_topology_change(
    doc: Document,
    link: PieceLink,
    *,
    source_piece_id: str,
    target_piece_id: str,
    splits: dict[tuple[str, str, str], tuple[list[str], list[float]]],
) -> set[str]:
    """sync_seams=True 時にソース関与 Seam の対称相方シームを更新・生成・掃除し、更新済み相方ID集合を返す."""
    for sid_a, sid_b in list(link.seam_map.items()):
        a_exists = sid_a in doc.seams
        b_exists = sid_b in doc.seams
        if not a_exists or not b_exists:
            involved_lks = [
                lk for lk in doc.symmetry_links.values()
                if lk.resolve_other_id("seam", sid_a) == sid_b
                or lk.resolve_other_id("seam", sid_b) == sid_a
            ]
            allow_delete = bool(involved_lks) and all(lk.sync_seams for lk in involved_lks)
            if allow_delete:
                if a_exists and not b_exists:
                    del doc.seams[sid_a]
                elif b_exists and not a_exists:
                    del doc.seams[sid_b]
            for lk in doc.symmetry_links.values():
                lk.remove_mapping_by_any_id("seam", sid_a)
                lk.remove_mapping_by_any_id("seam", sid_b)

    # ソースと相方の両方に跨るシームは、sync_seam_updated 前に相方側辺も分割展開しておく
    if splits:
        for seam in doc.seams.values():
            ers = seam.iter_unique_edge_ranges()
            has_src = any(er.piece_id == source_piece_id for er in ers)
            has_dst = any(er.piece_id == target_piece_id for er in ers)
            if not (has_src and has_dst):
                continue
            new_ca, ch_a = _expand_split_edge_ranges(
                seam.effective_a(),
                piece_id=target_piece_id,
                splits=splits,
            )
            new_cb, ch_b = _expand_split_edge_ranges(
                seam.effective_b(),
                piece_id=target_piece_id,
                splits=splits,
            )
            if ch_a:
                seam.chain_a = new_ca
            if ch_b:
                seam.chain_b = new_cb
            if ch_a or ch_b:
                seam.sync_primary_from_chains()

    synced_dst_seams: set[str] = set()
    processed_seams: set[str] = set()
    for sid, seam in list(doc.seams.items()):
        if sid in processed_seams:
            continue
        if not any(er.piece_id == source_piece_id for er in seam.iter_unique_edge_ranges()):
            continue
        partner_sid = _find_partner_seam_id(doc, sid)
        if partner_sid and partner_sid in doc.seams:
            if sync_seam_updated(doc, sid):
                synced_dst_seams.add(partner_sid)
                processed_seams.add(sid)
                processed_seams.add(partner_sid)
        elif partner_sid is None:
            created = sync_seam_created(doc, sid)
            if created:
                synced_dst_seams.add(created)
                processed_seams.add(sid)
                processed_seams.add(created)
    return synced_dst_seams


def _repair_unsynced_target_seams_after_topology_change(
    doc: Document,
    *,
    target_piece_id: str,
    splits: dict[tuple[str, str, str], tuple[list[str], list[float]]],
    removed_dst_node_ids: set[str],
    exclude_seam_ids: set[str],
) -> None:
    """相手側ピースを参照する未同期 Seam の辺分割追従および削除ノード掃除を行う."""
    if not splits and not removed_dst_node_ids:
        return
    for sid, seam in list(doc.seams.items()):
        if sid in exclude_seam_ids:
            continue
        if not any(er.piece_id == target_piece_id for er in seam.iter_unique_edge_ranges()):
            continue
        if removed_dst_node_ids and any(
            er.piece_id == target_piece_id
            and (er.start_node_id in removed_dst_node_ids or er.end_node_id in removed_dst_node_ids)
            for er in seam.iter_unique_edge_ranges()
        ):
            del doc.seams[sid]
            for lk in doc.symmetry_links.values():
                lk.remove_mapping_by_any_id("seam", sid)
            continue
        if splits:
            new_ca, ch_a = _expand_split_edge_ranges(
                seam.effective_a(),
                piece_id=target_piece_id,
                splits=splits,
            )
            new_cb, ch_b = _expand_split_edge_ranges(
                seam.effective_b(),
                piece_id=target_piece_id,
                splits=splits,
            )
            if ch_a:
                seam.chain_a = new_ca
            if ch_b:
                seam.chain_b = new_cb
            if ch_a or ch_b:
                seam.sync_primary_from_chains()


def sync_piece_from_source(
    doc: Document,
    source_piece_id: str,
    *,
    sync_geometry: bool = True,
    sync_placement: bool = True,
    sync_props: bool = True,
    sync_bands: bool = True,
) -> Optional[str]:
    """変更元ピースの状態を対称リンク先ピースへ反映し、相方 piece_id を返す."""
    link = find_link_for_piece(doc, source_piece_id)
    if link is None:
        return None
    target_piece_id = link.other_piece_id(source_piece_id)
    if target_piece_id is None or target_piece_id not in doc.pieces or source_piece_id not in doc.pieces:
        return None

    if sync_geometry and link.sync_shape:
        splits, removed_dst_node_ids = _sync_paths_and_notches(
            doc,
            link,
            source_piece_id=source_piece_id,
            target_piece_id=target_piece_id,
        )
        synced_dst_bands: set[str] = set()
        if sync_bands:
            synced_dst_bands = _sync_piece_local_elastic_bands(
                doc,
                link,
                source_piece_id=source_piece_id,
                target_piece_id=target_piece_id,
            )
        _repair_unsynced_target_bands_after_topology_change(
            doc,
            target_piece_id=target_piece_id,
            splits=splits,
            removed_dst_node_ids=removed_dst_node_ids,
            exclude_band_ids=synced_dst_bands,
        )
        synced_dst_seams: set[str] = set()
        if link.sync_seams:
            synced_dst_seams = _sync_linked_seams_after_topology_change(
                doc,
                link,
                source_piece_id=source_piece_id,
                target_piece_id=target_piece_id,
                splits=splits,
            )
        _repair_unsynced_target_seams_after_topology_change(
            doc,
            target_piece_id=target_piece_id,
            splits=splits,
            removed_dst_node_ids=removed_dst_node_ids,
            exclude_seam_ids=synced_dst_seams,
        )
    elif sync_bands and link.sync_shape:
        _sync_piece_local_elastic_bands(
            doc,
            link,
            source_piece_id=source_piece_id,
            target_piece_id=target_piece_id,
        )

    if sync_props and link.sync_shape:
        src_piece = doc.pieces[source_piece_id]
        dst_piece = doc.pieces[target_piece_id]
        dst_piece.target_edge_length = src_piece.target_edge_length
        dst_piece.layer_id = src_piece.layer_id

    if sync_placement and link.sync_placement and source_piece_id in doc.placements:
        doc.placements[target_piece_id] = doc.placements[source_piece_id].copy_for_piece(
            target_piece_id,
            mirror_horizontal=(link.mode == SymmetryMode.MIRROR_LR),
            mirror_front_back=(link.mode == SymmetryMode.OPPOSITE_FB),
        )

    return target_piece_id


def sync_seam_created(doc: Document, seam_id: str) -> Optional[str]:
    """新規作成された Seam に対する対称シームを自動生成して seam_map に登録する."""
    from .document import Seam, SeamMode, Waypoint

    seam = doc.seams.get(seam_id)
    if seam is None:
        return None
    if _find_partner_seam_id(doc, seam_id) is not None:
        return None

    mapped = _map_seam_chains_across_links(doc, seam)
    if mapped is None:
        return None
    mapped_a, mapped_b, mirror_reverse, wp_mode = mapped

    # 同一辺ペアの既存シームがあれば重複作成せず紐付けだけ行う
    def _seam_edge_key(ca: list[EdgeRange], cb: list[EdgeRange]) -> tuple[frozenset, frozenset]:
        ka = frozenset(
            (e.piece_id, e.path_id, frozenset({e.start_node_id, e.end_node_id}),
             round(min(e.t0, e.t1), 4), round(max(e.t0, e.t1), 4))
            for e in ca
        )
        kb = frozenset(
            (e.piece_id, e.path_id, frozenset({e.start_node_id, e.end_node_id}),
             round(min(e.t0, e.t1), 4), round(max(e.t0, e.t1), 4))
            for e in cb
        )
        return (ka, kb)

    target_key = _seam_edge_key(mapped_a, mapped_b)
    target_key_swapped = (target_key[1], target_key[0])
    mirror_sid: Optional[str] = None
    for existing_sid, existing_s in doc.seams.items():
        if existing_sid == seam_id:
            continue
        ek = _seam_edge_key(existing_s.effective_a(), existing_s.effective_b())
        if ek == target_key or ek == target_key_swapped:
            mirror_sid = existing_sid
            break

    if mirror_sid is None:
        mirror_sid = new_id()
        is_chain = len(mapped_a) > 1 or len(mapped_b) > 1
        doc.seams[mirror_sid] = Seam(
            id=mirror_sid,
            a=mapped_a[0],
            b=mapped_b[0],
            chain_a=mapped_a,
            chain_b=mapped_b,
            reverse=mirror_reverse,
            mode=SeamMode.CHAIN if is_chain else SeamMode.SEGMENT,
            shrink=seam.shrink,
            routing=seam.routing,
            waypoints=[
                Waypoint(
                    id=new_id(),
                    position_3d=_transform_waypoint_pos(wp.position_3d, mode=wp_mode),
                )
                for wp in seam.waypoints
            ],
        )

    for lk in _involved_seam_links(doc, seam):
        src_pid = next(
            (er.piece_id for er in seam.iter_unique_edge_ranges() if lk.involves(er.piece_id)),
            lk.piece_a_id,
        )
        lk.set_mapping("seam", source_piece_id=src_pid, src_id=seam_id, dst_id=mirror_sid)
    mirror_seam = doc.seams[mirror_sid]
    for lk in _involved_seam_links(doc, mirror_seam):
        if lk.resolve_other_id("seam", mirror_sid) is None:
            src_pid = next(
                (er.piece_id for er in mirror_seam.iter_unique_edge_ranges() if lk.involves(er.piece_id)),
                lk.piece_a_id,
            )
            lk.set_mapping("seam", source_piece_id=src_pid, src_id=mirror_sid, dst_id=seam_id)

    return mirror_sid


def sync_seam_updated(doc: Document, seam_id: str) -> bool:
    """編集された Seam のパラメータと辺範囲を対称相方シームへ反映する."""
    from .document import SeamMode, Waypoint

    seam = doc.seams.get(seam_id)
    if seam is None:
        return False
    partner_sid = _find_partner_seam_id(doc, seam_id)
    if not partner_sid:
        return False
    partner = doc.seams.get(partner_sid)
    if partner is None:
        return False

    mapped = _map_seam_chains_across_links(doc, seam)
    if mapped is None:
        return False
    mapped_a, mapped_b, mirror_reverse, wp_mode = mapped
    is_chain = len(mapped_a) > 1 or len(mapped_b) > 1
    partner.a = mapped_a[0]
    partner.b = mapped_b[0]
    partner.chain_a = mapped_a
    partner.chain_b = mapped_b
    partner.reverse = mirror_reverse
    partner.mode = SeamMode.CHAIN if is_chain else SeamMode.SEGMENT
    partner.shrink = seam.shrink
    partner.routing = seam.routing
    partner.waypoints = [
        Waypoint(
            id=new_id(),
            position_3d=_transform_waypoint_pos(wp.position_3d, mode=wp_mode),
        )
        for wp in seam.waypoints
    ]
    return True


def sync_seam_deleted(doc: Document, seam_id: str) -> list[str]:
    """削除された Seam に紐づく対称相方シームも削除し（関与全リンクがsync_seams=True時）、削除した ID リストを返す."""
    deleted_ids: list[str] = []
    links_by_partner: dict[str, list[PieceLink]] = {}
    for lk in doc.symmetry_links.values():
        other = lk.resolve_other_id("seam", seam_id)
        if other:
            links_by_partner.setdefault(other, []).append(lk)
        lk.remove_mapping_by_any_id("seam", seam_id)

    partner_ids = [
        pid
        for pid, lks in links_by_partner.items()
        if lks and all(lk.sync_seams for lk in lks)
    ]
    for pid in partner_ids:
        for lk in doc.symmetry_links.values():
            lk.remove_mapping_by_any_id("seam", pid)
        if pid in doc.seams:
            del doc.seams[pid]
            deleted_ids.append(pid)

    return deleted_ids


def prune_broken_links(doc: Document) -> int:
    """存在しないピースを参照する壊れた対称リンクおよび孤立マップを除去し、削除数を返す."""
    links = getattr(doc, "symmetry_links", None)
    if not links:
        return 0
    removed = 0
    for lid, lk in list(links.items()):
        if lk.piece_a_id not in doc.pieces or lk.piece_b_id not in doc.pieces:
            del links[lid]
            removed += 1
            continue
        pa = doc.pieces[lk.piece_a_id]
        pb = doc.pieces[lk.piece_b_id]
        lk.path_map = {k: v for k, v in lk.path_map.items() if k in pa.paths and v in pb.paths}
        nodes_a = {nd.id for p in pa.paths.values() for nd in p.nodes}
        nodes_b = {nd.id for p in pb.paths.values() for nd in p.nodes}
        lk.node_map = {k: v for k, v in lk.node_map.items() if k in nodes_a and v in nodes_b}
        lk.notch_map = {k: v for k, v in lk.notch_map.items() if k in doc.notches and v in doc.notches}
        lk.seam_map = {k: v for k, v in lk.seam_map.items() if k in doc.seams and v in doc.seams}
        lk.band_map = {k: v for k, v in lk.band_map.items() if k in doc.elastic_bands and v in doc.elastic_bands}
    return removed
