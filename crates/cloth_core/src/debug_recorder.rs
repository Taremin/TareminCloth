use std::collections::{BTreeSet, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use flate2::write::GzEncoder;
use flate2::Compression;
use serde::Serialize;

use crate::config::SimConfig;
use crate::replay_types::{
    AssetId, AssetStore, CheckpointAssetCache, DebugRecordOptions, FrameRecord, FrameStats,
    JsonlRecord, PinRecord, PrimitiveColliderRecord, SimCheckpoint, SimCommand, SimInitSpec,
    DEBUG_LOG_VERSION,
};

/// 任意 Serialize 値から決定的な 64bit FNV-1a ハッシュを算出する
pub fn hash_serializable<T: Serialize>(value: &T) -> u64 {
    let bytes = serde_json::to_vec(value).unwrap_or_default();
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// シミュレーションデバッグ記録マネージャー (v4: Command Log × Checkpoint)
pub struct SimulationDebugRecorder {
    pub enabled: bool,
    pub max_frames: usize,
    pub options: DebugRecordOptions,
    pub init_spec: Option<SimInitSpec>,
    pub initial_checkpoint: Option<SimCheckpoint>,
    pub mesh_edges: Vec<[u32; 2]>,
    pub initial_rest_lengths: Vec<f32>,
    pub assets: AssetStore,
    pub(crate) asset_cache: CheckpointAssetCache,
    pub frames: Vec<FrameRecord>,
    ring: VecDeque<(u32, SimCheckpoint)>,
    pending_commands: Vec<SimCommand>,
    seq: u32,
    lookahead_left: u32,
    prev_positions: Vec<[f32; 3]>,
    last_config_hash: u64,
    last_pins_hash: u64,
    last_prim_colliders_hash: u64,
    last_mesh_collider_asset: Option<AssetId>,
    last_bone_transforms_hash: u64,
    last_dirty_bones: Option<Vec<u32>>,
}

impl Default for SimulationDebugRecorder {
    fn default() -> Self {
        Self::new(600)
    }
}

impl SimulationDebugRecorder {
    pub fn new(max_frames: usize) -> Self {
        Self {
            enabled: false,
            max_frames,
            options: DebugRecordOptions::default(),
            init_spec: None,
            initial_checkpoint: None,
            mesh_edges: Vec::new(),
            initial_rest_lengths: Vec::new(),
            assets: AssetStore::new(),
            asset_cache: CheckpointAssetCache::default(),
            frames: Vec::new(),
            ring: VecDeque::new(),
            pending_commands: Vec::new(),
            seq: 0,
            lookahead_left: 0,
            prev_positions: Vec::new(),
            last_config_hash: 0,
            last_pins_hash: 0,
            last_prim_colliders_hash: 0,
            last_mesh_collider_asset: None,
            last_bone_transforms_hash: 0,
            last_dirty_bones: None,
        }
    }

    /// 2階層記録オプションを設定する
    pub fn set_record_options(&mut self, options: DebugRecordOptions) {
        self.options = DebugRecordOptions {
            full_stride: options.full_stride.max(1),
            pair_stats_stride: options.pair_stats_stride.max(1),
            ..options
        };
    }

    pub fn record_options(&self) -> &DebugRecordOptions {
        &self.options
    }

    pub fn next_frame_seq(&self) -> u32 {
        self.seq
    }

    pub fn full_frame_count(&self) -> usize {
        self.frames.iter().filter(|f| f.checkpoint.is_some()).count()
    }

    pub fn frame_has_checkpoint(frame: &FrameRecord) -> bool {
        frame.checkpoint.is_some()
    }

    /// 新しい記録セッションを開始する
    #[allow(clippy::too_many_arguments)]
    pub fn start_recording(
        &mut self,
        init_spec: SimInitSpec,
        initial_checkpoint: SimCheckpoint,
        mesh_edges: Vec<[u32; 2]>,
        initial_rest_lengths: Vec<f32>,
        assets: AssetStore,
        max_frames: Option<usize>,
    ) {
        self.enabled = true;
        if let Some(mf) = max_frames {
            self.max_frames = mf;
        }
        self.last_config_hash = initial_checkpoint.config.hash_u64();
        self.last_pins_hash = hash_serializable(&initial_checkpoint.pins);
        self.last_prim_colliders_hash = hash_serializable(&initial_checkpoint.primitive_colliders);
        self.last_mesh_collider_asset = initial_checkpoint.mesh_collider_asset.clone();
        if let Some(ref bt) = initial_checkpoint.bone_transforms {
            self.last_bone_transforms_hash = hash_serializable(&(&bt.world, &bt.inv_world));
        } else {
            self.last_bone_transforms_hash = 0;
        }
        self.last_dirty_bones = initial_checkpoint.dynamic_state.active_dirty_bone_indices.clone();
        self.prev_positions = initial_checkpoint.positions.clone();

        self.init_spec = Some(init_spec);
        self.initial_checkpoint = Some(initial_checkpoint);
        self.mesh_edges = mesh_edges;
        self.initial_rest_lengths = initial_rest_lengths;
        self.assets = assets;
        self.asset_cache = CheckpointAssetCache::default();
        self.frames.clear();
        self.ring.clear();
        self.pending_commands.clear();
        self.seq = 0;
        self.lookahead_left = 0;
    }

    pub fn is_recording(&self) -> bool {
        self.enabled
    }

    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    pub fn can_accept_more_frames(&self) -> bool {
        self.enabled && self.frames.len() < self.max_frames
    }

    /// コマンドを現在フレームのコマンド列へ積む
    pub fn push_command(&mut self, cmd: SimCommand) {
        if !self.enabled {
            return;
        }
        self.pending_commands.push(cmd);
    }

    /// SimConfig が直前記録値から変化していれば ApplyConfig コマンドを積む
    pub fn note_config_if_changed(&mut self, config: &SimConfig) -> bool {
        if !self.enabled {
            return false;
        }
        let h = config.hash_u64();
        if h != self.last_config_hash {
            self.last_config_hash = h;
            self.pending_commands.push(SimCommand::ApplyConfig {
                config: config.clone(),
            });
            true
        } else {
            false
        }
    }

    /// 動的ピン集合が変化していれば SetPins コマンドを積む
    pub fn note_pins_if_changed(&mut self, pins: &[PinRecord]) {
        if !self.enabled {
            return;
        }
        let mut sorted = pins.to_vec();
        sorted.sort_by_key(|p| p.vertex_idx);
        let h = hash_serializable(&sorted);
        if h != self.last_pins_hash {
            self.last_pins_hash = h;
            self.pending_commands.push(SimCommand::SetPins { pins: sorted });
        }
    }

    /// コライダー集合が変化していれば最小コマンドを積む
    pub fn note_colliders_if_changed(
        &mut self,
        prims: &[PrimitiveColliderRecord],
        mesh_asset: Option<AssetId>,
    ) {
        if !self.enabled {
            return;
        }
        let empty_prim_hash = hash_serializable(&Vec::<PrimitiveColliderRecord>::new());
        let prim_hash = hash_serializable(&prims);
        let prim_changed = prim_hash != self.last_prim_colliders_hash;
        let mesh_changed = mesh_asset != self.last_mesh_collider_asset;
        if !prim_changed && !mesh_changed {
            return;
        }

        // 両方とも空になった場合は ClearColliders 1 件にまとめる
        if prims.is_empty() && mesh_asset.is_none() {
            self.pending_commands.push(SimCommand::ClearColliders);
            self.last_prim_colliders_hash = empty_prim_hash;
            self.last_mesh_collider_asset = None;
            return;
        }

        // メッシュコライダーが「あり → なし」になりプリミティブだけ残った場合は、
        // メッシュを消すために ClearColliders してからプリミティブを再設定する
        if self.last_mesh_collider_asset.is_some() && mesh_asset.is_none() {
            self.pending_commands.push(SimCommand::ClearColliders);
            self.pending_commands.push(SimCommand::SetPrimitiveColliders {
                colliders: prims.to_vec(),
            });
            self.last_prim_colliders_hash = prim_hash;
            self.last_mesh_collider_asset = None;
            return;
        }

        if prim_changed {
            self.pending_commands.push(SimCommand::SetPrimitiveColliders {
                colliders: prims.to_vec(),
            });
            self.last_prim_colliders_hash = prim_hash;
        }
        if mesh_changed {
            if let Some(ref asset_id) = mesh_asset {
                self.pending_commands.push(SimCommand::SetMeshCollider {
                    asset_id: asset_id.clone(),
                });
            }
            self.last_mesh_collider_asset = mesh_asset;
        }
    }

    /// ボーン姿勢または dirty_bones が変化していれば UpdateBoneTransforms コマンドを積む
    pub fn note_bone_transforms_if_changed(
        &mut self,
        world: &[[[f32; 4]; 4]],
        inv_world: &[[[f32; 4]; 4]],
        dirty_bones: &Option<Vec<u32>>,
    ) {
        if !self.enabled {
            return;
        }
        let h = hash_serializable(&(world, inv_world));
        if h != self.last_bone_transforms_hash || *dirty_bones != self.last_dirty_bones {
            self.last_bone_transforms_hash = h;
            self.last_dirty_bones = dirty_bones.clone();
            self.pending_commands.push(SimCommand::UpdateBoneTransforms {
                world: world.to_vec(),
                inv_world: inv_world.to_vec(),
                dirty_bones: dirty_bones.clone(),
            });
        }
    }

    /// SetBoneSdf / SetupDynamicBoneSdf による暗黙の姿勢初期化にハッシュを同期させる
    pub fn sync_bone_transforms_snapshot(
        &mut self,
        world: &[[[f32; 4]; 4]],
        inv_world: &[[[f32; 4]; 4]],
        dirty_bones: &Option<Vec<u32>>,
    ) {
        if !self.enabled {
            return;
        }
        if world.is_empty() && inv_world.is_empty() {
            self.last_bone_transforms_hash = 0;
        } else {
            self.last_bone_transforms_hash = hash_serializable(&(world, inv_world));
        }
        self.last_dirty_bones = dirty_bones.clone();
    }

    /// ClearBoneSdf 後のハッシュ同期
    pub fn sync_bone_sdf_cleared(&mut self) {
        if !self.enabled {
            return;
        }
        self.last_bone_transforms_hash = 0;
        self.last_dirty_bones = None;
    }

    /// Reset 後のハッシュ同期 (ピンと動的状態が初期状態に戻るため)
    pub fn sync_after_reset(&mut self) {
        if !self.enabled {
            return;
        }
        self.last_pins_hash = hash_serializable(&Vec::<PinRecord>::new());
    }

    /// フレーム統計を計算する (変位計算のため prev_positions を参照)
    pub fn compute_frame_stats(
        &self,
        positions: &[[f32; 3]],
        velocities: &[[f32; 3]],
        pair: Option<(u32, u32, bool)>,
        max_strain: f32,
        config_hash: u64,
    ) -> FrameStats {
        let mut max_vel_sq: f32 = 0.0;
        let mut max_disp_sq: f32 = 0.0;
        let mut has_nan_or_inf = false;
        let mut aabb_min = [f32::INFINITY; 3];
        let mut aabb_max = [f32::NEG_INFINITY; 3];

        for (i, p) in positions.iter().enumerate() {
            for c in 0..3 {
                let v = p[c];
                if !v.is_finite() {
                    has_nan_or_inf = true;
                }
                if v < aabb_min[c] {
                    aabb_min[c] = v;
                }
                if v > aabb_max[c] {
                    aabb_max[c] = v;
                }
            }
            if let Some(vel) = velocities.get(i) {
                let vsq = vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2];
                if !vel[0].is_finite() || !vel[1].is_finite() || !vel[2].is_finite() {
                    has_nan_or_inf = true;
                }
                if vsq > max_vel_sq {
                    max_vel_sq = vsq;
                }
            }
            if let Some(prev_p) = self.prev_positions.get(i) {
                let dx = p[0] - prev_p[0];
                let dy = p[1] - prev_p[1];
                let dz = p[2] - prev_p[2];
                let dsq = dx * dx + dy * dy + dz * dz;
                if dsq > max_disp_sq {
                    max_disp_sq = dsq;
                }
            }
        }

        if aabb_min[0] == f32::INFINITY {
            aabb_min = [0.0; 3];
            aabb_max = [0.0; 3];
        }

        let (vt_count, ee_count, vt_saturated) = pair.unwrap_or((0, 0, false));
        FrameStats {
            max_velocity: max_vel_sq.sqrt(),
            max_displacement: max_disp_sq.sqrt(),
            has_nan_or_inf,
            aabb_min,
            aabb_max,
            vt_count,
            ee_count,
            vt_saturated,
            max_strain,
            config_hash,
        }
    }

    /// 現在のオプション・統計・コマンド列に基づきトリガー発火有無を判定する
    fn should_trigger(&self, stats: &FrameStats, config_changed: bool, force_full: bool) -> bool {
        if force_full {
            return true;
        }
        if !self.options.enable_triggers {
            return false;
        }
        let disp_mm = stats.max_displacement * 1000.0;
        if self.options.nan_trigger && stats.has_nan_or_inf {
            true
        } else if disp_mm > self.options.disp_trigger_mm {
            true
        } else if stats.max_velocity > self.options.vel_trigger {
            true
        } else if stats.max_strain > self.options.strain_trigger {
            true
        } else if self.options.saturate_trigger && stats.vt_saturated {
            true
        } else {
            self.options.config_change_trigger && config_changed
        }
    }

    /// commit_frame が今回チェックポイント（フル保存またはリングバッファ保持）を必要とするか事前判定する
    pub fn will_need_checkpoint(&self, stats: &FrameStats, force_full: bool) -> bool {
        if !self.enabled || self.init_spec.is_none() || self.frames.len() >= self.max_frames {
            return false;
        }
        if self.options.ring_size > 0 {
            return true;
        }
        let config_changed = self
            .pending_commands
            .iter()
            .any(|c| matches!(c, SimCommand::ApplyConfig { .. }));
        let trigger = self.should_trigger(stats, config_changed, force_full);
        let stride = self.options.full_stride.max(1);
        self.seq.is_multiple_of(stride) || trigger || self.lookahead_left > 0 || force_full
    }

    /// 現在の pending_commands と stats / checkpoint から 1 フレーム確定記録を行う
    pub fn commit_frame(
        &mut self,
        stats: FrameStats,
        positions_for_prev: &[[f32; 3]],
        checkpoint: Option<SimCheckpoint>,
        force_full: bool,
    ) {
        if !self.enabled || self.init_spec.is_none() {
            return;
        }
        if self.frames.len() >= self.max_frames {
            self.pending_commands.clear();
            return;
        }

        let frame_index = self.seq;
        let commands = std::mem::take(&mut self.pending_commands);
        let config_changed = commands
            .iter()
            .any(|c| matches!(c, SimCommand::ApplyConfig { .. }));

        let trigger = self.should_trigger(&stats, config_changed, force_full);

        let stride = self.options.full_stride.max(1);
        let use_lookahead = self.lookahead_left > 0;
        if use_lookahead {
            self.lookahead_left -= 1;
        }
        let keep_full =
            frame_index.is_multiple_of(stride) || trigger || use_lookahead || force_full;
        if trigger && self.options.lookahead > 0 {
            self.lookahead_left = self.options.lookahead;
        }

        if keep_full {
            if trigger {
                self.flush_ring_into_frames();
            }
            self.frames.push(FrameRecord {
                frame_index,
                commands,
                stats,
                checkpoint,
            });
        } else {
            self.frames.push(FrameRecord {
                frame_index,
                commands,
                stats,
                checkpoint: None,
            });
            if self.options.ring_size > 0 {
                if let Some(cp) = checkpoint {
                    self.ring.push_back((frame_index, cp));
                    while self.ring.len() > self.options.ring_size {
                        self.ring.pop_front();
                    }
                }
            }
        }

        self.prev_positions = positions_for_prev.to_vec();
        self.seq += 1;
    }

    /// ring 内の直近フルチェックポイントで対応するスタブを昇格させる
    fn flush_ring_into_frames(&mut self) {
        if self.ring.is_empty() {
            return;
        }
        for (idx, cp) in self.ring.drain(..) {
            if let Some(frame) = self.frames.iter_mut().find(|f| f.frame_index == idx) {
                frame.checkpoint = Some(cp);
            }
        }
    }

    /// 記録データから実際に参照されている AssetId 集合を収集する
    fn collect_referenced_assets(&self) -> BTreeSet<AssetId> {
        let mut ids = BTreeSet::new();
        if let Some(ref icp) = self.initial_checkpoint {
            for id in icp.referenced_assets() {
                ids.insert(id.clone());
            }
        }
        for frame in &self.frames {
            for cmd in &frame.commands {
                for id in cmd.referenced_assets() {
                    ids.insert(id.clone());
                }
            }
            if let Some(ref cp) = frame.checkpoint {
                for id in cp.referenced_assets() {
                    ids.insert(id.clone());
                }
            }
        }
        ids
    }

    /// 記録されたトレースデータを gzip 圧縮 JSON Lines ファイル (.jsonl.gz) として保存する
    pub fn save_to_file(&self, file_path: &Path) -> Result<String, String> {
        let init_spec = self
            .init_spec
            .as_ref()
            .ok_or_else(|| "デバッグ記録の init_spec が存在しません".to_string())?
            .clone();
        let initial_checkpoint = self
            .initial_checkpoint
            .as_ref()
            .ok_or_else(|| "デバッグ記録の initial_checkpoint が存在しません".to_string())?
            .clone();

        if let Some(parent) = file_path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "保存先ディレクトリの作成に失敗しました ({}): {e}",
                        parent.display()
                    )
                })?;
            }
        }

        let file = File::create(file_path).map_err(|e| {
            format!(
                "保存先ファイルの作成に失敗しました ({}): {e}",
                file_path.display()
            )
        })?;
        let buf_writer = BufWriter::new(file);
        let mut gz_encoder = GzEncoder::new(buf_writer, Compression::default());

        // 1. Header レコード
        let header = JsonlRecord::Header {
            version: DEBUG_LOG_VERSION,
            created_at: chrono_timestamp(),
            init_spec,
            initial_checkpoint,
            mesh_edges: self.mesh_edges.clone(),
            initial_rest_lengths: self.initial_rest_lengths.clone(),
        };
        serde_json::to_writer(&mut gz_encoder, &header)
            .map_err(|e| format!("ヘッダのJSONシリアライズに失敗しました: {e}"))?;
        gz_encoder
            .write_all(b"\n")
            .map_err(|e| format!("改行の書き込みに失敗しました: {e}"))?;

        // 2. 参照されている Asset レコード (重複排除済み・決定的順序)
        let referenced = self.collect_referenced_assets();
        for asset_id in referenced {
            if let Some(payload) = self.assets.get(&asset_id) {
                let rec = JsonlRecord::Asset {
                    id: asset_id,
                    payload: payload.clone(),
                };
                serde_json::to_writer(&mut gz_encoder, &rec)
                    .map_err(|e| format!("AssetのJSONシリアライズに失敗しました: {e}"))?;
                gz_encoder
                    .write_all(b"\n")
                    .map_err(|e| format!("改行の書き込みに失敗しました: {e}"))?;
            }
        }

        // 3. Frame レコード
        for frame in &self.frames {
            let rec = JsonlRecord::Frame(frame.clone());
            serde_json::to_writer(&mut gz_encoder, &rec).map_err(|e| {
                format!(
                    "フレーム {} のJSONシリアライズに失敗しました: {e}",
                    frame.frame_index
                )
            })?;
            gz_encoder
                .write_all(b"\n")
                .map_err(|e| format!("改行の書き込みに失敗しました: {e}"))?;
        }

        gz_encoder
            .finish()
            .map_err(|e| format!("gzip圧縮ストリームの書き出しフラッシュに失敗しました: {e}"))?;

        Ok(file_path.to_string_lossy().to_string())
    }

    /// 記録を停止し、バッファをクリアする (options は保持する)
    pub fn clear(&mut self) {
        self.enabled = false;
        self.init_spec = None;
        self.initial_checkpoint = None;
        self.mesh_edges.clear();
        self.initial_rest_lengths.clear();
        self.assets = AssetStore::new();
        self.asset_cache = CheckpointAssetCache::default();
        self.frames.clear();
        self.frames.shrink_to_fit();
        self.ring.clear();
        self.pending_commands.clear();
        self.seq = 0;
        self.lookahead_left = 0;
        self.prev_positions.clear();
        self.last_config_hash = 0;
        self.last_pins_hash = 0;
        self.last_prim_colliders_hash = 0;
        self.last_mesh_collider_asset = None;
        self.last_bone_transforms_hash = 0;
        self.last_dirty_bones = None;
    }
}

fn chrono_timestamp() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix:{secs}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay_types::{AssetPayload, SimDynamicState};
    use flate2::read::GzDecoder;
    use std::io::BufRead;

    fn sample_spec() -> SimInitSpec {
        SimInitSpec {
            object_name: "TestCloth".to_string(),
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            edges: vec![[0, 1]],
            faces: Vec::new(),
            inv_masses: vec![0.0, 1.0],
            sewing_springs: Vec::new(),
            layer_ids: vec![0, 0],
            thicknesses: vec![0.005, 0.005],
            default_layer_id: 0,
            default_thickness: 0.005,
            enable_coarse_constraints: false,
            initial_config: SimConfig::default(),
        }
    }

    fn sample_checkpoint(frame_index: u32, pos: Vec<[f32; 3]>) -> SimCheckpoint {
        let cfg = SimConfig::default();
        SimCheckpoint {
            frame_index,
            positions: pos,
            velocities: vec![[0.0, 0.0, 0.0], [0.0, 0.0, -0.5]],
            config: cfg.clone(),
            dynamic_state: SimDynamicState {
                cloth_thickness: 0.005,
                mesh_char_len: 0.01,
                enable_collider_cluster_culling: false,
                enable_single_sided_recovery: true,
                collider_sweep_margin_offset: 0.05,
                enable_dynamic_bone_sdf: false,
                dynamic_sdf_update_interval: 1,
                dynamic_sdf_frame_counter: 0,
                dynamic_sdf_initial_baked: false,
                active_dirty_bone_indices: None,
                enable_wrinkle_field: false,
                wrinkle_field_params: Default::default(),
                edge_rest_length_scales: Vec::new(),
                edge_stiffness_multipliers: Vec::new(),
                inv_masses: vec![0.0, 1.0],
                sewing_priority_latched: false,
                sewing_priority_frame: 0,
                sewing_priority_ramp_t: 0.0,
                sewing_priority_ratio: 0.0,
                effective_substeps: 0,
                effective_solver_iterations: 0,
                last_step_max_displacement: 0.0,
                last_step_effective_displacement: 0.0,
                last_step_max_strain: 0.0,
                pending_external_displacement: 0.0,
                prev_step_positions: None,
            },
            sewing_rest_lengths: None,
            pins: Vec::new(),
            primitive_colliders: Vec::new(),
            mesh_collider_asset: None,
            bone_sdf_asset: None,
            dynamic_bone_sdf_asset: None,
            bone_transforms: None,
            wrinkle_texture_asset: None,
        }
    }

    #[test]
    fn test_v4_recorder_lifecycle_and_asset_dedup() {
        let mut recorder = SimulationDebugRecorder::new(10);
        let spec = sample_spec();
        let mut assets = AssetStore::new();
        let mesh_id1 = assets.insert_payload(AssetPayload::MeshCollider {
            groups: vec![crate::replay_types::MeshColliderGroup {
                friction: 0.2,
                thickness: 0.005,
                restitution: 0.0,
                single_sided: true,
                flags: Some(1),
                triangles: vec![[0.0; 9]],
            }],
        });
        let mesh_id2 = assets.insert_payload(AssetPayload::MeshCollider {
            groups: vec![crate::replay_types::MeshColliderGroup {
                friction: 0.2,
                thickness: 0.005,
                restitution: 0.0,
                single_sided: true,
                flags: Some(1),
                triangles: vec![[0.0; 9]],
            }],
        });
        assert_eq!(mesh_id1, mesh_id2);
        assert_eq!(assets.len(), 1);

        let mut init_cp = sample_checkpoint(0, spec.positions.clone());
        init_cp.mesh_collider_asset = Some(mesh_id1.clone());
        recorder.start_recording(
            spec,
            init_cp,
            vec![[0, 1]],
            vec![1.0],
            assets,
            Some(10),
        );
        assert!(recorder.is_recording());

        recorder.push_command(SimCommand::Step {
            dt: 1.0 / 60.0,
            substeps: 10,
            solver_iterations: None,
        });
        let pos0 = vec![[0.0, 0.0, 0.0], [1.0, 0.0, -0.01]];
        let stats0 = recorder.compute_frame_stats(&pos0, &[[0.0; 3]; 2], None, 0.0, 1);
        recorder.commit_frame(stats0, &pos0, Some(sample_checkpoint(0, pos0.clone())), false);

        assert_eq!(recorder.frame_count(), 1);

        let tmp = std::env::temp_dir().join("taremin_v4_recorder_test.jsonl.gz");
        let _ = recorder.save_to_file(&tmp).unwrap();

        let file = File::open(&tmp).unwrap();
        let reader = std::io::BufReader::new(GzDecoder::new(file));
        let lines: Vec<JsonlRecord> = reader
            .lines()
            .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
            .collect();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(lines.len(), 3); // Header + 1 Asset + 1 Frame
        match &lines[0] {
            JsonlRecord::Header { version, .. } => assert_eq!(*version, DEBUG_LOG_VERSION),
            _ => panic!("expected Header"),
        }
        match &lines[1] {
            JsonlRecord::Asset { id, .. } => assert_eq!(*id, mesh_id1),
            _ => panic!("expected Asset"),
        }
        match &lines[2] {
            JsonlRecord::Frame(fr) => {
                assert_eq!(fr.frame_index, 0);
                assert!(fr.checkpoint.is_some());
                assert_eq!(fr.commands.len(), 1);
            }
            _ => panic!("expected Frame"),
        }
    }

    #[test]
    fn test_v4_sparse_stride_and_trigger_ring_flush() {
        let mut recorder = SimulationDebugRecorder::new(100);
        recorder.set_record_options(DebugRecordOptions {
            full_stride: 10,
            ring_size: 2,
            lookahead: 1,
            enable_triggers: true,
            disp_trigger_mm: 5.0,
            vel_trigger: 50.0,
            strain_trigger: 0.30,
            saturate_trigger: true,
            nan_trigger: true,
            config_change_trigger: true,
            pair_stats_stride: 1,
        });
        let spec = sample_spec();
        recorder.start_recording(
            spec.clone(),
            sample_checkpoint(0, spec.positions.clone()),
            vec![[0, 1]],
            vec![1.0],
            AssetStore::new(),
            None,
        );

        let vels = vec![[0.0; 3]; 2];
        for i in 0..5u32 {
            recorder.push_command(SimCommand::Step {
                dt: 1.0 / 60.0,
                substeps: 5,
                solver_iterations: None,
            });
            // Frame 0..2: 微小変位 (0: strideでフル, 1,2: スタブ), Frame 3: 20mm変位でトリガー発火
            let z = if i == 3 { -0.02 } else { -(i as f32) * 0.001 };
            let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, z]];
            let stats = recorder.compute_frame_stats(&pos, &vels, None, 0.0, 1);
            recorder.commit_frame(stats, &pos, Some(sample_checkpoint(i, pos.clone())), false);
        }

        // Frame 0: full (stride)
        // Frame 1, 2: initially stub -> flushed by Frame 3 trigger (ring_size=2)!
        // Frame 3: full (trigger)
        // Frame 4: full (lookahead=1)
        assert!(recorder.frames[0].checkpoint.is_some());
        assert!(recorder.frames[1].checkpoint.is_some());
        assert!(recorder.frames[2].checkpoint.is_some());
        assert!(recorder.frames[3].checkpoint.is_some());
        assert!(recorder.frames[4].checkpoint.is_some());
    }
}
