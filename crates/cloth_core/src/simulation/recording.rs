use crate::replay_types::{AssetStore, CheckpointAssetCache, DebugRecordOptions};

use super::GpuClothSimulator;

impl GpuClothSimulator {
    /// シミュレーション状態のデバッグ記録を開始する (v4: Command Log × Checkpoint)
    pub fn start_debug_recording(&mut self, object_name: &str, max_frames: Option<usize>) {
        self.pending_config_dirty = false;
        self.pending_pins_dirty = false;
        self.pending_colliders_dirty = false;
        self.pending_bone_transforms_dirty = false;

        let init_spec = self.build_init_spec(object_name);
        let mut assets = AssetStore::new();
        let mut asset_cache = CheckpointAssetCache::default();
        let initial_checkpoint =
            self.capture_checkpoint_cached(0, &mut assets, Some(&mut asset_cache));
        let mesh_edges = self.mesh_edges.clone();
        let initial_rest_lengths = self.initial_distance_rest_lengths.clone();

        self.debug_recorder.start_recording(
            init_spec,
            initial_checkpoint,
            mesh_edges,
            initial_rest_lengths,
            assets,
            max_frames,
        );
        self.debug_recorder.asset_cache = asset_cache;
    }

    /// 現在デバッグ記録中かどうか
    pub fn is_debug_recording(&self) -> bool {
        self.debug_recorder.is_recording()
    }

    /// 現在記録されているデバッグフレーム数
    pub fn get_debug_frame_count(&self) -> usize {
        self.debug_recorder.frame_count()
    }

    /// 現在のフレーム状態を v4 デバッグ記録バッファにコミットする
    pub fn record_current_frame(&mut self, _substeps: u32) {
        if !self.debug_recorder.is_recording() || self.num_vertices == 0 {
            return;
        }
        if !self.debug_recorder.can_accept_more_frames() {
            // 上限到達時も pending_commands が溜まり続けないよう空コミットで捨てる
            let stats = self
                .debug_recorder
                .compute_frame_stats(&[], &[], None, 0.0, 0);
            self.debug_recorder.commit_frame(stats, &[], None, false);
            return;
        }

        let verts = self.read_vertices();
        let mut positions = Vec::with_capacity(verts.len());
        let mut velocities = Vec::with_capacity(verts.len());
        for v in &verts {
            positions.push(v.position);
            velocities.push(v.velocity);
        }

        let mut max_strain = 0.0f32;
        for (i, e) in self.mesh_edges.iter().enumerate() {
            if let Some(&rest) = self.initial_distance_rest_lengths.get(i) {
                if rest > 1e-9 {
                    if let (Some(&pa), Some(&pb)) =
                        (positions.get(e[0] as usize), positions.get(e[1] as usize))
                    {
                        let dx = pa[0] - pb[0];
                        let dy = pa[1] - pb[1];
                        let dz = pa[2] - pb[2];
                        let len = (dx * dx + dy * dy + dz * dz).sqrt();
                        let s = ((len - rest) / rest).abs();
                        if s.is_finite() && s > max_strain {
                            max_strain = s;
                        }
                    }
                }
            }
        }

        let pair_stride = self.debug_recorder.record_options().pair_stats_stride.max(1);
        let seq = self.debug_recorder.next_frame_seq();
        let pair = if self.enable_pair_cache && seq.is_multiple_of(pair_stride) {
            let (vt, ee, max_vt, max_ee) = self.get_pair_cache_stats();
            Some((vt, ee, vt >= max_vt || ee >= max_ee))
        } else {
            None
        };

        let config_hash = self.config_hash_u64();
        let stats = self.debug_recorder.compute_frame_stats(
            &positions,
            &velocities,
            pair,
            max_strain,
            config_hash,
        );

        let need_checkpoint = self.debug_recorder.will_need_checkpoint(&stats, false);

        let checkpoint = if need_checkpoint {
            let mut tmp_assets = std::mem::take(&mut self.debug_recorder.assets);
            let mut tmp_cache = std::mem::take(&mut self.debug_recorder.asset_cache);
            let cp = self.capture_checkpoint_with_verts(
                seq,
                positions.clone(),
                velocities,
                &mut tmp_assets,
                Some(&mut tmp_cache),
            );
            self.debug_recorder.assets = tmp_assets;
            self.debug_recorder.asset_cache = tmp_cache;
            Some(cp)
        } else {
            None
        };

        self.debug_recorder
            .commit_frame(stats, &positions, checkpoint, false);
    }

    /// 2階層記録オプションを設定する
    #[allow(clippy::too_many_arguments)]
    pub fn set_debug_recording_options(
        &mut self,
        full_stride: u32,
        ring_size: usize,
        lookahead: u32,
        enable_triggers: bool,
        disp_trigger_mm: f32,
        vel_trigger: f32,
        strain_trigger: f32,
        pair_stats_stride: u32,
    ) {
        self.debug_recorder.set_record_options(DebugRecordOptions {
            full_stride,
            ring_size,
            lookahead,
            enable_triggers,
            disp_trigger_mm,
            vel_trigger,
            strain_trigger,
            saturate_trigger: true,
            nan_trigger: true,
            config_change_trigger: true,
            pair_stats_stride,
        });
    }

    /// 現在の2階層記録オプションを返す
    pub fn debug_recording_options(&self) -> DebugRecordOptions {
        self.debug_recorder.record_options().clone()
    }

    /// (保存数, フル数, スタブ数) を返す
    pub fn debug_recording_sparse_info(&self) -> (usize, usize, usize) {
        let total = self.debug_recorder.frame_count();
        let full = self.debug_recorder.full_frame_count();
        (total, full, total.saturating_sub(full))
    }

    /// 記録されたデバッグトレースを gzip 圧縮ファイルとして保存する
    pub fn save_debug_recording(&self, file_path: &str) -> Result<String, String> {
        let path = std::path::Path::new(file_path);
        self.debug_recorder.save_to_file(path)
    }

    /// デバッグ記録を停止しメモリバッファを解放する
    pub fn stop_debug_recording(&mut self) {
        self.debug_recorder.clear();
        self.pending_config_dirty = false;
        self.pending_pins_dirty = false;
        self.pending_colliders_dirty = false;
        self.pending_bone_transforms_dirty = false;
    }
}
