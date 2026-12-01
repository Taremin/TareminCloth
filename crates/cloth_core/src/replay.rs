use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;

use crate::config::SimConfig;
use crate::context::GpuContext;
use crate::replay_types::{
    AssetId, AssetStore, FrameRecord, JsonlRecord, SimCheckpoint, SimCommand, SimInitSpec,
    DEBUG_LOG_VERSION,
};
use crate::simulation::GpuClothSimulator;

/// v4 デバッグログ全体 (Header + AssetStore + Frames)
#[derive(Clone, Debug)]
pub struct DebugLogData {
    pub version: u32,
    pub created_at: String,
    pub init_spec: SimInitSpec,
    pub initial_checkpoint: SimCheckpoint,
    pub mesh_edges: Vec<[u32; 2]>,
    pub initial_rest_lengths: Vec<f32>,
    pub assets: AssetStore,
    pub frames: Vec<FrameRecord>,
    index_map: HashMap<u32, usize>,
}

impl DebugLogData {
    /// .jsonl.gz ファイルから v4 デバッグログを読み込む (version != 4 はエラー)
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("ログファイルを開けません ({}): {e}", path.display()))?;
        let reader = BufReader::new(GzDecoder::new(file));

        let mut header: Option<(u32, String, SimInitSpec, SimCheckpoint, Vec<[u32; 2]>, Vec<f32>)> =
            None;
        let mut assets = AssetStore::new();
        let mut frames = Vec::new();

        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res
                .map_err(|e| format!("ログ行 {} の読み込みに失敗しました: {e}", line_no + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: JsonlRecord = serde_json::from_str(trimmed).map_err(|e| {
                format!(
                    "ログ行 {} のJSON解析に失敗しました (v4形式のみ対応): {e}",
                    line_no + 1
                )
            })?;
            match rec {
                JsonlRecord::Header {
                    version,
                    created_at,
                    init_spec,
                    initial_checkpoint,
                    mesh_edges,
                    initial_rest_lengths,
                } => {
                    if version != DEBUG_LOG_VERSION {
                        return Err(format!(
                            "未対応のログバージョンです: version={version} (version {DEBUG_LOG_VERSION} のみ対応)"
                        ));
                    }
                    header = Some((
                        version,
                        created_at,
                        init_spec,
                        initial_checkpoint,
                        mesh_edges,
                        initial_rest_lengths,
                    ));
                }
                JsonlRecord::Asset { id, payload } => {
                    assets.insert_with_id(id, payload);
                }
                JsonlRecord::Frame(fr) => {
                    frames.push(fr);
                }
            }
        }

        let (version, created_at, init_spec, initial_checkpoint, mesh_edges, initial_rest_lengths) =
            header.ok_or_else(|| "Header レコードが見つかりません".to_string())?;

        let mut index_map = HashMap::with_capacity(frames.len());
        for (pos, fr) in frames.iter().enumerate() {
            index_map.insert(fr.frame_index, pos);
        }

        Ok(Self {
            version,
            created_at,
            init_spec,
            initial_checkpoint,
            mesh_edges,
            initial_rest_lengths,
            assets,
            frames,
            index_map,
        })
    }

    pub fn frame_pos_by_index(&self, frame_index: u32) -> Option<usize> {
        self.index_map.get(&frame_index).copied()
    }

    pub fn frame_by_index(&self, frame_index: u32) -> Option<&FrameRecord> {
        self.frame_pos_by_index(frame_index)
            .map(|pos| &self.frames[pos])
    }

    pub fn count_full_frames(&self) -> usize {
        self.frames
            .iter()
            .filter(|f| f.checkpoint.is_some())
            .count()
    }

    pub fn full_frame_indices(&self) -> Vec<u32> {
        self.frames
            .iter()
            .filter(|f| f.checkpoint.is_some())
            .map(|f| f.frame_index)
            .collect()
    }

    pub fn nearest_full_frame(&self, frame_index: u32) -> Option<u32> {
        let mut best: Option<(u32, u32)> = None; // (dist, idx)
        for f in &self.frames {
            if f.checkpoint.is_some() && f.frame_index <= frame_index {
                let d = frame_index - f.frame_index;
                if best.is_none() || d < best.unwrap().0 {
                    best = Some((d, f.frame_index));
                }
            }
        }
        if let Some((_, idx)) = best {
            return Some(idx);
        }
        self.frames
            .iter()
            .filter(|f| f.checkpoint.is_some())
            .min_by_key(|f| f.frame_index.abs_diff(frame_index))
            .map(|f| f.frame_index)
    }

    /// 参照中のアセットのみを抽出して .jsonl.gz ファイルへ書き出す
    pub fn save_to_file(&self, file_path: &Path) -> Result<String, String> {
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
        let mut gz = GzEncoder::new(BufWriter::new(file), Compression::default());

        let header = JsonlRecord::Header {
            version: self.version,
            created_at: self.created_at.clone(),
            init_spec: self.init_spec.clone(),
            initial_checkpoint: self.initial_checkpoint.clone(),
            mesh_edges: self.mesh_edges.clone(),
            initial_rest_lengths: self.initial_rest_lengths.clone(),
        };
        serde_json::to_writer(&mut gz, &header)
            .map_err(|e| format!("ヘッダ書き込み失敗: {e}"))?;
        gz.write_all(b"\n")
            .map_err(|e| format!("改行書き込み失敗: {e}"))?;

        let mut referenced = BTreeSet::<AssetId>::new();
        for id in self.initial_checkpoint.referenced_assets() {
            referenced.insert(id.clone());
        }
        for fr in &self.frames {
            for cmd in &fr.commands {
                for id in cmd.referenced_assets() {
                    referenced.insert(id.clone());
                }
            }
            if let Some(ref cp) = fr.checkpoint {
                for id in cp.referenced_assets() {
                    referenced.insert(id.clone());
                }
            }
        }

        for id in referenced {
            if let Some(payload) = self.assets.get(&id) {
                let rec = JsonlRecord::Asset {
                    id,
                    payload: payload.clone(),
                };
                serde_json::to_writer(&mut gz, &rec)
                    .map_err(|e| format!("Asset書き込み失敗: {e}"))?;
                gz.write_all(b"\n")
                    .map_err(|e| format!("改行書き込み失敗: {e}"))?;
            }
        }

        for fr in &self.frames {
            let rec = JsonlRecord::Frame(fr.clone());
            serde_json::to_writer(&mut gz, &rec)
                .map_err(|e| format!("Frame {} 書き込み失敗: {e}", fr.frame_index))?;
            gz.write_all(b"\n")
                .map_err(|e| format!("改行書き込み失敗: {e}"))?;
        }

        gz.finish()
            .map_err(|e| format!("gzipフラッシュ失敗: {e}"))?;
        Ok(file_path.to_string_lossy().to_string())
    }
}

/// リプレイ時の条件上書きオプション (audit-cache 等の A/B 比較用)
#[derive(Clone, Debug, Default)]
pub struct ReplayOverrides {
    pub force_pair_cache: Option<bool>,
}

impl ReplayOverrides {
    pub fn apply_to_config(&self, cfg: &mut SimConfig) {
        if let Some(v) = self.force_pair_cache {
            cfg.enable_pair_cache = v;
            if v {
                cfg.self_collision_algorithm = 1;
            } else if cfg.self_collision_algorithm == 1 {
                cfg.self_collision_algorithm = 0;
            }
        }
    }
}

/// Rust側統一リプレイセッション
pub struct ReplaySession {
    pub log: DebugLogData,
    pub sim: Option<GpuClothSimulator>,
    pub overrides: ReplayOverrides,
}

impl ReplaySession {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let log = DebugLogData::from_file(path)?;
        Ok(Self::from_log(log))
    }

    pub fn from_log(log: DebugLogData) -> Self {
        Self {
            log,
            sim: None,
            overrides: ReplayOverrides::default(),
        }
    }

    /// 指定フレーム (None=initial_checkpoint, Some(k)=Frame[k].checkpoint) からシミュレータを初期化・復元する
    pub fn initialize_at_frame(
        &mut self,
        ctx: Arc<GpuContext>,
        frame_idx: Option<u32>,
        overrides: ReplayOverrides,
    ) -> Result<SimCheckpoint, String> {
        let mut cp = match frame_idx {
            None => self.log.initial_checkpoint.clone(),
            Some(idx) => {
                let fr = self
                    .log
                    .frame_by_index(idx)
                    .ok_or_else(|| format!("開始フレーム {idx} がログに存在しません"))?;
                match &fr.checkpoint {
                    Some(c) => c.clone(),
                    None => {
                        let near = self.log.nearest_full_frame(idx);
                        let hint = near
                            .map(|n| format!(" (近傍フル: Frame {n})"))
                            .unwrap_or_default();
                        return Err(format!(
                            "開始フレーム {idx} はスタブ (チェックポイントなし) のため復元できません{hint}。フル保存フレームを開始点にするか、full_stride=1 で記録してください"
                        ));
                    }
                }
            }
        };

        let mut spec = self.log.init_spec.clone();
        overrides.apply_to_config(&mut spec.initial_config);
        overrides.apply_to_config(&mut cp.config);

        let mut sim = GpuClothSimulator::from_init_spec(ctx, &spec);
        sim.restore_checkpoint(&cp, &self.log.assets)?;

        self.sim = Some(sim);
        self.overrides = overrides;
        Ok(cp)
    }

    fn execute_command_with_overrides(
        sim: &mut GpuClothSimulator,
        cmd: &SimCommand,
        assets: &AssetStore,
        overrides: &ReplayOverrides,
    ) -> Result<(), String> {
        match cmd {
            SimCommand::ApplyConfig { config } if overrides.force_pair_cache.is_some() => {
                let mut patched = config.clone();
                overrides.apply_to_config(&mut patched);
                sim.execute_with_assets(&SimCommand::ApplyConfig { config: patched }, assets)
            }
            other => sim.execute_with_assets(other, assets),
        }
    }

    /// 指定フレームのコマンド列をそのまま順番に実行する
    pub fn step_frame(&mut self, target_frame_idx: u32) -> Result<(), String> {
        let sim = self
            .sim
            .as_mut()
            .ok_or_else(|| "ReplaySession のシミュレータが未初期化です".to_string())?;
        let fr = self
            .log
            .frame_by_index(target_frame_idx)
            .ok_or_else(|| format!("フレーム {target_frame_idx} がログに存在しません"))?;
        for cmd in &fr.commands {
            Self::execute_command_with_overrides(sim, cmd, &self.log.assets, &self.overrides)?;
        }
        Ok(())
    }

    /// サブステップ顕微鏡解析用: 指定フレームの末尾 Step 手前までのコマンドをすべて適用し、(dt, actual_substeps) を返す
    pub fn prepare_frame_before_step(&mut self, target_frame_idx: u32) -> Result<(f32, u32), String> {
        let sim = self
            .sim
            .as_mut()
            .ok_or_else(|| "ReplaySession のシミュレータが未初期化です".to_string())?;
        let fr = self
            .log
            .frame_by_index(target_frame_idx)
            .ok_or_else(|| format!("フレーム {target_frame_idx} がログに存在しません"))?;

        let step_pos = fr
            .commands
            .iter()
            .rposition(|c| {
                matches!(
                    c,
                    SimCommand::Step { .. }
                        | SimCommand::StepSingleSubstep { .. }
                        | SimCommand::InstantDrape { .. }
                )
            })
            .ok_or_else(|| {
                format!("フレーム {target_frame_idx} に時間発展コマンド (Step 等) が含まれていません")
            })?;

        for cmd in &fr.commands[..step_pos] {
            Self::execute_command_with_overrides(sim, cmd, &self.log.assets, &self.overrides)?;
        }

        match &fr.commands[step_pos] {
            SimCommand::Step {
                dt,
                substeps,
                solver_iterations,
            } => {
                if let Some(iters) = solver_iterations {
                    sim.set_solver_iterations_raw(*iters);
                }
                let actual_substeps = sim.compute_effective_substeps(*dt, *substeps);
                let _ = sim.compute_effective_iterations(actual_substeps);
                Ok((*dt, actual_substeps))
            }
            SimCommand::StepSingleSubstep { dt_sub } => Ok((*dt_sub, 1)),
            SimCommand::InstantDrape { total_substeps, .. } => {
                let dt = (*total_substeps as f32) * 0.001666667;
                Ok((dt, *total_substeps))
            }
            _ => unreachable!(),
        }
    }

    /// サブステップ顕微鏡解析用: 記録に触れず単一サブステップを実行する
    pub fn step_single_substep(&mut self, dt_sub: f32) -> Result<(), String> {
        let sim = self
            .sim
            .as_mut()
            .ok_or_else(|| "ReplaySession のシミュレータが未初期化です".to_string())?;
        sim.step_single_substep_raw(dt_sub);
        Ok(())
    }
}

/// 指定フレーム区間 [start_frame, end_frame] を自己完結の v4 ログとして切り出す
pub fn slice_debug_log(
    src_path: &Path,
    start_frame: u32,
    end_frame: u32,
    out_path: &Path,
) -> Result<usize, String> {
    let mut log = DebugLogData::from_file(src_path)?;
    let first_pos = log
        .frames
        .iter()
        .position(|f| f.frame_index >= start_frame && f.frame_index <= end_frame)
        .ok_or_else(|| {
            format!("指定範囲 [{start_frame}, {end_frame}] に該当するフレームがありません")
        })?;

    let sliced_frames: Vec<FrameRecord> = log
        .frames
        .iter()
        .filter(|f| f.frame_index >= start_frame && f.frame_index <= end_frame)
        .cloned()
        .collect();

    let new_initial_checkpoint = if first_pos == 0 {
        log.initial_checkpoint.clone()
    } else if let Some(ref cp) = log.frames[first_pos - 1].checkpoint {
        cp.clone()
    } else {
        // 直前フレームがスタブの場合は直近のフルチェックポイントから再構成する
        let prev_idx = log.frames[first_pos - 1].frame_index;
        let anchor_pos = (0..first_pos)
            .rev()
            .find(|&i| log.frames[i].checkpoint.is_some());
        let ctx = GpuContext::get_or_init()
            .map_err(|e| format!("スパース区間のslice用GPU初期化失敗: {e}"))?;
        let mut session = ReplaySession::from_log(log.clone());
        let start_pos = match anchor_pos {
            Some(apos) => {
                let aidx = log.frames[apos].frame_index;
                session.initialize_at_frame(ctx, Some(aidx), ReplayOverrides::default())?;
                apos + 1
            }
            None => {
                session.initialize_at_frame(ctx, None, ReplayOverrides::default())?;
                0
            }
        };
        for pos in start_pos..first_pos {
            let fidx = session.log.frames[pos].frame_index;
            session.step_frame(fidx)?;
        }
        let sim = session
            .sim
            .as_ref()
            .ok_or_else(|| "slice用シミュレータが未初期化です".to_string())?;
        sim.capture_checkpoint(prev_idx, &mut log.assets)
    };

    let sliced_log = DebugLogData {
        version: log.version,
        created_at: log.created_at,
        init_spec: log.init_spec,
        initial_checkpoint: new_initial_checkpoint,
        mesh_edges: log.mesh_edges,
        initial_rest_lengths: log.initial_rest_lengths,
        assets: log.assets,
        frames: sliced_frames,
        index_map: HashMap::new(),
    };
    let count = sliced_log.frames.len();
    sliced_log.save_to_file(out_path)?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::ClothMesh;

    fn get_test_context() -> Option<Arc<GpuContext>> {
        match GpuContext::get_or_init() {
            Ok(c) => Some(c),
            Err(_) => None,
        }
    }

    #[test]
    fn test_replay_session_from_start_mid_and_slice() {
        let ctx = match get_test_context() {
            Some(c) => c,
            None => return,
        };

        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let edges = vec![[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]];
        let faces = vec![[0, 1, 2], [0, 2, 3]];
        let inv_masses = vec![0.0, 1.0, 1.0, 0.0];
        let mesh = ClothMesh::from_raw(
            &positions,
            &edges,
            Some(&faces),
            Some(&inv_masses),
            None,
            None,
            None,
            0,
            0.005,
            1000.0,
            1000.0,
            500.0,
            10.0,
            1.0,
            None,
            None,
        );

        let mut sim = GpuClothSimulator::new(Arc::clone(&ctx), mesh);
        sim.set_enable_self_collision(false);
        sim.start_debug_recording("ReplayTest", Some(32));

        for f in 0..6u32 {
            if f == 2 {
                sim.set_gravity(0.0, 0.0, -4.0);
                sim.set_pin_target(1, [1.0, 0.0, -0.05], 1.0);
            }
            if f == 4 {
                sim.release_pin(1);
                sim.set_vertex_inv_masses(&[2], &[2.0]);
            }
            sim.step(1.0 / 60.0, 4);
        }

        let tmp = std::env::temp_dir().join("taremin_rust_replay_test.jsonl.gz");
        let tmp_slice = std::env::temp_dir().join("taremin_rust_replay_slice.jsonl.gz");
        sim.save_debug_recording(tmp.to_str().unwrap()).unwrap();

        let log = DebugLogData::from_file(&tmp).unwrap();
        assert_eq!(log.frames.len(), 6);

        // 1. 先頭 (initial_checkpoint) から通しリプレイ
        let mut session = ReplaySession::from_log(log.clone());
        session
            .initialize_at_frame(Arc::clone(&ctx), None, ReplayOverrides::default())
            .unwrap();
        for f in 0..6u32 {
            session.step_frame(f).unwrap();
            let actual: Vec<[f32; 3]> = session
                .sim
                .as_ref()
                .unwrap()
                .read_vertices()
                .into_iter()
                .map(|v| v.position)
                .collect();
            let expected = &log.frames[f as usize].checkpoint.as_ref().unwrap().positions;
            for (a, e) in actual.iter().zip(expected.iter()) {
                for k in 0..3 {
                    assert!(
                        (a[k] - e[k]).abs() <= 1e-5,
                        "frame {f} mismatch: actual={a:?} expected={e:?}"
                    );
                }
            }
        }

        // 2. 途中 (Frame 2) からのリプレイ
        let mut mid = ReplaySession::from_log(log.clone());
        mid.initialize_at_frame(Arc::clone(&ctx), Some(2), ReplayOverrides::default())
            .unwrap();
        for f in 3..6u32 {
            mid.step_frame(f).unwrap();
            let actual: Vec<[f32; 3]> = mid
                .sim
                .as_ref()
                .unwrap()
                .read_vertices()
                .into_iter()
                .map(|v| v.position)
                .collect();
            let expected = &log.frames[f as usize].checkpoint.as_ref().unwrap().positions;
            for (a, e) in actual.iter().zip(expected.iter()) {
                for k in 0..3 {
                    assert!((a[k] - e[k]).abs() <= 1e-5);
                }
            }
        }

        // 3. slice_debug_log (3..=5) からのリプレイ
        let count = slice_debug_log(&tmp, 3, 5, &tmp_slice).unwrap();
        assert_eq!(count, 3);
        let mut sliced_session = ReplaySession::from_file(&tmp_slice).unwrap();
        sliced_session
            .initialize_at_frame(Arc::clone(&ctx), None, ReplayOverrides::default())
            .unwrap();
        for f in 3..=5u32 {
            sliced_session.step_frame(f).unwrap();
            let actual: Vec<[f32; 3]> = sliced_session
                .sim
                .as_ref()
                .unwrap()
                .read_vertices()
                .into_iter()
                .map(|v| v.position)
                .collect();
            let expected = &log.frames[f as usize].checkpoint.as_ref().unwrap().positions;
            for (a, e) in actual.iter().zip(expected.iter()) {
                for k in 0..3 {
                    assert!((a[k] - e[k]).abs() <= 1e-5);
                }
            }
        }

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&tmp_slice);
    }
}
