use std::sync::Arc;

use base64::Engine;

use crate::context::GpuContext;
use crate::debug_recorder::hash_serializable;
use crate::mesh::{ClothMesh, GpuCollider, GpuMeshTriangle};
use crate::replay_types::{
    AssetPayload, AssetStore, BoneFrameState, CheckpointAssetCache, EdgeStiffnessRecord,
    ElasticScaleRecord, PinRecord, PrimitiveColliderRecord, SimCheckpoint, SimCommand,
    SimDynamicState, SimInitSpec,
};
use crate::simulation::types::{GpuBoneInfo, GpuBoneTransform};
use crate::simulation::GpuClothSimulator;

impl GpuClothSimulator {
    /// 構築時に入力された元メッシュ辺順序 (original_edge_to_constraint と同順) を復元する
    pub(crate) fn input_order_edges(&self) -> Vec<[u32; 2]> {
        self.original_edge_to_constraint
            .iter()
            .map(|&c_idx| {
                if c_idx != usize::MAX && c_idx < self.distance_constraints.len() {
                    let dc = &self.distance_constraints[c_idx];
                    [dc.v0, dc.v1]
                } else {
                    [0, 0]
                }
            })
            .collect()
    }

    /// 現在のシミュレーション構築仕様 (SimInitSpec) を生成する
    pub fn build_init_spec(&self, object_name: &str) -> SimInitSpec {
        SimInitSpec {
            object_name: object_name.to_string(),
            positions: self.initial_vertices.iter().map(|v| v.position).collect(),
            edges: self.input_order_edges(),
            faces: self.mesh_faces.clone(),
            inv_masses: self.initial_vertices.iter().map(|v| v.inv_mass).collect(),
            sewing_springs: self
                .sewing_constraints
                .iter()
                .map(|sc| [sc.v0, sc.v1])
                .collect(),
            layer_ids: self.initial_vertices.iter().map(|v| v.layer_id).collect(),
            thicknesses: self.initial_vertices.iter().map(|v| v.thickness).collect(),
            default_layer_id: self.default_layer_id,
            default_thickness: self.default_thickness,
            enable_coarse_constraints: self.enable_coarse_constraints,
            initial_config: self.export_config(),
        }
    }

    /// SimInitSpec から完全に同一トポロジー・同一初期設定のシミュレータを構築する
    pub fn from_init_spec(context: Arc<GpuContext>, spec: &SimInitSpec) -> Self {
        let faces_opt = if spec.faces.is_empty() {
            None
        } else {
            Some(spec.faces.as_slice())
        };
        let inv_opt = if spec.inv_masses.len() == spec.positions.len() {
            Some(spec.inv_masses.as_slice())
        } else {
            None
        };
        let sew_opt = if spec.sewing_springs.is_empty() {
            None
        } else {
            Some(spec.sewing_springs.as_slice())
        };
        let layer_opt = if spec.layer_ids.len() == spec.positions.len() {
            Some(spec.layer_ids.as_slice())
        } else {
            None
        };
        let thick_opt = if spec.thicknesses.len() == spec.positions.len() {
            Some(spec.thicknesses.as_slice())
        } else {
            None
        };

        let cfg = &spec.initial_config;
        let mesh = ClothMesh::from_raw_with_opts(
            &spec.positions,
            &spec.edges,
            faces_opt,
            inv_opt,
            sew_opt,
            layer_opt,
            thick_opt,
            spec.default_layer_id,
            spec.default_thickness,
            cfg.tension_stiffness,
            cfg.compression_stiffness,
            cfg.shear_stiffness,
            cfg.bending_stiffness,
            cfg.sewing_shrink_speed,
            Some(cfg.sewing_stiffness),
            Some(cfg.enable_sewing_lock),
            spec.enable_coarse_constraints,
        );

        let mut sim =
            GpuClothSimulator::with_options(context, mesh, cfg.workgroup_size, cfg.solver_mode);
        sim.default_layer_id = spec.default_layer_id;
        sim.default_thickness = spec.default_thickness;
        sim.enable_coarse_constraints = spec.enable_coarse_constraints;
        sim.apply_config_raw(cfg);
        sim
    }

    /// 現在の非1.0辺自然長スケール一覧を取得する (入力元辺インデックス順)
    pub(crate) fn current_elastic_scales_sparse(&self) -> Vec<ElasticScaleRecord> {
        if self.distance_constraints.len() != self.initial_distance_rest_lengths.len() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (edge_idx, &c_idx) in self.original_edge_to_constraint.iter().enumerate() {
            if c_idx != usize::MAX && c_idx < self.distance_constraints.len() {
                let base = self.initial_distance_rest_lengths[c_idx];
                if base > 1e-9 {
                    let scale = self.distance_constraints[c_idx].rest_length / base;
                    if (scale - 1.0).abs() > 1e-5 {
                        out.push(ElasticScaleRecord {
                            edge_idx: edge_idx as u32,
                            scale,
                        });
                    }
                }
            }
        }
        out
    }

    /// 現在の非1.0辺剛性倍率一覧を取得する (入力元辺インデックス順)
    pub(crate) fn current_edge_stiffness_multipliers_sparse(&self) -> Vec<EdgeStiffnessRecord> {
        let mut out = Vec::new();
        for (edge_idx, &c_idx) in self.original_edge_to_constraint.iter().enumerate() {
            if c_idx != usize::MAX && c_idx < self.edge_stiffness_multipliers.len() {
                let mult = self.edge_stiffness_multipliers[c_idx];
                if (mult - 1.0).abs() > 1e-6 {
                    out.push(EdgeStiffnessRecord {
                        edge_idx: edge_idx as u32,
                        multiplier: mult,
                    });
                }
            }
        }
        out
    }

    pub(crate) fn pin_records(&self) -> Vec<PinRecord> {
        let mut pins: Vec<PinRecord> = self
            .dynamic_pins
            .values()
            .map(|p| PinRecord {
                vertex_idx: p.vertex_idx,
                target_pos: p.target_pos,
                weight: p.weight,
            })
            .collect();
        pins.sort_by_key(|p| p.vertex_idx);
        pins
    }

    pub(crate) fn primitive_collider_records(&self) -> Vec<PrimitiveColliderRecord> {
        self.colliders
            .iter()
            .map(|c| match c.collider_type {
                0 => PrimitiveColliderRecord::Sphere {
                    center: c.point_a,
                    radius: c.radius,
                    friction: c.friction,
                    restitution: c.restitution,
                },
                1 => PrimitiveColliderRecord::Capsule {
                    point_a: c.point_a,
                    point_b: c.point_b,
                    radius: c.radius,
                    friction: c.friction,
                    restitution: c.restitution,
                },
                2 => PrimitiveColliderRecord::Plane {
                    point: c.point_a,
                    normal: c.point_b,
                    friction: c.friction,
                    restitution: c.restitution,
                },
                _ => PrimitiveColliderRecord::Sphere {
                    center: c.point_a,
                    radius: c.radius,
                    friction: c.friction,
                    restitution: c.restitution,
                },
            })
            .collect()
    }

    /// ステップを跨ぐ CPU 側内部状態を取得する
    pub fn capture_dynamic_state(&self) -> SimDynamicState {
        SimDynamicState {
            cloth_thickness: self.cloth_thickness,
            mesh_char_len: self.mesh_char_len,
            enable_collider_cluster_culling: self.enable_collider_cluster_culling,
            enable_single_sided_recovery: self.enable_single_sided_recovery,
            collider_sweep_margin_offset: self.collider_sweep_margin_offset,
            enable_dynamic_bone_sdf: self.enable_dynamic_bone_sdf,
            dynamic_sdf_update_interval: self.dynamic_sdf_update_interval,
            dynamic_sdf_frame_counter: self.dynamic_sdf_frame_counter,
            dynamic_sdf_initial_baked: self.dynamic_sdf_initial_baked,
            active_dirty_bone_indices: self.active_dirty_bone_indices.clone(),
            enable_wrinkle_field: self.enable_wrinkle_field,
            wrinkle_field_params: self.wrinkle_field_params,
            edge_rest_length_scales: self.current_elastic_scales_sparse(),
            edge_stiffness_multipliers: self.current_edge_stiffness_multipliers_sparse(),
            inv_masses: self.original_inv_masses.clone(),
            sewing_priority_latched: self.sewing_priority_latched,
            sewing_priority_frame: self.sewing_priority_frame,
            sewing_priority_ramp_t: self.sewing_priority_ramp_t,
            sewing_priority_ratio: self.sewing_priority_ratio,
            effective_substeps: self.effective_substeps,
            effective_solver_iterations: self.effective_solver_iterations,
            last_step_max_displacement: self.last_step_max_displacement,
            last_step_effective_displacement: self.last_step_effective_displacement,
            last_step_max_strain: self.last_step_max_strain,
            pending_external_displacement: self.pending_external_displacement,
            prev_step_positions: if self.enable_adaptive_substep {
                Some(self.prev_step_positions.clone())
            } else {
                None
            },
        }
    }

    /// ステップを跨ぐ CPU 側内部状態を復元する (GPUバッファにも反映)
    pub fn restore_dynamic_state(&mut self, st: &SimDynamicState) {
        self.cloth_thickness = st.cloth_thickness;
        self.mesh_char_len = st.mesh_char_len;
        self.set_collider_options_raw(
            st.enable_collider_cluster_culling,
            st.enable_single_sided_recovery,
            st.collider_sweep_margin_offset,
        );

        self.dynamic_sdf_update_interval = st.dynamic_sdf_update_interval.max(1);
        self.dynamic_sdf_frame_counter = st.dynamic_sdf_frame_counter;
        self.dynamic_sdf_initial_baked = st.dynamic_sdf_initial_baked;
        self.active_dirty_bone_indices = st.active_dirty_bone_indices.clone();
        self.enable_dynamic_bone_sdf =
            st.enable_dynamic_bone_sdf && self.dynamic_sdf_setup.is_some();

        self.set_enable_wrinkle_field_raw(st.enable_wrinkle_field);
        self.set_wrinkle_field_params_raw(&st.wrinkle_field_params);

        if st.inv_masses.len() == self.num_vertices as usize {
            self.original_inv_masses = st.inv_masses.clone();
        }

        self.reset_edge_rest_lengths_raw();
        if !st.edge_rest_length_scales.is_empty() {
            let idx: Vec<u32> = st.edge_rest_length_scales.iter().map(|e| e.edge_idx).collect();
            let sc: Vec<f32> = st.edge_rest_length_scales.iter().map(|e| e.scale).collect();
            self.set_edge_rest_length_scales_raw(&idx, &sc);
        }

        self.reset_edge_stiffness_multipliers_raw();
        if !st.edge_stiffness_multipliers.is_empty() {
            let idx: Vec<u32> = st
                .edge_stiffness_multipliers
                .iter()
                .map(|e| e.edge_idx)
                .collect();
            let mult: Vec<f32> = st
                .edge_stiffness_multipliers
                .iter()
                .map(|e| e.multiplier)
                .collect();
            self.set_edge_stiffness_multipliers_raw(&idx, &mult);
        }

        self.set_sewing_priority_state_raw(
            st.sewing_priority_latched,
            st.sewing_priority_frame,
            st.sewing_priority_ramp_t,
            st.sewing_priority_ratio,
        );

        self.effective_substeps = st.effective_substeps;
        self.effective_solver_iterations = st.effective_solver_iterations;
        self.last_step_max_displacement = st.last_step_max_displacement;
        self.last_step_effective_displacement = st.last_step_effective_displacement;
        self.last_step_max_strain = st.last_step_max_strain;
        self.pending_external_displacement = st.pending_external_displacement;
        if let Some(ref prev) = st.prev_step_positions {
            if prev.len() == self.num_vertices as usize {
                self.prev_step_positions = prev.clone();
            }
        }
    }

    /// 既知の頂点位置・速度を用いて完全チェックポイントを構築する (GPU頂点リードバック重複と静的テクスチャ再読込を回避)
    pub fn capture_checkpoint_with_verts(
        &self,
        frame_index: u32,
        positions: Vec<[f32; 3]>,
        velocities: Vec<[f32; 3]>,
        assets: &mut AssetStore,
        mut cache: Option<&mut CheckpointAssetCache>,
    ) -> SimCheckpoint {
        let mesh_collider_asset = if !self.mesh_triangles.is_empty() {
            Some(assets.insert_mesh_collider_from_gpu(&self.mesh_triangles))
        } else {
            None
        };

        let dynamic_bone_sdf_asset = if let Some(setup) = self.dynamic_sdf_setup.as_ref() {
            let cached_id = cache.as_deref().and_then(|c| {
                c.dynamic_bone_sdf.as_ref().and_then(|(gen, id)| {
                    if *gen == self.dynamic_bone_sdf_generation && assets.get(id).is_some() {
                        Some(id.clone())
                    } else {
                        None
                    }
                })
            });
            if let Some(id) = cached_id {
                Some(id)
            } else {
                let id = assets.insert_dynamic_bone_sdf_setup(setup.clone());
                if let Some(c) = cache.as_deref_mut() {
                    c.dynamic_bone_sdf = Some((self.dynamic_bone_sdf_generation, id.clone()));
                }
                Some(id)
            }
        } else {
            None
        };

        // 動的 BONE_SDF の場合は DynamicBoneSdfSetup + bone_transforms から再ベイク可能なため
        // 毎フレームの 64MB 3Dテクスチャ GPU Readback・base64 保存を省略する
        let bone_sdf_asset = if self.dynamic_sdf_setup.is_some() {
            None
        } else if let Some((w, h, d)) = self.bone_sdf_dims() {
            let cached_id = cache.as_deref().and_then(|c| {
                c.static_bone_sdf.as_ref().and_then(|(gen, id)| {
                    if *gen == self.static_bone_sdf_generation && assets.get(id).is_some() {
                        Some(id.clone())
                    } else {
                        None
                    }
                })
            });
            if let Some(id) = cached_id {
                Some(id)
            } else {
                self.read_bone_sdf_texture().map(|bytes| {
                    let id = assets.insert_bone_sdf_texture(w, h, d, &bytes, self.bone_infos_flat());
                    if let Some(c) = cache.as_deref_mut() {
                        c.static_bone_sdf = Some((self.static_bone_sdf_generation, id.clone()));
                    }
                    id
                })
            }
        } else {
            None
        };

        let bone_transforms = if self.enable_bone_sdf && !self.bone_transforms.is_empty() {
            let (world, inv_world) = self.bone_transforms_snapshot();
            Some(BoneFrameState { world, inv_world })
        } else {
            None
        };

        let wrinkle_texture_asset = if let Some(snap) = self.wrinkle_texture_snapshot.as_ref() {
            let cached_id = cache.as_deref().and_then(|c| {
                c.wrinkle_texture.as_ref().and_then(|(gen, id)| {
                    if *gen == self.wrinkle_texture_generation && assets.get(id).is_some() {
                        Some(id.clone())
                    } else {
                        None
                    }
                })
            });
            if let Some(id) = cached_id {
                Some(id)
            } else {
                let id = assets.insert_wrinkle_texture_2d(
                    snap.width,
                    snap.height,
                    &snap.rgba_bytes,
                    snap.z_range,
                    snap.r_range,
                );
                if let Some(c) = cache.as_deref_mut() {
                    c.wrinkle_texture = Some((self.wrinkle_texture_generation, id.clone()));
                }
                Some(id)
            }
        } else {
            None
        };

        let sewing_rest_lengths = if self.num_sewing_constraints > 0 {
            let rests = self.read_sewing_current_rest_lengths();
            if rests.len() == self.num_sewing_constraints as usize {
                Some(rests)
            } else {
                None
            }
        } else {
            None
        };

        SimCheckpoint {
            frame_index,
            positions,
            velocities,
            config: self.export_config(),
            dynamic_state: self.capture_dynamic_state(),
            sewing_rest_lengths,
            pins: self.pin_records(),
            primitive_colliders: self.primitive_collider_records(),
            mesh_collider_asset,
            bone_sdf_asset,
            dynamic_bone_sdf_asset,
            bone_transforms,
            wrinkle_texture_asset,
        }
    }

    /// 現在のシミュレーション状態から完全チェックポイントを取得する
    pub fn capture_checkpoint(&self, frame_index: u32, assets: &mut AssetStore) -> SimCheckpoint {
        self.capture_checkpoint_cached(frame_index, assets, None)
    }

    pub(crate) fn capture_checkpoint_cached(
        &self,
        frame_index: u32,
        assets: &mut AssetStore,
        cache: Option<&mut CheckpointAssetCache>,
    ) -> SimCheckpoint {
        let verts = self.read_vertices();
        let mut positions = Vec::with_capacity(verts.len());
        let mut velocities = Vec::with_capacity(verts.len());
        for v in &verts {
            positions.push(v.position);
            velocities.push(v.velocity);
        }
        self.capture_checkpoint_with_verts(frame_index, positions, velocities, assets, cache)
    }

    /// チェックポイントから全シミュレーション状態を復元する (GPUバッファ・テクスチャ含む)
    pub fn restore_checkpoint(
        &mut self,
        cp: &SimCheckpoint,
        assets: &AssetStore,
    ) -> Result<(), String> {
        // 1. スカラー設定・内部状態
        self.apply_config_raw(&cp.config);
        self.restore_dynamic_state(&cp.dynamic_state);

        // 2. ピン・頂点位置/速度・縫合自然長
        self.clear_dynamic_pins_raw();
        if !cp.pins.is_empty() {
            let indices: Vec<u32> = cp.pins.iter().map(|p| p.vertex_idx).collect();
            let targets: Vec<[f32; 3]> = cp.pins.iter().map(|p| p.target_pos).collect();
            let weights: Vec<f32> = cp.pins.iter().map(|p| p.weight).collect();
            self.set_pin_targets_batch_raw(&indices, &targets, &weights);
        }
        self.set_positions_and_velocities_raw(&cp.positions, Some(&cp.velocities));
        if let Some(ref rests) = cp.sewing_rest_lengths {
            self.set_sewing_current_rest_lengths_raw(rests);
        }

        // 3. プリミティブ & メッシュコライダー
        self.colliders.clear();
        for p in &cp.primitive_colliders {
            self.colliders.push(primitive_to_gpu_collider(p));
        }
        self.mesh_triangles.clear();
        if let Some(ref mesh_id) = cp.mesh_collider_asset {
            self.mesh_triangles = decode_mesh_collider_asset(mesh_id, assets)?;
        }
        self.upload_colliders();

        // 4. ボーンSDF (静的・動的)
        if let Some(ref dyn_id) = cp.dynamic_bone_sdf_asset {
            let payload = assets
                .get(dyn_id)
                .ok_or_else(|| format!("DynamicBoneSdfSetup アセットが見つかりません: {}", dyn_id.0))?;
            match payload {
                AssetPayload::DynamicBoneSdfSetup { setup } => {
                    self.setup_dynamic_bone_sdf_raw(setup.clone());
                }
                _ => {
                    return Err(format!("アセット種別が不正です (DynamicBoneSdfSetup 期待): {}", dyn_id.0));
                }
            }
            // ベイク済み3Dテクスチャがあればそのまま書き戻し、省略時は現在姿勢から全ボーン再ベイクする
            if let Some(ref bsdf_id) = cp.bone_sdf_asset {
                self.write_bone_sdf_texture_from_asset(bsdf_id, assets)?;
            }
            if let Some(ref bt) = cp.bone_transforms {
                let transforms = bone_state_to_gpu_transforms(bt);
                self.update_bone_transforms_raw(&transforms);
            }
            if cp.bone_sdf_asset.is_none() && cp.dynamic_state.dynamic_sdf_initial_baked {
                self.force_rebake_dynamic_bone_sdf_all();
            }
            // setup_dynamic_bone_sdf_raw がリセットしたカウンタ・フラグを復元値へ戻す
            self.enable_dynamic_bone_sdf =
                cp.dynamic_state.enable_dynamic_bone_sdf && self.dynamic_sdf_setup.is_some();
            self.dynamic_sdf_update_interval = cp.dynamic_state.dynamic_sdf_update_interval.max(1);
            self.dynamic_sdf_frame_counter = cp.dynamic_state.dynamic_sdf_frame_counter;
            self.dynamic_sdf_initial_baked = cp.dynamic_state.dynamic_sdf_initial_baked;
            self.active_dirty_bone_indices = cp.dynamic_state.active_dirty_bone_indices.clone();
        } else if let Some(ref bsdf_id) = cp.bone_sdf_asset {
            self.apply_bone_sdf_asset(bsdf_id, assets)?;
            if let Some(ref bt) = cp.bone_transforms {
                let transforms = bone_state_to_gpu_transforms(bt);
                self.update_bone_transforms_raw(&transforms);
            }
        } else {
            self.clear_bone_sdf_colliders_raw();
        }

        // 5. ドレープガイド (Wrinkle 2D テクスチャ)
        if let Some(ref wr_id) = cp.wrinkle_texture_asset {
            self.apply_wrinkle_texture_asset(wr_id, assets)?;
        } else {
            self.set_wrinkle_field_texture_2d_raw(0, 0, &[], 0.0, 0.0, 0.0, 0.0);
        }
        // Wrinkle の enabled / params は最終状態で上書きして一致させる
        self.set_enable_wrinkle_field_raw(cp.dynamic_state.enable_wrinkle_field);
        self.set_wrinkle_field_params_raw(&cp.dynamic_state.wrinkle_field_params);

        self.pending_config_dirty = false;
        self.pending_pins_dirty = false;
        self.pending_colliders_dirty = false;
        self.pending_bone_transforms_dirty = false;
        Ok(())
    }

    /// 遅延合算されていた入力 (Config / Pins / Colliders / BoneTransforms) をコマンド列へ確定出力する
    pub(crate) fn flush_pending_inputs(&mut self) {
        if !self.debug_recorder.is_recording() {
            self.pending_config_dirty = false;
            self.pending_pins_dirty = false;
            self.pending_colliders_dirty = false;
            self.pending_bone_transforms_dirty = false;
            return;
        }
        if self.pending_config_dirty {
            self.pending_config_dirty = false;
            let cfg = self.export_config();
            self.debug_recorder.note_config_if_changed(&cfg);
        }
        if self.pending_pins_dirty {
            self.pending_pins_dirty = false;
            let pins = self.pin_records();
            self.debug_recorder.note_pins_if_changed(&pins);
        }
        if self.pending_colliders_dirty {
            self.pending_colliders_dirty = false;
            let prims = self.primitive_collider_records();
            let mesh_asset = if !self.mesh_triangles.is_empty() {
                Some(
                    self.debug_recorder
                        .assets
                        .insert_mesh_collider_from_gpu(&self.mesh_triangles),
                )
            } else {
                None
            };
            self.debug_recorder
                .note_colliders_if_changed(&prims, mesh_asset);
        }
        if self.pending_bone_transforms_dirty {
            self.pending_bone_transforms_dirty = false;
            if self.enable_bone_sdf && !self.bone_transforms.is_empty() {
                let (world, inv_world) = self.bone_transforms_snapshot();
                let dirty = self.active_dirty_bone_indices.clone();
                self.debug_recorder
                    .note_bone_transforms_if_changed(&world, &inv_world, &dirty);
            }
        }
    }

    /// シミュレータ状態を変更する単一コマンドを実行する (記録ON時は自動記録)
    pub fn execute(&mut self, cmd: SimCommand) -> Result<(), String> {
        match cmd {
            SimCommand::Step {
                dt,
                substeps,
                solver_iterations,
            } => {
                if let Some(iters) = solver_iterations {
                    self.set_solver_iterations(iters);
                }
                self.step(dt, substeps);
            }
            SimCommand::StepSingleSubstep { dt_sub } => {
                self.step_single_substep(dt_sub);
            }
            SimCommand::InstantDrape {
                total_substeps,
                drape_damping,
            } => {
                self.instant_drape(total_substeps, drape_damping);
            }
            SimCommand::Reset => {
                self.reset();
            }
            other => {
                self.flush_pending_inputs();
                let tmp_assets = std::mem::take(&mut self.debug_recorder.assets);
                let exec_res = self.execute_raw(&other, Some(&tmp_assets));
                self.debug_recorder.assets = tmp_assets;
                exec_res?;

                if self.debug_recorder.is_recording() {
                    match &other {
                        SimCommand::ApplyConfig { config } => {
                            self.debug_recorder.note_config_if_changed(config);
                        }
                        SimCommand::SetPins { pins } => {
                            self.debug_recorder.note_pins_if_changed(pins);
                        }
                        SimCommand::SetPrimitiveColliders { .. }
                        | SimCommand::SetMeshCollider { .. }
                        | SimCommand::ClearColliders => {
                            let prims = self.primitive_collider_records();
                            let mesh_asset = if !self.mesh_triangles.is_empty() {
                                Some(
                                    self.debug_recorder
                                        .assets
                                        .insert_mesh_collider_from_gpu(&self.mesh_triangles),
                                )
                            } else {
                                None
                            };
                            self.debug_recorder
                                .note_colliders_if_changed(&prims, mesh_asset);
                        }
                        SimCommand::SetBoneSdf { asset_id } => {
                            self.debug_recorder.asset_cache.static_bone_sdf =
                                Some((self.static_bone_sdf_generation, asset_id.clone()));
                            self.debug_recorder.asset_cache.dynamic_bone_sdf = None;
                            self.debug_recorder.push_command(other);
                            let (world, inv_world) = self.bone_transforms_snapshot();
                            self.debug_recorder.sync_bone_transforms_snapshot(
                                &world,
                                &inv_world,
                                &self.active_dirty_bone_indices,
                            );
                        }
                        SimCommand::SetupDynamicBoneSdf { asset_id } => {
                            self.debug_recorder.asset_cache.dynamic_bone_sdf =
                                Some((self.dynamic_bone_sdf_generation, asset_id.clone()));
                            self.debug_recorder.asset_cache.static_bone_sdf = None;
                            self.debug_recorder.push_command(other);
                            let (world, inv_world) = self.bone_transforms_snapshot();
                            self.debug_recorder.sync_bone_transforms_snapshot(
                                &world,
                                &inv_world,
                                &self.active_dirty_bone_indices,
                            );
                        }
                        SimCommand::UpdateBoneTransforms {
                            world,
                            inv_world,
                            dirty_bones,
                        } => {
                            self.debug_recorder.note_bone_transforms_if_changed(
                                world,
                                inv_world,
                                dirty_bones,
                            );
                        }
                        SimCommand::ClearBoneSdf => {
                            self.debug_recorder.asset_cache.static_bone_sdf = None;
                            self.debug_recorder.asset_cache.dynamic_bone_sdf = None;
                            self.debug_recorder.push_command(other);
                            self.debug_recorder.sync_bone_sdf_cleared();
                        }
                        SimCommand::SetWrinkleFieldTexture2d { asset_id } => {
                            self.debug_recorder.asset_cache.wrinkle_texture =
                                Some((self.wrinkle_texture_generation, asset_id.clone()));
                            self.debug_recorder.push_command(other);
                        }
                        SimCommand::ClearWrinkleFieldTexture => {
                            self.debug_recorder.asset_cache.wrinkle_texture = None;
                            self.debug_recorder.push_command(other);
                        }
                        _ => {
                            self.debug_recorder.push_command(other);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// リプレイ用: AssetStore を参照して 1 コマンドを実行する (記録には追記しない)
    pub fn execute_with_assets(
        &mut self,
        cmd: &SimCommand,
        assets: &AssetStore,
    ) -> Result<(), String> {
        self.execute_raw(cmd, Some(assets))
    }

    /// コマンド実処理 (記録に触れない純粋実行パス)
    pub(crate) fn execute_raw(
        &mut self,
        cmd: &SimCommand,
        assets: Option<&AssetStore>,
    ) -> Result<(), String> {
        match cmd {
            SimCommand::ApplyConfig { config } => {
                self.apply_config_raw(config);
                self.pending_config_dirty = false;
            }
            SimCommand::SetThickness { thickness } => {
                self.set_thickness_raw(*thickness);
            }
            SimCommand::SetColliderOptions {
                enable_cluster_culling,
                enable_single_sided_recovery,
                sweep_margin_offset,
            } => {
                self.set_collider_options_raw(
                    *enable_cluster_culling,
                    *enable_single_sided_recovery,
                    *sweep_margin_offset,
                );
            }
            SimCommand::SetPins { pins } => {
                self.clear_dynamic_pins_raw();
                if !pins.is_empty() {
                    let indices: Vec<u32> = pins.iter().map(|p| p.vertex_idx).collect();
                    let targets: Vec<[f32; 3]> = pins.iter().map(|p| p.target_pos).collect();
                    let weights: Vec<f32> = pins.iter().map(|p| p.weight).collect();
                    self.set_pin_targets_batch_raw(&indices, &targets, &weights);
                }
                self.pending_pins_dirty = false;
            }
            SimCommand::SetPrimitiveColliders { colliders } => {
                self.colliders.clear();
                for p in colliders {
                    self.colliders.push(primitive_to_gpu_collider(p));
                }
                self.upload_colliders();
                self.pending_colliders_dirty = false;
            }
            SimCommand::SetMeshCollider { asset_id } => {
                let store = assets.ok_or_else(|| {
                    "SetMeshCollider 実行には AssetStore が必要です".to_string()
                })?;
                let tris = decode_mesh_collider_asset(asset_id, store)?;
                self.set_mesh_triangles_raw(&tris);
                self.pending_colliders_dirty = false;
            }
            SimCommand::ClearColliders => {
                self.clear_colliders_raw();
                self.pending_colliders_dirty = false;
            }
            SimCommand::SetBoneSdf { asset_id } => {
                let store = assets
                    .ok_or_else(|| "SetBoneSdf 実行には AssetStore が必要です".to_string())?;
                self.apply_bone_sdf_asset(asset_id, store)?;
            }
            SimCommand::SetupDynamicBoneSdf { asset_id } => {
                let store = assets.ok_or_else(|| {
                    "SetupDynamicBoneSdf 実行には AssetStore が必要です".to_string()
                })?;
                match store.get(asset_id) {
                    Some(AssetPayload::DynamicBoneSdfSetup { setup }) => {
                        self.setup_dynamic_bone_sdf_raw(setup.clone());
                    }
                    Some(_) => {
                        return Err(format!(
                            "アセット種別が不正です (DynamicBoneSdfSetup 期待): {}",
                            asset_id.0
                        ));
                    }
                    None => {
                        return Err(format!(
                            "DynamicBoneSdfSetup アセットが見つかりません: {}",
                            asset_id.0
                        ));
                    }
                }
            }
            SimCommand::SetDynamicBoneSdfOptions {
                enabled,
                update_interval,
            } => {
                self.set_dynamic_bone_sdf_enabled_raw(*enabled);
                self.set_dynamic_bone_sdf_update_interval_raw(*update_interval);
            }
            SimCommand::UpdateBoneTransforms {
                world,
                inv_world,
                dirty_bones,
            } => {
                self.set_dynamic_bone_sdf_dirty_bones_raw(dirty_bones.clone());
                let count = world.len().min(inv_world.len());
                let mut transforms = Vec::with_capacity(count);
                for i in 0..count {
                    transforms.push(GpuBoneTransform {
                        world_matrix: world[i],
                        inv_world_matrix: inv_world[i],
                    });
                }
                self.update_bone_transforms_raw(&transforms);
                self.pending_bone_transforms_dirty = false;
            }
            SimCommand::ClearBoneSdf => {
                self.clear_bone_sdf_colliders_raw();
            }
            SimCommand::SetWrinkleFieldEnabled { enabled } => {
                self.set_enable_wrinkle_field_raw(*enabled);
            }
            SimCommand::SetWrinkleFieldParams { params } => {
                self.set_wrinkle_field_params_raw(params);
            }
            SimCommand::SetWrinkleFieldTexture2d { asset_id } => {
                let store = assets.ok_or_else(|| {
                    "SetWrinkleFieldTexture2d 実行には AssetStore が必要です".to_string()
                })?;
                self.apply_wrinkle_texture_asset(asset_id, store)?;
            }
            SimCommand::ClearWrinkleFieldTexture => {
                self.set_wrinkle_field_texture_2d_raw(0, 0, &[], 0.0, 0.0, 0.0, 0.0);
            }
            SimCommand::SetEdgeRestLengthScales { entries } => {
                let idx: Vec<u32> = entries.iter().map(|e| e.edge_idx).collect();
                let sc: Vec<f32> = entries.iter().map(|e| e.scale).collect();
                self.set_edge_rest_length_scales_raw(&idx, &sc);
            }
            SimCommand::ResetEdgeRestLengths => {
                self.reset_edge_rest_lengths_raw();
            }
            SimCommand::SetEdgeStiffnessMultipliers { entries } => {
                let idx: Vec<u32> = entries.iter().map(|e| e.edge_idx).collect();
                let mult: Vec<f32> = entries.iter().map(|e| e.multiplier).collect();
                self.set_edge_stiffness_multipliers_raw(&idx, &mult);
            }
            SimCommand::ResetEdgeStiffnessMultipliers => {
                self.reset_edge_stiffness_multipliers_raw();
            }
            SimCommand::SetVertexInvMasses { entries } => {
                let idx: Vec<u32> = entries.iter().map(|e| e.vertex_idx).collect();
                let inv: Vec<f32> = entries.iter().map(|e| e.inv_mass).collect();
                self.set_vertex_inv_masses_raw(&idx, &inv);
            }
            SimCommand::SetSewingPriorityState {
                latched,
                frame,
                ramp_t,
                ratio,
            } => {
                self.set_sewing_priority_state_raw(*latched, *frame, *ramp_t, *ratio);
            }
            SimCommand::SetSewingRestLengths { values } => {
                self.set_sewing_current_rest_lengths_raw(values);
            }
            SimCommand::NoteExternalDisplacement { disp } => {
                self.note_external_displacement_raw(*disp);
            }
            SimCommand::SetPositionsAndVelocities {
                positions,
                velocities,
            } => {
                self.set_positions_and_velocities_raw(positions, velocities.as_deref());
            }
            SimCommand::Step {
                dt,
                substeps,
                solver_iterations,
            } => {
                if let Some(iters) = solver_iterations {
                    self.set_solver_iterations_raw(*iters);
                }
                self.step_raw(*dt, *substeps);
            }
            SimCommand::StepSingleSubstep { dt_sub } => {
                self.step_single_substep_raw(*dt_sub);
            }
            SimCommand::InstantDrape {
                total_substeps,
                drape_damping,
            } => {
                self.instant_drape_raw(*total_substeps, *drape_damping);
            }
            SimCommand::Reset => {
                self.reset_raw();
            }
        }
        Ok(())
    }

    fn apply_bone_sdf_asset(
        &mut self,
        asset_id: &crate::replay_types::AssetId,
        assets: &AssetStore,
    ) -> Result<(), String> {
        let payload = assets
            .get(asset_id)
            .ok_or_else(|| format!("BoneSdfTexture アセットが見つかりません: {}", asset_id.0))?;
        match payload {
            AssetPayload::BoneSdfTexture {
                width,
                height,
                depth,
                rg16f_base64,
                bone_infos,
            } => {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(rg16f_base64)
                    .map_err(|e| format!("BoneSdfTexture base64デコード失敗: {e}"))?;
                let infos = flat_rows_to_gpu_bone_infos(bone_infos);
                self.set_bone_sdf_colliders_raw(*width, *height, *depth, &bytes, &infos);
                Ok(())
            }
            _ => Err(format!(
                "アセット種別が不正です (BoneSdfTexture 期待): {}",
                asset_id.0
            )),
        }
    }

    fn write_bone_sdf_texture_from_asset(
        &mut self,
        asset_id: &crate::replay_types::AssetId,
        assets: &AssetStore,
    ) -> Result<(), String> {
        let payload = assets
            .get(asset_id)
            .ok_or_else(|| format!("BoneSdfTexture アセットが見つかりません: {}", asset_id.0))?;
        match payload {
            AssetPayload::BoneSdfTexture {
                width,
                height,
                depth,
                rg16f_base64,
                bone_infos,
            } => {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(rg16f_base64)
                    .map_err(|e| format!("BoneSdfTexture base64デコード失敗: {e}"))?;
                let expected = (*width as usize) * (*height as usize) * (*depth as usize) * 4;
                if bytes.len() == expected && *width > 0 && *height > 0 && *depth > 0 {
                    let s = self.bone_sdf_texture.size();
                    if s.width == *width && s.height == *height && s.depth_or_array_layers == *depth {
                        self.context.queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &self.bone_sdf_texture,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            &bytes,
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(*width * 4),
                                rows_per_image: Some(*height),
                            },
                            wgpu::Extent3d {
                                width: *width,
                                height: *height,
                                depth_or_array_layers: *depth,
                            },
                        );
                    } else {
                        let infos = flat_rows_to_gpu_bone_infos(bone_infos);
                        self.set_bone_sdf_colliders_raw(*width, *height, *depth, &bytes, &infos);
                    }
                }
                Ok(())
            }
            _ => Err(format!(
                "アセット種別が不正です (BoneSdfTexture 期待): {}",
                asset_id.0
            )),
        }
    }

    fn apply_wrinkle_texture_asset(
        &mut self,
        asset_id: &crate::replay_types::AssetId,
        assets: &AssetStore,
    ) -> Result<(), String> {
        let payload = assets
            .get(asset_id)
            .ok_or_else(|| format!("WrinkleTexture2d アセットが見つかりません: {}", asset_id.0))?;
        match payload {
            AssetPayload::WrinkleTexture2d {
                width,
                height,
                rgba8_base64,
                z_range,
                r_range,
            } => {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(rgba8_base64)
                    .map_err(|e| format!("WrinkleTexture2d base64デコード失敗: {e}"))?;
                self.set_wrinkle_field_texture_2d_raw(
                    *width, *height, &bytes, z_range[0], z_range[1], r_range[0], r_range[1],
                );
                Ok(())
            }
            _ => Err(format!(
                "アセット種別が不正です (WrinkleTexture2d 期待): {}",
                asset_id.0
            )),
        }
    }

    /// 記録側ハッシュ計算テスト・比較用の現在ピン集合ハッシュ
    #[allow(dead_code)]
    pub(crate) fn current_pins_hash(&self) -> u64 {
        hash_serializable(&self.pin_records())
    }
}

fn primitive_to_gpu_collider(p: &PrimitiveColliderRecord) -> GpuCollider {
    match p {
        PrimitiveColliderRecord::Sphere {
            center,
            radius,
            friction,
            restitution,
        } => GpuCollider {
            collider_type: 0,
            friction: *friction,
            restitution: *restitution,
            _pad0: 0.0,
            point_a: *center,
            radius: *radius,
            point_b: [0.0; 3],
            _pad1: 0.0,
        },
        PrimitiveColliderRecord::Capsule {
            point_a,
            point_b,
            radius,
            friction,
            restitution,
        } => GpuCollider {
            collider_type: 1,
            friction: *friction,
            restitution: *restitution,
            _pad0: 0.0,
            point_a: *point_a,
            radius: *radius,
            point_b: *point_b,
            _pad1: 0.0,
        },
        PrimitiveColliderRecord::Plane {
            point,
            normal,
            friction,
            restitution,
        } => GpuCollider {
            collider_type: 2,
            friction: *friction,
            restitution: *restitution,
            _pad0: 0.0,
            point_a: *point,
            radius: 0.0,
            point_b: *normal,
            _pad1: 0.0,
        },
    }
}

fn decode_mesh_collider_asset(
    asset_id: &crate::replay_types::AssetId,
    assets: &AssetStore,
) -> Result<Vec<GpuMeshTriangle>, String> {
    let payload = assets
        .get(asset_id)
        .ok_or_else(|| format!("MeshCollider アセットが見つかりません: {}", asset_id.0))?;
    match payload {
        AssetPayload::MeshCollider { groups } => {
            let total: usize = groups.iter().map(|g| g.triangles.len()).sum();
            let mut out = Vec::with_capacity(total);
            for g in groups {
                let flags = g.flags.unwrap_or(u32::from(g.single_sided));
                for t in &g.triangles {
                    out.push(GpuMeshTriangle {
                        p0: [t[0], t[1], t[2]],
                        friction: g.friction,
                        p1: [t[3], t[4], t[5]],
                        thickness: g.thickness,
                        p2: [t[6], t[7], t[8]],
                        restitution: g.restitution,
                        flags,
                        _pad: [0.0; 3],
                    });
                }
            }
            Ok(out)
        }
        _ => Err(format!(
            "アセット種別が不正です (MeshCollider 期待): {}",
            asset_id.0
        )),
    }
}

fn flat_rows_to_gpu_bone_infos(rows: &[[f32; 20]]) -> Vec<GpuBoneInfo> {
    rows.iter()
        .map(|row| GpuBoneInfo {
            aabb_min: [row[0], row[1], row[2], row[3]],
            aabb_max: [row[4], row[5], row[6], row[7]],
            uvw_scale: [row[8], row[9], row[10], row[11]],
            uvw_offset: [row[12], row[13], row[14], row[15]],
            params: [row[16], row[17], row[18], row[19]],
        })
        .collect()
}

fn bone_state_to_gpu_transforms(bt: &BoneFrameState) -> Vec<GpuBoneTransform> {
    let count = bt.world.len().min(bt.inv_world.len());
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(GpuBoneTransform {
            world_matrix: bt.world[i],
            inv_world_matrix: bt.inv_world[i],
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::ClothMesh;
    use crate::replay_types::AssetId;

    fn get_test_context() -> Option<Arc<GpuContext>> {
        GpuContext::get_or_init().ok()
    }

    #[test]
    fn test_execute_returns_err_and_does_not_record_on_missing_asset() {
        let ctx = match get_test_context() {
            Some(c) => c,
            None => return,
        };
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let mesh = ClothMesh::from_raw(
            &pos,
            &[[0, 1]],
            None,
            None,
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
        let mut sim = GpuClothSimulator::new(ctx, mesh);
        sim.start_debug_recording("ExecErrTest", Some(10));

        let missing = AssetId("asset_missing".to_string());
        let res = sim.execute(SimCommand::SetMeshCollider { asset_id: missing });
        assert!(res.is_err());

        sim.step(1.0 / 60.0, 1);
        assert_eq!(sim.debug_recorder.frames.len(), 1);
        assert!(
            !sim.debug_recorder.frames[0]
                .commands
                .iter()
                .any(|c| matches!(c, SimCommand::SetMeshCollider { .. })),
            "失敗したコマンドが記録されてはいけません"
        );
    }

    #[test]
    fn test_mesh_collider_asset_roundtrip_preserves_order_and_flags() {
        let mk = |x: f32, flags: u32| GpuMeshTriangle {
            p0: [x, 0.0, 0.0],
            friction: 0.25,
            p1: [x, 1.0, 0.0],
            thickness: 0.01,
            p2: [x, 0.0, 1.0],
            restitution: 0.1,
            flags,
            _pad: [0.0; 3],
        };
        let input = vec![mk(0.0, 1), mk(1.0, 0b11), mk(2.0, 0)];
        let mut store = AssetStore::new();
        let id = store.insert_mesh_collider_from_gpu(&input);
        let decoded = decode_mesh_collider_asset(&id, &store).unwrap();
        assert_eq!(decoded.len(), 3);
        assert_eq!(decoded[0].p0[0], 0.0);
        assert_eq!(decoded[0].flags, 1);
        assert_eq!(decoded[1].p0[0], 1.0);
        assert_eq!(decoded[1].flags, 0b11);
        assert_eq!(decoded[2].p0[0], 2.0);
        assert_eq!(decoded[2].flags, 0);
    }
}
