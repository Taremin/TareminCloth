use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Window, WindowId};

use cloth_core::config::SimConfig;
use cloth_core::mesh::ClothMesh;
use cloth_core::simulation::GpuClothSimulator;
use cloth_core::GpuContext;

use crate::camera::OrbitCamera;
use crate::coupled_mode::COUPLED_MODES;
use crate::demo_scenes::DemoSceneType;
use crate::mesh_render::MeshRenderer;
use crate::protocol::{GuiCommand, GuiParamsUpdate, GuiResponse, SceneInitData};
use crate::server::{MainThreadTask, TcpServerHandle};

pub struct GuiApp {
    server: TcpServerHandle,
    current_demo: DemoSceneType,
    window: Option<Arc<Window>>,
    gpu_context: Option<Arc<GpuContext>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    depth_texture: Option<wgpu::TextureView>,
    renderer: Option<MeshRenderer>,
    egui_renderer: Option<egui_wgpu::Renderer>,
    egui_state: Option<egui_winit::State>,
    egui_ctx: egui::Context,
    camera: OrbitCamera,

    // 物理シミュレーター
    simulator: Option<GpuClothSimulator>,
    is_running: bool,
    frame_seq: u64,
    last_sim_time: Instant,
    time_accumulator: f32,
    physics_fps: f32,
    physics_frame_ms: f32,
    physics_max_fps: f32,
    sim_step_count: u32,
    last_fps_calc_time: Instant,
    render_fps: f32,
    render_frame_ms: f32,
    render_max_fps: f32,
    render_count: u32,

    // UI設定
    draw_cloth: bool,
    draw_wireframe: bool,
    draw_colliders: bool,
    draw_voxels: bool,
    draw_bbox: bool,
    highlight_backface: bool,
    base_gravity: [f32; 3],
    gravity_scale: f32,
    gravity: [f32; 3],
    stiffness: f32,
    tension_stiffness: f32,
    compression_stiffness: f32,
    shear_stiffness: f32,
    bending_stiffness: f32,
    air_damping: f32,
    tension_damping: f32,
    compression_damping: f32,
    shear_damping: f32,
    bending_damping: f32,
    substeps: u32,
    enable_adaptive_substep: bool,
    min_substeps: u32,
    max_substeps: u32,
    solver_iterations: u32,
    target_fps: f32,
    scene_fps: f32,
    next_frame_time: Instant,

    // 自己衝突設定
    self_collision_enabled: bool,
    self_collision_algorithm: u32,
    edge_collision_enabled: bool,
    coupled_mode: u32,
    coupled_collider: bool,
    post_relaxation_iters: u32,
    substep_interval: u32,
    ee_substep_interval: u32,
    enable_normal_untangling: bool,
    relief_factor: f32,
    max_displacement_ratio: f32,
    exclude_neighbors: bool,
    self_collision_max_iterations: u32,
    enable_pair_cache: bool,
    pair_margin_mode: u32,
    pair_safety_margin: f32,
    pair_horizon_scale: f32,
    pair_max_horizon: f32,
    pair_max_pairs: u32,
    enable_pair_final_fallback: bool,
    edge_margin_scale: f32,
    edge_margin_offset: f32,

    // 縫合設定
    sewing_stiffness: f32,
    sewing_shrink_speed: f32,
    enable_sewing_lock: bool,
    sewing_lock_distance: f32,
    sewing_priority_enabled: bool,
    sewing_priority_threshold: f32,
    sewing_priority_merge_dist: f32,
    sewing_priority_ramp_frames: u32,
    sewing_priority_max_frames: u32,

    // ソルバー & ひずみ適応 & 密度
    solver_mode: u32,
    workgroup_size: u32,
    auto_coupled_on_low_substeps: bool,
    auto_compensate_iterations: bool,
    enable_strain_adaptive: bool,
    strain_tolerance: f32,
    areal_density: f32,

    // マウス入力 & インタラクティブ操作 (Grab / Pin)
    modifiers: ModifiersState,
    is_orbiting: bool,
    is_panning: bool,
    last_mouse_pos: (f32, f32),
    grabbed_vert: Option<u32>,
    grab_initial_pos: glam::Vec3,
    grab_plane_point: glam::Vec3,
    grab_plane_normal: glam::Vec3,
    grab_initial_hit: glam::Vec3,
    grab_target_pos: Option<glam::Vec3>,
    last_grab_target_pos: Option<glam::Vec3>,
    pinned_verts: HashMap<u32, [f32; 3]>,
    cached_positions: Vec<[f32; 3]>,
    initial_positions: Vec<[f32; 3]>,
}


impl GuiApp {
    pub fn new(server: TcpServerHandle, initial_demo: DemoSceneType) -> Self {
        let egui_ctx = egui::Context::default();
        Self {
            server,
            current_demo: initial_demo,
            window: None,
            gpu_context: None,
            surface: None,
            surface_config: None,
            depth_texture: None,
            renderer: None,
            egui_renderer: None,
            egui_state: None,
            egui_ctx,
            camera: OrbitCamera::default(),
            simulator: None,
            is_running: false,
            frame_seq: 0,
            last_sim_time: Instant::now(),
            time_accumulator: 0.0,
            physics_fps: 0.0,
            physics_frame_ms: 0.0,
            physics_max_fps: 0.0,
            sim_step_count: 0,
            last_fps_calc_time: Instant::now(),
            render_fps: 0.0,
            render_frame_ms: 0.0,
            render_max_fps: 0.0,
            render_count: 0,
            draw_cloth: true,
            draw_wireframe: false,
            draw_colliders: true,
            draw_voxels: true,
            draw_bbox: true,
            highlight_backface: true,
            base_gravity: [0.0, 0.0, -9.81],
            gravity_scale: 1.0,
            gravity: [0.0, 0.0, -9.81],
            stiffness: 1000.0,
            tension_stiffness: 1000.0,
            compression_stiffness: 100.0,
            shear_stiffness: 100.0,
            bending_stiffness: 10.0,
            air_damping: 1.0,
            tension_damping: 5.0,
            compression_damping: 5.0,
            shear_damping: 5.0,
            bending_damping: 0.5,
            substeps: 20,
            enable_adaptive_substep: false,
            min_substeps: 4,
            max_substeps: 64,
            solver_iterations: 2,
            target_fps: 60.0,
            scene_fps: 60.0,
            next_frame_time: Instant::now(),
            self_collision_enabled: true,
            self_collision_algorithm: 0,
            edge_collision_enabled: true,
            coupled_mode: 1, // RELAXATION
            coupled_collider: false,
            post_relaxation_iters: 1,
            substep_interval: 1,
            ee_substep_interval: 1,
            enable_normal_untangling: true,
            relief_factor: 1.0,
            max_displacement_ratio: 0.5,
            exclude_neighbors: true,
            self_collision_max_iterations: 128,
            enable_pair_cache: false,
            pair_margin_mode: 1,
            pair_safety_margin: 0.005,
            pair_horizon_scale: 1.3,
            pair_max_horizon: 0.02,
            pair_max_pairs: 65536,
            enable_pair_final_fallback: true,
            edge_margin_scale: 1.0,
            edge_margin_offset: 0.0,

            // 縫合設定
            sewing_stiffness: 10000.0,
            sewing_shrink_speed: 1.0,
            enable_sewing_lock: true,
            sewing_lock_distance: 0.02,
            sewing_priority_enabled: false,
            sewing_priority_threshold: 0.9,
            sewing_priority_merge_dist: 0.005,
            sewing_priority_ramp_frames: 3,
            sewing_priority_max_frames: 600,

            // ソルバー & ひずみ適応 & 密度
            solver_mode: 0,
            workgroup_size: 32,
            auto_coupled_on_low_substeps: true,
            auto_compensate_iterations: true,
            enable_strain_adaptive: true,
            strain_tolerance: 0.008,
            areal_density: 0.15,

            modifiers: ModifiersState::empty(),
            is_orbiting: false,
            is_panning: false,
            last_mouse_pos: (0.0, 0.0),
            grabbed_vert: None,
            grab_initial_pos: glam::Vec3::ZERO,
            grab_plane_point: glam::Vec3::ZERO,
            grab_plane_normal: glam::Vec3::Z,
            grab_initial_hit: glam::Vec3::ZERO,
            grab_target_pos: None,
            last_grab_target_pos: None,
            pinned_verts: HashMap::new(),
            cached_positions: Vec::new(),
            initial_positions: Vec::new(),
        }
    }

    /// 現在のGUI設定からSimConfigを生成する (全51パラメータ網羅)
    pub fn export_sim_config(&self) -> SimConfig {
        SimConfig {
            version: 1,
            gravity: self.gravity,
            damping: self.air_damping,
            tension_damping: self.tension_damping,
            compression_damping: self.compression_damping,
            shear_damping: self.shear_damping,
            bending_damping: self.bending_damping,
            tension_stiffness: self.tension_stiffness,
            compression_stiffness: self.compression_stiffness,
            shear_stiffness: self.shear_stiffness,
            bending_stiffness: self.bending_stiffness,
            solver_iterations: self.solver_iterations,
            solver_mode: self.solver_mode,
            workgroup_size: self.workgroup_size,
            enable_self_collision: self.self_collision_enabled,
            relief_factor: self.relief_factor,
            max_displacement_ratio: self.max_displacement_ratio,
            exclude_neighbors: self.exclude_neighbors,
            enable_normal_untangling: self.enable_normal_untangling,
            self_collision_max_iterations: self.self_collision_max_iterations,
            coupled_mode: self.coupled_mode,
            coupled_collider: self.coupled_collider,
            post_relaxation_iters: self.post_relaxation_iters,
            substep_interval: self.substep_interval,
            ee_substep_interval: self.ee_substep_interval,
            self_collision_algorithm: self.self_collision_algorithm,
            enable_pair_cache: self.enable_pair_cache,
            pair_margin_mode: self.pair_margin_mode,
            pair_safety_margin: self.pair_safety_margin,
            pair_horizon_scale: self.pair_horizon_scale,
            pair_max_horizon: self.pair_max_horizon,
            pair_max_pairs: self.pair_max_pairs,
            enable_pair_final_fallback: self.enable_pair_final_fallback,
            enable_edge_collision: self.edge_collision_enabled,
            edge_margin_scale: self.edge_margin_scale,
            edge_margin_offset: self.edge_margin_offset,
            sewing_stiffness: self.sewing_stiffness,
            sewing_shrink_speed: self.sewing_shrink_speed,
            enable_sewing_lock: self.enable_sewing_lock,
            sewing_lock_distance: self.sewing_lock_distance,
            sewing_priority_enabled: self.sewing_priority_enabled,
            sewing_priority_threshold: self.sewing_priority_threshold,
            sewing_priority_merge_dist: self.sewing_priority_merge_dist,
            sewing_priority_ramp_frames: self.sewing_priority_ramp_frames,
            sewing_priority_max_frames: self.sewing_priority_max_frames,
            areal_density: self.areal_density,
            enable_adaptive_substep: self.enable_adaptive_substep,
            min_substeps: self.min_substeps,
            max_substeps: self.max_substeps,
            auto_coupled_on_low_substeps: self.auto_coupled_on_low_substeps,
            auto_compensate_iterations: self.auto_compensate_iterations,
            enable_strain_adaptive: self.enable_strain_adaptive,
            strain_tolerance: self.strain_tolerance,
        }
    }

    /// SimConfig から全51 UIパラメータを同期する（export_sim_config の逆写像）
    pub fn sync_ui_from_sim_config(&mut self, cfg: &SimConfig) {
        self.gravity = cfg.gravity;
        self.air_damping = cfg.damping;
        self.tension_damping = cfg.tension_damping;
        self.compression_damping = cfg.compression_damping;
        self.shear_damping = cfg.shear_damping;
        self.bending_damping = cfg.bending_damping;
        self.tension_stiffness = cfg.tension_stiffness;
        self.stiffness = cfg.tension_stiffness;
        self.compression_stiffness = cfg.compression_stiffness;
        self.shear_stiffness = cfg.shear_stiffness;
        self.bending_stiffness = cfg.bending_stiffness;
        self.solver_iterations = cfg.solver_iterations;
        self.solver_mode = cfg.solver_mode;
        self.workgroup_size = cfg.workgroup_size;
        self.self_collision_enabled = cfg.enable_self_collision;
        self.relief_factor = cfg.relief_factor;
        self.max_displacement_ratio = cfg.max_displacement_ratio;
        self.exclude_neighbors = cfg.exclude_neighbors;
        self.enable_normal_untangling = cfg.enable_normal_untangling;
        self.self_collision_max_iterations = cfg.self_collision_max_iterations;
        self.coupled_mode = cfg.coupled_mode;
        self.coupled_collider = cfg.coupled_collider;
        self.post_relaxation_iters = cfg.post_relaxation_iters;
        self.substep_interval = cfg.substep_interval;
        self.ee_substep_interval = cfg.ee_substep_interval;
        self.self_collision_algorithm = cfg.self_collision_algorithm;
        self.enable_pair_cache = cfg.enable_pair_cache;
        self.pair_margin_mode = cfg.pair_margin_mode;
        self.pair_safety_margin = cfg.pair_safety_margin;
        self.pair_horizon_scale = cfg.pair_horizon_scale;
        self.pair_max_horizon = cfg.pair_max_horizon;
        self.pair_max_pairs = cfg.pair_max_pairs;
        self.enable_pair_final_fallback = cfg.enable_pair_final_fallback;
        self.edge_collision_enabled = cfg.enable_edge_collision;
        self.edge_margin_scale = cfg.edge_margin_scale;
        self.edge_margin_offset = cfg.edge_margin_offset;
        self.sewing_stiffness = cfg.sewing_stiffness;
        self.sewing_shrink_speed = cfg.sewing_shrink_speed;
        self.enable_sewing_lock = cfg.enable_sewing_lock;
        self.sewing_lock_distance = cfg.sewing_lock_distance;
        self.sewing_priority_enabled = cfg.sewing_priority_enabled;
        self.sewing_priority_threshold = cfg.sewing_priority_threshold;
        self.sewing_priority_merge_dist = cfg.sewing_priority_merge_dist;
        self.sewing_priority_ramp_frames = cfg.sewing_priority_ramp_frames;
        self.sewing_priority_max_frames = cfg.sewing_priority_max_frames;
        self.areal_density = cfg.areal_density;
        self.enable_adaptive_substep = cfg.enable_adaptive_substep;
        self.min_substeps = cfg.min_substeps;
        self.max_substeps = cfg.max_substeps;
        self.auto_coupled_on_low_substeps = cfg.auto_coupled_on_low_substeps;
        self.auto_compensate_iterations = cfg.auto_compensate_iterations;
        self.enable_strain_adaptive = cfg.enable_strain_adaptive;
        self.strain_tolerance = cfg.strain_tolerance;
    }

    /// GuiParamsUpdate を現在の UI 状態へ差分マージし、シミュレータへ反映する
    pub fn apply_gui_params_update(&mut self, p: &GuiParamsUpdate) {
        let mut cfg = self.export_sim_config();
        p.apply_to_sim_config(&mut cfg);
        if let Some(scale) = p.gravity_scale {
            self.gravity_scale = scale;
            cfg.gravity = [
                self.base_gravity[0] * scale,
                self.base_gravity[1] * scale,
                self.base_gravity[2] * scale,
            ];
        } else if let Some(g) = p.gravity {
            if self.gravity_scale > 1e-4 {
                self.base_gravity = [
                    g[0] / self.gravity_scale,
                    g[1] / self.gravity_scale,
                    g[2] / self.gravity_scale,
                ];
            }
        }
        if let Some(sub) = p.substeps {
            self.substeps = sub;
        }
        if let Some(fps) = p.target_fps {
            self.target_fps = fps;
        }
        self.sync_ui_from_sim_config(&cfg);
        self.apply_current_config();
    }

    /// 現在の設定を物理シミュレータに一括反映する
    pub fn apply_current_config(&mut self) {
        let config = self.export_sim_config();
        if let Some(ref mut sim) = self.simulator {
            sim.apply_config(&config);
        }
    }

    /// アプリケーション終了時に全 GPU リソースを明示的かつ安全な順序で解放する
    pub fn cleanup(&mut self) {
        log::info!("[App] Cleaning up GPU resources...");
        // 1. シミュレータの明示的破棄（バッファ、BindGroup、内部パイプライン等の子リソースを解放）
        self.simulator = None;
        // 2. レンダラー、深度テクスチャ、egui描画リソースの破棄
        self.egui_renderer = None;
        self.egui_state = None;
        self.renderer = None;
        self.depth_texture = None;
        // 3. サーフェスとウィンドウの関連付け解除
        self.surface = None;
        self.surface_config = None;
        // 4. 残存コマンドの完了を待機
        if let Some(ref ctx) = self.gpu_context {
            ctx.device.poll(wgpu::Maintain::Wait);
        }
        // 5. GPUコンテキストの参照を破棄
        self.gpu_context = None;
        self.window = None;
        // 6. TCPサーバースレッドを停止
        self.server.stop();
    }

    fn init_gpu(&mut self, window: Arc<Window>) {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        // GpuContext の取得 (cloth_core と共通)
        let gpu_context = GpuContext::get_or_init().expect("Failed to get or init GpuContext");
        if gpu_context.is_software_adapter() {
            self.server.set_timeout_scale(3);
            log::info!("[GUI] Software GPU detected; IPC command timeout scale set to 3x");
        }

        // Surface の生成
        let surface = gpu_context.instance.create_surface(window.clone()).expect("Failed to create surface");

        let caps = surface.get_capabilities(&gpu_context.adapter);
        let surface_format = caps.formats.iter().copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        // 自前タイマーで正確にフレーム制御するため、VSync待機による競合・遅延を避けて AutoNoVsync/Mailbox/Immediate を優先
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoNoVsync) {
            wgpu::PresentMode::AutoNoVsync
        } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else {
            wgpu::PresentMode::AutoVsync
        };
        log::info!("[GPU] Available present modes: {:?}, selected: {:?}", caps.present_modes, present_mode);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu_context.device, &config);

        let depth_view = create_depth_texture(&gpu_context.device, width, height);
        let renderer = MeshRenderer::new(&gpu_context.device, surface_format);

        let egui_renderer = egui_wgpu::Renderer::new(
            &gpu_context.device,
            surface_format,
            None,
            1,
            false,
        );

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        self.window = Some(window);
        self.gpu_context = Some(gpu_context);
        self.surface = Some(surface);
        self.surface_config = Some(config);
        self.depth_texture = Some(depth_view);
        self.renderer = Some(renderer);
        self.egui_renderer = Some(egui_renderer);
        self.egui_state = Some(egui_state);

        // 初期デモシーンの自動ロード
        if let Some(scene_data) = self.current_demo.create_scene() {
            log::info!("[App] Auto-loading initial demo scene: {:?}", self.current_demo);
            self.init_scene_from_data(scene_data);
            self.is_running = true;
        }
    }

    fn pick_vertex(&mut self, screen_pos: (f32, f32), screen_size: (f32, f32)) -> Option<u32> {
        let Some(ref mut sim) = self.simulator else { return None };
        let n_verts = sim.num_vertices as usize;
        if n_verts == 0 { return None; }

        // 最新の座標をGPUからリードバック
        if self.cached_positions.len() != n_verts {
            self.cached_positions.resize(n_verts, [0.0; 3]);
        }
        let mut flat = vec![0.0f32; n_verts * 3];
        sim.get_positions_flat(&mut flat);
        for (i, chunk) in flat.chunks_exact(3).enumerate() {
            self.cached_positions[i] = [chunk[0], chunk[1], chunk[2]];
        }

        let mut best_dist_sq = 45.0 * 45.0; // 半径45px以内
        let mut best_idx = None;

        for (i, pos) in self.cached_positions.iter().enumerate() {
            let world_p = glam::Vec3::from_array(*pos);
            if let Some((sx, sy)) = self.camera.world_to_screen(world_p, screen_size) {
                let dx = sx - screen_pos.0;
                let dy = sy - screen_pos.1;
                let dist_sq = dx * dx + dy * dy;
                if dist_sq < best_dist_sq {
                    best_dist_sq = dist_sq;
                    best_idx = Some(i as u32);
                }
            }
        }
        best_idx
    }

    fn init_scene_from_data(&mut self, data: SceneInitData) {
        log::info!("[App] Initializing scene for object: {} (verts: {})", data.object_name, data.positions.len());
        let Some(context) = self.gpu_context.clone() else { return };

        let faces_opt = if !data.faces.is_empty() { Some(data.faces.as_slice()) } else { None };
        let sew_opt = data.sewing_springs.as_deref();

        let inv_masses_storage;
        let inv_masses_slice = if data.inv_masses.len() == data.positions.len() && !data.inv_masses.iter().all(|&m| (m - 1.0).abs() < 1e-5) {
            data.inv_masses.as_slice()
        } else {
            log::warn!("[App] inv_masses が未設定またはすべて 1.0 です。areal_density ({:.3}) から物理逆質量を自動補正します。", data.areal_density);
            inv_masses_storage = cloth_core::mesh::areal_inv_masses(
                &data.positions,
                faces_opt,
                None,
                data.areal_density.max(0.01),
            );
            inv_masses_storage.as_slice()
        };

        let mesh = ClothMesh::from_raw_with_opts(
            &data.positions,
            &data.edges,
            faces_opt,
            Some(inv_masses_slice),
            sew_opt,
            data.layer_ids.as_deref(),
            None,
            data.layer_id,
            data.thickness,
            data.stiffness,
            data.compression_stiffness,
            data.shear_stiffness,
            data.bending_stiffness,
            data.sewing_shrink_speed,
            Some(data.sewing_stiffness),
            Some(data.enable_sewing_lock),
            data.enable_coarse_constraints,
        );

        let mut sim = GpuClothSimulator::with_options(
            Arc::clone(&context),
            mesh,
            data.workgroup_size,
            data.solver_mode,
        );

        // 全物理パラメータを単一経路 (SceneInitData::to_sim_config) 経由で UI・GPU 両方へ一括同期
        let cfg = data.to_sim_config();
        self.sync_ui_from_sim_config(&cfg);
        self.gravity_scale = data.gravity_scale;
        if data.gravity_scale > 1e-4 {
            self.base_gravity = [
                data.gravity[0] / data.gravity_scale,
                data.gravity[1] / data.gravity_scale,
                data.gravity[2] / data.gravity_scale,
            ];
        } else {
            self.base_gravity = [0.0, 0.0, -9.81];
        }
        self.substeps = data.substeps;
        if let Some(fps) = data.fps {
            if fps > 0.0 {
                self.scene_fps = fps;
                self.target_fps = fps;
                log::info!("[App] Synchronized simulation target FPS with Blender scene: {:.1} FPS", fps);
            }
        }
        sim.apply_config(&cfg);
        // 初期座標で初回測定し、1フレーム目から縫合優先の重力制御を有効化する。
        sim.update_sewing_priority_from_positions(&data.positions);

        // 伸縮グループ
        if let Some(ref eb) = data.elastic_bands {
            if !eb.edge_indices.is_empty() {
                sim.set_edge_rest_length_scales(&eb.edge_indices, &eb.scales);
            }
        }

        // コライダーの登録
        Self::register_colliders_to_sim(&mut sim, &data.colliders, &data.mesh_triangles);

        // ボーンSDFの登録
        if let Some(ref bsdf) = data.bone_sdf {
            Self::register_bone_sdf_to_sim(&mut sim, bsdf);
        }

        // レンダラーのトポロジー更新 (布、コライダー、SDF枠線ライン、SDF表面ボクセル)
        if let Some(ref mut r) = self.renderer {
            r.update_mesh_topology(&context.device, &data.faces, &data.edges);
            r.update_collider_topology(&context.device, &data.colliders, &data.mesh_triangles);
            r.update_lines(&context.device, &data.extra_lines);
            r.update_voxels(&context.device, &data.voxels);
        }

        // カメラターゲットおよび距離をメッシュ中心とサイズに自動フィット
        if !data.positions.is_empty() {
            let mut center = glam::Vec3::ZERO;
            let mut min_p = glam::Vec3::splat(f32::MAX);
            let mut max_p = glam::Vec3::splat(f32::MIN);
            for p in &data.positions {
                let v = glam::Vec3::from_array(*p);
                center += v;
                min_p = min_p.min(v);
                max_p = max_p.max(v);
            }
            center /= data.positions.len() as f32;
            self.camera.target = center;
            let diag = (max_p - min_p).length();
            self.camera.distance = (diag * 1.8).max(0.8);
        }

        self.simulator = Some(sim);
        self.frame_seq = 0;
        self.is_running = true;
        self.cached_positions = data.positions.clone();
        self.initial_positions = data.positions.clone();
        self.grabbed_vert = None;
        self.grab_target_pos = None;
        self.pinned_verts.clear();

        // サーバー状態を更新
        if let Ok(mut state) = self.server.shared_state.write() {
            state.num_vertices = data.positions.len() as u32;
            state.latest_coords = data.positions;
            state.is_running = true;
            state.frame_seq = 0;
        }
    }

    fn register_bone_sdf_to_sim(
        sim: &mut GpuClothSimulator,
        bone_sdf: &crate::protocol::GuiBoneSdfData,
    ) {
        use base64::Engine;
        if let Ok(tex_bytes) = base64::engine::general_purpose::STANDARD.decode(&bone_sdf.texture_base64) {
            let bone_infos: Vec<cloth_core::simulation::GpuBoneInfo> = bone_sdf.bone_infos.iter().map(|raw| {
                cloth_core::simulation::GpuBoneInfo {
                    aabb_min: [raw[0], raw[1], raw[2], raw[3]],
                    aabb_max: [raw[4], raw[5], raw[6], raw[7]],
                    uvw_scale: [raw[8], raw[9], raw[10], raw[11]],
                    uvw_offset: [raw[12], raw[13], raw[14], raw[15]],
                    params: [raw[16], raw[17], raw[18], raw[19]],
                }
            }).collect();
            sim.set_bone_sdf_colliders(
                bone_sdf.width,
                bone_sdf.height,
                bone_sdf.depth,
                &tex_bytes,
                &bone_infos,
            );
            if !bone_sdf.bone_transforms.is_empty() {
                let gpu_transforms: Vec<cloth_core::simulation::GpuBoneTransform> = bone_sdf.bone_transforms.iter().map(|mat| {
                    let m = glam::Mat4::from_cols_array_2d(mat);
                    let inv_m = m.inverse();
                    cloth_core::simulation::GpuBoneTransform {
                        world_matrix: *mat,
                        inv_world_matrix: inv_m.to_cols_array_2d(),
                    }
                }).collect();
                sim.update_bone_transforms(&gpu_transforms);
                log::info!("[App] Applied {} initial bone transforms for Bone SDF", gpu_transforms.len());
            }
            log::info!("[App] Registered Bone SDF 3D Texture ({}x{}x{}, {} bones)", bone_sdf.width, bone_sdf.height, bone_sdf.depth, bone_infos.len());
        } else {
            log::error!("[App] Failed to decode Bone SDF texture base64 data");
        }
    }

    fn register_colliders_to_sim(
        sim: &mut GpuClothSimulator,
        colliders: &[crate::protocol::GuiColliderData],
        mesh_triangles: &[crate::protocol::GuiMeshTriangleData],
    ) {
        sim.clear_colliders();
        for col in colliders {
            match col.collider_type {
                0 => sim.add_sphere_collider(col.point_a, col.radius, col.friction, col.restitution),
                1 => sim.add_capsule_collider(col.point_a, col.point_b, col.radius, col.friction, col.restitution),
                2 => sim.add_plane_collider(col.point_a, col.point_b, col.friction, col.restitution),
                _ => {}
            }
        }
        if !mesh_triangles.is_empty() {
            let gpu_tris: Vec<cloth_core::mesh::GpuMeshTriangle> = mesh_triangles.iter().map(|t| {
                cloth_core::mesh::GpuMeshTriangle {
                    p0: t.p0,
                    friction: t.friction,
                    p1: t.p1,
                    thickness: t.thickness,
                    p2: t.p2,
                    restitution: t.restitution,
                    flags: t.flags,
                    _pad: [0.0; 3],
                }
            }).collect();
            sim.set_mesh_triangles(&gpu_tris);
        }
    }

    fn step_physics(&mut self) {
        let Some(ref mut sim) = self.simulator else { return };
        if !self.is_running {
            self.last_sim_time = Instant::now();
            self.time_accumulator = 0.0;
            return;
        }

        let now = Instant::now();
        let elapsed = now.duration_since(self.last_sim_time).as_secs_f32();
        self.last_sim_time = now;

        // 目標FPSに合わせた固定時間刻みで実時間同期 (Maxモード時は60FPS基準dtで計算)
        let sim_fps = if self.target_fps >= 1000.0 { 60.0 } else { self.target_fps };
        let fixed_dt = 1.0 / sim_fps.max(1.0);

        // ウィンドウドラッグや遅延による過剰なアキュムレータ蓄積（死のスパイラル）を防止
        // 最大でも fixed_dt * 1.5 までしか持ち越さない
        self.time_accumulator = (self.time_accumulator + elapsed).min(fixed_dt * 1.5);

        // インタラクティブ表示時のフレーム内最大ステップ数:
        // 60FPS以上なら1フレーム1ステップに制限して描画の滑らかさを死守
        // 30FPS以下なら最大2ステップまで許容
        let max_steps = if self.target_fps >= 50.0 { 1 } else { 2 };
        let mut steps_done = 0;
        let t0 = Instant::now();

        // タイマーの微小な揺らぎ（16.5ms等）でステップがスキップされないよう2msの許容余裕を持たせる
        let step_threshold = (fixed_dt - 0.002).max(0.001);
        while self.time_accumulator >= step_threshold && steps_done < max_steps {
            sim.solver_iterations = self.solver_iterations;
            sim.step(fixed_dt, self.substeps);
            self.time_accumulator = (self.time_accumulator - fixed_dt).max(0.0);
            self.frame_seq += 1;
            steps_done += 1;
        }

        // Maxモード（ベンチマーク）時はアキュムレータに関わらず毎フレーム1ステップ進める
        if self.target_fps >= 1000.0 && steps_done == 0 {
            sim.solver_iterations = self.solver_iterations;
            sim.step(fixed_dt, self.substeps);
            self.frame_seq += 1;
            steps_done = 1;
        }

        if steps_done > 0 {
            let total_elapsed = t0.elapsed().as_secs_f32();
            let step_ms = (total_elapsed / steps_done as f32) * 1000.0;
            self.physics_frame_ms = if self.physics_frame_ms <= 0.0 { step_ms } else { 0.9 * self.physics_frame_ms + 0.1 * step_ms };
            self.physics_max_fps = if self.physics_frame_ms > 0.0 { 1000.0 / self.physics_frame_ms } else { 0.0 };
            self.sim_step_count += steps_done as u32;

            // 縫合優先モードが有効かつ未完了（未ラッチ）の間は、GUI単体実行時もGPUから座標を読み戻して結合率を更新する
            let need_priority_eval = sim.sewing_priority_enabled && sim.sewing_priority_scale() < 1.0;
            let need_priority_readback = need_priority_eval && !sim.sewing_priority_state().0;
            let mut readback_done = false;

            // サーバー共有状態の更新
            if let Ok(mut state) = self.server.shared_state.write() {
                state.frame_seq = self.frame_seq;
                state.physics_fps = self.physics_fps;
                state.render_fps = self.render_fps;
                state.step_time_ms = self.physics_frame_ms;
                state.is_running = self.is_running;

                // Blenderからの要求時または縫合優先モードの未ラッチ測定時のみリードバック
                if state.needs_coords || need_priority_readback {
                    let sync_to_blender = state.needs_coords;
                    state.needs_coords = false;
                    let n_verts = sim.num_vertices as usize;
                    if self.cached_positions.len() != n_verts {
                        self.cached_positions.resize(n_verts, [0.0; 3]);
                    }
                    let mut flat = vec![0.0f32; n_verts * 3];
                    sim.get_positions_flat(&mut flat);
                    for (i, chunk) in flat.chunks_exact(3).enumerate() {
                        self.cached_positions[i] = [chunk[0], chunk[1], chunk[2]];
                    }
                    if sync_to_blender {
                        state.latest_coords = self.cached_positions.clone();
                    }
                    readback_done = true;
                }
            } else if need_priority_readback {
                let n_verts = sim.num_vertices as usize;
                if self.cached_positions.len() != n_verts {
                    self.cached_positions.resize(n_verts, [0.0; 3]);
                }
                let mut flat = vec![0.0f32; n_verts * 3];
                sim.get_positions_flat(&mut flat);
                for (i, chunk) in flat.chunks_exact(3).enumerate() {
                    self.cached_positions[i] = [chunk[0], chunk[1], chunk[2]];
                }
                readback_done = true;
            }

            if need_priority_eval {
                if readback_done || self.cached_positions.len() == sim.num_vertices as usize {
                    sim.update_sewing_priority_from_positions(&self.cached_positions);
                }
            }
        }
    }

    fn render_frame(&mut self) -> Option<DemoSceneType> {
        let render_t0 = Instant::now();

        let Some(ref window) = self.window else { return None; };
        let Some(ref surface) = self.surface else { return None; };
        let Some(ref gpu_context) = self.gpu_context else { return None; };
        let Some(ref config) = self.surface_config else { return None; };
        let Some(ref depth_view) = self.depth_texture else { return None; };
        let Some(ref renderer) = self.renderer else { return None; };
        if self.egui_renderer.is_none() { return None; }
        if self.egui_state.is_none() { return None; }

        let output = match surface.get_current_texture() {
            Ok(output) => output,
            Err(wgpu::SurfaceError::Lost) => {
                surface.configure(&gpu_context.device, config);
                return None;
            }
            Err(wgpu::SurfaceError::OutOfMemory) => {
                log::error!("[App] Surface OutOfMemory");
                return None;
            }
            Err(e) => {
                log::warn!("[App] Surface texture error: {}", e);
                return None;
            }
        };

        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let aspect = config.width as f32 / config.height as f32;
        let (view_proj, eye) = self.camera.view_projection(aspect);

        renderer.update_uniforms(&gpu_context.queue, view_proj, eye, self.highlight_backface);

        // egui UI の構築
        let mut stiffness_changed = false;
        let mut air_damping_changed = false;
        let mut damping_changed = false;
        let mut gravity_changed = false;
        let mut iterations_changed = false;
        let mut adaptive_changed = false;
        let mut sc_enabled_changed = false;
        let mut sc_algo_changed = false;
        let mut sc_edge_changed = false;
        let mut sc_opts_changed = false;
        let mut sc_coupled_changed = false;
        let mut any_param_changed = false;
        let mut demo_to_load: Option<DemoSceneType> = None;

        let raw_input = if let Some(ref mut state) = self.egui_state {
            state.take_egui_input(window)
        } else {
            return None;
        };
        self.egui_ctx.begin_pass(raw_input);

        egui::Window::new("Taremin Cloth GUI")
            .default_width(300.0)
            .default_height(650.0)
            .vscroll(true)
            .resizable(true)
            .show(&self.egui_ctx, |ui| {
                ui.heading("Performance");
                ui.horizontal(|ui| {
                    ui.label("Target:");
                    if self.target_fps >= 1000.0 {
                        ui.colored_label(egui::Color32::from_rgb(255, 200, 80), "Max (Unlimited)");
                    } else {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 200, 80),
                            format!("{:.0} FPS", self.target_fps),
                        );
                    }
                    if (self.target_fps - self.scene_fps).abs() < 0.1 {
                        ui.label(
                            egui::RichText::new("(Blender Scene Sync)")
                                .small()
                                .color(egui::Color32::from_rgb(160, 160, 160)),
                        );
                    } else if self.target_fps >= 1000.0 {
                        ui.label(
                            egui::RichText::new("(Benchmark)")
                                .small()
                                .color(egui::Color32::from_rgb(160, 160, 160)),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new("(Manual)")
                                .small()
                                .color(egui::Color32::from_rgb(160, 160, 160)),
                        );
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Physics:");
                    ui.colored_label(
                        egui::Color32::from_rgb(50, 220, 100),
                        format!("{:.1} FPS ({:.2} ms)", self.physics_fps, self.physics_frame_ms),
                    );
                    ui.label(
                        egui::RichText::new(format!("Max: {:.0} FPS", self.physics_max_fps))
                            .small()
                            .color(egui::Color32::from_rgb(150, 150, 150)),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Render:");
                    ui.colored_label(
                        egui::Color32::from_rgb(100, 180, 255),
                        format!("{:.1} FPS ({:.2} ms)", self.render_fps, self.render_frame_ms),
                    );
                    ui.label(
                        egui::RichText::new(format!("Max: {:.0} FPS", self.render_max_fps))
                            .small()
                            .color(egui::Color32::from_rgb(150, 150, 150)),
                    );
                });
                if let Some(ref sim) = self.simulator {
                    ui.horizontal(|ui| {
                        ui.label("Substeps:");
                        if self.enable_adaptive_substep {
                            ui.colored_label(
                                egui::Color32::from_rgb(255, 180, 50),
                                format!("{} (Adaptive: {}..{})", sim.effective_substeps(), self.min_substeps, self.max_substeps),
                            );
                        } else {
                            ui.label(format!("{} (Fixed)", self.substeps));
                        }
                    });
                }

                let is_connected = self.server.shared_state.read().map(|s| s.is_connected).unwrap_or(false);
                ui.horizontal(|ui| {
                    ui.label("Blender:");
                    if is_connected {
                        ui.colored_label(egui::Color32::GREEN, "● Connected");
                    } else {
                        ui.colored_label(egui::Color32::GRAY, "○ Disconnected");
                    }
                });

                ui.separator();
                ui.heading("Demo Scene");
                let mut next_demo = self.current_demo;
                egui::ComboBox::from_id_salt("demo_scene_select")
                    .selected_text(self.current_demo.label())
                    .width(220.0)
                    .show_ui(ui, |ui| {
                        for &demo in DemoSceneType::ALL {
                            if ui.selectable_value(&mut next_demo, demo, demo.label()).clicked() {
                                demo_to_load = Some(demo);
                            }
                        }
                    });

                ui.separator();
                ui.heading("Control");
                ui.horizontal(|ui| {
                    if ui.button(if self.is_running { "⏸ Pause" } else { "▶ Play" }).clicked() {
                        self.is_running = !self.is_running;
                    }
                    if ui.button("⏭ Step").clicked() {
                        if let Some(ref mut sim) = self.simulator {
                            sim.solver_iterations = self.solver_iterations;
                            if self.cached_positions.len() == sim.num_vertices as usize {
                                sim.update_sewing_priority_from_positions(&self.cached_positions);
                            }
                            sim.step(1.0 / 60.0, self.substeps);
                            self.frame_seq += 1;

                            let n_verts = sim.num_vertices as usize;
                            if self.cached_positions.len() != n_verts {
                                self.cached_positions.resize(n_verts, [0.0; 3]);
                            }
                            let mut flat = vec![0.0f32; n_verts * 3];
                            sim.get_positions_flat(&mut flat);
                            for (i, chunk) in flat.chunks_exact(3).enumerate() {
                                self.cached_positions[i] = [chunk[0], chunk[1], chunk[2]];
                            }
                            if let Ok(mut state) = self.server.shared_state.write() {
                                state.frame_seq = self.frame_seq;
                                if state.needs_coords {
                                    state.needs_coords = false;
                                    state.latest_coords = self.cached_positions.clone();
                                }
                            }
                        }
                    }
                    if ui.button("🔄 Reset").on_hover_text("Reset cloth position to initial pose while keeping current parameters").clicked() {
                        if let Some(ref mut sim) = self.simulator {
                            sim.reset();
                            sim.solver_iterations = self.solver_iterations;
                            sim.set_self_collision_algorithm(self.self_collision_algorithm);
                            sim.set_enable_self_collision(self.self_collision_enabled);
                            self.frame_seq = 0;
                            self.grabbed_vert = None;
                            self.grab_target_pos = None;
                            self.last_grab_target_pos = None;
                            self.pinned_verts.clear();
                            self.cached_positions = self.initial_positions.clone();
                            if let Ok(mut state) = self.server.shared_state.write() {
                                state.latest_coords = self.initial_positions.clone();
                                state.frame_seq = 0;
                            }
                        }
                    }
                    if self.current_demo != DemoSceneType::None {
                        if ui.button("↺ Defaults").on_hover_text("Reload scene with default demo parameters").clicked() {
                            demo_to_load = Some(self.current_demo);
                        }
                    }
                });
                ui.horizontal(|ui| {
                    if ui.button("📌 Clear Pins").clicked() {
                        self.pinned_verts.clear();
                        if let Some(ref mut sim) = self.simulator {
                            sim.clear_dynamic_pins();
                        }
                    }
                });
                ui.label(
                    egui::RichText::new("🖱 [Left Drag] Grab  |  [P] Toggle Pin")
                        .small()
                        .color(egui::Color32::from_rgb(180, 180, 180)),
                );

                ui.separator();
                egui::CollapsingHeader::new("Display").default_open(true).show(ui, |ui| {
                    ui.checkbox(&mut self.draw_cloth, "Cloth Mesh");
                    ui.checkbox(&mut self.draw_wireframe, "Wireframe");
                    ui.checkbox(&mut self.draw_colliders, "Colliders");
                    ui.checkbox(&mut self.draw_voxels, "SDF Surface Voxels");
                    ui.checkbox(&mut self.draw_bbox, "SDF AABB Bounds");
                    ui.checkbox(&mut self.highlight_backface, "Highlight Backface (Red)");
                });

                ui.separator();
                egui::CollapsingHeader::new("Stiffness").default_open(true).show(ui, |ui| {
                    if ui.add(egui::Slider::new(&mut self.tension_stiffness, 0.1..=10000.0).logarithmic(true).text("Tension")).changed() {
                        self.stiffness = self.tension_stiffness;
                        stiffness_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.compression_stiffness, 0.1..=10000.0).logarithmic(true).text("Compression")).changed() {
                        stiffness_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.shear_stiffness, 0.1..=10000.0).logarithmic(true).text("Shear")).changed() {
                        stiffness_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.bending_stiffness, 0.0..=1000.0).text("Bending")).changed() {
                        stiffness_changed = true;
                    }
                });

                ui.separator();
                egui::CollapsingHeader::new("Damping").default_open(false).show(ui, |ui| {
                    if ui.add(egui::Slider::new(&mut self.air_damping, 0.0..=20.0).text("Air Damping")).changed() {
                        air_damping_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.tension_damping, 0.0..=50.0).text("Tension")).changed() {
                        damping_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.compression_damping, 0.0..=50.0).text("Compression")).changed() {
                        damping_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.shear_damping, 0.0..=50.0).text("Shear")).changed() {
                        damping_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.bending_damping, 0.0..=20.0).text("Bending")).changed() {
                        damping_changed = true;
                    }
                });

                ui.separator();
                egui::CollapsingHeader::new("Self-Collision").default_open(true).show(ui, |ui| {
                    if ui.checkbox(&mut self.self_collision_enabled, "Enable Self-Collision").changed() {
                        sc_enabled_changed = true;
                    }

                    ui.horizontal(|ui| {
                        ui.label("Algorithm:");
                        let prev_algo = self.self_collision_algorithm;
                        if ui.selectable_label(self.self_collision_algorithm == 0, "Direct").clicked() {
                            self.self_collision_algorithm = 0;
                            self.enable_pair_cache = false;
                        }
                        if ui.selectable_label(self.self_collision_algorithm == 1, "Pair Cache").clicked() {
                            self.self_collision_algorithm = 1;
                            self.enable_pair_cache = true;
                        }
                        if ui.selectable_label(self.self_collision_algorithm == 2, "V-V (Virtual)").clicked() {
                            self.self_collision_algorithm = 2;
                            self.enable_pair_cache = false;
                        }
                        if self.self_collision_algorithm != prev_algo {
                            sc_algo_changed = true;
                        }
                    });

                    if self.self_collision_algorithm == 2 {
                        let n_virt = self.simulator.as_ref().map(|s| s.num_virtual_vertices).unwrap_or(0);
                        ui.label(
                            egui::RichText::new(format!("Virtual Collider Vertices: {} (Sphere-Sphere)", n_virt))
                                .small()
                                .color(egui::Color32::from_rgb(100, 200, 255)),
                        );
                    } else {
                        if ui.checkbox(&mut self.edge_collision_enabled, "Edge Collision (E-E)").changed() {
                            sc_edge_changed = true;
                        }
                        if self.edge_collision_enabled {
                            if ui.add(egui::Slider::new(&mut self.edge_margin_scale, 0.1..=3.0).text("Edge Margin Scale")).changed() {
                                any_param_changed = true;
                            }
                            if ui.add(egui::Slider::new(&mut self.edge_margin_offset, -0.01..=0.01).text("Edge Margin Offset")).changed() {
                                any_param_changed = true;
                            }
                        }
                        if ui.checkbox(&mut self.enable_normal_untangling, "Normal Untangling").changed() {
                            sc_opts_changed = true;
                        }
                    }

                    if ui.add(egui::Slider::new(&mut self.relief_factor, 0.0..=1.0).text("Relief Factor")).changed() {
                        sc_opts_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.max_displacement_ratio, 0.01..=1.0).text("Max Disp Ratio")).changed() {
                        any_param_changed = true;
                    }
                    if ui.checkbox(&mut self.exclude_neighbors, "Exclude Neighbors").changed() {
                        any_param_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.self_collision_max_iterations, 1..=256).text("Max SC Iterations")).changed() {
                        any_param_changed = true;
                    }

                    ui.horizontal_wrapped(|ui| {
                        ui.label("Coupled Mode:");
                        let prev = self.coupled_mode;
                        for (value, label, hint) in COUPLED_MODES {
                            if ui.selectable_label(self.coupled_mode == value, label)
                                .on_hover_text(hint)
                                .clicked()
                            {
                                self.coupled_mode = value;
                            }
                        }
                        if self.coupled_mode != prev {
                            sc_coupled_changed = true;
                        }
                    });
                    if ui.checkbox(&mut self.coupled_collider, "Coupled Collider").changed() {
                        any_param_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.post_relaxation_iters, 0..=10).text("Post Relaxation Iters")).changed() {
                        any_param_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.substep_interval, 1..=10).text("VT Substep Interval")).changed() {
                        any_param_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.ee_substep_interval, 1..=10).text("EE Substep Interval")).changed() {
                        any_param_changed = true;
                    }

                    if self.self_collision_algorithm == 1 {
                        ui.separator();
                        ui.label(egui::RichText::new("Pair Cache Settings").strong());
                        if ui.checkbox(&mut self.enable_pair_cache, "Enable Pair Cache").changed() {
                            any_param_changed = true;
                        }
                        ui.horizontal(|ui| {
                            ui.label("Margin Mode:");
                            if ui.selectable_label(self.pair_margin_mode == 0, "Const").clicked() {
                                self.pair_margin_mode = 0;
                                any_param_changed = true;
                            }
                            if ui.selectable_label(self.pair_margin_mode == 1, "Dynamic").clicked() {
                                self.pair_margin_mode = 1;
                                any_param_changed = true;
                            }
                        });
                        if ui.add(egui::Slider::new(&mut self.pair_safety_margin, 0.0001..=0.05).text("Safety Margin")).changed() {
                            any_param_changed = true;
                        }
                        if ui.add(egui::Slider::new(&mut self.pair_horizon_scale, 1.0..=5.0).text("Horizon Scale")).changed() {
                            any_param_changed = true;
                        }
                        if ui.add(egui::Slider::new(&mut self.pair_max_horizon, 0.001..=0.1).text("Max Horizon")).changed() {
                            any_param_changed = true;
                        }
                        if ui.add(egui::Slider::new(&mut self.pair_max_pairs, 1024..=262144).text("Max Pairs")).changed() {
                            any_param_changed = true;
                        }
                        if ui.checkbox(&mut self.enable_pair_final_fallback, "Final Fallback").changed() {
                            any_param_changed = true;
                        }
                    }
                });

                ui.separator();
                egui::CollapsingHeader::new("Sewing").default_open(false).show(ui, |ui| {
                    if ui.add(egui::Slider::new(&mut self.sewing_stiffness, 1.0..=100000.0).logarithmic(true).text("Stiffness")).changed() {
                        any_param_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.sewing_shrink_speed, 0.01..=10.0).text("Shrink Speed")).changed() {
                        any_param_changed = true;
                    }
                    if ui.checkbox(&mut self.enable_sewing_lock, "Sewing Lock").changed() {
                        any_param_changed = true;
                    }
                    if self.enable_sewing_lock {
                        if ui.add(egui::Slider::new(&mut self.sewing_lock_distance, 0.001..=0.1).text("Lock Distance")).changed() {
                            any_param_changed = true;
                        }
                    }
                    if ui.checkbox(&mut self.sewing_priority_enabled, "Priority Sewing").changed() {
                        any_param_changed = true;
                    }
                    if self.sewing_priority_enabled {
                        if ui.add(egui::Slider::new(&mut self.sewing_priority_threshold, 0.1..=1.0).text("Threshold")).changed() {
                            any_param_changed = true;
                        }
                        if ui.add(egui::Slider::new(&mut self.sewing_priority_merge_dist, 0.0005..=0.05).text("Merge Dist")).changed() {
                            any_param_changed = true;
                        }
                        if ui.add(egui::Slider::new(&mut self.sewing_priority_ramp_frames, 1..=30).text("Ramp Frames")).changed() {
                            any_param_changed = true;
                        }
                        if ui.add(egui::Slider::new(&mut self.sewing_priority_max_frames, 10..=1200).text("Max Frames")).changed() {
                            any_param_changed = true;
                        }
                    }
                });

                ui.separator();
                egui::CollapsingHeader::new("Simulation").default_open(true).show(ui, |ui| {
                    let grav_label = format!("Gravity ({:.2}x)", self.gravity_scale);
                    let grav_slider = ui.add(egui::Slider::new(&mut self.gravity_scale, 0.0..=5.0).text(grav_label));
                    if grav_slider.changed() {
                        self.gravity = [
                            self.base_gravity[0] * self.gravity_scale,
                            self.base_gravity[1] * self.gravity_scale,
                            self.base_gravity[2] * self.gravity_scale,
                        ];
                        gravity_changed = true;
                    }
                    grav_slider.on_hover_text(format!("Effective Gravity: [{:.2}, {:.2}, {:.2}] m/s²", self.gravity[0], self.gravity[1], self.gravity[2]));

                    if ui.checkbox(&mut self.enable_adaptive_substep, "Adaptive Substeps").changed() {
                        adaptive_changed = true;
                    }
                    if self.enable_adaptive_substep {
                        if ui.add(egui::Slider::new(&mut self.min_substeps, 1..=self.max_substeps).text("Min Substeps")).changed() {
                            adaptive_changed = true;
                        }
                        if ui.add(egui::Slider::new(&mut self.max_substeps, self.min_substeps..=100).text("Max Substeps")).changed() {
                            adaptive_changed = true;
                        }
                        if let Some(ref sim) = self.simulator {
                            ui.label(
                                egui::RichText::new(format!("Effective: {} steps", sim.effective_substeps()))
                                    .small()
                                    .color(egui::Color32::from_rgb(255, 200, 100)),
                            );
                        }
                    } else {
                        if ui.add(egui::Slider::new(&mut self.substeps, 1..=60).text("Substeps")).changed() {
                            any_param_changed = true;
                        }
                    }
                    if ui.add(egui::Slider::new(&mut self.solver_iterations, 1..=10).text("Iterations")).changed() {
                        iterations_changed = true;
                    }
                    if ui.add(egui::Slider::new(&mut self.areal_density, 0.01..=2.0).text("Areal Density (kg/m²)")).changed() {
                        any_param_changed = true;
                    }

                    ui.separator();
                    ui.label(egui::RichText::new("Solver & Adaptive").strong());
                    ui.horizontal(|ui| {
                        ui.label("Solver Mode:");
                        if ui.selectable_label(self.solver_mode == 0, "Gauss-Seidel").clicked() {
                            self.solver_mode = 0;
                            any_param_changed = true;
                        }
                        if ui.selectable_label(self.solver_mode == 1, "Jacobi").clicked() {
                            self.solver_mode = 1;
                            any_param_changed = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Workgroup:");
                        for &sz in &[16, 32, 64] {
                            if ui.selectable_label(self.workgroup_size == sz, format!("{}", sz)).clicked() {
                                self.workgroup_size = sz;
                                any_param_changed = true;
                            }
                        }
                    });
                    if ui.checkbox(&mut self.auto_coupled_on_low_substeps, "Auto Coupled on Low Substeps").changed() {
                        any_param_changed = true;
                    }
                    if ui.checkbox(&mut self.auto_compensate_iterations, "Auto Compensate Iterations").changed() {
                        any_param_changed = true;
                    }
                    if ui.checkbox(&mut self.enable_strain_adaptive, "Strain Adaptive").changed() {
                        any_param_changed = true;
                    }
                    if self.enable_strain_adaptive {
                        if ui.add(egui::Slider::new(&mut self.strain_tolerance, 0.0005..=0.05).text("Strain Tolerance")).changed() {
                            any_param_changed = true;
                        }
                    }

                    ui.add_space(4.0);
                    ui.label("Target FPS:");
                    ui.horizontal_wrapped(|ui| {
                        let is_scene = (self.target_fps - self.scene_fps).abs() < 0.1;
                        if ui.selectable_label(is_scene, format!("Scene ({:.0})", self.scene_fps)).clicked() {
                            self.target_fps = self.scene_fps;
                        }
                        if (self.scene_fps - 30.0).abs() >= 0.1 && ui.selectable_label((self.target_fps - 30.0).abs() < 0.1, "30").clicked() {
                            self.target_fps = 30.0;
                        }
                        if (self.scene_fps - 60.0).abs() >= 0.1 && ui.selectable_label((self.target_fps - 60.0).abs() < 0.1, "60").clicked() {
                            self.target_fps = 60.0;
                        }
                        if (self.scene_fps - 120.0).abs() >= 0.1 && ui.selectable_label((self.target_fps - 120.0).abs() < 0.1, "120").clicked() {
                            self.target_fps = 120.0;
                        }
                        if ui.selectable_label(self.target_fps >= 1000.0, "Max").clicked() {
                            self.target_fps = 1000.0;
                        }
                    });
                    let mut custom_fps = self.target_fps.min(240.0);
                    if ui.add(egui::Slider::new(&mut custom_fps, 10.0..=240.0).text("Custom")).changed() {
                        self.target_fps = custom_fps;
                    }
                });
            });

        // UI操作による物理パラメータ変更の即時一括反映
        if stiffness_changed || air_damping_changed || damping_changed || gravity_changed
            || iterations_changed || adaptive_changed || sc_enabled_changed || sc_algo_changed
            || sc_edge_changed || sc_opts_changed || sc_coupled_changed || any_param_changed
        {
            let config = self.export_sim_config();
            if let Some(ref mut sim) = self.simulator {
                sim.apply_config(&config);
            }
        }

        // 2D オーバーレイ描画 (Pin / Grab マーカー)
        let painter = self.egui_ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("overlay")));
        let screen_size = (config.width as f32, config.height as f32);
        let ppp = window.scale_factor() as f32;

        // ピン留め頂点の描画（赤丸）
        for (&_v_idx, &p_pos) in &self.pinned_verts {
            let world_p = glam::Vec3::from_array(p_pos);
            if let Some((sx, sy)) = self.camera.world_to_screen(world_p, screen_size) {
                let center = egui::pos2(sx / ppp, sy / ppp);
                painter.circle_filled(center, 5.0, egui::Color32::from_rgb(255, 60, 60));
                painter.circle_stroke(center, 5.0, egui::Stroke::new(1.5_f32, egui::Color32::WHITE));
            }
        }

        // ドラッグ中頂点の描画（黄丸 + 接続ライン）
        if let (Some(_v_idx), Some(target_pos)) = (self.grabbed_vert, self.grab_target_pos) {
            let orig_pos = self.grab_initial_pos;
            let orig_screen = self.camera.world_to_screen(orig_pos, screen_size);
            let target_screen = self.camera.world_to_screen(target_pos, screen_size);

            if let (Some((ox, oy)), Some((tx, ty))) = (orig_screen, target_screen) {
                let p_orig = egui::pos2(ox / ppp, oy / ppp);
                let p_target = egui::pos2(tx / ppp, ty / ppp);

                painter.line_segment([p_orig, p_target], egui::Stroke::new(2.0_f32, egui::Color32::YELLOW));
                painter.circle_filled(p_orig, 3.0, egui::Color32::WHITE);
                painter.circle_filled(p_target, 6.0, egui::Color32::from_rgb(255, 220, 0));
                painter.circle_stroke(p_target, 6.0, egui::Stroke::new(1.5_f32, egui::Color32::BLACK));
            }
        }

        let full_output = self.egui_ctx.end_pass();
        if let Some(ref mut state) = self.egui_state {
            state.handle_platform_output(window, full_output.platform_output);
        }

        let Some(ref mut egui_renderer) = self.egui_renderer else { return None; };
        let tris = self.egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, delta) in &full_output.textures_delta.set {
            egui_renderer.update_texture(&gpu_context.device, &gpu_context.queue, *id, delta);
        }

        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [config.width, config.height],
            pixels_per_point: window.scale_factor() as f32,
        };

        let mut encoder = gpu_context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Frame Encoder"),
        });

        egui_renderer.update_buffers(
            &gpu_context.device,
            &gpu_context.queue,
            &mut encoder,
            &tris,
            &screen_descriptor,
        );

        // 3Dシーンレンダーパス
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("3D Scene Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.12, g: 0.14, b: 0.17, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if let Some(ref sim) = self.simulator {
                if self.draw_cloth {
                    renderer.render(&mut pass, sim.vertex_buffer(), true, self.draw_wireframe);
                }
            }
            // コライダーの描画
            if self.draw_colliders {
                renderer.render_colliders(&mut pass);
            }
            // SDF表面ボクセルの描画
            if self.draw_voxels {
                renderer.render_voxels(&mut pass);
            }
            // SDF AABB枠線（3Dライン）の描画
            if self.draw_bbox {
                renderer.render_lines(&mut pass);
            }
        }

        // egui UIレンダーパス
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            }).forget_lifetime();

            egui_renderer.render(&mut pass, &tris, &screen_descriptor);
        }

        for id in &full_output.textures_delta.free {
            egui_renderer.free_texture(id);
        }

        gpu_context.queue.submit(std::iter::once(encoder.finish()));
        let t_pres = Instant::now();
        output.present();
        let pres_ms = t_pres.elapsed().as_secs_f32() * 1000.0;

        let render_ms = render_t0.elapsed().as_secs_f32() * 1000.0;
        self.render_frame_ms = if self.render_frame_ms <= 0.0 { render_ms } else { 0.9 * self.render_frame_ms + 0.1 * render_ms };
        self.render_max_fps = if self.render_frame_ms > 0.0 { 1000.0 / self.render_frame_ms } else { 0.0 };
        self.render_count += 1;
        if pres_ms > 5.0 {
            log::debug!("[GPU] output.present took {:.2} ms", pres_ms);
        }

        demo_to_load
    }

    fn process_tasks(&mut self, event_loop: &ActiveEventLoop) -> bool {
        let mut had_tasks = false;
        while let Ok(task) = self.server.task_rx.try_recv() {
            had_tasks = true;
            match task {
                MainThreadTask::InitScene { data, respond_to } => {
                    self.current_demo = DemoSceneType::None;
                    self.init_scene_from_data(data);
                    let _ = respond_to.send(GuiResponse::Ack { message: "OK".to_string() });
                }
                MainThreadTask::Step { dt, substeps, solver_iterations, respond_to } => {
                    if let Some(ref mut sim) = self.simulator {
                        sim.solver_iterations = solver_iterations;
                        sim.step(dt, substeps);
                        self.frame_seq += 1;
                        if sim.sewing_priority_enabled && sim.sewing_priority_scale() < 1.0 {
                            let n_verts = sim.num_vertices as usize;
                            if self.cached_positions.len() != n_verts {
                                self.cached_positions.resize(n_verts, [0.0; 3]);
                            }
                            let mut flat = vec![0.0f32; n_verts * 3];
                            sim.get_positions_flat(&mut flat);
                            for (i, chunk) in flat.chunks_exact(3).enumerate() {
                                self.cached_positions[i] = [chunk[0], chunk[1], chunk[2]];
                            }
                            sim.update_sewing_priority_from_positions(&self.cached_positions);
                        }
                    }
                    let _ = respond_to.send(GuiResponse::Ack { message: "OK".to_string() });
                }
                MainThreadTask::ApplyPose { respond_to } => {
                    let positions = if let Some(ref mut sim) = self.simulator {
                        let n_verts = sim.num_vertices as usize;
                        if self.cached_positions.len() != n_verts {
                            self.cached_positions.resize(n_verts, [0.0; 3]);
                        }
                        let mut flat = vec![0.0f32; n_verts * 3];
                        sim.get_positions_flat(&mut flat);
                        for (i, chunk) in flat.chunks_exact(3).enumerate() {
                            self.cached_positions[i] = [chunk[0], chunk[1], chunk[2]];
                        }
                        self.cached_positions.clone()
                    } else {
                        self.cached_positions.clone()
                    };
                    if let Ok(mut state) = self.server.shared_state.write() {
                        state.latest_coords = positions.clone();
                        state.applied_pose = Some(positions.clone());
                    }
                    let _ = respond_to.send(GuiResponse::AppliedPose {
                        num_vertices: positions.len() as u32,
                        positions,
                    });
                }
                MainThreadTask::Command(cmd) => match cmd {
                    GuiCommand::Play => {
                        self.is_running = true;
                    }
                    GuiCommand::Pause => {
                        self.is_running = false;
                    }
                    GuiCommand::Reset => {
                        if let Some(ref mut sim) = self.simulator {
                            sim.reset();
                            self.frame_seq = 0;
                            self.cached_positions = self.initial_positions.clone();
                            if let Ok(mut state) = self.server.shared_state.write() {
                                state.latest_coords = self.initial_positions.clone();
                                state.frame_seq = 0;
                            }
                        }
                    }
                    GuiCommand::SetParams(p) => {
                        self.apply_gui_params_update(&p);
                    }
                    GuiCommand::UpdateColliders { colliders, mesh_triangles } => {
                        if let Some(ref mut sim) = self.simulator {
                            Self::register_colliders_to_sim(sim, &colliders, &mesh_triangles);
                        }
                        if let (Some(ref mut r), Some(ref gpu)) = (&mut self.renderer, &self.gpu_context) {
                            r.update_collider_topology(&gpu.device, &colliders, &mesh_triangles);
                        }
                    }
                    GuiCommand::UpdateBoneTransforms { transforms } => {
                        if let Some(ref mut sim) = self.simulator {
                            let gpu_transforms: Vec<cloth_core::simulation::GpuBoneTransform> = transforms.iter().map(|mat| {
                                let m = glam::Mat4::from_cols_array_2d(mat);
                                let inv_m = m.inverse();
                                cloth_core::simulation::GpuBoneTransform {
                                    world_matrix: *mat,
                                    inv_world_matrix: inv_m.to_cols_array_2d(),
                                }
                            }).collect();
                            sim.update_bone_transforms(&gpu_transforms);
                        }
                    }
                    GuiCommand::UpdateElasticScales { edge_indices, scales } => {
                        if let Some(ref mut sim) = self.simulator {
                            sim.set_edge_rest_length_scales(&edge_indices, &scales);
                        }
                    }
                    GuiCommand::UpdatePins { vertex_indices, positions, weights } => {
                        if let Some(ref mut sim) = self.simulator {
                            for i in 0..vertex_indices.len() {
                                sim.set_pin_target(vertex_indices[i], positions[i], weights[i]);
                            }
                        }
                    }
                    GuiCommand::Quit => {
                        event_loop.exit();
                        std::process::exit(0);
                    }
                    _ => {}
                },
            }
        }
        had_tasks
    }
}

impl ApplicationHandler for GuiApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let window_attrs = Window::default_attributes()
                .with_title("Taremin Cloth GUI - High Speed XPBD Engine")
                .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));

            let window = Arc::new(event_loop.create_window(window_attrs).expect("Failed to create window"));
            self.init_gpu(window);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _window_id: WindowId, event: WindowEvent) {
        // egui へイベントを中継
        if let Some(ref mut egui_state) = self.egui_state {
            if let Some(ref window) = self.window {
                let response = egui_state.on_window_event(window, &event);
                if response.repaint {
                    window.request_redraw();
                }
                if response.consumed {
                    return;
                }
            }
        }

        match event {
            WindowEvent::CloseRequested => {
                self.cleanup();
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let (Some(ref mut config), Some(ref surface), Some(ref gpu_context)) =
                    (&mut self.surface_config, &self.surface, &self.gpu_context)
                {
                    config.width = new_size.width.max(1);
                    config.height = new_size.height.max(1);
                    surface.configure(&gpu_context.device, config);
                    self.depth_texture = Some(create_depth_texture(&gpu_context.device, config.width, config.height));
                }
            }
            WindowEvent::ModifiersChanged(new_mods) => {
                self.modifiers = new_mods.state();
            }
            WindowEvent::MouseInput { state, button, .. } => {
                match button {
                    MouseButton::Left => {
                        if state == ElementState::Pressed {
                            if !self.egui_ctx.is_pointer_over_area() {
                                let screen_size = if let Some(ref config) = self.surface_config {
                                    (config.width as f32, config.height as f32)
                                } else {
                                    (1280.0, 720.0)
                                };
                                if let Some(v_idx) = self.pick_vertex(self.last_mouse_pos, screen_size) {
                                    let v_pos = if (v_idx as usize) < self.cached_positions.len() {
                                        glam::Vec3::from_array(self.cached_positions[v_idx as usize])
                                    } else {
                                        glam::Vec3::ZERO
                                    };
                                    self.grabbed_vert = Some(v_idx);
                                    self.grab_initial_pos = v_pos;
                                    self.grab_target_pos = Some(v_pos);
                                    self.grab_plane_point = v_pos;
                                    let view_dir = (self.camera.eye_position() - v_pos).normalize_or_zero();
                                    self.grab_plane_normal = if view_dir.length_squared() > 1e-4 {
                                        view_dir
                                    } else {
                                        glam::Vec3::Z
                                    };

                                    let (ray_origin, ray_dir) = self.camera.screen_to_ray(self.last_mouse_pos, screen_size);
                                    let denom = ray_dir.dot(self.grab_plane_normal);
                                    if denom.abs() > 1e-6 {
                                        let t = (self.grab_plane_point - ray_origin).dot(self.grab_plane_normal) / denom;
                                        self.grab_initial_hit = ray_origin + ray_dir * t;
                                    } else {
                                        self.grab_initial_hit = v_pos;
                                    }

                                    if let Some(ref mut sim) = self.simulator {
                                        sim.set_pin_target(v_idx, [v_pos.x, v_pos.y, v_pos.z], 1.0);
                                    }
                                    self.last_grab_target_pos = Some(v_pos);
                                }
                            }
                        } else if state == ElementState::Released {
                            if let Some(v_idx) = self.grabbed_vert.take() {
                                if !self.pinned_verts.contains_key(&v_idx) {
                                    if let Some(ref mut sim) = self.simulator {
                                        sim.release_pin(v_idx);
                                    }
                                }
                                self.grab_target_pos = None;
                                self.last_grab_target_pos = None;
                            }
                        }
                    }
                    MouseButton::Right | MouseButton::Middle => {
                        if state == ElementState::Pressed {
                            if !self.egui_ctx.is_pointer_over_area() {
                                if self.modifiers.shift_key() {
                                    self.is_panning = true;
                                    self.is_orbiting = false;
                                } else {
                                    self.is_orbiting = true;
                                    self.is_panning = false;
                                }
                            }
                        } else if state == ElementState::Released {
                            self.is_orbiting = false;
                            self.is_panning = false;
                        }
                    }
                    _ => {}
                }
                if let Some(ref window) = self.window {
                    window.request_redraw();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (x, y) = (position.x as f32, position.y as f32);
                let (dx, dy) = (x - self.last_mouse_pos.0, y - self.last_mouse_pos.1);
                self.last_mouse_pos = (x, y);

                let mut need_redraw = false;
                if let Some(v_idx) = self.grabbed_vert {
                    if let Some(ref config) = self.surface_config {
                        let screen_size = (config.width as f32, config.height as f32);
                        let (ray_origin, ray_dir) = self.camera.screen_to_ray(self.last_mouse_pos, screen_size);
                        let denom = ray_dir.dot(self.grab_plane_normal);
                        if denom.abs() > 1e-6 {
                            let t = (self.grab_plane_point - ray_origin).dot(self.grab_plane_normal) / denom;
                            let current_hit = ray_origin + ray_dir * t;
                            let delta = current_hit - self.grab_initial_hit;
                            let target = self.grab_initial_pos + delta;
                            self.grab_target_pos = Some(target);
                            let grab_disp = if let Some(last_pos) = self.last_grab_target_pos {
                                (target - last_pos).length()
                            } else {
                                (target - self.grab_initial_pos).length()
                            };
                            self.last_grab_target_pos = Some(target);
                            if let Some(ref mut sim) = self.simulator {
                                sim.set_pin_target(v_idx, [target.x, target.y, target.z], 1.0);
                                if grab_disp > 1e-4 {
                                    sim.note_external_displacement(grab_disp);
                                }
                            }
                            if self.pinned_verts.contains_key(&v_idx) {
                                self.pinned_verts.insert(v_idx, target.to_array());
                            }
                            need_redraw = true;
                        }
                    }
                } else if self.is_orbiting {
                    self.camera.rotate(dx, dy);
                    need_redraw = true;
                } else if self.is_panning {
                    self.camera.pan(dx, dy);
                    need_redraw = true;
                }

                if need_redraw {
                    if let Some(ref window) = self.window {
                        window.request_redraw();
                    }
                }
            }
            WindowEvent::KeyboardInput {
                event: KeyEvent {
                    state: ElementState::Pressed,
                    physical_key: PhysicalKey::Code(KeyCode::KeyP),
                    ..
                },
                ..
            } => {
                let target_vert = self.grabbed_vert.or_else(|| {
                    if let Some(ref config) = self.surface_config {
                        let screen_size = (config.width as f32, config.height as f32);
                        self.pick_vertex(self.last_mouse_pos, screen_size)
                    } else {
                        None
                    }
                });

                if let Some(v_idx) = target_vert {
                    if self.pinned_verts.contains_key(&v_idx) {
                        self.pinned_verts.remove(&v_idx);
                        if self.grabbed_vert != Some(v_idx) {
                            if let Some(ref mut sim) = self.simulator {
                                sim.release_pin(v_idx);
                            }
                        }
                        log::info!("[App] Unpinned vertex {}", v_idx);
                    } else {
                        let pos = if let Some(target) = self.grab_target_pos.filter(|_| self.grabbed_vert == Some(v_idx)) {
                            target
                        } else if (v_idx as usize) < self.cached_positions.len() {
                            glam::Vec3::from_array(self.cached_positions[v_idx as usize])
                        } else {
                            glam::Vec3::ZERO
                        };
                        self.pinned_verts.insert(v_idx, pos.to_array());
                        if let Some(ref mut sim) = self.simulator {
                            sim.set_pin_target(v_idx, [pos.x, pos.y, pos.z], 1.0);
                        }
                        log::info!("[App] Pinned vertex {} at {:?}", v_idx, pos);
                    }
                    if let Some(ref window) = self.window {
                        window.request_redraw();
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.05,
                };
                self.camera.zoom(scroll);
                if let Some(ref window) = self.window {
                    window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                let t_start = Instant::now();
                let mut t_waited = 0.0f32;

                // 目標FPSに応じた高精度絶対時刻フレームペーシング
                if self.is_running && self.target_fps < 1000.0 {
                    let now = Instant::now();
                    if now < self.next_frame_time {
                        let remaining = self.next_frame_time - now;
                        // 2ms以上余裕があれば、1.5ms手前まで高精度スリープ (timeBeginPeriod(1)が有効なため1ms精度で動作)
                        if remaining > std::time::Duration::from_millis(2) {
                            std::thread::sleep(remaining - std::time::Duration::from_micros(1500));
                        }
                        // 最後の1.5ms未満は超高精度スピン待機でピッタリ目標時刻に合わせる
                        while Instant::now() < self.next_frame_time {
                            std::hint::spin_loop();
                        }
                    }
                    t_waited = t_start.elapsed().as_secs_f32() * 1000.0;
                    let current_now = Instant::now();
                    let target_dt = std::time::Duration::from_secs_f32(1.0 / self.target_fps.max(1.0));
                    if current_now > self.next_frame_time + target_dt {
                        self.next_frame_time = current_now + target_dt;
                    } else {
                        self.next_frame_time += target_dt;
                    }
                }

                // コマンド/タスクキューを処理
                let t_tasks_start = Instant::now();
                self.process_tasks(event_loop);
                let t_tasks = t_tasks_start.elapsed().as_secs_f32() * 1000.0;

                // 物理ステップ実行
                let t_phys_start = Instant::now();
                self.step_physics();
                let t_phys = t_phys_start.elapsed().as_secs_f32() * 1000.0;

                // フレーム描画
                let t_render_start = Instant::now();
                let demo_to_load = self.render_frame();
                let t_render = t_render_start.elapsed().as_secs_f32() * 1000.0;

                // デモシーン変更またはリセット要求の適用
                if let Some(demo) = demo_to_load {
                    self.current_demo = demo;
                    if let Some(scene_data) = demo.create_scene() {
                        self.init_scene_from_data(scene_data);
                        self.is_running = true;
                    }
                }

                // FPS集計 (0.5秒間隔)
                let fps_elapsed = self.last_fps_calc_time.elapsed().as_secs_f32();
                if fps_elapsed >= 0.5 {
                    self.physics_fps = (self.sim_step_count as f32) / fps_elapsed;
                    self.render_fps = (self.render_count as f32) / fps_elapsed;
                    log::debug!("[Profile] phys_fps={:.1}, render_fps={:.1} | wait={:.2}ms, tasks={:.2}ms, phys={:.2}ms, render={:.2}ms",
                        self.physics_fps, self.render_fps, t_waited, t_tasks, t_phys, t_render);
                    self.sim_step_count = 0;
                    self.render_count = 0;
                    self.last_fps_calc_time = Instant::now();
                }

                let is_interacting = self.is_orbiting || self.is_panning || self.grabbed_vert.is_some();

                if self.is_running {
                    // 次フレームの再描画を即座に要求 (イベントループのディスパッチ遅延は次回フレームの先頭待機で自然に吸収される)
                    if let Some(ref window) = self.window {
                        window.request_redraw();
                    }
                } else if is_interacting {
                    // 一時停止中でもカメラ・ドラッグ操作中は滑らかに描画 (最大120FPS)
                    let target_dt = std::time::Duration::from_secs_f32(1.0 / 120.0);
                    let elapsed = self.last_sim_time.elapsed();
                    if elapsed < target_dt {
                        std::thread::sleep(target_dt - elapsed);
                    }
                    if let Some(ref window) = self.window {
                        window.request_redraw();
                    }
                } else {
                    // 完全静止時: 再描画リクエストを出さずに待機 (GPU使用率0%)
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let had_tasks = self.process_tasks(event_loop);
        if had_tasks {
            if let Some(ref window) = self.window {
                window.request_redraw();
            }
        }

        if self.is_running {
            event_loop.set_control_flow(winit::event_loop::ControlFlow::Poll);
            if let Some(ref window) = self.window {
                window.request_redraw();
            }
        } else {
            // 一時停止中: 20ms後に再度起きてタスクをチェック (CPU使用率はほぼ0%)
            event_loop.set_control_flow(winit::event_loop::ControlFlow::WaitUntil(
                Instant::now() + std::time::Duration::from_millis(20),
            ));
        }
    }
}

fn create_depth_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Depth Texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

impl Drop for GuiApp {
    fn drop(&mut self) {
        self.cleanup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::GuiSelfCollisionData;

    #[test]
    fn sync_ui_and_params_update_preserve_all_sim_config_fields() {
        let init_data = SceneInitData {
            object_name: "TestGarment".to_string(),
            positions: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
            faces: vec![[0, 1, 2]],
            edges: vec![[0, 1], [1, 2], [2, 0]],
            sewing_springs: Some(vec![[0, 1]]),
            inv_masses: vec![0.0, 1.0, 1.0],
            layer_ids: None,
            layer_id: 2,
            thickness: 0.008,
            areal_density: 0.35,
            enable_coarse_constraints: true,
            stiffness: 2500.0,
            compression_stiffness: 1800.0,
            shear_stiffness: 900.0,
            bending_stiffness: 15.0,
            air_damping: 0.25,
            tension_damping: 3.5,
            compression_damping: 4.5,
            shear_damping: 2.25,
            bending_damping: 0.75,
            gravity: [0.0, 0.0, -4.905],
            gravity_scale: 0.5,
            sewing_shrink_speed: 0.42,
            sewing_stiffness: 25000.0,
            enable_sewing_lock: false,
            sewing_lock_distance: 0.035,
            sewing_priority_enabled: true,
            sewing_priority_threshold: 0.85,
            sewing_priority_merge_dist: 0.007,
            sewing_priority_ramp_frames: 6,
            sewing_priority_max_frames: 300,
            workgroup_size: 64,
            solver_mode: 1,
            solver_iterations: 7,
            substeps: 24,
            enable_adaptive_substep: true,
            min_substeps: 6,
            max_substeps: 48,
            auto_coupled_on_low_substeps: false,
            auto_compensate_iterations: false,
            enable_strain_adaptive: false,
            strain_tolerance: 0.012,
            self_collision: Some(GuiSelfCollisionData {
                enabled: true,
                coupled_mode: 3,
                post_relaxation_iters: 4,
                relief_factor: 0.65,
                max_displacement_ratio: 0.35,
                exclude_neighbors: false,
                enable_normal_untangling: false,
                max_iterations: 192,
                substep_interval: 3,
                enable_edge_collision: true,
                edge_margin_scale: 1.5,
                edge_margin_offset: 0.002,
                enable_pair_cache: true,
                pair_cache_margin_mode: 0,
                pair_cache_safety_margin: 0.009,
                pair_cache_horizon_scale: 1.8,
                pair_cache_max_horizon: 0.035,
                pair_cache_max_pairs: 16384,
                enable_pair_cache_final_fallback: false,
                self_collision_algorithm: 1,
                coupled_collider: true,
                ee_substep_interval: 2,
            }),
            bone_sdf: None,
            colliders: Vec::new(),
            mesh_triangles: Vec::new(),
            elastic_bands: None,
            fps: Some(30.0),
            voxels: Vec::new(),
            extra_lines: Vec::new(),
        };

        let expected_cfg = init_data.to_sim_config();
        let mut app = GuiApp::new(TcpServerHandle::new_dummy_for_test(), DemoSceneType::None);
        app.sync_ui_from_sim_config(&expected_cfg);
        assert_eq!(app.export_sim_config(), expected_cfg);

        // 単一スライダー更新を模した GuiParamsUpdate 適用後も他の全50パラメータが破壊されないこと
        let update = GuiParamsUpdate {
            bending_stiffness: Some(42.0),
            ..Default::default()
        };
        app.apply_gui_params_update(&update);
        let after = app.export_sim_config();
        let mut expected_after = expected_cfg.clone();
        expected_after.bending_stiffness = 42.0;
        assert_eq!(after, expected_after);
    }
}
