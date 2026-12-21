use std::{path::PathBuf, sync::LazyLock};

use honeycomb_3d::PipelineConfig;
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Config {
    pub map_scale: f32,
    pub world_height: f32,
    pub iterations: u32,
    pub erosion_iterations_per_frame: u32,
    pub fbm_resolution: u32,
    pub fbm_octaves: u32,
    pub fbm_persistence: f64,
    pub terrain_scale_vertical: f64,
    pub terrain_height_offset: f32,
    pub save_intermediate_images: bool,
}

pub const SHADER_DIRECTORY: LazyLock<PathBuf> = LazyLock::new(|| {
    if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
        PathBuf::from(manifest_dir).join("shaders")
    } else {
        // Fallback for standalone release distributions outside of cargo
        let mut exe_path = std::env::current_exe().expect("Error: failed to get exe path");
        exe_path.push("shaders");
        exe_path
    }
});

pub const CONFIG: LazyLock<Config> = LazyLock::new(|| {
    let config_str = std::fs::read_to_string("params.yaml").expect("Failed to read params file");
    noyalib::from_str(&config_str).expect("Failed to parse params file")
});

pub fn skybox_pipeline_config() -> PipelineConfig<'static> {
    let mut config = PipelineConfig::from_wgsl(include_str!("../shaders/skybox.wgsl"));
    config.label = "skybox pipeline";
    config.primitive.cull_mode = None;
    config.depth_stencil.depth_write_enabled = Some(false);
    config.depth_stencil.depth_compare = None;
    config.blend = wgpu::BlendState::REPLACE;
    config.render_order = -1;
    config
}

static LIGHT_DIRECTION_BIND_GROUP_LAYOUTS: &[wgpu::BindGroupLayoutDescriptor] =
    &[wgpu::BindGroupLayoutDescriptor {
        label: Some("light direction"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    }];

pub fn terrain_pipeline_config() -> PipelineConfig<'static> {
    let mut config = PipelineConfig::new(SHADER_DIRECTORY.join("render_terrain.wgsl"));
    config.label = "terrain pipeline";
    config.extra_layouts = LIGHT_DIRECTION_BIND_GROUP_LAYOUTS;
    config
}
