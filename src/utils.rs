use std::{path::PathBuf, sync::LazyLock};

use serde::Deserialize;

#[derive(Deserialize)]
pub struct Config {
    pub map_scale: f32,
    pub world_height: f32,
    pub iterations: u32,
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
