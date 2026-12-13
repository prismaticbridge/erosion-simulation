use std::{path::PathBuf, sync::LazyLock};

use serde::Deserialize;

const NUM_HILLSHADE_INTERVALS: usize = 5;
//search this to find index to lookup table
const HILLSHADING_THRESHOLDS: [f32; NUM_HILLSHADE_INTERVALS + 1] = [0.1, 0.2, 0.4, 0.6, 0.85, 1.0];
//Lookup table to mapping heightmap values to terrain colors
const HILLSHADING_COLORS: [[f32; 4]; NUM_HILLSHADE_INTERVALS + 1] = [
    [0.6, 0.6, 0.3, 1.0],
    [0.15, 0.3, 0.15, 1.0],
    [0.3, 0.45, 0.3, 1.0],
    [0.5, 0.5, 0.35, 1.0],
    [0.4, 0.36, 0.33, 1.0],
    [1.0, 1.0, 1.0, 1.0],
];

pub fn map_to_color(height: f32) -> [f32; 4] {
    if height <= HILLSHADING_THRESHOLDS[0] {
        return HILLSHADING_COLORS[0];
    }
    let last_idx = NUM_HILLSHADE_INTERVALS;
    if height >= HILLSHADING_THRESHOLDS[last_idx] {
        return HILLSHADING_COLORS[last_idx];
    }

    let result = HILLSHADING_THRESHOLDS.binary_search_by(|f| f.total_cmp(&height));
    let index = match result {
        Ok(i) => i,
        Err(i) => i - 1,
    };

    let first = HILLSHADING_COLORS[index];
    let second = HILLSHADING_COLORS[index + 1];

    let lerp_value = (height - HILLSHADING_THRESHOLDS[index])
        / (HILLSHADING_THRESHOLDS[index + 1] - HILLSHADING_THRESHOLDS[index]);

    let color = [
        second[0] * lerp_value + first[0] * (1.0 - lerp_value),
        second[1] * lerp_value + first[1] * (1.0 - lerp_value),
        second[2] * lerp_value + first[2] * (1.0 - lerp_value),
        1.0,
    ];

    color
}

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
