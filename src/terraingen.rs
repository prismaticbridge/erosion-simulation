use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

use bytemuck::NoUninit;
use honeycomb_3d::{GpuContext, vertex::Vertex};
use image::ImageBuffer;
use noise::{NoiseFn, Perlin};
use wgpu::{ShaderModuleDescriptor, SubmissionIndex, util::DeviceExt};

use crate::{
    chunk::Chunk,
    configs::{CONFIG, Config, SHADER_DIRECTORY},
    map::{CHUNK_HEIGHTMAP_SIZE, CHUNK_SIZE, PAD_SIZE},
};

const WORKGROUP_SIZE: u32 = 16;
pub const EROSION_REGION_SIZE: usize = CHUNK_SIZE + PAD_SIZE * 2;

fn copy_region(
    encoder: &mut wgpu::CommandEncoder,
    src_texture: &wgpu::Texture,
    dst_texture: &wgpu::Texture,
    src_pt: (usize, usize),
    dst_pt: (usize, usize),
    size: (usize, usize),
) {
    let origin = wgpu::Origin3d {
        x: src_pt.0 as u32,
        y: src_pt.1 as u32,
        z: 0,
    };
    let dst = wgpu::Origin3d {
        x: dst_pt.0 as u32,
        y: dst_pt.1 as u32,
        z: 0,
    };
    let copy_size = wgpu::Extent3d {
        width: size.0 as u32,
        height: size.1 as u32,
        depth_or_array_layers: 1,
    };
    encoder.copy_texture_to_texture(
        wgpu::TexelCopyTextureInfoBase {
            texture: src_texture,
            mip_level: 0,
            origin,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyTextureInfoBase {
            texture: dst_texture,
            mip_level: 0,
            origin: dst,
            aspect: wgpu::TextureAspect::All,
        },
        copy_size,
    );
}

#[derive(Clone, Copy, Debug)]
enum ChunkGenerationState {
    Idle,
    ErosionSetup {
        x: i32,
        y: i32,
    },
    Eroding {
        x: i32,
        y: i32,
        iteration: u32,
        heightmap_index: usize,
        water_sediment_index: usize,
    },
    Mesh {
        x: i32,
        y: i32,
    },
}

pub struct TerrainGenContext {
    // These are GPU objects required for chunk generation
    accumulate_pipeline: wgpu::ComputePipeline,
    erosion_pipeline: wgpu::ComputePipeline,
    advect_pipeline: wgpu::ComputePipeline,
    // thermal_pipeline: wgpu::ComputePipeline,
    rain_bind_group: wgpu::BindGroup,
    sobel_read_bind_group: wgpu::BindGroup,
    sobel_write_bind_group: wgpu::BindGroup,
    heightmap_bind_groups: [wgpu::BindGroup; 2],
    water_sediment_bind_groups: [wgpu::BindGroup; 2],
    //ping pong textures that are swapped every iteration
    //these aren't needed, but if they get dropped wgpu frees them and then the shaders all crash
    _rain_texture: wgpu::Texture,
    _gradient_texture: wgpu::Texture,
    pub heightmap_textures: [wgpu::Texture; 2], // gets read at the end
    water_sediment_textures: [wgpu::Texture; 2],

    gpu: Arc<GpuContext>,

    // chunk mesh generation (compute, see shaders/build_mesh.wgsl)
    mesh_pipeline: wgpu::ComputePipeline,
    mesh_bind_group_layout: wgpu::BindGroupLayout,
    mesh_params_buffer: wgpu::Buffer,

    state: ChunkGenerationState,
    chunk_generations_queue: VecDeque<(i32, i32)>,

    // water_sediment_index: u8,
    texture_size: wgpu::Extent3d,
}

fn create_2d_texture(
    device: &wgpu::Device,
    label: &'static str,
    size: wgpu::Extent3d,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

pub struct LayoutDimensions {
    bytes_per_pixel: u32,
    padded_bytes_per_row: u32,
    buffer_size: u32,
    width: u32,
    height: u32,
    channels: u32,
}

pub fn get_layout_dimensions(texture: &wgpu::Texture) -> LayoutDimensions {
    let bytes_per_pixel = texture
        .format()
        .target_pixel_byte_cost()
        .expect("Cannot get pixels per byte for a texture");
    let unpadded_bytes_per_row = texture.width() * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = (unpadded_bytes_per_row + align - 1) & !(align - 1);
    let buffer_size = texture.height() * padded_bytes_per_row;

    let channels = texture.format().components() as u32;

    LayoutDimensions {
        bytes_per_pixel: bytes_per_pixel,
        padded_bytes_per_row,
        buffer_size,
        width: texture.width(),
        height: texture.height(),
        channels,
    }
}

/// Get the dimesions for region copy from a specified chunk's heightmap to the erosion heightmap
fn get_setup_chunk_copy_dimensions(region: i32, // either x or y
) -> (usize, usize, usize) {
    let src = match region {
        -1 => CHUNK_SIZE - PAD_SIZE + 1,
        _ => 1,
    };
    let dst = match region {
        -1 => 0,
        0 => PAD_SIZE,
        1 => CHUNK_SIZE + PAD_SIZE,
        _ => unreachable!(),
    };
    let size = match region {
        0 => CHUNK_SIZE,
        _ => PAD_SIZE,
    };

    return (src, dst, size);
}

/// Get the dimesions for region writeback from the erosion heightmap to specified chunk's heightmap
fn get_writeback_chunk_copy_dimensions(region: i32) -> (usize, usize, usize) {
    debug_assert!(region >= -1 && region <= 1);
    let src = match region {
        -1 => 0,
        0 => PAD_SIZE - 1,
        1 => CHUNK_SIZE + PAD_SIZE - 1,
        _ => unreachable!(),
    };
    let dst = match region {
        -1 => CHUNK_SIZE - PAD_SIZE + 1,
        _ => 0,
    };
    let size = match region {
        -1 => PAD_SIZE + 2,
        0 => CHUNK_SIZE + 3,
        1 => PAD_SIZE + 1,
        _ => unreachable!(),
    };

    return (src, dst, size);
}

/// Get the starting vertex and vertex count along one axis for regenerating the
/// part of an adjacent chunk mesh affected by writeback.
fn get_adjacent_mesh_update_dimensions(region: i32) -> (usize, usize) {
    let (_, dst, size) = get_writeback_chunk_copy_dimensions(region);
    // A vertex reads heightmap texels `v..=v + 2` (its center plus both neighbors
    // for the normal), while changed texels are `dst..dst + size`.
    let start = dst.saturating_sub(2);
    let end = (dst + size - 1).min(CHUNK_SIZE) + 1;
    return (start, end - start);
}

fn read_to_buffer(
    texture: &wgpu::Texture,
    output_buffer: &mut wgpu::Buffer,
    dimensions: &LayoutDimensions,
    encoder: &mut wgpu::CommandEncoder,
) {
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfoBase {
            texture: texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfoBase {
            buffer: output_buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(dimensions.padded_bytes_per_row),
                rows_per_image: Some(dimensions.height),
            },
        },
        wgpu::Extent3d {
            width: dimensions.width,
            height: dimensions.height,
            depth_or_array_layers: 1,
        },
    );
}

fn read_to_cpu(
    buffer: &wgpu::Buffer,
    cpu_dest: &mut Vec<u8>,
    device: &wgpu::Device,
    submission_index: Option<SubmissionIndex>,
    dimensions: &LayoutDimensions,
) {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        tx.send(result).unwrap();
    });

    let _ = device
        .poll(wgpu::PollType::Wait {
            submission_index: submission_index,
            timeout: None,
        })
        .inspect_err(|e| eprintln!("Failed to poll device: {e}"));

    if rx.recv().is_ok() {
        if let Ok(read_data_slice) = slice.get_mapped_range() {
            let unpadded_bytes_per_row = dimensions.width * dimensions.bytes_per_pixel;
            for chunk in read_data_slice.chunks(dimensions.padded_bytes_per_row as usize) {
                cpu_dest.extend_from_slice(&chunk[..unpadded_bytes_per_row as usize]);
            }
        }
        buffer.unmap();
    } else {
        eprintln!("Error: failed to read data from gpu buffer");
    }
}

pub fn save_heightmap(
    texture: &wgpu::Texture,
    file: &str,
    mut encoder: wgpu::CommandEncoder,
    gpu: &GpuContext,
) {
    let layout_dimensions = get_layout_dimensions(&texture);
    // allocate a buffer of the correct size
    // let mut temp_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
    //     label: None,
    //     size: layout_dimensions.buffer_size as u64,
    //     usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    //     mapped_at_creation: false,
    // });

    let mut temp_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: layout_dimensions.buffer_size as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // finish the compute pass
    read_to_buffer(&texture, &mut temp_buffer, &layout_dimensions, &mut encoder);
    let mut output_data = Vec::with_capacity(
        (layout_dimensions.width * layout_dimensions.height * layout_dimensions.bytes_per_pixel)
            as usize,
    );
    let submission_index = gpu.queue.submit([encoder.finish()]);
    read_to_cpu(
        &mut temp_buffer,
        &mut output_data,
        &gpu.device,
        submission_index,
        &layout_dimensions,
    );

    let output_floats: &[f32] = bytemuck::cast_slice(&output_data);

    // AI-generated snippet to print metrics, TODO delete it
    let mut max = 0.0;
    if !output_floats.is_empty() {
        let mut min = output_floats[0];
        let mut sum = 0.0;

        for &val in output_floats {
            if val < min {
                min = val;
            }
            if val > max {
                max = val;
            }
            sum += val;
        }

        let avg = sum / output_floats.len() as f32;
        println!(
            "Texture Stats -> Min: {:.4}, Max: {:.4}, Avg: {:.4}",
            min, max, avg
        );
    } else {
        println!("Texture Stats -> Buffer is empty");
    }

    let channels = layout_dimensions.channels;

    match channels {
        1 => {
            let mut img: ImageBuffer<image::Luma<u16>, Vec<u16>> =
                ImageBuffer::new(layout_dimensions.width, layout_dimensions.height);

            for (x, y, pixel) in img.enumerate_pixels_mut() {
                let idx = (y * layout_dimensions.width + x) as usize;
                let val_f32 = output_floats[idx];
                let val_u16 = (val_f32.clamp(0.0, 1.0) * 65535.0) as u16;

                *pixel = image::Luma([val_u16]);
            }

            let _ = img
                .save(file)
                .inspect_err(|e| eprintln!("Failed to save image to file: {e}"));
        }
        2 | 3 => {
            let mut img: ImageBuffer<image::Rgb<u16>, Vec<u16>> =
                ImageBuffer::new(layout_dimensions.width, layout_dimensions.height);

            for (x, y, pixel) in img.enumerate_pixels_mut() {
                let base_idx = ((y * layout_dimensions.width + x) * channels as u32) as usize;

                let r_f32 = output_floats[base_idx];
                let g_f32 = output_floats[base_idx + 1];
                let b_f32 = if channels == 3 {
                    output_floats[base_idx + 2]
                } else {
                    0.0 // Pad blue channel to 0 for 2-channel textures
                };

                let r = (r_f32.clamp(0.0, 1.0) * 65535.0) as u16;
                let g = (g_f32.clamp(0.0, 1.0) * 65535.0) as u16;
                let b = (b_f32.clamp(0.0, 1.0) * 65535.0) as u16;

                *pixel = image::Rgb([r, g, b]);
            }

            let _ = img
                .save(file)
                .inspect_err(|e| eprintln!("Failed to save image to file: {e}"));
        }
        other => {
            eprintln!("Unsupported channel count ({other}) in save_heightmap");
        }
    }
}

/// Uploads the raw bytes of a slice to a gpu texture
fn upload_to_texture<T: NoUninit>(
    texture: &mut wgpu::Texture,
    data: &[T],
    gpu: &GpuContext,
    layout: LayoutDimensions,
) {
    let bytes = bytemuck::cast_slice(data);
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            // use the texture's pixel size, not size_of::<T>(), so multi-channel
            // formats (Rg32Float) get the right row pitch
            bytes_per_row: Some(layout.width * layout.bytes_per_pixel),
            rows_per_image: Some(layout.height),
        },
        wgpu::Extent3d {
            width: layout.width,
            height: layout.height,
            depth_or_array_layers: 1,
        },
    );
}

/// Generates a random 0..=1 noise field, box-blurs it by `blur_radius` texels
/// wraps at the edges so the result stays tileable
/// uploads it to a new R32Float texture
pub fn create_noise_map(size: wgpu::Extent3d, blur_radius: u32) -> Vec<f32> {
    let width = size.width as usize;
    let height = size.height as usize;

    // White noise from a cheap LCG, so we don't need a rand dependency.
    let mut state: u32 = 0x1234_5678;
    let mut noise = vec![0.0f32; width * height];
    for value in &mut noise {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *value = (state >> 8) as f32 / (1u32 << 24) as f32;
    }

    // Separable box blur: horizontal pass into `tmp`, vertical pass into `blurred`.
    let radius = blur_radius as isize;
    let kernel = (2 * radius + 1) as f32;
    let mut tmp = vec![0.0f32; noise.len()];
    let mut blurred = vec![0.0f32; noise.len()];
    for y in 0..height {
        for x in 0..width {
            let mut sum = 0.0;
            for dx in -radius..=radius {
                let sx = (x as isize + dx).rem_euclid(width as isize) as usize;
                sum += noise[y * width + sx];
            }
            tmp[y * width + x] = sum / kernel;
        }
    }
    for y in 0..height {
        for x in 0..width {
            let mut sum = 0.0;
            for dy in -radius..=radius {
                let sy = (y as isize + dy).rem_euclid(height as isize) as usize;
                sum += tmp[sy * width + x];
            }
            blurred[y * width + x] = sum / kernel;
        }
    }

    return blurred;
}

/// Generates an initial heightmap using Fractional Brownian Motion
/// Modifies input in-place
pub fn generate_chunkable_fbm(
    input: &mut [f32],
    start: (i32, i32),
    end: (i32, i32),
    offset: (i32, i32), // noise offset
    stride: i32,
    config: &Config,
    seed: u32,
) {
    let base_res = (config.fbm_resolution, config.fbm_resolution);
    let octaves = config.fbm_octaves;
    let persistence = config.fbm_persistence;
    let mut amplitude = config.terrain_scale_vertical;
    // let mut total_amplitude = 0.0;
    let mut freq_mult = 1;

    let perlin = Perlin::new(seed);

    for _ in 0..octaves {
        let res = (base_res.0 * freq_mult, base_res.1 * freq_mult);
        for y in start.1..end.1 {
            for x in start.0..end.0 {
                // Map coordinates to the frequency resolution scale
                let nx = ((x + offset.0) as f64 / CHUNK_SIZE as f64) * res.0 as f64;
                let ny = ((y + offset.1) as f64 / CHUNK_SIZE as f64) * res.1 as f64;
                let val = perlin.get([nx, ny]);

                let idx = (y * stride as i32 + x) as usize;
                input[idx] += (val * amplitude) as f32;
            }
        }

        amplitude *= persistence;
        freq_mult *= 2;
    }

    // remap height values according to height offset
    // vertical scale already applied in the loop, just need to apply offset
    for y in start.1..end.1 as i32 {
        for x in start.0..end.0 as i32 {
            let idx = (y * stride as i32 + x) as usize;
            input[idx] += config.terrain_height_offset;
        }
    }
}

impl TerrainGenContext {
    pub fn new(gpu: Arc<GpuContext>) -> Self {
        let texture_size = wgpu::Extent3d {
            width: EROSION_REGION_SIZE as u32,
            height: EROSION_REGION_SIZE as u32,
            depth_or_array_layers: 1,
        };

        //Bind groups
        //index 0 rain, read-only
        let rain_bind_group_layout =
            gpu.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("accumulate bind group laytou"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::ReadOnly,
                            format: wgpu::TextureFormat::R32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    }],
                });

        //index 1 sobel gradients / velocity
        //erosion shader writes, advection shader reads, so more efficient to split
        let sobel_read_bind_group_layout =
            gpu.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("sobel read bind group layout"),
                    entries: &[
                        //normalized sobel gradients
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::ReadOnly,
                                format: wgpu::TextureFormat::Rg32Float,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                            count: None,
                        },
                    ],
                });
        let sobel_write_bind_group_layout =
            gpu.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("sobel write bind group layout"),
                    entries: &[
                        //normalized sobel gradients
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format: wgpu::TextureFormat::Rg32Float,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                            count: None,
                        },
                    ],
                });

        //index 2 heightmap
        //ping pong texture since its sampled and written in the erosion shader
        let heightmap_bind_group_layout =
            gpu.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("heightmap bind group layout"),
                    entries: &[
                        //heightmap texture
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        //sampler for heightmap texture
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                        //texture to write height map
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format: wgpu::TextureFormat::R32Float,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                            count: None,
                        },
                    ],
                });

        //index 3 water and sediment
        //ping pong texture since its sampled and written in the advection shader
        let water_sediment_bind_group_layout =
            gpu.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("water and sediment bind group"),
                    entries: &[
                        //water and sediment
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format: wgpu::TextureFormat::Rg32Float,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                            count: None,
                        },
                    ],
                });

        //First compute pass: accumulate
        //handles rain and evaporation
        let accumulate_pipeline_layout =
            gpu.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("accumulate pipeline layout"),
                    bind_group_layouts: &[
                        Some(&rain_bind_group_layout),
                        None,
                        None,
                        Some(&water_sediment_bind_group_layout),
                    ],
                    immediate_size: 0,
                });
        let accumulate_shader_path = SHADER_DIRECTORY.join("accumulate.wgsl");
        let accumulate_shader_source = std::fs::read_to_string(&accumulate_shader_path).expect(
            &format!("Failed to read {}", accumulate_shader_path.display()),
        );
        let accumulate_shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("accumulate shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(accumulate_shader_source)),
        });
        let accumulate_pipeline =
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("accumulate pipeline"),
                    layout: Some(&accumulate_pipeline_layout),
                    module: &accumulate_shader,
                    entry_point: None,
                    compilation_options: Default::default(),
                    cache: Default::default(),
                });

        // Second compute pass: erosion
        // Computes sobel gradients, normalizes them
        // Offsets coordinates by gradient and calculate delta height from that location
        // Calculates velocity and sediment capacity
        // Deposits sediment
        // NOTE: the downhill lookup is bilinear (map_coordinates(order=1) in
        // erosion.py), so the sampler must filter. R32Float/Rg32Float filtering
        // requires the FLOAT32_FILTERABLE feature.
        let erosion_pipeline_layout =
            gpu.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("sobel pipeline layout"),
                    bind_group_layouts: &[
                        None,
                        Some(&sobel_write_bind_group_layout),
                        Some(&heightmap_bind_group_layout),
                        Some(&water_sediment_bind_group_layout),
                    ],
                    immediate_size: 0,
                });
        let erosion_shader_path = SHADER_DIRECTORY.join("erosion.wgsl");
        let erosion_shader_source = std::fs::read_to_string(&erosion_shader_path)
            .expect(&format!("Failed to read {}", erosion_shader_path.display()));
        let erosion_shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("sobel shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(erosion_shader_source)),
        });
        let erosion_pipeline =
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("sobel pipeline"),
                    layout: Some(&erosion_pipeline_layout),
                    module: &erosion_shader,
                    entry_point: None,
                    compilation_options: Default::default(),
                    cache: Default::default(),
                });

        // Third shader pass: advection
        let advect_pipeline_layout =
            gpu.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("advect pipeline layout"),
                    bind_group_layouts: &[
                        None,
                        Some(&sobel_read_bind_group_layout),
                        None,
                        Some(&water_sediment_bind_group_layout),
                    ],
                    immediate_size: 0,
                });
        let advection_shader_path = SHADER_DIRECTORY.join("advect.wgsl");
        let advect_shader_source = std::fs::read_to_string(&advection_shader_path).expect(
            &format!("Failed to read {}", advection_shader_path.display()),
        );
        let advect_shader = gpu.device.create_shader_module(ShaderModuleDescriptor {
            label: Some("advection shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(advect_shader_source)),
        });
        let advect_pipeline =
            gpu.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("advect pipeline"),
                    layout: Some(&advect_pipeline_layout),
                    module: &advect_shader,
                    entry_point: None,
                    compilation_options: Default::default(),
                    cache: Default::default(),
                });

        let mut rain_texture = create_2d_texture(
            &gpu.device,
            "rain noise",
            texture_size,
            wgpu::TextureFormat::R32Float,
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
        );
        {
            let noise = create_noise_map(texture_size, 1);
            let layout = get_layout_dimensions(&rain_texture);
            upload_to_texture(&mut rain_texture, &noise, &gpu, layout);
        }

        let gradient_texture = create_2d_texture(
            &gpu.device,
            "sobel gradients",
            texture_size,
            wgpu::TextureFormat::Rg32Float,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        );

        let heightmap_textures = [
            create_2d_texture(
                &gpu.device,
                "terrain heightmap",
                texture_size,
                wgpu::TextureFormat::R32Float,
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::STORAGE_BINDING,
            ),
            create_2d_texture(
                &gpu.device,
                "terrain heightmap",
                texture_size,
                wgpu::TextureFormat::R32Float,
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::STORAGE_BINDING,
            ),
        ];

        // TODO delete COPY_SRC from both of these
        let mut water_sediment_textures = [
            create_2d_texture(
                &gpu.device,
                "water",
                texture_size,
                wgpu::TextureFormat::Rg32Float,
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            ),
            create_2d_texture(
                &gpu.device,
                "sediment",
                texture_size,
                wgpu::TextureFormat::Rg32Float,
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            ),
        ];

        {
            // storage textures are not guaranteed to start zeroed, and the first
            // accumulate/advect passes read before writing, so clear them
            let layout = get_layout_dimensions(&water_sediment_textures[0]);
            let zeros = vec![0.0f32; (layout.width * layout.height * 2) as usize];
            for texture in &mut water_sediment_textures {
                upload_to_texture(texture, &zeros, &gpu, get_layout_dimensions(texture));
            }
        }

        let rain_view = rain_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let heightmap_views = [
            heightmap_textures[0].create_view(&wgpu::TextureViewDescriptor::default()),
            heightmap_textures[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];
        let water_sediment_views = [
            water_sediment_textures[0].create_view(&wgpu::TextureViewDescriptor::default()),
            water_sediment_textures[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];
        let gradient_view = gradient_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let heightmap_sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("terrain heightmap sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let rain_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rain bind group"),
            layout: &rain_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&rain_view),
            }],
        });

        let sobel_read_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sobel bind group"),
            layout: &sobel_read_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&gradient_view),
            }],
        });

        let sobel_write_bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sobel bind group"),
            layout: &sobel_write_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&gradient_view),
            }],
        });

        let heightmap_bind_groups = [
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("heightmap bind group"),
                layout: &heightmap_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&heightmap_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&heightmap_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&heightmap_views[1]),
                    },
                ],
            }),
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("heightmap bind group"),
                layout: &heightmap_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&heightmap_views[1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&heightmap_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&heightmap_views[0]),
                    },
                ],
            }),
        ];

        let water_sediment_bind_groups = [
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ping water sediment group"),
                layout: &water_sediment_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&water_sediment_views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&water_sediment_views[1]),
                    },
                ],
            }),
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ping water sediment group"),
                layout: &water_sediment_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&water_sediment_views[1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&water_sediment_views[0]),
                    },
                ],
            }),
        ];

        // chunk mesh generation pipeline
        let mesh_shader_path = SHADER_DIRECTORY.join("build_mesh.wgsl");
        let mesh_shader_source = std::fs::read_to_string(&mesh_shader_path)
            .expect(&format!("Failed to read {}", mesh_shader_path.display()));
        let mesh_shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("build mesh shader"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(mesh_shader_source)),
            });

        let mesh_bind_group_layout =
            gpu.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("build mesh bind group layout"),
                    entries: &[
                        // 0: chunk heightmap, read with textureLoad
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        // 1: generation parameters (map_scale, world_height)
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        // 2: vertex buffer, written as a storage buffer
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        // 3: pixel offset as a uniform
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });

        let mesh_pipeline_layout =
            gpu.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("build mesh pipeline layout"),
                    bind_group_layouts: &[Some(&mesh_bind_group_layout)],
                    immediate_size: 0,
                });

        let mesh_pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("build mesh pipeline"),
                layout: Some(&mesh_pipeline_layout),
                module: &mesh_shader,
                entry_point: None,
                compilation_options: Default::default(),
                cache: Default::default(),
            });

        let mesh_params_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("build mesh params"),
                contents: bytemuck::cast_slice(&[
                    CONFIG.map_scale,
                    CONFIG.world_height,
                    0.0f32,
                    0.0f32,
                ]),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        Self {
            accumulate_pipeline,
            erosion_pipeline,
            advect_pipeline,
            // thermal_pipeline,
            rain_bind_group,
            sobel_read_bind_group,
            sobel_write_bind_group,
            heightmap_bind_groups,
            water_sediment_bind_groups,
            //for some textures the rust-side handle is never used
            //so prefix with underscore to prevent rustc warning
            _rain_texture: rain_texture,
            _gradient_texture: gradient_texture,
            heightmap_textures,
            water_sediment_textures,
            gpu,
            mesh_pipeline,
            mesh_bind_group_layout,
            mesh_params_buffer,
            state: ChunkGenerationState::Idle,
            chunk_generations_queue: VecDeque::new(),
            texture_size,
        }
    }

    fn dispatch_workgroups(&self) -> (u32, u32) {
        (
            self.texture_size.width.div_ceil(WORKGROUP_SIZE),
            self.texture_size.height.div_ceil(WORKGROUP_SIZE),
        )
    }

    fn record_erosion_steps(
        &self,
        mut encoder: wgpu::CommandEncoder,
        iteration: &mut u32,
        heightmap_index: &mut usize,
        water_sediment_index: &mut usize,
        max_steps: u32,
    ) -> wgpu::CommandEncoder {
        let steps = max_steps.min(CONFIG.iterations.saturating_sub(*iteration));
        if steps == 0 {
            return encoder;
        }

        let workgroup_dispatch_counts = self.dispatch_workgroups();
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, Some(&self.rain_bind_group), &[]);
        pass.set_bind_group(2, Some(&self.heightmap_bind_groups[*heightmap_index]), &[]);
        pass.set_bind_group(
            3,
            Some(&self.water_sediment_bind_groups[*water_sediment_index]),
            &[],
        );

        for _ in 0..steps {
            //accumulate flips water/sediment textures
            pass.set_pipeline(&self.accumulate_pipeline);
            pass.dispatch_workgroups(workgroup_dispatch_counts.0, workgroup_dispatch_counts.1, 1);
            *water_sediment_index = 1 - *water_sediment_index;
            pass.set_bind_group(
                3,
                Some(&self.water_sediment_bind_groups[*water_sediment_index]),
                &[],
            );

            //erosion samples from heightmap and then writes, so flip
            //writes to sobels but can be overwritten, so no flip
            pass.set_pipeline(&self.erosion_pipeline);
            pass.set_bind_group(1, Some(&self.sobel_write_bind_group), &[]);
            pass.dispatch_workgroups(workgroup_dispatch_counts.0, workgroup_dispatch_counts.1, 1);
            *heightmap_index = 1 - *heightmap_index;
            pass.set_bind_group(2, Some(&self.heightmap_bind_groups[*heightmap_index]), &[]);
            *water_sediment_index = 1 - *water_sediment_index;
            pass.set_bind_group(
                3,
                Some(&self.water_sediment_bind_groups[*water_sediment_index]),
                &[],
            );

            //advection reads velocity (no flip) and samples and writes to water/sediment (flip)
            pass.set_pipeline(&self.advect_pipeline);
            pass.set_bind_group(1, Some(&self.sobel_read_bind_group), &[]);
            pass.dispatch_workgroups(workgroup_dispatch_counts.0, workgroup_dispatch_counts.1, 1);
            *water_sediment_index = 1 - *water_sediment_index;
            pass.set_bind_group(
                3,
                Some(&self.water_sediment_bind_groups[*water_sediment_index]),
                &[],
            );

            let completed_iteration = *iteration;
            *iteration += 1;

            if CONFIG.save_intermediate_images && completed_iteration % 16 == 0 {
                drop(pass);
                let filename = format!("/tmp/heightmaps/heightmap_{:04}.png", completed_iteration);
                save_heightmap(
                    &self.heightmap_textures[*heightmap_index],
                    &filename,
                    encoder,
                    &self.gpu,
                );
                let filename = format!("/tmp/heightmaps/water_{:04}.png", completed_iteration);
                save_heightmap(
                    &self.water_sediment_textures[*water_sediment_index],
                    &filename,
                    self.gpu.device.create_command_encoder(&Default::default()),
                    &self.gpu,
                );
                encoder = self.gpu.device.create_command_encoder(&Default::default());
                pass = encoder.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, Some(&self.rain_bind_group), &[]);
                pass.set_bind_group(2, Some(&self.heightmap_bind_groups[*heightmap_index]), &[]);
                pass.set_bind_group(
                    3,
                    Some(&self.water_sediment_bind_groups[*water_sediment_index]),
                    &[],
                );
            }
        }

        drop(pass);
        encoder
    }

    fn record_erosion_setup(
        &self,
        x: i32,
        y: i32,
        chunks: &mut HashMap<(i32, i32), Chunk>,
        seed: u32,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let gen_heightmap = self.heightmap_textures[0].clone();

        // copy borders from surrounding chunks
        for reg_y in -1..2 {
            for reg_x in -1..2 {
                let chunk = match chunks.get(&(x + reg_x, y + reg_y)) {
                    Some(c) => c,
                    None => {
                        // if the chunk doesn't exist, generate its base heightmap, since
                        // the partially eroded geometry needs to be written back later
                        let mut new_heightmap =
                            vec![0.0; CHUNK_HEIGHTMAP_SIZE * CHUNK_HEIGHTMAP_SIZE];
                        generate_chunkable_fbm(
                            &mut new_heightmap,
                            (1, 1),
                            ((1 + CHUNK_SIZE) as i32, (1 + CHUNK_SIZE) as i32),
                            (
                                (x + reg_x) * CHUNK_SIZE as i32 - 1,
                                (y + reg_y) * CHUNK_SIZE as i32 - 1,
                            ),
                            CHUNK_HEIGHTMAP_SIZE as i32,
                            &CONFIG,
                            seed,
                        );

                        let heightmap = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                            label: Some("chunk heightmap texture"),
                            size: wgpu::Extent3d {
                                width: CHUNK_HEIGHTMAP_SIZE as u32,
                                height: CHUNK_HEIGHTMAP_SIZE as u32,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::R32Float,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING
                                | wgpu::TextureUsages::COPY_DST
                                | wgpu::TextureUsages::COPY_SRC,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        });

                        self.gpu.queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &heightmap,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            bytemuck::cast_slice(&new_heightmap),
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(
                                    (CHUNK_HEIGHTMAP_SIZE * size_of::<f32>()) as u32,
                                ),
                                rows_per_image: None,
                            },
                            wgpu::Extent3d {
                                width: CHUNK_HEIGHTMAP_SIZE as u32,
                                height: CHUNK_HEIGHTMAP_SIZE as u32,
                                depth_or_array_layers: 1,
                            },
                        );

                        // save_heightmap(
                        //     &heightmap,
                        //     &format!("heightmap_{reg_x}_{reg_y}.png"),
                        //     self.gpu.device.create_command_encoder(&Default::default()),
                        //     &self.gpu,
                        // );

                        chunks.insert((x + reg_x, y + reg_y), Chunk::new(heightmap, 0));
                        chunks.get(&(x + reg_x, y + reg_y)).unwrap()
                    }
                };

                let (src_x, dst_x, size_x) = get_setup_chunk_copy_dimensions(reg_x);
                let (src_y, dst_y, size_y) = get_setup_chunk_copy_dimensions(reg_y);

                copy_region(
                    encoder,
                    &chunk.heightmap,
                    &gen_heightmap,
                    (src_x, src_y),
                    (dst_x, dst_y),
                    (size_x, size_y),
                );
            }
        }
    }

    fn record_writeback(
        &self,
        x: i32,
        y: i32,
        chunks: &mut HashMap<(i32, i32), Chunk>,
        heightmap_index: usize,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let final_heightmap = &self.heightmap_textures[heightmap_index];
        // since some data is from adjacent chunks, need to writeback modified data to those chunks
        for reg_y in -1..2 {
            for reg_x in -1..2 {
                let chunk = chunks
                    .get_mut(&(x + reg_x, y + reg_y))
                    .expect("neighbor chunk missing during writeback");
                let (src_x, dst_x, size_x) = get_writeback_chunk_copy_dimensions(reg_x);
                let (src_y, dst_y, size_y) = get_writeback_chunk_copy_dimensions(reg_y);
                copy_region(
                    encoder,
                    final_heightmap,
                    &chunk.heightmap,
                    (src_x, src_y),
                    (dst_x, dst_y),
                    (size_x, size_y),
                );
            }
        }
    }

    fn record_mesh_generation(
        &self,
        chunk: &Chunk,
        encoder: &mut wgpu::CommandEncoder,
    ) -> wgpu::Buffer {
        let heightmap_view = chunk
            .heightmap
            .create_view(&wgpu::TextureViewDescriptor::default());

        // one vertex per grid point: (CHUNK_SIZE + 1)^2
        let vertex_count = (CHUNK_SIZE + 1) * (CHUNK_SIZE + 1);
        let vertex_buffer = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk vertex buffer"),
            size: (vertex_count * size_of::<Vertex>()) as u64,
            // STORAGE so the compute shader can write it, VERTEX so the render pass can draw it
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let offset_buffer = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("offsets buffer"),
                contents: bytemuck::cast_slice(&[0, 0]),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let bind_group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("build mesh bind group"),
                layout: &self.mesh_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&heightmap_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.mesh_params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: vertex_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: offset_buffer.as_entire_binding(),
                    },
                ],
            });

        let workgroups = (CHUNK_SIZE as u32 + 1).div_ceil(WORKGROUP_SIZE);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("build chunk mesh"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.mesh_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups, workgroups, 1);
        }

        vertex_buffer
    }

    /// Generates a full chunk, including erosion and its mesh.
    /// Returns an encoder that must be submitted, and the vertex buffer for the chunk mesh.
    pub fn generate_chunk(
        &mut self,
        x: i32,
        y: i32,
        chunks: &mut HashMap<(i32, i32), Chunk>,
        seed: u32,
    ) -> (wgpu::CommandEncoder, wgpu::Buffer) {
        debug_assert!(
            matches!(self.state, ChunkGenerationState::Idle),
            "cannot generate a full chunk while another chunk is in progress"
        );
        self.state = ChunkGenerationState::ErosionSetup { x, y };

        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.record_erosion_setup(x, y, chunks, seed, &mut encoder);

        let mut iteration = 0;
        let mut heightmap_index = 0;
        let mut water_sediment_index = 0;
        encoder = self.record_erosion_steps(
            encoder,
            &mut iteration,
            &mut heightmap_index,
            &mut water_sediment_index,
            CONFIG.iterations,
        );
        self.record_writeback(x, y, chunks, heightmap_index, &mut encoder);

        let chunk = chunks
            .get_mut(&(x, y))
            .expect("target chunk missing after generation");
        let vertex_buffer = self.record_mesh_generation(chunk, &mut encoder);
        chunk.vertex_buffer = Some(vertex_buffer.clone());
        self.state = ChunkGenerationState::Idle;
        (encoder, vertex_buffer)
    }

    pub fn enqueue_chunk_generation(&mut self, x: i32, y: i32) {
        self.chunk_generations_queue.push_back((x, y));
    }

    fn update_adjacent_chunk_mesh(
        &self,
        chunk: &Chunk,
        offset_x: i32,
        offset_y: i32,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let (start_x, size_x) = get_adjacent_mesh_update_dimensions(offset_x);
        let (start_y, size_y) = get_adjacent_mesh_update_dimensions(offset_y);
        let Some(vb) = chunk.vertex_buffer.as_ref() else {
            panic!(
                "Trying to update the mesh for offset {offset_x}, {offset_y} but the mesh does not exist"
            );
        };
        let offset_buffer = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("offsets buffer"),
                contents: bytemuck::cast_slice(&[start_x as i32, start_y as i32]),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let bind_group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("update mesh bind group"),
                layout: &self.mesh_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            &chunk
                                .heightmap
                                .create_view(&wgpu::TextureViewDescriptor::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.mesh_params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: vb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: offset_buffer.as_entire_binding(),
                    },
                ],
            });
        let workgroups_x = (size_x as u32).div_ceil(WORKGROUP_SIZE);
        let workgroups_y = (size_y as u32).div_ceil(WORKGROUP_SIZE);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("update adjacent mesh"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.mesh_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
        }
    }

    /// Advances chunk generation by one phase: erosion setup, one batch of
    /// `erosion_iterations_per_frame` erosion iterations, or mesh generation.
    /// Call with the same `(x, y)` until the returned vertex buffer is `Some`.
    /// Returns an encoder that must be submitted in order. The vertex buffer is
    /// returned when the mesh phase completes.
    pub fn advance_chunk_generation(
        &mut self,
        chunks: &mut HashMap<(i32, i32), Chunk>,
        seed: u32,
    ) -> (wgpu::CommandEncoder, Option<(wgpu::Buffer, i32, i32)>) {
        if matches!(self.state, ChunkGenerationState::Idle) {
            if let Some(new_chunk) = self.chunk_generations_queue.pop_front() {
                self.state = ChunkGenerationState::ErosionSetup {
                    x: new_chunk.0,
                    y: new_chunk.1,
                };
            }
        }

        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        match self.state {
            ChunkGenerationState::Idle => return (encoder, None),
            ChunkGenerationState::ErosionSetup {
                x: active_x,
                y: active_y,
            } => {
                self.record_erosion_setup(active_x, active_y, chunks, seed, &mut encoder);
                self.state = ChunkGenerationState::Eroding {
                    x: active_x,
                    y: active_y,
                    iteration: 0,
                    heightmap_index: 0,
                    water_sediment_index: 0,
                };
                (encoder, None)
            }
            ChunkGenerationState::Eroding {
                x: active_x,
                y: active_y,
                iteration,
                heightmap_index,
                water_sediment_index,
            } => {
                let mut iteration = iteration;
                let mut heightmap_index = heightmap_index;
                let mut water_sediment_index = water_sediment_index;
                let mut encoder = self.record_erosion_steps(
                    encoder,
                    &mut iteration,
                    &mut heightmap_index,
                    &mut water_sediment_index,
                    CONFIG.erosion_iterations_per_frame,
                );
                if iteration >= CONFIG.iterations {
                    self.record_writeback(
                        active_x,
                        active_y,
                        chunks,
                        heightmap_index,
                        &mut encoder,
                    );
                    self.state = ChunkGenerationState::Mesh {
                        x: active_x,
                        y: active_y,
                    };
                } else {
                    self.state = ChunkGenerationState::Eroding {
                        x: active_x,
                        y: active_y,
                        iteration,
                        heightmap_index,
                        water_sediment_index,
                    };
                }
                (encoder, None)
            }
            ChunkGenerationState::Mesh {
                x: active_x,
                y: active_y,
            } => {
                let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
                let vertex_buffer = {
                    let chunk = chunks
                        .get(&(active_x, active_y))
                        .expect("target chunk missing during mesh generation");
                    self.record_mesh_generation(chunk, &mut encoder)
                };
                for y in -1..2 {
                    for x in -1..2 {
                        if x == 0 && y == 0 {
                            continue;
                        }
                        if let Some(chunk) = chunks.get(&(active_x + x, active_y + y))
                            && chunk.vertex_buffer.is_some()
                        {
                            self.update_adjacent_chunk_mesh(chunk, x, y, &mut encoder);
                        }
                    }
                }
                self.state = ChunkGenerationState::Idle;
                (encoder, Some((vertex_buffer, active_x, active_y)))
            }
        }
    }
}
