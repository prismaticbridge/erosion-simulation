use std::{collections::HashMap, sync::Arc};

use honeycomb_3d::{GpuContext, vertex::Vertex};
use wgpu::util::DeviceExt;

use crate::{
    chunk::Chunk,
    configs::{CONFIG, SHADER_DIRECTORY},
    terraingen::{TerrainGenContext, generate_chunkable_fbm},
};

// const ALPHA_SCALE_FACTOR: f32 = 4.0;
// const WATER_HEIGHT: f32 = 0.2;
pub const PAD_SIZE: usize = 64;
pub const CHUNK_SIZE: usize = 256;
pub const CHUNK_HEIGHTMAP_SIZE: usize = CHUNK_SIZE + 3; // +1 for border, +1 in each direction for normals

pub struct Map {
    chunk_map: HashMap<(i32, i32), Chunk>,
    terrain_generator: TerrainGenContext,
    random_seed: u32,
    //globally used for all chunks, its always the same
    pub chunk_index_buffer: wgpu::Buffer,
    gpu: Arc<GpuContext>,
    // chunk mesh generation (compute, see shaders/build_mesh.wgsl)
    mesh_pipeline: wgpu::ComputePipeline,
    mesh_bind_group_layout: wgpu::BindGroupLayout,
    mesh_params_buffer: wgpu::Buffer,
}

const WORKGROUP_SIZE: u32 = 16;

struct RegionDesc {
    chunk_offset: (i32, i32),
    src_origin: (usize, usize),
    dst_origin: (usize, usize),
    size: (usize, usize),
}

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
            texture: &src_texture,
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

impl Map {
    pub fn new(gpu: Arc<GpuContext>) -> Self {
        let mut indices: Vec<u32> = Vec::with_capacity(CHUNK_SIZE * CHUNK_SIZE * 6);
        let stride = CHUNK_SIZE + 1;
        for y in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                let base = y * stride + x;
                indices.extend([
                    base as u32,
                    (base + stride) as u32,
                    (base + 1) as u32,
                    (base + 1) as u32,
                    (base + stride) as u32,
                    (base + stride + 1) as u32,
                ])
            }
        }

        let chunk_index_buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk index buffer"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });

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
            chunk_map: HashMap::new(),
            terrain_generator: TerrainGenContext::new(Arc::clone(&gpu)),
            random_seed: rand::random(),
            chunk_index_buffer,
            gpu,
            mesh_pipeline,
            mesh_bind_group_layout,
            mesh_params_buffer,
        }
    }

    //returns the encoder that has the chunk generation commands recorded, this must be submitted eventually
    //this way, more commands can be added before submitting the encoder
    pub fn generate_chunk(&mut self, x: i32, y: i32) -> wgpu::CommandEncoder {
        if let Some(chunk) = self.chunk_map.get_mut(&(x, y)) {
            // will be removed eventually, but this means generate_chunk was called in a chunk it shouldn't've been called on
            if chunk.is_eroded {
                panic!("Chunk already eroded!!! Error!! stopping now (gwib fix)")
            }
        }

        //descriptions for offsets to copy borders from surrounding chunks
        const REGIONS: [RegionDesc; 9] = [
            RegionDesc {
                chunk_offset: (-1, -1),
                src_origin: (CHUNK_SIZE - PAD_SIZE, CHUNK_SIZE - PAD_SIZE),
                dst_origin: (0, 0),
                size: (PAD_SIZE, PAD_SIZE),
            },
            RegionDesc {
                chunk_offset: (0, -1),
                src_origin: (0, CHUNK_SIZE - PAD_SIZE),
                dst_origin: (PAD_SIZE, 0),
                size: (CHUNK_SIZE, PAD_SIZE),
            },
            RegionDesc {
                chunk_offset: (1, -1),
                src_origin: (0, CHUNK_SIZE - PAD_SIZE),
                dst_origin: (PAD_SIZE + CHUNK_SIZE, 0),
                size: (PAD_SIZE, PAD_SIZE),
            },
            RegionDesc {
                chunk_offset: (-1, 0),
                src_origin: (CHUNK_SIZE - PAD_SIZE, 0),
                dst_origin: (0, PAD_SIZE),
                size: (PAD_SIZE, CHUNK_SIZE),
            },
            RegionDesc {
                chunk_offset: (0, 0),
                src_origin: (0, 0),
                dst_origin: (PAD_SIZE, PAD_SIZE),
                size: (CHUNK_SIZE, CHUNK_SIZE),
            },
            RegionDesc {
                chunk_offset: (1, 0),
                src_origin: (0, 0),
                dst_origin: (CHUNK_SIZE + PAD_SIZE, PAD_SIZE),
                size: (PAD_SIZE, CHUNK_SIZE),
            },
            RegionDesc {
                chunk_offset: (-1, 1),
                src_origin: (CHUNK_SIZE - PAD_SIZE, 0),
                dst_origin: (0, CHUNK_SIZE + PAD_SIZE),
                size: (PAD_SIZE, PAD_SIZE),
            },
            RegionDesc {
                chunk_offset: (0, 1),
                src_origin: (0, 0),
                dst_origin: (PAD_SIZE, CHUNK_SIZE + PAD_SIZE),
                size: (CHUNK_SIZE, PAD_SIZE),
            },
            RegionDesc {
                chunk_offset: (1, 1),
                src_origin: (0, 0),
                dst_origin: (CHUNK_SIZE + PAD_SIZE, CHUNK_SIZE + PAD_SIZE),
                size: (PAD_SIZE, PAD_SIZE),
            },
        ];

        //this is the initial heightmap that erosion uses
        let gen_heightmap = self.terrain_generator.heightmap_textures[0].clone();
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        // copy borders from surrounding chunks
        for region in REGIONS {
            let (reg_x, reg_y) = region.chunk_offset;
            let chunk = match self.chunk_map.get(&(x + reg_x, y + reg_y)) {
                Some(c) => c,
                None => {
                    // if the chunk doesn't exist, generate it fully, since the partially eroded geometry needs to be written back later
                    let mut new_heightmap = vec![0.0; CHUNK_HEIGHTMAP_SIZE * CHUNK_HEIGHTMAP_SIZE];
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
                        self.random_seed,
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
                            bytes_per_row: Some((CHUNK_HEIGHTMAP_SIZE * size_of::<f32>()) as u32),
                            rows_per_image: None,
                        },
                        wgpu::Extent3d {
                            width: CHUNK_HEIGHTMAP_SIZE as u32,
                            height: CHUNK_HEIGHTMAP_SIZE as u32,
                            depth_or_array_layers: 1,
                        },
                    );

                    let new_chunk = Chunk::new(heightmap);
                    self.chunk_map.insert((x + reg_x, y + reg_y), new_chunk);
                    self.chunk_map.get(&(x + reg_x, y + reg_y)).unwrap()
                }
            };

            copy_region(
                &mut encoder,
                &chunk.heightmap,
                &gen_heightmap,
                region.src_origin,
                region.dst_origin,
                region.size,
            );
        }

        // we have collected the heightmap for this chunk and necessary padding from neighboring chunks, now erode all of it
        let final_heightmap = self.terrain_generator.run_chunk_generation(Some(encoder));

        //chunk generation consumes the command encoder (??)
        //since some data is from adjacent chunks, need to writeback modified data to those chunks
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for region in REGIONS {
            let (reg_x, reg_y) = region.chunk_offset;
            //we generated all missing chunks in the previous step
            //so if they don't exist now, there is some issue
            let chunk = self
                .chunk_map
                .get_mut(&(x + reg_x, y + reg_y))
                .expect("gwib! issue! (fix)");
            //reading from the big heightmap, writing to individual chunks
            copy_region(
                &mut encoder,
                &final_heightmap,
                &chunk.heightmap,
                region.dst_origin,
                region.src_origin,
                region.size,
            );
        }
        return encoder;
    }

    // returns vertex_buffer, index_buffer
    // records the compute pass that fills the vertex buffer into `encoder`;
    // the caller must finish/submit `encoder` before drawing with the buffer
    pub fn create_chunk_3d_geometry(
        &self,
        chunk_x: i32,
        chunk_y: i32,
        encoder: &mut wgpu::CommandEncoder,
    ) -> wgpu::Buffer {
        let chunk = self
            .chunk_map
            .get(&(chunk_x, chunk_y))
            .expect("Chunk ({chunk_x}, {chunk_y}) has not been generated");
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
}
