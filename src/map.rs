use std::{collections::HashMap, sync::Arc};

use honeycomb_3d::GpuContext;
use wgpu::util::DeviceExt;

use crate::{chunk::Chunk, terraingen::TerrainGenContext};

pub const PAD_SIZE: usize = 64;
pub const CHUNK_SIZE: usize = 256;
pub const CHUNK_HEIGHTMAP_SIZE: usize = CHUNK_SIZE + 3; // +1 for border, +1 in each direction for normals

pub struct Map {
    chunk_map: HashMap<(i32, i32), Chunk>,
    terrain_generator: TerrainGenContext,
    random_seed: u32,
    //globally used for all chunks, its always the same
    pub chunk_index_buffer: wgpu::Buffer,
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

        Self {
            chunk_map: HashMap::new(),
            terrain_generator: TerrainGenContext::new(Arc::clone(&gpu)),
            random_seed: rand::random(),
            chunk_index_buffer,
        }
    }

    /// Fully generates a chunk
    pub fn generate_chunk(&mut self, x: i32, y: i32) -> (wgpu::CommandEncoder, wgpu::Buffer) {
        self.terrain_generator
            .generate_chunk(x, y, &mut self.chunk_map, self.random_seed)
    }

    /// Add chunk coordinates to the queue of chunks to generate
    pub fn enqueue_chunk_generation(&mut self, x: i32, y: i32) {
        self.terrain_generator.enqueue_chunk_generation(x, y);
    }

    /// Advances incremental chunk generation by one phase for whichever chunk is first in queue
    pub fn advance_chunk_generation(
        &mut self,
    ) -> (wgpu::CommandEncoder, Option<(wgpu::Buffer, i32, i32)>) {
        let (encoder, maybe_buffer) = self
            .terrain_generator
            .advance_chunk_generation(&mut self.chunk_map, self.random_seed);
        if let Some((buffer, x, y)) = &maybe_buffer
            && let Some(chunk) = self.chunk_map.get_mut(&(*x, *y))
        {
            chunk.vertex_buffer = Some(buffer.clone());
        }
        return (encoder, maybe_buffer);
    }

    /// Adds object attrib to a chunk
    pub fn set_chunk_object_idx(&mut self, x: i32, y: i32, obj: usize) {
        if let Some(chunk) = self.chunk_map.get_mut(&(x, y)) {
            chunk.object_idx = obj;
        }
    }
}
