use std::{collections::HashMap, iter::zip, num::NonZeroU32, sync::Arc, time::Instant};

use glam::Vec3;
use honeycomb_3d::{GpuContext, vertex::Vertex};

use crate::{
    chunk::Chunk,
    terraingen::{EROSION_REGION_SIZE, TerrainGenContext, generate_chunkable_fbm},
    utils::{CONFIG, map_to_color},
};

const ALPHA_SCALE_FACTOR: f32 = 4.0;
const WATER_HEIGHT: f32 = 0.2;
pub const PAD_SIZE: usize = 64;
pub const CHUNK_SIZE: usize = 256;

pub struct Map {
    chunk_map: HashMap<(i32, i32), Chunk>,
    terrain_generator: TerrainGenContext,
    random_seed: u32,
}

struct RegionDesc {
    chunk_offset: (i32, i32),
    src_origin: (usize, usize),
    dst_origin: (usize, usize),
    size: (usize, usize),
}

impl Map {
    pub fn new(gpu: Arc<GpuContext>) -> Self {
        Self {
            chunk_map: HashMap::new(),
            terrain_generator: TerrainGenContext::new(gpu),
            random_seed: rand::random(),
        }
    }

    pub fn generate_chunk(&mut self, x: i32, y: i32) {
        // Get the heightmap for the current chunk, or generate it if it doesn't exist
        let mut heightmap: Vec<f32> = vec![0.0; EROSION_REGION_SIZE * EROSION_REGION_SIZE];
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

        // copy borders from surrounding chunks
        for region in REGIONS {
            let (reg_x, reg_y) = region.chunk_offset;
            let chunk = match self.chunk_map.get(&(x + reg_x, y + reg_y)) {
                Some(c) => c,
                None => {
                    // if the chunk doesn't exist, generate it fully, since the partially eroded geometry needs to be written back later
                    let mut new_heightmap = vec![0.0; CHUNK_SIZE * CHUNK_SIZE];
                    generate_chunkable_fbm(
                        &mut new_heightmap,
                        &CONFIG,
                        self.random_seed,
                        (x + reg_x, y + reg_y),
                    );
                    let new_chunk = Chunk::new(new_heightmap);
                    self.chunk_map.insert((x + reg_x, y + reg_y), new_chunk);
                    self.chunk_map.get(&(x + reg_x, y + reg_y)).unwrap()
                }
            };
            for (read_row, write_row) in zip(
                region.src_origin.1..region.src_origin.1 + region.size.1,
                region.dst_origin.1..region.dst_origin.1 + region.size.1,
            ) {
                let read_idx = read_row * CHUNK_SIZE + region.src_origin.0;
                let write_idx = write_row * EROSION_REGION_SIZE + region.dst_origin.0;
                heightmap[write_idx..write_idx + region.size.0]
                    .copy_from_slice(&chunk.heightmap[read_idx..read_idx + region.size.0]);
            }
        }

        // we have collected the heightmap for this chunk and necessary padding from neighboring chunks, now erode all of it
        let final_heightmap = self.terrain_generator.run_chunk_generation(None, heightmap);

        //since some data is from adjacent chunks, need to writeback modified data to those chunks
        for region in REGIONS {
            let (reg_x, reg_y) = region.chunk_offset;
            //we generated all missing chunks in the previous step
            //so if they don't exist now, there is some issue
            let chunk = self
                .chunk_map
                .get_mut(&(x + reg_x, y + reg_y))
                .expect("gwib! issue! (fix)");
            //reading from the big heightmap, writing to individual chunks
            for (write_row, read_row) in zip(
                region.src_origin.1..region.src_origin.1 + region.size.1,
                region.dst_origin.1..region.dst_origin.1 + region.size.1,
            ) {
                let write_idx = write_row * CHUNK_SIZE + region.src_origin.0;
                let read_idx = read_row * EROSION_REGION_SIZE + region.dst_origin.0;
                chunk.heightmap[write_idx..write_idx + region.size.0]
                    .copy_from_slice(&final_heightmap[read_idx..read_idx + region.size.0]);
            }
        }
    }

    fn get_height(&self, x: i32, y: i32) -> Option<f32> {
        let chunk_x = x.div_euclid(CHUNK_SIZE as i32);
        let chunk_y = y.div_euclid(CHUNK_SIZE as i32);
        let x_offset = x.rem_euclid(CHUNK_SIZE as i32) as usize;
        let y_offset = y.rem_euclid(CHUNK_SIZE as i32) as usize;
        let Some(chunk) = self.chunk_map.get(&(chunk_x, chunk_y)) else {
            return None;
        };

        return Some(chunk.heightmap[y_offset * CHUNK_SIZE + x_offset]);
    }

    pub fn create_chunk_3d_geometry(&self, chunk_x: i32, chunk_y: i32) -> (Vec<Vertex>, Vec<u32>) {
        let time_start = Instant::now();
        let scaled_water_height = WATER_HEIGHT * CONFIG.world_height;
        let chunk_points = CHUNK_SIZE as i32 + 1; // n triangles wide -> n+1 points
        let mut geometry = Vec::<Vertex>::with_capacity((chunk_points * chunk_points) as usize);
        //chunk_size * chunk_size quads, each of which is 6 vertex pointers
        let mut indices = Vec::<u32>::with_capacity((CHUNK_SIZE * CHUNK_SIZE * 6) as usize);

        let chunk_size_i32 = CHUNK_SIZE as i32;
        let offset_x = chunk_x * chunk_size_i32;
        let offset_y = chunk_y * chunk_size_i32;

        //optimization: ~99.6% of the geometry is stored in a single chunk
        //so look it up once at the start to avoid constant hashmap overhead
        let Some(main_chunk) = self.chunk_map.get(&(chunk_x, chunk_y)) else {
            panic!("Heightmap for chunk at {chunk_x}, {chunk_y} does not exist!");
        };
        let get_height_fast = |xpos, ypos| {
            if xpos - offset_x < chunk_size_i32 && ypos - offset_y < chunk_size_i32 {
                Some(
                    main_chunk.heightmap
                        [((ypos - offset_y) * chunk_size_i32 + xpos - offset_x) as usize],
                )
            } else {
                self.get_height(xpos, ypos)
            }
        };

        //build geometry
        //this is confusing! x and y are texture indices
        //but the camera projection uses x and z as horizontal axes
        for y in 0..chunk_points {
            for x in 0..chunk_points {
                let Some(height) = get_height_fast(x + offset_x, y + offset_y) else {
                    continue;
                };
                geometry.push(Vertex {
                    position: [
                        ((x + offset_x) as f32) * CONFIG.map_scale,
                        height * CONFIG.world_height,
                        ((y + offset_y) as f32) * CONFIG.map_scale,
                    ],
                    color: map_to_color(height),
                    uv: [0.0, 0.0],          // for solid colors
                    normal: [0.0, 0.0, 0.0], // set these later
                });
            }
        }

        let mut water_pointer_matrix =
            vec![NonZeroU32::new(0); (chunk_points * chunk_points) as usize];
        let mut water_indices: Vec<u32> = Vec::new();

        //build triangles
        //chunk size + 1 points, but chunk size triangle quads
        for y in 0..chunk_size_i32 {
            for x in 0..chunk_size_i32 {
                let topleft = y * chunk_points + x;
                let topright = y * chunk_points + x + 1;
                let bottomleft = (y + 1) * chunk_points + x;
                let bottomright = (y + 1) * chunk_points + x + 1;

                let topleft_v = Vec3::from_array(geometry[topleft as usize].position);
                let topright_v = Vec3::from_array(geometry[topright as usize].position);
                let bottomleft_v = Vec3::from_array(geometry[bottomleft as usize].position);
                let bottomright_v = Vec3::from_array(geometry[bottomright as usize].position);

                // build water
                let triangles = [
                    [topleft, bottomleft, topright],
                    [bottomright, topright, bottomleft],
                ];

                if topleft_v.y <= scaled_water_height
                    || topright_v.y <= scaled_water_height
                    || bottomleft_v.y <= scaled_water_height
                    || bottomright_v.y <= scaled_water_height
                {
                    for triangle in triangles {
                        for i in triangle {
                            let vertex_ptr = water_pointer_matrix[i as usize];
                            match vertex_ptr {
                                None => {
                                    let (vertex_x, vertex_y) = (
                                        i % chunk_points + chunk_x * chunk_size_i32,
                                        i / chunk_points + chunk_y * chunk_size_i32,
                                    );
                                    let Some(height) = get_height_fast(vertex_x, vertex_y) else {
                                        break;
                                    };
                                    let alpha = (WATER_HEIGHT - height) * ALPHA_SCALE_FACTOR;
                                    let index = geometry.len() as u32;
                                    geometry.push(Vertex {
                                        position: [
                                            ((x as i32 + offset_x) as f32) * CONFIG.map_scale,
                                            scaled_water_height,
                                            ((y as i32 + offset_y) as f32) * CONFIG.map_scale,
                                        ],
                                        normal: [0.0, 1.0, 0.0],
                                        uv: [0.0, 0.0],
                                        color: [0.0, 0.0, 1.0, alpha],
                                    });

                                    water_indices.push(index);
                                    water_pointer_matrix[i as usize] = NonZeroU32::new(index);
                                }
                                Some(ptr) => {
                                    let index = ptr.get();
                                    water_indices.push(index);
                                }
                            }
                        }
                    }
                }

                indices.extend([
                    topleft as u32,
                    bottomleft as u32,
                    topright as u32,
                    bottomright as u32,
                    topright as u32,
                    bottomleft as u32,
                ]);

                let normal = (bottomleft_v - topleft_v).cross(topright_v - topleft_v);
                for i in 0..3 {
                    geometry[topleft as usize].normal[i] += normal[i];
                    geometry[bottomleft as usize].normal[i] += normal[i];
                    geometry[topright as usize].normal[i] += normal[i];
                }
                let normal = (topright_v - bottomright_v).cross(bottomleft_v - bottomright_v);
                for i in 0..3 {
                    geometry[bottomright as usize].normal[i] += normal[i];
                    geometry[topright as usize].normal[i] += normal[i];
                    geometry[bottomleft as usize].normal[i] += normal[i];
                }
            }
        }

        for i in 0..(chunk_points * chunk_points) {
            let vertex = &mut geometry[i as usize];
            let magnitude = Vec3::from_array(vertex.normal).length();
            vertex.normal[0] /= magnitude;
            vertex.normal[1] /= magnitude;
            vertex.normal[2] /= magnitude;
        }

        indices.extend(water_indices);

        // print as output for a .obj file
        //for vertex in &geometry {
        //    println!(
        //        "v {} {} {}",
        //        vertex.position[0], vertex.position[1], vertex.position[2]
        //    );
        //}
        //
        //let mut i = 0;
        //while i < indices.len() {
        //    println!(
        //        "f {} {} {}",
        //        indices[i] + 1,
        //        indices[i + 1] + 1,
        //        indices[i + 2] + 1
        //    );
        //    i += 3;
        //}

        println!("Build mesh time elapsed: {:?}", time_start.elapsed());

        return (geometry, indices);
    }
}
