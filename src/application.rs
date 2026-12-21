use std::{num::NonZero, sync::Arc};

use glam::{Mat4, Quat, Vec3};
use honeycomb_3d::{GpuContext, Renderer, buffer::GpuBuffer, vertex::Vertex};
use winit::{event::ElementState, keyboard::KeyCode};

use crate::{
    configs::{CONFIG, skybox_pipeline_config, terrain_pipeline_config},
    map::{CHUNK_SIZE, Map},
    window::UPDATE_HZ,
};

//this is an upper bound
const NUM_KEYCODES: usize = 256;
const MOUSE_MOVE_FACTOR: f64 = 0.001;
const MOUSE_MOVE_THRESHOLD: f64 = 1e-8;

const MOVEMENT_SPEED: f32 = 50.0;
const MOVEMENT_PER_TICK: f32 = MOVEMENT_SPEED / UPDATE_HZ as f32;
const LIGHT_DIRECTION: Vec3 = Vec3::new(-0.57735027, -0.57735027, -0.57735027);
const FIX_CAMERA_ROLL_RATE: f32 = -1.0;
// const LIGHT_DIRECTION: Vec3 = Vec3::new(1000.0, 0.0, 0.0);

// Fullscreen triangle in NDC. The skybox shader only reads `position`.
const SKYBOX_VERTICES: [Vertex; 3] = [
    Vertex {
        position: [-1.0, -1.0, 0.0],
        normal: [0.0; 3],
        uv: [0.0; 2],
        color: [1.0; 4],
    },
    Vertex {
        position: [3.0, -1.0, 0.0],
        normal: [0.0; 3],
        uv: [0.0; 2],
        color: [1.0; 4],
    },
    Vertex {
        position: [-1.0, 3.0, 0.0],
        normal: [0.0; 3],
        uv: [0.0; 2],
        color: [1.0; 4],
    },
];
const SKYBOX_INDICES: [u32; 3] = [0, 1, 2];

//local forward vector used in quaternion calculations
//not needed but makes it less confusing imo
const FORWARD_LOCAL: Vec3 = Vec3::NEG_Z;
const RIGHT_LOCAL: Vec3 = Vec3::X;
const UP_LOCAL: Vec3 = Vec3::Y;

pub struct Game {
    keyboard_input: [bool; NUM_KEYCODES],
    camera_position: Vec3,
    camera_orientation: Quat,
    map: Map,
    main_scene: usize,
    terrain_material: usize,
    gpu_context: Arc<GpuContext>,
    gpu_features: wgpu::Features,
}
impl Game {
    pub fn new(renderer: &mut honeycomb_3d::Renderer) -> Self {
        let main_scene = renderer.create_scene();
        let gpu_context = renderer.get_gpu_context();
        let mut map = Map::new(Arc::clone(&gpu_context));
        let terrain_pipeline = renderer.create_pipeline(&terrain_pipeline_config());
        let terrain_material =
            renderer.add_solid_material_with_pipeline(main_scene, terrain_pipeline);
        // generate the chunk's heightmap and mesh, then submit both before drawing
        let (encoder, vertex_buffer) = map.generate_chunk(0, 0);
        gpu_context.queue.submit([encoder.finish()]);
        map.enqueue_chunk_generation(-1, 0);
        map.enqueue_chunk_generation(0, -1);
        map.enqueue_chunk_generation(1, 0);
        map.enqueue_chunk_generation(0, 1);

        let terrain_mesh = renderer.add_scene_object_from_buffers(
            main_scene,
            terrain_material,
            vertex_buffer,
            map.chunk_index_buffer.clone(),
            0,
            (CHUNK_SIZE * CHUNK_SIZE * 6) as u32,
            0,
        );
        renderer.add_object_instance(
            main_scene,
            terrain_material,
            terrain_mesh,
            glam::Mat4::IDENTITY,
        );
        let mut light_direction_buffer = GpuBuffer::new(
            Arc::clone(&gpu_context),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM,
        );
        light_direction_buffer.append(&LIGHT_DIRECTION.to_array());

        let entries = &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &light_direction_buffer.buffer,
                offset: 0,
                size: NonZero::new(std::mem::size_of::<Vec3>() as u64),
            }),
        }];

        renderer.set_material_bind_group(main_scene, terrain_material, 0, entries);

        //add the skybox
        let skybox_pipeline = renderer.create_pipeline(&skybox_pipeline_config());
        let skybox_material =
            renderer.add_scene_material_with_pipeline(main_scene, "sky.png", skybox_pipeline);
        let skybox_mesh = renderer.add_scene_object(
            main_scene,
            skybox_material,
            &SKYBOX_VERTICES,
            &SKYBOX_INDICES,
        );
        renderer.add_object_instance(
            main_scene,
            skybox_material,
            skybox_mesh,
            glam::Mat4::IDENTITY,
        );

        let gpu_features = renderer.enabled_features;
        Self {
            keyboard_input: [false; NUM_KEYCODES],
            camera_position: Vec3 {
                x: CHUNK_SIZE as f32 * CONFIG.map_scale / 2.0,
                y: CONFIG.world_height * 2.0,
                z: 200.0,
            },
            camera_orientation: Quat::IDENTITY,
            map,
            main_scene,
            terrain_material,
            gpu_context,
            gpu_features,
        }
    }

    fn update_camera_pose(&mut self, x_offset: f64, y_offset: f64) {
        let mouse_move_squared = x_offset * x_offset + y_offset * y_offset;
        if mouse_move_squared < MOUSE_MOVE_THRESHOLD {
            return;
        }
        let mouse_move_magnitude = mouse_move_squared.sqrt();
        let local_axis = Vec3 {
            x: (-y_offset / mouse_move_magnitude) as f32, // y offset is inverted
            y: (-x_offset / mouse_move_magnitude) as f32,
            z: 0.0,
        };
        let transformation_quat = Quat::from_axis_angle(
            local_axis,
            (mouse_move_magnitude * MOUSE_MOVE_FACTOR) as f32,
        );

        let new_camera_orientation = self.camera_orientation * transformation_quat;

        //define local frame vectors in global frame
        let local_up_global = new_camera_orientation * UP_LOCAL;
        let local_forward_global = new_camera_orientation * FORWARD_LOCAL;
        let global_up_global = Vec3::Y;
        //make a reference frame that is local frame with no roll
        let local_right_noroll_global = local_forward_global.cross(global_up_global);
        let local_up_noroll_global = local_right_noroll_global.cross(local_forward_global);
        //extract sine and cosine from dot products
        let sine_roll = local_up_global.dot(local_right_noroll_global);
        let cosine_roll = local_up_global.dot(local_up_noroll_global);

        let roll_angle = sine_roll.atan2(cosine_roll);
        let unroll_offset = roll_angle * FIX_CAMERA_ROLL_RATE;

        let local_unroll_quaternion = Quat::from_axis_angle(local_forward_global, unroll_offset);

        self.camera_orientation = (local_unroll_quaternion * new_camera_orientation).normalize();
    }

    pub fn handle_mouse_motion(&mut self, delta: (f64, f64)) {
        self.update_camera_pose(delta.0, delta.1);
    }

    pub fn handle_key(&mut self, keycode: KeyCode, state: ElementState) {
        self.keyboard_input[keycode as usize] = state == ElementState::Pressed;
    }

    pub fn camera_pose(&self) -> (Vec3, Quat) {
        (self.camera_position, self.camera_orientation)
    }

    fn update_input(&mut self) {
        if self.keyboard_input[KeyCode::KeyW as usize] {
            let forward_global = self.camera_orientation * FORWARD_LOCAL;
            self.camera_position += forward_global * MOVEMENT_PER_TICK;
        }
        if self.keyboard_input[KeyCode::KeyS as usize] {
            let forward_global = self.camera_orientation * FORWARD_LOCAL;
            self.camera_position -= forward_global * MOVEMENT_PER_TICK;
        }
    }

    fn update_chunk_generation(&mut self, renderer: &mut Renderer) {
        let (encoder, result) = self.map.advance_chunk_generation();
        self.gpu_context.queue.submit([encoder.finish()]);
        if let Some((buffer, x, y)) = result {
            let chunk_obj = renderer.add_scene_object_from_buffers(
                self.main_scene,
                self.terrain_material,
                buffer,
                self.map.chunk_index_buffer.clone(),
                0,
                (CHUNK_SIZE * CHUNK_SIZE * 6) as u32,
                0,
            );

            let transform = Mat4::from_translation(Vec3 {
                x: (x * CHUNK_SIZE as i32) as f32 * CONFIG.map_scale,
                y: 0.0,
                z: (y * CHUNK_SIZE as i32) as f32 * CONFIG.map_scale,
            });
            println!("generated chunk {}, {}", x, y);
            renderer.add_object_instance(
                self.main_scene,
                self.terrain_material,
                chunk_obj,
                transform,
            );
            self.map.set_chunk_object_idx(x, y, chunk_obj);
        }
    }

    pub fn update(&mut self, renderer: &mut Renderer) {
        self.update_input();
        self.update_chunk_generation(renderer);
    }
}
