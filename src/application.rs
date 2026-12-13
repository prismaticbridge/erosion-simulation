use std::{num::NonZero, sync::Arc};

use glam::{Quat, Vec3};
use honeycomb_3d::{GpuContext, buffer::GpuBuffer};
use winit::{event::ElementState, keyboard::KeyCode};

use crate::{
    bridge::UPDATE_HZ,
    bridge_data::{Event, SceneState, SharedInputOutput},
    map::Map,
    terraingen::TerrainGenContext,
    utils::CONFIG,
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

//local forward vector used in quaternion calculations
//not needed but makes it less confusing imo
const FORWARD_LOCAL: Vec3 = Vec3::NEG_Z;
const RIGHT_LOCAL: Vec3 = Vec3::X;
const UP_LOCAL: Vec3 = Vec3::Y;

pub struct Game {
    shared_io: Arc<SharedInputOutput>,
    keyboard_input: [bool; NUM_KEYCODES],
    camera_position: Vec3,
    camera_orientation: Quat,
    terrain_generator: TerrainGenContext,
    gpu_context: Arc<GpuContext>,
    gpu_features: wgpu::Features,

    should_stop: bool,
}
impl Game {
    pub fn new(shared_io: &Arc<SharedInputOutput>, renderer: &mut honeycomb_3d::Renderer) -> Self {
        let main_scene = renderer.create_scene();
        // renderer.add_static_object(main_scene, &CUBE_VERTICES, &CUBE_INDICES);
        // if let Ok(mut rs) = shared_io.render_state.lock() {
        //     rs.scenes.push(SceneState::new());
        // }
        let gpu_context = renderer.get_gpu_context();
        if let Err(e) = renderer.set_skybox("sky.png") {
            eprintln!("Failed to load skybox resources/sky.png: {e}");
        }
        let terrain_generator = TerrainGenContext::new(Arc::clone(&gpu_context));
        let mut map = Map::new(Arc::clone(&gpu_context));
        let terrain_material = renderer.add_solid_material(main_scene);
        for x in -1..1 {
            for y in -1..1 {
                map.generate_chunk(x, y);
                let (geometry, indices) = map.create_chunk_3d_geometry(x, y);
                println!(
                    "geometry len: {}, indices len: {}",
                    geometry.len(),
                    indices.len()
                );
                let terrain_mesh =
                    renderer.add_scene_object(main_scene, terrain_material, &geometry, &indices);
                renderer.add_object_instance(
                    main_scene,
                    terrain_material,
                    terrain_mesh,
                    glam::Mat4::IDENTITY,
                );
            }
        }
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

        renderer.add_bind_group(entries, 0);
        if let Ok(mut rs) = shared_io.render_state.lock() {
            rs.scenes.push(SceneState::new());
        }
        let gpu_features = renderer.enabled_features;
        Self {
            shared_io: Arc::clone(shared_io),
            keyboard_input: [false; NUM_KEYCODES],
            camera_position: Vec3 {
                x: 0.0,
                y: CONFIG.world_height * 2.0,
                z: -2.0,
            },
            camera_orientation: Quat::IDENTITY,
            terrain_generator,
            gpu_context,
            gpu_features,
            should_stop: false,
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

    fn update_events(&mut self) {
        let events = match self.shared_io.input_events.lock() {
            Ok(mut events) => std::mem::take(&mut *events),
            Err(e) => {
                eprintln!("failed to aquire lock on events: {e}");
                return;
            }
        };

        for event in events {
            match event {
                Event::Stop => self.should_stop = true,
                Event::MouseMotion((x, y)) => {
                    self.update_camera_pose(x, y);
                }
                Event::Key((keycode, state)) => {
                    self.keyboard_input[keycode as usize] = state == ElementState::Pressed;
                }
            }
        }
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

    pub fn update(&mut self) -> bool {
        self.update_events();
        self.update_input();
        if let Ok(mut rs) = self.shared_io.render_state.lock() {
            rs.camera_state.position = self.camera_position;
            rs.camera_state.orientation = self.camera_orientation;
            rs.camera_state.dirty = true;
        }
        self.should_stop
    }
}
