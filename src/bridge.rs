use std::{
    path::PathBuf,
    str::FromStr,
    sync::Arc,
    time::{Duration, Instant},
};

use honeycomb_3d::{Renderer, ShaderConfig};
use winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, KeyEvent, WindowEvent},
    event_loop::ActiveEventLoop,
    keyboard::PhysicalKey,
    window::Window,
};

use crate::application::Game;

struct State {
    window: Arc<Window>,
    renderer: Renderer,
    game: Game,
    camera_dirty: bool,
}

pub const UPDATE_HZ: u32 = 60;
pub const UPDATE_LOOP_DELAY: Duration = Duration::from_nanos(1_000_000_000 / UPDATE_HZ as u64);
pub const ANIMATION_TIME: u64 = UPDATE_LOOP_DELAY.as_micros() as u64;

const MAX_CATCHUP_STEPS: u32 = 5;
const MAX_FRAME_DELTA: Duration = Duration::from_millis(250);

pub const REQUESTED_FEATURES: wgpu::Features = wgpu::Features::FLOAT32_FILTERABLE;

pub struct App {
    state: Option<State>,
    last_frame_time: Instant,
    update_accumulator: Duration,
}

impl App {
    pub fn new() -> Self {
        Self {
            state: None,
            last_frame_time: Instant::now(),
            update_accumulator: Duration::ZERO,
        }
    }
}

pub fn get_additional_bind_groups() -> ShaderConfig<'static> {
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

    return ShaderConfig {
        shader_path: PathBuf::from_str("shaders/render_terrain.wgsl").unwrap(),
        additional_bind_group_layouts: LIGHT_DIRECTION_BIND_GROUP_LAYOUTS,
    };
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }

        let additional_bind_groups = get_additional_bind_groups();
        let result = pollster::block_on(Renderer::new(
            event_loop,
            &REQUESTED_FEATURES,
            Some(&additional_bind_groups),
        ));
        let mut renderer = match result {
            Ok(renderer) => renderer,
            Err(features) => pollster::block_on(Renderer::new(
                event_loop,
                &features,
                Some(&additional_bind_groups),
            ))
            .expect("Failed to create renderer with features that are supposed to be supported"),
        };

        let window = Arc::clone(&renderer.window);
        let _ = window.set_cursor_grab(winit::window::CursorGrabMode::Locked);
        window.set_cursor_visible(false);

        let game = Game::new(&mut renderer);

        self.state = Some(State {
            window,
            renderer,
            game,
            camera_dirty: true,
        });
        self.last_frame_time = Instant::now();
        self.update_accumulator = Duration::ZERO;
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: winit::event::DeviceEvent,
    ) {
        let Some(state) = &mut self.state else {
            return;
        };
        if let DeviceEvent::MouseMotion { delta } = event {
            state.game.handle_mouse_motion(delta);
            state.camera_dirty = true;
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = &mut self.state else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    state.renderer.resize(size.width, size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let frame_delta = now
                    .saturating_duration_since(self.last_frame_time)
                    .min(MAX_FRAME_DELTA);
                self.last_frame_time = now;
                self.update_accumulator += frame_delta;

                // if render takes too long to run, we can run multiple update steps to compensate
                let mut steps = 0;
                while self.update_accumulator >= UPDATE_LOOP_DELAY && steps < MAX_CATCHUP_STEPS {
                    state.game.update();
                    self.update_accumulator -= UPDATE_LOOP_DELAY;
                    steps += 1;
                }
                if steps == MAX_CATCHUP_STEPS {
                    self.update_accumulator = Duration::ZERO;
                }
                if steps > 0 {
                    state.camera_dirty = true;
                }

                // Targets created this frame should use this frame's timestamp
                state.renderer.update_frame_timestamp();
                if state.camera_dirty {
                    let (position, orientation) = state.game.camera_pose();
                    state
                        .renderer
                        .update_camera_transform(&position, &orientation, ANIMATION_TIME);
                    state.camera_dirty = false;
                }
                state.renderer.update_interpolations();
                match state.renderer.render() {
                    Ok(_) => {}
                    Err(honeycomb_3d::utils::SurfaceError::Outdated) => {
                        let size = state.window.inner_size();
                        if size.width > 0 && size.height > 0 {
                            state.renderer.resize(size.width, size.height);
                        }
                    }
                    Err(e) => {
                        eprint!("Surface error: {}", e);
                    }
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(key_code),
                        state: key_state,
                        ..
                    },
                ..
            } => {
                state.game.handle_key(key_code, key_state);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.state {
            state.window.request_redraw();
        }
    }
}
