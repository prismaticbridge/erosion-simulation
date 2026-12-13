// mod bridge_data;
mod application;
mod bridge;
mod bridge_data;
mod chunk;
mod map;
mod terraingen;
mod utils;
use crate::bridge::App;
use winit::error::EventLoopError;
use winit::event_loop::EventLoop;

fn main() -> Result<(), EventLoopError> {
    let event_loop = EventLoop::with_user_event().build()?;
    let mut app = App::new();
    event_loop.run_app(&mut app)?;
    Ok(())
}
