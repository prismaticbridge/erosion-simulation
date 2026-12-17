pub struct Chunk {
    pub heightmap: wgpu::Texture,

    pub is_eroded: bool,
}

impl Chunk {
    pub fn new(heightmap: wgpu::Texture) -> Self {
        Self {
            heightmap,
            is_eroded: false,
        }
    }
}
