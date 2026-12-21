pub struct Chunk {
    pub heightmap: wgpu::Texture,
    pub object_idx: usize,
    pub is_eroded: bool,
}

impl Chunk {
    pub fn new(heightmap: wgpu::Texture, object_idx: usize) -> Self {
        Self {
            heightmap,
            object_idx, // should be 0 when is_eroded is false
            is_eroded: false,
        }
    }
}
