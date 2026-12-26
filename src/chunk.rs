pub struct Chunk {
    pub heightmap: wgpu::Texture,
    pub vertex_buffer: Option<wgpu::Buffer>,
    pub object_idx: usize,
}

impl Chunk {
    pub fn new(heightmap: wgpu::Texture, object_idx: usize) -> Self {
        Self {
            heightmap,
            vertex_buffer: None,
            object_idx, // should be 0 when is_eroded is false
        }
    }
}
