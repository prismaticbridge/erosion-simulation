pub struct Chunk {
    pub heightmap: Vec<f32>,

    pub is_eroded: bool,
}

impl Chunk {
    pub fn new(heightmap: Vec<f32>) -> Self {
        Self {
            heightmap,
            is_eroded: false,
        }
    }
}
