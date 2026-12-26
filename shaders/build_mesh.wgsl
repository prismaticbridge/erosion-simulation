// Builds one chunk's terrain mesh on the GPU.
// One invocation per grid vertex; the output vertex buffer is bound as a
// storage buffer and written directly (it is also created with VERTEX usage
// so the render pass can bind it without a copy).

const FLOATS_PER_VERTEX: u32 = 12u;
const WORKGROUP_SIZE: u32 = 16u;

const NUM_HILLSHADE_INTERVALS: u32 = 5u;
const HILLSHADING_THRESHOLDS: array<f32, 6> = array<f32, 6>(
    0.1, 0.2, 0.4, 0.6, 0.85, 1.0,
);
// Lookup table mapping heightmap values to terrain colors
const HILLSHADING_COLORS: array<vec4<f32>, 6> = array<vec4<f32>, 6>(
    vec4<f32>(0.6, 0.6, 0.3, 1.0),
    vec4<f32>(0.15, 0.3, 0.15, 1.0),
    vec4<f32>(0.3, 0.45, 0.3, 1.0),
    vec4<f32>(0.5, 0.5, 0.35, 1.0),
    vec4<f32>(0.4, 0.36, 0.33, 1.0),
    vec4<f32>(1.0, 1.0, 1.0, 1.0),
);

struct ChunkParams {
    map_scale: f32,
    world_height: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var heightmap: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: ChunkParams;
@group(0) @binding(2) var<storage, read_write> vertices: array<f32>;
@group(0) @binding(3) var<uniform> offset: vec2<i32>;

fn height_to_color(height: f32) -> vec4<f32> {
    if (height <= HILLSHADING_THRESHOLDS[0]) {
        return HILLSHADING_COLORS[0];
    }
    if (height >= HILLSHADING_THRESHOLDS[NUM_HILLSHADE_INTERVALS]) {
        return HILLSHADING_COLORS[NUM_HILLSHADE_INTERVALS];
    }
    for (var i: u32 = 0u; i < NUM_HILLSHADE_INTERVALS; i = i + 1u) {
        if (height < HILLSHADING_THRESHOLDS[i + 1u]) {
            let t = (height - HILLSHADING_THRESHOLDS[i])
                / (HILLSHADING_THRESHOLDS[i + 1u] - HILLSHADING_THRESHOLDS[i]);
            return mix(HILLSHADING_COLORS[i], HILLSHADING_COLORS[i + 1u], t);
        }
    }
    return HILLSHADING_COLORS[NUM_HILLSHADE_INTERVALS];
}

fn write_vertex(
    index: u32,
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    color: vec4<f32>,
) {
    // [position.xyz, normal.xyz, uv.xy, color.rgba]
    let base = index * FLOATS_PER_VERTEX;
    vertices[base + 0u] = position.x;
    vertices[base + 1u] = position.y;
    vertices[base + 2u] = position.z;
    vertices[base + 3u] = normal.x;
    vertices[base + 4u] = normal.y;
    vertices[base + 5u] = normal.z;
    vertices[base + 6u] = uv.x;
    vertices[base + 7u] = uv.y;
    vertices[base + 8u] = color.r;
    vertices[base + 9u] = color.g;
    vertices[base + 10u] = color.b;
    vertices[base + 11u] = color.a;
}

@compute @workgroup_size(WORKGROUP_SIZE, WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // The chunk heightmap has a 1-texel border on every side so that normals
    // can be computed without special-casing the edges, so the vertex grid is
    // two texels smaller than the texture
    let tex_dims = textureDimensions(heightmap);
    let grid = vec2<i32>(i32(tex_dims.x) - 2, i32(tex_dims.y) - 2);

    // last workgroup is partial: (CHUNK_SIZE + 1) is not a multiple of 16
    let vertex = vec2<i32>(id.xy) + offset;
    if (vertex.x < 0 || vertex.y < 0 || vertex.x >= grid.x || vertex.y >= grid.y) {
        return;
    }
    let center = vertex + vec2<i32>(1, 1); //coordinate to load texture from

    let h = textureLoad(heightmap, center, 0).x;
    let left = textureLoad(heightmap, center + vec2<i32>(-1, 0), 0).x;
    let right = textureLoad(heightmap, center + vec2<i32>(1, 0), 0).x;
    let up = textureLoad(heightmap, center + vec2<i32>(0, -1), 0).x;
    let down = textureLoad(heightmap, center + vec2<i32>(0, 1), 0).x;

    // x and y in heightmap correspond to x and z in world
    let dx = (right - left) * params.world_height * 0.5;
    let dz = (down - up) * params.world_height * 0.5;
    let normal = normalize(vec3<f32>(-dx, params.map_scale, -dz));

    // chunk local position (offset is applied with instance transformation)
    let position = vec3<f32>(
        f32(vertex.x) * params.map_scale,
        h * params.world_height,
        f32(vertex.y) * params.map_scale,
    );
    let uv = vec2<f32>(f32(vertex.x), f32(vertex.y)) / vec2<f32>(f32(grid.x), f32(grid.y));

    write_vertex(
        u32(vertex.y) * u32(grid.x) + u32(vertex.x),
        position,
        normal,
        uv,
        height_to_color(h),
    );
}
