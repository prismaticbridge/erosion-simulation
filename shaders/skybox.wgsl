struct VertexInput {
    @location(0) position: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) direction: vec3<f32>,
};

struct Camera {
    view_proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
    ray_scale: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> camera: Camera;

@group(1) @binding(0)
var t_sky: texture_2d<f32>;
@group(1) @binding(1)
var s_sky: sampler;

const TAU: f32 = 6.28318530718;
const PI: f32 = 3.14159265359;

@vertex
fn vs_main(vertex: VertexInput) -> VertexOutput {
    let ndc = vertex.position.xy;

    // Build a small camera-space ray, then rotate it into world space.
    // Using w = 0 ignores the camera translation, so the sky only follows
    // rotation and appears infinitely far away.
    let camera_direction = vec3<f32>(
        ndc.x * camera.ray_scale.x,
        ndc.y * camera.ray_scale.y,
        camera.ray_scale.z,
    );
    let world_direction = (camera.inv_view * vec4<f32>(camera_direction, 0.0)).xyz;

    var out: VertexOutput;
    out.clip_position = vec4<f32>(ndc, 1.0, 1.0);
    out.direction = world_direction;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let dir = normalize(in.direction);

    // Equirectangular panorama: the image center faces -Z (the default
    // forward direction), and the top of the image is +Y.
    let u = atan2(dir.x, -dir.z) / TAU + 0.5;
    let v = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    return textureSample(t_sky, s_sky, vec2<f32>(u, v));
}
