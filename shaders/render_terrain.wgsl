struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) model_col0: vec4<f32>,
    @location(5) model_col1: vec4<f32>,
    @location(6) model_col2: vec4<f32>,
    @location(7) model_col3: vec4<f32>,
};
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: mat4x4<f32>;
//unused
// @group(1) @binding(0)
// var t_diffuse: texture_2d<f32>;
// @group(1) @binding(1)
// var s_diffuse: sampler;
@group(2) @binding(0) var<uniform> light_direction: vec3<f32>;

const DIFFUSE: f32 = 0.2;

@vertex
fn vs_main(vertex: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let model_matrix = mat4x4<f32>(
            vertex.model_col0,
            vertex.model_col1,
            vertex.model_col2,
            vertex.model_col3,
        );
    let world_position = model_matrix * vec4<f32>(vertex.position, 1.0);
    out.clip_position = camera * world_position;
    let ndotl = max(0.0, dot(vertex.normal, -light_direction));
    let lighting = min(1.0, ndotl + DIFFUSE);
    // let lighting = ndotl + DIFFUSE;
    out.color = vec4<f32>(vertex.color.rgb * lighting, vertex.color.a);
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return in.color;
    // let color = vec4(in.color.a, in.color.g, in.color.b, 1.0);
    // return color;
}
