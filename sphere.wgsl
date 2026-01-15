struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
};

struct ModelUniform {
    transform: mat4x4<f32>,
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(1) @binding(0) var<uniform> model: ModelUniform;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) world_pos: vec3<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = model.transform * vec4<f32>(in.position, 1.0);
    out.world_pos = world_pos.xyz;

    out.world_normal = (model.transform * vec4<f32>(in.normal, 0.0)).xyz;
    
    out.clip_pos = camera.proj * camera.view * world_pos;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let N = normalize(in.world_normal);
    let L = normalize(vec3<f32>(5.0, 10.0, 5.0) - in.world_pos);
    
    let diffuse = max(dot(N, L), 0.0);
    let ambient = 0.2;
    
    let final_color = model.color.rgb * (diffuse + ambient);
    
    return vec4<f32>(final_color, 1.0);
}