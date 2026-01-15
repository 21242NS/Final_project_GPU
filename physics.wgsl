struct SimParams {
    delta_t: f32,
    mass: f32,
    gravity: f32,
    stiffness_struct: f32,
    stiffness_shear: f32,
    stiffness_bend: f32,
    damping: f32,
    sphere_radius: f32,
    sphere_x: f32,
    sphere_y: f32,
    sphere_z: f32,
    spacing: f32,
    cloth_size_x: u32,
    cloth_size_y: u32,
    dummy_padding: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>, 
    @location(2) uv: vec2<f32>,
};

struct CameraUniform {
    light_pos: vec4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> velocities: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> normals: array<vec4<f32>>;

@group(1) @binding(0) var<uniform> camera: CameraUniform;

fn get_index(x: i32, y: i32) -> i32 {
    if (x < 0 || x >= i32(params.cloth_size_x) || y < 0 || y >= i32(params.cloth_size_y)) {
        return -1;
    }
    return y * i32(params.cloth_size_x) + x;
}

fn spring_force(idx_a: i32, idx_b: i32, k: f32, rest_length: f32) -> vec3<f32> {
    if (idx_b == -1) { return vec3<f32>(0.0); }
    let pos_a = positions[idx_a].xyz;
    let pos_b = positions[idx_b].xyz;
    let diff = pos_a - pos_b;
    let dist = length(diff);
    if (dist == 0.0) { return vec3<f32>(0.0); }
    let correction = (dist - rest_length);
    let dir = diff / dist; 
    return -k * correction * dir;
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x = i32(global_id.x);
    let y = i32(global_id.y);
    let idx = get_index(x, y);

    if (idx == -1) { return; }

    let my_pos = positions[idx].xyz;
    let my_vel = velocities[idx].xyz;
    
    var force = vec3<f32>(0.0, -params.gravity * params.mass, 0.0);
    force += -params.damping * my_vel;

    let step_len = params.spacing;
    force += spring_force(idx, get_index(x + 1, y), params.stiffness_struct, step_len);
    force += spring_force(idx, get_index(x - 1, y), params.stiffness_struct, step_len);
    force += spring_force(idx, get_index(x, y + 1), params.stiffness_struct, step_len);
    force += spring_force(idx, get_index(x, y - 1), params.stiffness_struct, step_len);
    let diag_len = sqrt(2.0) * step_len;
    force += spring_force(idx, get_index(x + 1, y + 1), params.stiffness_shear, diag_len);
    force += spring_force(idx, get_index(x - 1, y + 1), params.stiffness_shear, diag_len);
    force += spring_force(idx, get_index(x + 1, y - 1), params.stiffness_shear, diag_len);
    force += spring_force(idx, get_index(x - 1, y - 1), params.stiffness_shear, diag_len);
    let bend_len = 2.0 * step_len;
    force += spring_force(idx, get_index(x + 2, y), params.stiffness_bend, bend_len);
    force += spring_force(idx, get_index(x - 2, y), params.stiffness_bend, bend_len);
    force += spring_force(idx, get_index(x, y + 2), params.stiffness_bend, bend_len);
    force += spring_force(idx, get_index(x, y - 2), params.stiffness_bend, bend_len);

    let accel = force / params.mass;
    let new_vel_temp = my_vel + params.delta_t * accel;
    var new_pos = my_pos + params.delta_t * new_vel_temp;

    let sphere_center = vec3<f32>(params.sphere_x, params.sphere_y, params.sphere_z);
    let safe_radius = params.sphere_radius * 1.01;
    let radius_sq = safe_radius * safe_radius;
    
    var final_vel = new_vel_temp;
    var collided = false;

    let to_new = new_pos - sphere_center;
    if (dot(to_new, to_new) < radius_sq) {
        collided = true;
    } else {
        let segment = new_pos - my_pos;
        let a = dot(segment, segment);
        if (a > 0.0) {
            let b = 2.0 * dot(segment, my_pos - sphere_center);
            let c = dot(my_pos - sphere_center, my_pos - sphere_center) - radius_sq;
            let disc = b * b - 4.0 * a * c;
            if (disc >= 0.0) {
                let t = (-b - sqrt(disc)) / (2.0 * a);
                if (t >= 0.0 && t <= 1.0) {
                    new_pos = my_pos + segment * t;
                    collided = true;
                }
            }
        }
    }

    if (collided) {
        let to_vertex = new_pos - sphere_center;
        let dist = max(length(to_vertex), 1e-5);
        let normal_coll = to_vertex / dist;
        
        new_pos = sphere_center + normal_coll * safe_radius;
        
        let v_n_val = dot(final_vel, normal_coll);
        let v_n = v_n_val * normal_coll;
        let v_t = final_vel - v_n;
        
        var new_v_n = vec3<f32>(0.0);
        if (v_n_val < 0.0) {
             new_v_n = vec3<f32>(0.0);
        } else {
             new_v_n = v_n;
        }

        let friction_coef = 0.5;
        let new_v_t = v_t * (1.0 - friction_coef);
        
        final_vel = new_v_n + new_v_t;
    }
    
    velocities[idx] = vec4<f32>(final_vel, 0.0);
    positions[idx] = vec4<f32>(new_pos, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_normals(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x = i32(global_id.x);
    let y = i32(global_id.y);
    let idx = get_index(x, y);
    if (idx == -1) { return; }
    let p = positions[idx].xyz;
    let p_up = positions[get_index(x, y - 1)].xyz; 
    let p_right = positions[get_index(x + 1, y)].xyz;
    var n = vec3<f32>(0.0, 1.0, 0.0);
    if (get_index(x + 1, y) != -1 && get_index(x, y - 1) != -1) {
        n = normalize(cross(p_up - p, p_right - p));
    }
    normals[idx] = vec4<f32>(n, 0.0);
}

@vertex
fn vs_main(@builtin(vertex_index) v_idx: u32) -> VertexOutput {
    var out: VertexOutput;
    let pos = positions[v_idx].xyz;
    let norm = normals[v_idx].xyz;
    out.uv = vec2<f32>(0.0, 0.0);
    out.world_pos = pos;
    out.world_normal = norm;
    out.clip_position = camera.proj * camera.view * vec4<f32>(pos, 1.0);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let L = normalize(camera.light_pos.xyz - in.world_pos);
    let N = normalize(in.world_normal);
    let V = normalize(camera.cam_pos.xyz - in.world_pos);
    let ambient = 0.2;
    let diffuse = max(dot(N, L), 0.0);
    let R = reflect(-L, N);
    let specular = pow(max(dot(R, V), 0.0), 16.0) * 0.3;
    let albedo = vec3<f32>(0.15, 0.25, 0.65); 
    let final_color = albedo * (ambient + diffuse) + vec3<f32>(specular);
    return vec4<f32>(final_color, 1.0);
}
