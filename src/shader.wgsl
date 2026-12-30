struct GlobalUniforms {
    view_proj: mat4x4<f32>,
};

struct DrawUniforms {
    model_matrix: mat4x4<f32>,
    base_color: vec4<f32>,
    has_skin: u32,
    alpha_cutoff: f32,
    premultiply_alpha: u32,
    _pad: u32,
    joints: array<mat4x4<f32>, 128>,
};

@group(0) @binding(0)
var<uniform> globals: GlobalUniforms;

@group(1) @binding(0)
var<uniform> draw: DrawUniforms;

@group(2) @binding(0)
var base_tex: texture_2d<f32>;
@group(2) @binding(1)
var base_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var local_pos = vec4<f32>(in.position, 1.0);
    var local_norm = vec4<f32>(in.normal, 0.0);

    if (draw.has_skin != 0u) {
        let w = in.weights;
        let skin_mat =
            draw.joints[in.joints.x] * w.x +
            draw.joints[in.joints.y] * w.y +
            draw.joints[in.joints.z] * w.z +
            draw.joints[in.joints.w] * w.w;
        local_pos = skin_mat * local_pos;
        local_norm = skin_mat * local_norm;
    } else {
        local_pos = draw.model_matrix * local_pos;
        local_norm = draw.model_matrix * local_norm;
    }

    var out: VertexOutput;
    out.clip_position = globals.view_proj * local_pos;
    out.world_normal = normalize(local_norm.xyz);
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let tex_color = textureSample(base_tex, base_sampler, in.uv);
    let albedo = tex_color * draw.base_color;

    if (draw.alpha_cutoff > 0.0 && albedo.a < draw.alpha_cutoff) {
        discard;
    }

    // Soft anime-friendly hemisphere + key light
    let n = normalize(in.world_normal);
    let light_dir = normalize(vec3<f32>(0.35, 0.65, 0.7));
    let ndotl = max(dot(n, light_dir), 0.0);
    let hemi = n.y * 0.5 + 0.5;
    let lighting = mix(0.68, 0.85, hemi) + ndotl * 0.35;

    let lit = min(albedo.rgb * lighting, vec3<f32>(1.0));
    if (draw.premultiply_alpha != 0u) {
        return vec4<f32>(lit * albedo.a, albedo.a);
    }
    return vec4<f32>(lit, albedo.a);
}
