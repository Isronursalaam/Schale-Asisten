use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;
use std::path::Path;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub struct MaterialData {
    pub base_color: [f32; 4],
    pub texture_index: Option<usize>,
    pub alpha_cutoff: f32,
    pub alpha_blend: bool,
}

pub struct PrimitiveData {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub material_index: Option<usize>,
}

pub struct MeshInstance {
    pub node_index: usize,
    pub skin_index: Option<usize>,
    pub primitives: Vec<PrimitiveData>,
}

pub struct NodeData {
    pub children: Vec<usize>,
    pub base_translation: Vec3,
    pub base_rotation: Quat,
    pub base_scale: Vec3,
}

pub struct SkinData {
    pub joints: Vec<usize>,
    pub inverse_bind_matrices: Vec<Mat4>,
}

pub enum ChannelValues {
    Translation(Vec<Vec3>),
    Rotation(Vec<[f32; 4]>),
    Scale(Vec<Vec3>),
}

#[derive(Copy, Clone)]
pub enum InterpolationMode {
    Linear,
    Step,
    CubicSpline,
}

pub struct AnimationChannel {
    pub node_index: usize,
    pub timestamps: Vec<f32>,
    pub interpolation: InterpolationMode,
    pub values: ChannelValues,
}

pub struct AnimationClip {
    pub duration: f32,
    pub channels: Vec<AnimationChannel>,
}

pub struct GlbModel {
    pub textures: Vec<TextureData>,
    pub materials: Vec<MaterialData>,
    pub nodes: Vec<NodeData>,
    pub root_nodes: Vec<usize>,
    pub skins: Vec<SkinData>,
    pub mesh_instances: Vec<MeshInstance>,
    pub animations: HashMap<String, AnimationClip>,
    pub bind_min_y: f32,
    pub bind_height: f32,
}

impl GlbModel {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let (document, buffers, images) = gltf::import(path)?;

        // 1. Decode textures directly without slow CPU resizing for instant startup
        let mut textures = Vec::with_capacity(images.len());
        for img in &images {
            let rgba = match img.format {
                gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
                gltf::image::Format::R8G8B8 => {
                    let mut out = Vec::with_capacity(img.pixels.len() / 3 * 4);
                    for rgb in img.pixels.chunks_exact(3) {
                        out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                    }
                    out
                }
                _ => vec![255, 255, 255, 255],
            };
            textures.push(TextureData {
                width: img.width.max(1),
                height: img.height.max(1),
                rgba,
            });
        }

        // 2. Materials
        let mut materials = Vec::new();
        for mat in document.materials() {
            let pbr = mat.pbr_metallic_roughness();
            let base_color = pbr.base_color_factor();
            let texture_index = pbr
                .base_color_texture()
                .map(|info| info.texture().source().index());
            let (alpha_cutoff, alpha_blend) = match mat.alpha_mode() {
                gltf::material::AlphaMode::Mask => (mat.alpha_cutoff().unwrap_or(0.5), false),
                gltf::material::AlphaMode::Blend => (0.0, true),
                gltf::material::AlphaMode::Opaque => (0.0, false),
            };
            materials.push(MaterialData {
                base_color,
                texture_index,
                alpha_cutoff,
                alpha_blend,
            });
        }

        // 3. Nodes
        let node_count = document.nodes().len();
        let mut has_parent = vec![false; node_count];
        let mut nodes = Vec::with_capacity(node_count);
        for node in document.nodes() {
            let (t, r, s) = node.transform().decomposed();
            let children: Vec<usize> = node.children().map(|c| c.index()).collect();
            for &c in &children {
                has_parent[c] = true;
            }
            nodes.push(NodeData {
                children,
                base_translation: Vec3::from(t),
                base_rotation: safe_normalize_quat(r),
                base_scale: Vec3::from(s),
            });
        }
        let root_nodes: Vec<usize> = (0..node_count).filter(|&i| !has_parent[i]).collect();

        // 4. Skins
        let mut skins = Vec::new();
        for skin in document.skins() {
            let reader = skin.reader(|buffer| Some(&buffers[buffer.index()]));
            let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
            let inverse_bind_matrices: Vec<Mat4> = reader
                .read_inverse_bind_matrices()
                .map(|iter| iter.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()]);
            skins.push(SkinData {
                joints,
                inverse_bind_matrices,
            });
        }

        // 5. Meshes per node
        let mut mesh_instances = Vec::new();
        for node in document.nodes() {
            if let Some(mesh) = node.mesh() {
                let mut primitives = Vec::new();
                for prim in mesh.primitives() {
                    let reader = prim.reader(|buffer| Some(&buffers[buffer.index()]));
                    let positions: Vec<[f32; 3]> = reader
                        .read_positions()
                        .map(|it| it.collect())
                        .unwrap_or_default();
                    let normals: Vec<[f32; 3]> = reader
                        .read_normals()
                        .map(|it| it.collect())
                        .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
                    let uvs: Vec<[f32; 2]> = reader
                        .read_tex_coords(0)
                        .map(|it| it.into_f32().collect())
                        .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
                    let joints: Vec<[u16; 4]> = reader
                        .read_joints(0)
                        .map(|it| it.into_u16().collect())
                        .unwrap_or_else(|| vec![[0, 0, 0, 0]; positions.len()]);
                    let weights: Vec<[f32; 4]> = reader
                        .read_weights(0)
                        .map(|it| it.into_f32().collect())
                        .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; positions.len()]);

                    let mut vertices = Vec::with_capacity(positions.len());
                    for i in 0..positions.len() {
                        vertices.push(Vertex {
                            position: positions[i],
                            normal: normals[i],
                            uv: uvs[i],
                            joints: [
                                joints[i][0] as u32,
                                joints[i][1] as u32,
                                joints[i][2] as u32,
                                joints[i][3] as u32,
                            ],
                            weights: weights[i],
                        });
                    }

                    let indices: Vec<u32> = reader
                        .read_indices()
                        .map(|it| it.into_u32().collect())
                        .unwrap_or_else(|| (0..vertices.len() as u32).collect());

                    primitives.push(PrimitiveData {
                        vertices,
                        indices,
                        material_index: prim.material().index(),
                    });
                }

                mesh_instances.push(MeshInstance {
                    node_index: node.index(),
                    skin_index: node.skin().map(|s| s.index()),
                    primitives,
                });
            }
        }

        // 6. Animations (only load the clips we actually use for fast startup & low RAM)
        let mut animations = HashMap::new();
        for anim in document.animations() {
            let name = anim.name().unwrap_or("Unnamed");
            if !matches!(
                name,
                "Cafe_Idle" | "Cafe_Walk" | "Cafe_Reaction" | "Formation_Pickup" | "Rearrange_Ing"
            ) {
                continue;
            }
            let name = name.to_string();
            let mut duration = 0.0f32;
            let mut channels = Vec::new();

            for ch in anim.channels() {
                let target_node = ch.target().node().index();
                let reader = ch.reader(|buffer| Some(&buffers[buffer.index()]));
                let timestamps: Vec<f32> = reader
                    .read_inputs()
                    .map(|it| it.collect())
                    .unwrap_or_default();
                if let Some(&last_t) = timestamps.last() {
                    duration = duration.max(last_t);
                }
                let interpolation = match ch.sampler().interpolation() {
                    gltf::animation::Interpolation::Linear => InterpolationMode::Linear,
                    gltf::animation::Interpolation::Step => InterpolationMode::Step,
                    gltf::animation::Interpolation::CubicSpline => InterpolationMode::CubicSpline,
                };
                let values = match reader.read_outputs() {
                    Some(gltf::animation::util::ReadOutputs::Translations(it)) => {
                        ChannelValues::Translation(it.map(Vec3::from).collect())
                    }
                    Some(gltf::animation::util::ReadOutputs::Rotations(it)) => {
                        ChannelValues::Rotation(it.into_f32().collect())
                    }
                    Some(gltf::animation::util::ReadOutputs::Scales(it)) => {
                        ChannelValues::Scale(it.map(Vec3::from).collect())
                    }
                    _ => continue,
                };
                if !timestamps.is_empty() {
                    channels.push(AnimationChannel {
                        node_index: target_node,
                        timestamps,
                        interpolation,
                        values,
                    });
                }
            }

            animations.insert(
                name,
                AnimationClip {
                    duration: duration.max(0.001),
                    channels,
                },
            );
        }

        let mut model = Self {
            textures,
            materials,
            nodes,
            root_nodes,
            skins,
            mesh_instances,
            animations,
            bind_min_y: 0.0,
            bind_height: 1.0,
        };

        // Compute approximate bind-pose vertical bounds
        let world_mats = model.compute_bind_world_transforms();
        let mut min_y = f32::MAX;
        let mut max_y = f32::MIN;
        for inst in &model.mesh_instances {
            let m = world_mats[inst.node_index];
            for prim in &inst.primitives {
                for v in &prim.vertices {
                    let p = m.transform_point3(Vec3::from(v.position));
                    min_y = min_y.min(p.y);
                    max_y = max_y.max(p.y);
                }
            }
        }
        if min_y < max_y {
            model.bind_min_y = min_y;
            model.bind_height = max_y - min_y;
        }

        Ok(model)
    }

    pub fn release_cpu_buffers(&mut self) {
        self.textures.clear();
        self.textures.shrink_to_fit();
        for inst in &mut self.mesh_instances {
            for prim in &mut inst.primitives {
                prim.vertices = Vec::new();
                prim.indices = Vec::new();
            }
        }
    }

    fn compute_bind_world_transforms(&self) -> Vec<Mat4> {
        let mut world = vec![Mat4::IDENTITY; self.nodes.len()];
        for &root in &self.root_nodes {
            self.traverse_node(
                root,
                Mat4::IDENTITY,
                &self.nodes
                    .iter()
                    .map(|n| (n.base_translation, n.base_rotation, n.base_scale))
                    .collect::<Vec<_>>(),
                &mut world,
            );
        }
        world
    }

    pub fn traverse_node(
        &self,
        idx: usize,
        parent_mat: Mat4,
        local_trs: &[(Vec3, Quat, Vec3)],
        world: &mut [Mat4],
    ) {
        let (t, r, s) = local_trs[idx];
        let local = Mat4::from_scale_rotation_translation(s, r, t);
        let global = parent_mat * local;
        world[idx] = global;
        for &child in &self.nodes[idx].children {
            self.traverse_node(child, global, local_trs, world);
        }
    }
}

pub struct Animator {
    pub current_name: String,
    pub current_time: f32,
    pub looping: bool,
    pub finished: bool,

    prev_name: Option<String>,
    prev_time: f32,
    blend_elapsed: f32,
    blend_duration: f32,
}

impl Animator {
    pub fn new(initial_clip: &str) -> Self {
        Self {
            current_name: initial_clip.to_string(),
            current_time: 0.0,
            looping: true,
            finished: false,
            prev_name: None,
            prev_time: 0.0,
            blend_elapsed: 0.0,
            blend_duration: 0.22,
        }
    }

    pub fn play(&mut self, name: &str, looping: bool, fade: f32) {
        if self.current_name == name && looping && !self.finished {
            return;
        }
        self.prev_name = Some(self.current_name.clone());
        self.prev_time = self.current_time;
        self.current_name = name.to_string();
        self.current_time = 0.0;
        self.looping = looping;
        self.finished = false;
        self.blend_elapsed = 0.0;
        self.blend_duration = fade.max(0.01);
    }

    pub fn update(&mut self, dt: f32, model: &GlbModel) -> Vec<Mat4> {
        if let Some(clip) = model.animations.get(&self.current_name) {
            self.current_time += dt;
            if self.looping {
                self.current_time %= clip.duration;
            } else if self.current_time >= clip.duration {
                self.current_time = clip.duration;
                self.finished = true;
            }
        }

        if let Some(ref prev_name) = self.prev_name {
            if let Some(prev_clip) = model.animations.get(prev_name) {
                self.prev_time = (self.prev_time + dt) % prev_clip.duration;
            }
            self.blend_elapsed += dt;
            if self.blend_elapsed >= self.blend_duration {
                self.prev_name = None;
            }
        }

        let mut local_trs: Vec<(Vec3, Quat, Vec3)> = model
            .nodes
            .iter()
            .map(|n| (n.base_translation, n.base_rotation, n.base_scale))
            .collect();

        if let Some(clip) = model.animations.get(&self.current_name) {
            sample_clip(clip, self.current_time, &mut local_trs);
        }

        if let Some(ref prev_name) = self.prev_name {
            if let Some(prev_clip) = model.animations.get(prev_name) {
                let mut prev_trs: Vec<(Vec3, Quat, Vec3)> = model
                    .nodes
                    .iter()
                    .map(|n| (n.base_translation, n.base_rotation, n.base_scale))
                    .collect();
                sample_clip(prev_clip, self.prev_time, &mut prev_trs);

                let alpha = (self.blend_elapsed / self.blend_duration).clamp(0.0, 1.0);
                for i in 0..local_trs.len() {
                    local_trs[i].0 = prev_trs[i].0.lerp(local_trs[i].0, alpha);
                    local_trs[i].1 = prev_trs[i].1.slerp(local_trs[i].1, alpha);
                    local_trs[i].2 = prev_trs[i].2.lerp(local_trs[i].2, alpha);
                }
            }
        }

        let mut world = vec![Mat4::IDENTITY; model.nodes.len()];
        for &root in &model.root_nodes {
            model.traverse_node(root, Mat4::IDENTITY, &local_trs, &mut world);
        }
        world
    }
}

fn safe_normalize_quat(q: [f32; 4]) -> Quat {
    let q = Quat::from_array(q);
    if q.length_squared() > 1e-8 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

fn find_keyframe(timestamps: &[f32], time: f32) -> (usize, usize, f32, f32) {
    if timestamps.len() <= 1 || time <= timestamps[0] {
        return (0, 0, 0.0, 0.0);
    }
    let last = timestamps.len() - 1;
    if time >= timestamps[last] {
        return (last, last, 0.0, 0.0);
    }
    let idx = timestamps.partition_point(|&t| t <= time).saturating_sub(1);
    let next = (idx + 1).min(last);
    let span = timestamps[next] - timestamps[idx];
    let factor = if span > 1e-6 {
        (time - timestamps[idx]) / span
    } else {
        0.0
    };
    (idx, next, factor, span)
}

fn cubic_hermite_vec3(p0: Vec3, m0: Vec3, p1: Vec3, m1: Vec3, u: f32, dt: f32) -> Vec3 {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    p0 * h00 + (m0 * dt) * h10 + p1 * h01 + (m1 * dt) * h11
}

fn cubic_hermite_quat(p0: [f32; 4], m0: [f32; 4], p1: [f32; 4], m1: [f32; 4], u: f32, dt: f32) -> Quat {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    let out = [
        p0[0] * h00 + m0[0] * dt * h10 + p1[0] * h01 + m1[0] * dt * h11,
        p0[1] * h00 + m0[1] * dt * h10 + p1[1] * h01 + m1[1] * dt * h11,
        p0[2] * h00 + m0[2] * dt * h10 + p1[2] * h01 + m1[2] * dt * h11,
        p0[3] * h00 + m0[3] * dt * h10 + p1[3] * h01 + m1[3] * dt * h11,
    ];
    safe_normalize_quat(out)
}

fn sample_clip(clip: &AnimationClip, time: f32, out_trs: &mut [(Vec3, Quat, Vec3)]) {
    for ch in &clip.channels {
        let (i0, i1, u, dt) = find_keyframe(&ch.timestamps, time);
        match (&ch.values, ch.interpolation) {
            (ChannelValues::Translation(vals), InterpolationMode::Linear) => {
                if i1 < vals.len() {
                    out_trs[ch.node_index].0 = vals[i0].lerp(vals[i1], u);
                }
            }
            (ChannelValues::Translation(vals), InterpolationMode::Step) => {
                if i0 < vals.len() {
                    out_trs[ch.node_index].0 = vals[i0];
                }
            }
            (ChannelValues::Translation(vals), InterpolationMode::CubicSpline) => {
                let k0 = i0 * 3;
                let k1 = i1 * 3;
                if k1 + 1 < vals.len() {
                    out_trs[ch.node_index].0 = if i0 == i1 {
                        vals[k0 + 1]
                    } else {
                        cubic_hermite_vec3(vals[k0 + 1], vals[k0 + 2], vals[k1 + 1], vals[k1], u, dt)
                    };
                }
            }
            (ChannelValues::Rotation(vals), InterpolationMode::Linear) => {
                if i1 < vals.len() {
                    let q0 = safe_normalize_quat(vals[i0]);
                    let q1 = safe_normalize_quat(vals[i1]);
                    out_trs[ch.node_index].1 = q0.slerp(q1, u);
                }
            }
            (ChannelValues::Rotation(vals), InterpolationMode::Step) => {
                if i0 < vals.len() {
                    out_trs[ch.node_index].1 = safe_normalize_quat(vals[i0]);
                }
            }
            (ChannelValues::Rotation(vals), InterpolationMode::CubicSpline) => {
                let k0 = i0 * 3;
                let k1 = i1 * 3;
                if k1 + 1 < vals.len() {
                    out_trs[ch.node_index].1 = if i0 == i1 {
                        safe_normalize_quat(vals[k0 + 1])
                    } else {
                        cubic_hermite_quat(vals[k0 + 1], vals[k0 + 2], vals[k1 + 1], vals[k1], u, dt)
                    };
                }
            }
            (ChannelValues::Scale(vals), InterpolationMode::Linear) => {
                if i1 < vals.len() {
                    out_trs[ch.node_index].2 = vals[i0].lerp(vals[i1], u);
                }
            }
            (ChannelValues::Scale(vals), InterpolationMode::Step) => {
                if i0 < vals.len() {
                    out_trs[ch.node_index].2 = vals[i0];
                }
            }
            (ChannelValues::Scale(vals), InterpolationMode::CubicSpline) => {
                let k0 = i0 * 3;
                let k1 = i1 * 3;
                if k1 + 1 < vals.len() {
                    out_trs[ch.node_index].2 = if i0 == i1 {
                        vals[k0 + 1]
                    } else {
                        cubic_hermite_vec3(vals[k0 + 1], vals[k0 + 2], vals[k1 + 1], vals[k1], u, dt)
                    };
                }
            }
        }
    }
}
