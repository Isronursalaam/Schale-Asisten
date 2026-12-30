use crate::model::{GlbModel, Vertex};
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use std::sync::Arc;
use wgpu::util::DeviceExt;
use winit::window::Window;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GlobalUniforms {
    view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DrawUniforms {
    model_matrix: [[f32; 4]; 4],
    base_color: [f32; 4],
    has_skin: u32,
    alpha_cutoff: f32,
    premultiply_alpha: u32,
    _pad: u32,
    joints: [[[f32; 4]; 4]; 128],
}

struct GpuPrimitive {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    node_index: usize,
    skin_index: Option<usize>,
    material_index: Option<usize>,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    premultiply_alpha: u32,

    depth_view: wgpu::TextureView,
    pipeline_opaque: wgpu::RenderPipeline,
    pipeline_blend: wgpu::RenderPipeline,

    global_buffer: wgpu::Buffer,
    global_bind_group: wgpu::BindGroup,

    texture_bind_groups: Vec<wgpu::BindGroup>,
    default_texture_bind_group: wgpu::BindGroup,
    primitives: Vec<GpuPrimitive>,
}

impl Renderer {
    pub fn new(window: Arc<Window>, model: &GlbModel) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });

        let surface = instance.create_surface(window).expect("Failed to create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("Failed to find GPU adapter");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("Shiroko Device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::MemoryUsage,
            },
            None,
        ))
        .expect("Failed to create device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let alpha_mode = if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::PreMultiplied)
        {
            wgpu::CompositeAlphaMode::PreMultiplied
        } else if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::PostMultiplied)
        {
            wgpu::CompositeAlphaMode::PostMultiplied
        } else if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::Inherit)
        {
            wgpu::CompositeAlphaMode::Inherit
        } else {
            caps.alpha_modes[0]
        };

        let premultiply_alpha = if alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied {
            1
        } else {
            0
        };

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let depth_view = create_depth_view(&device, config.width, config.height);

        // Bind group layouts
        let global_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Global Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Draw Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Texture Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let global_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Global Uniforms"),
            contents: bytemuck::bytes_of(&GlobalUniforms {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let global_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Global BindGroup"),
            layout: &global_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: global_buffer.as_entire_binding(),
            }],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let default_texture_bind_group =
            create_texture_bind_group(&device, &queue, &tex_layout, &sampler, 1, 1, &[255, 255, 255, 255]);

        let mut texture_bind_groups = Vec::with_capacity(model.textures.len());
        for tex in &model.textures {
            texture_bind_groups.push(create_texture_bind_group(
                &device,
                &queue,
                &tex_layout,
                &sampler,
                tex.width,
                tex.height,
                &tex.rgba,
            ));
        }

        // Shader & Pipelines
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Shiroko Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Pipeline Layout"),
            bind_group_layouts: &[&global_layout, &draw_layout, &tex_layout],
            push_constant_ranges: &[],
        });

        let pipeline_opaque = create_pipeline(&device, &pipeline_layout, &shader, format, true);
        let pipeline_blend = create_pipeline(&device, &pipeline_layout, &shader, format, false);

        // Upload primitives
        let initial_draw = DrawUniforms {
            model_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            base_color: [1.0; 4],
            has_skin: 0,
            alpha_cutoff: 0.0,
            premultiply_alpha,
            _pad: 0,
            joints: [Mat4::IDENTITY.to_cols_array_2d(); 128],
        };

        let mut primitives = Vec::new();
        for inst in &model.mesh_instances {
            for prim in &inst.primitives {
                let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Vertex Buffer"),
                    contents: bytemuck::cast_slice(&prim.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Index Buffer"),
                    contents: bytemuck::cast_slice(&prim.indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Draw Uniform Buffer"),
                    contents: bytemuck::bytes_of(&initial_draw),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
                let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Draw BindGroup"),
                    layout: &draw_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    }],
                });

                primitives.push(GpuPrimitive {
                    vertex_buffer,
                    index_buffer,
                    index_count: prim.indices.len() as u32,
                    node_index: inst.node_index,
                    skin_index: inst.skin_index,
                    material_index: prim.material_index,
                    uniform_buffer,
                    uniform_bind_group,
                });
            }
        }

        Self {
            surface,
            device,
            queue,
            config,
            premultiply_alpha,
            depth_view,
            pipeline_opaque,
            pipeline_blend,
            global_buffer,
            global_bind_group,
            texture_bind_groups,
            default_texture_bind_group,
            primitives,
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_view = create_depth_view(&self.device, width, height);
    }

    pub fn render(
        &mut self,
        model: &GlbModel,
        world_transforms: &[Mat4],
        root_transform: Mat4,
        view_proj: Mat4,
    ) {
        self.queue.write_buffer(
            &self.global_buffer,
            0,
            bytemuck::bytes_of(&GlobalUniforms {
                view_proj: view_proj.to_cols_array_2d(),
            }),
        );

        // Precompute skin matrices
        let mut skin_matrices: Vec<[[[f32; 4]; 4]; 128]> = Vec::with_capacity(model.skins.len());
        for skin in &model.skins {
            let mut mats = [Mat4::IDENTITY.to_cols_array_2d(); 128];
            for (i, (&joint_idx, &ibm)) in skin
                .joints
                .iter()
                .zip(skin.inverse_bind_matrices.iter())
                .enumerate()
                .take(128)
            {
                let m = root_transform * world_transforms[joint_idx] * ibm;
                mats[i] = m.to_cols_array_2d();
            }
            skin_matrices.push(mats);
        }

        // Update draw uniforms
        for prim in &self.primitives {
            let (base_color, alpha_cutoff) = prim
                .material_index
                .and_then(|idx| model.materials.get(idx))
                .map(|m| (m.base_color, m.alpha_cutoff))
                .unwrap_or(([1.0, 1.0, 1.0, 1.0], 0.0));

            let (has_skin, joints, model_mat) = if let Some(s_idx) = prim.skin_index {
                (1u32, skin_matrices[s_idx], Mat4::IDENTITY)
            } else {
                (
                    0u32,
                    [Mat4::IDENTITY.to_cols_array_2d(); 128],
                    root_transform * world_transforms[prim.node_index],
                )
            };

            let uniforms = DrawUniforms {
                model_matrix: model_mat.to_cols_array_2d(),
                base_color,
                has_skin,
                alpha_cutoff,
                premultiply_alpha: self.premultiply_alpha,
                _pad: 0,
                joints,
            };
            self.queue
                .write_buffer(&prim.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
        }

        let output = match self.surface.get_current_texture() {
            Ok(tex) => tex,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            Err(_) => return,
        };

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Render Encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Shiroko Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            // Pass 1: Opaque & Alpha-Mask
            pass.set_pipeline(&self.pipeline_opaque);
            pass.set_bind_group(0, &self.global_bind_group, &[]);
            for prim in &self.primitives {
                let is_blend = prim
                    .material_index
                    .and_then(|idx| model.materials.get(idx))
                    .map(|m| m.alpha_blend)
                    .unwrap_or(false);
                if is_blend {
                    continue;
                }
                draw_prim(&mut pass, prim, model, &self.texture_bind_groups, &self.default_texture_bind_group);
            }

            // Pass 2: Alpha-Blend
            pass.set_pipeline(&self.pipeline_blend);
            pass.set_bind_group(0, &self.global_bind_group, &[]);
            for prim in &self.primitives {
                let is_blend = prim
                    .material_index
                    .and_then(|idx| model.materials.get(idx))
                    .map(|m| m.alpha_blend)
                    .unwrap_or(false);
                if !is_blend {
                    continue;
                }
                draw_prim(&mut pass, prim, model, &self.texture_bind_groups, &self.default_texture_bind_group);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();
    }
}

fn draw_prim<'a>(
    pass: &mut wgpu::RenderPass<'a>,
    prim: &'a GpuPrimitive,
    model: &GlbModel,
    tex_groups: &'a [wgpu::BindGroup],
    default_tex: &'a wgpu::BindGroup,
) {
    let tex_bg = prim
        .material_index
        .and_then(|idx| model.materials.get(idx))
        .and_then(|m| m.texture_index)
        .and_then(|t_idx| tex_groups.get(t_idx))
        .unwrap_or(default_tex);

    pass.set_bind_group(1, &prim.uniform_bind_group, &[]);
    pass.set_bind_group(2, tex_bg, &[]);
    pass.set_vertex_buffer(0, prim.vertex_buffer.slice(..));
    pass.set_index_buffer(prim.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
    pass.draw_indexed(0..prim.index_count, 0, 0..1);
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Depth Texture"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_texture_bind_group(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> wgpu::BindGroup {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Model Texture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        size,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Texture BindGroup"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    opaque: bool,
) -> wgpu::RenderPipeline {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 24,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x2,
            },
            wgpu::VertexAttribute {
                offset: 32,
                shader_location: 3,
                format: wgpu::VertexFormat::Uint32x4,
            },
            wgpu::VertexAttribute {
                offset: 48,
                shader_location: 4,
                format: wgpu::VertexFormat::Float32x4,
            },
        ],
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(if opaque { "Opaque Pipeline" } else { "Blend Pipeline" }),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[vertex_layout],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: opaque,
            depth_compare: wgpu::CompareFunction::LessEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}
