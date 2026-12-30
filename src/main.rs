#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod model;
mod renderer;

use glam::{Mat4, Vec3};
use model::{Animator, GlbModel};
use renderer::Renderer;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tray_icon::menu::{Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};
use windows_sys::Win32::Foundation::{POINT, RECT};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GetCursorPos, SystemParametersInfoW, SPI_GETWORKAREA,
};
use winit::application::ApplicationHandler;
use winit::dpi::{PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::platform::windows::WindowAttributesExtWindows;
use winit::window::{CursorIcon, Window, WindowId, WindowLevel};

const BASE_WIN_W: i32 = 260;
const BASE_WIN_H: i32 = 290;
const WALK_SPEED: f32 = 95.0;
const GRAVITY: f32 = 1400.0;

#[derive(Copy, Clone, PartialEq, Eq)]
enum PetState {
    Idle,
    Walk,
    React,
    Drag,
    Fall,
}

fn get_work_area() -> RECT {
    let mut rect = RECT {
        left: 0,
        top: 0,
        right: 1920,
        bottom: 1040,
    };
    unsafe {
        SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut rect as *mut _ as *mut _, 0);
    }
    rect
}

fn get_cursor_pos() -> (i32, i32) {
    let mut pt = POINT { x: 0, y: 0 };
    unsafe {
        GetCursorPos(&mut pt);
    }
    (pt.x, pt.y)
}

fn find_glb_path() -> PathBuf {
    let local = PathBuf::from("Shiroko.glb");
    if local.exists() {
        return local;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("Shiroko.glb");
            if candidate.exists() {
                return candidate;
            }
        }
    }
    local
}

fn create_tray_icon() -> Icon {
    let size = 16usize;
    let mut rgba = vec![0u8; size * size * 4];
    for y in 0..size {
        for x in 0..size {
            let idx = (y * size + x) * 4;
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist <= 7.0 {
                if dist <= 3.0 {
                    rgba[idx..idx + 4].copy_from_slice(&[255, 255, 255, 255]);
                } else {
                    rgba[idx..idx + 4].copy_from_slice(&[56, 189, 248, 255]);
                }
            }
        }
    }
    Icon::from_rgba(rgba, size as u32, size as u32).expect("Failed to create tray icon")
}

struct MenuIds {
    toggle_walk: MenuId,
    reaction: MenuId,
    reset: MenuId,
    size_small: MenuId,
    size_normal: MenuId,
    size_large: MenuId,
    quit: MenuId,
}

struct App {
    model: GlbModel,
    animator: Animator,
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,

    _tray: Option<TrayIcon>,
    menu_ids: MenuIds,

    // Position & movement in screen pixels
    win_x: f32,
    win_y: f32,
    scale_mult: f32,
    state: PetState,
    walk_paused: bool,
    state_timer: f32,
    target_x: f32,
    current_yaw: f32,
    target_yaw: f32,
    velocity_y: f32,

    // Drag & hit-test state
    hittest_enabled: bool,
    is_mouse_down: bool,
    drag_moved: bool,
    drag_start_cursor: (i32, i32),
    drag_start_win: (f32, f32),

    last_frame: Instant,
}

impl App {
    fn new(model: GlbModel) -> (Self, Menu) {
        let menu = Menu::new();
        let item_title = MenuItem::new("Shiroko Desktop Pet", false, None);
        let item_walk = MenuItem::new("Toggle Walk / Pause", true, None);
        let item_react = MenuItem::new("Reaction", true, None);
        let item_reset = MenuItem::new("Reset Position", true, None);
        let item_small = MenuItem::new("Size: Small (0.75x)", true, None);
        let item_normal = MenuItem::new("Size: Normal (1.0x)", true, None);
        let item_large = MenuItem::new("Size: Large (1.35x)", true, None);
        let item_quit = MenuItem::new("Quit", true, None);

        let _ = menu.append(&item_title);
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&item_walk);
        let _ = menu.append(&item_react);
        let _ = menu.append(&item_reset);
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&item_small);
        let _ = menu.append(&item_normal);
        let _ = menu.append(&item_large);
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&item_quit);

        let menu_ids = MenuIds {
            toggle_walk: item_walk.id().clone(),
            reaction: item_react.id().clone(),
            reset: item_reset.id().clone(),
            size_small: item_small.id().clone(),
            size_normal: item_normal.id().clone(),
            size_large: item_large.id().clone(),
            quit: item_quit.id().clone(),
        };

        let work = get_work_area();
        let win_x = ((work.left + work.right - BASE_WIN_W) / 2) as f32;
        let win_y = work.top as f32;
        let initial_anim = if model.animations.contains_key("Formation_Pickup") {
            "Formation_Pickup"
        } else {
            "Cafe_Idle"
        };

        let app = Self {
            model,
            animator: Animator::new(initial_anim),
            window: None,
            renderer: None,
            _tray: None,
            menu_ids,
            win_x,
            win_y,
            scale_mult: 1.0,
            state: PetState::Fall,
            walk_paused: false,
            state_timer: 2.0,
            target_x: win_x,
            current_yaw: 0.0,
            target_yaw: 0.0,
            velocity_y: 0.0,
            hittest_enabled: false,
            is_mouse_down: false,
            drag_moved: false,
            drag_start_cursor: (0, 0),
            drag_start_win: (win_x, win_y),
            last_frame: Instant::now(),
        };

        (app, menu)
    }

    fn current_win_size(&self) -> (i32, i32) {
        (
            (BASE_WIN_W as f32 * self.scale_mult).round() as i32,
            (BASE_WIN_H as f32 * self.scale_mult).round() as i32,
        )
    }

    fn ground_y(&self) -> f32 {
        let work = get_work_area();
        let (_, h) = self.current_win_size();
        (work.bottom - h) as f32
    }

    fn enter_idle(&mut self, duration: f32) {
        self.state = PetState::Idle;
        self.state_timer = duration;
        self.target_yaw = 0.0;
        self.animator.play("Cafe_Idle", true, 0.22);
    }

    fn pick_next_walk(&mut self) {
        let work = get_work_area();
        let (w, _) = self.current_win_size();
        let min_x = work.left as f32;
        let max_x = (work.right - w).max(work.left) as f32;
        let span = (max_x - min_x).max(1.0);

        // Pseudo-random target using subsec nanos
        let seed = Instant::now().elapsed().subsec_nanos()
            ^ (std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(12345));
        let mut r = (seed % 10_000) as f32 / 10_000.0;
        let mut next_x = min_x + r * span;
        if (next_x - self.win_x).abs() < 120.0 && span > 260.0 {
            r = ((seed.wrapping_mul(1664525).wrapping_add(1013904223)) % 10_000) as f32 / 10_000.0;
            next_x = if self.win_x > min_x + span * 0.5 {
                min_x + r * (span * 0.4)
            } else {
                max_x - r * (span * 0.4)
            };
        }

        self.target_x = next_x.clamp(min_x, max_x);
        self.target_yaw = if self.target_x >= self.win_x {
            std::f32::consts::FRAC_PI_2 * 0.88
        } else {
            -std::f32::consts::FRAC_PI_2 * 0.88
        };
        self.state = PetState::Walk;
        self.animator.play("Cafe_Walk", true, 0.22);
    }

    fn trigger_reaction(&mut self) {
        if self.state == PetState::Drag || self.state == PetState::Fall {
            return;
        }
        if self.model.animations.contains_key("Cafe_Reaction") {
            self.state = PetState::React;
            self.target_yaw = 0.0;
            self.animator.play("Cafe_Reaction", false, 0.15);
        }
    }

    fn apply_scale(&mut self, mult: f32) {
        let old_ground = self.ground_y();
        let was_on_ground = (self.win_y - old_ground).abs() < 2.0;
        self.scale_mult = mult;
        let (w, h) = self.current_win_size();
        if was_on_ground {
            self.win_y = self.ground_y();
        }
        if let Some(ref win) = self.window {
            let _ = win.request_inner_size(PhysicalSize::new(w as u32, h as u32));
            win.set_outer_position(PhysicalPosition::new(
                self.win_x.round() as i32,
                self.win_y.round() as i32,
            ));
        }
    }

    fn handle_tray_events(&mut self, event_loop: &ActiveEventLoop) {
        while let Ok(ev) = MenuEvent::receiver().try_recv() {
            if ev.id == self.menu_ids.quit {
                event_loop.exit();
            } else if ev.id == self.menu_ids.toggle_walk {
                self.walk_paused = !self.walk_paused;
                if self.walk_paused && self.state == PetState::Walk {
                    self.enter_idle(9999.0);
                } else if !self.walk_paused && self.state == PetState::Idle {
                    self.pick_next_walk();
                }
            } else if ev.id == self.menu_ids.reaction {
                self.trigger_reaction();
            } else if ev.id == self.menu_ids.reset {
                let work = get_work_area();
                let (w, _) = self.current_win_size();
                self.win_x = ((work.left + work.right - w) / 2) as f32;
                self.win_y = self.ground_y();
                self.enter_idle(1.5);
            } else if ev.id == self.menu_ids.size_small {
                self.apply_scale(0.75);
            } else if ev.id == self.menu_ids.size_normal {
                self.apply_scale(1.0);
            } else if ev.id == self.menu_ids.size_large {
                self.apply_scale(1.35);
            }
        }
    }

    fn update_hittest(&mut self) {
        let Some(ref win) = self.window else { return };
        if self.is_mouse_down {
            if !self.hittest_enabled {
                self.hittest_enabled = true;
                let _ = win.set_cursor_hittest(true);
            }
            return;
        }

        let (cx, cy) = get_cursor_pos();
        let (w, h) = self.current_win_size();
        let lx = cx - self.win_x.round() as i32;
        let ly = cy - self.win_y.round() as i32;

        // Interactive region centered on Shiroko (leaves outer transparent margin click-through)
        let pad_x = (w as f32 * 0.22) as i32;
        let pad_top = (h as f32 * 0.14) as i32;
        let inside = lx >= pad_x && lx <= (w - pad_x) && ly >= pad_top && ly <= h;

        if inside != self.hittest_enabled {
            self.hittest_enabled = inside;
            let _ = win.set_cursor_hittest(inside);
            win.set_cursor(if inside {
                CursorIcon::Grab
            } else {
                CursorIcon::Default
            });
        }
    }

    fn step_simulation(&mut self, dt: f32) {
        // Smooth yaw interpolation
        let yaw_t = (dt * 10.0).min(1.0);
        self.current_yaw += (self.target_yaw - self.current_yaw) * yaw_t;

        match self.state {
            PetState::Idle => {
                if !self.walk_paused {
                    self.state_timer -= dt;
                    if self.state_timer <= 0.0 {
                        self.pick_next_walk();
                    }
                }
            }
            PetState::Walk => {
                let dx = self.target_x - self.win_x;
                let step = WALK_SPEED * dt;
                if dx.abs() <= step {
                    self.win_x = self.target_x;
                    let pause = 2.0
                        + ((std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.subsec_millis())
                            .unwrap_or(500)
                            % 3000) as f32
                            / 1000.0);
                    self.enter_idle(pause);
                } else {
                    self.win_x += dx.signum() * step;
                }
            }
            PetState::React => {
                if self.animator.finished {
                    self.enter_idle(1.5);
                }
            }
            PetState::Drag => {
                let (cx, cy) = get_cursor_pos();
                let work = get_work_area();
                let (w, h) = self.current_win_size();
                let nx = self.drag_start_win.0 + (cx - self.drag_start_cursor.0) as f32;
                let ny = self.drag_start_win.1 + (cy - self.drag_start_cursor.1) as f32;
                self.win_x = nx.clamp(work.left as f32, (work.right - w) as f32);
                self.win_y = ny.clamp(work.top as f32, (work.bottom - h) as f32);
            }
            PetState::Fall => {
                self.velocity_y += GRAVITY * dt;
                self.win_y += self.velocity_y * dt;
                let gy = self.ground_y();
                if self.win_y >= gy {
                    self.win_y = gy;
                    self.velocity_y = 0.0;
                    self.enter_idle(1.2);
                }
            }
        }

        if let Some(ref win) = self.window {
            let nx = self.win_x.round() as i32;
            let ny = self.win_y.round() as i32;
            if self.state == PetState::Walk || self.state == PetState::Drag || self.state == PetState::Fall {
                win.set_outer_position(PhysicalPosition::new(nx, ny));
            }
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let (w, h) = self.current_win_size();
        let attrs = Window::default_attributes()
            .with_title("Shiroko Desktop Pet")
            .with_inner_size(PhysicalSize::new(w as u32, h as u32))
            .with_position(PhysicalPosition::new(
                self.win_x.round() as i32,
                self.win_y.round() as i32,
            ))
            .with_transparent(true)
            .with_decorations(false)
            .with_resizable(false)
            .with_window_level(WindowLevel::AlwaysOnTop)
            .with_skip_taskbar(true);

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create overlay window"),
        );
        let _ = window.set_cursor_hittest(false);

        let renderer = Renderer::new(window.clone(), &self.model);
        // Free CPU-side vertex/index/texture buffers now that GPU buffers are uploaded
        self.model.release_cpu_buffers();

        self.last_frame = Instant::now();
        window.request_redraw();
        self.window = Some(window);
        self.renderer = Some(renderer);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(ref mut r) = self.renderer {
                    r.resize(size.width, size.height);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                self.is_mouse_down = true;
                self.drag_moved = false;
                self.drag_start_cursor = get_cursor_pos();
                self.drag_start_win = (self.win_x, self.win_y);
                if let Some(ref win) = self.window {
                    win.set_cursor(CursorIcon::Grabbing);
                }
            }
            WindowEvent::CursorMoved { .. } => {
                if self.is_mouse_down && !self.drag_moved {
                    let (cx, cy) = get_cursor_pos();
                    let dx = (cx - self.drag_start_cursor.0) as f32;
                    let dy = (cy - self.drag_start_cursor.1) as f32;
                    if (dx * dx + dy * dy).sqrt() > 5.0 {
                        self.drag_moved = true;
                        self.state = PetState::Drag;
                        self.target_yaw = 0.0;
                        if self.model.animations.contains_key("Formation_Pickup") {
                            self.animator.play("Formation_Pickup", true, 0.15);
                        } else if self.model.animations.contains_key("Rearrange_Ing") {
                            self.animator.play("Rearrange_Ing", true, 0.15);
                        }
                    }
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                if self.is_mouse_down {
                    self.is_mouse_down = false;
                    if let Some(ref win) = self.window {
                        win.set_cursor(CursorIcon::Grab);
                    }
                    if !self.drag_moved {
                        self.trigger_reaction();
                    } else if self.win_y < self.ground_y() - 2.0 {
                        self.state = PetState::Fall;
                        self.velocity_y = 0.0;
                    } else {
                        self.win_y = self.ground_y();
                        self.enter_idle(1.5);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().min(0.05);
                self.last_frame = now;

                self.step_simulation(dt);
                let world_transforms = self.animator.update(dt, &self.model);

                if let (Some(ref mut renderer), Some(ref win)) = (&mut self.renderer, &self.window) {
                    let size = win.inner_size();
                    let w = size.width.max(1) as f32;
                    let h = size.height.max(1) as f32;

                    let target_px_h = h * 0.65;
                    let model_scale = target_px_h / 0.95;
                    let bottom_pad = if self.state == PetState::Drag || self.state == PetState::Fall {
                        h * 0.22
                    } else {
                        2.0
                    };
                    let bottom_y = -h * 0.5 + bottom_pad;

                    let root_transform = Mat4::from_translation(Vec3::new(
                        0.0,
                        bottom_y,
                        0.0,
                    )) * Mat4::from_rotation_y(self.current_yaw)
                        * Mat4::from_scale(Vec3::splat(model_scale));

                    let view_proj = Mat4::orthographic_rh(
                        -w * 0.5,
                        w * 0.5,
                        -h * 0.5,
                        h * 0.5,
                        -1000.0,
                        1000.0,
                    );

                    renderer.render(&self.model, &world_transforms, root_transform, view_proj);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.handle_tray_events(event_loop);
        self.update_hittest();
        if let Some(ref win) = self.window {
            win.request_redraw();
        }
    }
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        let _ = std::fs::write("shiroko_error.log", format!("{info}"));
    }));

    let glb_path = find_glb_path();
    let model = match GlbModel::load(&glb_path) {
        Ok(m) => m,
        Err(e) => {
            let _ = std::fs::write("shiroko_error.log", format!("Failed to load Shiroko.glb: {e}"));
            return;
        }
    };
    #[cfg(debug_assertions)]
    {
        eprintln!(
            "Loaded Shiroko.glb: meshes={}, skins={}, anims={}, bind_min_y={:.3}, bind_height={:.3}",
            model.mesh_instances.len(),
            model.skins.len(),
            model.animations.len(),
            model.bind_min_y,
            model.bind_height
        );
        let mut anim = Animator::new("Cafe_Idle");
        let wt = anim.update(0.1, &model);
        let head_y = wt[38].w_axis.y;
        let foot_y = wt[116].w_axis.y;
        let pelvis_y = wt[42].w_axis.y;
        eprintln!("Cafe_Idle @0.1s: head_y={:.3}, pelvis_y={:.3}, foot_y={:.3}", head_y, pelvis_y, foot_y);
    }

    let event_loop = EventLoop::new().expect("Failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);

    let (mut app, menu) = App::new(model);
    let tray = TrayIconBuilder::new()
        .with_menu(Box::new(menu))
        .with_tooltip("Shiroko Desktop Pet")
        .with_icon(create_tray_icon())
        .build()
        .ok();
    app._tray = tray;

    let _ = event_loop.run_app(&mut app);
}
