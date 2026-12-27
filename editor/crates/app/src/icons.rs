//! Typed vector outline icon system (no missing Unicode glyphs or font dependencies).
//! Every icon paints directly with `egui::Painter` at crisp 1.5px stroke, inheriting text color.

use eframe::egui::{self, pos2, vec2, Color32, Pos2, Rect, Response, Sense, Stroke, Ui};
use std::f32::consts::TAU;

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Scan,
    SidebarRight,
    Minus,
    Copy,
    Close,
    Settings,
    Play,
    Files,
    Search,
    GitBranch,
    Robot,
    Sparkles,
    Check,
    Loader,
    Pause,
    ShieldLock,
    ArrowUp,
    Cpu,
    ChevronDown,
    ChevronRight,
    FileCode,
    FileSettings,
    FileText,
    Folder,
    AlertTriangle,
    GitFork,
    GitCommit,
    CircleDot,
    History,
    ArrowsMinimize,
    Plus,
    Trash,
    Columns,
    Bell,
    BugPlay,
    Blocks,
    SidebarLeft,
    PanelBottom,
    FolderPlus,
    Palette,
    Image,
    Video,
    Cube,
    MessageSquare,
    Globe,
    Stop,
    ArrowLeft,
    Download,
    ExternalLink,
    Sliders,
    Sun,
    Moon,
    Mic,
    Keyboard,
    Activity,
}

pub fn paint_icon(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32) {
    let c = rect.center();
    let s = rect.width().min(rect.height()) * 0.5;
    let st = Stroke::new(1.5_f32, color);
    let thin = Stroke::new(1.2_f32, color);
    let p = |x: f32, y: f32| pos2(c.x + x * s, c.y + y * s);

    match icon {
        Icon::Scan => {
            let k = 0.72;
            let l = 0.36;
            // 4 corner brackets
            painter.line_segment([p(-k, -k + l), p(-k, -k)], st);
            painter.line_segment([p(-k, -k), p(-k + l, -k)], st);
            painter.line_segment([p(k - l, -k), p(k, -k)], st);
            painter.line_segment([p(k, -k), p(k, -k + l)], st);
            painter.line_segment([p(-k, k - l), p(-k, k)], st);
            painter.line_segment([p(-k, k), p(-k + l, k)], st);
            painter.line_segment([p(k - l, k), p(k, k)], st);
            painter.line_segment([p(k, k), p(k, k - l)], st);
        }
        Icon::SidebarRight => {
            let r = Rect::from_center_size(c, vec2(s * 1.45, s * 1.25));
            painter.rect_stroke(r, 2.0, st, egui::StrokeKind::Middle);
            let x = r.right() - r.width() * 0.35;
            painter.line_segment([pos2(x, r.top()), pos2(x, r.bottom())], st);
        }
        Icon::Minus => {
            painter.line_segment([p(-0.55, 0.0), p(0.55, 0.0)], st);
        }
        Icon::Copy => {
            // Crisp Windows-style overlapping restore icon (front square + clean back top-right L)
            let front = Rect::from_min_max(p(-0.56, -0.26), p(0.28, 0.58));
            painter.rect_stroke(front, 1.0, st, egui::StrokeKind::Middle);
            painter.line_segment([p(-0.24, -0.26), p(-0.24, -0.56)], thin);
            painter.line_segment([p(-0.24, -0.56), p(0.58, -0.56)], thin);
            painter.line_segment([p(0.58, -0.56), p(0.58, 0.26)], thin);
            painter.line_segment([p(0.58, 0.26), p(0.28, 0.26)], thin);
        }
        Icon::Close => {
            painter.line_segment([p(-0.48, -0.48), p(0.48, 0.48)], st);
            painter.line_segment([p(0.48, -0.48), p(-0.48, 0.48)], st);
        }
        Icon::Settings => {
            painter.circle_stroke(c, s * 0.34, st);
            for i in 0..8 {
                let a = (i as f32 / 8.0) * TAU;
                painter.line_segment(
                    [
                        pos2(c.x + a.cos() * s * 0.46, c.y + a.sin() * s * 0.46),
                        pos2(c.x + a.cos() * s * 0.72, c.y + a.sin() * s * 0.72),
                    ],
                    thin,
                );
            }
        }
        Icon::Play => {
            let pts = vec![p(-0.36, -0.52), p(0.56, 0.0), p(-0.36, 0.52)];
            painter.add(egui::Shape::closed_line(pts, st));
        }
        Icon::Files => {
            let r = Rect::from_min_max(p(-0.52, -0.68), p(0.52, 0.68));
            painter.rect_stroke(r, 1.5, st, egui::StrokeKind::Middle);
            painter.line_segment([p(-0.26, -0.22), p(0.26, -0.22)], thin);
            painter.line_segment([p(-0.26, 0.12), p(0.26, 0.12)], thin);
            painter.line_segment([p(-0.26, 0.42), p(0.08, 0.42)], thin);
        }
        Icon::Search => {
            painter.circle_stroke(p(-0.14, -0.14), s * 0.46, st);
            painter.line_segment([p(0.20, 0.20), p(0.66, 0.66)], st);
        }
        Icon::GitBranch => {
            painter.circle_stroke(p(-0.36, -0.46), s * 0.18, st);
            painter.circle_stroke(p(-0.36, 0.46), s * 0.18, st);
            painter.circle_stroke(p(0.38, -0.22), s * 0.18, st);
            painter.line_segment([p(-0.36, -0.28), p(-0.36, 0.28)], st);
            painter.line_segment([p(-0.36, 0.12), p(0.38, -0.04)], thin);
        }
        Icon::Robot => {
            let r = Rect::from_min_max(p(-0.62, -0.34), p(0.62, 0.58));
            painter.rect_stroke(r, 2.5, st, egui::StrokeKind::Middle);
            painter.line_segment([p(0.0, -0.68), p(0.0, -0.34)], st);
            painter.circle_filled(p(-0.24, 0.08), s * 0.11, color);
            painter.circle_filled(p(0.24, 0.08), s * 0.11, color);
            painter.line_segment([p(-0.24, 0.36), p(0.24, 0.36)], thin);
        }
        Icon::Sparkles => {
            let star = |center: Pos2, rad: f32| {
                let pts = vec![
                    pos2(center.x, center.y - rad),
                    pos2(center.x + rad * 0.26, center.y - rad * 0.26),
                    pos2(center.x + rad, center.y),
                    pos2(center.x + rad * 0.26, center.y + rad * 0.26),
                    pos2(center.x, center.y + rad),
                    pos2(center.x - rad * 0.26, center.y + rad * 0.26),
                    pos2(center.x - rad, center.y),
                    pos2(center.x - rad * 0.26, center.y - rad * 0.26),
                ];
                painter.add(egui::Shape::closed_line(pts, st));
            };
            star(p(-0.10, 0.06), s * 0.62);
            painter.line_segment([p(0.46, -0.64), p(0.46, -0.28)], thin);
            painter.line_segment([p(0.28, -0.46), p(0.64, -0.46)], thin);
        }
        Icon::Check => {
            painter.line_segment([p(-0.48, 0.02), p(-0.14, 0.38)], st);
            painter.line_segment([p(-0.14, 0.38), p(0.52, -0.36)], st);
        }
        Icon::Loader => {
            let segs = 10;
            for i in 0..segs {
                let a0 = (i as f32 / segs as f32) * TAU * 0.72;
                let a1 = ((i + 1) as f32 / segs as f32) * TAU * 0.72;
                let r = s * 0.56;
                painter.line_segment(
                    [
                        pos2(c.x + a0.cos() * r, c.y + a0.sin() * r),
                        pos2(c.x + a1.cos() * r, c.y + a1.sin() * r),
                    ],
                    st,
                );
            }
        }
        Icon::Pause => {
            painter.line_segment([p(-0.24, -0.42), p(-0.24, 0.42)], st);
            painter.line_segment([p(0.24, -0.42), p(0.24, 0.42)], st);
        }
        Icon::ShieldLock => {
            let pts = vec![
                p(0.0, -0.72),
                p(0.58, -0.48),
                p(0.50, 0.16),
                p(0.0, 0.70),
                p(-0.50, 0.16),
                p(-0.58, -0.48),
            ];
            painter.add(egui::Shape::closed_line(pts, st));
            painter.circle_stroke(p(0.0, -0.02), s * 0.16, thin);
            painter.line_segment([p(0.0, 0.14), p(0.0, 0.34)], thin);
        }
        Icon::ArrowUp => {
            painter.line_segment([p(0.0, 0.52), p(0.0, -0.48)], st);
            painter.line_segment([p(-0.40, -0.10), p(0.0, -0.50)], st);
            painter.line_segment([p(0.40, -0.10), p(0.0, -0.50)], st);
        }
        Icon::Cpu => {
            let r = Rect::from_center_size(c, vec2(s * 0.96, s * 0.96));
            painter.rect_stroke(r, 1.5, st, egui::StrokeKind::Middle);
            let inner = Rect::from_center_size(c, vec2(s * 0.42, s * 0.42));
            painter.rect_stroke(inner, 0.5, thin, egui::StrokeKind::Middle);
            for off in [-0.26_f32, 0.26] {
                painter.line_segment([p(off, -0.72), p(off, -0.48)], thin);
                painter.line_segment([p(off, 0.48), p(off, 0.72)], thin);
                painter.line_segment([p(-0.72, off), p(-0.48, off)], thin);
                painter.line_segment([p(0.48, off), p(0.72, off)], thin);
            }
        }
        Icon::ChevronDown => {
            painter.line_segment([p(-0.40, -0.18), p(0.0, 0.24)], st);
            painter.line_segment([p(0.0, 0.24), p(0.40, -0.18)], st);
        }
        Icon::ChevronRight => {
            painter.line_segment([p(-0.18, -0.40), p(0.24, 0.0)], st);
            painter.line_segment([p(0.24, 0.0), p(-0.18, 0.40)], st);
        }
        Icon::FileCode => {
            let r = Rect::from_min_max(p(-0.52, -0.68), p(0.52, 0.68));
            painter.rect_stroke(r, 1.5, thin, egui::StrokeKind::Middle);
            painter.line_segment([p(-0.14, -0.14), p(-0.30, 0.04)], thin);
            painter.line_segment([p(-0.30, 0.04), p(-0.14, 0.22)], thin);
            painter.line_segment([p(0.14, -0.14), p(0.30, 0.04)], thin);
            painter.line_segment([p(0.30, 0.04), p(0.14, 0.22)], thin);
        }
        Icon::FileSettings => {
            let r = Rect::from_min_max(p(-0.52, -0.68), p(0.52, 0.68));
            painter.rect_stroke(r, 1.5, thin, egui::StrokeKind::Middle);
            painter.circle_stroke(p(0.0, 0.08), s * 0.20, thin);
        }
        Icon::FileText => {
            let r = Rect::from_min_max(p(-0.52, -0.68), p(0.52, 0.68));
            painter.rect_stroke(r, 1.5, thin, egui::StrokeKind::Middle);
            painter.line_segment([p(-0.26, -0.16), p(0.26, -0.16)], thin);
            painter.line_segment([p(-0.26, 0.20), p(0.26, 0.20)], thin);
        }
        Icon::Folder => {
            let pts = vec![
                p(-0.68, -0.44),
                p(-0.16, -0.44),
                p(-0.02, -0.24),
                p(0.68, -0.24),
                p(0.68, 0.50),
                p(-0.68, 0.50),
            ];
            painter.add(egui::Shape::closed_line(pts, thin));
        }
        Icon::AlertTriangle => {
            let pts = vec![p(0.0, -0.62), p(0.62, 0.52), p(-0.62, 0.52)];
            painter.add(egui::Shape::closed_line(pts, st));
            painter.line_segment([p(0.0, -0.20), p(0.0, 0.16)], st);
            painter.circle_filled(p(0.0, 0.34), s * 0.08, color);
        }
        Icon::GitFork => {
            painter.circle_stroke(p(-0.34, -0.46), s * 0.16, st);
            painter.circle_stroke(p(0.34, -0.46), s * 0.16, st);
            painter.circle_stroke(p(0.0, 0.48), s * 0.16, st);
            painter.line_segment([p(-0.34, -0.30), p(0.0, 0.10)], thin);
            painter.line_segment([p(0.34, -0.30), p(0.0, 0.10)], thin);
            painter.line_segment([p(0.0, 0.10), p(0.0, 0.32)], st);
        }
        Icon::GitCommit => {
            painter.line_segment([p(-0.68, 0.0), p(-0.22, 0.0)], st);
            painter.circle_stroke(c, s * 0.24, st);
            painter.line_segment([p(0.22, 0.0), p(0.68, 0.0)], st);
        }
        Icon::CircleDot => {
            painter.circle_stroke(c, s * 0.56, st);
            painter.circle_filled(c, s * 0.18, color);
        }
        Icon::History => {
            painter.circle_stroke(c, s * 0.56, st);
            painter.line_segment([p(0.0, -0.32), p(0.0, 0.04)], st);
            painter.line_segment([p(0.0, 0.04), p(0.28, 0.20)], st);
        }
        Icon::ArrowsMinimize => {
            // Top-right arrow pointing toward center
            painter.line_segment([p(0.62, -0.62), p(0.16, -0.16)], st);
            painter.line_segment([p(0.16, -0.52), p(0.16, -0.16)], st);
            painter.line_segment([p(0.52, -0.16), p(0.16, -0.16)], st);
            // Bottom-left arrow pointing toward center
            painter.line_segment([p(-0.62, 0.62), p(-0.16, 0.16)], st);
            painter.line_segment([p(-0.16, 0.52), p(-0.16, 0.16)], st);
            painter.line_segment([p(-0.52, 0.16), p(-0.16, 0.16)], st);
        }
        Icon::Plus => {
            painter.line_segment([p(-0.52, 0.0), p(0.52, 0.0)], st);
            painter.line_segment([p(0.0, -0.52), p(0.0, 0.52)], st);
        }
        Icon::Trash => {
            painter.line_segment([p(-0.58, -0.34), p(0.58, -0.34)], st);
            painter.line_segment([p(-0.22, -0.56), p(0.22, -0.56)], thin);
            let r = Rect::from_min_max(p(-0.42, -0.34), p(0.42, 0.60));
            painter.rect_stroke(r, 1.5, thin, egui::StrokeKind::Middle);
            painter.line_segment([p(-0.14, -0.10), p(-0.14, 0.36)], thin);
            painter.line_segment([p(0.14, -0.10), p(0.14, 0.36)], thin);
        }
        Icon::Columns => {
            let r = Rect::from_center_size(c, vec2(s * 1.45, s * 1.25));
            painter.rect_stroke(r, 2.0, st, egui::StrokeKind::Middle);
            painter.line_segment([pos2(c.x, r.top()), pos2(c.x, r.bottom())], st);
        }
        Icon::Bell => {
            let pts = vec![
                p(-0.50, 0.34),
                p(-0.40, -0.18),
                p(-0.20, -0.52),
                p(0.20, -0.52),
                p(0.40, -0.18),
                p(0.50, 0.34),
            ];
            painter.add(egui::Shape::closed_line(pts, st));
            painter.line_segment([p(-0.14, 0.52), p(0.14, 0.52)], st);
        }
        Icon::BugPlay => {
            let r = Rect::from_center_size(p(0.0, 0.12), vec2(s * 0.86, s * 0.96));
            painter.rect_stroke(r, 3.5, st, egui::StrokeKind::Middle);
            painter.line_segment([p(-0.62, 0.08), p(-0.42, 0.08)], thin);
            painter.line_segment([p(0.42, 0.08), p(0.62, 0.08)], thin);
            painter.line_segment([p(-0.52, -0.34), p(-0.28, -0.22)], thin);
            painter.line_segment([p(0.52, -0.34), p(0.28, -0.22)], thin);
        }
        Icon::Blocks => {
            let b1 = Rect::from_min_max(p(-0.62, -0.62), p(-0.08, -0.08));
            let b2 = Rect::from_min_max(p(0.08, -0.62), p(0.62, -0.08));
            let b3 = Rect::from_min_max(p(-0.62, 0.08), p(-0.08, 0.62));
            let b4 = Rect::from_min_max(p(0.08, 0.08), p(0.62, 0.62));
            painter.rect_stroke(b1, 1.5, thin, egui::StrokeKind::Middle);
            painter.rect_stroke(b2, 1.5, thin, egui::StrokeKind::Middle);
            painter.rect_stroke(b3, 1.5, thin, egui::StrokeKind::Middle);
            painter.rect_stroke(b4, 1.5, thin, egui::StrokeKind::Middle);
        }
        Icon::SidebarLeft => {
            let r = Rect::from_center_size(c, vec2(s * 1.45, s * 1.25));
            painter.rect_stroke(r, 2.0, st, egui::StrokeKind::Middle);
            let x = r.left() + r.width() * 0.35;
            painter.line_segment([pos2(x, r.top()), pos2(x, r.bottom())], st);
        }
        Icon::PanelBottom => {
            let r = Rect::from_center_size(c, vec2(s * 1.45, s * 1.25));
            painter.rect_stroke(r, 2.0, st, egui::StrokeKind::Middle);
            let y = r.bottom() - r.height() * 0.35;
            painter.line_segment([pos2(r.left(), y), pos2(r.right(), y)], st);
        }
        Icon::FolderPlus => {
            let pts = vec![
                p(-0.68, -0.44),
                p(-0.16, -0.44),
                p(-0.02, -0.24),
                p(0.68, -0.24),
                p(0.68, 0.50),
                p(-0.68, 0.50),
            ];
            painter.add(egui::Shape::closed_line(pts, thin));
            painter.line_segment([p(0.0, -0.02), p(0.0, 0.30)], thin);
            painter.line_segment([p(-0.16, 0.14), p(0.16, 0.14)], thin);
        }
        Icon::Palette => {
            // Clean artist palette ring with thumb hole at bottom-right.
            let segs = 14usize;
            let mut pts = Vec::with_capacity(segs);
            for i in 0..segs {
                let a = (i as f32 / segs as f32) * TAU;
                // Indent bottom-right lobe for classic palette silhouette
                let r = if (0.3..1.4).contains(&a) {
                    s * 0.48
                } else {
                    s * 0.72
                };
                pts.push(pos2(c.x + a.cos() * r, c.y + a.sin() * r));
            }
            painter.add(egui::Shape::closed_line(pts, st));
            painter.circle_filled(p(-0.28, -0.22), s * 0.11, color);
            painter.circle_filled(p(0.10, -0.34), s * 0.11, color);
            painter.circle_filled(p(0.32, 0.02), s * 0.11, color);
            painter.circle_stroke(p(-0.18, 0.24), s * 0.13, thin);
        }
        Icon::Image => {
            let r = Rect::from_min_max(p(-0.68, -0.52), p(0.68, 0.52));
            painter.rect_stroke(r, 2.0, st, egui::StrokeKind::Middle);
            painter.circle_stroke(p(-0.30, -0.18), s * 0.13, thin);
            let pts = vec![
                p(-0.64, 0.44),
                p(-0.18, 0.02),
                p(0.10, 0.28),
                p(0.36, -0.02),
                p(0.64, 0.44),
            ];
            painter.add(egui::Shape::line(pts, thin));
        }
        Icon::Video => {
            let body = Rect::from_min_max(p(-0.68, -0.44), p(0.28, 0.44));
            painter.rect_stroke(body, 2.0, st, egui::StrokeKind::Middle);
            let lens = vec![p(0.28, -0.16), p(0.68, -0.38), p(0.68, 0.38), p(0.28, 0.16)];
            painter.add(egui::Shape::closed_line(lens, st));
        }
        Icon::Cube => {
            // Isometric 3D wireframe cube
            let top = p(0.0, -0.68);
            let rt = p(0.60, -0.34);
            let rb = p(0.60, 0.34);
            let bot = p(0.0, 0.68);
            let lb = p(-0.60, 0.34);
            let lt = p(-0.60, -0.34);
            painter.add(egui::Shape::closed_line(vec![top, rt, rb, bot, lb, lt], st));
            painter.line_segment([lt, c], thin);
            painter.line_segment([rt, c], thin);
            painter.line_segment([c, bot], thin);
        }
        Icon::MessageSquare => {
            let pts = vec![
                p(-0.64, -0.50),
                p(0.64, -0.50),
                p(0.64, 0.30),
                p(-0.10, 0.30),
                p(-0.44, 0.62),
                p(-0.44, 0.30),
                p(-0.64, 0.30),
            ];
            painter.add(egui::Shape::closed_line(pts, st));
        }
        Icon::Globe => {
            painter.circle_stroke(c, s * 0.62, st);
            painter.line_segment([p(-0.62, 0.0), p(0.62, 0.0)], thin);
            painter.line_segment([p(0.0, -0.62), p(0.0, 0.62)], thin);
            let rx = s * 0.32;
            let ry = s * 0.60;
            let mut left_arc = Vec::with_capacity(11);
            let mut right_arc = Vec::with_capacity(11);
            for i in 0..=10 {
                let t = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * (i as f32 / 10.0);
                left_arc.push(pos2(c.x - t.cos() * rx, c.y + t.sin() * ry));
                right_arc.push(pos2(c.x + t.cos() * rx, c.y + t.sin() * ry));
            }
            painter.add(egui::Shape::line(left_arc, thin));
            painter.add(egui::Shape::line(right_arc, thin));
        }
        Icon::Stop => {
            let r = Rect::from_center_size(c, vec2(s * 0.88, s * 0.88));
            painter.rect_filled(r, 1.5, color);
        }
        Icon::ArrowLeft => {
            painter.line_segment([p(0.54, 0.0), p(-0.50, 0.0)], st);
            painter.line_segment([p(-0.12, -0.40), p(-0.52, 0.0)], st);
            painter.line_segment([p(-0.12, 0.40), p(-0.52, 0.0)], st);
        }
        Icon::Download => {
            painter.line_segment([p(0.0, -0.58), p(0.0, 0.24)], st);
            painter.line_segment([p(-0.32, -0.06), p(0.0, 0.26)], st);
            painter.line_segment([p(0.32, -0.06), p(0.0, 0.26)], st);
            painter.line_segment([p(-0.56, 0.54), p(0.56, 0.54)], st);
        }
        Icon::ExternalLink => {
            let pts = vec![p(0.10, -0.52), p(-0.56, -0.52), p(-0.56, 0.56), p(0.52, 0.56), p(0.52, -0.10)];
            painter.add(egui::Shape::line(pts, thin));
            painter.line_segment([p(0.06, -0.06), p(0.58, -0.58)], st);
            painter.line_segment([p(0.20, -0.58), p(0.58, -0.58)], st);
            painter.line_segment([p(0.58, -0.58), p(0.58, -0.20)], st);
        }
        Icon::Sliders => {
            for (y, kx) in [(-0.40_f32, -0.18_f32), (0.0, 0.24), (0.40, -0.06)] {
                painter.line_segment([p(-0.62, y), p(0.62, y)], thin);
                painter.circle_filled(p(kx, y), s * 0.14, color);
            }
        }
        Icon::Sun => {
            painter.circle_stroke(c, s * 0.34, st);
            for k in 0..8 {
                let a = (k as f32 / 8.0) * TAU;
                let (ca, sa) = (a.cos(), a.sin());
                painter.line_segment([p(ca * 0.56, sa * 0.56), p(ca * 0.80, sa * 0.80)], thin);
            }
        }
        Icon::Moon => {
            let n = 18;
            let pts: Vec<Pos2> = (0..=n)
                .map(|i| {
                    let a = 0.55 + (i as f32 / n as f32) * (TAU - 1.5);
                    p(a.cos() * 0.66, a.sin() * 0.66)
                })
                .collect();
            painter.add(egui::Shape::line(pts, st));
            let inner: Vec<Pos2> = (0..=10)
                .map(|i| {
                    let a = 1.9 + (i as f32 / 10.0) * 3.1;
                    p(0.26 + a.cos() * 0.52, -0.18 + a.sin() * 0.52)
                })
                .collect();
            painter.add(egui::Shape::line(inner, st));
        }
        Icon::Mic => {
            let capsule = Rect::from_center_size(p(0.0, -0.16), vec2(s * 0.52, s * 0.90));
            painter.rect_stroke(capsule, egui::CornerRadius::same(99), st, egui::StrokeKind::Middle);
            let arc: Vec<Pos2> = (0..=12)
                .map(|i| {
                    let a = std::f32::consts::PI * (i as f32 / 12.0);
                    p(a.cos() * 0.50, -0.05 + a.sin() * 0.44)
                })
                .collect();
            painter.add(egui::Shape::line(arc, thin));
            painter.line_segment([p(0.0, 0.39), p(0.0, 0.72)], st);
            painter.line_segment([p(-0.28, 0.72), p(0.28, 0.72)], st);
        }
        Icon::Keyboard => {
            let body = Rect::from_center_size(c, vec2(s * 1.56, s * 1.04));
            painter.rect_stroke(body, egui::CornerRadius::same(2), st, egui::StrokeKind::Middle);
            for (y, xs) in [(-0.18_f32, [-0.46_f32, -0.16, 0.16, 0.46]), (0.04, [-0.46, -0.16, 0.16, 0.46])] {
                for x in xs {
                    painter.circle_filled(p(x, y), s * 0.06, color);
                }
            }
            painter.line_segment([p(-0.34, 0.28), p(0.34, 0.28)], thin);
        }
        Icon::Activity => {
            let pts = vec![
                p(-0.78, 0.06),
                p(-0.42, 0.06),
                p(-0.20, -0.58),
                p(0.14, 0.60),
                p(0.40, -0.18),
                p(0.56, 0.06),
                p(0.78, 0.06),
            ];
            painter.add(egui::Shape::line(pts, st));
        }
    }
}

pub fn draw_icon(ui: &mut Ui, icon: Icon, size: f32, color: Color32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(size, size), Sense::hover());
    paint_icon(ui.painter(), rect, icon, color);
    resp
}

/// Paints Figma Make's signature two-tone folded ribbon "W" WinInfer logo mark.
pub fn paint_wininfer_logo(painter: &egui::Painter, rect: Rect, front: Color32, back: Color32) {
    let px = |nx: f32, ny: f32| {
        pos2(rect.left() + nx * rect.width(), rect.top() + ny * rect.height())
    };
    let quad = |a: (f32, f32), b: (f32, f32), c: (f32, f32), d: (f32, f32), col: Color32| {
        painter.add(egui::Shape::convex_polygon(
            vec![px(a.0, a.1), px(b.0, b.1), px(c.0, c.1), px(d.0, d.1)],
            col,
            Stroke::NONE,
        ));
    };
    // Back diagonal strokes (slightly deeper violet `#8061fb`)
    quad((0.22, 0.94), (0.37, 0.94), (0.62, 0.06), (0.47, 0.06), back);
    quad((0.63, 0.94), (0.78, 0.94), (0.98, 0.06), (0.83, 0.06), back);
    // Front diagonal strokes (brighter lavender `#a78bff`)
    quad((0.02, 0.06), (0.18, 0.06), (0.37, 0.94), (0.22, 0.94), front);
    quad((0.44, 0.06), (0.59, 0.06), (0.78, 0.94), (0.63, 0.94), front);
}

#[allow(clippy::too_many_arguments)]
pub fn icon_button(
    ui: &mut Ui,
    icon: Icon,
    box_size: f32,
    icon_size: f32,
    bg: Color32,
    hover_bg: Color32,
    border: Stroke,
    fg: Color32,
    corner: f32,
) -> Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(box_size, box_size), Sense::click());
    let fill = if resp.hovered() { hover_bg } else { bg };
    ui.painter()
        .rect_filled(rect, egui::CornerRadius::same(corner as u8), fill);
    if border.width > 0.0 {
        ui.painter().rect_stroke(
            rect,
            egui::CornerRadius::same(corner as u8),
            border,
            egui::StrokeKind::Inside,
        );
    }
    let icon_rect = Rect::from_center_size(rect.center(), vec2(icon_size, icon_size));
    paint_icon(ui.painter(), icon_rect, icon, fg);
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

/// Generates the 64x64 RGBA window/taskbar icon matching the active theme colors.
pub fn app_icon_data() -> egui::IconData {
    app_icon_data_themed(
        Color32::from_rgb(0x34, 0xD3, 0x99),
        Color32::from_rgb(0x04, 0x78, 0x57),
        false,
    )
}

/// Generates a 64x64 RGBA rounded-badge taskbar/title-bar icon tinted with the given logo colors.
pub fn app_icon_data_themed(front: Color32, back: Color32, light_bg: bool) -> egui::IconData {
    const N: usize = 64;
    let mut rgba = vec![0u8; N * N * 4];

    let in_quad = |px: f32, py: f32, a: (f32, f32), b: (f32, f32), c: (f32, f32), d: (f32, f32)| -> bool {
        let cross = |u: (f32, f32), v: (f32, f32)| -> f32 {
            (v.0 - u.0) * (py - u.1) - (v.1 - u.1) * (px - u.0)
        };
        let c1 = cross(a, b);
        let c2 = cross(b, c);
        let c3 = cross(c, d);
        let c4 = cross(d, a);
        (c1 >= 0.0 && c2 >= 0.0 && c3 >= 0.0 && c4 >= 0.0)
            || (c1 <= 0.0 && c2 <= 0.0 && c3 <= 0.0 && c4 <= 0.0)
    };
    let in_rounded_rect = |px: f32, py: f32, r: f32| -> bool {
        let dx = (px - 0.5).abs() - (0.48 - r);
        let dy = (py - 0.5).abs() - (0.48 - r);
        let ox = dx.max(0.0);
        let oy = dy.max(0.0);
        ox * ox + oy * oy <= r * r
    };

    let fc = [front.r() as f32, front.g() as f32, front.b() as f32];
    let bc = [back.r() as f32, back.g() as f32, back.b() as f32];

    for y in 0..N {
        for x in 0..N {
            let mut acc = [0.0f32; 4];
            // 4x4 supersampling for crisp anti-aliased edges on Windows taskbar.
            for sy in 0..4 {
                for sx in 0..4 {
                    let px = (x as f32 + (sx as f32 + 0.5) * 0.25) / N as f32;
                    let py = (y as f32 + (sy as f32 + 0.5) * 0.25) / N as f32;
                    if !in_rounded_rect(px, py, 0.22) {
                        continue;
                    }
                    // Map logo into centered inner box [0.16..0.84, 0.20..0.80]
                    let lx = (px - 0.14) / 0.72;
                    let ly = (py - 0.20) / 0.60;
                    let col: [f32; 3] = if in_quad(lx, ly, (0.02, 0.06), (0.18, 0.06), (0.37, 0.94), (0.22, 0.94))
                        || in_quad(lx, ly, (0.44, 0.06), (0.59, 0.06), (0.78, 0.94), (0.63, 0.94))
                    {
                        fc
                    } else if in_quad(lx, ly, (0.22, 0.94), (0.37, 0.94), (0.62, 0.06), (0.47, 0.06))
                        || in_quad(lx, ly, (0.63, 0.94), (0.78, 0.94), (0.98, 0.06), (0.83, 0.06))
                    {
                        bc
                    } else {
                        let t = py.clamp(0.0, 1.0);
                        if light_bg {
                            [244.0 + 11.0 * (1.0 - t), 246.0 + 9.0 * (1.0 - t), 248.0 + 7.0 * (1.0 - t)]
                        } else {
                            [20.0 + 12.0 * (1.0 - t), 24.0 + 12.0 * (1.0 - t), 31.0 + 12.0 * (1.0 - t)]
                        }
                    };
                    acc[0] += col[0];
                    acc[1] += col[1];
                    acc[2] += col[2];
                    acc[3] += 255.0;
                }
            }
            let idx = (y * N + x) * 4;
            let samples = 16.0f32;
            let a = (acc[3] / samples).round().clamp(0.0, 255.0);
            if a > 0.0 {
                let w = acc[3] / 255.0;
                rgba[idx] = (acc[0] / w).round().clamp(0.0, 255.0) as u8;
                rgba[idx + 1] = (acc[1] / w).round().clamp(0.0, 255.0) as u8;
                rgba[idx + 2] = (acc[2] / w).round().clamp(0.0, 255.0) as u8;
                rgba[idx + 3] = a as u8;
            }
        }
    }

    egui::IconData {
        rgba,
        width: N as u32,
        height: N as u32,
    }
}
