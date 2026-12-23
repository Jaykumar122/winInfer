//! Lightweight VS Code-style Extensions Marketplace, local manifest loader, and manager.
//! Zero extra crates, zero hardcoded colors outside `theme::`, persists state under `D:\WinInfer\editor\.extensions.state`.

use crate::icons::{draw_icon, paint_icon, Icon};
use crate::theme::{self, ThemePreset};
use crate::vsx;
use eframe::egui::{
    self, Align, CornerRadius, CursorIcon, Layout, Margin, Rect, RichText, ScrollArea, Sense,
    Stroke, TextEdit, Ui,
};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtCategory {
    Languages,
    AiAgents,
    Themes,
    Tools,
    Git,
}

impl ExtCategory {
    pub fn label(self) -> &'static str {
        match self {
            Self::Languages => "Languages",
            Self::AiAgents => "AI & Agents",
            Self::Themes => "Themes",
            Self::Tools => "Tools",
            Self::Git => "Git",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtFilter {
    All,
    Installed,
    Marketplace,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtDetailTab {
    Details,
    Features,
    Changelog,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtAction {
    None,
    OpenDevTools,
    ApplyTheme(ThemePreset),
    ToggleMinimap(bool),
    ToggleWrap(bool),
    TogglePomodoro(bool),
    OpenSearch,
    OpenGit,
    OpenAgentFocus,
    /// Apply a VS Code color theme contributed by an installed extension (`ext_id|label`).
    ApplyVsxTheme(String),
}

#[derive(Debug, Clone)]
pub struct Extension {
    pub id: String,
    pub name: String,
    pub publisher: String,
    pub version: String,
    pub category: ExtCategory,
    pub description: String,
    pub long_desc: String,
    pub downloads: String,
    pub rating: String,
    pub builtin: bool,
    pub icon: Icon,
    pub features: Vec<String>,
    pub changelog: String,
    pub custom_command: Option<String>,
    pub download_url: Option<String>,
    pub icon_url: Option<String>,
    pub icon_path: Option<PathBuf>,
    pub vsx_dir: Option<PathBuf>,
    pub verified: bool,
    pub needs_js_host: bool,
    pub contributed_themes: Vec<String>,
    pub contributed_languages: Vec<String>,
    pub contributed_snippets: usize,
    pub contributed_commands: Vec<String>,
}

impl Extension {
    pub fn matches(&self, query: &str) -> bool {
        if query.trim().is_empty() {
            return true;
        }
        let q = query.trim().to_ascii_lowercase();
        self.name.to_ascii_lowercase().contains(&q)
            || self.id.to_ascii_lowercase().contains(&q)
            || self.publisher.to_ascii_lowercase().contains(&q)
            || self.description.to_ascii_lowercase().contains(&q)
            || self.category.label().to_ascii_lowercase().contains(&q)
    }
}

enum ExtBgMsg {
    SearchDone(Result<Vec<Extension>, String>),
    InstallDone(Result<Box<Extension>, String>),
    IconLoaded(String, egui::ColorImage),
}

pub const VSX_CATEGORIES: &[(&str, &str)] = &[
    ("All", "All"),
    ("Languages", "Programming Languages"),
    ("Themes", "Themes"),
    ("Formatters", "Formatters"),
    ("Linters", "Linters"),
    ("Snippets", "Snippets"),
    ("Debuggers", "Debuggers"),
    ("AI", "Machine Learning"),
    ("Git", "SCM Providers"),
];

pub struct ExtensionsState {
    pub catalog: Vec<Extension>,
    pub online_results: Vec<Extension>,
    pub installed: HashSet<String>,
    pub disabled: HashSet<String>,
    pub query: String,
    pub filter: ExtFilter,
    pub market_category: String,
    pub market_status: String,
    pub market_busy: bool,
    pub show_vsix_input: bool,
    pub vsix_path_input: String,
    pub selected_id: Option<String>,
    pub detail_tab: ExtDetailTab,
    pub show_installed_sec: bool,
    pub show_recommended_sec: bool,
    pub show_online_sec: bool,
    pub state_path: PathBuf,
    pub local_dir: PathBuf,
    pending_icons: Vec<(String, egui::ColorImage)>,
    icon_textures: HashMap<String, egui::TextureHandle>,
    icon_requested: HashSet<String>,
    tx: Sender<ExtBgMsg>,
    rx: Receiver<ExtBgMsg>,
}

impl ExtensionsState {
    pub fn new(workspace_root: &Path) -> Self {
        let (tx, rx) = mpsc::channel();
        let mut catalog = builtin_catalog();
        // Extensions are user-level (shared by every workspace and window), like VS Code/Kiro.
        let _ = workspace_root;
        let state_dir = crate::settings::ide_home();
        let state_path = state_dir.join(".extensions.state");
        let local_dir = state_dir.join("extensions");

        // Load user-created local extensions and previously installed `.vsix` packages.
        load_local_manifests(&local_dir, &mut catalog);
        vsx::load_installed_vsx(&local_dir, &mut catalog);

        let mut installed: HashSet<String> = catalog
            .iter()
            .filter(|e| e.builtin)
            .map(|e| e.id.clone())
            .collect();
        let mut disabled = HashSet::new();

        // Always pre-install core productivity helpers on first run (matches VS Code feel).
        installed.insert("wininfer.code-minimap".to_string());
        installed.insert("wininfer.pomodoro-focus".to_string());

        if let Ok(raw) = fs::read_to_string(&state_path) {
            let (loaded_inst, loaded_dis) = parse_state(&raw);
            if !loaded_inst.is_empty() {
                installed = loaded_inst;
                for e in &catalog {
                    if e.builtin {
                        installed.insert(e.id.clone());
                    }
                }
            }
            disabled = loaded_dis;
        }

        Self {
            catalog,
            online_results: Vec::new(),
            installed,
            disabled,
            query: String::new(),
            filter: ExtFilter::All,
            market_category: "All".to_string(),
            market_status: String::new(),
            market_busy: false,
            show_vsix_input: false,
            vsix_path_input: String::new(),
            selected_id: None,
            detail_tab: ExtDetailTab::Details,
            show_installed_sec: true,
            show_recommended_sec: true,
            show_online_sec: true,
            state_path,
            local_dir,
            pending_icons: Vec::new(),
            icon_textures: HashMap::new(),
            icon_requested: HashSet::new(),
            tx,
            rx,
        }
    }

    pub fn poll(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                ExtBgMsg::SearchDone(Ok(list)) => {
                    self.market_busy = false;
                    self.market_status = format!("{} Open VSX result(s)", list.len());
                    self.online_results = list;
                    self.show_online_sec = true;
                }
                ExtBgMsg::SearchDone(Err(e)) => {
                    self.market_busy = false;
                    self.market_status = e;
                }
                ExtBgMsg::InstallDone(Ok(ext_box)) => {
                    let ext = *ext_box;
                    self.market_busy = false;
                    let id = ext.id.clone();
                    let name = ext.name.clone();
                    if let Some(pos) = self.catalog.iter().position(|x| x.id == id) {
                        self.catalog[pos] = ext;
                    } else {
                        self.catalog.push(ext);
                    }
                    self.installed.insert(id.clone());
                    self.disabled.remove(&id);
                    self.selected_id = Some(id);
                    self.save();
                    self.market_status = format!("Installed {name} (.vsix)");
                }
                ExtBgMsg::InstallDone(Err(e)) => {
                    self.market_busy = false;
                    self.market_status = format!("Install error: {e}");
                }
                ExtBgMsg::IconLoaded(id, img) => {
                    self.pending_icons.push((id, img));
                }
            }
        }
    }

    /// Uploads any decoded extension logo images to GPU textures and queues background fetches.
    pub fn ensure_icon_texture(&mut self, ctx: &egui::Context, ext: &Extension) {
        if !self.pending_icons.is_empty() {
            for (id, img) in self.pending_icons.drain(..) {
                let tex = ctx.load_texture(
                    format!("ext_icon_{id}"),
                    img,
                    egui::TextureOptions::LINEAR,
                );
                self.icon_textures.insert(id, tex);
            }
            ctx.request_repaint();
        }
        if self.icon_textures.contains_key(&ext.id) {
            return;
        }
        if self.icon_requested.contains(&ext.id) {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
            return;
        }
        if let Some(ref p) = ext.icon_path {
            self.icon_requested.insert(ext.id.clone());
            let id = ext.id.clone();
            let path = p.clone();
            let tx = self.tx.clone();
            let ctx_c = ctx.clone();
            thread::spawn(move || {
                if let Some(img) = vsx::decode_icon_file(&path) {
                    let _ = tx.send(ExtBgMsg::IconLoaded(id, img));
                    ctx_c.request_repaint();
                }
            });
        } else if let Some(ref url) = ext.icon_url {
            self.icon_requested.insert(ext.id.clone());
            let id = ext.id.clone();
            let url = url.clone();
            let local_dir = self.local_dir.clone();
            let tx = self.tx.clone();
            let ctx_c = ctx.clone();
            thread::spawn(move || {
                if let Some(img) = vsx::fetch_and_decode_icon(&id, &url, &local_dir) {
                    let _ = tx.send(ExtBgMsg::IconLoaded(id, img));
                    ctx_c.request_repaint();
                }
            });
        }
    }

    pub fn icon_texture(&self, id: &str) -> Option<&egui::TextureHandle> {
        self.icon_textures.get(id)
    }

    pub fn search_marketplace(&mut self) {
        if self.market_busy {
            return;
        }
        let q = self.query.trim().to_string();
        let cat = self.market_category.clone();
        let tx = self.tx.clone();
        self.market_busy = true;
        self.market_status = if q.is_empty() {
            format!("Browsing Open VSX ({cat})...")
        } else {
            format!("Searching Open VSX for \"{q}\"...")
        };
        thread::spawn(move || {
            let cat_opt = if cat == "All" { None } else { Some(cat.as_str()) };
            let res = vsx::search_open_vsx(&q, cat_opt, 25);
            let _ = tx.send(ExtBgMsg::SearchDone(res));
        });
    }

    pub fn install_online(&mut self, ext: &Extension) {
        let Some(url) = ext.download_url.clone() else {
            self.market_status = format!("No .vsix download URL for {}", ext.id);
            return;
        };
        let id = ext.id.clone();
        let local_dir = self.local_dir.clone();
        let tx = self.tx.clone();
        self.market_busy = true;
        self.market_status = format!("Downloading {} v{}...", ext.name, ext.version);
        thread::spawn(move || {
            let res = vsx::download_and_install_vsix(&id, &url, &local_dir).map(Box::new);
            let _ = tx.send(ExtBgMsg::InstallDone(res));
        });
    }

    pub fn install_from_vsix_path(&mut self, raw_path: &str) {
        let trimmed = raw_path.trim().trim_matches('"');
        if trimmed.is_empty() {
            self.market_status = "Enter a path to a .vsix file".to_string();
            return;
        }
        let path = PathBuf::from(trimmed);
        let vsx_root = self.local_dir.join("vsx");
        let tx = self.tx.clone();
        self.market_busy = true;
        self.market_status = format!("Installing {}...", path.display());
        thread::spawn(move || {
            let res = vsx::install_local_vsix(&path, &vsx_root, None).map(Box::new);
            let _ = tx.send(ExtBgMsg::InstallDone(res));
        });
    }

    pub fn find_any(&self, id: &str) -> Option<&Extension> {
        self.catalog
            .iter()
            .find(|e| e.id == id)
            .or_else(|| self.online_results.iter().find(|e| e.id == id))
    }

    pub fn is_installed(&self, id: &str) -> bool {
        self.installed.contains(id)
    }

    pub fn is_enabled(&self, id: &str) -> bool {
        self.installed.contains(id) && !self.disabled.contains(id)
    }

    pub fn install(&mut self, id: &str) {
        self.installed.insert(id.to_string());
        self.disabled.remove(id);
        self.save();
    }

    pub fn uninstall(&mut self, id: &str) {
        let mut remove_dir: Option<PathBuf> = None;
        if let Some(ext) = self.catalog.iter().find(|e| e.id == id) {
            if ext.builtin {
                return;
            }
            remove_dir = ext.vsx_dir.clone();
        }
        if let Some(ref d) = remove_dir {
            vsx::remove_vsx_dir(d);
            self.catalog.retain(|e| e.id != id);
        }
        self.installed.remove(id);
        self.disabled.remove(id);
        self.save();
    }

    pub fn toggle_enabled(&mut self, id: &str) {
        if !self.installed.contains(id) {
            return;
        }
        if !self.disabled.remove(id) {
            self.disabled.insert(id.to_string());
        }
        self.save();
    }

    pub fn reload_local(&mut self) -> usize {
        let mut fresh = builtin_catalog();
        let added = load_local_manifests(&self.local_dir, &mut fresh);
        let vsx_added = vsx::load_installed_vsx(&self.local_dir, &mut fresh);
        for e in &fresh {
            if e.builtin {
                self.installed.insert(e.id.clone());
            }
        }
        self.catalog = fresh;
        added + vsx_added
    }

    pub fn scaffold_sample(&mut self) -> Result<PathBuf, String> {
        let dir = self.local_dir.join("hello-wininfer");
        fs::create_dir_all(&dir).map_err(|e| format!("create extension directory failed: {e}"))?;
        let manifest = dir.join("manifest.txt");
        if !manifest.exists() {
            let content = "\
id=local.hello-wininfer
name=Hello WinInfer
publisher=Local Dev
version=0.1.0
category=Tools
description=Sample local extension loaded from extensions/
command=cargo check -p llm
";
            fs::write(&manifest, content)
                .map_err(|e| format!("write extension manifest failed: {e}"))?;
        }
        let raw = fs::read_to_string(&manifest)
            .map_err(|e| format!("read extension manifest failed: {e}"))?;
        let ext = parse_manifest(&raw)
            .ok_or_else(|| "sample extension manifest is invalid".to_string())?;
        self.reload_local();
        self.install(&ext.id);
        Ok(manifest)
    }

    pub fn save(&self) {
        let data = serialize_state(&self.installed, &self.disabled);
        let _ = fs::write(&self.state_path, data);
    }

    /// Returns any IDE side-effect triggered when toggling or activating an extension.
    pub fn side_effect_for(&self, id: &str, enabling: bool) -> ExtAction {
        match id {
            "wininfer.theme-lagoon" if enabling => ExtAction::ApplyTheme(ThemePreset::Lagoon),
            "wininfer.theme-rosewood" if enabling => ExtAction::ApplyTheme(ThemePreset::Rosewood),
            "wininfer.code-minimap" => ExtAction::ToggleMinimap(enabling),
            "wininfer.prettier-wrap" => ExtAction::ToggleWrap(enabling),
            "wininfer.pomodoro-focus" => ExtAction::TogglePomodoro(enabling),
            _ => ExtAction::None,
        }
    }

    pub fn launch_action(&self, id: &str) -> ExtAction {
        match id {
            "wininfer.dev-tools" => ExtAction::OpenDevTools,
            "wininfer.theme-lagoon" => ExtAction::ApplyTheme(ThemePreset::Lagoon),
            "wininfer.theme-rosewood" => ExtAction::ApplyTheme(ThemePreset::Rosewood),
            "wininfer.search-pro" => ExtAction::OpenSearch,
            "wininfer.git-lens" => ExtAction::OpenGit,
            "wininfer.agent-focus" => ExtAction::OpenAgentFocus,
            _ => ExtAction::None,
        }
    }
}

pub fn serialize_state(installed: &HashSet<String>, disabled: &HashSet<String>) -> String {
    let mut inst: Vec<&String> = installed.iter().collect();
    inst.sort();
    let mut dis: Vec<&String> = disabled.iter().collect();
    dis.sort();
    let mut out = String::new();
    for id in inst {
        out.push('+');
        out.push_str(id);
        out.push('\n');
    }
    for id in dis {
        out.push('-');
        out.push_str(id);
        out.push('\n');
    }
    out
}

pub fn parse_state(raw: &str) -> (HashSet<String>, HashSet<String>) {
    let mut installed = HashSet::new();
    let mut disabled = HashSet::new();
    for line in raw.lines() {
        let t = line.trim();
        if let Some(id) = t.strip_prefix('+') {
            if !id.is_empty() {
                installed.insert(id.to_string());
            }
        } else if let Some(id) = t.strip_prefix('-') {
            if !id.is_empty() {
                disabled.insert(id.to_string());
            }
        }
    }
    (installed, disabled)
}

fn load_local_manifests(dir: &Path, out: &mut Vec<Extension>) -> usize {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    let mut count = 0usize;
    for ent in rd.flatten() {
        let p = ent.path().join("manifest.txt");
        if let Ok(raw) = fs::read_to_string(&p) {
            if let Some(ext) = parse_manifest(&raw) {
                if !out.iter().any(|e| e.id == ext.id) {
                    out.push(ext);
                    count += 1;
                }
            }
        }
    }
    count
}

pub fn parse_manifest(raw: &str) -> Option<Extension> {
    let mut id = String::new();
    let mut name = String::new();
    let mut publisher = "Local".to_string();
    let mut version = "0.1.0".to_string();
    let mut desc = "Custom local extension".to_string();
    let mut cat = ExtCategory::Tools;
    let mut cmd = None;

    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            let v = v.trim();
            match k.trim() {
                "id" => id = v.to_string(),
                "name" => name = v.to_string(),
                "publisher" => publisher = v.to_string(),
                "version" => version = v.to_string(),
                "description" => desc = v.to_string(),
                "command" if !v.is_empty() => cmd = Some(v.to_string()),
                "category" => {
                    cat = match v.to_ascii_lowercase().as_str() {
                        "languages" => ExtCategory::Languages,
                        "ai" | "agents" => ExtCategory::AiAgents,
                        "themes" => ExtCategory::Themes,
                        "git" => ExtCategory::Git,
                        _ => ExtCategory::Tools,
                    };
                }
                _ => {}
            }
        }
    }
    if id.is_empty() || name.is_empty() {
        return None;
    }
    Some(Extension {
        id,
        name,
        publisher,
        version,
        category: cat,
        description: desc.clone(),
        long_desc: format!("{desc}\n\nLoaded locally from extensions/*/manifest.txt."),
        downloads: "local".to_string(),
        rating: "5.0".to_string(),
        builtin: false,
        icon: Icon::Blocks,
        features: vec!["Local manifest extension".to_string()],
        changelog: "v0.1.0 — Initial local extension.".to_string(),
        custom_command: cmd,
        download_url: None,
        icon_url: None,
        icon_path: None,
        vsx_dir: None,
        verified: false,
        needs_js_host: false,
        contributed_themes: Vec::new(),
        contributed_languages: Vec::new(),
        contributed_snippets: 0,
        contributed_commands: Vec::new(),
    })
}

fn ext_badge_color(cat: ExtCategory, preset: ThemePreset) -> egui::Color32 {
    match cat {
        ExtCategory::Languages => theme::SYN_NUMBER(),
        ExtCategory::AiAgents => preset.purple_color(),
        ExtCategory::Themes => theme::SYN_KEYWORD(),
        ExtCategory::Tools => theme::SYN_FUNCTION(),
        ExtCategory::Git => theme::WARNING(),
    }
}

/// Renders the VS Code-style Extensions sidebar (`LeftTab::Extensions`).
/// Returns `(Option<ExtAction>, Option<String> status_message, Option<String> custom_cmd)`.
pub fn render_extensions_sidebar(
    state: &mut ExtensionsState,
    ui: &mut Ui,
    preset: ThemePreset,
) -> (ExtAction, Option<String>, Option<String>) {
    let mut action = ExtAction::None;
    let mut status_msg = None;
    let mut custom_cmd = None;

    // Header bar: EXTENSIONS + Reload + .vsix + Create Local
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("EXTENSIONS")
                .font(theme::ui_font(10.0))
                .color(theme::TEXT_MUTED()),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui
                .add(
                    egui::Button::new(
                        RichText::new("+ Local")
                            .font(theme::ui_font(9.5))
                            .color(preset.purple_color()),
                    )
                    .fill(theme::GLASS_FILL_HOVER())
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(4)),
                )
                .on_hover_text("Create sample local extension manifest")
                .clicked()
            {
                match state.scaffold_sample() {
                    Ok(p) => status_msg = Some(format!("Created {}", p.display())),
                    Err(e) => status_msg = Some(format!("Create local extension failed: {e}")),
                }
            }
            if ui
                .add(
                    egui::Button::new(
                        RichText::new("+ .vsix")
                            .font(theme::ui_font(9.5))
                            .color(if state.show_vsix_input {
                                theme::ACCENT_PILL_TEXT()
                            } else {
                                theme::SUCCESS()
                            }),
                    )
                    .fill(if state.show_vsix_input {
                        preset.accent_color()
                    } else {
                        theme::GLASS_FILL_HOVER()
                    })
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(4)),
                )
                .on_hover_text("Install a local VS Code .vsix package")
                .clicked()
            {
                state.show_vsix_input = !state.show_vsix_input;
            }
            if ui
                .add(
                    egui::Button::new(
                        RichText::new("Reload")
                            .font(theme::ui_font(9.5))
                            .color(theme::TEXT_MUTED()),
                    )
                    .fill(egui::Color32::TRANSPARENT)
                    .stroke(Stroke::NONE),
                )
                .on_hover_text("Reload local & .vsix extensions folder")
                .clicked()
            {
                let n = state.reload_local();
                status_msg = Some(format!("Reloaded extensions ({n} local/.vsix)"));
            }
        });
    });

    if state.show_vsix_input {
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(theme::DARK_CODE_BOX())
            .stroke(Stroke::new(0.8_f32, theme::SUCCESS()))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::symmetric(6, 5))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let te = ui.add(
                        TextEdit::singleline(&mut state.vsix_path_input)
                            .frame(false)
                            .font(theme::code_font(10.0))
                            .text_color(theme::TEXT_PRIMARY())
                            .desired_width((ui.available_width() - 52.0).max(60.0))
                            .hint_text("Path to .vsix file..."),
                    );
                    let enter = (te.has_focus() || te.lost_focus())
                        && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    if (ui.small_button("Install").clicked() || enter) && !state.market_busy {
                        let p = state.vsix_path_input.clone();
                        state.install_from_vsix_path(&p);
                    }
                });
            });
    }

    ui.add_space(4.0);
    // VS Code-style Search Extensions input (Enter searches Open VSX live!)
    let mut trigger_online_search = false;
    egui::Frame::new()
        .fill(theme::DARK_CODE_BOX())
        .stroke(Stroke::new(0.8_f32, preset.border_color()))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                draw_icon(ui, Icon::Search, 11.0, theme::TEXT_MUTED());
                let te = ui.add(
                    TextEdit::singleline(&mut state.query)
                        .frame(false)
                        .font(theme::ui_font(11.0))
                        .text_color(theme::TEXT_PRIMARY())
                        .desired_width((ui.available_width() - 48.0).max(60.0))
                        .hint_text(
                            RichText::new("Search Open VSX / local...")
                                .font(theme::ui_font(10.5))
                                .color(theme::TEXT_DIM()),
                        ),
                );
                if (te.has_focus() || te.lost_focus())
                    && ui.input(|i| i.key_pressed(egui::Key::Enter))
                {
                    trigger_online_search = true;
                }
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(if state.market_busy { "..." } else { "Web" })
                                .font(theme::ui_font(9.5))
                                .color(theme::ACCENT_PILL_TEXT()),
                        )
                        .fill(preset.accent_color())
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(4)),
                    )
                    .on_hover_text("Search live Open VSX Marketplace (all VS Code extensions)")
                    .clicked()
                {
                    trigger_online_search = true;
                }
            });
        });

    ui.add_space(4.0);
    // Category chips covering all VS Code extension types
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(3.0, 3.0);
        for &(short, api_cat) in VSX_CATEGORIES {
            let act = state.market_category == api_cat;
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(short)
                            .font(theme::ui_font(9.0))
                            .color(if act {
                                theme::ACCENT_PILL_TEXT()
                            } else {
                                theme::TEXT_DIM()
                            }),
                    )
                    .fill(if act {
                        preset.purple_color()
                    } else {
                        theme::GLASS_FILL()
                    })
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(4)),
                )
                .clicked()
            {
                state.market_category = api_cat.to_string();
                trigger_online_search = true;
            }
        }
    });
    if trigger_online_search {
        state.search_marketplace();
    }
    if !state.market_status.is_empty() {
        ui.add_space(2.0);
        ui.label(
            RichText::new(&state.market_status)
                .font(theme::code_font(9.0))
                .color(theme::TEXT_MUTED()),
        );
    }

    ui.add_space(5.0);
    // Filter chips: All | Installed | Market | Off
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for (lbl, f) in [
            ("All", ExtFilter::All),
            ("Installed", ExtFilter::Installed),
            ("Market", ExtFilter::Marketplace),
            ("Off", ExtFilter::Disabled),
        ] {
            let active = state.filter == f;
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(lbl)
                            .font(theme::ui_font(10.0))
                            .color(if active {
                                theme::ACCENT_PILL_TEXT()
                            } else {
                                theme::TEXT_MUTED()
                            }),
                    )
                    .fill(if active {
                        preset.accent_color()
                    } else {
                        theme::GLASS_FILL_HOVER()
                    })
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(5)),
                )
                .clicked()
            {
                state.filter = f;
            }
        }
    });
    ui.add_space(6.0);

    // Filtered lists
    let query = state.query.clone();
    let filter = state.filter;
    let mut installed_ids = Vec::new();
    let mut market_ids = Vec::new();
    for ext in &state.catalog {
        if !ext.matches(&query) {
            continue;
        }
        let inst = state.is_installed(&ext.id);
        let en = state.is_enabled(&ext.id);
        match filter {
            ExtFilter::All => {
                if inst {
                    installed_ids.push(ext.id.clone());
                } else {
                    market_ids.push(ext.id.clone());
                }
            }
            ExtFilter::Installed if inst => installed_ids.push(ext.id.clone()),
            ExtFilter::Marketplace if !inst => market_ids.push(ext.id.clone()),
            ExtFilter::Disabled if inst && !en => installed_ids.push(ext.id.clone()),
            _ => {}
        }
    }

    let mut do_install: Option<String> = None;
    let mut do_uninstall: Option<String> = None;
    let mut do_toggle: Option<String> = None;

    ScrollArea::vertical()
        .id_salt("extensions_sidebar_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // Section 1: INSTALLED
            if !installed_ids.is_empty() {
                let hdr = format!("INSTALLED  ({})", installed_ids.len());
                if section_header(ui, &hdr, state.show_installed_sec) {
                    state.show_installed_sec = !state.show_installed_sec;
                }
                if state.show_installed_sec {
                    for id in &installed_ids {
                        let Some(ext) = state.catalog.iter().find(|e| e.id == *id).cloned() else {
                            continue;
                        };
                        state.ensure_icon_texture(ui.ctx(), &ext);
                        let tex = state.icon_texture(id).cloned();
                        let enabled = state.is_enabled(id);
                        let selected = state.selected_id.as_deref() == Some(id.as_str());
                        let (clicked, btn) =
                            render_ext_row(ui, &ext, tex.as_ref(), true, enabled, selected, preset);
                        if clicked {
                            state.selected_id = Some(id.clone());
                            state.detail_tab = ExtDetailTab::Details;
                        }
                        match btn {
                            RowBtn::Toggle => do_toggle = Some(id.clone()),
                            RowBtn::Uninstall => do_uninstall = Some(id.clone()),
                            RowBtn::Install => {}
                            RowBtn::None => {}
                        }
                    }
                }
                ui.add_space(8.0);
            }

            // Section 2: LIVE OPEN VSX MARKETPLACE RESULTS
            let mut do_install_online: Option<Extension> = None;
            if !state.online_results.is_empty() && !matches!(filter, ExtFilter::Installed | ExtFilter::Disabled) {
                let hdr = format!("OPEN VSX  ({})", state.online_results.len());
                if section_header(ui, &hdr, state.show_online_sec) {
                    state.show_online_sec = !state.show_online_sec;
                }
                if state.show_online_sec {
                    let online_snap = state.online_results.clone();
                    for ext in &online_snap {
                        state.ensure_icon_texture(ui.ctx(), ext);
                        let tex = state.icon_texture(&ext.id).cloned();
                        let inst = state.is_installed(&ext.id);
                        let en = state.is_enabled(&ext.id);
                        let selected = state.selected_id.as_deref() == Some(ext.id.as_str());
                        let (clicked, btn) =
                            render_ext_row(ui, ext, tex.as_ref(), inst, en, selected, preset);
                        if clicked {
                            state.selected_id = Some(ext.id.clone());
                            state.detail_tab = ExtDetailTab::Details;
                        }
                        match btn {
                            RowBtn::Install => do_install_online = Some(ext.clone()),
                            RowBtn::Toggle => do_toggle = Some(ext.id.clone()),
                            RowBtn::Uninstall => do_uninstall = Some(ext.id.clone()),
                            RowBtn::None => {}
                        }
                    }
                }
                ui.add_space(8.0);
            }

            // Section 3: MARKETPLACE / RECOMMENDED
            if !market_ids.is_empty() {
                let hdr = format!("RECOMMENDED  ({})", market_ids.len());
                if section_header(ui, &hdr, state.show_recommended_sec) {
                    state.show_recommended_sec = !state.show_recommended_sec;
                }
                if state.show_recommended_sec {
                    for id in &market_ids {
                        let Some(ext) = state.catalog.iter().find(|e| e.id == *id).cloned() else {
                            continue;
                        };
                        state.ensure_icon_texture(ui.ctx(), &ext);
                        let tex = state.icon_texture(id).cloned();
                        let selected = state.selected_id.as_deref() == Some(id.as_str());
                        let (clicked, btn) =
                            render_ext_row(ui, &ext, tex.as_ref(), false, false, selected, preset);
                        if clicked {
                            state.selected_id = Some(id.clone());
                            state.detail_tab = ExtDetailTab::Details;
                        }
                        if matches!(btn, RowBtn::Install) {
                            do_install = Some(id.clone());
                        }
                    }
                }
            }

            if installed_ids.is_empty() && market_ids.is_empty() && state.online_results.is_empty() {
                ui.add_space(16.0);
                ui.vertical_centered(|ui| {
                    ui.label(
                        RichText::new("No local match — press Enter or Web to search Open VSX")
                            .font(theme::ui_font(10.5))
                            .color(theme::TEXT_MUTED()),
                    );
                });
            }
            if let Some(ext) = do_install_online {
                state.install_online(&ext);
            }
        });

    if let Some(id) = do_install {
        state.install(&id);
        let eff = state.side_effect_for(&id, true);
        if eff != ExtAction::None {
            action = eff;
        }
        status_msg = Some(format!("Installed extension: {id}"));
    }
    if let Some(id) = do_uninstall {
        let eff = state.side_effect_for(&id, false);
        state.uninstall(&id);
        if eff != ExtAction::None {
            action = eff;
        }
        status_msg = Some(format!("Uninstalled extension: {id}"));
    }
    if let Some(id) = do_toggle {
        let was_enabled = state.is_enabled(&id);
        state.toggle_enabled(&id);
        let eff = state.side_effect_for(&id, !was_enabled);
        if eff != ExtAction::None {
            action = eff;
        }
        status_msg = Some(format!(
            "{} extension: {id}",
            if was_enabled { "Disabled" } else { "Enabled" }
        ));
    }

    // Trigger custom command if user ran it from the details modal.
    let _ = &mut custom_cmd;
    (action, status_msg, custom_cmd)
}

fn section_header(ui: &mut Ui, label: &str, open: bool) -> bool {
    let resp = ui
        .horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            draw_icon(
                ui,
                if open {
                    Icon::ChevronDown
                } else {
                    Icon::ChevronRight
                },
                10.0,
                theme::TEXT_MUTED(),
            );
            ui.label(
                RichText::new(label)
                    .font(theme::ui_font(9.5))
                    .strong()
                    .color(theme::TEXT_MUTED()),
            );
        })
        .response
        .interact(Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    resp.clicked()
}

enum RowBtn {
    None,
    Install,
    Toggle,
    Uninstall,
}

fn render_ext_row(
    ui: &mut Ui,
    ext: &Extension,
    icon_tex: Option<&egui::TextureHandle>,
    installed: bool,
    enabled: bool,
    selected: bool,
    preset: ThemePreset,
) -> (bool, RowBtn) {
    let mut btn = RowBtn::None;
    let fill = if selected {
        theme::GLASS_FILL_SELECTED()
    } else {
        theme::DARK_CODE_BOX()
    };
    let border = if selected {
        Stroke::new(0.9_f32, preset.purple_color())
    } else {
        Stroke::new(0.5_f32, preset.border_color())
    };
    let badge_col = ext_badge_color(ext.category, preset);

    let fr = egui::Frame::new()
        .fill(fill)
        .stroke(border)
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(8, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                // Square icon badge (real PNG logo cleanly with rounded corners, tinted badge only for vector fallback)
                let (ir, _) = ui.allocate_exact_size(egui::vec2(28.0, 28.0), Sense::hover());
                if let Some(tex) = icon_tex {
                    let tint = if installed && !enabled {
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 130)
                    } else {
                        egui::Color32::WHITE
                    };
                    egui::Image::new(tex)
                        .maintain_aspect_ratio(true)
                        .corner_radius(CornerRadius::same(6))
                        .tint(tint)
                        .paint_at(ui, ir);
                } else {
                    let badge_bg = egui::Color32::from_rgba_unmultiplied(
                        badge_col.r(),
                        badge_col.g(),
                        badge_col.b(),
                        36,
                    );
                    ui.painter()
                        .rect_filled(ir, CornerRadius::same(6), badge_bg);
                    paint_icon(
                        ui.painter(),
                        Rect::from_center_size(ir.center(), egui::vec2(14.0, 14.0)),
                        ext.icon,
                        if installed && !enabled {
                            theme::TEXT_DIM()
                        } else {
                            badge_col
                        },
                    );
                }

                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.label(
                        RichText::new(&ext.name)
                            .font(theme::ui_font(11.0))
                            .strong()
                            .color(if installed && !enabled {
                                theme::TEXT_MUTED()
                            } else {
                                theme::TEXT_PRIMARY()
                            }),
                    );
                    ui.label(
                        RichText::new(&ext.description)
                            .font(theme::ui_font(9.5))
                            .color(theme::TEXT_MUTED()),
                    );
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        ui.label(
                            RichText::new(format!("v{}", ext.version))
                                .font(theme::code_font(9.0))
                                .color(theme::TEXT_DIM()),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 3.0;
                            if !installed {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Install")
                                                .font(theme::ui_font(9.5))
                                                .color(theme::ACCENT_PILL_TEXT()),
                                        )
                                        .fill(preset.accent_color())
                                        .stroke(Stroke::NONE)
                                        .corner_radius(CornerRadius::same(4)),
                                    )
                                    .clicked()
                                {
                                    btn = RowBtn::Install;
                                }
                            } else {
                                if !ext.builtin
                                    && ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Remove")
                                                    .font(theme::ui_font(9.0))
                                                    .color(theme::REMOVED()),
                                            )
                                            .fill(theme::GLASS_FILL_HOVER())
                                            .stroke(Stroke::NONE)
                                            .corner_radius(CornerRadius::same(4)),
                                        )
                                        .clicked()
                                {
                                    btn = RowBtn::Uninstall;
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(if enabled { "Disable" } else { "Enable" })
                                                .font(theme::ui_font(9.0))
                                                .color(if enabled {
                                                    theme::TEXT_MUTED()
                                                } else {
                                                    theme::SUCCESS()
                                                }),
                                        )
                                        .fill(theme::GLASS_FILL_HOVER())
                                        .stroke(Stroke::NONE)
                                        .corner_radius(CornerRadius::same(4)),
                                    )
                                    .clicked()
                                {
                                    btn = RowBtn::Toggle;
                                }
                            }
                        });
                    });
                });
            });
        })
        .response
        .interact(Sense::click());
    if fr.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    ui.add_space(4.0);
    (fr.clicked() && matches!(btn, RowBtn::None), btn)
}

/// Renders the VS Code-style Extension Details view **docked inside the Center Editor pane**
/// (zero floating window jump, zero overlap over tabs or the Agent panel).
pub fn render_extension_details_panel(
    state: &mut ExtensionsState,
    ui: &mut Ui,
    preset: ThemePreset,
) -> (ExtAction, Option<String>, Option<String>) {
    let mut action = ExtAction::None;
    let mut status_msg = None;
    let mut custom_cmd = None;

    let Some(sel_id) = state.selected_id.clone() else {
        return (action, status_msg, custom_cmd);
    };
    let Some(ext) = state.find_any(&sel_id).cloned() else {
        state.selected_id = None;
        return (action, status_msg, custom_cmd);
    };
    state.ensure_icon_texture(ui.ctx(), &ext);
    let detail_icon_tex = state.icon_texture(&ext.id).cloned();

    let installed = state.is_installed(&ext.id);
    let enabled = state.is_enabled(&ext.id);
    let badge_col = ext_badge_color(ext.category, preset);
    let mut do_install = false;
    let mut do_uninstall = false;
    let mut do_toggle = false;

    egui::Frame::new()
        .fill(theme::DARK_CODE_BOX())
        .inner_margin(Margin::symmetric(24, 20))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_height(ui.available_height());

            // Header row: large icon badge + title + crisp non-wrapping metadata badges + action buttons
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 16.0;
                let (ir, _) = ui.allocate_exact_size(egui::vec2(64.0, 64.0), Sense::hover());
                if let Some(ref tex) = detail_icon_tex {
                    egui::Image::new(tex)
                        .maintain_aspect_ratio(true)
                        .corner_radius(CornerRadius::same(10))
                        .paint_at(ui, ir);
                } else {
                    let badge_bg = egui::Color32::from_rgba_unmultiplied(
                        badge_col.r(),
                        badge_col.g(),
                        badge_col.b(),
                        42,
                    );
                    ui.painter()
                        .rect_filled(ir, CornerRadius::same(12), badge_bg);
                    paint_icon(
                        ui.painter(),
                        Rect::from_center_size(ir.center(), egui::vec2(32.0, 32.0)),
                        ext.icon,
                        badge_col,
                    );
                }

                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 5.0;
                    ui.label(
                        RichText::new(&ext.name)
                            .font(theme::ui_font(19.0))
                            .strong()
                            .color(theme::TEXT_PRIMARY()),
                    );
                    // Clean wrapped metadata pills (never splits mid-badge)
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                        let mut meta_chips = vec![
                            ext.publisher.clone(),
                            ext.id.clone(),
                            format!("v{}", ext.version),
                            if ext.downloads == "built-in" {
                                "Built-in".to_string()
                            } else {
                                format!("{} installs", ext.downloads)
                            },
                            format!("Rating {}", ext.rating),
                        ];
                        if ext.verified {
                            meta_chips.push("Verified".to_string());
                        }
                        if ext.needs_js_host {
                            meta_chips.push("Requires unsupported JS host".to_string());
                        }
                        for chip in meta_chips {
                            egui::Frame::new()
                                .fill(theme::GLASS_FILL_HOVER())
                                .corner_radius(CornerRadius::same(4))
                                .inner_margin(Margin::symmetric(6, 2))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(chip)
                                            .font(theme::code_font(10.0))
                                            .color(theme::TEXT_MUTED()),
                                    );
                                });
                        }
                    });
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if !installed {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Install")
                                            .font(theme::ui_font(11.5))
                                            .color(theme::ACCENT_PILL_TEXT()),
                                    )
                                    .fill(preset.accent_color())
                                    .stroke(Stroke::NONE)
                                    .corner_radius(CornerRadius::same(5)),
                                )
                                .clicked()
                            {
                                do_install = true;
                            }
                        } else {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(if enabled { "Disable" } else { "Enable" })
                                            .font(theme::ui_font(11.5))
                                            .color(theme::TEXT_PRIMARY()),
                                    )
                                    .fill(theme::GLASS_FILL_STRONG())
                                    .stroke(Stroke::new(0.8_f32, preset.border_color()))
                                    .corner_radius(CornerRadius::same(5)),
                                )
                                .clicked()
                            {
                                do_toggle = true;
                            }
                            if !ext.builtin
                                && ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Uninstall")
                                                .font(theme::ui_font(11.5))
                                                .color(theme::REMOVED()),
                                        )
                                        .fill(theme::GLASS_FILL_STRONG())
                                        .stroke(Stroke::new(0.8_f32, preset.border_color()))
                                        .corner_radius(CornerRadius::same(5)),
                                    )
                                    .clicked()
                            {
                                do_uninstall = true;
                            }
                            let la = state.launch_action(&ext.id);
                            if la != ExtAction::None
                                && enabled
                                && ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Open / Apply")
                                                .font(theme::ui_font(11.5))
                                                .color(theme::ACCENT_PILL_TEXT()),
                                        )
                                        .fill(preset.accent_color())
                                        .stroke(Stroke::NONE)
                                        .corner_radius(CornerRadius::same(5)),
                                    )
                                    .clicked()
                            {
                                action = la;
                            }
                            if let Some(ref c) = ext.custom_command {
                                if enabled && ui.button("Run Command").clicked() {
                                    custom_cmd = Some(c.clone());
                                }
                            }
                            if enabled && !ext.contributed_themes.is_empty() {
                                if ext.contributed_themes.len() == 1 {
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Set Color Theme")
                                                    .font(theme::ui_font(11.5))
                                                    .color(theme::ACCENT_PILL_TEXT()),
                                            )
                                            .fill(preset.accent_color())
                                            .stroke(Stroke::NONE)
                                            .corner_radius(CornerRadius::same(5)),
                                        )
                                        .clicked()
                                    {
                                        action = ExtAction::ApplyVsxTheme(format!(
                                            "{}|{}",
                                            ext.id, ext.contributed_themes[0]
                                        ));
                                    }
                                } else {
                                    ui.menu_button("Set Color Theme ▾", |ui| {
                                        for th in &ext.contributed_themes {
                                            if ui.button(th).clicked() {
                                                action = ExtAction::ApplyVsxTheme(format!("{}|{}", ext.id, th));
                                                ui.close_menu();
                                            }
                                        }
                                    });
                                }
                            }
                        }
                    });
                });
            });

            ui.add_space(16.0);
            // Underline tabs: Details | Features | Changelog
            let tab_row = ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 20.0;
                let mut active_r: Option<Rect> = None;
                for (lbl, t) in [
                    ("Details", ExtDetailTab::Details),
                    ("Features", ExtDetailTab::Features),
                    ("Changelog", ExtDetailTab::Changelog),
                ] {
                    let act = state.detail_tab == t;
                    let r = ui.add(
                        egui::Label::new(
                            RichText::new(lbl)
                                .font(theme::ui_font(12.5))
                                .strong()
                                .color(if act {
                                    preset.purple_color()
                                } else {
                                    theme::TEXT_MUTED()
                                }),
                        )
                        .sense(Sense::click()),
                    );
                    if act {
                        active_r = Some(r.rect);
                    }
                    if r.hovered() {
                        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                    }
                    if r.clicked() {
                        state.detail_tab = t;
                    }
                }
                active_r
            });
            let ly = tab_row.response.rect.bottom() + 6.0;
            ui.painter().line_segment(
                [
                    egui::pos2(tab_row.response.rect.left(), ly),
                    egui::pos2(tab_row.response.rect.right(), ly),
                ],
                Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE()),
            );
            if let Some(ar) = tab_row.inner {
                ui.painter().line_segment(
                    [egui::pos2(ar.left(), ly), egui::pos2(ar.right(), ly)],
                    Stroke::new(2.0_f32, preset.purple_color()),
                );
            }
            ui.add_space(14.0);

            ScrollArea::vertical()
                .id_salt("ext_details_scroll")
                .show(ui, |ui| match state.detail_tab {
                    ExtDetailTab::Details => {
                        ui.label(
                            RichText::new(&ext.long_desc)
                                .font(theme::ui_font(13.0))
                                .color(theme::TEXT_BODY()),
                        );
                        ui.add_space(12.0);
                        ui.label(
                            RichText::new(format!("Category: {}", ext.category.label()))
                                .font(theme::ui_font(11.5))
                                .color(theme::TEXT_MUTED()),
                        );
                    }
                    ExtDetailTab::Features => {
                        ui.spacing_mut().item_spacing.y = 8.0;
                        for f in &ext.features {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                let is_host_warning =
                                    ext.needs_js_host && f.contains("does not execute");
                                draw_icon(
                                    ui,
                                    if is_host_warning {
                                        Icon::AlertTriangle
                                    } else {
                                        Icon::Check
                                    },
                                    13.0,
                                    if is_host_warning {
                                        theme::WARNING()
                                    } else {
                                        theme::SUCCESS()
                                    },
                                );
                                ui.label(
                                    RichText::new(f)
                                        .font(theme::ui_font(12.5))
                                        .color(theme::TEXT_PRIMARY()),
                                );
                            });
                        }
                        if !ext.contributed_themes.is_empty() {
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new("THEMES")
                                    .font(theme::ui_font(10.0))
                                    .strong()
                                    .color(theme::TEXT_MUTED()),
                            );
                            for t in &ext.contributed_themes {
                                ui.label(
                                    RichText::new(format!("• {t}"))
                                        .font(theme::code_font(11.5))
                                        .color(theme::TEXT_BODY()),
                                );
                            }
                        }
                        if !ext.contributed_languages.is_empty() {
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new("LANGUAGES")
                                    .font(theme::ui_font(10.0))
                                    .strong()
                                    .color(theme::TEXT_MUTED()),
                            );
                            for l in &ext.contributed_languages {
                                ui.label(
                                    RichText::new(format!("• {l}"))
                                        .font(theme::code_font(11.5))
                                        .color(theme::TEXT_BODY()),
                                );
                            }
                        }
                        if ext.contributed_snippets > 0 {
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(format!("SNIPPETS: {} pack(s)", ext.contributed_snippets))
                                    .font(theme::code_font(11.5))
                                    .color(theme::TEXT_MUTED()),
                            );
                        }
                        if !ext.contributed_commands.is_empty() {
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new("COMMANDS")
                                    .font(theme::ui_font(10.0))
                                    .strong()
                                    .color(theme::TEXT_MUTED()),
                            );
                            for c in &ext.contributed_commands {
                                ui.label(
                                    RichText::new(format!("• {c}"))
                                        .font(theme::code_font(11.5))
                                        .color(theme::TEXT_BODY()),
                                );
                            }
                        }
                    }
                    ExtDetailTab::Changelog => {
                        ui.label(
                            RichText::new(&ext.changelog)
                                .font(theme::code_font(12.0))
                                .color(theme::TEXT_BODY()),
                        );
                    }
                });
        });

    if do_install {
        if ext.download_url.is_some() {
            state.install_online(&ext);
            status_msg = Some(format!("Downloading {}...", ext.name));
        } else {
            state.install(&ext.id);
            let eff = state.side_effect_for(&ext.id, true);
            if eff != ExtAction::None {
                action = eff;
            }
            status_msg = Some(format!("Installed {}", ext.name));
        }
    }
    if do_uninstall {
        let eff = state.side_effect_for(&ext.id, false);
        state.uninstall(&ext.id);
        if eff != ExtAction::None {
            action = eff;
        }
        status_msg = Some(format!("Uninstalled {}", ext.name));
    }
    if do_toggle {
        let was = state.is_enabled(&ext.id);
        state.toggle_enabled(&ext.id);
        let eff = state.side_effect_for(&ext.id, !was);
        if eff != ExtAction::None {
            action = eff;
        }
        status_msg = Some(format!(
            "{} {}",
            if was { "Disabled" } else { "Enabled" },
            ext.name
        ));
    }
    (action, status_msg, custom_cmd)
}

fn builtin_catalog() -> Vec<Extension> {
    vec![
        Extension {
            id: "wininfer.rust-analyzer".into(),
            name: "Rust Analyzer Lite".into(),
            publisher: "WinInfer".into(),
            version: "1.0.0".into(),
            category: ExtCategory::Languages,
            description: "Built-in Rust syntax & outline".into(),
            long_desc: "Fast pure-Rust syntax highlighting, multiline comments, and symbol outline extraction with zero external LSP memory overhead.".into(),
            downloads: "built-in".into(),
            rating: "5.0".into(),
            builtin: true,
            icon: Icon::FileCode,
            features: vec!["Zero-RAM pure Rust tokenizer".into(), "Live Outline symbols".into(), "Foldable code context".into()],
            changelog: "v1.0.0 — Bundled built-in Rust tokenizer & symbol extractor.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.local-host".into(),
            name: "WinInfer Local Host".into(),
            publisher: "WinInfer".into(),
            version: "1.0.0".into(),
            category: ExtCategory::AiAgents,
            description: "GGUF Q4_K_M / MTP local engine".into(),
            long_desc: "Connects WinInfer Agent IDE directly to your local Qwen4 35B-A3B inference engine over SSE streaming with prefix-cache-friendly context packing.".into(),
            downloads: "built-in".into(),
            rating: "5.0".into(),
            builtin: true,
            icon: Icon::Cpu,
            features: vec!["SSE token streaming".into(), "MTP K=2 speculative decoding".into(), "Deterministic prefix context packing".into()],
            changelog: "v1.0.0 — Local host integration with live TTFT/tok/s telemetry.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.agent-focus".into(),
            name: "Agent Focus Mode".into(),
            publisher: "WinInfer".into(),
            version: "1.0.0".into(),
            category: ExtCategory::AiAgents,
            description: "Distraction-free AI cockpit".into(),
            long_desc: "Full-width agent execution view featuring alpine hero banner, live CPU/RAM/GPU metrics, command approval guard, slash chips, and collapsible Live diff inspector.".into(),
            downloads: "built-in".into(),
            rating: "5.0".into(),
            builtin: true,
            icon: Icon::Sparkles,
            features: vec!["Ctrl+Shift+Space toggle".into(), "Live CPU/RAM/GPU sparklines".into(), "Per-hunk & batch diff review".into()],
            changelog: "v1.0.0 — Full Twilight/Lagoon/Rosewood panoramic Agent Focus view.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.search-pro".into(),
            name: "Workspace Search Pro".into(),
            publisher: "WinInfer".into(),
            version: "1.0.0".into(),
            category: ExtCategory::Tools,
            description: "Regex & literal workspace search".into(),
            long_desc: "High-speed .gitignore-aware project search with literal/regex modes and one-click jump to matching lines.".into(),
            downloads: "built-in".into(),
            rating: "4.9".into(),
            builtin: true,
            icon: Icon::Search,
            features: vec![".gitignore aware scanning".into(), "Regex & literal toggles".into(), "Binary file safety guard".into()],
            changelog: "v1.0.0 — Built-in workspace search engine.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.dev-tools".into(),
            name: "Dev Tools Suite".into(),
            publisher: "WinInfer".into(),
            version: "1.0.0".into(),
            category: ExtCategory::Tools,
            description: "JSON, Base64, URL & Hash tools".into(),
            long_desc: "Built-in developer utilities panel (Ctrl+Shift+T) for formatting/minifying JSON, encoding/decoding Base64 and URLs, and inspecting text right inside the IDE.".into(),
            downloads: "built-in".into(),
            rating: "4.9".into(),
            builtin: true,
            icon: Icon::Settings,
            features: vec!["JSON prettify & minify".into(), "Base64 encode/decode".into(), "URL encode/decode".into()],
            changelog: "v1.0.0 — Native Dev Tools dialog with one-click copy.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.code-minimap".into(),
            name: "Smart Minimap".into(),
            publisher: "WinInfer".into(),
            version: "1.1.0".into(),
            category: ExtCategory::Tools,
            description: "Toggle live code minimap strip".into(),
            long_desc: "Displays a lightweight interactive minimap alongside the code editor. Disable here to free extra horizontal editor space.".into(),
            downloads: "84k".into(),
            rating: "4.8".into(),
            builtin: false,
            icon: Icon::Columns,
            features: vec!["Zero-allocation viewport preview".into(), "Auto-hides in Split Editor".into(), "Toggle live via Enable/Disable".into()],
            changelog: "v1.1.0 — Auto-syncs with Settings minimap checkbox.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.pomodoro-focus".into(),
            name: "Focus Timer".into(),
            publisher: "WinInfer".into(),
            version: "1.0.2".into(),
            category: ExtCategory::Tools,
            description: "25:00 Explorer landscape timer".into(),
            long_desc: "Adds the twilight landscape Pomodoro card (25:00) at the bottom of the Explorer sidebar with play/pause and reset controls.".into(),
            downloads: "62k".into(),
            rating: "4.9".into(),
            builtin: false,
            icon: Icon::History,
            features: vec!["Sunset twilight pine landscape card".into(), "Play/pause & reset timer".into(), "Status bar completion message".into()],
            changelog: "v1.0.2 — Vector icons replacing Unicode glyphs.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.git-lens".into(),
            name: "GitLens Mini".into(),
            publisher: "WinInfer Community".into(),
            version: "2.3.1".into(),
            category: ExtCategory::Git,
            description: "Git status badges & diff preview".into(),
            long_desc: "Enhances Source Control with inline dirty counts, stage/unstage toggles, and quick side-by-side diff inspection.".into(),
            downloads: "215k".into(),
            rating: "4.9".into(),
            builtin: false,
            icon: Icon::GitBranch,
            features: vec!["Activity Bar dirty count badge".into(), "One-click stage & unstage".into(), "Quick open Source Control view".into()],
            changelog: "v2.3.1 — Dynamic theme accent badge color.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.theme-lagoon".into(),
            name: "Lagoon Ocean Theme".into(),
            publisher: "WinInfer Themes".into(),
            version: "1.2.0".into(),
            category: ExtCategory::Themes,
            description: "Deep ocean teal & cyan accents".into(),
            long_desc: "Ports Figma Make's Lagoon dark palette (#0B1921 base, #11232F panels, #028E94 teal accent, #55E3D8 highlights). Installing or clicking Apply activates Lagoon immediately.".into(),
            downloads: "98k".into(),
            rating: "4.9".into(),
            builtin: false,
            icon: Icon::Palette,
            features: vec!["Full panel & border recoloring".into(), "Cohesive teal Agent Focus banner".into(), "WCAG AA verified contrast".into()],
            changelog: "v1.2.0 — Full Focus card & CTA theme support.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.theme-rosewood".into(),
            name: "Rosewood Dusk Theme".into(),
            publisher: "WinInfer Themes".into(),
            version: "1.2.0".into(),
            category: ExtCategory::Themes,
            description: "Warm plum, rose & peach glow".into(),
            long_desc: "Ports Figma Make's Rosewood dark palette (#1C121C base, #271A27 panels, #C94A82 rose accent, #FFA6CE highlights). Installing or clicking Apply activates Rosewood immediately.".into(),
            downloads: "91k".into(),
            rating: "4.9".into(),
            builtin: false,
            icon: Icon::Palette,
            features: vec!["Full panel & border recoloring".into(), "Rose-tinted panoramic alpine hero".into(), "Warm gradient CTAs".into()],
            changelog: "v1.2.0 — Full Focus card & CTA theme support.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.prettier-wrap".into(),
            name: "Auto Word Wrap".into(),
            publisher: "WinInfer Community".into(),
            version: "1.0.0".into(),
            category: ExtCategory::Tools,
            description: "Soft-wrap long lines (Alt+Z)".into(),
            long_desc: "Automatically enables soft word wrapping inside the editor whenever this extension is installed and enabled.".into(),
            downloads: "54k".into(),
            rating: "4.7".into(),
            builtin: false,
            icon: Icon::FileText,
            features: vec!["Instant Alt+Z toggle sync".into(), "Auto-invalidates galley cache".into()],
            changelog: "v1.0.0 — Initial release.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.python-pack".into(),
            name: "Python Language Pack".into(),
            publisher: "WinInfer Community".into(),
            version: "1.4.0".into(),
            category: ExtCategory::Languages,
            description: "Python highlighting & outline".into(),
            long_desc: "Adds highlighted Python triple-quoted strings, comments, keywords, and `def`/`class` outline extraction.".into(),
            downloads: "174k".into(),
            rating: "4.8".into(),
            builtin: false,
            icon: Icon::FileCode,
            features: vec!["Triple-quote multiline tokens".into(), "Function/class outline".into()],
            changelog: "v1.4.0 — Improved nested quote handling.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
        Extension {
            id: "wininfer.json-toml".into(),
            name: "JSON & TOML Tools".into(),
            publisher: "WinInfer Community".into(),
            version: "1.1.3".into(),
            category: ExtCategory::Languages,
            description: "Config syntax & JSON formatter".into(),
            long_desc: "Syntax support for Cargo.toml and JSON config files paired with instant JSON pretty-printing in Dev Tools.".into(),
            downloads: "118k".into(),
            rating: "4.8".into(),
            builtin: false,
            icon: Icon::FileSettings,
            features: vec!["JSON/TOML syntax colors".into(), "One-click format & minify".into()],
            changelog: "v1.1.3 — Initial marketplace release.".into(),
            custom_command: None,
            download_url: None,
            icon_url: None,
            icon_path: None,
            vsx_dir: None,
            verified: true,
            needs_js_host: false,
            contributed_themes: Vec::new(),
            contributed_languages: Vec::new(),
            contributed_snippets: 0,
            contributed_commands: Vec::new(),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_roundtrip_preserves_installed_and_disabled() {
        let mut inst = HashSet::new();
        inst.insert("a.one".to_string());
        inst.insert("b.two".to_string());
        let mut dis = HashSet::new();
        dis.insert("b.two".to_string());
        let raw = serialize_state(&inst, &dis);
        let (p_inst, p_dis) = parse_state(&raw);
        assert_eq!(p_inst, inst);
        assert_eq!(p_dis, dis);
    }

    #[test]
    fn manifest_parser_reads_valid_local_extension() {
        let txt = "\
# comment
id=local.demo
name=Demo Tool
publisher=Me
version=1.2.3
category=git
description=My local tool
command=cargo test
";
        let ext = parse_manifest(txt).expect("valid manifest");
        assert_eq!(ext.id, "local.demo");
        assert_eq!(ext.name, "Demo Tool");
        assert_eq!(ext.category, ExtCategory::Git);
        assert_eq!(ext.custom_command.as_deref(), Some("cargo test"));
    }

    #[test]
    fn search_filter_matches_name_category_and_description() {
        let cat = builtin_catalog();
        let theme_hits: Vec<_> = cat.iter().filter(|e| e.matches("ocean")).collect();
        assert_eq!(theme_hits.len(), 1);
        assert_eq!(theme_hits[0].id, "wininfer.theme-lagoon");
    }
}
