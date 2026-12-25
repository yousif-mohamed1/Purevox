//! The Voice Lab window.
use crate::{player::Player, session::{self, Job, Session, State}, store};
use eframe::egui::{self, *};
use std::{path::{Path, PathBuf}, sync::{atomic::Ordering::Relaxed, mpsc, Arc}, time::{Duration, Instant}};
use voice_lab::{live::{Heard, Voice}, analyse, dsp::SR, render, save_wav, Analysis, Settings};

const BG: Color32 = Color32::from_rgb(0x1C, 0x1E, 0x24);
const PANEL: Color32 = Color32::from_rgb(0x26, 0x29, 0x31);
const BUTTON: Color32 = Color32::from_rgb(0x35, 0x39, 0x45);
const HOVER: Color32 = Color32::from_rgb(0x41, 0x46, 0x54);
const TRACK: Color32 = Color32::from_rgb(0x47, 0x4C, 0x57);
const INK: Color32 = Color32::from_rgb(0xF2, 0xEF, 0xEA);
const MUTED: Color32 = Color32::from_rgb(0xA9, 0xAD, 0xB8);
const ACCENT: Color32 = Color32::from_rgb(0xE9, 0xA1, 0x5B);
const OTHER: Color32 = Color32::from_rgb(0x6E, 0x8F, 0xB8);
const TYPES: &[&str] = &["mp3", "wav", "ogg", "opus", "oga", "m4a", "aac", "flac", "mp4", "m4v", "mov", "mkv", "webm", "mka"];

enum Msg {
    Progress(f64, String),
    Analysed(anyhow::Result<Analysis>),
    Rendered(anyhow::Result<(Vec<f32>, Vec<f32>)>, Settings),
}

#[derive(Clone, Copy, PartialEq)]
enum Take {
    Original,
    Clean,
    Deep,
}

/// One bar of the waveform: height 0..1 and colour.
type Bar = (f32, Color32);

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Live,
    Recording,
}

/// What the microphone is being used for.
#[derive(Clone, Copy, PartialEq)]
enum Task {
    Live,
    Learn,
    LearnOther,
    Test,
}

struct App {
    tab: Tab,
    mics: Vec<String>,
    outs: Vec<String>,
    mic: String,
    out: String,
    monitor: bool,
    voice: Option<(Voice, String)>, // and the microphone it was learned with
    resume: bool, // go back to live once learning is done
    session: Option<Session>,
    task: Task,
    saved: Settings,
    path: Option<PathBuf>,
    analysis: Option<Arc<Analysis>>,
    takes: Option<[Arc<Vec<f32>>; 3]>,
    take: Take,
    settings: Settings,
    rendered: Option<Settings>,
    changed: Option<Instant>,
    busy: bool,
    progress: Option<f64>,
    status: String,
    error: Option<String>,
    bars: Vec<Bar>,
    player: Player,
    tx: mpsc::Sender<Msg>,
    rx: mpsc::Receiver<Msg>,
}

pub fn run(open: Option<PathBuf>) -> anyhow::Result<()> {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap_or_default();
    let options = eframe::NativeOptions {
        viewport: {
            let v = ViewportBuilder::default().with_inner_size([980.0, 690.0]).with_min_inner_size([820.0, 620.0]).with_icon(icon);
            // Automated checks open the window behind everything, without taking focus.
            if std::env::var_os("VOICELAB_OFFSCREEN").is_some() { v.with_active(false).with_window_level(WindowLevel::AlwaysOnBottom) } else { v }
        },
        ..Default::default()
    };
    eframe::run_native("Voice Lab", options, Box::new(|cc| {
        style(&cc.egui_ctx);
        let mut app = App::new();
        if let Some(p) = open {
            app.tab = Tab::Recording;
            app.open(&cc.egui_ctx, p);
        }
        Ok(Box::new(app))
    }))
    .map_err(|e| anyhow::anyhow!("{e}"))
}

fn style(ctx: &Context) {
    // Windows' own typeface; egui's built-in font stays as the fallback.
    let mut fonts = FontDefinitions::default();
    for (name, file) in [("semibold", "seguisb.ttf"), ("regular", "segoeui.ttf")] {
        let dir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".into());
        if let Ok(b) = std::fs::read(Path::new(&dir).join("Fonts").join(file)) {
            fonts.font_data.insert(name.into(), Arc::new(FontData::from_owned(b)));
        }
    }
    let base = fonts.families[&FontFamily::Proportional].clone();
    for (family, name) in [(FontFamily::Proportional, "regular"), (FontFamily::Name("semibold".into()), "semibold")] {
        let mut list = base.clone();
        if fonts.font_data.contains_key(name) {
            list.insert(0, name.into());
        }
        fonts.families.insert(family, list);
    }
    ctx.set_fonts(fonts);
    ctx.set_theme(Theme::Dark);
    ctx.all_styles_mut(|s| {
        for (t, size) in [(TextStyle::Body, 14.5), (TextStyle::Button, 14.5), (TextStyle::Small, 12.5)] {
            s.text_styles.insert(t, FontId::proportional(size));
        }
        s.spacing.item_spacing = vec2(10.0, 10.0);
        s.spacing.button_padding = vec2(16.0, 9.0);
        s.spacing.icon_width = 18.0;
        s.spacing.icon_spacing = 9.0;
        let v = &mut s.visuals;
        v.panel_fill = BG;
        v.window_fill = PANEL;
        v.override_text_color = None;
        v.selection.bg_fill = ACCENT;
        v.selection.stroke = Stroke::new(1.0, BG);
        v.slider_trailing_fill = true;
        for (w, fill) in [(&mut v.widgets.inactive, BUTTON), (&mut v.widgets.hovered, HOVER), (&mut v.widgets.active, HOVER)] {
            w.bg_fill = fill;
            w.weak_bg_fill = fill;
            w.fg_stroke = Stroke::new(1.5, INK);
            w.bg_stroke = Stroke::NONE;
            w.corner_radius = CornerRadius::same(7);
            w.expansion = 0.0;
        }
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, INK);
    });
}

fn semibold(text: &str, size: f32) -> RichText {
    RichText::new(text).font(FontId::new(size, FontFamily::Name("semibold".into())))
}

fn slider(ui: &mut Ui, name: &str, tip: &str, v: &mut f64, range: std::ops::RangeInclusive<f64>, step: f64, show: impl Fn(f64) -> String) {
    ui.horizontal(|ui| {
        ui.label(name);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| ui.label(semibold(&show(*v), 14.5).color(ACCENT)));
    });
    ui.scope(|ui| {
        ui.spacing_mut().slider_width = ui.available_width();
        ui.spacing_mut().slider_rail_height = 4.0;
        ui.spacing_mut().interact_size.y = 16.0;
        ui.visuals_mut().widgets.inactive.bg_fill = TRACK;
        let (lo, hi) = (*range.start(), *range.end());
        let r = ui.add(Slider::new(v, range).step_by(step).show_value(false)).on_hover_text(tip);
        // A solid handle over egui's outlined one, so it stands out on the dark panel.
        let half = r.rect.height() / 2.5;
        let x = lerp(r.rect.left() + half..=r.rect.right() - half, ((*v - lo) / (hi - lo)) as f32);
        ui.painter().circle_filled(pos2(x, r.rect.center().y), 8.5, if r.has_focus() { ACCENT } else { INK });
    });
}

impl App {
    fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let (settings, mic, out) = store::load();
        let mut app = Self {
            tab: Tab::Live, mics: vec![], outs: vec![], mic, out, monitor: false, voice: store::load_voice(), resume: false, session: None, task: Task::Live, saved: settings,
            path: None, analysis: None, takes: None, take: Take::Deep, settings, rendered: None,
            changed: None, busy: false, progress: None, status: "Everything runs on this computer.".into(), error: None,
            bars: vec![], player: Player::default(), tx, rx,
        };
        app.find_devices();
        app
    }

    fn find_devices(&mut self) {
        (self.mics, self.outs) = session::devices();
        if !self.mics.contains(&self.mic) && !self.mic.starts_with("file:") {
            self.mic = self.mics.first().cloned().unwrap_or_default();
        }
        if !self.outs.contains(&self.out) {
            // Never default to speakers: the microphone would hear them and howl.
            self.out = self.outs.iter().find(|o| o.starts_with("CABLE Input")).cloned().unwrap_or_default();
        }
    }

    fn start(&mut self, ctx: &Context, task: Task) {
        self.resume = matches!(task, Task::Learn | Task::LearnOther) && self.session.is_some() && (self.task == Task::Live || self.resume);
        self.session = None;
        self.player.stop();
        if self.mic.is_empty() {
            self.error = Some("No microphone found.".into());
            return;
        }
        if task == Task::Live && self.out.is_empty() {
            self.error = Some("Choose where to send your voice. For Discord you need a virtual cable, such as the free VB-CABLE from vb-audio.com.".into());
            return;
        }
        // Loudness only means something on the microphone it was measured with.
        let voice = self.voice.clone().map(|(v, mic)| Voice { level: v.level.filter(|_| mic == self.mic), ..v });
        let job = match task {
            Task::Live => Job::Live { output: self.out.clone(), voice },
            Task::Test => Job::Test { voice },
            _ => Job::Learn,
        };
        let c = ctx.clone();
        self.task = task;
        self.session = Some(Session::start(self.mic.clone(), job, self.settings, self.monitor, move || c.request_repaint()));
        store::save(&self.settings, &self.mic, &self.out);
    }

    /// Collect results from the live thread and pass it the current settings.
    fn poll_live(&mut self, ctx: &Context) {
        let Some(s) = &self.session else { return };
        *s.shared.settings.lock().unwrap() = self.settings;
        s.shared.monitor.store(self.monitor, Relaxed);
        let state = std::mem::replace(&mut *s.shared.state.lock().unwrap(), State::Running);
        let done = match state {
            State::Tested { mic, result } => {
                self.session = None;
                store::save_test(&mic, &result);
                self.player.set_take(Arc::new(result));
                self.player.seek(0);
                if let Err(e) = self.player.play() {
                    self.error = Some(e.to_string());
                }
                return;
            }
            State::Learned(v) => Some(Ok(v)),
            State::Failed(e) => Some(Err(e)),
            other => {
                // Still going. Put the state back unless the live thread has just written a newer one.
                let mut now = s.shared.state.lock().unwrap();
                if matches!(*now, State::Running) {
                    *now = other;
                }
                None
            }
        };
        match done {
            Some(Ok(new)) if self.task == Task::LearnOther => {
                (self.session, self.task) = (None, Task::Live);
                if let Err(e) = store::save_rival(Some(&new.print)) {
                    self.error = Some(format!("The voice was learned, but could not be saved: {e}"));
                }
                if let Some((v, _)) = &mut self.voice {
                    v.rival = Some(new.print);
                }
                if self.resume {
                    self.start(ctx, Task::Live);
                }
            }
            Some(Ok(mut v)) => {
                v.rival = self.voice.take().and_then(|(old, _)| old.rival);
                if let Err(e) = store::save_voice(&v, &self.mic) {
                    self.error = Some(format!("Your voice was learned, but could not be saved: {e}"));
                }
                (self.voice, self.session, self.task, self.settings.only_main) = (Some((v, self.mic.clone())), None, Task::Live, true);
                if self.resume {
                    self.start(ctx, Task::Live);
                }
            }
            Some(Err(e)) => (self.error, self.session, self.task) = (Some(e), None, Task::Live),
            None => {}
        }
    }

    fn live(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let panel = Frame::new().fill(PANEL).corner_radius(10).inner_margin(Margin::symmetric(18, 14));
        let height = (ui.available_height() - 452.0).max(80.0);
        let (mut text, mut color) = (String::from("Off"), MUTED);
        panel.show(ui, |ui| {
            let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::hover());
            let p = ui.painter_at(r);
            if let Some(s) = &self.session {
                let h = s.shared.history.lock().unwrap();
                let n = (r.width() / 5.0) as usize; // each bar is 50 ms, newest on the right
                let blocks: Vec<_> = h.iter().copied().collect();
                for (i, b) in blocks.rchunks(5).take(n).enumerate() {
                    let v = b.iter().fold(0f32, |m, x| m.max(x.0)).sqrt().min(1.0);
                    let c = if b.iter().any(|x| x.1 == Heard::Other) { OTHER } else if b.iter().any(|x| x.1 == Heard::You) { ACCENT } else { TRACK };
                    let at = pos2(r.right() - (i as f32 + 0.5) * 5.0, r.center().y);
                    p.rect_filled(Rect::from_center_size(at, vec2(3.0, (v * (r.height() - 8.0)).max(2.0))), 1.5, c);
                }
                (text, color) = match &*s.shared.state.lock().unwrap() {
                    State::Learning(f) => (format!("{}: {:.0}%", if self.task == Task::Learn { "Learning your voice" } else { "Learning their voice" }, f * 100.0), ACCENT),
                    State::Testing(f) => (format!("Recording a test: {:.0} s left", (15.0 * (1.0 - f)).ceil()), ACCENT),
                    State::Running => (format!("Live, about {} ms delay", s.shared.delay_ms.load(Relaxed)), ACCENT),
                    _ => ("Starting...".into(), MUTED),
                };
            } else {
                let playing = self.player.playing();
                if playing {
                    (text, color) = ("Playing your test".into(), ACCENT);
                }
                let hint = if playing { "This is what others would hear" } else { "Press Start, then talk" };
                p.text(r.center(), Align2::CENTER_CENTER, hint, FontId::proportional(14.5), MUTED);
            }
            ui.horizontal(|ui| {
                legend(ui, &[(ACCENT, "You"), (OTHER, "Someone else, muted"), (TRACK, "Noise, removed")]);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| ui.label(RichText::new(text).color(color)));
            });
        });
        ui.add_space(6.0);

        let running = self.session.is_some();
        let before = (self.mic.clone(), self.out.clone());
        ui.horizontal(|ui| {
            let b = if running { Button::new(semibold("Stop", 14.5)) } else { Button::new(semibold("Start", 14.5).color(BG)).fill(ACCENT) };
            if ui.add(b.min_size(vec2(96.0, 0.0))).clicked() {
                if running {
                    (self.session, self.task) = (None, Task::Live);
                } else {
                    self.find_devices();
                    self.start(&ctx, Task::Live);
                }
            }
            let playing = !running && self.player.playing();
            let t = ui.add_enabled(!running, Button::new(if playing { "Stop test" } else { "Test" }).min_size(vec2(84.0, 0.0)))
                .on_hover_text("Records you for 15 seconds, then plays what others would hear. The recording stays on this PC.");
            if t.clicked() {
                if playing {
                    self.player.stop();
                } else {
                    self.start(&ctx, Task::Test);
                }
            }
            ui.add_space(8.0);
            let w = (ui.available_width() - 322.0) / 2.0;
            for (label, id, list, v) in [("Microphone", "mic", &self.mics, &mut self.mic), ("Send to", "out", &self.outs, &mut self.out)] {
                let l = ui.label(RichText::new(label).color(MUTED));
                let shown = shorten(ui, if v.is_empty() { "Choose a device" } else { v.as_str() }, w - 56.0);
                ComboBox::from_id_salt(id).width(w).selected_text(shown).show_ui(ui, |ui| {
                    for d in list {
                        ui.selectable_value(v, d.clone(), d);
                    }
                }).response.labelled_by(l.id);
            }
            check(ui, &mut self.monitor, "Hear myself", "Plays your changed voice in your headphones. It arrives a moment late, so it sounds like an echo to you, not to others");
        });
        if running && before != (self.mic.clone(), self.out.clone()) {
            self.start(&ctx, self.task);
        }
        let tip = if self.out.starts_with("CABLE Input") {
            "In Discord: Settings, Voice & Video, set Input Device to CABLE Output and turn off noise suppression."
        } else if self.out.is_empty() {
            "Discord needs a virtual cable to receive this voice. Install the free VB-CABLE from vb-audio.com, then restart Voice Lab."
        } else {
            "This device is not a virtual cable, so other apps can't use it as a microphone."
        };
        let warn = match &self.voice {
            _ if running && self.task == Task::Learn => Some("Talk normally until this reaches 100%. Everyone else should stay quiet."),
            _ if running && self.task == Task::LearnOther => Some("Now stay quiet, and let the other person talk from where they usually are."),
            _ if running && self.task == Task::Test => Some("Talk for a few seconds, then stay quiet while the other person talks."),
            _ if running && self.monitor => Some("Hear myself plays your voice a moment late. That echo is only for you; use Test to hear what others get."),
            None => Some("Everyone near you is still heard. Click Learn my voice and talk alone for about 10 seconds."),
            Some((_, mic)) if *mic != self.mic => Some("You learned your voice on another microphone. Click Learn again, so quieter people can be muted."),
            _ => None,
        };
        ui.label(RichText::new(warn.unwrap_or(tip)).color(if warn.is_some() { ACCENT } else { MUTED }));
        ui.add_space(2.0);
        self.controls(ui, true);
        if self.session.is_some() || self.player.playing() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }

    fn open(&mut self, ctx: &Context, path: PathBuf) {
        if self.busy {
            self.status = "Still working. Try again in a moment.".into();
            return;
        }
        self.player.stop();
        self.player.seek(0);
        (self.analysis, self.takes, self.rendered, self.bars) = (None, None, None, vec![]);
        (self.busy, self.progress, self.status) = (true, Some(0.0), "Opening recording...".into());
        self.path = Some(path.clone());
        let (tx, ctx) = (self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let report = |p: f64, t: &str| {
                let _ = tx.send(Msg::Progress(p, format!("{t}...")));
                ctx.request_repaint();
            };
            // A crash inside a decoder or model must not leave the window waiting forever.
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| analyse(&path, &report)))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("This recording could not be processed.")));
            let _ = tx.send(Msg::Analysed(r));
            ctx.request_repaint();
        });
    }

    fn start_render(&mut self, ctx: &Context) {
        let Some(a) = self.analysis.clone() else { return };
        (self.busy, self.changed) = (true, None);
        (self.progress, self.status) = (Some(0.96), "Shaping the voice...".into());
        let (tx, ctx, s) = (self.tx.clone(), ctx.clone(), self.settings);
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| render(&a, &s)))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("The voice could not be shaped with these settings.")));
            let _ = tx.send(Msg::Rendered(r, s));
            ctx.request_repaint();
        });
    }

    fn receive(&mut self, ctx: &Context) {
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Progress(p, t) => (self.progress, self.status) = (Some(p), t),
                Msg::Analysed(Ok(a)) => {
                    self.analysis = Some(Arc::new(a));
                    self.start_render(ctx);
                }
                Msg::Rendered(Ok((clean, deep)), s) => {
                    let a = self.analysis.as_ref().unwrap();
                    let (main, other) = a.masks(s.strictness);
                    let secs = |m: &[bool]| m.iter().filter(|v| **v).count() as f64 / 100.0;
                    self.status = format!("Main speaker {:.0} s, other people {:.0} s", secs(&main), secs(&other));
                    self.bars = bars(&a.original, &main, &other);
                    let original = match &self.takes {
                        Some(t) => t[0].clone(),
                        None => Arc::new(a.original.clone()),
                    };
                    self.takes = Some([original, Arc::new(clean), Arc::new(deep)]);
                    (self.busy, self.progress, self.rendered) = (false, None, Some(s));
                    self.select(self.take);
                }
                Msg::Analysed(Err(e)) => self.fail(e),
                Msg::Rendered(Err(e), s) => {
                    self.rendered = Some(s);
                    self.fail(e)
                }
            }
        }
    }

    fn fail(&mut self, e: anyhow::Error) {
        (self.busy, self.progress, self.status) = (false, None, "That didn't work.".into());
        self.error = Some(e.to_string());
    }

    fn select(&mut self, t: Take) {
        self.take = t;
        if let Some(k) = &self.takes {
            self.player.set_take(k[t as usize].clone());
        }
    }

    fn toggle_play(&mut self) {
        if self.player.playing() {
            self.player.stop();
        } else if let Err(e) = self.player.play() {
            self.error = Some(format!("Could not play sound: {e}"));
        }
    }

    fn save(&mut self, t: Take) {
        let (Some(k), Some(p)) = (&self.takes, &self.path) else { return };
        let kind = if t == Take::Deep { "deep" } else { "main" };
        let stem = p.file_stem().unwrap_or_default().to_string_lossy();
        let mut d = rfd::FileDialog::new().add_filter("WAV audio", &["wav"]).set_file_name(format!("{stem} - {kind} voice.wav"));
        if let Some(dir) = p.parent() {
            d = d.set_directory(dir);
        }
        if let Some(f) = d.save_file() {
            match save_wav(&f, &k[t as usize]) {
                Ok(()) => self.status = format!("Saved {}", f.file_name().unwrap_or_default().to_string_lossy()),
                Err(e) => self.error = Some(format!("Could not save: {e}")),
            }
        }
    }

    fn waveform(&mut self, ui: &mut Ui, height: f32) {
        let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), height), Sense::click_and_drag());
        let p = ui.painter_at(r);
        if self.bars.is_empty() {
            let text = if self.busy { "Listening to the recording..." } else { "Drop a recording here, or use Open recording" };
            p.text(r.center(), Align2::CENTER_CENTER, text, FontId::proportional(14.5), MUTED);
            return;
        }
        let n = (r.width() / 5.0) as usize;
        for i in 0..n {
            let g = &self.bars[i * self.bars.len() / n..((i + 1) * self.bars.len() / n).max(i * self.bars.len() / n + 1)];
            let &(h, c) = g.iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
            let at = pos2(r.left() + (i as f32 + 0.5) * r.width() / n as f32, r.center().y);
            p.rect_filled(Rect::from_center_size(at, vec2(3.0, (h * (r.height() - 12.0)).max(2.0))), 1.5, c);
        }
        let len = self.takes.as_ref().map_or(1, |t| t[0].len()).max(1);
        if let Some(m) = resp.interact_pointer_pos() {
            self.player.seek((((m.x - r.left()) / r.width()).clamp(0.0, 1.0) as f64 * len as f64) as usize);
        }
        let x = r.left() + self.player.pos() as f32 / len as f32 * r.width();
        p.rect_filled(Rect::from_center_size(pos2(x, r.center().y), vec2(1.6, r.height())), 0.0, INK);
    }

    fn draw(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let ready = self.takes.is_some();
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(semibold("Voice Lab", 24.0));
                let sub = match (self.tab, self.path.as_ref().and_then(|p| p.file_name())) {
                    (Tab::Live, _) => "Cleans and deepens your voice while you talk".into(),
                    (_, Some(n)) => n.to_string_lossy().into_owned(),
                    _ => String::from("Keeps the main speaker, removes the rest, deepens the voice"),
                };
                ui.label(RichText::new(sub).color(MUTED));
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let mut go = self.tab;
                for (t, name) in [(Tab::Recording, "Recording"), (Tab::Live, "Live microphone")] {
                    let b = if self.tab == t { Button::new(RichText::new(name).color(BG)).fill(INK) } else { Button::new(name) };
                    if ui.add(b).clicked() {
                        go = t;
                    }
                }
                if go != self.tab {
                    self.player.stop();
                    self.tab = go;
                }
                ui.add_space(12.0);
                if self.tab == Tab::Recording && ui.add_enabled(!self.busy, Button::new("Open recording")).clicked() {
                    if let Some(f) = rfd::FileDialog::new().add_filter("Audio and video", TYPES).add_filter("All files", &["*"]).pick_file() {
                        self.open(&ctx, f);
                    }
                }
            });
        });
        ui.add_space(6.0);
        if self.tab == Tab::Live {
            return self.live(ui);
        }

        let panel = Frame::new().fill(PANEL).corner_radius(10).inner_margin(Margin::symmetric(18, 14));
        let height = (ui.available_height() - 384.0).max(110.0);
        panel.show(ui, |ui| {
            self.waveform(ui, height);
            ui.horizontal(|ui| {
                legend(ui, &[(ACCENT, "Main speaker"), (OTHER, "Other people"), (TRACK, "No speech")]);
                if let Some(t) = &self.takes {
                    let m = |s: usize| format!("{}:{:02}", s / SR / 60, s / SR % 60);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(RichText::new(format!("{} / {}", m(self.player.pos()), m(t[0].len()))).color(MUTED))
                    });
                }
            });
        });
        ui.add_space(6.0);

        ui.add_enabled_ui(ready, |ui| {
            ui.horizontal(|ui| {
                let label = if self.player.playing() { "Pause" } else { "Play" };
                if ui.add(Button::new(label).min_size(vec2(84.0, 0.0))).clicked() {
                    self.toggle_play();
                }
                ui.add_space(12.0);
                for (t, name) in [(Take::Original, "Original"), (Take::Clean, "Main voice"), (Take::Deep, "Deep voice")] {
                    let on = ready && self.take == t;
                    let b = if on { Button::new(RichText::new(name).color(BG)).fill(INK) } else { Button::new(name) };
                    if ui.add(b.selected(false)).clicked() {
                        self.select(t);
                    }
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.add(Button::new(semibold("Save deep voice", 14.5).color(BG)).fill(ACCENT)).clicked() {
                        self.save(Take::Deep);
                    }
                    if ui.button("Save main voice").clicked() {
                        self.save(Take::Clean);
                    }
                });
            });
        });
        ui.add_space(6.0);

        self.controls(ui, ready);
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new(&self.status).color(MUTED));
            if let Some(p) = self.progress {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.add(ProgressBar::new(p as f32).desired_width(260.0).desired_height(6.0).fill(ACCENT))
                });
            }
        });

        // Re-render shortly after the last change.
        if ready && self.rendered != Some(self.settings) {
            if ui.input(|i| i.pointer.any_down()) || self.changed.is_none() {
                self.changed = Some(Instant::now());
            }
            if !self.busy && self.changed.is_some_and(|t| t.elapsed() > Duration::from_millis(250)) {
                self.start_render(&ctx);
            }
            ctx.request_repaint_after(Duration::from_millis(60));
        }
        let space = ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Space));
        if space && ready && self.error.is_none() {
            self.toggle_play();
        }
    }
}

impl App {
    /// The sliders and switches both tabs share.
    fn controls(&mut self, ui: &mut Ui, enabled: bool) {
        let live = self.tab == Tab::Live;
        let known = self.voice.is_some();
        let rival = self.voice.as_ref().is_some_and(|v| v.0.rival.is_some());
        let learning = self.session.is_some() && matches!(self.task, Task::Learn | Task::LearnOther);
        let (mut learn, mut forget) = (None, false);
        let s = &mut self.settings;
        Frame::new().fill(PANEL).corner_radius(10).inner_margin(Margin::symmetric(18, 14)).show(ui, |ui| {
            ui.add_enabled_ui(enabled, |ui| {
                ui.spacing_mut().item_spacing.x = 40.0;
                ui.columns(2, |c| {
                    c.iter_mut().for_each(|u| u.spacing_mut().item_spacing.x = 10.0);
                    let ui = &mut c[0];
                    ui.label(semibold("Deep voice", 15.5));
                    slider(ui, "Pitch drop", "How much lower the voice goes", &mut s.semitones, 0.0..=8.0, 0.1, |v| format!("{v:.1} semitones"));
                    let mut body = (100.0 / s.formant - 100.0).round();
                    if !live { // live, body size follows the pitch, which sounds more natural
                        slider(ui, "Body size", "Makes the speaker sound physically bigger", &mut body, 0.0..=25.0, 1.0,
                           |v| if v == 0.0 { "Unchanged".into() } else { format!("{v:.0}% larger") });
                    }
                    s.formant = 100.0 / (100.0 + body);
                    let mut warm = s.aura * 100.0;
                    slider(ui, "Chest warmth", "100% is the tuning guide's setting", &mut warm, 0.0..=200.0, 5.0, |v| format!("{v:.0}%"));
                    s.aura = warm / 100.0;
                    let ui = &mut c[1];
                    ui.label(semibold("Isolation", 15.5));
                    let mut strict = s.strictness * 100.0;
                    slider(ui, "Strictness", "Raise it if other people are still heard; lower it if words go missing", &mut strict, 10.0..=70.0, 1.0,
                           |v| format!("{v:.0}%"));
                    s.strictness = strict / 100.0;
                    if live {
                        let mut near = s.near * 100.0;
                        ui.add_enabled_ui(known && s.only_main, |ui| {
                            slider(ui, "Closeness", "Mutes anyone quieter than you. Raise it if they are still heard; lower it if your own words go missing",
                                   &mut near, 0.0..=100.0, 5.0, |v| if v == 0.0 { "Off".into() } else { format!("{v:.0}%") });
                        });
                        s.near = near / 100.0;
                    }
                    ui.add_space(4.0);
                    if live {
                        ui.horizontal(|ui| {
                            ui.add_enabled_ui(known, |ui| {
                                let mut on = s.only_main && known;
                                if check(ui, &mut on, "Only let my voice through", "Quieter people are muted at once, others after about 2 seconds of talking") {
                                    s.only_main = on;
                                }
                            });
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().button_padding = vec2(12.0, 5.0);
                                let t = if learning { "Listening..." } else if known { "Learn again" } else { "Learn my voice" };
                                let b = if known || learning { Button::new(t) } else { Button::new(RichText::new(t).color(BG)).fill(ACCENT) };
                                if ui.add_enabled(!learning, b).on_hover_text("Talk normally for about 10 seconds, alone").clicked() {
                                    learn = Some(Task::Learn);
                                }
                            });
                        });
                    } else {
                        check(ui, &mut s.only_main, "Remove other people", "Keeps only the person who talks the most");
                    }
                    ui.horizontal(|ui| {
                        check(ui, &mut s.gate, "Cut quiet chatter", "Mutes quiet sounds between your sentences");
                        if live {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().button_padding = vec2(12.0, 5.0);
                                let t = if rival { "Forget other person" } else { "Learn someone to mute" };
                                let b = ui.add_enabled(known && !learning, Button::new(t))
                                    .on_hover_text("Teaches the app a voice near you, such as family, so it can tell the two of you apart");
                                if b.clicked() {
                                    if rival { forget = true } else { learn = Some(Task::LearnOther) }
                                }
                            });
                        }
                    });
                });
            });
        });
        if forget {
            if let Err(e) = store::save_rival(None) {
                self.error = Some(e.to_string());
            }
            if let Some((v, _)) = &mut self.voice {
                v.rival = None;
            }
        }
        // A running session picks up the change by restarting.
        if let Some(task) = learn.or((forget && self.session.is_some()).then_some(Task::Live)) {
            let ctx = ui.ctx().clone();
            self.start(&ctx, task);
        }
    }
}

/// Cut a long device name so it fits in `width`.
fn shorten(ui: &Ui, text: &str, width: f32) -> String {
    let fits = |t: &str| ui.painter().layout_no_wrap(t.into(), TextStyle::Button.resolve(ui.style()), INK).size().x <= width;
    if fits(text) {
        return text.into();
    }
    let mut n = text.chars().count();
    loop {
        n = n.saturating_sub(1);
        let t = format!("{}...", text.chars().take(n).collect::<String>().trim_end());
        if n == 0 || fits(&t) {
            return t;
        }
    }
}

fn legend(ui: &mut Ui, items: &[(Color32, &str)]) {
    for (c, t) in items {
        let (r, _) = ui.allocate_exact_size(vec2(11.0, 11.0), Sense::hover());
        ui.painter().rect_filled(r, 2.0, *c);
        ui.label(RichText::new(*t).color(MUTED));
        ui.add_space(8.0);
    }
}

/// Checkbox that is clearly filled when on. Returns true when clicked.
fn check(ui: &mut Ui, v: &mut bool, text: &str, tip: &str) -> bool {
    ui.scope(|ui| {
        let w = &mut ui.visuals_mut().widgets;
        for k in [&mut w.inactive, &mut w.hovered, &mut w.active] {
            k.corner_radius = CornerRadius::same(4);
            k.bg_fill = if *v { ACCENT } else { BG };
            k.bg_stroke = Stroke::new(1.0, if *v { ACCENT } else { MUTED });
            k.fg_stroke = Stroke::new(2.0, if *v { BG } else { INK });
        }
        ui.checkbox(v, RichText::new(text).color(INK)).on_hover_text(tip).clicked()
    }).inner
}

/// Peak and speaker colour for each of 2000 slices of the recording.
fn bars(x: &[f32], main: &[bool], other: &[bool]) -> Vec<Bar> {
    let n = 2000.min(x.len());
    let share = |m: &[bool], i: usize| {
        let (a, b) = (i * m.len() / n, ((i + 1) * m.len() / n).max(i * m.len() / n + 1));
        m[a..b].iter().filter(|v| **v).count() as f32 / (b - a) as f32
    };
    let peaks: Vec<f32> = (0..n).map(|i| x[i * x.len() / n..(i + 1) * x.len() / n].iter().fold(0f32, |m, v| m.max(v.abs()))).collect();
    let top = peaks.iter().fold(1e-6f32, |m, v| m.max(*v));
    peaks.iter().enumerate()
        .map(|(i, p)| {
            let (m, o) = (share(main, i), share(other, i));
            ((p / top).sqrt(), if m >= o.max(0.2) { ACCENT } else if o >= 0.2 { OTHER } else { TRACK })
        })
        .collect()
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.receive(&ctx);
        self.poll_live(&ctx);
        if self.saved != self.settings && !ui.input(|i| i.pointer.any_down()) {
            self.saved = self.settings;
            store::save(&self.settings, &self.mic, &self.out);
        }
        if let Some(f) = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf())) {
            self.tab = Tab::Recording;
            self.open(&ctx, f);
        }
        Frame::new().fill(BG).inner_margin(Margin::symmetric(26, 20)).show(ui, |ui| self.draw(ui));
        if let Some(e) = self.error.clone() {
            let close = egui::Modal::new(Id::unique("error")).show(&ctx, |ui| {
                ui.set_max_width(380.0);
                ui.label(semibold("Something went wrong", 16.0));
                ui.label(e);
                ui.button("OK").clicked()
            });
            if close.inner || close.should_close() {
                self.error = None;
            }
        }
        if self.player.playing() {
            ctx.request_repaint_after(Duration::from_millis(30));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rig {
        ctx: Context,
        app: App,
        time: f64,
    }
    impl Rig {
        fn new() -> Self {
            let d = std::env::temp_dir().join(format!("voicelab-test-{:?}", std::thread::current().id()));
            std::env::set_var("VOICELAB_DATA", d);
            let ctx = Context::default();
            style(&ctx);
            let mut app = App::new();
            // Devices that don't exist: sessions start, but never touch real sound hardware.
            (app.mic, app.out, app.settings) = ("file:none".into(), "none".into(), Settings::default());
            let mut r = Self { ctx, app, time: 0.0 };
            (0..3).for_each(|_| { r.frame(vec![]); });
            r
        }
        fn frame(&mut self, events: Vec<Event>) -> Vec<(String, Rect)> {
            self.time += 0.05;
            let raw = RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(980.0, 690.0))), time: Some(self.time), events, ..Default::default() };
            let app = &mut self.app;
            let out = self.ctx.run_ui(raw, |ui| {
                Frame::new().inner_margin(Margin::symmetric(26, 20)).show(ui, |ui| app.draw(ui));
            });
            out.shapes.iter().filter_map(|s| match &s.shape {
                Shape::Text(t) => Some((t.galley.text().to_string(), t.visual_bounding_rect())),
                _ => None,
            }).collect()
        }
        fn mouse(&mut self, at: Pos2, down: bool) {
            self.frame(vec![Event::PointerMoved(at), Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: down, modifiers: Modifiers::NONE }]);
        }
        fn find(&mut self, text: &str) -> Rect {
            let t = self.frame(vec![]);
            t.iter().find(|x| x.0 == text).unwrap_or_else(|| panic!("no {text:?} in {t:?}")).1
        }
        fn click(&mut self, text: &str) {
            let p = self.find(text).center();
            self.mouse(p, true);
            self.mouse(p, false);
        }
    }

    #[test]
    fn every_click_counts_and_sliders_stay_put() {
        let mut r = Rig::new();
        for _ in 0..20 {
            r.click("Start");
            assert!(r.app.session.is_some());
            r.click("Stop");
            assert!(r.app.session.is_none());
        }
        assert!(r.app.settings == Settings::default());
        r.click("Recording");
        assert!(r.app.tab == Tab::Recording);
        r.click("Live microphone");
        assert!(r.app.tab == Tab::Live && r.app.settings == Settings::default());
    }

    #[test]
    fn says_clearly_when_your_voice_is_unknown() {
        let mut r = Rig::new();
        r.app.voice = None;
        assert!(r.frame(vec![]).iter().any(|t| t.0.starts_with("Everyone near you is still heard")));
        r.app.voice = Some((Voice { print: vec![0.0; 192], level: Some(-30.0), rival: None }, r.app.mic.clone()));
        assert!(!r.frame(vec![]).iter().any(|t| t.0.contains("Learn my voice") || t.0.contains("another microphone")));
        r.app.mic = "file:other".into();
        assert!(r.frame(vec![]).iter().any(|t| t.0.starts_with("You learned your voice on another")));
    }

    #[test]
    fn dragging_a_slider_changes_only_that_setting() {
        let mut r = Rig::new();
        let from = r.find("Pitch drop").left_center() + vec2(200.0, 29.0);
        r.mouse(from, true);
        r.frame(vec![Event::PointerMoved(from + vec2(150.0, 0.0))]);
        r.mouse(from + vec2(150.0, 0.0), false);
        let s = r.app.settings;
        assert!(s.semitones > 5.0, "{s:?}");
        assert!(Settings { semitones: 4.0, ..s } == Settings::default(), "{s:?}");
    }

    #[test]
    fn everything_fits_even_with_long_device_names() {
        let mut r = Rig::new();
        r.app.mic = "Microphone Array (Realtek High Definition Audio) with an extremely long name indeed".into();
        r.app.out = r.app.mic.clone();
        for (text, rect) in r.frame(vec![]) {
            assert!(rect.right() <= 960.0 && rect.bottom() <= 690.0, "{text:?} is cut off at {rect:?}");
        }
    }
}
