//! Runs the live chain between a microphone and one or two output devices.
use anyhow::{anyhow, bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::collections::VecDeque;
use std::sync::{atomic::{AtomicBool, AtomicU32, Ordering::Relaxed}, mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
use voice_lab::{dsp::SR, live::{Heard, LiveChain, Voice, BLOCK}, pitch::sample, Settings};

/// Sound kept ready for the output device, in samples (25 ms).
const TARGET: f64 = 1200.0;
const LEARN: usize = SR * 8;
const TEST: usize = SR * 15;

pub enum State {
    Starting,
    Running,
    Learning(f32),
    Learned(Voice),
    Testing(f32),
    Tested { mic: Vec<f32>, result: Vec<f32> },
    Failed(String),
}

pub struct Shared {
    pub settings: Mutex<Settings>,
    pub monitor: AtomicBool,
    pub state: Mutex<State>,
    pub history: Mutex<VecDeque<(f32, Heard)>>, // one per 10 ms, newest last
    pub delay_ms: AtomicU32,
    pub dropouts: AtomicU32,
    stop: AtomicBool,
}

pub struct Session {
    pub shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl Drop for Session {
    fn drop(&mut self) {
        self.shared.stop.store(true, Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub enum Job {
    Live { output: String, voice: Option<Voice> },
    Learn,
    /// Record for a few seconds and hand back what others would hear.
    Test { voice: Option<Voice> },
}

fn name(d: &cpal::Device) -> Option<String> {
    d.description().ok().map(|d| d.name().to_string())
}

/// (microphones, outputs). A virtual cable's own far end is not offered as a microphone.
pub fn devices() -> (Vec<String>, Vec<String>) {
    let h = cpal::default_host();
    let list = |i: Option<Vec<cpal::Device>>, first: Option<cpal::Device>| {
        let mut v: Vec<String> = i.unwrap_or_default().iter().filter_map(name).collect();
        if let Some(n) = first.as_ref().and_then(name) {
            v.sort_by_key(|x| *x != n); // the Windows default first
        }
        v.dedup();
        v
    };
    let mut mics = list(h.input_devices().ok().map(|d| d.collect()), h.default_input_device());
    mics.retain(|m| !m.starts_with("CABLE") && !m.starts_with("Stereo Mix"));
    (mics, list(h.output_devices().ok().map(|d| d.collect()), h.default_output_device()))
}

impl Session {
    pub fn start(mic: String, job: Job, settings: Settings, monitor: bool, wake: impl Fn() + Send + 'static) -> Self {
        let shared = Arc::new(Shared {
            settings: Mutex::new(settings), monitor: AtomicBool::new(monitor), state: Mutex::new(State::Starting),
            history: Mutex::new(VecDeque::new()), delay_ms: AtomicU32::new(0), dropouts: AtomicU32::new(0), stop: AtomicBool::new(false),
        });
        let s = shared.clone();
        let thread = std::thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&mic, job, &s)))
                .unwrap_or_else(|_| Err(anyhow!("The live voice stopped unexpectedly.")));
            if let Err(e) = r {
                *s.state.lock().unwrap() = State::Failed(e.to_string());
            }
            wake();
        });
        Self { shared, thread: Some(thread) }
    }
}

/// Ask Windows to run this thread ahead of games and browsers.
fn raise_priority() {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(h: isize, p: i32) -> i32;
    }
    unsafe { SetThreadPriority(GetCurrentThread(), 15) }; // time critical
}

type Fault = Arc<Mutex<Option<String>>>;

struct Ring {
    x: VecDeque<f32>,
    ready: bool,
    frac: f64,
    fill: f64,
}

/// An output device fed from a small queue. Playback speed is nudged by a fraction of a percent
/// so the queue stays level although the two devices' clocks differ slightly.
struct Output {
    ring: Arc<Mutex<Ring>>,
    _stream: cpal::Stream,
}
impl Output {
    fn open(dev: &cpal::Device, shared: &Arc<Shared>, fault: Option<Fault>) -> Result<Self> {
        let def = dev.default_output_config()?;
        let ring = Arc::new(Mutex::new(Ring { x: VecDeque::new(), ready: false, frac: 0.0, fill: TARGET }));
        let ch = def.channels() as usize;
        let ratio = SR as f64 / def.sample_rate() as f64;
        let (r, s) = (ring.clone(), shared.clone());
        let stream = dev.build_output_stream(
            def.config(),
            move |out: &mut [f32], _: &_| {
                let mut g = r.lock().unwrap();
                let g = &mut *g;
                g.ready |= g.x.len() as f64 >= TARGET;
                out.fill(0.0);
                if !g.ready {
                    return;
                }
                if g.x.len() as f64 > TARGET * 5.0 {
                    let cut = g.x.len() - TARGET as usize;
                    g.x.drain(..cut); // fell far behind: jump back to live
                    g.fill = TARGET;
                }
                g.fill += (g.x.len() as f64 - g.fill) * 0.02;
                let step = ratio * (1.0 + ((g.fill - TARGET) / TARGET * 0.004).clamp(-0.004, 0.004));
                let x = g.x.make_contiguous();
                let mut at = 1.0 + g.frac;
                for f in out.chunks_mut(ch) {
                    if at as usize + 2 >= x.len() {
                        g.ready = false; // ran dry: refill before continuing
                        s.dropouts.fetch_add(1, Relaxed);
                        break;
                    }
                    let v = sample(x, at) as f32;
                    f.iter_mut().take(2).for_each(|o| *o = v);
                    at += step;
                }
                let used = at as usize - 1;
                g.frac = at.fract();
                g.x.drain(..used.min(g.x.len()));
            },
            move |e| {
                if let Some(f) = &fault {
                    note(f, "output", &e);
                }
            },
            None,
        )?;
        stream.play()?;
        Ok(Self { ring, _stream: stream })
    }
    fn push(&self, y: &[f32]) {
        self.ring.lock().unwrap().x.extend(y);
    }
}

fn note(f: &Fault, what: &str, e: &cpal::Error) {
    if !matches!(e.kind(), cpal::ErrorKind::Xrun) {
        f.lock().unwrap().get_or_insert(format!("The {what} device stopped: {e}"));
    }
}

fn open_mic(wanted: &str, tx: mpsc::Sender<Vec<f32>>, fault: Fault) -> Result<(cpal::Stream, f64)> {
    let dev = cpal::default_host().input_devices()?.find(|d| name(d).as_deref() == Some(wanted))
        .with_context(|| format!("Microphone not found: {wanted}"))?;
    let def = dev.default_input_config().context("Could not open the microphone. Check Windows' microphone privacy setting.")?;
    let ch = def.channels() as usize;
    let s = dev.build_input_stream(
        def.config(),
        move |x: &[f32], _: &_| {
            let _ = tx.send(x.chunks(ch).map(|c| c.iter().sum::<f32>() / ch as f32).collect());
        },
        move |e| note(&fault, "microphone", &e),
        None,
    ).context("Could not open the microphone. Check Windows' microphone privacy setting.")?;
    s.play()?;
    Ok((s, def.sample_rate() as f64 / SR as f64))
}

/// Test hook: "file:<path>" plays a recording in real time in place of a microphone.
fn fake_mic(path: &str, tx: mpsc::Sender<Vec<f32>>) -> Result<()> {
    let x = voice_lab::decode::load(path.as_ref())?;
    std::thread::spawn(move || {
        let t = Instant::now();
        for (i, b) in x.chunks(BLOCK).enumerate() {
            std::thread::sleep((Duration::from_millis(10) * i as u32).saturating_sub(t.elapsed()));
            if tx.send(b.to_vec()).is_err() {
                return;
            }
        }
    });
    Ok(())
}

fn work(mic: &str, job: Job, sh: &Arc<Shared>) -> Result<()> {
    let voice = if let Job::Live { voice, .. } | Job::Test { voice } = &job { voice.clone() } else { None };
    let mut chain = LiveChain::new(voice)?;
    let fault: Fault = Default::default();
    let out = match &job {
        Job::Live { output, .. } => {
            let d = cpal::default_host().output_devices()?.find(|d| name(d).as_deref() == Some(output))
                .with_context(|| format!("Output not found: {output}"))?;
            Some(Output::open(&d, sh, Some(fault.clone())).with_context(|| format!("Could not open {output}. Another app may be using it."))?)
        }
        _ => None,
    };
    let (tx, rx) = mpsc::channel();
    let (_mic, step) = match mic.strip_prefix("file:") {
        Some(p) => { fake_mic(p, tx)?; (None, 1.0) }
        None => { let (s, r) = open_mic(mic, tx, fault.clone())?; (Some(s), r) }
    };
    if let Some(j) = chain.judge() {
        let s = sh.clone();
        std::thread::spawn(move || {
            while !s.stop.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(150));
                if s.settings.lock().unwrap().only_main {
                    let _ = j.check();
                }
            }
        });
    }
    raise_priority();
    *sh.state.lock().unwrap() = if out.is_some() { State::Running } else { State::Learning(0.0) };
    let mut monitor: Option<Output> = None;
    let mut monitor_failed = false;
    let (mut raw, mut at) = (vec![0f32; 3], 1.0f64); // microphone samples waiting, read position
    let mut speech: Vec<f32> = vec![];
    let mut result: Vec<f32> = vec![];
    let mut silent_since = Instant::now();
    while !sh.stop.load(Relaxed) {
        if let Some(e) = fault.lock().unwrap().take() {
            bail!(e);
        }
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(b) => { raw.extend(b); silent_since = Instant::now(); }
            Err(_) if silent_since.elapsed() > Duration::from_secs(4) => bail!("The microphone stopped sending sound."),
            Err(_) => continue,
        }
        while let Ok(b) = rx.try_recv() {
            raw.extend(b);
        }
        if raw.len() as f64 > SR as f64 * step * 0.3 {
            raw.drain(..raw.len() - (BLOCK as f64 * step) as usize * 2); // overloaded: skip to now
            at = 1.0;
            sh.dropouts.fetch_add(1, Relaxed);
        }
        while (at + BLOCK as f64 * step) as usize + 2 < raw.len() {
            let x: Vec<f32> = if step == 1.0 {
                let a = at as usize;
                raw[a..a + BLOCK].to_vec()
            } else {
                (0..BLOCK).map(|i| sample(&raw, at + i as f64 * step) as f32).collect()
            };
            at += BLOCK as f64 * step;
            let used = at as usize - 1;
            raw.drain(..used);
            at -= used as f64;

            let heard = if let Some(o) = &out {
                let s = *sh.settings.lock().unwrap();
                let (y, h) = chain.run(&x, &s)?;
                o.push(&y);
                if sh.monitor.load(Relaxed) {
                    if monitor.is_none() && !monitor_failed {
                        monitor = cpal::default_host().default_output_device().and_then(|d| Output::open(&d, sh, None).ok());
                        monitor_failed = monitor.is_none();
                    }
                    if let Some(m) = &monitor {
                        m.push(&y);
                    }
                } else {
                    (monitor, monitor_failed) = (None, false);
                }
                let ms = (LiveChain::DELAY as f64 + o.ring.lock().unwrap().fill) / SR as f64 * 1e3 + 20.0; // + device buffers
                sh.delay_ms.store(ms as u32, Relaxed);
                h
            } else if let Job::Test { .. } = job {
                let s = *sh.settings.lock().unwrap();
                let (y, h) = chain.run(&x, &s)?;
                speech.extend(&x);
                result.extend(y);
                let done = speech.len() >= TEST;
                *sh.state.lock().unwrap() = if done {
                    State::Tested { mic: std::mem::take(&mut speech), result: std::mem::take(&mut result) }
                } else {
                    State::Testing(speech.len() as f32 / TEST as f32)
                };
                if done {
                    return Ok(());
                }
                h
            } else {
                let (y, talking) = chain.clean(&x)?;
                if talking {
                    speech.extend(y);
                }
                *sh.state.lock().unwrap() = State::Learning(speech.len() as f32 / LEARN as f32);
                if speech.len() >= LEARN {
                    *sh.state.lock().unwrap() = State::Learned(Voice::learn(&speech)?);
                    return Ok(());
                }
                if talking { Heard::You } else { Heard::Nothing }
            };
            let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            let mut h = sh.history.lock().unwrap();
            h.push_back((peak, heard));
            if h.len() > 1000 {
                h.pop_front();
            }
        }
    }
    Ok(())
}
