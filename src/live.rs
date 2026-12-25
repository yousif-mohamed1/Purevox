//! The same steps as `render`, for live sound: 10 ms in, 10 ms out.
use crate::dsp::{aura_bands, db, undb, Biquad, Filter, CTRL, SR};
use crate::{pitch::Slower, room::Dry, speaker, Settings};
use anyhow::Result;
use df::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::{Array2, ArrayView2};
use std::sync::{atomic::{AtomicBool, AtomicU32, Ordering::Relaxed}, Arc, Mutex};

pub const BLOCK: usize = 480;
/// Speech the voice check looks at, and what it needs before it will judge.
const VOICE_WINDOW: usize = SR * 3 / 2;
const VOICE_MIN: usize = SR;

/// Level follower and smooth gain for one dynamics stage, stepping every millisecond.
struct Dyn {
    up: f64,
    down: f64,
    env: f64,
    gain: f64,
}
impl Dyn {
    fn new(attack_ms: f64, release_ms: f64) -> Self {
        Self { up: (-1.0 / attack_ms).exp(), down: (-1.0 / release_ms).exp(), env: 0.0, gain: 0.0 }
    }
    fn follow(&mut self, x: &[f32]) -> f64 {
        let v = (x.iter().map(|&s| (s as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
        let k = if v > self.env { self.up } else { self.down };
        self.env = k * self.env + (1.0 - k) * v;
        db(self.env)
    }
    /// Glide to a new gain in dB over this millisecond.
    fn glide(&mut self, x: &mut [f32], to: f64) {
        let (a, b) = (undb(self.gain), undb(to));
        let n = x.len() as f64;
        x.iter_mut().enumerate().for_each(|(i, v)| *v = (*v as f64 * (a + (b - a) * (i as f64 + 1.0) / n)) as f32);
        self.gain = to;
    }
}

struct Gate {
    det: Filter,
    dy: Dyn,
    open: bool,
    hold: i32,
}
impl Gate {
    fn new() -> Self {
        Self { det: Filter::new(&[Biquad::highpass(100.0, 0.707), Biquad::lowpass(6000.0, 0.707)]), dy: Dyn::new(4.0, 20.0), open: false, hold: 0 }
    }
    fn run(&mut self, x: &mut [f32], threshold: f64, floor: f64) {
        let d = self.det.run(x);
        for (c, d) in x.chunks_mut(CTRL).zip(d.chunks(CTRL)) {
            let e = self.dy.follow(d);
            if e > threshold || (self.open && e > threshold - 6.0) {
                (self.open, self.hold) = (true, 180);
            } else if self.hold > 0 {
                self.hold -= 1;
            } else {
                self.open = false;
            }
            let g = if self.open { (self.dy.gain - floor / 4.0).min(0.0) } else { (self.dy.gain + floor / 280.0).max(floor) };
            self.dy.glide(c, g);
        }
    }
}

/// Look-ahead limiter; adds 2 ms.
struct Limiter {
    x: Vec<f32>,
    need: Vec<f64>,
    low: Vec<f64>,
}
impl Limiter {
    const W: usize = 48;
    fn new() -> Self {
        Self { x: vec![0.0; 2 * Self::W], need: vec![1.0; 2 * Self::W], low: vec![1.0; 2 * Self::W] }
    }
    fn run(&mut self, x: &[f32]) -> Vec<f32> {
        // -2 dB on samples leaves room for peaks between them.
        let c = undb(-2.0);
        let w = 2 * Self::W;
        self.x.extend_from_slice(x);
        self.need.extend(x.iter().map(|v| (c / (v.abs() as f64).max(1e-9)).min(1.0)));
        for i in w..self.need.len() {
            self.low.push(self.need[i - w..=i].iter().copied().fold(1.0, f64::min));
        }
        let mut sum: f64 = self.low[..w].iter().sum();
        let out = (0..x.len())
            .map(|i| {
                sum += self.low[i + w];
                let g = sum / (w + 1) as f64;
                sum -= self.low[i];
                (self.x[i] as f64 * g).clamp(-c, c) as f32
            })
            .collect();
        for v in [&mut self.need, &mut self.low] {
            v.drain(..x.len());
        }
        self.x.drain(..x.len());
        out
    }
}

/// What the app knows about you.
#[derive(Clone)]
pub struct Voice {
    pub print: Vec<f32>,
    /// How loud you are at the microphone you learned with, in dB. None on another microphone.
    pub level: Option<f64>,
    /// Someone nearby to tell apart from you.
    pub rival: Option<Vec<f32>>,
}
impl Voice {
    /// `speech` is cleaned sound of you alone with the pauses removed.
    pub fn learn(speech: &[f32]) -> Result<Self> {
        let d: Vec<f64> = speech.chunks_exact(BLOCK).map(|b| 10.0 * power(b).max(1e-12).log10()).collect();
        Ok(Self { print: speaker::learn(speech)?, level: Some(crate::dsp::percentile(&d, 75.0)), rival: None })
    }
}

fn power(x: &[f32]) -> f64 {
    x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64
}

/// Closeness check: you are next to the microphone, so anyone else arrives quieter.
#[derive(Default)]
struct Near {
    power: f64,
    open: bool,
    hold: i32,
}
impl Near {
    /// `strength` 0..1 opens for sound down to 13..3 dB below your usual level.
    fn run(&mut self, x: &[f32], level: f64, strength: f64) -> bool {
        self.power += (power(x) - self.power) * 0.5;
        let over = 10.0 * self.power.max(1e-12).log10() - (level - 13.0 + 10.0 * strength);
        if over > 0.0 || (self.open && over > -2.0) {
            (self.open, self.hold) = (true, 60); // stay open 0.6 s, for quiet words and endings
        } else if self.hold > 0 {
            self.hold -= 1;
        } else {
            self.open = false;
        }
        self.open
    }
}

/// Checks in the background whether the person talking is the learned one.
#[derive(Clone)]
pub struct Judge {
    speech: Arc<Mutex<Vec<f32>>>, // latest speech, silences removed
    score: Arc<AtomicU32>,        // f32 bits; NaN = not sure yet
    print: Arc<Vec<f32>>,
    rival: Option<Arc<Vec<f32>>>,
    lead: Arc<AtomicU32>, // f32 bits: how much more it sounds like you than like the rival
    restart: Arc<AtomicBool>, // someone else may be talking now: forget earlier scores
    fresh: Arc<AtomicU32>, // 10 ms blocks of speech not yet checked
}
impl Judge {
    pub fn score(&self) -> Option<f64> {
        let s = f32::from_bits(self.score.load(Relaxed));
        (!s.is_nan()).then_some(s as f64)
    }
    fn lead(&self) -> Option<f64> {
        let s = f32::from_bits(self.lead.load(Relaxed));
        (!s.is_nan()).then_some(s as f64)
    }
    fn reset(&self) {
        self.speech.lock().unwrap().clear();
        self.lead.store(f32::NAN.to_bits(), Relaxed);
        self.score.store(f32::NAN.to_bits(), Relaxed);
    }
    /// Takes about 0.1-0.2 s, so it must run outside the audio thread.
    pub fn check(&self) -> Result<()> {
        // Rest while nobody talks, and look less often while it is clearly you.
        let sure = self.score().is_some_and(|s| s > 0.45) && self.lead().is_none_or(|l| l > 0.15);
        if self.fresh.load(Relaxed) < if sure { 50 } else { 20 } {
            return Ok(());
        }
        self.fresh.store(0, Relaxed);
        let mut s = self.speech.lock().unwrap().clone();
        if s.len() < if self.rival.is_some() { SR * 7 / 10 } else { VOICE_MIN } {
            return Ok(());
        }
        while s.len() < VOICE_WINDOW {
            s.extend_from_within(..(VOICE_WINDOW - s.len()).min(s.len())); // repeat a short piece to fill the window
        }
        let e = speaker::embed(&crate::dsp::resample(&s, SR, 16_000))?;
        let new = speaker::dot(&e, &self.print);
        let restart = self.restart.swap(false, Relaxed);
        let old = self.score().filter(|_| !restart).unwrap_or(new);
        if !self.speech.lock().unwrap().is_empty() {
            self.score.store(((0.4 * old + 0.6 * new) as f32).to_bits(), Relaxed);
            if let Some(r) = &self.rival {
                let new = new - speaker::dot(&e, r);
                self.lead.store(((0.3 * self.lead().filter(|_| !restart).unwrap_or(new) + 0.7 * new) as f32).to_bits(), Relaxed);
            }
        }
        Ok(())
    }
}

/// What happened in one block, for the display.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Heard {
    Nothing,
    You,
    Other,
}

pub struct LiveChain {
    df: DfTract,
    enh: Array2<f32>,
    loud: f64,  // how loud talking arrives from the microphone, dB
    boost: f64, // dB added before noise removal, and taken off again after it
    talking: bool,
    pre: Filter,
    trim: Dyn,
    level: f64, // speech power estimate
    heard_blocks: usize,
    peak: f64,
    quiet: usize,
    lock: Dyn,
    blocked: bool,
    judge: Option<Judge>,
    near: Near,
    near_level: Option<f64>,
    expander: Gate,
    gate: Gate,
    dry: Dry,
    shift: Slower,
    comp_sc: Filter,
    comp: Dyn,
    clarity: Filter,
    ess: Filter,
    deess: Dyn,
    aura: Filter,
    limiter: Limiter,
}

impl LiveChain {
    /// Delay added by the processing itself, in samples.
    pub const DELAY: usize = 1440 + Dry::DELAY + Slower::DELAY + 2 * Limiter::W;

    /// Without a learned voice everyone is let through.
    pub fn new(voice: Option<Voice>) -> Result<Self> {
        let near_level = voice.as_ref().and_then(|v| v.level);
        let p = RuntimeParams::default_with_ch(1).with_thresholds(-15.0, 35.0, 35.0);
        Ok(Self {
            df: DfTract::new(DfParams::default(), &p)?,
            enh: Array2::zeros((1, BLOCK)),
            loud: near_level.map_or(-40.0, |l| l + 6.0),
            boost: 0.0,
            talking: false,
            pre: Filter::new(&[Biquad::highpass(75.0, 0.5412), Biquad::highpass(75.0, 1.3066), Biquad::peak(363.0, -6.0, 1.4)]),
            trim: Dyn::new(1.0, 1.0),
            level: undb(near_level.unwrap_or(-30.0)).powi(2),
            heard_blocks: if near_level.is_some() { 100 } else { 0 },
            peak: undb(near_level.map_or(-50.0, |l| l + 3.0)),
            quiet: 0,
            lock: Dyn::new(1.0, 1.0),
            blocked: false,
            near: Near::default(),
            near_level,
            judge: voice.map(|v| Judge {
                speech: Default::default(), score: Arc::new(AtomicU32::new(f32::NAN.to_bits())), print: Arc::new(v.print), rival: v.rival.map(Arc::new), lead: Arc::new(AtomicU32::new(f32::NAN.to_bits())), fresh: Default::default(), restart: Default::default(),
            }),
            expander: Gate::new(),
            gate: Gate::new(),
            dry: Dry::new(),
            shift: Slower::new(),
            comp_sc: Filter::new(&[Biquad::highpass(100.0, 0.707)]),
            comp: Dyn::new(2.0, 120.0),
            clarity: Filter::new(&[Biquad::peak(3200.0, 1.5, 0.9)]),
            ess: Filter::new(&[Biquad::bandpass(7500.0, 3.5)]),
            deess: Dyn::new(1.0, 40.0),
            aura: Filter::new(&aura_bands(1.0)),
            limiter: Limiter::new(),
        })
    }

    pub fn judge(&self) -> Option<Judge> {
        self.judge.clone()
    }

    /// Noise removal only: (clean block, does it contain speech). Used while learning a voice.
    pub fn clean(&mut self, x: &[f32]) -> Result<(Vec<f32>, bool)> {
        // The noise remover expects a normal level: it mistakes a quiet, distant voice for noise and
        // deletes it. So bring talking to about -18 dB first. Follows louder sound at once, quieter slowly.
        let now = 10.0 * power(x).max(1e-12).log10();
        if now > self.loud {
            self.loud += 0.3 * (now - self.loud);
        } else if self.talking {
            self.loud -= 0.002;
        }
        let (from, to) = (undb(self.boost), undb((-18.0 - self.loud).clamp(-6.0, 40.0)));
        let x: Vec<f32> = x.iter().enumerate().map(|(i, v)| (*v as f64 * (from + (to - from) * (i + 1) as f64 / BLOCK as f64)) as f32).collect();
        self.boost = db(to);
        self.df.process(ArrayView2::from_shape((1, BLOCK), &x)?, self.enh.view_mut())?;
        let y: Vec<f32> = self.enh.iter().map(|v| (*v as f64 / to) as f32).collect();
        let rms = (y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / BLOCK as f64).sqrt();
        self.peak = if rms > self.peak { 0.7 * self.peak + 0.3 * rms } else { self.peak * 0.9993 }; // falls 6 dB in 10 s
        let speech = db(rms) > (db(self.peak) - 32.0).max(-58.0 - self.boost);
        self.talking = speech;
        Ok((y, speech))
    }

    pub fn run(&mut self, x: &[f32], s: &Settings) -> Result<(Vec<f32>, Heard)> {
        let (mut y, sound) = self.clean(x)?;
        // Too quiet to be you: mute at once, and keep it away from the voice check and automatic level.
        let near = match self.near_level {
            Some(l) if s.only_main && s.near > 0.0 => self.near.run(&y, l, s.near),
            _ => true,
        };
        let speech = sound && near;

        // Is it you? Opens at once after a pause, so your first word is never cut.
        self.quiet = if speech { 0 } else { self.quiet + 1 };
        let mut blocked = false;
        if let Some(j) = &self.judge {
            if self.quiet == 25 && self.blocked {
                j.speech.lock().unwrap().clear(); // you may be answering: judge only what comes next
                j.restart.store(true, Relaxed);
            }
            if self.quiet == 150 {
                j.reset();
            }
            if speech {
                let mut b = j.speech.lock().unwrap();
                b.extend_from_slice(&y);
                let extra = b.len().saturating_sub(VOICE_WINDOW);
                b.drain(..extra);
                j.fresh.fetch_add(1, Relaxed);
            }
            // Short live checks score lower than whole recordings, so the bar is lower too. Letting
            // someone through is better than cutting you off.
            let bar = s.strictness - if self.blocked { 0.10 } else { 0.17 };
            blocked = j.score().is_some_and(|v| v < bar);
            if j.rival.is_some() {
                // With both voices known, the closer match wins. After a pause the last answer stands.
                blocked = match (j.score(), j.lead()) {
                    (Some(v), Some(l)) => v < s.strictness - 0.25 || l < if self.blocked { 0.02 } else { -0.02 },
                    _ => self.blocked,
                };
            }
            blocked &= s.only_main;
        }
        self.blocked = blocked;

        // Automatic level: bring speech to -25 dB, quickly at first and then slowly.
        if speech && !blocked {
            let p = y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / BLOCK as f64;
            self.heard_blocks += 1;
            self.level += (p - self.level) * (1.0 / self.heard_blocks as f64).max(0.004);
        }
        let trim = (-25.0 - 10.0 * self.level.max(1e-9).log10()).clamp(-12.0, 40.0);
        y = self.dry.run(&y, 1.0);
        y = self.pre.run(&y);
        for c in y.chunks_mut(CTRL) {
            let g = self.trim.gain + (trim - self.trim.gain).clamp(-0.05, 0.05);
            self.trim.glide(c, g);
        }
        self.expander.run(&mut y, -66.0, -12.0);
        self.gate.run(&mut y, if s.gate { -36.0 } else { -200.0 }, -80.0);

        y = self.shift.run(&y, s.semitones);
        // Muting comes after the shifter: its delay lets us open just before your word starts.
        for c in y.chunks_mut(CTRL) {
            let g = if blocked || !near { (self.lock.gain - 1.0).max(-80.0) } else { (self.lock.gain + 8.0).min(0.0) };
            self.lock.glide(c, g);
        }

        let sc = self.comp_sc.run(&y);
        for (c, d) in y.chunks_mut(CTRL).zip(sc.chunks(CTRL)) {
            let e = self.comp.follow(d);
            self.comp.glide(c, 3.0 - (e + 28.0).max(0.0) * (1.0 - 1.0 / 3.0));
        }
        y = self.clarity.run(&y);
        let mut ess = self.ess.run(&y);
        y.iter_mut().zip(&ess).for_each(|(y, e)| *y -= e);
        for c in ess.chunks_mut(CTRL) {
            let e = self.deess.follow(c);
            self.deess.glide(c, -(e + 16.0).max(0.0) * (1.0 - 1.0 / 3.0));
        }
        y.iter_mut().zip(&ess).for_each(|(y, e)| *y += e);
        self.aura.set(&aura_bands(s.aura));
        y = self.aura.run(&y);
        y.iter_mut().for_each(|v| *v *= 4.2); // ends as loud as the offline version
        let heard = if !sound { Heard::Nothing } else if blocked || !near { Heard::Other } else { Heard::You };
        Ok((self.limiter.run(&y), heard))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A distant laptop microphone delivers about -42 dB. The voice must survive that.
    #[test]
    fn quiet_microphone_sounds_like_a_loud_one() {
        // Voice-like: gliding buzz with formants, in syllables.
        let mut ph = 0.0f64;
        let mut f = Filter::new(&[Biquad::peak(600.0, 18.0, 3.0), Biquad::peak(1400.0, 14.0, 4.0), Biquad::lowpass(4000.0, 0.7)]);
        let x: Vec<f32> = (0..SR * 6).map(|i| {
            let t = i as f64 / SR as f64;
            ph += (130.0 + 25.0 * (t * 4.0).sin()) / SR as f64;
            ((ph.fract() * -2.0 + 1.0) * (t * 9.0).sin().max(0.0) * 0.02) as f32
        }).collect();
        let x = f.run(&x);
        let g = undb(-20.0) / power(&x).sqrt();
        let x: Vec<f32> = x.iter().map(|v| (*v as f64 * g) as f32).collect();
        let kept = |gain: f32| {
            let mut c = LiveChain::new(None).unwrap();
            let y: Vec<f32> = x.chunks_exact(BLOCK).flat_map(|b| c.clean(&b.iter().map(|v| v * gain).collect::<Vec<_>>()).unwrap().0).collect();
            db((power(&y[SR * 2..]) / power(&x[SR * 2..])).sqrt()) - db(gain as f64)
        };
        let (normal, quiet) = (kept(1.0), kept(0.056));
        assert!((normal - quiet).abs() < 2.0, "{normal:.1} dB at a normal level, {quiet:.1} dB when quiet");
    }

    #[test]
    fn closeness_keeps_you_and_drops_quieter_people() {
        let tone = |db: f64| vec![undb(db) as f32; BLOCK];
        let mut n = Near::default();
        assert!((0..100).all(|_| !n.run(&tone(-42.0), -30.0, 0.5))); // someone 12 dB quieter
        (0..3).for_each(|_| { n.run(&tone(-35.0), -30.0, 0.5); });
        assert!(n.open); // you, on a softer syllable
        assert!((0..50).all(|_| n.run(&tone(-70.0), -30.0, 0.5))); // a short gap between words
        (0..20).for_each(|_| { n.run(&tone(-70.0), -30.0, 0.5); });
        assert!(!n.open);
    }
}
