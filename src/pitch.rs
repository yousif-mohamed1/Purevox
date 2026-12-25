//! Pitch tracking (Boersma's autocorrelation method) and a PSOLA voice deepener that lowers the
//! pitch and stretches the formants independently, without changing the length.
use crate::dsp::{resample, SR};
use rayon::prelude::*;
use realfft::{num_complex::Complex32, ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

const FLOOR: f64 = 75.0;
const CEIL: f64 = 400.0;
const STEP: usize = SR / 100;

pub const LOW_RATE: usize = 12_000;
/// Samples at 48 kHz that one pitch decision looks at (40 ms).
pub const LOOK: usize = 1920;
const N: usize = 1024;

/// Finds pitch candidates in one 40 ms frame of 12 kHz audio.
pub struct Finder {
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
    hann: Vec<f32>,
    rw: Vec<f32>,
}
impl Finder {
    pub const WIN: usize = LOOK / 4;
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        let mut plan = RealFftPlanner::<f32>::new();
        let hann: Vec<f32> = (0..Self::WIN)
            .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * (i as f64 + 0.5) / Self::WIN as f64).cos()) as f32).collect();
        let mut f = Self { fwd: plan.plan_fft_forward(N), inv: plan.plan_fft_inverse(N), hann, rw: vec![] };
        let mut w = f.hann.clone();
        w.resize(N, 0.0);
        f.rw = f.autocorr(&mut w);
        f
    }
    fn autocorr(&self, frame: &mut [f32]) -> Vec<f32> {
        let mut s: Vec<Complex32> = self.fwd.make_output_vec();
        self.fwd.process(frame, &mut s).unwrap();
        s.iter_mut().for_each(|c| *c = Complex32::new(c.norm_sqr(), 0.0));
        let mut r = self.inv.make_output_vec();
        self.inv.process(&mut s, &mut r).unwrap();
        r
    }
    /// (frequency, strength) pairs; frequency 0 means unvoiced. `peak` is the overall loudness.
    pub fn candidates(&self, mut f: Vec<f32>, peak: f64) -> Vec<(f64, f64)> {
        let (lo, hi) = ((LOW_RATE as f64 / CEIL) as usize, (LOW_RATE as f64 / FLOOR) as usize);
        let mean = f.iter().sum::<f32>() / f.len() as f32;
        let local = f.iter().fold(0f32, |m, v| m.max((v - mean).abs())) as f64;
        f.iter_mut().zip(&self.hann).for_each(|(v, h)| *v = (*v - mean) * h);
        f.resize(N, 0.0);
        let mut c = vec![(0.0, 0.45 + (2.0 - (local / peak) / (0.03 / 1.45)).max(0.0))];
        if local > 0.0 {
            let r = self.autocorr(&mut f);
            let n = |k: usize| (r[k] / r[0] / (self.rw[k] / self.rw[0])) as f64;
            let mut v: Vec<(f64, f64)> = (lo.max(2)..=hi)
                .filter(|&k| n(k) > 0.2 && n(k) > n(k - 1) && n(k) >= n(k + 1))
                .map(|k| {
                    let (a, b, d) = (n(k - 1), n(k), n(k + 1));
                    let o = 0.5 * (a - d) / (a - 2.0 * b + d);
                    let hz = LOW_RATE as f64 / (k as f64 + o);
                    (hz, (b - 0.25 * (a - d) * o).min(1.0) + 0.01 * (hz / FLOOR).log2())
                })
                .filter(|c| c.0 >= FLOOR && c.0 <= CEIL)
                .collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            v.truncate(14);
            c.extend(v);
        }
        c
    }
}

/// Price of moving from pitch `a` to `b`: discourages octave jumps and voicing flicker.
fn cost(a: f64, b: f64) -> f64 {
    match (a > 0.0, b > 0.0) {
        (true, true) => 0.35 * (a / b).log2().abs(),
        (false, false) => 0.0,
        _ => 0.14,
    }
}

/// Pitch in Hz for every 10 ms; 0 where the sound is not voiced.
pub fn track(x: &[f32]) -> Vec<f64> {
    let y = resample(x, SR, LOW_RATE);
    let peak = y.iter().fold(1e-9f32, |m, v| m.max(v.abs())) as f64;
    let finder = Finder::new();
    let frames: Vec<Vec<(f64, f64)>> = (0..x.len() / STEP + 1)
        .into_par_iter()
        .map(|i| {
            let start = (i * LOW_RATE / 100) as isize - Finder::WIN as isize / 2;
            let f = (0..Finder::WIN as isize).map(|k| y.get((start + k) as usize).copied().unwrap_or(0.0)).collect();
            finder.candidates(f, peak)
        })
        .collect();

    // Best path through the candidates.
    let mut score: Vec<f64> = frames[0].iter().map(|c| c.1).collect();
    let mut back = vec![vec![0usize; frames[0].len()]];
    for p in frames.windows(2) {
        let (mut ns, mut nb) = (vec![], vec![]);
        for c in &p[1] {
            let (j, s) = p[0].iter().enumerate().map(|(j, q)| (j, score[j] - cost(q.0, c.0)))
                .max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            ns.push(s + c.1);
            nb.push(j);
        }
        score = ns;
        back.push(nb);
    }
    let mut j = (0..score.len()).max_by(|&a, &b| score[a].total_cmp(&score[b])).unwrap();
    let mut out = vec![0.0; frames.len()];
    for i in (0..frames.len()).rev() {
        out[i] = frames[i][j].0;
        j = back[i][j];
    }
    out
}

pub fn voiced(f0: &[f64]) -> Vec<f64> {
    f0.iter().copied().filter(|&f| f > 0.0).collect()
}

fn correlate(x: &[f32], a: usize, b: usize, half: usize) -> f64 {
    if a < half || b < half || a + half >= x.len() || b + half >= x.len() {
        return -1.0;
    }
    let (p, q) = (&x[a - half..a + half], &x[b - half..b + half]);
    let (mut s, mut e, mut f) = (0f32, 1e-9f32, 1e-9f32);
    for (u, v) in p.iter().zip(q) {
        s += u * v;
        e += u * u;
        f += v * v;
    }
    (s / (e * f).sqrt()) as f64
}

/// One mark per glottal cycle in voiced stretches, every 5 ms elsewhere: (sample, period, voiced).
fn marks(x: &[f32], f0: &[f64]) -> Vec<(usize, f64, bool)> {
    let period = |s: usize| f0.get((s + STEP / 2) / STEP).filter(|f| **f > 0.0).map(|f| SR as f64 / f);
    let mut runs = vec![];
    let mut i = 0;
    while i < f0.len() {
        let j = (i..f0.len()).find(|&k| (f0[k] > 0.0) != (f0[i] > 0.0)).unwrap_or(f0.len());
        let at = |k: usize| (k * STEP).saturating_sub(STEP / 2).min(x.len());
        runs.push((at(i), if j == f0.len() { x.len() } else { at(j) }, f0[i] > 0.0));
        i = j;
    }
    runs.par_iter()
        .flat_map_iter(|&(a, b, v)| {
            let mut m = vec![];
            if !v {
                m.extend((a..b).step_by(SR / 200).map(|s| (s, SR as f64 / 200.0, false)));
                return m;
            }
            // Start on the strongest peak near the middle, then walk outwards cycle by cycle.
            let mid = (a + b) / 2;
            let t = period(mid).unwrap_or(300.0) as usize;
            let lo = mid.saturating_sub(t / 2).max(a);
            let hi = (mid + t / 2 + 1).min(b);
            let Some(first) = (lo..hi).max_by(|&p, &q| x[p].abs().total_cmp(&x[q].abs())) else { return m };
            for dir in [-1isize, 1] {
                let mut p = first;
                loop {
                    let Some(t) = period(p) else { break };
                    let best = ((0.85 * t) as isize..=(1.18 * t) as isize)
                        .map(|d| p as isize + dir * d)
                        .filter(|&q| q >= a as isize && q < b as isize)
                        .map(|q| (q as usize, correlate(x, p, q as usize, t as usize / 2)
                            - 0.1 * ((q - p as isize).unsigned_abs() as f64 / t - 1.0).abs()))
                        .max_by(|u, v| u.1.total_cmp(&v.1));
                    let Some((q, _)) = best else { break };
                    m.push((q, (q as f64 - p as f64).abs(), true));
                    p = q;
                }
            }
            m.push((first, period(first).unwrap_or(t as f64), true));
            m.sort_by_key(|k| k.0);
            m
        })
        .collect()
}

/// Lower the pitch by `semitones`; `formant` below 1 makes the speaker sound bigger.
pub fn deepen(x: &[f32], semitones: f64, formant: f64) -> Vec<f32> {
    let m = marks(x, &track(x));
    if m.is_empty() || (semitones == 0.0 && formant == 1.0) {
        return x.to_vec();
    }
    let slow = 2f64.powf(semitones / 12.0);
    let mut y = vec![0f64; x.len()];
    let mut norm = vec![0f64; x.len()];
    let (mut t, mut k) = (m[0].0 as f64, 0);
    while t < x.len() as f64 {
        while k + 1 < m.len() && (m[k + 1].0 as f64 - t).abs() <= (m[k].0 as f64 - t).abs() {
            k += 1;
        }
        let (c, p, v) = m[k];
        // Each grain spans one period either side of its mark, stretched by 1/formant.
        let half = p / formant;
        let (a, b) = ((t - half).ceil().max(0.0) as usize, ((t + half) as usize).min(x.len() - 1));
        for i in a..=b {
            let d = i as f64 - t;
            let val = sample(x, c as f64 + d * formant);
            let w = 0.5 + 0.5 * (std::f64::consts::PI * d / half).cos();
            y[i] += w * val;
            norm[i] += w;
        }
        t += if v { p * slow } else { p };
    }
    y.iter().zip(norm).map(|(v, n)| (v / n.max(1.0)) as f32).collect()
}

/// The same voice deepener for live sound: 480 samples in, 480 out, `DELAY` samples later.
pub struct LiveShifter {
    finder: Finder,
    x: Vec<f32>,      // recent input; x[0] is absolute sample `base`
    y: Vec<(f64, f64)>, // output being built (sum, window weight), aligned with x
    base: usize,
    marks: Vec<(usize, f64, bool)>, // absolute position, period, voiced
    f0: f64,
    t: f64, // absolute position of the next output grain
}
impl LiveShifter {
    pub const DELAY: usize = 1200; // 25 ms

    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        let lead = 4800;
        Self { finder: Finder::new(), x: vec![0.0; lead], y: vec![(0.0, 0.0); lead], base: 0,
               marks: vec![(lead - 1440, 240.0, false)], f0: 0.0, t: (lead - 1440) as f64 }
    }
    /// Current pitch in Hz, 0 when unvoiced.
    pub fn pitch(&self) -> f64 {
        self.f0
    }

    pub fn run(&mut self, block: &[f32], semitones: f64, formant: f64) -> Vec<f32> {
        self.x.extend_from_slice(block);
        self.y.resize(self.x.len(), (0.0, 0.0));
        let n = self.x.len();
        // Pitch of the newest 40 ms, preferring to continue the previous pitch.
        const PAD: usize = 120;
        let low = resample(&self.x[n - LOOK - PAD..], SR, LOW_RATE);
        let frame = low[low.len() - Finder::WIN..].to_vec();
        let prev = self.f0;
        self.f0 = self.finder.candidates(frame, 0.3).into_iter()
            .max_by(|a, b| (a.1 - cost(prev, a.0)).total_cmp(&(b.1 - cost(prev, b.0)))).unwrap().0;

        self.extend_marks();
        self.add_grains(semitones, formant);

        let end = n - Self::DELAY;
        let out = self.y[end - block.len()..end].iter().map(|(v, w)| (v / w.max(1.0)) as f32).collect();
        if n > 24_000 {
            let cut = n - 9600;
            self.x.drain(..cut);
            self.y.drain(..cut);
            self.base += cut;
            let keep = self.marks.iter().rposition(|m| m.0 < self.base + 2000).unwrap_or(0);
            self.marks.drain(..keep);
        }
        out
    }

    fn extend_marks(&mut self) {
        let n = self.x.len();
        loop {
            let (at, _, was_voiced) = *self.marks.last().unwrap();
            let last = at.saturating_sub(self.base);
            if self.f0 <= 0.0 {
                if last + 240 >= n {
                    return;
                }
                self.marks.push((at + 240, 240.0, false));
                continue;
            }
            let t = SR as f64 / self.f0;
            if last + (1.7 * t) as usize + 2 >= n {
                return;
            }
            let next = if was_voiced {
                ((0.85 * t) as usize..=(1.18 * t) as usize)
                    .map(|d| (last + d, correlate(&self.x, last, last + d, t as usize / 2) - 0.1 * (d as f64 / t - 1.0).abs()))
                    .max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0
            } else {
                (last + 1..=last + t as usize).max_by(|&a, &b| self.x[a].abs().total_cmp(&self.x[b].abs())).unwrap()
            };
            self.marks.push((next + self.base, if was_voiced { (next - last) as f64 } else { t }, true));
        }
    }

    fn add_grains(&mut self, semitones: f64, formant: f64) {
        let slow = 2f64.powf(semitones / 12.0);
        let n = self.x.len();
        let end = (self.base + n - Self::DELAY) as f64;
        loop {
            // Nearest mark whose whole grain has already arrived.
            let Some(&(c, p, v)) = self.marks.iter()
                .filter(|m| m.0 >= self.base + 720 && m.0 + m.1 as usize + 3 < self.base + n)
                .min_by(|a, b| (a.0 as f64 - self.t).abs().total_cmp(&(b.0 as f64 - self.t).abs())) else { return };
            let half = p / formant;
            if self.t - half >= end {
                return;
            }
            let from = (self.t - half).ceil() as usize;
            for i in from.max(self.base)..=(self.t + half) as usize {
                let d = i as f64 - self.t;
                let val = sample(&self.x, (c - self.base) as f64 + d * formant);
                let w = 0.5 + 0.5 * (std::f64::consts::PI * d / half).cos();
                if let Some(o) = self.y.get_mut(i - self.base) {
                    o.0 += w * val;
                    o.1 += w;
                }
            }
            self.t += if v { p * slow } else { p };
        }
    }
}

/// Live voice deepener that plays the sound slightly slower and, whenever it falls too far behind,
/// skips one or two whole vibrations with a crossfade where both sides match. It never has to guess
/// the pitch, so a noisy or echoing room doesn't upset it. The whole voice gets bigger, not only lower.
pub struct Slower {
    x: Vec<f32>,
    pos: f64,
    fade: Option<(f64, usize)>, // position of the part being left, samples done
}
impl Slower {
    pub const DELAY: usize = 1000; // average, 21 ms
    const FAR: f64 = 1250.0;
    const FADE: usize = 384;

    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self { x: vec![0.0; 9600], pos: 9600.0 - 860.0, fade: None }
    }

    pub fn run(&mut self, block: &[f32], semitones: f64) -> Vec<f32> {
        let speed = 2f64.powf(-semitones / 12.0);
        let start = self.x.len();
        self.x.extend_from_slice(block);
        let mut out = Vec::with_capacity(block.len());
        for i in 0..block.len() {
            let behind = (start + i) as f64 - self.pos;
            if self.fade.is_none() && behind > 860.0 && i % 48 == 0 {
                self.skip(behind);
            }
            let mut v = sample(&self.x, self.pos);
            if let Some((old, k)) = &mut self.fade {
                let w = 0.5 - 0.5 * (std::f64::consts::PI * *k as f64 / Self::FADE as f64).cos();
                v = w * v + (1.0 - w) * sample(&self.x, *old);
                (*old, *k) = (*old + speed, *k + 1);
                if *k == Self::FADE {
                    self.fade = None;
                }
            }
            out.push(v as f32);
            self.pos += speed;
        }
        if self.x.len() > 24_000 {
            let cut = self.x.len() - 9600;
            self.x.drain(..cut);
            self.pos -= cut as f64;
            if let Some(f) = &mut self.fade {
                f.0 -= cut as f64;
            }
        }
        out
    }

    /// Skip ahead 4-14 ms where the waveforms line up; wait for a better moment while there is time.
    fn skip(&mut self, behind: f64) {
        let p = self.pos as usize;
        let (d, r) = (192..=672).map(|d| (d, correlate(&self.x, p, p + d, 288))).max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        if r > 0.95 || behind > Self::FAR || (behind > 1050.0 && r > 0.85) {
            self.fade = Some((self.pos, 0));
            self.pos += d as f64;
        }
    }
}

/// Cubic interpolation between samples.
pub fn sample(x: &[f32], s: f64) -> f64 {
    if s < 0.0 {
        return 0.0;
    }
    let (j, f) = (s as usize, s.fract());
    let at = |o: isize| x.get((j as isize + o) as usize).copied().unwrap_or(0.0) as f64;
    let (p0, p1, p2, p3) = (at(-1), at(0), at(1), at(2));
    p1 + 0.5 * f * (p2 - p0 + f * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + f * (3.0 * (p1 - p2) + p3 - p0)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::percentile;
    #[test]
    fn lowers_pitch_by_the_asked_amount() {
        // Pulse train through two resonances: a crude vowel at 160 Hz.
        let mut p = vec![0f32; SR * 2];
        for i in (0..p.len()).step_by(300) { p[i] = 1.0; }
        let x = crate::dsp::filter(&p, &[crate::dsp::Biquad::lowpass(900.0, 5.0)]);
        let med = |z: &[f32]| percentile(&voiced(&track(z)), 50.0);
        assert!((med(&x) - 160.0).abs() < 1.0, "{}", med(&x));
        let y = deepen(&x, 4.0, 0.9);
        assert_eq!(y.len(), x.len());
        assert!((med(&y) - 127.0).abs() < 1.5, "{}", med(&y));
    }
    #[test]
    fn live_shifter_matches() {
        let mut p = vec![0f32; SR * 2];
        for i in (0..p.len()).step_by(300) { p[i] = 1.0; }
        let x = crate::dsp::filter(&p, &[crate::dsp::Biquad::lowpass(900.0, 5.0)]);
        let mut s = LiveShifter::new();
        let y: Vec<f32> = x.chunks(480).flat_map(|b| s.run(b, 4.0, 0.9)).collect();
        assert_eq!(y.len(), x.len());
        let f = voiced(&track(&y[SR / 4..]));
        assert!(f.len() > 160 && (percentile(&f, 50.0) - 127.0).abs() < 1.5, "{} {}", f.len(), percentile(&f, 50.0));
    }
}
