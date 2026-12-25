//! Voice Lab engine. `analyse` does the slow AI work once; `render` is quick and can be
//! repeated with new settings.
pub mod decode;
pub mod denoise;
pub mod dsp;
pub mod live;
pub mod room;
pub mod pitch;
pub mod speaker;

use anyhow::{bail, Result};
use dsp::{percentile, smooth, SR};
use std::path::Path;

const HOP: usize = SR / 100; // 10 ms analysis frames

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Settings {
    pub semitones: f64,  // how much lower
    pub formant: f64,    // below 1 = bigger body
    pub strictness: f64, // higher removes other people more firmly
    pub only_main: bool,
    pub near: f64,       // live: 0 = off, 1 = mute anyone even slightly quieter than you
    pub gate: bool,      // guide block 3B: hard gate for distant chatter
    pub aura: f64,       // guide block 5B: 0 = off, 1 = guide setting
}
impl Default for Settings {
    fn default() -> Self {
        Self { semitones: 4.0, formant: 100.0 / 110.0, strictness: 0.35, only_main: true, near: 0.5, gate: false, aura: 1.0 }
    }
}

pub struct Analysis {
    pub original: Vec<f32>,
    pub voices: Vec<f32>,
    pub speech: Vec<bool>,              // per 10 ms
    pub similarity: Vec<Option<f64>>,   // to the main speaker, per 10 ms
}

/// True for 10 ms frames loud enough to be speech.
pub fn speech_frames(x: &[f32]) -> Vec<bool> {
    let mut p: Vec<f64> = x.chunks(HOP).map(|c| c.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / HOP as f64).collect();
    p.resize(x.len() / HOP + 1, 0.0);
    let d: Vec<f64> = smooth(&p, 5).into_iter().map(|v| 10.0 * (v.max(0.0) + 1e-10).log10()).collect();
    let min = percentile(&d, 98.0) - 32.0;
    d.into_iter().map(|v| v > min).collect()
}

pub fn analyse(path: &Path, progress: &(dyn Fn(f64, &str) + Sync)) -> Result<Analysis> {
    progress(0.02, "Opening recording");
    let original = decode::load(path)?;
    progress(0.05, "Removing background noise");
    let voices = denoise::denoise(&original, &|p| progress(0.05 + 0.4 * p, "Removing background noise"))?;
    if voices.iter().all(|v| v.abs() < 1e-4) {
        bail!("No speech found in this recording.");
    }
    let speech = speech_frames(&voices);
    progress(0.45, "Finding the main speaker");
    let w = speaker::windows(&voices, &speech, &|p| progress(0.45 + 0.5 * p, "Finding the main speaker"))?;
    if w.is_empty() {
        bail!("No speech found in this recording.");
    }
    // Whoever talks the most is the main speaker. Very long files are clustered from a sample.
    let every = w.len().div_ceil(3000);
    let e: Vec<Vec<f32>> = w.iter().step_by(every).map(|x| x.1.clone()).collect();
    let labels = speaker::cluster(&e, 0.70);
    let mut count = vec![0; e.len()];
    labels.iter().for_each(|&l| count[l] += 1);
    let main = (0..count.len()).max_by_key(|&l| count[l]).unwrap();
    let mut centre = vec![0f32; e[0].len()];
    for (v, _) in e.iter().zip(&labels).filter(|(_, &l)| l == main) {
        centre.iter_mut().zip(v).for_each(|(c, x)| *c += x);
    }
    let norm = speaker::dot(&centre, &centre).sqrt();

    // Each frame averages the windows covering it, weighted towards their centres.
    let n = (speaker::WIN_S * 100.0) as usize;
    let hann: Vec<f64> = (1..=n).map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n + 1) as f64).cos()).collect();
    let mut acc = vec![(0f64, 0f64); speech.len()];
    for (t, v) in &w {
        let s = speaker::dot(v, &centre) / norm;
        for (a, h) in acc[(t * 100.0) as usize..].iter_mut().zip(&hann) {
            a.0 += s * h;
            a.1 += h;
        }
    }
    let similarity = acc.into_iter().map(|(s, w)| (w > 0.0).then(|| s / w)).collect();
    progress(0.95, "Finding the main speaker");
    Ok(Analysis { original, voices, speech, similarity })
}

impl Analysis {
    /// (main speaker, other people) per 10 ms.
    pub fn masks(&self, strictness: f64) -> (Vec<bool>, Vec<bool>) {
        let f = |want: bool| self.speech.iter().zip(&self.similarity)
            .map(|(s, m)| *s && m.is_some_and(|m| (m >= strictness) == want)).collect();
        (f(true), f(false))
    }
}

/// Mute everything outside the mask, padded so word edges survive, with soft fades.
pub fn apply_mask(x: &[f32], keep: &[bool]) -> Vec<f32> {
    const PAD: usize = 12;
    let wide: Vec<f64> = (0..keep.len())
        .map(|i| keep[i.saturating_sub(PAD)..(i + PAD + 1).min(keep.len())].iter().any(|k| *k) as u8 as f64)
        .collect();
    let g = smooth(&wide, 9);
    x.iter().enumerate()
        .map(|(i, v)| {
            let (k, f) = (i / HOP, (i % HOP) as f64 / HOP as f64);
            let (a, b) = (g[k.min(g.len() - 1)], g[(k + 1).min(g.len() - 1)]);
            (*v as f64 * (a + (b - a) * f)) as f32
        })
        .collect()
}

fn set_speech_level(x: &[f32], rms_db: f64) -> Vec<f32> {
    let s = speech_frames(x);
    let (mut e, mut n) = (0.0, 0usize);
    for (c, _) in x.chunks(HOP).zip(&s).filter(|(_, s)| **s) {
        e += c.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
        n += c.len();
    }
    let g = dsp::undb(rms_db) / ((e / n.max(1) as f64).sqrt() + 1e-9);
    x.iter().map(|v| (*v as f64 * g) as f32).collect()
}

/// Returns (clean main voice, deep voice), both finished and peak-safe.
pub fn render(a: &Analysis, s: &Settings) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut x = a.voices.clone();
    if s.only_main {
        let keep = a.masks(s.strictness).0;
        if !keep.iter().any(|k| *k) {
            bail!("Nothing matches the main speaker. Lower the strictness.");
        }
        x = apply_mask(&x, &keep);
    }
    // Phase 1: cut rumble just under this voice's own lowest pitch, cut mud, set the level.
    let f0 = pitch::voiced(&pitch::track(&x));
    let hpf = if f0.is_empty() { 75.0 } else { (percentile(&f0, 10.0) - 20.0).clamp(40.0, 110.0) };
    x = dsp::filter(&dsp::rumble_cut(&x, hpf), &[dsp::Biquad::peak(363.0, -6.0, 1.4)]);
    x = set_speech_level(&x, -25.0);
    // Phase 3: gentle expander always, hard gate on request.
    x = dsp::gate(&x, -66.0, -12.0);
    if s.gate {
        x = dsp::gate(&x, -36.0, -80.0);
    }
    let finish = |y: &[f32], aura: f64| {
        let mut y = dsp::clarity_deess(&dsp::compress(y)); // phases 4 and 5A
        if aura > 0.0 {
            y = dsp::aura(&y, aura); // phase 5B
        }
        dsp::limit(&set_speech_level(&y, -18.0), -1.2) // phase 6, always last
    };
    Ok(rayon::join(|| finish(&x, 0.0), || finish(&pitch::deepen(&x, s.semitones, s.formant), s.aura)))
}

/// 24-bit mono WAV.
pub fn save_wav(path: &Path, x: &[f32]) -> Result<()> {
    let spec = hound::WavSpec { channels: 1, sample_rate: SR as u32, bits_per_sample: 24, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec)?;
    for v in x {
        w.write_sample((v.clamp(-1.0, 1.0) * 8_388_607.0) as i32)?;
    }
    Ok(w.finalize()?)
}
