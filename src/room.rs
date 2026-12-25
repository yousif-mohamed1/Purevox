//! Removes room echo from live sound: energy that is only the fading remainder of what was heard
//! 40 ms ago is turned down, separately for each frequency.
use crate::live::BLOCK;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::{collections::VecDeque, sync::Arc};

const N: usize = 2 * BLOCK;
const BINS: usize = BLOCK + 1;
const LAG: usize = 4; // frames
/// Share of the power left after 40 ms in a room whose echo takes 0.45 s to die away.
const LEFT: f32 = 0.29;

pub struct Dry {
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
    win: Vec<f32>,
    last: Vec<f32>,
    tail: Vec<f32>,
    power: Vec<f32>,
    past: VecDeque<Vec<f32>>,
    gain: Vec<f32>,
}
impl Dry {
    pub const DELAY: usize = BLOCK;

    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        let mut p = RealFftPlanner::<f32>::new();
        Self {
            fwd: p.plan_fft_forward(N), inv: p.plan_fft_inverse(N),
            win: (0..N).map(|i| (std::f32::consts::PI * (i as f32 + 0.5) / N as f32).sin()).collect(),
            last: vec![0.0; BLOCK], tail: vec![0.0; BLOCK], power: vec![0.0; BINS],
            past: vec![vec![0.0; BINS]; LAG].into(), gain: vec![1.0; BINS],
        }
    }

    /// `strength` 0 = untouched, 1 = normal.
    pub fn run(&mut self, x: &[f32], strength: f32) -> Vec<f32> {
        let mut f: Vec<f32> = self.last.iter().chain(x).zip(&self.win).map(|(v, w)| v * w).collect();
        self.last.copy_from_slice(x);
        let mut s = self.fwd.make_output_vec();
        self.fwd.process(&mut f, &mut s).unwrap();
        let old = self.past.pop_front().unwrap();
        for k in 0..BINS {
            let p = s[k].norm_sqr();
            self.power[k] = 0.4 * self.power[k] + 0.6 * p;
            let echo = strength * 1.5 * LEFT * old[k];
            let g = (1.0 - echo / self.power[k].max(1e-12)).max(0.03).sqrt(); // at most -15 dB
            self.gain[k] = 0.3 * self.gain[k] + 0.7 * g;
        }
        self.past.push_back(self.power.clone());
        for k in 0..BINS {
            // Averaging neighbouring frequencies avoids watery artefacts.
            let (a, b) = (k.saturating_sub(1), (k + 1).min(BINS - 1));
            s[k] *= (self.gain[a] + 2.0 * self.gain[k] + self.gain[b]) / 4.0 / N as f32;
        }
        (s[0].im, s[BINS - 1].im) = (0.0, 0.0);
        self.inv.process(&mut s, &mut f).unwrap();
        f.iter_mut().zip(&self.win).for_each(|(v, w)| *v *= w);
        let out = f[..BLOCK].iter().zip(&self.tail).map(|(a, b)| a + b).collect();
        self.tail.copy_from_slice(&f[BLOCK..]);
        out
    }
}
