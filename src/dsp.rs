//! The voice chain from the tuning guide. Order matters: pre-EQ, AI denoise, expander/gate,
//! compressor, clarity + de-ess, deep voice aura, and the limiter always last.
use rayon::prelude::*;
use realfft::num_complex::Complex64;
use std::f64::consts::PI;

pub const SR: usize = 48_000;
pub(crate) const CTRL: usize = SR / 1000; // dynamics run at 1 ms resolution

pub fn db(x: f64) -> f64 {
    20.0 * x.max(1e-9).log10()
}
pub fn undb(x: f64) -> f64 {
    10f64.powf(x / 20.0)
}

/// Linear-interpolated percentile.
pub fn percentile(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    if s.is_empty() {
        return 0.0;
    }
    let k = p / 100.0 * (s.len() - 1) as f64;
    let i = k as usize;
    s[i] + (s[(i + 1).min(s.len() - 1)] - s[i]) * (k - i as f64)
}

/// Centred moving average (odd width), mirrored at the edges.
pub fn smooth(x: &[f64], width: usize) -> Vec<f64> {
    let (n, h) = (x.len() as isize, (width / 2) as isize);
    if n == 0 {
        return vec![];
    }
    let at = |i: isize| {
        let m = i.rem_euclid(2 * n);
        x[if m < n { m } else { 2 * n - 1 - m } as usize]
    };
    let mut sum: f64 = (-h..=h).map(at).sum();
    (0..n)
        .map(|i| {
            let y = sum / width as f64;
            sum += at(i + h + 1) - at(i - h);
            y
        })
        .collect()
}

/// Sliding minimum over an odd window.
fn sliding_min(x: &[f64], width: usize) -> Vec<f64> {
    let h = width / 2;
    let mut q = std::collections::VecDeque::new();
    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() + h {
        if i < x.len() {
            while q.back().is_some_and(|&j: &usize| x[j] >= x[i]) {
                q.pop_back();
            }
            q.push_back(i);
        }
        if i >= h {
            while q.front().is_some_and(|&j| j + h < i - h) {
                q.pop_front();
            }
            out.push(x[q[0]]);
        }
    }
    out
}

// ---- resampling -----------------------------------------------------------------------------
fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}
fn bessel_i0(x: f64) -> f64 {
    let (mut s, mut t, mut k) = (1.0, 1.0, 1.0);
    while t > 1e-12 * s {
        t *= (x / (2.0 * k)).powi(2);
        s += t;
        k += 1.0;
    }
    s
}

/// Polyphase resampler (Kaiser-windowed sinc, same design as SciPy's resample_poly).
pub fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    let g = gcd(from, to);
    let (up, down) = (to / g, from / g);
    if up == down {
        return x.to_vec();
    }
    let m = up.max(down);
    let half = 10 * m;
    let mut h: Vec<f64> = (0..=2 * half)
        .map(|i| {
            let t = i as f64 - half as f64;
            let a = PI * t / m as f64;
            let r = t / half as f64;
            (if t == 0.0 { 1.0 } else { a.sin() / a }) * bessel_i0(5.0 * (1.0 - r * r).max(0.0).sqrt())
        })
        .collect();
    let s: f64 = h.iter().sum();
    h.iter_mut().for_each(|v| *v *= up as f64 / s);
    let n = (x.len() * up).div_ceil(down);
    let at = |i: usize| {
        let c = i * down + half; // position on the upsampled grid
        let last = (c / up).min(x.len().saturating_sub(1));
        let first = c.saturating_sub(2 * half).div_ceil(up);
        (first..=last).map(|j| x[j] as f64 * h[c - j * up]).sum::<f64>() as f32
    };
    // Short pieces stay on this thread: the live chain must never wait for the thread pool.
    if n < 8192 {
        return (0..n).map(at).collect();
    }
    (0..n).into_par_iter().with_min_len(4096).map(at).collect()
}

// ---- filters ----------------------------------------------------------------------------------
#[derive(Clone, Copy)]
pub struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
}
impl Biquad {
    fn new(b: [f64; 3], a: [f64; 3]) -> Self {
        Self { b: b.map(|v| v / a[0]), a: [a[1] / a[0], a[2] / a[0]] }
    }
    fn rbj(f: f64, q: f64) -> (f64, f64) {
        let w = 2.0 * PI * f / SR as f64;
        (w.cos(), w.sin() / (2.0 * q))
    }
    pub fn peak(f: f64, gain: f64, q: f64) -> Self {
        let (a, (c, al)) = (10f64.powf(gain / 40.0), Self::rbj(f, q));
        Self::new([1.0 + al * a, -2.0 * c, 1.0 - al * a], [1.0 + al / a, -2.0 * c, 1.0 - al / a])
    }
    fn shelf(f: f64, gain: f64, s: f64) -> Self {
        let (a, (c, al)) = (10f64.powf(gain / 40.0), Self::rbj(f, 0.707));
        let r = 2.0 * a.sqrt() * al;
        let (p, m) = (a + 1.0, a - 1.0);
        Self::new(
            [a * (p - s * m * c + r), s * 2.0 * a * (m - s * p * c), a * (p - s * m * c - r)],
            [p + s * m * c + r, -s * 2.0 * (m + s * p * c), p + s * m * c - r],
        )
    }
    pub fn low_shelf(f: f64, gain: f64) -> Self {
        Self::shelf(f, gain, 1.0)
    }
    pub fn high_shelf(f: f64, gain: f64) -> Self {
        Self::shelf(f, gain, -1.0)
    }
    pub fn highpass(f: f64, q: f64) -> Self {
        let (c, al) = Self::rbj(f, q);
        Self::new([(1.0 + c) / 2.0, -1.0 - c, (1.0 + c) / 2.0], [1.0 + al, -2.0 * c, 1.0 - al])
    }
    pub fn lowpass(f: f64, q: f64) -> Self {
        let (c, al) = Self::rbj(f, q);
        Self::new([(1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0], [1.0 + al, -2.0 * c, 1.0 - al])
    }
    pub fn bandpass(f: f64, q: f64) -> Self {
        let (c, al) = Self::rbj(f, q);
        Self::new([al, 0.0, -al], [1.0 + al, -2.0 * c, 1.0 - al])
    }
    pub fn gain_db_at(&self, f: f64) -> f64 {
        let z = Complex64::from_polar(1.0, -2.0 * PI * f / SR as f64);
        let n = self.b[0] + z * self.b[1] + z * z * self.b[2];
        db((n / (1.0 + z * self.a[0] + z * z * self.a[1])).norm())
    }
}

/// A chain of filters that remembers its state between blocks.
pub struct Filter {
    bands: Vec<Biquad>,
    st: Vec<[f64; 2]>,
}
impl Filter {
    pub fn new(bands: &[Biquad]) -> Self {
        Self { bands: bands.to_vec(), st: vec![[0.0; 2]; bands.len()] }
    }
    /// Change the curve without a click.
    pub fn set(&mut self, bands: &[Biquad]) {
        self.bands.copy_from_slice(bands);
    }
    pub fn run(&mut self, x: &[f32]) -> Vec<f32> {
        x.iter()
            .map(|&v| {
                let mut v = v as f64;
                for (f, s) in self.bands.iter().zip(&mut self.st) {
                    let y = f.b[0] * v + s[0];
                    s[0] = f.b[1] * v - f.a[0] * y + s[1];
                    s[1] = f.b[2] * v - f.a[1] * y;
                    v = y;
                }
                v as f32
            })
            .collect()
    }
}

pub fn filter(x: &[f32], bands: &[Biquad]) -> Vec<f32> {
    Filter::new(bands).run(x)
}

/// 24 dB/octave Butterworth high-pass.
pub fn rumble_cut(x: &[f32], f: f64) -> Vec<f32> {
    filter(x, &[Biquad::highpass(f, 0.5412), Biquad::highpass(f, 1.3066)])
}

// ---- dynamics ---------------------------------------------------------------------------------
fn envelope_db(x: &[f32], attack_ms: f64, release_ms: f64) -> Vec<f64> {
    let (up, down) = ((-1.0 / attack_ms).exp(), (-1.0 / release_ms).exp());
    let mut e = 0.0;
    x.chunks(CTRL)
        .map(|c| {
            let v = (c.iter().map(|&s| (s as f64).powi(2)).sum::<f64>() / CTRL as f64).sqrt();
            let k = if v > e { up } else { down };
            e = k * e + (1.0 - k) * v;
            db(e)
        })
        .collect()
}

fn apply_gain(x: &[f32], gain_db: &[f64]) -> Vec<f32> {
    let last = gain_db.len().saturating_sub(1);
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let t = (i as f64 / CTRL as f64 - 0.5).clamp(0.0, last as f64);
            let k = t as usize;
            let g = gain_db[k] + (gain_db[(k + 1).min(last)] - gain_db[k]) * (t - k as f64);
            (v as f64 * undb(g)) as f32
        })
        .collect()
}

/// Turn quiet parts down by `floor_db`, holding long enough to keep word tails.
pub fn gate(x: &[f32], threshold: f64, floor_db: f64) -> Vec<f32> {
    const HOLD: i32 = 180;
    const RELEASE: f64 = 280.0;
    let det = filter(x, &[Biquad::highpass(100.0, 0.707), Biquad::lowpass(6000.0, 0.707)]);
    let (mut g, mut open, mut hold) = (floor_db, false, 0);
    let gains: Vec<f64> = envelope_db(&det, 4.0, 20.0)
        .into_iter()
        .map(|e| {
            if e > threshold || (open && e > threshold - 6.0) {
                (open, hold) = (true, HOLD);
            } else if hold > 0 {
                hold -= 1;
            } else {
                open = false;
            }
            g = if open { (g - floor_db / 4.0).min(0.0) } else { (g + floor_db / RELEASE).max(floor_db) };
            g
        })
        .collect();
    apply_gain(x, &gains)
}

/// Guide block 4: threshold -28 dB, 3:1, +3 dB make-up, 100 Hz side-chain high-pass.
pub fn compress(x: &[f32]) -> Vec<f32> {
    let env = envelope_db(&filter(x, &[Biquad::highpass(100.0, 0.707)]), 2.0, 120.0);
    let g: Vec<f64> = env.iter().map(|e| 3.0 - (e + 28.0).max(0.0) * (1.0 - 1.0 / 3.0)).collect();
    apply_gain(x, &g)
}

/// Guide block 5A: clarity lift and a de-esser that only acts on harsh "s" sounds.
pub fn clarity_deess(x: &[f32]) -> Vec<f32> {
    let x = filter(x, &[Biquad::peak(3200.0, 1.5, 0.9)]);
    let s = filter(&x, &[Biquad::bandpass(7500.0, 3.5)]);
    let g: Vec<f64> = envelope_db(&s, 1.0, 40.0).iter().map(|e| -(e + 16.0).max(0.0) * (1.0 - 1.0 / 3.0)).collect();
    let cut = apply_gain(&s, &g);
    x.iter().zip(s.iter().zip(&cut)).map(|(x, (s, c))| x - (s - c)).collect()
}

/// Guide block 5B: chest up, middle down, a little air. `amount` 1.0 is the guide's setting.
pub fn aura(x: &[f32], amount: f64) -> Vec<f32> {
    filter(x, &aura_bands(amount))
}
pub fn aura_bands(amount: f64) -> [Biquad; 3] {
    [Biquad::low_shelf(175.0, 3.0 * amount), Biquad::peak(1000.0, -1.8 * amount, 0.8), Biquad::high_shelf(3800.0, 1.8 * amount)]
}

pub fn true_peak_db(x: &[f32]) -> f64 {
    db(resample(x, 1, 4).iter().fold(0f32, |m, v| m.max(v.abs())) as f64)
}

/// Guide block 6: look-ahead limiter driven by 4x oversampled peaks.
pub fn limit(x: &[f32], ceiling_db: f64) -> Vec<f32> {
    let (c, w) = (undb(ceiling_db), 5 * CTRL);
    let need: Vec<f64> = resample(x, 1, 4)
        .chunks(4)
        .map(|p| (c / p.iter().fold(1e-9f64, |m, v| m.max(v.abs() as f64))).min(1.0))
        .collect();
    let g = smooth(&sliding_min(&need, 2 * w + 1), 2 * w + 1);
    x.iter().zip(g).map(|(v, g)| (*v as f64 * g) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tone(f: f64, amp: impl Fn(f64) -> f64, secs: f64) -> Vec<f32> {
        (0..(secs * SR as f64) as usize)
            .map(|i| i as f64 / SR as f64)
            .map(|t| ((2.0 * PI * f * t).sin() * amp(t)) as f32)
            .collect()
    }
    fn rms(x: &[f32]) -> f64 {
        db((x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt())
    }
    #[test]
    fn eq_gains() {
        for (b, f, want) in [(Biquad::low_shelf(175.0, 3.0), 20.0, 3.0), (Biquad::low_shelf(175.0, 3.0), 5000.0, 0.0),
            (Biquad::high_shelf(3800.0, 1.8), 20000.0, 1.8), (Biquad::high_shelf(3800.0, 1.8), 50.0, 0.0),
            (Biquad::peak(1000.0, -1.8, 0.8), 1000.0, -1.8), (Biquad::highpass(100.0, 0.7071), 100.0, -3.01)] {
            assert!((b.gain_db_at(f) - want).abs() < 0.06, "{f} Hz: {}", b.gain_db_at(f));
        }
    }
    #[test]
    fn gate_keeps_speech_and_mutes_quiet() {
        let x = tone(200.0, |t| if t > 1.0 && t < 2.0 { 0.3 } else { 0.001 }, 4.0);
        let y = gate(&x, -36.0, -60.0);
        assert!((rms(&x[60000..90000]) - rms(&y[60000..90000])).abs() < 0.1);
        assert!(rms(&x[170000..]) - rms(&y[170000..]) > 59.0);
    }
    #[test]
    fn limiter_holds_true_peak() {
        let mut s = 1u32;
        let x: Vec<f32> = (0..SR).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 8) as f32 / 4194304.0 - 2.0 }).collect();
        assert!(true_peak_db(&x) > 5.0 && true_peak_db(&limit(&x, -1.2)) < -0.6);
    }
    #[test]
    fn resample_keeps_tone() {
        let y = resample(&tone(440.0, |_| 0.5, 1.0), 48000, 16000);
        assert_eq!(y.len(), 16000);
        let e = (1000..15000).map(|i| (y[i] as f64 - 0.5 * (2.0 * PI * 440.0 * i as f64 / 16000.0).sin()).abs()).fold(0.0, f64::max);
        assert!(e < 2e-3, "{e}");
    }
}
