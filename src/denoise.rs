//! Background noise removal with DeepFilterNet3 (the tuning guide's denoiser).
use anyhow::Result;
use df::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

const CHUNK: usize = 480 * 1000; // 10 s pieces run in parallel ...
const WARM: usize = 480 * 200; // ... each after 2 s of lead-in, so the model has settled

pub fn denoise(x: &[f32], done: &(dyn Fn(f64) + Sync)) -> Result<Vec<f32>> {
    // The model deletes quiet voices as noise, so raise a quiet recording first and undo it after.
    let d: Vec<f64> = x.chunks(480).map(|c| 10.0 * (c.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / c.len() as f64).max(1e-12).log10()).collect();
    let loud = if d.is_empty() { -18.0 } else { crate::dsp::percentile(&d, 95.0) };
    let g = crate::dsp::undb((-18.0 - loud).clamp(0.0, 40.0)) as f32;
    let raised: Vec<f32> = x.iter().map(|v| v * g).collect();
    let x = &raised[..];
    let n = x.len().div_ceil(CHUNK).max(1);
    let k = std::sync::atomic::AtomicUsize::new(0);
    let parts: Result<Vec<Vec<f32>>> = (0..n).into_par_iter()
        .map(|i| {
            let (a, b) = (i * CHUNK, ((i + 1) * CHUNK).min(x.len()));
            let lead = a.min(WARM);
            let y = run(&x[a - lead..], b - a + lead)?;
            done((k.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1) as f64 / n as f64);
            Ok(y[lead..].to_vec())
        })
        .collect();
    let mut y = parts?.concat();
    y.iter_mut().for_each(|v| *v /= g);
    Ok(y)
}

/// First `len` samples of `x` cleaned, with the model's delay removed.
fn run(x: &[f32], len: usize) -> Result<Vec<f32>> {
    // The official program's thresholds; the library's own defaults remove more speech detail.
    let p = RuntimeParams::default_with_ch(1).with_thresholds(-15.0, 35.0, 35.0);
    let mut m = DfTract::new(DfParams::default(), &p)?;
    let hop = m.hop_size;
    let delay = m.fft_size - hop + m.lookahead * hop;
    let mut out = Vec::with_capacity(len + delay + hop);
    let mut enh = Array2::<f32>::zeros((1, hop));
    let mut buf = vec![0f32; hop];
    let mut pos = 0;
    while out.len() < len + delay {
        for (i, b) in buf.iter_mut().enumerate() {
            *b = x.get(pos + i).copied().unwrap_or(0.0);
        }
        m.process(ArrayView2::from_shape((1, hop), &buf)?, enh.view_mut())?;
        out.extend(enh.iter());
        pos += hop;
    }
    out.drain(..delay);
    out.truncate(len);
    Ok(out)
}
