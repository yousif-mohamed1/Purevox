//! Who is talking: ECAPA speaker embeddings over sliding windows, then clustering.
use crate::dsp::{resample, SR};
use anyhow::{Context, Result};
use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::sync::OnceLock;
use tract_onnx::prelude::*;

pub const WIN_S: f64 = 1.5;
pub const STEP_S: f64 = 0.25;
const RATE: usize = 16_000;
const WIN: usize = 24_000;
const FRAMES: usize = 151;
const MELS: usize = 80;
static MODEL: &[u8] = include_bytes!("../models/ecapa.onnx");

type Plan = TypedRunnableModel<TypedModel>;

fn model() -> Result<&'static Plan> {
    static M: OnceLock<Result<Plan, String>> = OnceLock::new();
    M.get_or_init(|| {
        tract_onnx::onnx()
            .model_for_read(&mut &MODEL[..])
            .and_then(|m| m.with_input_fact(0, f32::fact([1, FRAMES, MELS]).into()))
            .and_then(|m| m.into_optimized())
            .and_then(|m| m.into_runnable())
            .map_err(|e| format!("{e:?}"))
    })
    .as_ref()
    .map_err(|e| anyhow::anyhow!("speaker model failed to load: {e}"))
}

/// Mean-normalised log-mel features, identical to SpeechBrain's.
pub fn features(clip: &[f32]) -> Vec<f32> {
    const N: usize = 400;
    let hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let top = 2595.0 * (1.0 + 8000.0 / 700.0f64).log10();
    let edges: Vec<f64> = (0..MELS + 2).map(|i| hz(top * i as f64 / (MELS + 1) as f64)).collect();
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(N);
    let (mut buf, mut spec) = (fft.make_input_vec(), fft.make_output_vec());
    let mut out = vec![0f64; FRAMES * MELS];
    for t in 0..FRAMES {
        for (i, b) in buf.iter_mut().enumerate() {
            let s = (t * 160 + i) as isize - N as isize / 2;
            let w = 0.54 - 0.46 * (std::f64::consts::TAU * i as f64 / N as f64).cos();
            *b = clip.get(s as usize).copied().unwrap_or(0.0) as f64 * w;
        }
        fft.process(&mut buf, &mut spec).unwrap();
        for m in 0..MELS {
            let (c, band) = (edges[m + 1], edges[m + 1] - edges[m]);
            let e: f64 = spec.iter().enumerate()
                .map(|(k, s)| (1.0 - (k as f64 * 40.0 - c).abs() / band).max(0.0) * s.norm_sqr())
                .sum();
            out[t * MELS + m] = 10.0 * e.max(1e-10).log10();
        }
    }
    let floor = out.iter().copied().fold(f64::MIN, f64::max) - 80.0;
    out.iter_mut().for_each(|v| *v = v.max(floor));
    for m in 0..MELS {
        let mean = (0..FRAMES).map(|t| out[t * MELS + m]).sum::<f64>() / FRAMES as f64;
        (0..FRAMES).for_each(|t| out[t * MELS + m] -= mean);
    }
    out.into_iter().map(|v| v as f32).collect()
}

/// Unit-length speaker embedding of a 1.5 s, 16 kHz clip.
pub fn embed(clip: &[f32]) -> Result<Vec<f32>> {
    let t = Tensor::from_shape(&[1, FRAMES, MELS], &features(clip))?;
    let r = model()?.run(tvec!(t.into()))?;
    let v = r[0].as_slice::<f32>()?;
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    Ok(v.iter().map(|x| x / n).collect())
}

/// One voice print from several seconds of someone's speech (48 kHz, silences removed).
pub fn learn(speech: &[f32]) -> Result<Vec<f32>> {
    let y = resample(speech, SR, RATE);
    let mut c = vec![0f32; 192];
    for a in (0..=y.len().saturating_sub(WIN)).step_by(WIN / 3) {
        let e = embed(&y[a..(a + WIN).min(y.len())])?;
        c.iter_mut().zip(e).for_each(|(c, v)| *c += v);
    }
    let n = dot(&c, &c).sqrt().max(1e-9) as f32;
    Ok(c.into_iter().map(|v| v / n).collect())
}

/// Embeddings for every window that is mostly speech: (start in seconds, embedding).
pub fn windows(x: &[f32], speech: &[bool], done: &(dyn Fn(f64) + Sync)) -> Result<Vec<(f64, Vec<f32>)>> {
    let y = resample(x, SR, RATE);
    let count = ((y.len() as f64 / RATE as f64 - WIN_S).max(0.0) / STEP_S) as usize + 1;
    let starts: Vec<f64> = (0..count).map(|i| i as f64 * STEP_S)
        .filter(|t| {
            let a = (t * 100.0) as usize;
            let s = &speech[a.min(speech.len())..(a + 150).min(speech.len())];
            s.iter().filter(|v| **v).count() * 2 >= s.len().max(1)
        })
        .collect();
    model()?;
    let n = std::sync::atomic::AtomicUsize::new(0);
    starts.par_iter()
        .map(|&t| {
            let a = (t * RATE as f64) as usize;
            let e = embed(&y[a.min(y.len())..(a + WIN).min(y.len())]).context("speaker model")?;
            let k = n.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            done(k as f64 / starts.len() as f64);
            Ok((t, e))
        })
        .collect()
}

pub fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x * y) as f64).sum()
}

/// Average-linkage clustering on cosine distance (nearest-neighbour chain). For unit vectors the
/// mean pairwise distance of two groups is 1 - (sum_a . sum_b) / (n_a n_b), so sums are enough.
pub fn cluster(e: &[Vec<f32>], threshold: f64) -> Vec<usize> {
    let mut g: Vec<Option<(Vec<f32>, f64)>> = e.iter().map(|v| Some((v.clone(), 1.0))).collect();
    let mut parent: Vec<usize> = (0..e.len()).collect();
    let mut left = e.len();
    let mut chain: Vec<usize> = vec![];
    while left > 1 {
        if chain.is_empty() {
            chain.push(g.iter().position(|x| x.is_some()).unwrap());
        }
        let a = *chain.last().unwrap();
        let prev = chain.len().checked_sub(2).map(|i| chain[i]);
        let (sa, na) = g[a].as_ref().unwrap();
        let dist = |b: usize| g[b].as_ref().map(|(s, n)| 1.0 - dot(sa, s) / (na * n));
        let mut best = prev.map(|b| (b, dist(b).unwrap()));
        for b in (0..g.len()).filter(|&b| b != a) {
            if let Some(d) = dist(b) {
                if best.is_none_or(|x| d < x.1 - 1e-12) {
                    best = Some((b, d));
                }
            }
        }
        let (b, d) = best.unwrap();
        if Some(b) != prev {
            chain.push(b);
            continue;
        }
        chain.truncate(chain.len() - 2);
        let (sa, na) = g[a].take().unwrap();
        let gb = g[b].as_mut().unwrap();
        gb.0.iter_mut().zip(&sa).for_each(|(x, y)| *x += y);
        gb.1 += na;
        left -= 1;
        // Average linkage never merges closer after a wide merge, so wide ones can just be skipped.
        if d <= threshold {
            let (ra, rb) = (root(&parent, a), root(&parent, b));
            parent[ra] = rb;
        }
    }
    (0..e.len()).map(|i| root(&parent, i)).collect()
}

fn root(p: &[usize], mut i: usize) -> usize {
    while p[i] != i {
        i = p[i];
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference(name: &str) -> Vec<f32> {
        let p = format!("{}/tests/data/{name}.f32", env!("CARGO_MANIFEST_DIR"));
        std::fs::read(p).unwrap().chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }
    /// The reference files come from SpeechBrain in Python (tools/make_test_data.py).
    #[test]
    #[ignore = "needs tests/data from tools/make_test_data.py"]
    fn matches_speechbrain() {
        let clip = reference("clip16k");
        let worst = features(&clip).iter().zip(reference("feats")).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 0.05, "features differ by {worst} dB");
        let want = reference("emb");
        let cos = dot(&embed(&clip).unwrap(), &want) / dot(&want, &want).sqrt();
        assert!(cos > 0.9999, "cosine {cos}");
    }
    #[test]
    fn clusters_two_people() {
        let e: Vec<Vec<f32>> = (0..10).map(|i| {
            let (a, b) = if i % 3 == 0 { (0.1, 1.0) } else { (1.0, 0.02 * i as f32) };
            let n = f32::hypot(a, b);
            vec![a / n, b / n]
        }).collect();
        let l = cluster(&e, 0.5);
        assert!((0..10).all(|i| (l[i] == l[0]) == (i % 3 == 0)));
    }
}
