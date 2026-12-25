//! Plays one of several equal-length takes. Switching takes keeps the position.
use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed}, Arc, Mutex};

#[derive(Default)]
struct Shared {
    take: Mutex<Arc<Vec<f32>>>,
    pos: AtomicUsize,
    playing: AtomicBool,
}

#[derive(Default)]
pub struct Player {
    shared: Arc<Shared>,
    stream: Option<cpal::Stream>,
}

impl Player {
    pub fn set_take(&self, t: Arc<Vec<f32>>) {
        *self.shared.take.lock().unwrap() = t;
    }
    pub fn pos(&self) -> usize {
        self.shared.pos.load(Relaxed)
    }
    pub fn seek(&self, p: usize) {
        self.shared.pos.store(p, Relaxed);
    }
    pub fn playing(&self) -> bool {
        self.shared.playing.load(Relaxed)
    }
    pub fn stop(&mut self) {
        self.shared.playing.store(false, Relaxed);
        self.stream = None;
    }
    pub fn play(&mut self) -> Result<()> {
        self.stop();
        if self.pos() + 1 >= self.shared.take.lock().unwrap().len() {
            self.seek(0);
        }
        // Reopened on every play, so it follows the current default output device.
        let dev = cpal::default_host().default_output_device().context("No sound output device found.")?;
        let conf = dev.default_output_config()?;
        let ch = conf.channels() as usize;
        let step = voice_lab::dsp::SR as f64 / conf.sample_rate() as f64;
        let (s, e) = (self.shared.clone(), self.shared.clone());
        let mut frac = 0.0;
        let stream = dev.build_output_stream(
            conf.config(),
            move |out: &mut [f32], _: &_| {
                let x = s.take.lock().unwrap().clone();
                let mut p = s.pos.load(Relaxed);
                for f in out.chunks_mut(ch) {
                    let on = s.playing.load(Relaxed) && p < x.len();
                    let v = if on {
                        let b = x.get(p + 1).copied().unwrap_or(0.0);
                        x[p] + (b - x[p]) * frac as f32
                    } else {
                        0.0
                    };
                    f.fill(0.0);
                    f.iter_mut().take(2).for_each(|o| *o = v);
                    if on {
                        frac += step;
                        p += frac as usize;
                        frac = frac.fract();
                    }
                }
                s.pos.store(p, Relaxed);
                if p >= x.len() {
                    s.playing.store(false, Relaxed);
                }
            },
            move |_| e.playing.store(false, Relaxed),
            None,
        )?;
        self.shared.playing.store(true, Relaxed);
        stream.play()?;
        self.stream = Some(stream);
        Ok(())
    }
}
