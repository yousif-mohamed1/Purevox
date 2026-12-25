#![windows_subsystem = "windows"]
mod player;
mod session;
mod store;
mod ui;

use std::path::PathBuf;
use voice_lab::*;

fn main() -> anyhow::Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(Into::into).collect();
    match &args[..] {
        [flag, input, out] if flag.as_os_str() == "--cli" => cli(input.clone(), out.clone()),
        // Optional: raw recordings of your voice and of someone else to learn from.
        [flag, input, out, learn @ ..] if flag.as_os_str() == "--simulate-live" => simulate(input.clone(), out.clone(), learn),
        [flag] if flag.as_os_str() == "--devices" => {
            let (m, o) = session::devices();
            println!("microphones {m:#?}\noutputs {o:#?}");
            Ok(())
        }
        [flag, mic, out, secs] if flag.as_os_str() == "--live" => {
            let text = |p: &PathBuf| p.to_string_lossy().into_owned();
            let job = session::Job::Live { output: text(out), voice: None };
            let s = session::Session::start(text(mic), job, Settings::default(), false, || {});
            for _ in 0..text(secs).parse::<u32>()? {
                std::thread::sleep(std::time::Duration::from_secs(1));
                if let session::State::Failed(e) = &*s.shared.state.lock().unwrap() {
                    anyhow::bail!("{e}");
                }
            }
            use std::sync::atomic::Ordering::Relaxed;
            println!("blocks {}, dropouts {}, delay {} ms", s.shared.history.lock().unwrap().len(),
                     s.shared.dropouts.load(Relaxed), s.shared.delay_ms.load(Relaxed));
            Ok(())
        }
        _ => ui::run(args.into_iter().next().filter(|p| p.is_file())),
    }
}

fn cli(input: PathBuf, out: PathBuf) -> anyhow::Result<()> {
    let t = std::time::Instant::now();
    let last = std::sync::Mutex::new(String::new());
    let a = analyse(&input, &|_, text| {
        let mut l = last.lock().unwrap();
        if *l != text {
            println!("{:5.1}s  {text}", t.elapsed().as_secs_f64());
            *l = text.to_string();
        }
    })?;
    let t1 = t.elapsed().as_secs_f64();
    let s = Settings::default();
    let (clean, deep) = render(&a, &s)?;
    let (main, other) = a.masks(s.strictness);
    let secs = |m: &[bool]| m.iter().filter(|v| **v).count() as f64 / 100.0;
    println!("analyse {t1:.1}s, render {:.1}s; main speaker {:.1}s, other people {:.1}s",
             t.elapsed().as_secs_f64() - t1, secs(&main), secs(&other));
    std::fs::create_dir_all(&out)?;
    for (name, y) in [("0_original", &a.original), ("1_all_voices", &a.voices), ("2_other_people", &apply_mask(&a.voices, &other)),
                      ("3_main_voice", &clean), ("4_deep_voice", &deep)] {
        save_wav(&out.join(format!("{name}.wav")), y)?;
    }
    Ok(())
}

/// Feed a recording through the live chain exactly as a microphone would, and time it.
fn simulate(input: PathBuf, out: PathBuf, learn: &[PathBuf]) -> anyhow::Result<()> {
    use voice_lab::live::*;
    let a = analyse(&input, &|_, _| {})?;
    let s = Settings::default();
    let (main, other) = a.masks(s.strictness);
    // Learn the voice from the first 10 s of the main speaker.
    let speech: Vec<f32> = a.voices.chunks(BLOCK).zip(&main).filter(|(_, m)| **m).flat_map(|(c, _)| c.to_vec()).take(480_000).collect();
    std::fs::create_dir_all(&out)?;
    let from = |p: &PathBuf| -> anyhow::Result<Voice> {
        let (x, mut c) = (decode::load(p)?, LiveChain::new(None)?);
        let b: Vec<(Vec<f32>, bool)> = x.chunks_exact(BLOCK).map(|b| c.clean(b)).collect::<anyhow::Result<_>>()?;
        Voice::learn(&b.into_iter().filter(|b| b.1).flat_map(|b| b.0).take(384_000).collect::<Vec<_>>())
    };
    let mut voice = match learn.first() { Some(p) => from(p)?, None => Voice::learn(&speech)? };
    if let Some(p) = learn.get(1) {
        voice.rival = Some(from(p)?.print);
        println!("the two voices are {:.2} alike", speaker::dot(&voice.print, voice.rival.as_ref().unwrap()));
    }
    let mut c = LiveChain::new(None)?;
    let clean = a.original.chunks_exact(BLOCK).map(|b| Ok(c.clean(b)?.0)).collect::<anyhow::Result<Vec<_>>>()?.concat();
    save_wav(&out.join("live_clean.wav"), &clean)?;
    println!("your level {:.1} dB", voice.level.unwrap());
    let runs = [("live_everyone", None, 0.0), ("live_only_me", Some(&voice), 0.0), ("live_near30", Some(&voice), 0.3),
                ("live_near50", Some(&voice), 0.5), ("live_near70", Some(&voice), 0.7)];
    for (name, voice, near) in runs {
        let s = Settings { near, ..s };
        let mut c = LiveChain::new(voice.cloned())?;
        let mut line = String::new();
        let (mut y, mut ms, mut judge_ms, mut you, mut stopped) = (vec![], vec![], vec![], 0, 0);
        for (i, b) in a.original.chunks_exact(BLOCK).enumerate() {
            let t = std::time::Instant::now();
            let (o, h) = c.run(b, &s)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            y.extend(o);
            let k = i.saturating_sub(3); // the noise remover is 30 ms behind
            you += (h == Heard::Other && main[k]) as usize;
            stopped += (h == Heard::Other && other[k]) as usize;
            if i % 30 == 29 {
                if let Some(j) = c.judge() {
                    let t = std::time::Instant::now();
                    j.check()?;
                    judge_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    if let Some(v) = j.score() { line += &format!("{:.0}s:{v:.2}{} ", i as f64 / 100.0, if h == Heard::Other { "x" } else { "" }); }
                }
            }
        }
        let p = |v: &[f64], q| if v.is_empty() { 0.0 } else { dsp::percentile(v, q) };
        println!("{name}: block ms median {:.2} p99 {:.2} max {:.2} (budget 10); voice check median {:.0} ms max {:.0}; wrongly muted you {:.1}s, muted others {:.1}s of {:.1}s",
                 p(&ms, 50.0), p(&ms, 99.0), p(&ms, 100.0), p(&judge_ms, 50.0), p(&judge_ms, 100.0),
                 you as f64 / 100.0, stopped as f64 / 100.0, other.iter().filter(|v| **v).count() as f64 / 100.0);
        println!("{line}");
        save_wav(&out.join(format!("{name}.wav")), &y)?;
    }
    Ok(())
}
