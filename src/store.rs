//! Remembers settings, devices and the learned voice in %APPDATA%\VoiceLab.
use std::{fs, path::PathBuf};
use voice_lab::{live::Voice, Settings};

fn dir() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var_os("VOICELAB_DATA").or_else(|| std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("VoiceLab").into()))?);
    fs::create_dir_all(&d).ok()?;
    Some(d)
}

/// (Files named voice.bin came from a version that learned quiet voices badly; they are ignored.)
/// The learned voice and the microphone it was learned with.
pub fn load_voice() -> Option<(Voice, String)> {
    let b = fs::read(dir()?.join("you.bin")).ok()?;
    let (b, mic) = b.split_at_checked(193 * 4)?;
    let mut v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    if v.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let level = v.pop().map(f64::from);
    let rival = dir().and_then(|d| fs::read(d.join("other.bin")).ok()).filter(|b| b.len() == 192 * 4)
        .map(|b| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>()).filter(|v| v.iter().all(|x| x.is_finite()));
    Some((Voice { print: v, level, rival }, String::from_utf8_lossy(mic).into_owned()))
}

pub fn save_voice(v: &Voice, mic: &str) -> std::io::Result<()> {
    let d = dir().ok_or(std::io::ErrorKind::NotFound)?;
    fs::write(d.join("you.bin"), {
        let nums = v.print.iter().copied().chain([v.level.unwrap_or(-30.0) as f32]);
        nums.flat_map(f32::to_le_bytes).chain(mic.bytes()).collect::<Vec<u8>>()
    })
}

/// Someone else to mute; None forgets them.
pub fn save_rival(v: Option<&[f32]>) -> std::io::Result<()> {
    let f = dir().ok_or(std::io::ErrorKind::NotFound)?.join("other.bin");
    match v {
        Some(v) => fs::write(f, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()),
        None if f.exists() => fs::remove_file(f),
        None => Ok(()),
    }
}

/// Keep the latest test recording (overwritten each time) so problems can be looked into.
pub fn save_test(mic: &[f32], result: &[f32]) {
    if let Some(d) = dir() {
        let _ = voice_lab::save_wav(&d.join("test_mic.wav"), mic);
        let _ = voice_lab::save_wav(&d.join("test_result.wav"), result);
    }
}

pub fn save(s: &Settings, mic: &str, out: &str) {
    if let Some(d) = dir() {
        let text = format!("semitones={}\nformant={}\nstrictness={}\nonly_main={}\nnear={}\ngate={}\naura={}\nmic={mic}\nout={out}\n",
            s.semitones, s.formant, s.strictness, s.only_main, s.near, s.gate, s.aura);
        let _ = fs::write(d.join("settings.txt"), text);
    }
}

/// (settings, microphone, output); anything missing or out of range falls back to the default.
pub fn load() -> (Settings, String, String) {
    let (mut s, mut mic, mut out) = (Settings::default(), String::new(), String::new());
    let text = dir().and_then(|d| fs::read_to_string(d.join("settings.txt")).ok()).unwrap_or_default();
    for (k, v) in text.lines().filter_map(|l| l.split_once('=')) {
        let num = |lo: f64, hi: f64, old: f64| v.parse::<f64>().ok().filter(|x| (lo..=hi).contains(x)).unwrap_or(old);
        match k {
            "semitones" => s.semitones = num(0.0, 8.0, s.semitones),
            "formant" => s.formant = num(0.8, 1.0, s.formant),
            "strictness" => s.strictness = num(0.1, 0.7, s.strictness),
            "aura" => s.aura = num(0.0, 2.0, s.aura),
            "near" => s.near = num(0.0, 1.0, s.near),
            "only_main" => s.only_main = v == "true",
            "gate" => s.gate = v == "true",
            "mic" => mic = v.into(),
            "out" => out = v.into(),
            _ => {}
        }
    }
    (s, mic, out)
}
