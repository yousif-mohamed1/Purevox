# Purevox

**Real-time voice isolation for Discord, games and recordings. Your voice gets through; the room doesn't.**

### [Download VoiceLab.exe for Windows](https://github.com/yousif-mohamed1/Purevox/releases/latest/download/VoiceLab.exe)

About 89 MB, nothing to install. The app isn't code-signed, so Windows SmartScreen may warn you the first time.
For Discord you also need VB-CABLE: see [Requirements](#requirements).

![Purevox live: your voice in orange, someone else muted in blue](docs/images/live.png)

Purevox sits between your microphone and your apps. While you talk, it removes background noise and room echo, learns
your voice, and mutes other people near you. If you like, it also makes your voice deeper. Everything runs on your own
PC: nothing is uploaded, and there is no account and no Python to install.

- **Noise removal:** DeepFilterNet3 cleans fans, keyboards and street noise, even from a quiet laptop microphone.
- **Your voice only:** it learns your voice in about 10 seconds, and can learn a second person to mute.
- **Deep voice:** lower the pitch and add warmth with two sliders, while you talk.
- **Live or recorded:** use it as a microphone in Discord, or clean an audio or video file and save the result.
- **Light:** one Windows program written in Rust, adding about 100 ms of delay (estimated).

## Requirements

- **Windows 10 or 11, 64-bit** (tested on Windows 10).
- **For live use in Discord: [VB-CABLE](https://vb-audio.com/Cable/)**, a free virtual audio driver. Windows apps can't
  hand sound to each other as a microphone, so VB-CABLE carries it: Purevox sends your cleaned voice to `CABLE Input`,
  and Discord uses `CABLE Output` as its microphone.
- **For recordings: nothing else.** Cleaning files works without VB-CABLE.

## The app

![Deep voice and isolation controls](docs/images/controls.png)

The app inside is still called **Voice Lab** (`VoiceLab.exe`).

## Use it live in Discord

Install VB-CABLE first (see [Requirements](#requirements)).

1. Choose your **Microphone** and leave **Send to** on `CABLE Input`.
2. Click **Learn my voice** and talk alone for about 10 seconds.
3. If someone nearby is still heard, click **Learn someone to mute** and let them talk.
4. Click **Test** to record 15 seconds and hear what others would get.
5. Press **Start**. In Discord, set **Input Device** to `CABLE Output` and turn off noise suppression.

A microphone close to your mouth helps more than any setting.

## Use it on a recording

Open the **Recording** tab and choose a file (MP3, WAV, OGG, Opus, M4A, FLAC, MP4, MKV or WebM), or run:

    VoiceLab.exe --cli recording.mp3 output_folder

![A recording: main speaker in orange, other people in blue](docs/images/recording.png)

## How it works

1. Noise removal with DeepFilterNet3, after raising quiet microphones to a normal level
2. Room echo removal
3. Speaker check with ECAPA voice prints, plus a check for people quieter than you
4. Pitch shift, then EQ, compressor, de-esser, warmth and limiter

Live mode adds about 100 ms of delay (estimated).

## Limits

- Someone about as loud as you can be heard for a second or two before being muted.
- When two people talk at once, both are heard.
- You can be cut off briefly when you answer right after someone else.

## Build

Built and tested on Windows 10 with the Rust `x86_64-pc-windows-gnu` toolchain and
[w64devkit](https://github.com/skeeto/w64devkit) on `PATH`. If linking fails on `gcc_eh`, put an empty `libgcc_eh.a`
next to w64devkit's `libgcc.a`.

    cargo test --release
    cargo build --release      # -> target/release/VoiceLab.exe

One test compares the voice prints with SpeechBrain. To run it, put the SpeechBrain model in `models/ecapa`, run
`python tools/make_test_data.py`, then `cargo test --release -- --ignored`.

| File | Job |
|---|---|
| `src/live.rs` | Live processing, 10 ms at a time, and the "is it you" check |
| `src/session.rs` | Microphone and output devices, live thread |
| `src/denoise.rs`, `src/room.rs` | Noise removal for recordings, live room echo removal |
| `src/speaker.rs` | Voice prints and clustering |
| `src/pitch.rs`, `src/dsp.rs` | Pitch shifting, EQ, dynamics, limiter |
| `src/lib.rs`, `src/decode.rs` | Processing for recordings, opening audio files |
| `src/ui.rs`, `src/player.rs`, `src/store.rs` | Window, playback, saved settings (`%APPDATA%\VoiceLab`) |
| `tools/` | Python scripts that made the speaker model file and its test data |

## Credits

- [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) by Hendrik Schröter (MIT or Apache-2.0)
- `models/ecapa.onnx` is converted from SpeechBrain's
  [spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (Apache-2.0)

Purevox's own code is under the [MIT License](LICENSE).
