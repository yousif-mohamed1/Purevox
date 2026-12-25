# Purevox

Purevox: real-time voice isolation that strips away background noise using DeepFilter, leaving just your clear, pure voice

A Windows app written in Rust. It cleans your microphone while you talk on Discord, mutes other people near you, and
can make your voice deeper. It also works on recordings. Everything runs on your PC: no internet, no Python.

The app inside is still called **Voice Lab** (`VoiceLab.exe`).

## Use it live in Discord

You need the free [VB-CABLE](https://vb-audio.com/Cable/) driver.

1. Choose your **Microphone** and leave **Send to** on `CABLE Input`.
2. Click **Learn my voice** and talk alone for about 10 seconds.
3. If someone nearby is still heard, click **Learn someone to mute** and let them talk.
4. Click **Test** to record 15 seconds and hear what others would get.
5. Press **Start**. In Discord, set **Input Device** to `CABLE Output` and turn off noise suppression.

A microphone close to your mouth helps more than any setting.

## Use it on a recording

Open the **Recording** tab and choose a file (MP3, WAV, OGG, Opus, M4A, FLAC, MP4, MKV or WebM), or run:

    VoiceLab.exe --cli recording.mp3 output_folder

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
