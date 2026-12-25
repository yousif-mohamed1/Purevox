//! Open audio or video files as 48 kHz mono, going by content rather than file extension.
use crate::dsp::{resample, SR};
use anyhow::{bail, Context, Result};
use std::{fs::File, path::Path};
use symphonia::core::{
    audio::SampleBuffer, codecs::{DecoderOptions, CODEC_TYPE_NULL, CODEC_TYPE_OPUS}, errors::Error,
    formats::FormatOptions, io::MediaSourceStream, meta::MetadataOptions, probe::Hint,
};

pub fn load(path: &Path) -> Result<Vec<f32>> {
    let f = File::open(path).with_context(|| format!("Could not open {}", path.display()))?;
    let opt = FormatOptions { enable_gapless: true, ..Default::default() };
    let mut fmt = symphonia::default::get_probe()
        .format(&Hint::new(), MediaSourceStream::new(Box::new(f), Default::default()), &opt, &MetadataOptions::default())
        .map_err(|_| anyhow::anyhow!("This file type isn't supported. Try MP3, WAV, OGG, Opus, M4A, FLAC, MP4 or MKV."))?
        .format;
    let track = fmt.tracks().iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL && (t.codec_params.sample_rate.is_some() || t.codec_params.codec == CODEC_TYPE_OPUS))
        .context("There is no audio in this file.")?;
    let (id, params) = (track.id, track.codec_params.clone());

    let mut out: Vec<f32> = vec![];
    let mut rate = params.sample_rate.unwrap_or(SR as u32) as usize;
    let mut opus = None;
    let mut other = None;
    if params.codec == CODEC_TYPE_OPUS {
        rate = SR;
        opus = Some(ropus::Decoder::new(SR as u32, ropus::Channels::Mono).map_err(|e| anyhow::anyhow!("{e:?}"))?);
    } else {
        other = Some(symphonia::default::get_codecs().make(&params, &DecoderOptions::default())
            .map_err(|_| anyhow::anyhow!("This audio format isn't supported."))?);
    }
    let mut pcm = vec![0f32; 5760];
    loop {
        let packet = match fmt.next_packet() {
            Ok(p) => p,
            Err(Error::IoError(_) | Error::ResetRequired) => break, // end of file
            Err(Error::DecodeError(_)) => continue,
            Err(e) => bail!("The file is damaged: {e}"),
        };
        if packet.track_id() != id {
            continue;
        }
        if let Some(d) = &mut opus {
            if let Ok(n) = d.decode_float(&packet.data, &mut pcm, ropus::DecodeMode::Normal) {
                out.extend(&pcm[..n]);
            }
        } else if let Some(d) = &mut other {
            match d.decode(&packet) {
                Ok(a) => {
                    let spec = *a.spec();
                    rate = spec.rate as usize;
                    let ch = spec.channels.count();
                    let mut b = SampleBuffer::<f32>::new(a.capacity() as u64, spec);
                    b.copy_interleaved_ref(a);
                    out.extend(b.samples().chunks(ch).map(|c| c.iter().sum::<f32>() / ch as f32));
                }
                Err(Error::DecodeError(_)) => continue,
                Err(e) => bail!("The file is damaged: {e}"),
            }
        }
    }
    if opus.is_some() {
        // OpusHead stores how many warm-up samples to drop at the start.
        let skip = params.extra_data.as_deref().filter(|h| h.len() > 11).map_or(0, |h| u16::from_le_bytes([h[10], h[11]]) as usize);
        out.drain(..skip.min(out.len()));
    }
    if out.len() < SR / 10 {
        bail!("There is no usable audio in this file.");
    }
    Ok(resample(&out, rate, SR))
}
