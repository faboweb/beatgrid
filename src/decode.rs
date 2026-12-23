//! Decode an audio file (MP3, AAC/M4A, FLAC, WAV, AIFF, …) into a `Track`, with symphonia.

use std::fs::File;
use std::path::Path;

use symphonia::core::audio::GenericAudioBufferRef;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::track::Track;

#[derive(Debug)]
pub struct DecodeError(pub String);

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for DecodeError {}

fn err(e: impl std::fmt::Display) -> DecodeError {
    DecodeError(e.to_string())
}

/// A file's length in seconds from its headers only (no decoding); None when the headers don't say.
pub fn probe_duration(path: &Path) -> Option<f64> {
    let mss = MediaSourceStream::new(Box::new(File::open(path).ok()?), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .ok()?;
    let track = format.default_track(TrackType::Audio)?;
    let rate = track.codec_params.as_ref()?.audio()?.sample_rate? as f64;
    let frames = track.num_frames?;
    (frames > 0).then(|| frames as f64 / rate)
}

/// Decode `path` to stereo at `sample_rate` (mono is doubled; a different file rate is resampled).
pub fn decode_file(path: &Path, sample_rate: f64) -> Result<Track, DecodeError> {
    let file = File::open(path).map_err(err)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(err)?;
    let track = format.default_track(TrackType::Audio).ok_or_else(|| err("no audio track"))?;
    let id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| err("not an audio track"))?
        .clone();
    let file_rate = params.sample_rate.ok_or_else(|| err("unknown sample rate"))? as f64;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(err)?;

    let (mut left, mut right) = (Vec::new(), Vec::new());
    let mut interleaved: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(e) => return Err(err(e)),
        };
        if packet.track_id != id {
            continue;
        }
        let buf: GenericAudioBufferRef = match decoder.decode(&packet) {
            Ok(b) => b,
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue, // a bad frame: skip it
            Err(e) => return Err(err(e)),
        };
        let ch = buf.num_planes().max(1);
        interleaved.resize(buf.samples_interleaved(), 0.0);
        buf.copy_to_slice_interleaved(&mut interleaved);
        for f in interleaved.chunks_exact(ch) {
            left.push(f[0]);
            right.push(if ch > 1 { f[1] } else { f[0] });
        }
    }
    if (file_rate - sample_rate).abs() > 0.5 {
        // Linear for now; a proper resampler (rubato) comes with phase 3.
        left = resample_linear(&left, file_rate, sample_rate);
        right = resample_linear(&right, file_rate, sample_rate);
    }
    Ok(Track::new(left, right, sample_rate))
}

fn resample_linear(x: &[f32], from: f64, to: f64) -> Vec<f32> {
    if x.len() < 2 {
        return x.to_vec();
    }
    let n = ((x.len() as f64) * to / from) as usize;
    let step = from / to;
    (0..n)
        .map(|i| {
            let p = i as f64 * step;
            let j = (p as usize).min(x.len() - 2);
            let f = (p - j as f64) as f32;
            x[j] + (x[j + 1] - x[j]) * f
        })
        .collect()
}
