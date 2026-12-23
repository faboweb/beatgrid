//! BPM detection, beatgrid (first downbeat), musical key (Camelot) and
//! loudness (LUFS) analysis for DJ music: constant-tempo house, techno,
//! electro, disco, drum & bass. Pure Rust; decodes MP3, AAC, FLAC, WAV, AIFF
//! and Ogg itself.
//!
//! ```no_run
//! let a = beatgrid::analyze_file(std::path::Path::new("track.mp3")).unwrap();
//! println!("{:.2} BPM, first downbeat at {:.3} s, key {}", a.bpm, a.grid_start, a.key);
//! ```
//!
//! * [`analysis`]: the analysis itself on decoded samples ([`analysis::analyze`]).
//! * [`decode`] (feature `decode`, default): audio files to samples, with symphonia.
//! * [`beats`] (feature `beat-this`): a second opinion on the beat phase and bar 1 from the beat_this model.
//! * [`grid`]: beatgrid arithmetic (snap, phase, next beat). [`keys`]: Camelot key helpers.

pub mod analysis;
#[cfg(feature = "beat-this")]
pub mod beats;
#[cfg(feature = "decode")]
pub mod decode;
pub mod grid;
pub mod keys;
pub mod track;

pub use analysis::{Analysis, TempoRange};
pub use track::Track;

/// Decode `path` and analyse it with the default tempo range (85–175 BPM).
#[cfg(feature = "decode")]
pub fn analyze_file(path: &std::path::Path) -> Result<Analysis, decode::DecodeError> {
    let track = decode::decode_file(path, analysis::RATE)?;
    Ok(analysis::analyze(&track, TempoRange::default()))
}
