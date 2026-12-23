<h1 align="center">beatgrid</h1>

<p align="center">
  <b>BPM, beatgrid, key and loudness detection for DJ music, in pure Rust.</b><br>
  The tempo to 0.01 BPM, the first downbeat, a Camelot key and LUFS, in about 2 seconds a track. No Python, no ML runtime needed.
</p>

<p align="center">
  <a href="https://github.com/faboweb/beatgrid/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/faboweb/beatgrid/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://crates.io/crates/beatgrid"><img alt="crates.io" src="https://img.shields.io/crates/v/beatgrid.svg"></a>
  <a href="https://docs.rs/beatgrid"><img alt="docs.rs" src="https://img.shields.io/docsrs/beatgrid"></a>
  <a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="pure Rust" src="https://img.shields.io/badge/pure-Rust-orange.svg">
  <img alt="tempo agrees with Traktor 94%" src="https://img.shields.io/badge/tempo%20%3D%20Traktor-94%25-ff4d6d.svg">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/faboweb/beatgrid/main/docs/grid.svg" alt="beatgrid's grid over bars 17 to 20 of a 123 BPM track: every line lands on a kick, bar lines in red" width="100%">
</p>

```text
$ cargo run --release --example analyze -- track.mp3
track.mp3   123.00 BPM   downbeat 0.480 s   key 10A   beat confidence 1.00   -7.1 LUFS
```

- 🥁 **Tempo** to 0.001 BPM, fitted over the whole track, not a rounded guess.
- 📐 **A grid that lands on the kick**, not the offbeat hi-hat, with bar 1 on the downbeat.
- 🎹 **Key** in Camelot notation (`8A`, `11B`), ready for harmonic mixing.
- 🔊 **Loudness** (EBU R128 LUFS) and an energy rating from 1 to 10.
- 🎧 **Decodes** MP3, AAC/M4A, FLAC, WAV, AIFF and Ogg itself (symphonia).
- 🤖 **Optional** [beat_this](https://github.com/CPJKU/beat_this) neural check for harder tracks.

Built for constant-tempo electronic music: house, techno, electro, disco,
drum & bass. Pair it with [**cdj-export**](https://github.com/faboweb/cdj-export)
to write the grids onto a CDJ USB stick.

## Use

```rust
let a = beatgrid::analyze_file(std::path::Path::new("track.mp3"))?;
// a.bpm, a.grid_start (s, the first downbeat), a.key ("8A"),
// a.beat_confidence (0–1), a.key_confidence, a.lufs, a.energy (1–10)
```

On samples you already have, build a `beatgrid::Track` (stereo `f32` at
22.05 kHz, `analysis::RATE`) and call `beatgrid::analysis::analyze`.

## How it works

- **Tempo:** a spectral-flux onset curve, its autocorrelation folded into a
  DJ range (85–175 BPM by default, `TempoRange`), then refined to 0.001 BPM
  by fitting a line through the actual beats over the whole track.
- **Beat phase:** the kick, snare and low-end attacks vote between the
  onset phase and half a beat later, so offbeat hi-hats don't pull the grid
  off. The line is then snapped onto the attacks.
- **Bar 1:** the beat of the bar with the most bass energy.
- **Key:** a chromagram over the track matched against major and minor key
  profiles (a learned profile by default; Temperley and Krumhansl
  available).
- **Loudness:** EBU R128 integrated loudness (K-weighted, gated).

Against Traktor's grids on a mixed test set, the tempo matched in 94% of
tracks. The quick analysis picks the offbeat in about 17% of tracks and the
wrong bar 1 in about 30%.

## Optional: beat_this check (feature `beat-this`)

`beats::BeatModel` runs [beat_this](https://github.com/CPJKU/beat_this)
(via the MIT [beat-this](https://crates.io/crates/beat-this) crate) on
three 30 s excerpts to decide the side of the beat and bar 1, keeping the
quick tempo and exact line. On a 73-track, 7-genre test it got the beat
side right in 95% and bar 1 in 88% of tracks, for about 10 s a track.

```rust
let model = beatgrid::beats::BeatModel::load(models_dir)?; // mel_spectrogram.onnx + beat_this_small.onnx
let checked = model.check(&track, a.bpm, a.grid_start);   // Some(Checked { grid_start, bar_confidence, … })
```

The ONNX files come with the beat-this crate's repository.

## FAQ

### How do I detect the BPM and beatgrid of a track in Rust?

`beatgrid::analyze_file(path)` returns the BPM, the first downbeat in
seconds (`grid_start`) and how sure it is (`beat_confidence`). Every beat
after that is at `grid_start + n * 60 / bpm`.

### How accurate is it compared with Traktor, rekordbox or Serato?

On a mixed library the tempo matched Traktor's grid in 94% of tracks. The
quick analysis lands on the beat (rather than the offbeat) in about 83%
and on the right bar 1 in about 70%; the `beat-this` feature raises those
to 95% and 88%. Keys are less settled: like every key detector it
sometimes disagrees with rekordbox and Mixed In Key.

### Does it handle tempo changes?

No. It fits one constant tempo, which is right for most electronic music.
Live drummers, tempo ramps and edits with tempo changes get the average
tempo.

### Is there a Python version?

No. Python users usually reach for librosa, madmom or Essentia; beatgrid is
for Rust apps that want one dependency and no runtime.

### Can I use it in a commercial app?

Yes. It is MIT-licensed. The optional beat_this model weights have their own
licence (MIT for the code; check the model files you ship).

## Features

| Feature | Default | What |
|---|---|---|
| `decode` | yes | Decode MP3, AAC/M4A, FLAC, WAV, AIFF and Ogg with symphonia (`decode::decode_file`, `analyze_file`) |
| `beat-this` | no | The beat_this check above (`beats`) |

Set `BEATGRID_DEBUG=1` to print the phase votes and grid decisions.

## License

MIT
