# beatgrid

Tempo, beatgrid, key and loudness analysis for DJ music, in pure Rust: the
BPM to 0.01, the first downbeat, a Camelot key and integrated loudness for
constant-tempo tracks (house, techno, electro, disco, drum & bass, …).

```text
$ cargo run --release --example analyze -- track.mp3
track.mp3   123.00 BPM   downbeat 0.480 s   key 10A   beat confidence 1.00   -7.1 LUFS
```

About 2–3 seconds per track on an Apple-silicon Mac.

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

## Features

| Feature | Default | What |
|---|---|---|
| `decode` | yes | Decode MP3, AAC/M4A, FLAC, WAV, AIFF and Ogg with symphonia (`decode::decode_file`, `analyze_file`) |
| `beat-this` | no | The beat_this check above (`beats`) |

Set `BEATGRID_DEBUG=1` to print the phase votes and grid decisions.

## License

MIT
