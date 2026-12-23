//! The beat model (feature `beat-this`): beat_this (CPJKU, MIT) checks the grid the quick analysis found.
//! The quick analysis is good at tempo (94% against Traktor) and at placing the line exactly on the hit, but
//! picks the offbeat in ~17% of tracks and bar 1 wrong in ~30%; beat_this gets those right (95% / 88% on a
//! 73-track, 7-genre test). So the quick tempo and exact line stay; the model decides which side of the beat
//! and which beat of the bar. It runs on three 30 s excerpts (at 25/50/75%), ~10 s a track instead of a minute.

use std::path::Path;
use std::sync::Mutex;

use beat_this::{BeatThis, RtenRuntime, Runtime};

type Model = <RtenRuntime as Runtime>::Model;

use crate::track::Track;

/// The model's frame rate.
const FPS: f64 = 50.0;
/// The model's input rate.
const RATE: u32 = 22_050;
const EXCERPT_S: usize = 30;

pub struct BeatModel {
    model: Mutex<BeatThis<Model>>,
}

/// What the model made of a grid.
#[derive(Clone, Debug, PartialEq)]
pub struct Checked {
    /// The grid's first downbeat, seconds: the quick one, moved half a beat and/or whole beats.
    pub grid_start: f64,
    /// Moved to the other side of the beat.
    pub flipped: bool,
    /// Beats bar 1 moved by (0–3).
    pub bar_shift: u8,
    /// How clearly the model's downbeats agree on bar 1, 0…1 (low: worth a look).
    pub bar_confidence: f64,
}

impl BeatModel {
    /// From the folder holding `mel_spectrogram.onnx` and `beat_this_small.onnx`.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let bt = BeatThis::new(&RtenRuntime, &dir.join("mel_spectrogram.onnx"), &dir.join("beat_this_small.onnx"))
            .map_err(|e| format!("beat model: {e}"))?;
        Ok(BeatModel { model: Mutex::new(bt) })
    }

    /// Check a grid (`bpm`, `grid_start` from the quick analysis) on `track` (any rate, resampled to 22.05 kHz).
    /// None when the track is too short or the model fails; then the quick grid stays.
    pub fn check(&self, track: &Track, bpm: f64, grid_start: f64) -> Option<Checked> {
        if bpm <= 0.0 { return None; }
        let mono = to_rate(track);
        let len = EXCERPT_S * RATE as usize;
        if mono.len() < len { return None; }
        // The model's activations on the track's timeline (zero where it didn't look).
        let frames = (mono.len() as f64 / RATE as f64 * FPS) as usize + 2;
        let (mut beat, mut down) = (vec![0.0f64; frames], vec![0.0f64; frames]);
        let sig = |x: f32| 1.0 / (1.0 + (-x as f64).exp());
        let mut bt = self.model.lock().ok()?;
        for frac in [0.25, 0.5, 0.75] {
            let start = ((mono.len() as f64 * frac) as usize).saturating_sub(len / 2).min(mono.len() - len);
            let r = bt.analyze_audio(&mono[start..start + len], RATE).ok()?;
            let off = (start as f64 / RATE as f64 * FPS).round() as usize;
            for (k, (b, d)) in r.beat_logits.iter().zip(&r.downbeat_logits).enumerate() {
                if off + k < frames { beat[off + k] = sig(*b); down[off + k] = sig(*d); }
            }
        }
        drop(bt);
        Some(decide(&beat, &down, frames as f64 / FPS, bpm, grid_start))
    }
}

/// Pick the side of the beat and bar 1 from the activations (frames at `FPS`, track `dur` seconds long).
fn decide(beat: &[f64], down: &[f64], dur: f64, bpm: f64, grid_start: f64) -> Checked {
    let p = 60.0 / bpm;
    let at = |v: &[f64], t: f64| {
        let f = t * FPS;
        let i = f.floor() as usize;
        if f < 0.0 || i + 1 >= v.len() { 0.0 } else { let w = f - i as f64; v[i] * (1.0 - w) + v[i + 1] * w }
    };
    let comb = |v: &[f64], ph: f64, step: f64| { let mut s = 0.0; let mut t = ph; while t < dur { s += at(v, t); t += step; } s };
    let g = grid_start.rem_euclid(p);
    let flipped = comb(beat, g + p / 2.0, p) > comb(beat, g, p);
    let ph = if flipped { g + p / 2.0 } else { g };
    // Bar 1: the beat of the bar the model's downbeats fold onto. Counted from the quick grid's bar 1.
    let first = if flipped { grid_start + p / 2.0 } else { grid_start };
    let base = ((first - ph) / p).round() as i64;           // which beat the quick bar 1 is, from `ph`
    let votes: Vec<f64> = (0..4).map(|k| comb(down, ph + k as f64 * p, 4.0 * p)).collect();
    let best = (0..4).max_by(|a, b| votes[*a].partial_cmp(&votes[*b]).unwrap()).unwrap();
    let mut sorted = votes.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let bar_confidence = if sorted[0] > 0.0 { (sorted[0] - sorted[1]) / sorted[0] } else { 0.0 };
    let bar_shift = (best as i64 - base).rem_euclid(4) as u8;
    // The earliest downbeat in the track (the grid's convention: bar 1 is the first downbeat).
    let mut start = ph + best as f64 * p;
    while start - 4.0 * p >= 0.0 { start -= 4.0 * p; }
    Checked { grid_start: start, flipped, bar_shift, bar_confidence }
}

/// Mono at 22.05 kHz (linear interpolation; the track is usually decoded at that rate already).
fn to_rate(track: &Track) -> Vec<f32> {
    let mono: Vec<f32> = track.left.iter().zip(&track.right).map(|(l, r)| 0.5 * (l + r)).collect();
    if (track.sample_rate - RATE as f64).abs() < 1.0 { return mono; }
    let step = track.sample_rate / RATE as f64;
    let n = (mono.len() as f64 / step) as usize;
    (0..n).map(|i| {
        let pos = i as f64 * step;
        let j = pos as usize;
        let f = (pos - j as f64) as f32;
        mono[j] * (1.0 - f) + mono.get(j + 1).copied().unwrap_or(mono[j]) * f
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Activations with beats every 0.5 s starting at 0.25 s, downbeats on every 4th from 1.25 s.
    fn activations(dur: f64) -> (Vec<f64>, Vec<f64>) {
        let n = (dur * FPS) as usize + 2;
        let (mut b, mut d) = (vec![0.0; n], vec![0.0; n]);
        let mut t = 0.25;
        let mut k = 0;
        while t < dur {
            let i = (t * FPS).round() as usize;
            b[i] = 1.0;
            if k % 4 == 2 { d[i] = 1.0; }   // 0.25 + 2×0.5 = 1.25 s
            t += 0.5;
            k += 1;
        }
        (b, d)
    }

    #[test]
    fn keeps_a_right_grid() {
        let (b, d) = activations(60.0);
        let c = decide(&b, &d, 60.0, 120.0, 1.25);
        assert!(!c.flipped);
        assert_eq!(c.bar_shift, 0);
        assert!((c.grid_start - 1.25).abs() < 1e-9, "{c:?}");
    }

    #[test]
    fn fixes_the_offbeat_and_bar_one() {
        let (b, d) = activations(60.0);
        // The quick grid on the offbeat (0.5 s), bar 1 two beats off.
        let c = decide(&b, &d, 60.0, 120.0, 0.5);
        assert!(c.flipped);
        assert!((c.grid_start - 1.25).abs() < 1e-9, "{c:?}");
        // On the beat, bar 1 one beat early: moved by a beat, the exact position kept.
        let c = decide(&b, &d, 60.0, 120.0, 0.753);
        assert!(!c.flipped);
        assert!((c.grid_start - 1.253).abs() < 1e-9, "{c:?}");
        assert_eq!(c.bar_shift, 1);
    }
}
