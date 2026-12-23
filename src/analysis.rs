//! Track analysis: tempo and beatgrid (BPM, first downbeat) and key, for tracks no DJ app analysed yet or
//! to check one that did. Same approach as the usual tools (Essentia, madmom),
//! written for constant-tempo DJ music:
//!
//! - beats: an onset-strength curve (spectral flux), its autocorrelation for the tempo (folded into a DJ
//!   range), then the BPM refined to 0.01 over the whole track by lining a comb of beats up with the onsets;
//!   bar 1 is the beat phase with the most kick/bass energy;
//! - key: a chromagram summed over the track, matched against major and minor key profiles.

use std::sync::Arc;

use rustfft::{num_complex::Complex, Fft, FftPlanner};

use crate::keys;
use crate::track::Track;

/// What analysis found.
#[derive(Clone, Debug, PartialEq)]
pub struct Analysis {
    /// Beats per minute, 0 = no steady beat found.
    pub bpm: f64,
    /// Seconds of the first downbeat (bar 1's first beat, the earliest one in the track).
    pub grid_start: f64,
    /// Camelot ("8A"), empty when there's no clear key.
    pub key: String,
    /// How sure the beat is, 0…1 (how much of the onset energy sits on the grid).
    pub beat_confidence: f64,
    /// How sure the key is, 0…1 (the best key's lead over the next one).
    pub key_confidence: f64,
    /// Integrated loudness, LUFS (EBU R128: K-weighted, gated). None for silence.
    pub lufs: Option<f64>,
    /// 1 (ambient) … 10 (peak time): loudness, brightness, how driving the beat is, tempo.
    pub energy: u8,
}

/// Sample rate analysis runs at: plenty for beats and pitch up to ~5 kHz, and 2× cheaper than 44.1 kHz.
pub const RATE: f64 = 22_050.0;
const FRAME: usize = 1024;
const HOP: usize = 256;

/// Tempo range the answer is folded into (a 70 BPM half-time reading becomes 140, 190 becomes 95).
#[derive(Clone, Copy, Debug)]
pub struct TempoRange {
    pub min: f64,
    pub max: f64,
}

impl Default for TempoRange {
    fn default() -> Self {
        TempoRange { min: 85.0, max: 175.0 }
    }
}

/// Analyse a decoded track (any sample rate; it's resampled to `RATE` mono internally).
pub fn analyze(track: &Track, range: TempoRange) -> Analysis {
    analyze_with(track, range, KeyProfile::Learned)
}

pub fn analyze_with(track: &Track, range: TempoRange, profile: KeyProfile) -> Analysis {
    let mono = to_mono(track);
    let spec = Spectrogram::new(&mono, FRAME, HOP);
    let (onset, low) = onset_curves(&spec);
    let kick = kick_curve(&spec);
    let bands = band_energies(&spec);
    let fps = RATE / HOP as f64;
    let (bpm, onset_phase, beat_confidence) = tempo_and_phase(&onset, fps, range);
    // The tempo to ~0.001 BPM: a line through the actual beats (over 7 minutes, 0.04 BPM off is a third
    // of a beat of drift by the end).
    let (bpm, onset_phase) = if bpm > 0.0 { fit_beats(&onset, fps, bpm, onset_phase) } else { (bpm, onset_phase) };
    // The beat is the kick: lock the phase on the low end, so hi-hats on the offbeats don't pull it half a
    // beat off (they're often the loudest onsets).
    // The phase from all onsets is precise but can sit on the offbeat (hi-hats); the beat is where the
    // kick, snare and low-end attacks are: they vote between it and half a beat later (86% right against
    // Traktor's grids, where any one of them alone is 81–85%).
    let phase_frames = if bpm > 0.0 {
        let p = 60.0 * fps / bpm;
        let snare = band_flux(&spec, 150.0, 400.0);
        let share = |c: &[f32], ph: f64| { let (a, b) = (comb(c, p, ph), comb(c, p, ph + p / 2.0)); a / (a + b).max(1e-9) };
        let vote = share(&kick, onset_phase) + share(&snare, onset_phase) + share(&low, onset_phase);
        if std::env::var("BEATGRID_DEBUG").is_ok() {
            eprintln!("phase {onset_phase:.2} frames of {p:.2}; kick {:.2} snare {:.2} low {:.2} all {:.2} → vote {vote:.2}",
                      share(&kick, onset_phase), share(&snare, onset_phase), share(&low, onset_phase), share(&onset, onset_phase));
        }
        if vote >= 1.5 { onset_phase } else { (onset_phase + p / 2.0) % p }
    } else { 0.0 };
    let grid_start = if bpm > 0.0 { first_downbeat(&low, &bands, fps, bpm, phase_frames) } else { 0.0 };
    // The beat is where the bass spikes, not somewhere in it: move the grid onto the attacks.
    let grid_start = if bpm > 0.0 { snap_to_attacks(&mono, bpm, grid_start) } else { 0.0 };
    let (key, key_confidence) = detect_key(&mono, profile);
    let lufs = loudness(track);
    let energy = energy_level(lufs, brightness(&spec), beat_confidence, bpm);
    Analysis { bpm, grid_start, key, beat_confidence, key_confidence, lufs, energy }
}

// MARK: Loudness and energy

/// A biquad, run over a whole signal.
fn biquad(x: &[f32], b: [f64; 3], a: [f64; 3]) -> Vec<f64> {
    let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
    x.iter().map(|&v| {
        let v = v as f64;
        let y = (b[0] * v + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2) / a[0];
        x2 = x1; x1 = v; y2 = y1; y1 = y;
        y
    }).collect()
}

/// EBU R128 / ITU-R BS.1770 integrated loudness: K-weighting (high shelf + high pass, designed for the
/// track's own rate), 400 ms blocks every 100 ms, gated at −70 LUFS and then 10 LU under the mean.
pub fn loudness(track: &Track) -> Option<f64> {
    use std::f64::consts::PI;
    let fs = track.sample_rate;
    // The standard's filters, from their analogue prototypes (same as pyloudnorm's).
    let shelf = {
        let (g, q, fc) = (3.999_843_853_973_347, 0.707_175_236_955_419_6, 1_681.974_450_955_533);
        let k = (PI * fc / fs).tan();
        let (vh, vb) = (10f64.powf(g / 20.0), 10f64.powf(g / 20.0).powf(0.499_666_774_154_541_6));
        let a0 = 1.0 + k / q + k * k;
        ([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
         [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])
    };
    let pass = {
        let (q, fc) = (0.500_327_037_323_877_3, 38.135_470_876_024_44);
        let k = (PI * fc / fs).tan();
        let a0 = 1.0 + k / q + k * k;
        ([1.0, -2.0, 1.0], [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])
    };
    let weigh = |ch: &[f32]| {
        let s: Vec<f32> = biquad(ch, shelf.0, shelf.1).into_iter().map(|v| v as f32).collect();
        biquad(&s, pass.0, pass.1)
    };
    let (l, r) = (weigh(&track.left), weigh(&track.right));
    let (block, step) = ((0.4 * fs) as usize, (0.1 * fs) as usize);
    if l.len() < block { return None; }
    let mut sq = Vec::with_capacity(l.len() + 1);
    sq.push(0.0);
    for i in 0..l.len() { sq.push(sq[i] + l[i] * l[i] + r[i] * r[i]); }
    let power: Vec<f64> = (0..=(l.len() - block) / step).map(|i| (sq[i * step + block] - sq[i * step]) / block as f64).collect();
    let lufs = |p: f64| -0.691 + 10.0 * p.log10();
    let gated = |min: f64| -> Option<f64> {
        let v: Vec<f64> = power.iter().copied().filter(|p| *p > 0.0 && lufs(*p) > min).collect();
        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    };
    let mean = gated(-70.0)?;
    Some(lufs(gated(lufs(mean) - 10.0)?))
}

/// Share of the spectrum's energy above 2 kHz (hats, synths, vocals' air: the "bright" in a peak-time track).
fn brightness(spec: &Spectrogram) -> f64 {
    let split = (2_000.0 / (RATE / FRAME as f64)) as usize;
    let (mut hi, mut all) = (0.0f64, 0.0f64);
    for f in &spec.frames {
        for (i, v) in f.iter().enumerate() {
            let e = (*v as f64) * (*v as f64);
            all += e;
            if i >= split { hi += e; }
        }
    }
    if all > 0.0 { hi / all } else { 0.0 }
}

/// 1–10, like Mixed In Key's energy levels: loudness counts most (−18 LUFS … −6 LUFS), then brightness,
/// how steady and present the beat is, and tempo (90 … 150 BPM).
fn energy_level(lufs: Option<f64>, bright: f64, beat_confidence: f64, bpm: f64) -> u8 {
    let Some(lufs) = lufs else { return 1 };
    let unit = |v: f64, lo: f64, hi: f64| ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
    let score = 0.45 * unit(lufs, -18.0, -6.0) + 0.2 * unit(bright, 0.02, 0.2) + 0.2 * beat_confidence.clamp(0.0, 1.0)
        + 0.15 * unit(bpm, 90.0, 150.0);
    (1.0 + 9.0 * score).round().clamp(1.0, 10.0) as u8
}

// MARK: Audio prep

/// Mono at `RATE` (linear resampling: fine for onsets and chroma, nothing here needs more).
fn to_mono(track: &Track) -> Vec<f32> {
    let n = track.frames();
    let step = track.sample_rate / RATE;
    let out_n = (n as f64 / step) as usize;
    let mut out = Vec::with_capacity(out_n);
    for i in 0..out_n {
        let pos = i as f64 * step;
        let j = pos as usize;
        let f = (pos - j as f64) as f32;
        let a = 0.5 * (track.left[j] + track.right[j]);
        let b = if j + 1 < n { 0.5 * (track.left[j + 1] + track.right[j + 1]) } else { a };
        out.push(a + (b - a) * f);
    }
    out
}

/// Magnitude spectrogram, Hann-windowed.
struct Spectrogram {
    frames: Vec<Vec<f32>>,
}

impl Spectrogram {
    fn new(x: &[f32], size: usize, hop: usize) -> Self {
        let fft: Arc<dyn Fft<f32>> = FftPlanner::new().plan_fft_forward(size);
        let window: Vec<f32> = (0..size).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / size as f32).cos()).collect();
        let mut buf = vec![Complex::new(0.0f32, 0.0); size];
        let mut frames = Vec::new();
        let mut start = 0;
        while start + size <= x.len() {
            for i in 0..size {
                buf[i] = Complex::new(x[start + i] * window[i], 0.0);
            }
            fft.process(&mut buf);
            frames.push(buf[..size / 2].iter().map(|c| c.norm()).collect());
            start += hop;
        }
        Spectrogram { frames }
    }
}

// MARK: Beats

/// Onset strength per frame (log spectral flux, all bands) and the same for the low end only (kick + bass,
/// for finding the downbeat). Both have their local average removed, so steady parts sit at zero.
fn onset_curves(spec: &Spectrogram) -> (Vec<f32>, Vec<f32>) {
    let bins = FRAME / 2;
    let hz_per_bin = RATE as f32 / FRAME as f32;
    let top = ((8_000.0 / hz_per_bin) as usize).min(bins);
    let low_top = (150.0 / hz_per_bin) as usize + 1;
    let mut prev = vec![0.0f32; bins];
    let mut all = Vec::with_capacity(spec.frames.len());
    let mut low = Vec::with_capacity(spec.frames.len());
    for f in &spec.frames {
        let (mut a, mut l) = (0.0f32, 0.0f32);
        for b in 1..top {
            let v = (1.0 + 100.0 * f[b]).ln();
            let d = (v - prev[b]).max(0.0);
            a += d;
            if b < low_top { l += d; }
            prev[b] = v;
        }
        all.push(a);
        low.push(l);
    }
    (detrend(&all), detrend(&low))
}

/// Minus a moving average (~0.5 s), half-wave rectified.
fn detrend(x: &[f32]) -> Vec<f32> {
    let w = 43usize;
    let mut out = vec![0.0f32; x.len()];
    let mut sum = 0.0f32;
    for i in 0..x.len() {
        sum += x[i];
        if i >= w { sum -= x[i - w]; }
        let mean = sum / (i + 1).min(w) as f32;
        out[i] = (x[i] - mean).max(0.0);
    }
    out
}

/// Value of `x` at a fractional frame (linear).
fn at(x: &[f32], t: f64) -> f32 {
    if t < 0.0 { return 0.0; }
    let i = t as usize;
    if i + 1 >= x.len() { return 0.0; }
    let f = (t - i as f64) as f32;
    x[i] + (x[i + 1] - x[i]) * f
}

/// Energy on a beat comb: period `p` frames from phase `phase`, summed over the track.
fn comb(x: &[f32], p: f64, phase: f64) -> f64 {
    let mut s = 0.0f64;
    let mut t = phase;
    while t < x.len() as f64 {
        // A little width around each beat: onsets smear over a frame or two.
        s += (at(x, t - 1.0) * 0.5 + at(x, t) + at(x, t + 1.0) * 0.5) as f64;
        t += p;
    }
    s
}

/// The tempo (BPM), the beat phase (frames) and a confidence.
fn tempo_and_phase(onset: &[f32], fps: f64, range: TempoRange) -> (f64, f64, f64) {
    if onset.len() < (fps * 10.0) as usize { return (0.0, 0.0, 0.0); }
    // Silence or a drone: no onsets to lock a grid to.
    if onset.iter().map(|v| *v as f64).sum::<f64>() < 1e-3 * onset.len() as f64 { return (0.0, 0.0, 0.0); }
    // 1. Autocorrelation over lags for 60…200 BPM, weighted by their harmonics.
    let lag_of = |bpm: f64| 60.0 * fps / bpm;
    let max_lag = lag_of(55.0).ceil() as usize + 2;
    let ac: Vec<f64> = (0..max_lag)
        .map(|lag| onset.iter().zip(&onset[lag.min(onset.len())..]).map(|(a, b)| (*a as f64) * (*b as f64)).sum())
        .collect();
    let ac_at = |lag: f64| {
        let i = lag as usize;
        if i + 1 >= ac.len() { return 0.0; }
        let f = lag - i as f64;
        ac[i] + (ac[i + 1] - ac[i]) * f
    };
    let mut best = (0.0, f64::MIN);
    let mut bpm = 60.0;
    while bpm <= 200.0 {
        let l = lag_of(bpm);
        let s = ac_at(l) + 0.5 * ac_at(2.0 * l) + 0.25 * ac_at(4.0 * l);
        if s > best.1 { best = (bpm, s); }
        bpm += 0.25;
    }
    let mut bpm = best.0;
    if bpm <= 0.0 { return (0.0, 0.0, 0.0); }
    while bpm < range.min { bpm *= 2.0; }
    while bpm >= range.max { bpm /= 2.0; }

    // 2. Refine: the comb that lines up best with the onsets over the whole track (coarse, then fine).
    let search = |center: f64, half: f64, step: f64| -> (f64, f64, f64) {
        let mut best = (center, 0.0, f64::MIN);
        let mut b = center - half;
        while b <= center + half {
            let p = lag_of(b);
            let mut ph = 0.0;
            while ph < p {
                let s = comb(onset, p, ph);
                if s > best.2 { best = (b, ph, s); }
                ph += 0.5;
            }
            b += step;
        }
        best
    };
    let coarse = search(bpm, 2.0, 0.05);
    let fine = search(coarse.0, 0.06, 0.005);
    let (bpm, phase) = (fine.0, fine.1);
    // DJ tracks are mostly at whole or half BPM: snap when within 0.02 of one.
    let snapped = (bpm * 2.0).round() / 2.0;
    let bpm = if (bpm - snapped).abs() < 0.02 { snapped } else { (bpm * 100.0).round() / 100.0 };
    // Phase again for the final BPM.
    let p = lag_of(bpm);
    let mut best_phase = (phase, f64::MIN);
    let mut ph = 0.0;
    while ph < p {
        let s = comb(onset, p, ph);
        if s > best_phase.1 { best_phase = (ph, s); }
        ph += 0.25;
    }
    // Confidence: on-grid energy against the average over all phases.
    let total: f64 = onset.iter().map(|v| *v as f64).sum::<f64>().max(1e-9);
    let beats = onset.len() as f64 / p;
    let confidence = ((best_phase.1 / beats) / (total / onset.len() as f64) / 4.0).clamp(0.0, 1.0);
    (bpm, best_phase.0, confidence)
}

/// Kick likelihood per frame: a low-end attack and a mid click (1–5 kHz) at the same time. An offbeat bass
/// note is low only and a hi-hat high only, so neither scores.
fn kick_curve(spec: &Spectrogram) -> Vec<f32> {
    let hz_per_bin = RATE as f32 / FRAME as f32;
    let band = |lo: f32, hi: f32| ((lo / hz_per_bin) as usize, (hi / hz_per_bin) as usize + 1);
    let ((l0, l1), (m0, m1)) = (band(30.0, 150.0), band(1_000.0, 5_000.0));
    let flux = |b0: usize, b1: usize| -> Vec<f32> {
        let mut prev = vec![0.0f32; b1];
        let out: Vec<f32> = spec.frames.iter().map(|f| {
            let mut d = 0.0;
            for b in b0..b1 {
                let v = (1.0 + 100.0 * f[b]).ln();
                d += (v - prev[b]).max(0.0);
                prev[b] = v;
            }
            d
        }).collect();
        detrend(&out)
    };
    let (low, mid) = (flux(l0, l1), flux(m0, m1));
    let norm = |x: &[f32]| { let m = x.iter().sum::<f32>() / x.len().max(1) as f32; if m > 0.0 { 1.0 / m } else { 0.0 } };
    let (nl, nm) = (norm(&low), norm(&mid));
    low.iter().zip(&mid).map(|(a, b)| (a * nl * b * nm).sqrt()).collect()
}

/// Coarse spectrum per frame: 12 log-spaced bands, log energy (for bar-to-bar change).
fn band_energies(spec: &Spectrogram) -> Vec<[f32; 12]> {
    let hz_per_bin = RATE as f32 / FRAME as f32;
    let edges: Vec<usize> = (0..=12).map(|i| ((40.0 * (10_000.0f32 / 40.0).powf(i as f32 / 12.0)) / hz_per_bin) as usize).collect();
    spec.frames.iter().map(|f| {
        let mut e = [0.0f32; 12];
        for i in 0..12 {
            let s: f32 = f[edges[i]..edges[i + 1].max(edges[i] + 1).min(f.len())].iter().map(|v| v * v).sum();
            e[i] = (1.0 + 1_000.0 * s).ln();
        }
        e
    }).collect()
}

/// Refine tempo and phase by fitting a line through the beats: near each expected beat, the onset peak
/// (sub-frame, by parabola) if it's a clear one; least squares over all of them, dropping beats more than
/// 15 ms off and fitting again. Whole or half BPM wins when it's within the fit's own error.
fn fit_beats(onset: &[f32], fps: f64, bpm: f64, phase: f64) -> (f64, f64) {
    let p = 60.0 * fps / bpm;
    let reach = (0.04 * fps).max(2.0); // ±40 ms
    let mut pts: Vec<(f64, f64)> = Vec::new(); // (beat index, frame)
    let mut strengths: Vec<f32> = Vec::new();
    let mut k = 0usize;
    loop {
        let expect = phase + k as f64 * p;
        if expect + reach + 2.0 >= onset.len() as f64 { break; }
        let (lo, hi) = ((expect - reach).max(1.0) as usize, (expect + reach) as usize);
        let mut best = lo;
        for i in lo..=hi { if onset[i] > onset[best] { best = i; } }
        let (a, b, c) = (onset[best - 1], onset[best], onset[best + 1]);
        let d = if a - 2.0 * b + c < 0.0 { 0.5 * (a - c) / (a - 2.0 * b + c) } else { 0.0 };
        pts.push((k as f64, best as f64 + d.clamp(-0.5, 0.5) as f64));
        strengths.push(b);
        k += 1;
    }
    if pts.len() < 32 { return (bpm, phase); }
    // Only clear beats: above the median onset strength at beat positions.
    let mut sorted = strengths.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = sorted[sorted.len() / 2];
    let mut use_: Vec<(f64, f64)> = pts.iter().zip(&strengths).filter(|(_, s)| **s >= median && **s > 0.0).map(|(p, _)| *p).collect();
    let fit = |v: &[(f64, f64)]| -> Option<(f64, f64)> {
        let n = v.len() as f64;
        if n < 16.0 { return None; }
        let (sx, sy) = v.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
        let (mx, my) = (sx / n, sy / n);
        let (mut sxx, mut sxy) = (0.0, 0.0);
        for (x, y) in v { sxx += (x - mx) * (x - mx); sxy += (x - mx) * (y - my); }
        if sxx <= 0.0 { return None; }
        let slope = sxy / sxx;
        Some((slope, my - slope * mx))
    };
    let tol = 0.015 * fps;
    for _ in 0..3 {
        let Some((slope, icept)) = fit(&use_) else { return (bpm, phase) };
        use_.retain(|(x, y)| (y - (icept + slope * x)).abs() <= tol);
        let _ = (slope, icept);
    }
    let Some((slope, icept)) = fit(&use_) else { return (bpm, phase) };
    let fitted = 60.0 * fps / slope;
    if std::env::var("BEATGRID_DEBUG").is_ok() {
        eprintln!("fit: {} of {} beats kept, {:.3} BPM", use_.len(), pts.len(), fitted);
        // Per minute: how far the onsets near each beat sit from the fitted line (ms), and how many are clear.
        let per_min = (bpm) as usize;
        for (m, chunk) in pts.chunks(per_min).enumerate() {
            let res: Vec<f64> = chunk.iter().zip(&strengths[m * per_min..]).filter(|(_, s)| **s >= median)
                .map(|((x, y), _)| (y - (icept + slope * x)) / fps * 1000.0).collect();
            let mut r = res.clone();
            r.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = r.get(r.len() / 2).copied().unwrap_or(f64::NAN);
            let near = res.iter().filter(|v| v.abs() < 15.0).count();
            eprintln!("  minute {m}: {} clear beats, median off {:+.1} ms, {} within 15 ms", res.len(), med, near);
        }
    }
    // Off by more than a percent from the search: the fit locked onto something else; keep the search.
    if (fitted / bpm - 1.0).abs() > 0.01 { return (bpm, phase); }
    // A whole or half BPM, if it keeps the beats within 5 ms over the whole span the fit covered.
    let span = use_.last().map(|p| p.0).unwrap_or(0.0) - use_.first().map(|p| p.0).unwrap_or(0.0);
    let nice = (fitted * 2.0).round() / 2.0;
    let drift_frames = span * (60.0 * fps / nice - slope).abs();
    let bpm = if drift_frames < 0.005 * fps { nice } else { (fitted * 1000.0).round() / 1000.0 };
    let p = 60.0 * fps / bpm;
    // Phase for that tempo: through the middle of the fitted beats.
    let mid_x = (use_.first().map(|p| p.0).unwrap_or(0.0) + use_.last().map(|p| p.0).unwrap_or(0.0)) / 2.0;
    let mid_y = icept + slope * mid_x;
    ((bpm), (mid_y - mid_x * p).rem_euclid(p))
}

/// Attack strength (log spectral flux) in one band, local average removed.
fn band_flux(spec: &Spectrogram, lo: f32, hi: f32) -> Vec<f32> {
    let hz = RATE as f32 / FRAME as f32;
    let (a, b) = ((lo / hz) as usize, (hi / hz) as usize + 1);
    let mut prev = vec![0.0f32; b];
    let out: Vec<f32> = spec.frames.iter().map(|f| {
        let mut d = 0.0;
        for i in a..b { let v = (1.0 + 100.0 * f[i]).ln(); d += (v - prev[i]).max(0.0); prev[i] = v; }
        d
    }).collect();
    detrend(&out)
}

/// Where the onset curve puts an attack relative to when it's heard (measured against Traktor's grids).
/// Kept for the tests' arithmetic: the grid now snaps onto the attacks themselves (`snap_to_attacks`).
pub const ONSET_DELAY: f64 = 0.0;

/// Move the grid so its beats sit where the bass attacks begin: around each beat, find where the low end
/// (< 150 Hz) rises fastest (1 ms steps, within 30 ms), then back to where that rise starts; the grid moves
/// by the median of those differences — only when they agree (middle half within 12 ms), else it stays.
fn snap_to_attacks(mono: &[f32], bpm: f64, grid_start: f64) -> f64 {
    // Low-end envelope: a 150 Hz low-pass, rectified, smoothed over ~2 ms.
    let a = (-2.0 * std::f64::consts::PI * 150.0 / RATE).exp() as f32;
    let s = (-1.0 / (0.002 * RATE)).exp() as f32;
    let (mut lp, mut env) = (0.0f32, 0.0f32);
    let envelope: Vec<f32> = mono.iter().map(|x| {
        lp = a * lp + (1.0 - a) * x;
        env = s * env + (1.0 - s) * lp.abs();
        env
    }).collect();
    let beat = 60.0 / bpm;
    let step = (RATE * 0.001) as usize; // 1 ms
    let window = 0.03;
    let mut diffs: Vec<f64> = Vec::new();
    let mut t = grid_start;
    while t + window < mono.len() as f64 / RATE && diffs.len() < 600 {
        let (lo, hi) = (((t - window).max(0.0) * RATE) as usize, ((t + window) * RATE) as usize);
        let mut best = (0usize, 0.0f32);
        let mut i = lo;
        while i + step < hi.min(envelope.len()) {
            let rise = envelope[i + step] - envelope[i];
            if rise > best.1 { best = (i, rise); }
            i += step;
        }
        if best.1 > 0.0 {
            // From the steepest point back to where the rise begins (the start of the spike, as DJs and
            // Mixxx/Serato place beats; Traktor's markers sit a little later), at most 30 ms back.
            let quarter = (RATE * 0.00025).max(1.0) as usize;
            let floor = best.0.saturating_sub((RATE * 0.03) as usize);
            let mut j = best.0;
            while j >= floor + quarter && envelope[j - quarter] < envelope[j] { j -= quarter; }
            diffs.push(j as f64 / RATE - t);
        }
        t += beat;
    }
    if std::env::var("BEATGRID_DEBUG").is_ok() {
        // Where the grid sits in the kick: the low end's valley before it and its peak after it (ms).
        let (mut valleys, mut peaks) = (Vec::new(), Vec::new());
        let mut t = grid_start;
        while t + 0.1 < mono.len() as f64 / RATE && valleys.len() < 600 {
            let at = |x: f64| (x * RATE) as usize;
            let (v0, g, p1) = (at((t - 0.04).max(0.0)), at(t), at(t + 0.08));
            if let Some((vi, _)) = envelope[v0..g].iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()) {
                valleys.push((v0 + vi) as f64 / RATE - t);
            }
            if let Some((pi, _)) = envelope[g..p1].iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()) {
                peaks.push((g + pi) as f64 / RATE - t);
            }
            t += beat;
        }
        let med = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v.get(v.len() / 2).copied().unwrap_or(f64::NAN) * 1000.0 };
        eprintln!("kick shape around the grid: valley {:+.1} ms, peak {:+.1} ms (median over {} beats)",
                  med(&mut valleys), med(&mut peaks), peaks.len());
    }
    if diffs.len() < 16 { return grid_start; }
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let shift = diffs[diffs.len() / 2];
    // Only when the attacks agree: a bassline next to the kick (Born Slippy) scatters them, and then the
    // onset grid is the better one.
    let spread = diffs[diffs.len() * 3 / 4] - diffs[diffs.len() / 4];
    if spread > 0.012 { return grid_start; }
    // Only ever earlier: the onset grid already sits at the start of the rise or just after it; the steepest
    // point lies later, inside the rise (STFU: +18 ms, in the middle of the kick).
    if shift > 0.0 { return grid_start; }
    if std::env::var("BEATGRID_DEBUG").is_ok() {
        let q = |f: f64| diffs[((diffs.len() - 1) as f64 * f) as usize] * 1000.0;
        eprintln!("snap: {} beats, attack − grid (ms): 10% {:+.1}  25% {:+.1}  median {:+.1}  75% {:+.1}  90% {:+.1}",
                  diffs.len(), q(0.1), q(0.25), q(0.5), q(0.75), q(0.9));
    }
    let bar = 4.0 * beat;
    let mut g = grid_start + shift;
    while g < 0.0 { g += bar; }
    while g - bar >= 0.0 { g -= bar; }
    g
}

/// Seconds of the earliest downbeat. Of the 4 beats in a bar, the one where the sound changes most (parts come
/// in and out on downbeats: the beat after it differs most from the beat before), with the low-end
/// accent as a smaller second vote.
fn first_downbeat(low: &[f32], bands: &[[f32; 12]], fps: f64, bpm: f64, phase: f64) -> f64 {
    let p = 60.0 * fps / bpm;
    let mean = |a: f64, b: f64| -> Option<[f32; 12]> {
        let (a, b) = (a.max(0.0) as usize, (b as usize).min(bands.len()));
        if b <= a { return None; }
        let mut m = [0.0f32; 12];
        for f in &bands[a..b] { for i in 0..12 { m[i] += f[i]; } }
        for v in &mut m { *v /= (b - a) as f32; }
        Some(m)
    };
    let mut change = [0.0f64; 4];
    let mut accent = [0.0f64; 4];
    for k in 0..4 {
        let mut t = phase + k as f64 * p;
        while t < bands.len() as f64 {
            if let (Some(before), Some(after)) = (mean(t - p, t), mean(t, t + p)) {
                change[k] += before.iter().zip(&after).map(|(x, y)| (x - y).abs() as f64).sum::<f64>();
            }
            t += 4.0 * p;
        }
        accent[k] = comb(low, 4.0 * p, phase + k as f64 * p);
    }
    let norm = |x: &[f64; 4]| { let m = x.iter().sum::<f64>(); if m > 0.0 { x.map(|v| v / m) } else { *x } };
    let (mut c, a) = (norm(&change), norm(&accent));
    // A track that doesn't change bar to bar (a loop, a drone) gives no vote here: the accent decides.
    let spread = c.iter().cloned().fold(f64::MIN, f64::max) - c.iter().cloned().fold(f64::MAX, f64::min);
    if spread < 0.02 { c = [0.0; 4]; }
    let mut best = (0usize, f64::MIN);
    for k in 0..4 {
        let s = c[k] + 0.5 * a[k];
        if s > best.1 { best = (k, s); }
    }
    let bar = 4.0 * p;
    let mut t = phase + best.0 as f64 * p;
    while t - bar >= 0.0 { t -= bar; }
    // Frame index → seconds at the centre of the frame's window.
    let mut s = (t * HOP as f64 + FRAME as f64 / 2.0) / RATE + ONSET_DELAY;
    while s - bar / fps >= 0.0 { s -= bar / fps; }
    s
}

// MARK: Key

/// Key profiles for major and minor (Temperley, Krumhansl–Kessler): weight of each scale degree.
const MAJOR_PROFILE: [f64; 12] = [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0];
const MINOR_PROFILE: [f64; 12] = [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0];
/// Learned from real tracks (peak chroma with tuning, 200 tracks of electronic music with known keys):
/// 74% exact and 12% neighbouring on 200 others, against 36–44% for the textbook profiles.
const LEARNED_MAJOR: [f64; 12] = [0.111, 0.068, 0.091, 0.068, 0.101, 0.081, 0.069, 0.105, 0.068, 0.087, 0.062, 0.089];
const LEARNED_MINOR: [f64; 12] = [0.125, 0.07, 0.086, 0.086, 0.076, 0.079, 0.068, 0.114, 0.074, 0.068, 0.083, 0.071];
const KK_MAJOR: [f64; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const KK_MINOR: [f64; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

/// Which key profiles to match against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyProfile {
    Learned,
    Temperley,
    Krumhansl,
}

/// For tuning (examples): how strongly several candidate curves mark the beat at `beat_frames` phase versus
/// half a beat later, for a known BPM. Returns (name, on, off) per curve.
#[doc(hidden)]
pub fn beat_vs_offbeat(track: &Track, bpm: f64, first_beat_s: f64) -> Vec<(&'static str, f64, f64)> {
    let mono = to_mono(track);
    let spec = Spectrogram::new(&mono, FRAME, HOP);
    let fps = RATE / HOP as f64;
    let p = 60.0 * fps / bpm;
    let ph = ((first_beat_s * RATE - FRAME as f64 / 2.0) / HOP as f64).rem_euclid(p);
    let hz = RATE as f32 / FRAME as f32;
    let level = |lo: f32, hi: f32| -> Vec<f32> {
        let (a, b) = ((lo / hz) as usize, (hi / hz) as usize + 1);
        spec.frames.iter().map(|f| f[a..b].iter().sum::<f32>()).collect()
    };
    let flux = |lo: f32, hi: f32| -> Vec<f32> {
        let (a, b) = ((lo / hz) as usize, (hi / hz) as usize + 1);
        let mut prev = vec![0.0f32; b];
        let out: Vec<f32> = spec.frames.iter().map(|f| {
            let mut d = 0.0;
            for i in a..b { let v = (1.0 + 100.0 * f[i]).ln(); d += (v - prev[i]).max(0.0); prev[i] = v; }
            d
        }).collect();
        detrend(&out)
    };
    let (all, low) = onset_curves(&spec);
    let curves: Vec<(&'static str, Vec<f32>)> = vec![
        ("all-flux", all), ("low-flux<150", low), ("kick(low×mid)", kick_curve(&spec)),
        ("sub-flux 30-80", flux(30.0, 80.0)), ("mid-flux 1-5k", flux(1_000.0, 5_000.0)), ("high-flux 6k+", flux(6_000.0, 10_000.0)),
        ("snare 150-400", flux(150.0, 400.0)), ("sub-level 30-80", level(30.0, 80.0)), ("low-level 40-110", level(40.0, 110.0)),
    ];
    // Shift by the measured ~59 ms detector lead so "on" lines up with the onsets.
    let lead = 0.059 * fps;
    curves.into_iter().map(|(n, c)| (n, comb(&c, p, ph - lead), comb(&c, p, ph - lead + p / 2.0))).collect()
}

/// For research (examples): where a grid (`bpm`, `first_beat_s`) sits inside the kicks — the low end's
/// valley before each beat and its peak after it (median ms) — and how much the real beats drift from a
/// constant grid: the beat-to-onset offset per minute (ms), from the onset peaks nearest each beat.
#[doc(hidden)]
pub fn grid_diagnostics(track: &Track, bpm: f64, first_beat_s: f64) -> (f64, f64, Vec<f64>) {
    let mono = to_mono(track);
    let a = (-2.0 * std::f64::consts::PI * 150.0 / RATE).exp() as f32;
    let sm = (-1.0 / (0.002 * RATE)).exp() as f32;
    let (mut lp, mut env) = (0.0f32, 0.0f32);
    let envelope: Vec<f32> = mono.iter().map(|x| { lp = a * lp + (1.0 - a) * x; env = sm * env + (1.0 - sm) * lp.abs(); env }).collect();
    let spec = Spectrogram::new(&mono, FRAME, HOP);
    let (onset, _) = onset_curves(&spec);
    let fps = RATE / HOP as f64;
    let beat = 60.0 / bpm;
    let (mut valleys, mut peaks) = (Vec::new(), Vec::new());
    let mut per_min: Vec<Vec<f64>> = Vec::new();
    let mut t = first_beat_s.rem_euclid(beat);
    while t + 0.1 < mono.len() as f64 / RATE {
        let at = |x: f64| (x * RATE) as usize;
        let (v0, g, p1) = (at((t - 0.04).max(0.0)), at(t), at(t + 0.08));
        if g > v0 { if let Some((vi, _)) = envelope[v0..g].iter().enumerate().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()) { valleys.push((v0 + vi) as f64 / RATE - t); } }
        if let Some((pi, _)) = envelope[g..p1.min(envelope.len())].iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()) { peaks.push((g + pi) as f64 / RATE - t); }
        // Onset peak within ±60 ms of the beat (frame time = window centre).
        let f = (t * RATE - FRAME as f64 / 2.0) / HOP as f64;
        let (lo, hi) = ((f - 0.06 * fps).max(1.0) as usize, ((f + 0.06 * fps) as usize).min(onset.len().saturating_sub(2)));
        if hi > lo {
            let mut best = lo;
            for i in lo..=hi { if onset[i] > onset[best] { best = i; } }
            if onset[best] > 0.0 {
                let m = (t / 60.0) as usize;
                if per_min.len() <= m { per_min.resize(m + 1, Vec::new()); }
                per_min[m].push(((best as f64 * HOP as f64 + FRAME as f64 / 2.0) / RATE - t) * 1000.0);
            }
        }
        t += beat;
    }
    let med = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v.get(v.len() / 2).copied().unwrap_or(f64::NAN) };
    let drift: Vec<f64> = per_min.iter_mut().filter(|v| v.len() >= 20).map(|v| med(v)).collect();
    (med(&mut valleys) * 1000.0, med(&mut peaks) * 1000.0, drift)
}

/// A track's chroma (12 pitch-class energies over the whole track), for learning key profiles.
pub fn track_chroma(track: &Track) -> [f64; 12] {
    chroma(&to_mono(track))
}

/// Chroma variants, for choosing one against known keys (examples): 0 = all bins, log; 1 = spectral peaks,
/// magnitude; 2 = peaks with tuning correction; 3 = peaks, 80–1000 Hz only.
#[doc(hidden)]
pub fn track_chroma_variants(track: &Track) -> Vec<[f64; 12]> {
    let mono = to_mono(track);
    let size = 8192;
    let spec = Spectrogram::new(&mono, size, size / 2);
    vec![chroma_from(&spec, size, 0, 55.0, 2_000.0), peak_chroma(&spec, size, false, 55.0, 2_000.0),
         peak_chroma(&spec, size, true, 55.0, 2_000.0), peak_chroma(&spec, size, true, 80.0, 1_000.0)]
}

fn chroma_from(spec: &Spectrogram, size: usize, _v: u8, lo: f64, hi: f64) -> [f64; 12] {
    let hz_per_bin = RATE / size as f64;
    let mut c = [0.0f64; 12];
    for f in &spec.frames {
        let mut fc = [0.0f64; 12];
        for (b, m) in f.iter().enumerate() {
            let hz = b as f64 * hz_per_bin;
            if hz < lo || hz > hi { continue; }
            let pc = ((69.0 + 12.0 * (hz / 440.0).log2()).round() as i64).rem_euclid(12) as usize;
            fc[pc] += (1.0 + 10.0 * *m as f64).ln();
        }
        let max = fc.iter().cloned().fold(0.0, f64::max);
        if max > 0.0 { for i in 0..12 { c[i] += fc[i] / max; } }
    }
    c
}

/// Chroma from spectral peaks only (local maxima, at least 1/20 of the frame's loudest), each placed at
/// its interpolated frequency; with `tune`, all shifted by the track's tuning (median cents off A440).
fn peak_chroma(spec: &Spectrogram, size: usize, tune: bool, lo: f64, hi: f64) -> [f64; 12] {
    let hz_per_bin = RATE / size as f64;
    let (b0, b1) = ((lo / hz_per_bin) as usize + 1, ((hi / hz_per_bin) as usize).min(size / 2 - 2));
    let mut peaks: Vec<Vec<(f64, f64)>> = Vec::with_capacity(spec.frames.len());
    let mut cents: Vec<f64> = Vec::new();
    for f in &spec.frames {
        let max = f[b0..b1].iter().cloned().fold(0.0f32, f32::max);
        let mut ps = Vec::new();
        for b in b0..b1 {
            let (l, m, r) = (f[b - 1], f[b], f[b + 1]);
            if m > l && m >= r && m > max * 0.05 {
                // Parabolic interpolation for the true peak frequency.
                let d = 0.5 * (l - r) / (l - 2.0 * m + r).min(-1e-9);
                let hz = (b as f64 + d as f64) * hz_per_bin;
                let midi = 69.0 + 12.0 * (hz / 440.0).log2();
                cents.push((midi - midi.round()) * 100.0);
                ps.push((midi, m as f64));
            }
        }
        peaks.push(ps);
    }
    let shift = if tune && !cents.is_empty() {
        cents.sort_by(|a, b| a.partial_cmp(b).unwrap());
        cents[cents.len() / 2] / 100.0
    } else { 0.0 };
    let mut c = [0.0f64; 12];
    for ps in &peaks {
        let mut fc = [0.0f64; 12];
        for (midi, m) in ps {
            let pc = ((midi - shift).round() as i64).rem_euclid(12) as usize;
            fc[pc] += m.sqrt();
        }
        let max = fc.iter().cloned().fold(0.0, f64::max);
        if max > 0.0 { for i in 0..12 { c[i] += fc[i] / max; } }
    }
    c
}

/// Best key for a chroma against given profiles: (pitch class, minor, score margin).
#[doc(hidden)]
pub fn match_key(c: &[f64; 12], maj: &[f64; 12], min: &[f64; 12]) -> (i32, bool, f64) {
    let mut scores: Vec<(f64, i32, bool)> = Vec::with_capacity(24);
    for tonic in 0..12 {
        let rot = |p: &[f64; 12]| { let mut r = [0.0; 12]; for i in 0..12 { r[(i + tonic) % 12] = p[i]; } r };
        scores.push((correlate(c, &rot(maj)), tonic as i32, false));
        scores.push((correlate(c, &rot(min)), tonic as i32, true));
    }
    scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    (scores[0].1, scores[0].2, scores[0].0 - scores[1].0)
}

#[doc(hidden)]
pub const PROFILES: [(&str, [f64; 12], [f64; 12]); 2] = [("temperley", MAJOR_PROFILE, MINOR_PROFILE), ("krumhansl", KK_MAJOR, KK_MINOR)];

/// The 12 pitch-class energies, summed over the track (long frames for low-note resolution).
fn chroma(mono: &[f32]) -> [f64; 12] {
    let size = 8192;
    let spec = Spectrogram::new(mono, size, size / 2);
    let hz_per_bin = RATE / size as f64;
    let mut map: Vec<Option<usize>> = vec![None; size / 2];
    for (b, m) in map.iter_mut().enumerate() {
        let hz = b as f64 * hz_per_bin;
        if (55.0..=2_000.0).contains(&hz) {
            let midi = 69.0 + 12.0 * (hz / 440.0).log2();
            *m = Some((midi.round() as i64).rem_euclid(12) as usize);
        }
    }
    let mut c = [0.0f64; 12];
    for f in &spec.frames {
        // Per frame: log magnitudes, normalised, so loud and quiet parts count alike.
        let mut fc = [0.0f64; 12];
        for (b, m) in map.iter().enumerate() {
            if let Some(pc) = m { fc[*pc] += (1.0 + 10.0 * f[b] as f64).ln(); }
        }
        let max = fc.iter().cloned().fold(0.0, f64::max);
        if max > 0.0 {
            for i in 0..12 { c[i] += fc[i] / max; }
        }
    }
    c
}

fn correlate(a: &[f64; 12], b: &[f64; 12]) -> f64 {
    let ma = a.iter().sum::<f64>() / 12.0;
    let mb = b.iter().sum::<f64>() / 12.0;
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for i in 0..12 {
        num += (a[i] - ma) * (b[i] - mb);
        da += (a[i] - ma).powi(2);
        db += (b[i] - mb).powi(2);
    }
    if da == 0.0 || db == 0.0 { 0.0 } else { num / (da * db).sqrt() }
}

/// (Camelot key, confidence).
fn detect_key(mono: &[f32], profile: KeyProfile) -> (String, f64) {
    let size = 8192;
    let spec = Spectrogram::new(mono, size, size / 2);
    let c = peak_chroma(&spec, size, true, 55.0, 2_000.0);
    if c.iter().all(|v| *v == 0.0) { return (String::new(), 0.0); }
    let (maj, min) = match profile {
        KeyProfile::Learned => (LEARNED_MAJOR, LEARNED_MINOR),
        KeyProfile::Temperley => (MAJOR_PROFILE, MINOR_PROFILE),
        KeyProfile::Krumhansl => (KK_MAJOR, KK_MINOR),
    };
    let mut scores: Vec<(f64, i32, bool)> = Vec::with_capacity(24);
    for tonic in 0..12 {
        let rot = |p: &[f64; 12]| {
            let mut r = [0.0; 12];
            for i in 0..12 { r[(i + tonic) % 12] = p[i]; }
            r
        };
        scores.push((correlate(&c, &rot(&maj)), tonic as i32, false));
        scores.push((correlate(&c, &rot(&min)), tonic as i32, true));
    }
    scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let (best, pc, minor) = scores[0];
    let confidence = ((best - scores[1].0) * 5.0).clamp(0.0, 1.0);
    (keys::camelot(pc, minor).to_string(), confidence)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kick on every beat at `bpm`, an accent (louder, lower) on each bar's first beat from `first_bar`
    /// seconds, and an A-minor chord ringing underneath.
    fn synth(bpm: f64, first_bar: f64, seconds: f64) -> Track {
        let sr = 44_100.0;
        let n = (seconds * sr) as usize;
        let beat = 60.0 / bpm;
        let mut x = vec![0.0f32; n];
        let notes = [220.0, 261.63, 329.63, 110.0]; // A, C, E, low A
        for (i, v) in x.iter_mut().enumerate() {
            let t = i as f64 / sr;
            *v = notes.iter().map(|f| (2.0 * std::f64::consts::PI * f * t).sin() as f32 * 0.04).sum();
        }
        let mut k = 0;
        loop {
            let t0 = first_bar - beat * 4.0 + k as f64 * beat;
            k += 1;
            if t0 < 0.0 { continue; }
            if t0 >= seconds { break; }
            let downbeat = ((t0 - first_bar) / beat).round() as i64 % 4 == 0;
            let (amp, f) = if downbeat { (0.9, 55.0) } else { (0.45, 70.0) };
            let start = (t0 * sr) as usize;
            for j in 0..(0.12 * sr) as usize {
                if start + j >= n { break; }
                let tt = j as f64 / sr;
                x[start + j] += (amp * (2.0 * std::f64::consts::PI * f * tt).sin() * (-tt * 30.0).exp()) as f32;
            }
        }
        Track::new(x.clone(), x, sr)
    }

    #[test]
    fn finds_tempo_downbeat_and_key() {
        for (bpm, bar1) in [(124.0, 0.31), (128.0, 1.0), (174.0, 0.2), (98.5, 0.5)] {
            let a = analyze(&synth(bpm, bar1, 60.0), TempoRange::default());
            assert!((a.bpm - bpm).abs() < 0.02, "{bpm}: got {}", a.bpm);
            let bar = 240.0 / bpm;
            let off = ((a.grid_start - ONSET_DELAY - bar1) / bar).fract().abs();
            assert!(off.min(1.0 - off) * bar < 0.02, "{bpm}: bar 1 at {} want {bar1} (mod a bar)", a.grid_start);
            assert_eq!(a.key, "8A", "{bpm}: A minor");
        }
    }

    #[test]
    fn half_time_is_folded_into_the_range() {
        let a = analyze(&synth(70.0, 0.5, 60.0), TempoRange::default());
        assert!((a.bpm - 140.0).abs() < 0.05, "70 → 140, got {}", a.bpm);
    }

    #[test]
    fn loudness_of_a_tone() {
        // BS.1770: a 1 kHz sine at −20 dBFS on both channels reads about −20 LUFS.
        let n = (RATE * 10.0) as usize;
        let s: Vec<f32> = (0..n).map(|i| 0.1 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / RATE).sin() as f32).collect();
        let l = loudness(&Track::new(s.clone(), s, RATE)).unwrap();
        assert!((l + 20.0).abs() < 0.6, "{l}");
        assert_eq!(loudness(&Track::new(vec![0.0; n], vec![0.0; n], RATE)), None);
    }

    #[test]
    fn silence_has_no_beat() {
        let t = Track::new(vec![0.0; 44_100 * 20], vec![0.0; 44_100 * 20], 44_100.0);
        let a = analyze(&t, TempoRange::default());
        assert_eq!(a.bpm, 0.0);
        assert_eq!(a.key, "");
    }
}
