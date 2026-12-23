//! Beatgrid arithmetic. Times are seconds; `grid` is the first downbeat, `beat` the beat length.

/// The first downbeat at or after 0 for a grid with a downbeat at `anchor` (any bar).
pub fn first_downbeat(anchor: f64, bpm: f64) -> f64 {
    if bpm <= 0.0 {
        return anchor;
    }
    let bar = 4.0 * 60.0 / bpm;
    let first = anchor - (anchor / bar).floor() * bar;
    if first < bar - 1e-9 { first } else { 0.0 }
}

/// The nearest beat to `t`.
pub fn snap(t: f64, grid: f64, beat: f64) -> f64 {
    grid + ((t - grid) / beat).round() * beat
}

/// `snap`, but never before 0: a beat before the start moves on to the first one after it.
pub fn snap_on_grid(t: f64, grid: f64, beat: f64) -> f64 {
    let s = snap(t, grid, beat);
    if s < 0.0 { s + beat * (-s / beat).ceil() } else { s }
}

/// The first beat at or just after `t`.
pub fn next_beat(t: f64, grid: f64, beat: f64) -> f64 {
    grid + ((t - grid) / beat - 0.001).ceil() * beat
}

/// Where in its beat `t` is, 0…1.
pub fn phase(t: f64, grid: f64, beat: f64) -> f64 {
    let b = (t - grid) / beat;
    b - b.floor()
}

/// The cue plus the playhead's offset into its current beat (wrapped into the beat after the cue): a jump
/// that keeps the mix in phase.
pub fn phase_keeping_target(cue: f64, from: f64, grid: f64, beat: Option<f64>) -> f64 {
    let Some(beat) = beat.filter(|b| *b > 0.0) else { return cue };
    let ph = |t: f64| {
        let p = (t - grid) % beat;
        if p < 0.0 { p + beat } else { p }
    };
    let mut d = ph(from) - ph(cue);
    if d < 0.0 {
        d += beat;
    }
    if d > beat - 0.0005 {
        d = 0.0;
    }
    cue + d
}

/// The leader's tempo, or half or double of it, whichever is closest to `own` (72 ↔ 144 BPM).
pub fn sync_target(own: f64, leader: f64) -> f64 {
    [leader, leader * 2.0, leader / 2.0]
        .into_iter()
        .min_by(|a, b| (a / own - 1.0).abs().total_cmp(&(b / own - 1.0).abs()))
        .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_downbeat_from_any_downbeat() {
        assert!((first_downbeat(9.3, 120.0) - 1.3).abs() < 1e-9);
        assert!((first_downbeat(0.4, 120.0) - 0.4).abs() < 1e-9);
        assert!((first_downbeat(-0.5, 120.0) - 1.5).abs() < 1e-9);
        assert!(first_downbeat(4.0, 120.0).abs() < 1e-9);
    }

    #[test]
    fn snapping() {
        assert_eq!(snap(10.37, 0.0, 0.5), 10.5);
        assert_eq!(snap_on_grid(0.1, 0.3, 0.5), 0.3);
        assert!((snap_on_grid(-0.4, 0.3, 0.5) - 0.3).abs() < 1e-9, "a beat before 0 moves to the next");
        assert_eq!(next_beat(10.1, 0.0, 0.5), 10.5);
        assert_eq!(next_beat(10.0, 0.0, 0.5), 10.0);
    }

    #[test]
    fn phase_keeping_jump() {
        // Playing 0.1 s into a beat, jump to the beat at 30.5: land at 30.6.
        assert!((phase_keeping_target(30.5, 20.1, 0.0, Some(0.5)) - 30.6).abs() < 1e-9);
        assert_eq!(phase_keeping_target(30.5, 20.1, 0.0, None), 30.5);
    }

    #[test]
    fn sync_half_and_double_time() {
        assert_eq!(sync_target(72.0, 144.0), 72.0);
        assert_eq!(sync_target(140.0, 70.0), 140.0);
        assert_eq!(sync_target(124.0, 126.0), 126.0);
    }
}
