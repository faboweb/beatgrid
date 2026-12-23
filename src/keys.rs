//! Musical keys in Camelot notation ("8A" = A minor), shifting them by semitones, and the shift that makes
//! one track's key match another's (key sync).

const MINOR: [&str; 12] = ["5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A"];
const MAJOR: [&str; 12] = ["8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B"];

/// A key as (pitch class 0 = C … 11 = B, minor?).
pub fn parse(camelot: &str) -> Option<(i32, bool)> {
    let k = camelot.trim();
    if let Some(i) = MINOR.iter().position(|m| m.eq_ignore_ascii_case(k)) {
        return Some((i as i32, true));
    }
    MAJOR.iter().position(|m| m.eq_ignore_ascii_case(k)).map(|i| (i as i32, false))
}

pub fn camelot(pitch_class: i32, minor: bool) -> &'static str {
    let i = pitch_class.rem_euclid(12) as usize;
    if minor { MINOR[i] } else { MAJOR[i] }
}

/// The key after shifting by `semitones` ("8A" + 2 → "10A").
pub fn shifted(camelot_key: &str, semitones: i32) -> Option<&'static str> {
    parse(camelot_key).map(|(pc, minor)| camelot(pc + semitones, minor))
}

/// Semitones (-6…+5, the smallest move) that put `own` on `target`'s key — or, when one is minor and the other
/// major, on its relative key (A minor ↔ C major), so the two mix.
pub fn sync_shift(own: &str, target: &str) -> Option<i32> {
    let (pc, minor) = parse(own)?;
    let (tpc, tminor) = parse(target)?;
    // The relative major of a minor key is 3 semitones up.
    let goal = match (minor, tminor) {
        (true, false) => tpc - 3,
        (false, true) => tpc + 3,
        _ => tpc,
    };
    let d = (goal - pc).rem_euclid(12);
    Some(if d > 5 { d - 12 } else { d })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camelot_round_trip_and_shift() {
        assert_eq!(parse("8A"), Some((9, true)), "A minor");
        assert_eq!(parse("8b"), Some((0, false)), "C major");
        assert_eq!(camelot(9, true), "8A");
        assert_eq!(shifted("8A", 2), Some("10A"), "two semitones up = two steps on the wheel… for these");
        assert_eq!(shifted("8A", 7), Some("9A"), "a fifth up = one step clockwise");
        assert_eq!(shifted("x", 1), None);
    }

    #[test]
    fn key_sync_takes_the_shortest_way() {
        assert_eq!(sync_shift("8A", "8A"), Some(0));
        assert_eq!(sync_shift("8A", "9A"), Some(-5), "A minor → E minor: down 5 (not up 7)");
        assert_eq!(sync_shift("8A", "8B"), Some(0), "A minor and C major are relatives: already fine");
        assert_eq!(sync_shift("8A", "10A"), Some(2), "A minor → B minor");
        assert_eq!(sync_shift("1A", "?"), None);
    }
}
