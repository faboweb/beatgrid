//! cargo run --release --example analyze -- track.mp3 [more files…]
fn main() {
    for arg in std::env::args().skip(1) {
        match beatgrid::analyze_file(std::path::Path::new(&arg)) {
            Ok(a) => println!(
                "{arg}\t{:.2} BPM\tdownbeat {:.3} s\tkey {}\tbeat confidence {:.2}\t{} LUFS",
                a.bpm,
                a.grid_start,
                if a.key.is_empty() { "?" } else { &a.key },
                a.beat_confidence,
                a.lufs.map(|l| format!("{l:.1}")).unwrap_or_else(|| "-".into())
            ),
            Err(e) => eprintln!("{arg}: {e}"),
        }
    }
}
