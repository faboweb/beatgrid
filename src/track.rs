/// A fully decoded track: stereo float samples at the engine's sample rate.
pub struct Track {
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub sample_rate: f64,
}

impl Track {
    pub fn new(left: Vec<f32>, right: Vec<f32>, sample_rate: f64) -> Self {
        assert_eq!(left.len(), right.len());
        Track { left, right, sample_rate }
    }

    pub fn frames(&self) -> usize {
        self.left.len()
    }

    pub fn duration(&self) -> f64 {
        self.frames() as f64 / self.sample_rate
    }
}
