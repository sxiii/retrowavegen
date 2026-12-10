use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waveform {
    Pulse12,
    Pulse25,
    Square50,
    ChipSaw,
    StepTriangle,
    FmBell,
    AdditiveSines,
    SuperSaw,
}

impl Waveform {
    pub fn name(self) -> &'static str {
        match self {
            Waveform::Pulse12 => "12.5% Chip Pulse",
            Waveform::Pulse25 => "25% Chip Pulse",
            Waveform::Square50 => "50% Square",
            Waveform::ChipSaw => "Chip Saw",
            Waveform::StepTriangle => "4-bit Triangle",
            Waveform::FmBell => "FM Tracker Bell",
            Waveform::AdditiveSines => "Additive Sines",
            Waveform::SuperSaw => "Detuned SuperSaw",
        }
    }

    pub fn sample(self, phase: f32, time: f32) -> f32 {
        let p = phase.fract();
        match self {
            Waveform::Pulse12 => if p < 0.125 { 1.0 } else { -1.0 },
            Waveform::Pulse25 => if p < 0.25 { 1.0 } else { -1.0 },
            Waveform::Square50 => if p < 0.5 { 1.0 } else { -1.0 },
            Waveform::ChipSaw => {
                let raw = 2.0 * p - 1.0;
                (raw * 8.0).round() / 8.0
            }
            Waveform::StepTriangle => {
                let tri = if p < 0.5 { 4.0 * p - 1.0 } else { 3.0 - 4.0 * p };
                (tri * 7.0).round() / 7.0
            }
            Waveform::FmBell => {
                let mod_env = (-time * 4.5).exp();
                let mod_sig = (TAU * phase * 2.0).sin() * 2.2 * mod_env;
                (TAU * phase + mod_sig).sin()
            }
            Waveform::AdditiveSines => {
                let h1 = (TAU * phase).sin();
                let h2 = (TAU * phase * 2.0).sin() * 0.45;
                let h3 = (TAU * phase * 3.0).sin() * 0.25;
                let h5 = (TAU * phase * 5.0).sin() * 0.12;
                (h1 + h2 + h3 + h5) * 0.55
            }
            Waveform::SuperSaw => {
                let s1 = 2.0 * p - 1.0;
                let s2 = 2.0 * (phase * 1.006 + 0.13).fract() - 1.0;
                let s3 = 2.0 * (phase * 0.994 + 0.37).fract() - 1.0;
                (s1 + s2 + s3) / 3.0
            }
        }
    }
}

pub fn midi_to_hz(midi: f32) -> f32 {
    440.0 * 2.0_f32.powf((midi - 69.0) / 12.0)
}

pub struct OnePoleLp {
    z: f32,
}

impl OnePoleLp {
    pub fn new() -> Self {
        Self { z: 0.0 }
    }

    pub fn process(&mut self, input: f32, cutoff_hz: f32, sr: f32) -> f32 {
        let rc = 1.0 / (TAU * cutoff_hz.clamp(40.0, sr * 0.45));
        let dt = 1.0 / sr;
        let alpha = dt / (rc + dt);
        self.z += alpha * (input - self.z);
        self.z
    }
}

pub fn drum_kick(t: f32) -> f32 {
    if t > 0.22 {
        return 0.0;
    }
    let freq = 42.0 + 130.0 * (-t * 32.0).exp();
    let env = (-t * 14.0).exp();
    (TAU * freq * t).sin() * env
}

pub fn drum_snare(t: f32, lfsr: &mut u32) -> f32 {
    if t > 0.18 {
        return 0.0;
    }
    let bit = (*lfsr ^ (*lfsr >> 1)) & 1;
    *lfsr = (*lfsr >> 1) | (bit << 14);
    let noise = if (*lfsr & 1) == 1 { 1.0 } else { -1.0 };
    let body = (TAU * 185.0 * t).sin() * (-t * 28.0).exp();
    noise * 0.65 * (-t * 22.0).exp() + body * 0.5
}

pub fn drum_hat(t: f32, open: bool, lfsr: &mut u32) -> f32 {
    let dur = if open { 0.14 } else { 0.045 };
    if t > dur {
        return 0.0;
    }
    let bit = (*lfsr ^ (*lfsr >> 2)) & 1;
    *lfsr = (*lfsr >> 1) | (bit << 14);
    let noise = if (*lfsr & 1) == 1 { 1.0 } else { -1.0 };
    let decay = if open { 18.0 } else { 65.0 };
    noise * (-t * decay).exp() * 0.35
}
