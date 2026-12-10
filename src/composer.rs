use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::audio::{Frame51, SurroundDelay, SAMPLE_RATE};
use crate::learn::{LearnedLibrary, Motif, RhythmMask};
use crate::synth::{drum_hat, drum_kick, drum_snare, midi_to_hz, OnePoleLp, Waveform};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Instrument {
    Lead,
    Arp,
    Bass,
    Chords,
    Drums,
    Sub,
}

impl Instrument {
    pub fn all() -> Vec<Instrument> {
        vec![
            Instrument::Lead,
            Instrument::Arp,
            Instrument::Bass,
            Instrument::Chords,
            Instrument::Drums,
            Instrument::Sub,
        ]
    }

    pub fn from_str(s: &str) -> Option<Instrument> {
        match s.trim().to_lowercase().as_str() {
            "lead" => Some(Instrument::Lead),
            "arp" | "arpeggio" => Some(Instrument::Arp),
            "bass" => Some(Instrument::Bass),
            "chords" | "pad" | "pads" => Some(Instrument::Chords),
            "drums" | "perc" | "percussion" => Some(Instrument::Drums),
            "sub" | "lfe" => Some(Instrument::Sub),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Style {
    SlideBass,
    KeygenAnthem,
    UplinkAmbient,
    AcidChip,
    BreakbeatTracker,
    OutrunDrive,
}

impl Style {
    pub fn name(self) -> &'static str {
        match self {
            Style::SlideBass => "SlideBass",
            Style::KeygenAnthem => "KeygenAnthem",
            Style::UplinkAmbient => "UplinkAmbient",
            Style::AcidChip => "AcidChip",
            Style::BreakbeatTracker => "BreakbeatTracker",
            Style::OutrunDrive => "OutrunDrive",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ScaleDef {
    pub name: &'static str,
    pub intervals: &'static [i32],
}

pub const SCALES: &[ScaleDef] = &[
    ScaleDef { name: "Melodic Minor", intervals: &[0, 2, 3, 5, 7, 9, 11] },
    ScaleDef { name: "Natural Minor", intervals: &[0, 2, 3, 5, 7, 8, 10] },
    ScaleDef { name: "Dorian", intervals: &[0, 2, 3, 5, 7, 9, 10] },
    ScaleDef { name: "Phrygian", intervals: &[0, 1, 3, 5, 7, 8, 10] },
    ScaleDef { name: "Harmonic Minor", intervals: &[0, 2, 3, 5, 7, 8, 11] },
    ScaleDef { name: "Mixolydian", intervals: &[0, 2, 4, 5, 7, 9, 10] },
];

#[derive(Clone, Copy, Debug)]
pub struct ProgressionDef {
    pub label: &'static str,
    pub degrees: &'static [usize; 4],
}

pub const PROGRESSIONS: &[ProgressionDef] = &[
    ProgressionDef { label: "i - VI - III - VII (Unreal Superhero / Keygen Anthem)", degrees: &[0, 5, 2, 6] },
    ProgressionDef { label: "i - VII - VI - V (Uplink / Andalusian Tension)", degrees: &[0, 6, 5, 4] },
    ProgressionDef { label: "i - iv - VII - III (Classic Tracker Melancholy)", degrees: &[0, 3, 6, 2] },
    ProgressionDef { label: "i - III - VII - VI (Cyberpunk / Outrun Drive)", degrees: &[0, 2, 6, 5] },
    ProgressionDef { label: "i - VI - iv - V (Demoscene Boss Battle)", degrees: &[0, 5, 3, 4] },
    ProgressionDef { label: "i - II - i - VII (Phrygian Dark Hacker)", degrees: &[0, 1, 0, 6] },
    ProgressionDef { label: "i - v - VI - III (Assembly 94 / Serenity)", degrees: &[0, 4, 5, 2] },
    ProgressionDef { label: "i - iv - i - V (Blues-Tinged Tracker)", degrees: &[0, 3, 0, 4] },
    ProgressionDef { label: "i - VI - iv - v (Minor Plagal Wander)", degrees: &[0, 5, 3, 4] },
    ProgressionDef { label: "i - III - iv - VI (Lydian-Shifted Brightness)", degrees: &[0, 2, 3, 5] },
    ProgressionDef { label: "i - VII - III - VI (Circular Modulation)", degrees: &[0, 6, 2, 5] },
    ProgressionDef { label: "i - v - iv - I (Dorian Lift)", degrees: &[0, 4, 3, 0] },
    ProgressionDef { label: "i - II - V - i (Dominant Resolution)", degrees: &[0, 1, 4, 0] },
    ProgressionDef { label: "i - VI - II - V (Jazz-Flavored Chip)", degrees: &[0, 5, 1, 4] },
];

pub const NOTE_NAMES: &[&str] = &["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

#[derive(Clone, Copy, Debug)]
pub struct Section {
    pub name: &'static str,
    pub bars: usize,
    pub has_lead: bool,
    pub has_arp: bool,
    pub has_bass: bool,
    pub has_chords: bool,
    pub has_drums: bool,
    pub intensity: f32,
}

pub struct TrackSpec {
    pub seed: u64,
    pub bpm: f32,
    pub total_bars: usize,
    pub root_midi: i32,
    pub key_name: String,
    pub scale: ScaleDef,
    pub progression: ProgressionDef,
    /// Effective per-bar chord degrees (built-in or learned-and-mapped).
    pub chord_degrees: Vec<usize>,
    pub progression_label: String,
    pub style: Style,
    pub energy: f32,
    pub brightness: f32,
    pub lead_wave: Waveform,
    pub arp_wave: Waveform,
    pub bass_wave: Waveform,
    pub chord_wave: Waveform,
    pub arp_ticks: usize,
    pub arp_hz: f32,
    pub arrangement: Vec<Section>,
    pub enabled: Vec<Instrument>,
    /// Learned from XM reference modules (empty when not learning).
    pub learned_motifs: Vec<Motif>,
    pub learned_rhythms: Vec<RhythmMask>,
}

/// 16-step bitmask helper.
fn mask(steps: &[usize]) -> u16 {
    let mut m = 0u16;
    for &s in steps {
        m |= 1 << (s % 16);
    }
    m
}

/// Groove = kick/snare/hat step masks for the whole track.
#[derive(Clone, Copy, Debug)]
pub struct Groove {
    pub kick: u16,
    pub snare: u16,
    pub hat: u16,
    pub bass: u16,
}

impl Groove {
    #[inline]
    fn has(m: u16, step: usize) -> bool {
        (m >> (step % 16)) & 1 == 1
    }
    pub fn kick_at(&self, s: usize) -> bool { Self::has(self.kick, s) }
    pub fn snare_at(&self, s: usize) -> bool { Self::has(self.snare, s) }
    pub fn hat_at(&self, s: usize) -> bool { Self::has(self.hat, s) }
    pub fn bass_at(&self, s: usize) -> bool { Self::has(self.bass, s) }
}

const KICK_STYLES: &[&[usize]] = &[
    &[0, 4, 8, 12],       // four on the floor
    &[0, 6, 10],          // breakbeat
    &[0, 3, 8, 11],       // syncopated
    &[0, 7, 10],          // off-beat drive
    &[0, 10],             // sparse
    &[0, 4, 8, 11, 14],   // extra push
];

const SNARE_STYLES: &[&[usize]] = &[
    &[4, 12],
    &[4, 12, 14],
    &[6, 12],
    &[4, 11, 12],
    &[4, 12, 13],
];

const HAT_STYLES: &[&[usize]] = &[
    &[1, 3, 5, 7, 9, 11, 13, 15], // off-beat 8ths
    &[0, 2, 4, 6, 8, 10, 12, 14], // on-beat 8ths
    &[2, 6, 10, 14],              // sparse
    &[1, 5, 9, 13],               // very sparse
    &[0, 2, 3, 6, 8, 10, 11, 14], // 16th shuffle
];

const BASS_STYLES: &[&[usize]] = &[
    &[0, 4, 8, 12],            // quarters
    &[0, 2, 4, 6, 8, 10, 12, 14], // 8ths
    &[0, 3, 6, 10, 12, 14],    // syncopated
    &[0, 6, 8, 14],            // broken
    &[0],                      // whole-note glide
];

/// Style-preferred groove indices, plus how much randomization to apply.
fn style_groove(style: Style, rng: &mut ChaCha8Rng, learned: &[RhythmMask]) -> Groove {
    let (ki, si, hi, bi) = match style {
        Style::SlideBass => (0, 0, 0, 4),
        Style::KeygenAnthem => (0, 0, 1, 1),
        Style::UplinkAmbient => (4, 2, 3, 4),
        Style::AcidChip => (1, 1, 0, 2),
        Style::BreakbeatTracker => (1, 2, 0, 3),
        Style::OutrunDrive => (0, 0, 1, 1),
    };
    let mut ki = ki;
    let mut si = si;
    let mut hi = hi;
    let mut bi = bi;
    // Occasionally mutate one component for variety
    if rng.gen_bool(0.35) {
        match rng.gen_range(0..4) {
            0 => ki = rng.gen_range(0..KICK_STYLES.len()),
            1 => si = rng.gen_range(0..SNARE_STYLES.len()),
            2 => hi = rng.gen_range(0..HAT_STYLES.len()),
            _ => bi = rng.gen_range(0..BASS_STYLES.len()),
        }
    }
    let mut hat = mask(HAT_STYLES[hi]);
    // Blend in a learned rhythm for the hats when available
    if !learned.is_empty() && rng.gen_bool(0.45) {
        let lr = learned[rng.gen_range(0..learned.len())];
        hat |= lr.0 & 0xAAAA; // keep it on 8th-grid positions only
        if hat.count_ones() < 3 {
            hat = mask(HAT_STYLES[hi]);
        }
    }
    Groove {
        kick: mask(KICK_STYLES[ki]),
        snare: mask(SNARE_STYLES[si]),
        hat,
        bass: mask(BASS_STYLES[bi]),
    }
}

impl TrackSpec {
    pub fn generate(
        seed: u64,
        rng: &mut ChaCha8Rng,
        bars_override: usize,
        bpm_override: Option<f32>,
        enabled: Vec<Instrument>,
        learned: Option<&LearnedLibrary>,
    ) -> Self {
        let styles = [
            Style::SlideBass,
            Style::KeygenAnthem,
            Style::UplinkAmbient,
            Style::AcidChip,
            Style::BreakbeatTracker,
            Style::OutrunDrive,
        ];
        let style = styles[rng.gen_range(0..styles.len())];

        // Tempo: CLI override > learned range (biased) > style range
        let bpm = bpm_override.unwrap_or_else(|| {
            if let Some(l) = learned {
                let lo = (l.bpm_min - 4.0).max(100.0);
                let hi = (l.bpm_max + 6.0).min(156.0);
                if hi > lo {
                    rng.gen_range(lo..hi)
                } else {
                    rng.gen_range(118.0..134.0)
                }
            } else {
                match style {
                    Style::UplinkAmbient => rng.gen_range(96.0..118.0),
                    Style::KeygenAnthem => rng.gen_range(130.0..154.0),
                    Style::BreakbeatTracker => rng.gen_range(128.0..145.0),
                    _ => rng.gen_range(115.0..138.0),
                }
            }
        });
        let bpm = (bpm * 10.0).round() / 10.0;

        let root_pc = rng.gen_range(0..12);
        let root_midi = 48 + root_pc as i32; // C3..B3
        let scale = SCALES[rng.gen_range(0..SCALES.len())];
        let progression = PROGRESSIONS[rng.gen_range(0..PROGRESSIONS.len())];
        let key_name = format!("{} {}", NOTE_NAMES[root_pc], scale.name);

        // Chord degrees: learned progression (mapped into the key) or built-in
        let (chord_degrees, progression_label) = match learned {
            Some(l) if !l.progressions.is_empty() && rng.gen_bool(0.55) => {
                let pcs = &l.progressions[rng.gen_range(0..l.progressions.len())];
                let degrees: Vec<usize> = pcs
                    .iter()
                    .map(|&pc| pc_to_degree(pc as i32, root_pc as i32, &scale))
                    .collect();
                (degrees, format!("Learned from {} XM modules", l.source_count))
            }
            _ => (progression.degrees.to_vec(), progression.label.to_string()),
        };

        let energy = (rng.gen_range(0.45..0.95) * 100.0_f32).round() / 100.0;
        let brightness = (rng.gen_range(0.40..0.95) * 100.0_f32).round() / 100.0;

        let lead_waves = [Waveform::Pulse12, Waveform::Pulse25, Waveform::Square50, Waveform::FmBell, Waveform::SuperSaw];
        let arp_waves = [Waveform::Pulse12, Waveform::Pulse25, Waveform::Square50, Waveform::StepTriangle, Waveform::ChipSaw];
        let bass_waves = [Waveform::ChipSaw, Waveform::StepTriangle, Waveform::Square50, Waveform::Pulse25];
        let chord_waves = [Waveform::AdditiveSines, Waveform::SuperSaw, Waveform::FmBell, Waveform::Pulse25];

        let lead_wave = lead_waves[rng.gen_range(0..lead_waves.len())];
        let arp_wave = arp_waves[rng.gen_range(0..arp_waves.len())];
        let bass_wave = bass_waves[rng.gen_range(0..bass_waves.len())];
        let chord_wave = chord_waves[rng.gen_range(0..chord_waves.len())];

        let arp_ticks = rng.gen_range(3..=6);
        let arp_hz = ((bpm / 60.0) * 4.0 * (16.0 / arp_ticks as f32) * 10.0).round() / 10.0;

        let sec_pool: &[usize] = match learned {
            Some(l) if !l.section_lengths.is_empty() => &l.section_lengths,
            _ => &[],
        };
        let arrangement = build_arrangement(bars_override, rng, sec_pool);
        let total_bars = arrangement.iter().map(|s| s.bars).sum();

        let learned_motifs = learned.map(|l| l.motifs.clone()).unwrap_or_default();
        let learned_rhythms = learned.map(|l| l.rhythms.clone()).unwrap_or_default();

        Self {
            seed,
            bpm,
            total_bars,
            root_midi,
            key_name,
            scale,
            progression,
            chord_degrees,
            progression_label,
            style,
            energy,
            brightness,
            lead_wave,
            arp_wave,
            bass_wave,
            chord_wave,
            arp_ticks,
            arp_hz,
            arrangement,
            enabled,
            learned_motifs,
            learned_rhythms,
        }
    }

    pub fn duration_secs(&self) -> f32 {
        (self.total_bars as f32 * 4.0) * (60.0 / self.bpm)
    }

    pub fn is_enabled(&self, inst: Instrument) -> bool {
        self.enabled.contains(&inst)
    }

    fn degree_to_midi(&self, degree: usize, octave_offset: i32) -> i32 {
        let len = self.scale.intervals.len();
        let oct = (degree / len) as i32 + octave_offset;
        let idx = degree % len;
        self.root_midi + self.scale.intervals[idx] + oct * 12
    }
}

/// Map a pitch class to the nearest scale degree (circular distance).
fn pc_to_degree(pc: i32, root_pc: i32, scale: &ScaleDef) -> usize {
    let mut best = 0usize;
    let mut best_dist = i32::MAX;
    for (d, &iv) in scale.intervals.iter().enumerate() {
        let dpc = (root_pc + iv) % 12;
        let mut dist = (pc - dpc).abs();
        dist = dist.min(12 - dist);
        if dist < best_dist {
            best_dist = dist;
            best = d;
        }
    }
    best
}

fn build_arrangement(target_bars: usize, rng: &mut ChaCha8Rng, sec_pool: &[usize]) -> Vec<Section> {
    // Role template with base lengths; lengths get jittered or sampled from
    // the learned pool so no two tracks share the same shape.
    let template: [(&str, usize, bool, bool, bool, bool, bool, f32); 10] = [
        ("Intro", 4, false, true, false, true, false, 0.45),
        ("Verse", 8, true, true, true, true, true, 0.72),
        ("Build", 4, false, true, true, true, true, 0.82),
        ("DROP", 8, true, true, true, true, true, 1.0),
        ("Break", 4, false, true, false, true, false, 0.50),
        ("CLIMAX", 8, true, true, true, true, true, 1.05),
        ("Verse", 8, true, true, true, true, true, 0.75),
        ("Build", 4, false, true, true, true, true, 0.85),
        ("DROP", 8, true, true, true, true, true, 1.0),
        ("Outro", 8, false, true, true, true, false, 0.40),
    ];

    let mut out = Vec::new();
    let mut acc = 0;
    let mut idx = 0;
    let mut inserted_bridge = false;
    while acc < target_bars {
        let (name, base, hl, ha, hb, hc, hd, inten) = template[idx % template.len()];
        idx += 1;

        // Variable section length
        let bars = if !sec_pool.is_empty() && rng.gen_bool(0.6) {
            sec_pool[rng.gen_range(0..sec_pool.len())].clamp(2, 16)
        } else {
            let j = (base as f32 * rng.gen_range(0.6..1.4)).round().max(2.0) as usize;
            (j + 1) / 2 * 2 // even bars
        };

        if acc + bars > target_bars && acc < target_bars {
            // will be trimmed below
        }

        out.push(Section {
            name,
            bars,
            has_lead: hl,
            has_arp: ha,
            has_bass: hb,
            has_chords: hc,
            has_drums: hd,
            intensity: inten,
        });
        acc += bars;

        // Occasionally slot in a Bridge after the first DROP
        if !inserted_bridge && name == "DROP" && acc < target_bars && rng.gen_bool(0.3) {
            inserted_bridge = true;
            let bbars = if !sec_pool.is_empty() {
                sec_pool[rng.gen_range(0..sec_pool.len())].clamp(2, 8)
            } else {
                rng.gen_range(2..=6)
            };
            out.push(Section {
                name: "Bridge",
                bars: bbars,
                has_lead: false,
                has_arp: true,
                has_bass: true,
                has_chords: true,
                has_drums: false,
                intensity: 0.6,
            });
            acc += bbars;
        }
    }

    // Trim the final section so we do not overshoot the target by much
    let total: usize = out.iter().map(|s| s.bars).sum();
    let over = total.saturating_sub(target_bars);
    if over > 0 {
        if let Some(last) = out.last_mut() {
            if last.bars > over {
                last.bars -= over;
            }
        }
    }
    out
}

/// Per-bar precomputed data for the render loop.
struct BarData {
    lead_base: i32,
    lead_slots: [Option<i16>; 16],
    chord_notes: [i32; 3],
    bass_midi: i32,
    sub_midi: i32,
    fill: bool,
}

/// Role a section plays for the lead line.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    A,
    B,
    Mutated,
    Climax,
    Sparse,
}

fn section_role(name: &str) -> Role {
    match name {
        "Intro" | "Break" | "Outro" | "Bridge" => Role::Sparse,
        "Verse" => Role::A,
        "Build" => Role::Mutated,
        "DROP" => Role::B,
        "CLIMAX" => Role::Climax,
        _ => Role::A,
    }
}

/// Learned motif laid out over a bar window, as semitone offsets.
fn learned_bar_slots(motif: &Motif, bar: usize, out: &mut [Option<i16>; 16]) {
    out.fill(None);
    if motif.offsets.is_empty() {
        return;
    }
    let total = motif.total_steps().max(4);
    let period = ((total + 3) / 4) * 4; // quantize to 16th groups
    // note start times
    let mut starts: Vec<u32> = Vec::with_capacity(motif.offsets.len());
    let mut acc = 0u32;
    for &d in &motif.durations {
        starts.push(acc);
        acc += d as u32;
    }
    for s in 0..16 {
        let abs = (bar * 16 + s) as u32;
        let pos = abs % period;
        for (i, &st) in starts.iter().enumerate() {
            let dur = motif.durations[i] as u32;
            if pos >= st && pos < st + dur {
                out[s] = Some((motif.offsets[i] as i32).clamp(-12, 24) as i16);
                break;
            }
        }
    }
}

fn rotate_slots(slots: &[Option<usize>; 16], k: usize) -> [Option<usize>; 16] {
    let mut out = [None; 16];
    for i in 0..16 {
        out[i] = slots[(i + k) % 16];
    }
    out
}

pub fn render_track(spec: &TrackSpec, rng: &mut ChaCha8Rng) -> Vec<Frame51> {
    let sr = SAMPLE_RATE as f32;
    let total_samples = (spec.duration_secs() * sr).ceil() as usize;
    let step_dur = (60.0 / spec.bpm) / 4.0; // 16th note
    let step_samples = (step_dur * sr) as usize;

    let groove = style_groove(spec.style, rng, &spec.learned_rhythms);

    // --- lead motif plan ---
    // Learned: pick up to 3 distinct motifs (A, B, C). Fallback: random degree motifs.
    let mut learned_a: Option<Motif> = None;
    let mut learned_b: Option<Motif> = None;
    let mut learned_c: Option<Motif> = None;
    if !spec.learned_motifs.is_empty() {
        let n = spec.learned_motifs.len();
        let ia = rng.gen_range(0..n);
        learned_a = Some(spec.learned_motifs[ia].clone());
        let ib = rng.gen_range(0..n);
        learned_b = Some(spec.learned_motifs[ib].clone());
        let ic = rng.gen_range(0..n);
        learned_c = Some(spec.learned_motifs[ic].clone());
    }
    let density = (0.42 + spec.energy * 0.30).clamp(0.3, 0.8) as f64;
    let mut deg_a = [None; 16];
    let mut deg_b = [None; 16];
    for slot in deg_a.iter_mut() {
        if rng.gen_bool(density) {
            *slot = Some(rng.gen_range(0..8));
        }
    }
    for slot in deg_b.iter_mut() {
        if rng.gen_bool(density) {
            *slot = Some(rng.gen_range(0..8));
        }
    }
    let rot_b = rng.gen_range(0..4);
    let deg_b = rotate_slots(&deg_b, rot_b);

    // --- precompute per-bar data ---
    let mut bar_data: Vec<BarData> = Vec::with_capacity(spec.total_bars);
    let mut bar_idx = 0usize;
    for section in &spec.arrangement {
        let role = section_role(section.name);
        for _ in 0..section.bars {
            let deg = spec.chord_degrees[bar_idx % spec.chord_degrees.len()];

            // chord voicing with occasional inversion / octave lift
            let mut chord_notes = [
                spec.degree_to_midi(deg, 0),
                spec.degree_to_midi(deg + 2, 0),
                spec.degree_to_midi(deg + 4, 0),
            ];
            if rng.gen_bool(0.18) {
                chord_notes.rotate_left(1);
            }
            if rng.gen_bool(0.12) {
                for x in chord_notes.iter_mut() {
                    *x += 12;
                }
            }

            // bass target
            let mut bass_midi = chord_notes[0] - 12;
            match spec.style {
                Style::AcidChip if rng.gen_bool(0.3) => bass_midi = chord_notes[0],
                Style::SlideBass if rng.gen_bool(0.2) => bass_midi = chord_notes[0] - 24,
                _ => {}
            }
            let sub_midi = chord_notes[0] - 24;

            // lead slots (semitone offsets from lead_base)
            let mut lead_slots: [Option<i16>; 16] = [None; 16];
            let mut lead_base = spec.degree_to_midi(deg, 1);
            if section.has_lead {
                match role {
                    Role::Sparse => {
                        // sparse: keep ~40% of the active motif
                        if let Some(m) = &learned_a {
                            learned_bar_slots(m, bar_idx, &mut lead_slots);
                            for s in lead_slots.iter_mut() {
                                if s.is_some() && !rng.gen_bool(0.4) {
                                    *s = None;
                                }
                            }
                        } else {
                            for (s, slot) in lead_slots.iter_mut().enumerate() {
                                if deg_a[s].is_some() && rng.gen_bool(0.4) {
                                    let d = deg_a[s].unwrap();
                                    *slot = Some(
                                        (spec.degree_to_midi(deg + d, 1) - lead_base).clamp(-12, 19) as i16,
                                    );
                                }
                            }
                        }
                    }
                    Role::A => {
                        if let Some(m) = &learned_a {
                            learned_bar_slots(m, bar_idx, &mut lead_slots);
                        } else {
                            for (s, slot) in lead_slots.iter_mut().enumerate() {
                                if let Some(d) = deg_a[s] {
                                    *slot = Some(
                                        (spec.degree_to_midi(deg + d, 1) - lead_base).clamp(-12, 19) as i16,
                                    );
                                }
                            }
                        }
                    }
                    Role::B => {
                        let m = learned_b.as_ref().or(learned_a.as_ref());
                        if let Some(m) = m {
                            learned_bar_slots(m, bar_idx, &mut lead_slots);
                        } else {
                            for (s, slot) in lead_slots.iter_mut().enumerate() {
                                if let Some(d) = deg_b[s] {
                                    *slot = Some(
                                        (spec.degree_to_midi(deg + d, 1) - lead_base).clamp(-12, 19) as i16,
                                    );
                                }
                            }
                        }
                    }
                    Role::Mutated => {
                        // shift the A motif by a few steps (call-and-response feel)
                        if let Some(m) = &learned_a {
                            learned_bar_slots(m, bar_idx + rng.gen_range(2..6), &mut lead_slots);
                        } else {
                            let k = rng.gen_range(1..5);
                            let muted = rotate_slots(&deg_a, k);
                            for (s, slot) in lead_slots.iter_mut().enumerate() {
                                if let Some(d) = muted[s] {
                                    *slot = Some(
                                        (spec.degree_to_midi(deg + d, 1) - lead_base).clamp(-12, 19) as i16,
                                    );
                                }
                            }
                        }
                    }
                    Role::Climax => {
                        // octave-up variant of B (or A)
                        let m = learned_c.as_ref().or(learned_b.as_ref()).or(learned_a.as_ref());
                        if let Some(m) = m {
                            learned_bar_slots(m, bar_idx, &mut lead_slots);
                            for s in lead_slots.iter_mut() {
                                if let Some(v) = s {
                                    *s = Some(((*v as i32 + 12).clamp(-12, 24)) as i16);
                                }
                            }
                            lead_base += 0; // already offset via slots
                        } else {
                            for (s, slot) in lead_slots.iter_mut().enumerate() {
                                if let Some(d) = deg_b[s] {
                                    *slot = Some(
                                        (spec.degree_to_midi(deg + d + 7, 1) - lead_base).clamp(-12, 24) as i16,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // drum fill on the last bar of every 8-bar group
            let fill = section.has_drums && bar_idx % 8 == 7 && rng.gen_bool(0.6);

            bar_data.push(BarData {
                lead_base,
                lead_slots,
                chord_notes,
                bass_midi,
                sub_midi,
                fill,
            });
            bar_idx += 1;
        }
    }

    let mut frames = vec![Frame51::default(); total_samples];
    let mut delay = SurroundDelay::new((step_samples * 3).max(1), (step_samples * 4).max(1), 0.36);

    let mut lead_phase = 0.0_f32;
    let mut arp_phase = 0.0_f32;
    let mut bass_phase = 0.0_f32;
    let mut sub_phase = 0.0_f32;
    let mut chord_phases = [0.0_f32; 3];

    let mut lead_lp = OnePoleLp::new();
    let mut bass_lp = OnePoleLp::new();
    let mut lfsr: u32 = (spec.seed as u32) | 1;

    let mut prev_bass_hz = midi_to_hz((spec.root_midi - 12) as f32);
    let mut bar_idx = 0usize;

    for section in &spec.arrangement {
        for _ in 0..section.bars {
            let bd = &bar_data[bar_idx.min(bar_data.len() - 1)];
            bar_idx += 1;

            for step in 0..16 {
                let global_step = (bar_idx - 1) * 16 + step;
                let start_idx = global_step * step_samples;
                if start_idx >= total_samples {
                    break;
                }
                let end_idx = (start_idx + step_samples).min(total_samples);

                let lead_midi = bd.lead_slots[step].map(|off| bd.lead_base + off as i32);
                let target_bass_hz = midi_to_hz(bd.bass_midi as f32);
                let sub_hz = midi_to_hz(bd.sub_midi as f32);

                let kick_hit = groove.kick_at(step);
                let snare_hit = if bd.fill && step >= 12 {
                    true
                } else {
                    groove.snare_at(step)
                };
                let hat_hit = if bd.fill {
                    true
                } else {
                    groove.hat_at(step) || (spec.energy > 0.7 && step % 4 == 2)
                };
                let bass_hit = groove.bass_at(step);

                for i in start_idx..end_idx {
                    let local_s = i - start_idx;
                    let t_step = local_s as f32 / sr;
                    let t_global = i as f32 / sr;

                    let mut frame = Frame51::default();
                    let mut delay_in_l = 0.0_f32;
                    let mut delay_in_r = 0.0_f32;

                    // 1. Lead -> Center + slight stereo spread
                    if spec.is_enabled(Instrument::Lead) && section.has_lead {
                        if let Some(midi) = lead_midi {
                            let vibrato = 1.0 + 0.004 * (t_global * 32.0).sin();
                            let hz = midi_to_hz(midi as f32) * vibrato;
                            lead_phase += hz / sr;
                            let env = (t_step * 90.0).min(1.0) * (-t_step * 4.5).exp();
                            let raw = spec.lead_wave.sample(lead_phase, t_step);
                            let filt = lead_lp.process(raw, 1600.0 + spec.brightness * 6500.0, sr);
                            let s = filt * env * 0.34 * section.intensity;
                            frame.fc += s * 0.85;
                            frame.fl += s * 0.25;
                            frame.fr += s * 0.25;
                            delay_in_l += s * 0.45;
                            delay_in_r += s * 0.45;
                        }
                    }

                    // 2. Tracker Arp -> 3D Orbit across FL/FR/BL/BR
                    if spec.is_enabled(Instrument::Arp) && section.has_arp {
                        let arp_idx = ((t_global * spec.arp_hz) as usize) % 3;
                        let arp_hz = midi_to_hz((bd.chord_notes[arp_idx] + 12) as f32);
                        arp_phase += arp_hz / sr;
                        let env = (1.0 - (t_step / step_dur)).clamp(0.15, 1.0);
                        let s = spec.arp_wave.sample(arp_phase, t_step) * env * 0.16 * section.intensity;
                        let orbit_angle = t_global * 1.1;
                        frame.add_orbit(s, orbit_angle, 1.0);
                        delay_in_l += s * 0.35;
                        delay_in_r += s * 0.35;
                    }

                    // 3. Bass -> Front L/R + Center (rhythm-gated)
                    if spec.is_enabled(Instrument::Bass) && section.has_bass && bass_hit {
                        let glide = if matches!(spec.style, Style::SlideBass | Style::AcidChip) { 0.0015 } else { 0.02 };
                        prev_bass_hz += (target_bass_hz - prev_bass_hz) * glide;
                        bass_phase += prev_bass_hz / sr;
                        let env = (-t_step * 6.0).exp().max(0.25);
                        let raw = spec.bass_wave.sample(bass_phase, t_step);
                        let filt = bass_lp.process(raw, 450.0 + spec.brightness * 1800.0, sr);
                        let s = filt * env * 0.30 * section.intensity;
                        frame.fl += s * 0.65;
                        frame.fr += s * 0.65;
                        frame.fc += s * 0.35;
                    }

                    // 4. Sub -> LFE
                    if spec.is_enabled(Instrument::Sub) && section.has_bass {
                        sub_phase += sub_hz / sr;
                        let s = (std::f32::consts::TAU * sub_phase).sin() * 0.42 * section.intensity;
                        frame.lfe += s;
                    }

                    // 5. Chords / Pads -> 3D Cocoon (FL, FR, BL, BR)
                    if spec.is_enabled(Instrument::Chords) && section.has_chords {
                        let mut pad = 0.0_f32;
                        for (k, &note) in bd.chord_notes.iter().enumerate() {
                            chord_phases[k] += midi_to_hz(note as f32) / sr;
                            pad += spec.chord_wave.sample(chord_phases[k], t_step);
                        }
                        pad *= 0.08 * section.intensity;
                        frame.fl += pad * 0.7;
                        frame.fr += pad * 0.7;
                        frame.bl += pad * 0.85;
                        frame.br += pad * 0.85;
                    }

                    // 6. Drums -> Kick to LFE + Front, Snare/Hats to Front + subtle Rear
                    if spec.is_enabled(Instrument::Drums) && section.has_drums {
                        if kick_hit {
                            let k = drum_kick(t_step) * 0.45 * section.intensity;
                            frame.lfe += k * 0.85;
                            frame.fl += k * 0.45;
                            frame.fr += k * 0.45;
                        }
                        if snare_hit {
                            let sn = drum_snare(t_step, &mut lfsr) * 0.28 * section.intensity;
                            frame.fl += sn * 0.7;
                            frame.fr += sn * 0.7;
                            frame.fc += sn * 0.3;
                            delay_in_l += sn * 0.25;
                            delay_in_r += sn * 0.25;
                        }
                        if hat_hit {
                            let hh = drum_hat(t_step, step == 14, &mut lfsr) * 0.20 * section.intensity;
                            frame.fl += hh * 0.6;
                            frame.fr += hh * 0.8;
                            frame.br += hh * 0.25;
                        }
                    }

                    // Rear Surround Echoes
                    let (echo_l, echo_r) = delay.process(delay_in_l, delay_in_r);
                    frame.bl += echo_l * 0.65;
                    frame.br += echo_r * 0.65;

                    frames[i] = frame;
                }
            }
        }
    }

    frames
}