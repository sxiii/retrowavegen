//! Musical feature extraction ("learning") from a directory of XM modules.
//!
//! Derives, from the reference modules:
//!   - tempo range (BPM)
//!   - melody/riff motifs (pitch offsets + step durations)
//!   - 16-step rhythm masks (onset density patterns)
//!   - pitch-class chord progressions
//!   - section-length candidates from pattern-order runs
//!
//! The composer then samples from these to diversify generated tracks.

use std::collections::HashSet;
use std::path::Path;

use crate::xm::load_xm_dir;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Motif {
    /// Semitone offsets relative to the motif's lowest note.
    pub offsets: Vec<i8>,
    /// Duration of each note in 16th-note steps (XM row = 1 step).
    pub durations: Vec<u8>,
}

impl Motif {
    pub fn total_steps(&self) -> u32 {
        self.durations.iter().map(|&d| d as u32).sum()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RhythmMask(pub u16);

impl RhythmMask {
    pub fn hits(&self, step: usize) -> bool {
        (self.0 >> (step % 16)) & 1 == 1
    }
    pub fn count(&self) -> u32 {
        self.0.count_ones()
    }
}

#[derive(Clone, Debug)]
pub struct LearnedLibrary {
    pub bpm_min: f32,
    pub bpm_max: f32,
    pub motifs: Vec<Motif>,
    pub rhythms: Vec<RhythmMask>,
    /// Pitch-class chord progressions (2..=8 chords each).
    pub progressions: Vec<Vec<u8>>,
    /// Candidate section lengths in bars, derived from pattern-order runs.
    pub section_lengths: Vec<usize>,
    pub source_count: usize,
}

impl LearnedLibrary {
    pub fn is_empty(&self) -> bool {
        self.motifs.is_empty() && self.rhythms.is_empty() && self.progressions.is_empty()
    }
}

/// Turn contiguous (pitch, run_length) runs into a motif candidate and store it.
fn emit_motif(runs: &[(u8, u16)], out: &mut Vec<Motif>, keys: &mut HashSet<Motif>) {
    if runs.len() < 2 || runs.len() > 12 {
        return;
    }
    let total: u32 = runs.iter().map(|r| r.1 as u32).sum();
    if !(4..=32).contains(&total) {
        return;
    }
    let min = runs.iter().map(|r| r.0).min().unwrap_or(0);
    let offsets: Vec<i8> = runs.iter().map(|r| (r.0 as i32 - min as i32) as i8).collect();
    let durations: Vec<u8> = runs.iter().map(|r| r.1.min(255) as u8).collect();
    let mo = Motif { offsets, durations };
    if out.len() < 512 && keys.insert(mo.clone()) {
        out.push(mo);
    }
}

/// Learn from every *.xm file in `dir`. Returns None if nothing usable was found.
pub fn learn(dir: &Path) -> Option<LearnedLibrary> {
    let modules = load_xm_dir(dir);
    if modules.is_empty() {
        eprintln!("[learn] no parseable XM modules in {:?} — ignoring", dir);
        return None;
    }

    let mut bpm_min = f32::MAX;
    let mut bpm_max = f32::MIN;
    let mut motifs: Vec<Motif> = Vec::new();
    let mut motif_keys: HashSet<Motif> = HashSet::new();
    let mut rhythms: Vec<RhythmMask> = Vec::new();
    let mut rhythm_keys: HashSet<RhythmMask> = HashSet::new();
    let mut progressions: Vec<Vec<u8>> = Vec::new();
    let mut prog_keys: HashSet<Vec<u8>> = HashSet::new();
    let mut section_lengths: Vec<usize> = Vec::new();
    let mut sec_keys: HashSet<usize> = HashSet::new();

    for m in &modules {
        bpm_min = bpm_min.min(m.bpm as f32);
        bpm_max = bpm_max.max(m.bpm as f32);

        for pat in &m.patterns {
            let rows = pat.rows as usize;
            let chs = pat.channels as usize;
            if chs == 0 || rows == 0 {
                continue;
            }

            // --- motifs + rhythm masks, per channel ---
            for ch in 0..chs {
                let mut runs: Vec<(u8, u16)> = Vec::new();
                let mut run_pitch: Option<u8> = None;
                let mut run_len: u16 = 0;

                for row in 0..rows {
                    let p = pat.grid[row * chs + ch];
                    match p {
                        Some(p) => match run_pitch {
                            Some(rp) if rp == p => run_len += 1,
                            Some(rp) => {
                                runs.push((rp, run_len));
                                run_pitch = Some(p);
                                run_len = 1;
                            }
                            None => {
                                run_pitch = Some(p);
                                run_len = 1;
                            }
                        },
                        None => {
                            if let Some(rp) = run_pitch.take() {
                                runs.push((rp, run_len));
                                run_len = 0;
                            }
                            // rest breaks the phrase
                            emit_motif(&runs, &mut motifs, &mut motif_keys);
                            runs.clear();
                        }
                    }
                }
                if let Some(rp) = run_pitch {
                    runs.push((rp, run_len));
                }
                emit_motif(&runs, &mut motifs, &mut motif_keys);

                // rhythm mask from onsets only
                let mut onset_mask = 0u16;
                for row in 0..rows {
                    if pat.grid[row * chs + ch].is_some() {
                        onset_mask |= 1 << (row % 16);
                    }
                }
                let rm = RhythmMask(onset_mask);
                if (3..=13).contains(&rm.count()) && rhythms.len() < 96 && rhythm_keys.insert(rm) {
                    rhythms.push(rm);
                }
            }

            // --- chord progressions: 8-row segments, dominant pitch class ---
            let seg = 8usize;
            let mut prog: Vec<u8> = Vec::new();
            let mut s = 0;
            while s + seg <= rows {
                let mut hist = [0u32; 12];
                for row in s..s + seg {
                    for ch in 0..chs {
                        if let Some(p) = pat.grid[row * chs + ch] {
                            hist[(p % 12) as usize] += 1;
                        }
                    }
                }
                if let Some((pc, &cnt)) = hist.iter().enumerate().max_by_key(|&(_, &c)| c) {
                    if cnt >= 2 {
                        prog.push(pc as u8);
                    }
                }
                s += seg;
            }
            if prog.len() >= 2 {
                let mut p = prog;
                while p.len() > 2 && p[0] == p[1] {
                    p.remove(0);
                }
                if p.len() > 8 {
                    p.truncate(8);
                }
                if progressions.len() < 96 && prog_keys.insert(p.clone()) {
                    progressions.push(p);
                }
            }
        }

        // --- section lengths from order-table runs (each pattern ~ 2 bars) ---
        let mut i = 0;
        while i < m.order.len() {
            let mut run = 1;
            while i + run < m.order.len() && m.order[i + run] == m.order[i] {
                run += 1;
            }
            let bars = (run * 2).clamp(2, 32);
            if sec_keys.insert(bars) {
                section_lengths.push(bars);
            }
            i += run;
        }
    }

    if bpm_min > bpm_max {
        bpm_min = 120.0;
        bpm_max = 132.0;
    }

    eprintln!(
        "[learn] {} modules -> {} motifs, {} rhythms, {} progressions, {} section lengths, BPM {:.0}-{:.0}",
        modules.len(),
        motifs.len(),
        rhythms.len(),
        progressions.len(),
        section_lengths.len(),
        bpm_min,
        bpm_max
    );

    let lib = LearnedLibrary {
        bpm_min,
        bpm_max,
        motifs,
        rhythms,
        progressions,
        section_lengths,
        source_count: modules.len(),
    };
    if lib.is_empty() {
        None
    } else {
        Some(lib)
    }
}