mod audio;
mod composer;
mod learn;
mod synth;
mod xm;

use std::path::PathBuf;

use clap::Parser;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::audio::{load_overlay_audio, write_wav, ChannelLayout, SAMPLE_RATE};
use crate::composer::{render_track, Instrument, TrackSpec};
use crate::learn::learn;

#[derive(Parser, Debug)]
#[command(name = "retrowave", about = "5.1 Surround Chiptune / Retrowave Procedural Composer")]
struct Cli {
    /// Output 5.1 Surround WAV (FL, FR, FC, LFE, BL, BR) instead of Stereo
    #[arg(long = "5.1")]
    surround_51: bool,

    /// Deterministic seed (random if omitted)
    #[arg(long)]
    seed: Option<u64>,

    /// Number of bars to generate
    #[arg(long, default_value_t = 64)]
    bars: usize,

    /// Directory of XM modules to learn from (motifs, rhythms, progressions, tempo)
    #[arg(long, value_name = "DIR")]
    learn: Option<PathBuf>,

    /// Override tempo in BPM
    #[arg(long)]
    bpm: Option<f32>,

    /// Comma-separated instruments to enable: lead,arp,bass,chords,drums,sub
    #[arg(long, value_delimiter = ',')]
    instruments: Option<Vec<String>>,

    /// Optional WAV or MP3 track to overlay the generated chiptune onto
    #[arg(long)]
    overlay: Option<PathBuf>,

    /// Gain for the overlay track (0.0 - 2.0)
    #[arg(long, default_value_t = 0.65)]
    overlay_gain: f32,

    /// Gain for the generated chiptune track (0.0 - 2.0)
    #[arg(long, default_value_t = 0.85)]
    chip_gain: f32,

    /// Output WAV file path
    #[arg(short, long)]
    output: Option<PathBuf>,
}

fn main() {
    let cli = Cli::parse();
    let seed = cli.seed.unwrap_or_else(|| rand::thread_rng().gen());
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let layout = if cli.surround_51 {
        ChannelLayout::Surround51
    } else {
        ChannelLayout::Stereo
    };

    let enabled = match &cli.instruments {
        Some(list) if !list.is_empty() => {
            let mut parsed = Vec::new();
            for item in list {
                match Instrument::from_str(item) {
                    Some(inst) => parsed.push(inst),
                    None => {
                        eprintln!("Unknown instrument '{}'. Valid: lead, arp, bass, chords, drums, sub", item);
                        std::process::exit(1);
                    }
                }
            }
            parsed
        }
        _ => Instrument::all(),
    };

    let learned = cli.learn.as_deref().and_then(learn);

    let spec = TrackSpec::generate(seed, &mut rng, cli.bars, cli.bpm, enabled, learned.as_ref());

    let arrangement_str = spec
        .arrangement
        .iter()
        .map(|s| format!("{}[{}b]", s.name, s.bars))
        .collect::<Vec<_>>()
        .join(" -> ");

    println!("============================================================");
    println!("  RETROWAVE / CHIPTUNE COMPOSER");
    println!("============================================================");
    println!("Seed:        {}", spec.seed);
    println!("Tempo:       {:.1} BPM", spec.bpm);
    println!("Duration:    {} bars ({:.1} seconds)", spec.total_bars, spec.duration_secs());
    println!("Format:      {}", layout.label());
    println!("Key:         {}", spec.key_name);
    println!("Progression: {}", spec.progression_label);
    if let Some(l) = &learned {
        println!(
            "Learned:     {} XM modules | {} motifs | {} rhythms | {} progressions",
            l.source_count,
            l.motifs.len(),
            l.rhythms.len(),
            l.progressions.len()
        );
    }
    println!("Style:       {}", spec.style.name());
    println!("Energy:      {:.2} | Brightness: {:.2}", spec.energy, spec.brightness);
    println!("Voices:      Lead: {} | Arp: {}", spec.lead_wave.name(), spec.arp_wave.name());
    println!("             Bass: {} | Chords: {}", spec.bass_wave.name(), spec.chord_wave.name());
    println!("Active:      {:?}", spec.enabled);
    println!("Arp Speed:   {} ticks/step ({:.1} Hz)", spec.arp_ticks, spec.arp_hz);
    println!("Spatial:     Lead -> Center | Sub -> LFE | Arp -> 3D Orbit");
    println!("             Echoes -> Rear Surrounds | Pads -> 3D Cocoon");
    println!("------------------------------------------------------------");
    println!("Arrangement: {}", arrangement_str);
    println!("============================================================");

    let mut frames = render_track(&spec, &mut rng);

    // Apply chip gain and optional WAV/MP3 overlay
    for f in &mut frames {
        f.fl *= cli.chip_gain;
        f.fr *= cli.chip_gain;
        f.fc *= cli.chip_gain;
        f.lfe *= cli.chip_gain;
        f.bl *= cli.chip_gain;
        f.br *= cli.chip_gain;
    }

    if let Some(overlay_path) = &cli.overlay {
        match load_overlay_audio(overlay_path, SAMPLE_RATE) {
            Ok(overlay_frames) if !overlay_frames.is_empty() => {
                let ov_len = overlay_frames.len();
                for (i, f) in frames.iter_mut().enumerate() {
                    let ov = overlay_frames[i % ov_len];
                    f.fl += ov.fl * cli.overlay_gain;
                    f.fr += ov.fr * cli.overlay_gain;
                    f.fc += ov.fc * cli.overlay_gain;
                    f.lfe += ov.lfe * cli.overlay_gain;
                    f.bl += ov.bl * cli.overlay_gain;
                    f.br += ov.br * cli.overlay_gain;
                }
                println!("Overlay:     Mixed {:?} (gain {:.2})", overlay_path, cli.overlay_gain);
            }
            Ok(_) => eprintln!("Warning: Overlay file {:?} contained no audio frames.", overlay_path),
            Err(e) => {
                eprintln!("Overlay error: {}", e);
                std::process::exit(1);
            }
        }
    }

    let suffix = if cli.surround_51 { "5.1" } else { "stereo" };
    let out_path = cli
        .output
        .unwrap_or_else(|| PathBuf::from(format!("retrowave_{}_{}.wav", spec.seed, suffix)));

    if let Err(e) = write_wav(&out_path, &frames, layout) {
        eprintln!("Write error: {}", e);
        std::process::exit(1);
    }

    println!(
        "Wrote {} ({:.1} seconds, 44.1 kHz {})",
        out_path.display(),
        spec.duration_secs(),
        if cli.surround_51 { "5.1 Surround" } else { "Stereo" }
    );
}
