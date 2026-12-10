use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub const SAMPLE_RATE: u32 = 44_100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelLayout {
    Stereo,
    Surround51,
}

impl ChannelLayout {
    pub fn channels(self) -> usize {
        match self {
            ChannelLayout::Stereo => 2,
            ChannelLayout::Surround51 => 6,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ChannelLayout::Stereo => "Stereo (FL, FR)",
            ChannelLayout::Surround51 => "5.1 Surround (FL, FR, FC, LFE, BL, BR)",
        }
    }
}

/// 6-channel interleaved frame: [FL, FR, FC, LFE, BL, BR]
#[derive(Clone, Copy, Default)]
pub struct Frame51 {
    pub fl: f32,
    pub fr: f32,
    pub fc: f32,
    pub lfe: f32,
    pub bl: f32,
    pub br: f32,
}

impl Frame51 {
    pub fn add_orbit(&mut self, sample: f32, angle: f32, gain: f32) {
        let s = sample * gain;
        let x = angle.cos(); // -1 left, +1 right
        let y = angle.sin(); // +1 front, -1 back
        let front = (0.5 * (y + 1.0)).clamp(0.0, 1.0);
        let back = 1.0 - front;
        let right = (0.5 * (x + 1.0)).clamp(0.0, 1.0);
        let left = 1.0 - right;

        self.fl += s * front * left;
        self.fr += s * front * right;
        self.bl += s * back * left;
        self.br += s * back * right;
    }

    pub fn to_stereo(self) -> [f32; 2] {
        let l = self.fl + self.fc * 0.707 + self.lfe * 0.5 + self.bl * 0.707;
        let r = self.fr + self.fc * 0.707 + self.lfe * 0.5 + self.br * 0.707;
        [l, r]
    }
}

pub struct SurroundDelay {
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    idx_l: usize,
    idx_r: usize,
    feedback: f32,
}

impl SurroundDelay {
    pub fn new(delay_samples_l: usize, delay_samples_r: usize, feedback: f32) -> Self {
        Self {
            buf_l: vec![0.0; delay_samples_l.max(1)],
            buf_r: vec![0.0; delay_samples_r.max(1)],
            idx_l: 0,
            idx_r: 0,
            feedback: feedback.clamp(0.0, 0.75),
        }
    }

    pub fn process(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let out_l = self.buf_l[self.idx_l];
        let out_r = self.buf_r[self.idx_r];

        self.buf_l[self.idx_l] = in_l + out_r * self.feedback;
        self.buf_r[self.idx_r] = in_r + out_l * self.feedback;

        self.idx_l = (self.idx_l + 1) % self.buf_l.len();
        self.idx_r = (self.idx_r + 1) % self.buf_r.len();

        (out_l, out_r)
    }
}

pub fn load_overlay_audio(path: &Path, target_sr: u32) -> Result<Vec<Frame51>, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open overlay {:?}: {}", path, e))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| format!("Unsupported overlay format: {}", e))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| "No audio track found in overlay file".to_string())?;

    let track_id = track.id;
    let src_sr = track.codec_params.sample_rate.unwrap_or(target_sr);
    let src_ch = track.codec_params.channels.map(|c| c.count()).unwrap_or(2);

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Failed to initialize decoder: {}", e))?;

    let mut raw_frames: Vec<Frame51> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(_)) => break,
            Err(SymphoniaError::ResetRequired) => continue,
            Err(e) => return Err(format!("Error reading overlay packet: {}", e)),
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(format!("Decode error: {}", e)),
        };

        let spec = *decoded.spec();
        let buf = sample_buf.get_or_insert_with(|| SampleBuffer::new(decoded.capacity() as u64, spec));
        buf.copy_interleaved_ref(decoded);
        let samples = buf.samples();

        for chunk in samples.chunks(src_ch) {
            let frame = match src_ch {
                1 => {
                    let s = chunk[0];
                    Frame51 { fl: s * 0.7, fr: s * 0.7, fc: s * 0.5, lfe: s * 0.2, bl: s * 0.25, br: s * 0.25 }
                }
                2 => {
                    let l = chunk[0];
                    let r = chunk[1];
                    let mid = (l + r) * 0.5;
                    let side = (l - r) * 0.5;
                    Frame51 {
                        fl: l,
                        fr: r,
                        fc: mid * 0.25,
                        lfe: mid * 0.2,
                        bl: side * 0.35 + l * 0.15,
                        br: -side * 0.35 + r * 0.15,
                    }
                }
                6 => Frame51 {
                    fl: chunk[0],
                    fr: chunk[1],
                    fc: chunk[2],
                    lfe: chunk[3],
                    bl: chunk[4],
                    br: chunk[5],
                },
                _ => {
                    let l = chunk[0];
                    let r = *chunk.get(1).unwrap_or(&l);
                    Frame51 { fl: l, fr: r, fc: 0.0, lfe: 0.0, bl: l * 0.2, br: r * 0.2 }
                }
            };
            raw_frames.push(frame);
        }
    }

    if src_sr == target_sr || raw_frames.is_empty() {
        return Ok(raw_frames);
    }

    // Linear resampling to target sample rate
    let ratio = src_sr as f64 / target_sr as f64;
    let out_len = ((raw_frames.len() as f64) / ratio).round() as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(raw_frames.len() - 1);
        let next = (idx + 1).min(raw_frames.len() - 1);
        let frac = (pos - idx as f64) as f32;
        let a = raw_frames[idx];
        let b = raw_frames[next];
        resampled.push(Frame51 {
            fl: a.fl + (b.fl - a.fl) * frac,
            fr: a.fr + (b.fr - a.fr) * frac,
            fc: a.fc + (b.fc - a.fc) * frac,
            lfe: a.lfe + (b.lfe - a.lfe) * frac,
            bl: a.bl + (b.bl - a.bl) * frac,
            br: a.br + (b.br - a.br) * frac,
        });
    }
    Ok(resampled)
}

fn soft_clip(x: f32) -> f32 {
    (x * 0.95).tanh()
}

pub fn write_wav(path: &Path, frames: &[Frame51], layout: ChannelLayout) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("Failed to create {:?}: {}", path, e))?;
    let mut w = BufWriter::new(file);

    let channels = layout.channels() as u16;
    let bits_per_sample: u16 = 16;
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = SAMPLE_RATE * block_align as u32;
    let data_bytes = (frames.len() * block_align as usize) as u32;

    if layout == ChannelLayout::Surround51 {
        // WAVEFORMATEXTENSIBLE header (fmt chunk = 40 bytes)
        let riff_size = 4 + (8 + 40) + (8 + data_bytes);
        w.write_all(b"RIFF").map_err(|e| e.to_string())?;
        w.write_all(&riff_size.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"WAVE").map_err(|e| e.to_string())?;

        w.write_all(b"fmt ").map_err(|e| e.to_string())?;
        w.write_all(&40u32.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&0xFFFEu16.to_le_bytes()).map_err(|e| e.to_string())?; // WAVE_FORMAT_EXTENSIBLE
        w.write_all(&channels.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&SAMPLE_RATE.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&byte_rate.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&block_align.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&bits_per_sample.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&22u16.to_le_bytes()).map_err(|e| e.to_string())?; // cbSize
        w.write_all(&bits_per_sample.to_le_bytes()).map_err(|e| e.to_string())?; // wValidBitsPerSample
        w.write_all(&0x0000_003Fu32.to_le_bytes()).map_err(|e| e.to_string())?; // FL|FR|FC|LFE|BL|BR
        // KSDATAFORMAT_SUBTYPE_PCM
        let pcm_guid: [u8; 16] = [
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
            0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
        ];
        w.write_all(&pcm_guid).map_err(|e| e.to_string())?;
    } else {
        let riff_size = 4 + (8 + 16) + (8 + data_bytes);
        w.write_all(b"RIFF").map_err(|e| e.to_string())?;
        w.write_all(&riff_size.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"WAVE").map_err(|e| e.to_string())?;

        w.write_all(b"fmt ").map_err(|e| e.to_string())?;
        w.write_all(&16u32.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&1u16.to_le_bytes()).map_err(|e| e.to_string())?; // PCM
        w.write_all(&channels.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&SAMPLE_RATE.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&byte_rate.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&block_align.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&bits_per_sample.to_le_bytes()).map_err(|e| e.to_string())?;
    }

    w.write_all(b"data").map_err(|e| e.to_string())?;
    w.write_all(&data_bytes.to_le_bytes()).map_err(|e| e.to_string())?;

    for f in frames {
        if layout == ChannelLayout::Surround51 {
            for s in [f.fl, f.fr, f.fc, f.lfe, f.bl, f.br] {
                let v = (soft_clip(s) * i16::MAX as f32) as i16;
                w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        } else {
            for s in f.to_stereo() {
                let v = (soft_clip(s) * i16::MAX as f32) as i16;
                w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
    }
    w.flush().map_err(|e| e.to_string())
}
