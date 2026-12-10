//! Minimal XM module parser.
//!
//! These reference modules (demoscene keygen-style XM files) use a slightly
//! non-standard layout, reverse-engineered empirically:
//!
//! - 0x00: "Extended Module: " (17 bytes)
//! - 0x11: module name (20 bytes), 0x25: 0x1A marker, 0x26: tracker name (20)
//! - 0x3A: u16 version (0x0104), u16 constant (0x0114), u16 zero,
//!         u16 song_len, u16 restart, u16 channels, u16 patterns,
//!         u16 instruments, u16 flags, u16 tempo, u16 bpm
//! - 0x50: order table (256 bytes, first `song_len` entries meaningful)
//! - 0x150: pattern data. Each pattern: 7-byte header (09 00 00 00 00 40 00,
//!          rows = u16 BE at offset 4 => 64), u16 LE payload length, payload.
//! - Payload: stream of variable-length event records. A record starts at any
//!          byte >= 0x80; following bytes < 0x80 belong to it. Records fill a
//!          `rows x channels` grid row-major; single-byte records (0x80 etc.)
//!          are empty/continue markers.
//!
//! Record pitch decoding (heuristic, validated across the reference set):
//!   - record >= 2 bytes and byte[1] in 24..=100  -> pitch = byte[1]
//!   - otherwise                                   -> pitch = (byte[0] & 0x7f) + 48
//!   - single-byte records                        -> no pitch (rest)

#[derive(Clone, Debug)]
pub struct XmPattern {
    pub rows: u16,
    pub channels: u16,
    /// Row-major grid of pitch values (None = empty slot).
    pub grid: Vec<Option<u8>>,
}

#[derive(Clone, Debug)]
pub struct XmModule {
    pub name: String,
    pub bpm: u16,
    pub channels: u16,
    pub order: Vec<u8>,
    pub patterns: Vec<XmPattern>,
}

fn u16_le(d: &[u8], o: usize) -> u16 {
    if o + 2 <= d.len() {
        u16::from_le_bytes([d[o], d[o + 1]])
    } else {
        0
    }
}

fn cstr(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end])
        .trim()
        .to_string()
}

/// Decode one event record's pitch, if any.
fn record_pitch(rec: &[u8]) -> Option<u8> {
    match rec.len() {
        0 => None,
        1 => None, // empty / continue marker
        _ => {
            let b1 = rec[1];
            if (24..=100).contains(&b1) {
                Some(b1)
            } else {
                Some(((rec[0] & 0x7f) as i32 + 48).clamp(24, 100) as u8)
            }
        }
    }
}

/// Split a pattern payload into variable-length records.
fn split_records(data: &[u8]) -> Vec<&[u8]> {
    let mut recs = Vec::new();
    let mut start: Option<usize> = None;
    for (i, &b) in data.iter().enumerate() {
        if b >= 0x80 {
            if let Some(s) = start {
                recs.push(&data[s..i]);
            }
            start = Some(i);
        }
    }
    if let Some(s) = start {
        recs.push(&data[s..]);
    }
    recs
}

fn parse_pattern(payload: &[u8], rows: u16, channels: u16) -> XmPattern {
    let recs = split_records(payload);
    let slots = (rows as usize) * (channels as usize);
    let mut grid: Vec<Option<u8>> = vec![None; slots];
    // Fill sequentially; tolerate count mismatches (best effort).
    let n = recs.len().min(slots);
    for i in 0..n {
        grid[i] = record_pitch(recs[i]);
    }
    XmPattern { rows, channels, grid }
}

pub fn parse_xm(data: &[u8]) -> Option<XmModule> {
    if data.len() < 0x150 || !data.starts_with(b"Extended Module: ") {
        return None;
    }
    let name = cstr(&data[17..37]);
    // Header fields at 0x3A
    let mut o = 0x3A;
    let _version = u16_le(data, o); o += 2;
    let _const = u16_le(data, o); o += 2; // 0x0114 in the reference set
    let _zero = u16_le(data, o); o += 2;
    let song_len = u16_le(data, o) as usize; o += 2;
    let _restart = u16_le(data, o); o += 2;
    let channels = u16_le(data, o); o += 2;
    let n_patterns = u16_le(data, o); o += 2;
    let _instruments = u16_le(data, o); o += 2;
    let _flags = u16_le(data, o); o += 2;
    let _tempo = u16_le(data, o); o += 2;
    let bpm = u16_le(data, o);

    if channels == 0 || channels > 64 || n_patterns == 0 || n_patterns > 256 {
        return None;
    }

    // Order table: 256 bytes at 0x50
    let mut order: Vec<u8> = Vec::new();
    if song_len > 0 && song_len <= 256 {
        order = data[0x50..0x50 + song_len].to_vec();
    } else {
        // Fallback: leading non-zero run
        let mut i = 0x50;
        while i < data.len() && (data[i] != 0 || order.is_empty()) {
            order.push(data[i]);
            i += 1;
            if order.len() >= 256 {
                break;
            }
        }
    }
    if order.is_empty() {
        order = vec![0];
    }

    // Patterns at 0x150
    let hdr_sig = [0x09u8, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00];
    let mut patterns = Vec::new();
    let mut pos = 0x150usize;
    let mut guard = 0;
    while patterns.len() < n_patterns as usize && guard < 4096 {
        guard += 1;
        // Locate the next pattern header (tolerate garbage between patterns)
        let mut found = None;
        let mut scan = pos;
        while scan + 9 <= data.len() {
            if data[scan..scan + 7] == hdr_sig[..] {
                found = Some(scan);
                break;
            }
            scan += 1;
        }
        let Some(h) = found else { break };
        let rows = u16::from_be_bytes([data[h + 4], data[h + 5]]);
        let rows = if rows == 0 || rows > 512 { 64 } else { rows };
        let len = u16_le(data, h + 7) as usize;
        let data_start = h + 9;
        let data_end = (data_start + len).min(data.len());
        if data_end <= data_start {
            break;
        }
        patterns.push(parse_pattern(&data[data_start..data_end], rows, channels));
        pos = data_end;
    }

    if patterns.is_empty() {
        return None;
    }

    Some(XmModule {
        name,
        bpm: if bpm == 0 { 125 } else { bpm },
        channels,
        order,
        patterns,
    })
}

/// Parse every *.xm file in a directory.
pub fn load_xm_dir(dir: &std::path::Path) -> Vec<XmModule> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.extension().and_then(|e| e.to_str()) != Some("xm") {
            continue;
        }
        if let Ok(data) = std::fs::read(&p) {
            if let Some(m) = parse_xm(&data) {
                eprintln!(
                    "[xm] loaded {:36} bpm={:3} ch={:2} pats={:2} order={}",
                    m.name.chars().take(36).collect::<String>(),
                    m.bpm,
                    m.channels,
                    m.patterns.len(),
                    m.order.len()
                );
                out.push(m);
            } else {
                eprintln!("[xm] skipped (unparseable): {:?}", p.file_name().unwrap_or_default());
            }
        }
    }
    out
}