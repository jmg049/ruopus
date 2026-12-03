//! Differential FEC check against a libopus reference decode.
use ruopus::{OpusDecoder, Packet};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bits = std::fs::read("/tmp/fec.bit")?;
    let mut packets = Vec::new();
    let mut off = 0usize;
    while off + 8 <= bits.len() {
        let len = u32::from_be_bytes(bits[off..off + 4].try_into()?) as usize;
        off += 8;
        packets.push(bits.get(off..off + len).ok_or("truncated bitstream")?);
        off += len;
    }
    let mut dec = OpusDecoder::try_with_rate(48_000, 2)?;
    let mut pcm: Vec<f32> = Vec::new();
    for i in 0..packets.len() {
        if i % 10 == 7 && i + 1 < packets.len() {
            let parsed = Packet::parse(packets[i])?;
            let dur = parsed.frames().len() * parsed.toc().frame_size().samples_per_channel_48k();
            pcm.extend(dec.decode_fec(packets[i + 1], dur)?);
        } else {
            pcm.extend(dec.decode_packet(packets[i])?);
        }
    }
    let refbytes = std::fs::read("/tmp/fec_ref.f32")?;
    let refpcm: Vec<f32> = refbytes
        .chunks_exact(4)
        .map(|c| <[u8; 4]>::try_from(c).map(f32::from_le_bytes))
        .collect::<Result<_, _>>()?;
    println!("ours {} ref {}", pcm.len(), refpcm.len());
    let n = pcm.len().min(refpcm.len());
    let (mut sig, mut noise) = (0.0f64, 0.0f64);
    for j in 0..n {
        sig += f64::from(refpcm[j]) * f64::from(refpcm[j]);
        noise += f64::from(pcm[j] - refpcm[j]) * f64::from(pcm[j] - refpcm[j]);
    }
    println!(
        "SNR vs libopus with 10% FEC recovery: {:.1} dB",
        10.0 * (sig / noise.max(1e-30)).log10()
    );
    if let Some(first) = (0..n).find(|&j| (pcm[j] - refpcm[j]).abs() > 1e-4) {
        println!(
            "first divergence at interleaved sample {first} (packet ~{})",
            first / 1920
        );
    }
    Ok(())
}
