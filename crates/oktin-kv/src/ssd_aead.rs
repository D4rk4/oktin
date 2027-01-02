//! Opt-in RFC 8439 ChaCha20-Poly1305 AEAD envelope for `OKKVSSD1` v2 (`--features ssd-aead`).
//!
//! Each tenant/scope owns a 32-byte key in RAM. Calling [`PartitionKey::shred`] wipes the
//! key via volatile writes (`O(1)` cryptographic erasure without overwriting SSD blocks).

use oktin_protocol::zeroize_bytes;

pub const NONCE_LEN: usize = 12;
pub const TAG_LEN: usize = 16;
pub const KEY_LEN: usize = 32;

/// Volatile-zeroized 32-byte per-partition encryption key.
pub struct PartitionKey {
    bytes: [u8; KEY_LEN],
    shredded: bool,
}

impl PartitionKey {
    pub fn from_bytes(bytes: [u8; KEY_LEN]) -> Self {
        Self {
            bytes,
            shredded: false,
        }
    }

    pub fn is_shredded(&self) -> bool {
        self.shredded
    }

    /// Cryptographically shreds this partition key in `O(1)` using volatile zeroization.
    pub fn shred(&mut self) {
        zeroize_bytes(&mut self.bytes);
        self.shredded = true;
    }

    fn as_active(&self) -> Option<&[u8; KEY_LEN]> {
        if self.shredded {
            None
        } else {
            Some(&self.bytes)
        }
    }
}

impl Drop for PartitionKey {
    fn drop(&mut self) {
        self.shred();
    }
}

#[inline]
fn qround(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut state = [0u32; 16];
    state[0] = 0x6170_7865;
    state[1] = 0x3320_646e;
    state[2] = 0x7962_2d32;
    state[3] = 0x6b20_6574;
    for i in 0..8 {
        state[4 + i] = u32::from_le_bytes(key[i * 4..i * 4 + 4].try_into().unwrap());
    }
    state[12] = counter;
    for i in 0..3 {
        state[13 + i] = u32::from_le_bytes(nonce[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let mut w = state;
    for _ in 0..10 {
        qround(&mut w, 0, 4, 8, 12);
        qround(&mut w, 1, 5, 9, 13);
        qround(&mut w, 2, 6, 10, 14);
        qround(&mut w, 3, 7, 11, 15);
        qround(&mut w, 0, 5, 10, 15);
        qround(&mut w, 1, 6, 11, 12);
        qround(&mut w, 2, 7, 8, 13);
        qround(&mut w, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = w[i].wrapping_add(state[i]);
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn chacha20_xor(key: &[u8; 32], nonce: &[u8; 12], initial_counter: u32, data: &mut [u8]) {
    for (block_idx, chunk) in data.chunks_mut(64).enumerate() {
        let ks = chacha20_block(key, initial_counter.wrapping_add(block_idx as u32), nonce);
        for (b, &k) in chunk.iter_mut().zip(ks.iter()) {
            *b ^= k;
        }
    }
}

/// Poly1305 MAC per RFC 8439 Section 2.5 (5-limb radix-2^26, constant-time reduction).
fn poly1305_mac(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    let t0 = u32::from_le_bytes(key[0..4].try_into().unwrap());
    let t1 = u32::from_le_bytes(key[4..8].try_into().unwrap());
    let t2 = u32::from_le_bytes(key[8..12].try_into().unwrap());
    let t3 = u32::from_le_bytes(key[12..16].try_into().unwrap());
    let r0 = (t0 & 0x03ff_ffff) as u64;
    let r1 = (((t0 >> 26) | (t1 << 6)) & 0x03ff_ff03) as u64;
    let r2 = (((t1 >> 20) | (t2 << 12)) & 0x03ff_c0ff) as u64;
    let r3 = (((t2 >> 14) | (t3 << 18)) & 0x03f0_3fff) as u64;
    let r4 = ((t3 >> 8) & 0x000f_ffff) as u64;
    let s1 = r1 * 5;
    let s2 = r2 * 5;
    let s3 = r3 * 5;
    let s4 = r4 * 5;

    let (mut h0, mut h1, mut h2, mut h3, mut h4) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for chunk in msg.chunks(16) {
        let mut blk = [0u8; 17];
        blk[..chunk.len()].copy_from_slice(chunk);
        blk[chunk.len()] = 1;
        let b0 = u32::from_le_bytes(blk[0..4].try_into().unwrap()) as u64;
        let b1 = u32::from_le_bytes(blk[4..8].try_into().unwrap()) as u64;
        let b2 = u32::from_le_bytes(blk[8..12].try_into().unwrap()) as u64;
        let b3 = u32::from_le_bytes(blk[12..16].try_into().unwrap()) as u64;
        let b4 = blk[16] as u64;
        h0 += b0 & 0x03ff_ffff;
        h1 += ((b0 >> 26) | (b1 << 6)) & 0x03ff_ffff;
        h2 += ((b1 >> 20) | (b2 << 12)) & 0x03ff_ffff;
        h3 += ((b2 >> 14) | (b3 << 18)) & 0x03ff_ffff;
        h4 += (b3 >> 8) | (b4 << 24);

        let d0 = h0 * r0 + h1 * s4 + h2 * s3 + h3 * s2 + h4 * s1;
        let mut d1 = h0 * r1 + h1 * r0 + h2 * s4 + h3 * s3 + h4 * s2;
        let mut d2 = h0 * r2 + h1 * r1 + h2 * r0 + h3 * s4 + h4 * s3;
        let mut d3 = h0 * r3 + h1 * r2 + h2 * r1 + h3 * r0 + h4 * s4;
        let mut d4 = h0 * r4 + h1 * r3 + h2 * r2 + h3 * r1 + h4 * r0;
        let mut c = d0 >> 26;
        h0 = d0 & 0x03ff_ffff;
        d1 += c;
        c = d1 >> 26;
        h1 = d1 & 0x03ff_ffff;
        d2 += c;
        c = d2 >> 26;
        h2 = d2 & 0x03ff_ffff;
        d3 += c;
        c = d3 >> 26;
        h3 = d3 & 0x03ff_ffff;
        d4 += c;
        c = d4 >> 26;
        h4 = d4 & 0x03ff_ffff;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= 0x03ff_ffff;
        h1 += c;
    }

    let mut c = h1 >> 26;
    h1 &= 0x03ff_ffff;
    h2 += c;
    c = h2 >> 26;
    h2 &= 0x03ff_ffff;
    h3 += c;
    c = h3 >> 26;
    h3 &= 0x03ff_ffff;
    h4 += c;
    c = h4 >> 26;
    h4 &= 0x03ff_ffff;
    h0 += c * 5;
    c = h0 >> 26;
    h0 &= 0x03ff_ffff;
    h1 += c;

    let mut g0 = h0.wrapping_add(5);
    c = g0 >> 26;
    g0 &= 0x03ff_ffff;
    let mut g1 = h1.wrapping_add(c);
    c = g1 >> 26;
    g1 &= 0x03ff_ffff;
    let mut g2 = h2.wrapping_add(c);
    c = g2 >> 26;
    g2 &= 0x03ff_ffff;
    let mut g3 = h3.wrapping_add(c);
    c = g3 >> 26;
    g3 &= 0x03ff_ffff;
    let g4 = h4.wrapping_add(c).wrapping_sub(1 << 26);

    let mask = (g4 >> 63).wrapping_sub(1);
    let nmask = !mask;
    h0 = (h0 & nmask) | (g0 & mask);
    h1 = (h1 & nmask) | (g1 & mask);
    h2 = (h2 & nmask) | (g2 & mask);
    h3 = (h3 & nmask) | (g3 & mask);
    h4 = (h4 & nmask) | (g4 & mask);

    let f0 = ((h0 | (h1 << 26)) & 0xffff_ffff)
        + u32::from_le_bytes(key[16..20].try_into().unwrap()) as u64;
    let f1 = (((h1 >> 6) | (h2 << 20)) & 0xffff_ffff)
        + u32::from_le_bytes(key[20..24].try_into().unwrap()) as u64
        + (f0 >> 32);
    let f2 = (((h2 >> 12) | (h3 << 14)) & 0xffff_ffff)
        + u32::from_le_bytes(key[24..28].try_into().unwrap()) as u64
        + (f1 >> 32);
    let f3 = (((h3 >> 18) | (h4 << 8)) & 0xffff_ffff)
        + u32::from_le_bytes(key[28..32].try_into().unwrap()) as u64
        + (f2 >> 32);

    let mut tag = [0u8; 16];
    tag[0..4].copy_from_slice(&(f0 as u32).to_le_bytes());
    tag[4..8].copy_from_slice(&(f1 as u32).to_le_bytes());
    tag[8..12].copy_from_slice(&(f2 as u32).to_le_bytes());
    tag[12..16].copy_from_slice(&(f3 as u32).to_le_bytes());
    tag
}

fn poly1305_aead_tag(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], ct: &[u8]) -> [u8; 16] {
    let mut otk_block = chacha20_block(key, 0, nonce);
    let mut otk: [u8; 32] = otk_block[..32].try_into().unwrap();
    let pad16 = |len: usize| (16 - (len % 16)) % 16;
    let mut mac_in =
        Vec::with_capacity(aad.len() + pad16(aad.len()) + ct.len() + pad16(ct.len()) + 16);
    mac_in.extend_from_slice(aad);
    mac_in.resize(mac_in.len() + pad16(aad.len()), 0);
    mac_in.extend_from_slice(ct);
    mac_in.resize(mac_in.len() + pad16(ct.len()), 0);
    mac_in.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    mac_in.extend_from_slice(&(ct.len() as u64).to_le_bytes());
    let tag = poly1305_mac(&otk, &mac_in);
    zeroize_bytes(&mut otk_block);
    zeroize_bytes(&mut otk);
    tag
}

fn ct_eq_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Encrypts `plaintext` into `[nonce: 12B | ciphertext | tag: 16B]`.
/// Returns `None` if `key` has been shredded.
pub fn encrypt_envelope(
    key: &PartitionKey,
    nonce: &[u8; NONCE_LEN],
    aad: &[u8],
    plaintext: &[u8],
) -> Option<Vec<u8>> {
    let raw_key = key.as_active()?;
    let mut ct = plaintext.to_vec();
    chacha20_xor(raw_key, nonce, 1, &mut ct);
    let tag = poly1305_aead_tag(raw_key, nonce, aad, &ct);
    let mut out = Vec::with_capacity(NONCE_LEN + ct.len() + TAG_LEN);
    out.extend_from_slice(nonce);
    out.extend_from_slice(&ct);
    out.extend_from_slice(&tag);
    Some(out)
}

/// Decrypts `[nonce: 12B | ciphertext | tag: 16B]`, failing closed if tampered or key-shredded.
pub fn decrypt_envelope(key: &PartitionKey, aad: &[u8], envelope: &[u8]) -> Option<Vec<u8>> {
    let raw_key = key.as_active()?;
    if envelope.len() < NONCE_LEN + TAG_LEN {
        return None;
    }
    let nonce: [u8; NONCE_LEN] = envelope[..NONCE_LEN].try_into().ok()?;
    let ct_end = envelope.len() - TAG_LEN;
    let ct = &envelope[NONCE_LEN..ct_end];
    let tag: [u8; TAG_LEN] = envelope[ct_end..].try_into().ok()?;
    let expected = poly1305_aead_tag(raw_key, &nonce, aad, ct);
    if !ct_eq_16(&expected, &tag) {
        return None;
    }
    let mut pt = ct.to_vec();
    chacha20_xor(raw_key, &nonce, 1, &mut pt);
    Some(pt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc8439_section_2_8_2_vector_and_crypto_shred() {
        let key_bytes: [u8; 32] = [
            0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d,
            0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b,
            0x9c, 0x9d, 0x9e, 0x9f,
        ];
        let nonce: [u8; 12] = [
            0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        ];
        let aad: [u8; 12] = [
            0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7,
        ];
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let expected_tag: [u8; 16] = [
            0x1a, 0xe1, 0x0b, 0x59, 0x4f, 0x09, 0xe2, 0x6a, 0x7e, 0x90, 0x2e, 0xcb, 0xd0, 0x60,
            0x06, 0x91,
        ];

        let mut key = PartitionKey::from_bytes(key_bytes);
        let env = encrypt_envelope(&key, &nonce, &aad, pt).expect("encrypt");
        assert_eq!(&env[env.len() - TAG_LEN..], &expected_tag);
        assert_eq!(decrypt_envelope(&key, &aad, &env).as_deref(), Some(&pt[..]));

        // Tampered ciphertext fails closed.
        let mut tampered = env.clone();
        tampered[NONCE_LEN] ^= 0x01;
        assert_eq!(decrypt_envelope(&key, &aad, &tampered), None);

        // O(1) crypto-shredding makes existing ciphertext permanently unreadable.
        key.shred();
        assert!(key.is_shredded());
        assert_eq!(decrypt_envelope(&key, &aad, &env), None);
        assert_eq!(encrypt_envelope(&key, &nonce, &aad, pt), None);
    }
}
