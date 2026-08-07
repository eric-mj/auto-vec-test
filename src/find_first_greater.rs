pub fn naive(data: &[i32], threshold: i32) -> u32 {
    for idx in 0..data.len() {
        if data[idx] > threshold {
            return idx as u32;
        }
    }
    return 0;
}

pub fn as_iterator(data: &[i32], threshold: i32) -> u32 {
    for (idx, d) in data.iter().enumerate() {
        if *d > threshold {
            return idx as u32;
        }
    }
    return 0;
}

pub fn iter_position(data: &[i32], threshold: i32) -> u32 {
    data.iter().position(|d| *d > threshold).unwrap_or(0) as u32
}

pub fn compiler_vectorize_compare(data: &[i32], threshold: i32) -> u32 {
    let comparison: Vec<bool> = data.iter().map(|d| *d > threshold).collect();
    let idx = comparison.iter().position(|v| *v).unwrap_or(0) as u32;

    return idx;
}

pub fn compiler_vectorize_compare_chunks(data: &[i32], threshold: i32) -> u32 {
    // Running this on an M4 which implements NEON. NEON has 4 32-bit lanes so we need to keep our
    // chunk as a multiple of 4 to help the compiler auto-vectorize correctly
    const CHUNK: usize = 32;

    let mut iter = data.chunks_exact(CHUNK);
    let mut base = 0usize;

    for chunk in &mut iter {
        // Turning this into a bool array was preventing auto-vectorization so keep it as ints (0 or
        // 1) and then sum to see if there was a 1. The keeps it in NEON intrinsics
        let hits: i32 = chunk.iter().map(|d| (*d > threshold) as i32).sum();

        // Only scan for the exact position once a chunk actually contains a hit.
        if hits > 0 {
            let pos = chunk.iter().position(|d| *d > threshold).unwrap_or(0);
            return (base + pos) as u32;
        }
        base += CHUNK;
    }

    // Handle the tail (fewer than CHUNK elements) with a plain scalar scan.
    for (i, d) in iter.remainder().iter().enumerate() {
        if *d > threshold {
            return (base + i) as u32;
        }
    }

    return 0;
}

/// Hand-written SIMD baseline using NEON intrinsics directly.
///
/// Mirrors `compiler_vectorize_compare_chunks`: processes 32 `i32`s per chunk
/// (8 `int32x4_t` vectors), compares each lane against the broadcast threshold
/// with `vcgtq_s32`, ORs the 8 masks together, and only does a scalar scan to
/// find the exact first lane when a chunk actually contains a hit. This gives a
/// near-optimal reference to measure the compiler's auto-vectorization against.
#[cfg(target_arch = "aarch64")]
pub fn neon_intrinsics(data: &[i32], threshold: i32) -> u32 {
    use core::arch::aarch64::*;

    const LANES: usize = 4; // i32 lanes per NEON vector
    const VECS: usize = 8; // vectors per chunk
    const CHUNK: usize = LANES * VECS; // 32 i32s per chunk

    // SAFETY: NEON is baseline-guaranteed on aarch64. All loads read exactly
    // CHUNK in-bounds elements per iteration (guaranteed by `chunks_exact`),
    // and the tail is handled scalar-only.
    unsafe {
        let thr = vdupq_n_s32(threshold);

        let mut iter = data.chunks_exact(CHUNK);
        let mut base = 0usize;

        for chunk in &mut iter {
            let ptr = chunk.as_ptr();

            // Load 8 vectors (32 lanes) and compare each against the threshold.
            let m0 = vcgtq_s32(vld1q_s32(ptr), thr);
            let m1 = vcgtq_s32(vld1q_s32(ptr.add(4)), thr);
            let m2 = vcgtq_s32(vld1q_s32(ptr.add(8)), thr);
            let m3 = vcgtq_s32(vld1q_s32(ptr.add(12)), thr);
            let m4 = vcgtq_s32(vld1q_s32(ptr.add(16)), thr);
            let m5 = vcgtq_s32(vld1q_s32(ptr.add(20)), thr);
            let m6 = vcgtq_s32(vld1q_s32(ptr.add(24)), thr);
            let m7 = vcgtq_s32(vld1q_s32(ptr.add(28)), thr);

            // OR all masks into one, then reduce: nonzero iff any lane matched.
            let or01 = vorrq_u32(m0, m1);
            let or23 = vorrq_u32(m2, m3);
            let or45 = vorrq_u32(m4, m5);
            let or67 = vorrq_u32(m6, m7);
            let or_all = vorrq_u32(vorrq_u32(or01, or23), vorrq_u32(or45, or67));

            if vmaxvq_u32(or_all) != 0 {
                // A hit exists in this 32-element chunk; find its exact index.
                for (i, d) in chunk.iter().enumerate() {
                    if *d > threshold {
                        return (base + i) as u32;
                    }
                }
            }
            base += CHUNK;
        }

        // Scalar tail for the remaining (< CHUNK) elements.
        for (i, d) in iter.remainder().iter().enumerate() {
            if *d > threshold {
                return (base + i) as u32;
            }
        }

        return 0;
    }
}

/// Portable fallback so the crate still builds on non-aarch64 targets.
#[cfg(not(target_arch = "aarch64"))]
pub fn neon_intrinsics(data: &[i32], threshold: i32) -> u32 {
    compiler_vectorize_compare_chunks(data, threshold)
}
