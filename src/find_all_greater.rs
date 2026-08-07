pub fn as_iterator(data: &[i32], threshold: i32) -> Vec<u32> {
    let mut output = Vec::new();
    for (idx, d) in data.iter().enumerate() {
        if *d > threshold {
            output.push(idx as u32);
        }
    }
    return output;
}

pub fn compiler_vectorize_compare_chunks(data: &[i32], threshold: i32) -> Vec<u32> {
    let mut output = Vec::new();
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
            for (idx, item) in chunk.iter().enumerate() {
                if *item > threshold {
                    output.push((base + idx) as u32);
                }
            }
        }
        base += CHUNK;
    }

    // Handle the tail (fewer than CHUNK elements) with a plain scalar scan.
    for (i, d) in iter.remainder().iter().enumerate() {
        if *d > threshold {
            output.push((base + i) as u32);
        }
    }

    return output;
}
