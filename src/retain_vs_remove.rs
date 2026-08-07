use crate::find_all_greater;

// Simply call the built-in `retain` function
pub fn retain(data: &mut Vec<i32>, threshold: i32) {
    data.retain(|d| *d < threshold);
}

// Search the whole vec using the vectorized search and then call remove in a loop on all indexes
// that were found in the search.
pub fn remove(data: &mut Vec<i32>, threshold: i32) {
    let positions = find_all_greater::compiler_vectorize_compare_chunks(&data, threshold);
    let mut items_removed = 0;
    for position in positions {
        // After an item is removed, all items to the right are shifted down 1 so we need to update
        // the position we're removing subsiquent items from.
        data.remove((position - items_removed) as usize);
        items_removed += 1;
    }
}

// Vectorized search of a chunk followed by removing any elements in that chunk that were over the threshold
pub fn remove_chunked(data: &mut Vec<i32>, threshold: i32) {
    // Multiple of 4 so the per-chunk compare auto-vectorizes on NEON's 4 lanes.
    const CHUNK: usize = 32;

    let len = data.len();
    // Where the next kept element should be written.
    let mut write = 0usize;
    let mut base = 0usize;

    while base + CHUNK <= len {
        // Vectorized search of this chunk: count hits (keeps it in NEON).
        let hits: i32 = data[base..base + CHUNK]
            .iter()
            .map(|d| (*d > threshold) as i32)
            .sum();

        if hits == 0 {
            // No removals in this chunk: keep the whole run. Only need to move
            // it if earlier chunks already opened a gap.
            if write != base {
                data.copy_within(base..base + CHUNK, write);
            }
            write += CHUNK;
        } else {
            // Remove the hits in this chunk by copying only the survivors down.
            for i in base..base + CHUNK {
                if data[i] <= threshold {
                    data[write] = data[i];
                    write += 1;
                }
            }
        }

        base += CHUNK;
    }

    // Scalar tail for the remaining (< CHUNK) elements.
    while base < len {
        if data[base] <= threshold {
            data[write] = data[base];
            write += 1;
        }
        base += 1;
    }

    data.truncate(write);
}

// Same chunked, vectorized search as `remove_chunked`, but instead of
// compacting in place it *drains* the items out of `data` into a fresh Vec that
// is returned, leaving `data` empty. The vectorized search decides, per chunk,
// which elements to keep; `Vec::drain` then moves those elements (rather than
// copying them) into the output. Chunks with no hits are drained as one
// contiguous range; chunks with hits are drained per kept run.
// THIS IS SUPER SLOW
pub fn remove_chunked_into_new(data: &mut Vec<i32>, threshold: i32) -> Vec<i32> {
    // Multiple of 4 so the per-chunk compare auto-vectorizes on NEON's 4 lanes.
    const CHUNK: usize = 32;

    let len = data.len();
    let mut kept = Vec::with_capacity(len);
    let mut base = 0usize;

    // First decide, using the vectorized per-chunk search, which absolute
    // indices to keep. We record them as contiguous [start, end) runs so we can
    // drain each run out of `data` in a single move.
    let mut keep_runs: Vec<(usize, usize)> = Vec::new();
    let mut run_start: Option<usize> = None;

    let mut push_run_end = |run_start: &mut Option<usize>, end: usize| {
        if let Some(start) = run_start.take() {
            keep_runs.push((start, end));
        }
    };

    while base + CHUNK <= len {
        let chunk = &data[base..base + CHUNK];

        // Vectorized search of this chunk: count hits (keeps it in NEON).
        let hits: i32 = chunk.iter().map(|d| (*d > threshold) as i32).sum();

        if hits == 0 {
            // Whole chunk is kept: extend the current run across it.
            if run_start.is_none() {
                run_start = Some(base);
            }
        } else {
            // Mixed chunk: split the kept elements into runs.
            for (i, d) in chunk.iter().enumerate() {
                let idx = base + i;
                if *d <= threshold {
                    if run_start.is_none() {
                        run_start = Some(idx);
                    }
                } else {
                    push_run_end(&mut run_start, idx);
                }
            }
        }

        base += CHUNK;
    }

    // Scalar tail for the remaining (< CHUNK) elements.
    while base < len {
        if data[base] <= threshold {
            if run_start.is_none() {
                run_start = Some(base);
            }
        } else {
            push_run_end(&mut run_start, base);
        }
        base += 1;
    }
    // Close any run that reaches the end of the vector.
    push_run_end(&mut run_start, len);

    // Drain each kept run out of `data`, in forward order, into `kept`. Every
    // time we reach a run we first drain (and discard) the hit(s) that precede
    // it, so `data` keeps shrinking from the front and the next run always
    // starts at index 0 of what remains.
    let mut consumed = 0usize; // absolute index up to which `data` is emptied
    for &(start, end) in keep_runs.iter() {
        // Discard the removed elements sitting between the last run and this one.
        if start > consumed {
            data.drain(0..(start - consumed));
        }
        // Move the kept run out of `data` (draining, not copying) into `kept`.
        kept.extend(data.drain(0..(end - start)));
        consumed = end;
    }

    // Drain anything left (trailing hits) so the input ends up empty, matching
    // "drain everything and return only what we're keeping".
    data.clear();

    kept
}

// Search the whole vec with vectorized search then remove all of the items over threshold in a
// single pass
pub fn remove_batch(data: &mut Vec<i32>, threshold: i32) {
    let positions = find_all_greater::compiler_vectorize_compare_chunks(&data, threshold);

    let mut pos_cursor = 0usize;
    let mut write = 0usize;

    for read in 0..data.len() {
        if pos_cursor < positions.len() && positions[pos_cursor] as usize == read {
            // This index is slated for removal; skip it and advance the cursor.
            pos_cursor += 1;
        } else {
            data[write] = data[read];
            write += 1;
        }
    }

    data.truncate(write);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(data: &[i32], threshold: i32) -> Vec<i32> {
        data.iter().copied().filter(|d| *d < threshold).collect()
    }

    #[test]
    fn remove_chunked_matches_retain() {
        let threshold = 95;
        let cases: Vec<Vec<i32>> = vec![
            // Multiple hits inside a single 32-chunk.
            {
                let mut v: Vec<i32> = (0..100).map(|i| (i % 90) - 45).collect();
                for p in [0usize, 1, 2, 5, 31, 32, 63, 99] {
                    v[p] = 100;
                }
                v
            },
            // All hits.
            vec![100; 70],
            // No hits.
            (0..70).map(|i| (i % 90) - 45).collect(),
            // Hits only in the scalar tail (len not a multiple of 32).
            {
                let mut v = vec![0i32; 45];
                v[40] = 100;
                v[44] = 100;
                v
            },
            // Empty.
            vec![],
        ];

        for case in cases {
            let want = reference(&case, threshold);

            let mut got = case.clone();
            remove_chunked(&mut got, threshold);
            assert_eq!(got, want, "remove_chunked input: {:?}", case);

            let mut src = case.clone();
            let got_new = remove_chunked_into_new(&mut src, threshold);
            assert_eq!(got_new, want, "remove_chunked_into_new input: {:?}", case);
            // Draining moves every element out, so the source ends up empty.
            assert!(src.is_empty(), "source not drained for input: {:?}", case);
        }
    }
}
