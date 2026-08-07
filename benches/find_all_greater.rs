use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};

use auto_vec::find_all_greater;

// Same input shape as find_first_greater, but since we're collecting *all*
// matches (rather than short-circuiting) we plant the 100 at several positions
// spread across the vector so the functions have to keep finding hits the whole
// way through the scan.
fn generate_test_vec_int(length: u32, find_positions: &[u32]) -> Vec<i32> {
    use rand::RngExt;

    let mut rng = rand::rng();
    let mut vec: Vec<i32> = (0..length).map(|_| rng.random_range(-90..=90)).collect();

    for &find_position in find_positions {
        if let Some(slot) = vec.get_mut(find_position as usize) {
            *slot = 100;
        }
    }

    vec
}

const LENGTH: u32 = 2_000_000_000;
// Spread the planted values across the vector so there are multiple hits to
// collect rather than a single one.
const FIND_POSITIONS: [u32; 5] = [
    100_000_000,
    600_000_000,
    1_000_000_000,
    1_500_000_000,
    1_900_000_000,
];
const THRESHOLD: i32 = 95;

fn bench_find_all_greater(c: &mut Criterion) {
    // Build the ~8 GB input once and reuse it across all iterations.
    let input = generate_test_vec_int(LENGTH, &FIND_POSITIONS);

    let mut group = c.benchmark_group("find_all_greater");
    // A single scan of 2B elements is slow, so keep the sample count low and
    // give Criterion a long-enough window to collect its samples.
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    group.bench_function("as_iterator", |b| {
        b.iter(|| find_all_greater::as_iterator(black_box(&input), black_box(THRESHOLD)))
    });

    group.bench_function("compiler_vectorize_compare_chunks", |b| {
        b.iter(|| {
            find_all_greater::compiler_vectorize_compare_chunks(
                black_box(&input),
                black_box(THRESHOLD),
            )
        })
    });

    group.finish();
}

criterion_group!(benches, bench_find_all_greater);
criterion_main!(benches);
