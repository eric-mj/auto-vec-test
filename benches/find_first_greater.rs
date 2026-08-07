use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};

use auto_vec::find_first_greater;

// Same input shape as the original main.rs: a Vec<i32> of `length` random
// values in -90..=90, with a single 100 planted at `find_position`.
fn generate_test_vec_int(length: u32, find_position: u32) -> Vec<i32> {
    use rand::RngExt;

    let mut rng = rand::rng();
    let mut vec: Vec<i32> = (0..length).map(|_| rng.random_range(-90..=90)).collect();

    if let Some(slot) = vec.get_mut(find_position as usize) {
        *slot = 100;
    }

    vec
}

const LENGTH: u32 = 2_000_000_000;
const FIND_POSITION: u32 = 1_900_000_000;
const THRESHOLD: i32 = 95;

fn bench_find_first_greater(c: &mut Criterion) {
    // Build the ~8 GB input once and reuse it across all iterations.
    let input = generate_test_vec_int(LENGTH, FIND_POSITION);

    let mut group = c.benchmark_group("find_first_greater");
    // A single scan of 2B elements is slow, so keep the sample count low and
    // give Criterion a long-enough window to collect its samples.
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    group.bench_function("naive", |b| {
        b.iter(|| find_first_greater::naive(black_box(&input), black_box(THRESHOLD)))
    });

    group.bench_function("as_iterator", |b| {
        b.iter(|| find_first_greater::as_iterator(black_box(&input), black_box(THRESHOLD)))
    });

    group.bench_function("iter_position", |b| {
        b.iter(|| find_first_greater::iter_position(black_box(&input), black_box(THRESHOLD)))
    });

    group.bench_function("compiler_vectorize_compare", |b| {
        b.iter(|| {
            find_first_greater::compiler_vectorize_compare(black_box(&input), black_box(THRESHOLD))
        })
    });

    group.bench_function("compiler_vectorize_compare_chunks", |b| {
        b.iter(|| {
            find_first_greater::compiler_vectorize_compare_chunks(
                black_box(&input),
                black_box(THRESHOLD),
            )
        })
    });

    group.bench_function("neon_intrinsics", |b| {
        b.iter(|| find_first_greater::neon_intrinsics(black_box(&input), black_box(THRESHOLD)))
    });

    group.finish();
}

criterion_group!(benches, bench_find_first_greater);
criterion_main!(benches);
