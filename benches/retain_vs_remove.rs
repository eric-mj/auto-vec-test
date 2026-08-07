use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

use auto_vec::retain_vs_remove;

// Build a Vec<i32> of `length` values that are all *below* the threshold,
// then plant `num_remove` values *above* the threshold spread evenly across
// the vector. Those planted values are exactly the elements that both
// `retain` and `remove` will drop, so `num_remove` directly controls how many
// items get removed.
fn generate_test_vec_int(length: u32, num_remove: u32) -> Vec<i32> {
    use rand::RngExt;

    let mut rng = rand::rng();
    // All base values sit below THRESHOLD (which is 95) so they are kept.
    let mut vec: Vec<i32> = (0..length).map(|_| rng.random_range(-90..=90)).collect();

    if num_remove > 0 {
        // Spread the removed items evenly so removals are not clustered.
        let stride = (length / num_remove).max(1) as usize;
        for i in 0..num_remove as usize {
            let idx = i * stride;
            if let Some(slot) = vec.get_mut(idx) {
                *slot = 100; // above THRESHOLD -> will be removed
            }
        }
    }

    vec
}

// Smaller than the find_* benches: `remove` calls Vec::remove in a loop, which
// is O(n) per call, so a 2B-element vector is not feasible here. 10M keeps the
// input large while letting the remove(100_000) sweep finish in a sane time.
const LENGTH: u32 = 10_000_000;
const THRESHOLD: i32 = 95;
const REMOVE_COUNTS: [u32; 3] = [1, 1_000, 100_000];

fn bench_retain_vs_remove(c: &mut Criterion) {
    let mut group = c.benchmark_group("retain_vs_remove");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    for &num_remove in &REMOVE_COUNTS {
        // Build the input once per removal count and clone a fresh copy on
        // every iteration, since both functions mutate the vector in place.
        let input = generate_test_vec_int(LENGTH, num_remove);

        group.bench_with_input(
            BenchmarkId::new("retain", num_remove),
            &input,
            |b, input| {
                b.iter_batched_ref(
                    || input.clone(),
                    |data| retain_vs_remove::retain(black_box(data), black_box(THRESHOLD)),
                    criterion::BatchSize::LargeInput,
                )
            },
        );

        // group.bench_with_input(
        //     BenchmarkId::new("remove", num_remove),
        //     &input,
        //     |b, input| {
        //         b.iter_batched_ref(
        //             || input.clone(),
        //             |data| retain_vs_remove::remove(black_box(data), black_box(THRESHOLD)),
        //             criterion::BatchSize::LargeInput,
        //         )
        //     },
        // );

        group.bench_with_input(
            BenchmarkId::new("remove_batch", num_remove),
            &input,
            |b, input| {
                b.iter_batched_ref(
                    || input.clone(),
                    |data| retain_vs_remove::remove_batch(black_box(data), black_box(THRESHOLD)),
                    criterion::BatchSize::LargeInput,
                )
            },
        );

        group.bench_with_input(
            BenchmarkId::new("remove_chunked", num_remove),
            &input,
            |b, input| {
                b.iter_batched_ref(
                    || input.clone(),
                    |data| retain_vs_remove::remove_chunked(black_box(data), black_box(THRESHOLD)),
                    criterion::BatchSize::LargeInput,
                )
            },
        );

        // Drains the input into a new Vec, so it mutates (empties) the source
        // and needs a fresh clone each iteration.
        // VERY SLOW
        // group.bench_with_input(
        //     BenchmarkId::new("remove_chunked_into_new", num_remove),
        //     &input,
        //     |b, input| {
        //         b.iter_batched_ref(
        //             || input.clone(),
        //             |data| {
        //                 retain_vs_remove::remove_chunked_into_new(
        //                     black_box(data),
        //                     black_box(THRESHOLD),
        //                 )
        //             },
        //             criterion::BatchSize::LargeInput,
        //         )
        //     },
        // );
    }

    group.finish();
}

criterion_group!(benches, bench_retain_vs_remove);
criterion_main!(benches);
