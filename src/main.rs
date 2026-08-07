use auto_vec::find_first_greater;

fn main() {
    // Correctness smoke check. Timing lives in the Criterion bench:
    //   cargo bench
    let input = generate_test_vec_int(2_000_000_000, 1_900_000_000);

    assert_eq!(find_first_greater::naive(&input, 95), 1_900_000_000);
    assert_eq!(find_first_greater::as_iterator(&input, 95), 1_900_000_000);
    assert_eq!(find_first_greater::iter_position(&input, 95), 1_900_000_000);
    assert_eq!(
        find_first_greater::compiler_vectorize_compare(&input, 95),
        1_900_000_000
    );
    assert_eq!(
        find_first_greater::compiler_vectorize_compare_chunks(&input, 95),
        1_900_000_000
    );
    assert_eq!(
        find_first_greater::neon_intrinsics(&input, 95),
        1_900_000_000
    );

    println!("all functions returned the expected index");
}

fn generate_test_vec_int(length: u32, find_position: u32) -> Vec<i32> {
    use rand::RngExt;

    let mut rng = rand::rng();
    let mut vec: Vec<i32> = (0..length).map(|_| rng.random_range(-90..=90)).collect();

    if let Some(slot) = vec.get_mut(find_position as usize) {
        *slot = 100;
    }

    vec
}
