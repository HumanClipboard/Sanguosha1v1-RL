use sgs_engine::Game;
use std::time::Instant;
fn main() {
    let start = Instant::now();
    let mut total = 0u64;
    let mut turns = 0u64;
    let mut x = 234567u64;
    for seed in 0..10000 {
        let mut g = Game::new(seed, seed as usize % 2, 10000);
        while g.result.is_none() {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            g.step((x >> 32) as usize % g.legal.len()).unwrap();
            total += 1;
        }
        turns += g.turns as u64;
    }
    let secs = start.elapsed().as_secs_f64();
    println!(
        "games=10000 decisions={total} turns={turns} elapsed={secs:.4} decisions/s={:.0}",
        total as f64 / secs
    )
}
