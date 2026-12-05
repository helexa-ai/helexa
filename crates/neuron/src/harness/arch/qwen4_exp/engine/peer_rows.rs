//! Where a peer card's expert rows go in a prompt chunk (#428).
//!
//! The peer computes its experts' rows in the decode layout
//! (`neuron_peer_launch`), the prompt path groups rows by expert; this is
//! the map between them, built on the host from the chunk's routing.

use anyhow::{Result, ensure};

/// The peer's output rows, as `neuron_peer_launch` lays them out (token
/// t's at `t * k + r`, r the expert's rank among the token's ids), mapped
/// back to routed pairs: the first `ids.len()` values say whether the
/// peer computed the row (1) or not (0), the next which pair
/// (`t * k + j`) it is.
pub fn peer_rows(ids: &[i32], k: usize, theirs: &[bool]) -> Result<Vec<i32>> {
    ensure!(
        k > 0 && ids.len().is_multiple_of(k),
        "{} routed ids for {k} per token",
        ids.len()
    );
    let n = ids.len();
    let mut table = vec![0i32; 2 * n];
    for (t, token) in ids.chunks_exact(k).enumerate() {
        for (j, &e) in token.iter().enumerate() {
            let rank = token.iter().filter(|&&other| other < e).count();
            let row = t * k + rank;
            table[row] = i32::from(theirs.get(e as usize).copied().unwrap_or(false));
            table[n + row] = (t * k + j) as i32;
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::peer_rows;

    #[test]
    fn peer_rows_follow_the_launch_order() {
        // Two tokens, three experts each, unsorted; the peer holds 4 and 9.
        let ids = [9, 2, 4, 1, 9, 7];
        let mut theirs = vec![false; 10];
        theirs[4] = true;
        theirs[9] = true;
        let table = peer_rows(&ids, 3, &theirs).unwrap();
        let (owner, pair) = table.split_at(6);
        // Token 0 sorted: 2 (pair 1), 4 (pair 2), 9 (pair 0).
        // Token 1 sorted: 1 (pair 3), 7 (pair 5), 9 (pair 4).
        assert_eq!(pair, &[1, 2, 0, 3, 5, 4]);
        assert_eq!(owner, &[0, 1, 1, 0, 0, 1]);
    }
}
