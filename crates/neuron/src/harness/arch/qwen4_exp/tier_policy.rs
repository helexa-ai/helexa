//! Which experts the VRAM tier should hold, from decayed routing counts.
//!
//! Admitting every miss (LRU) lets an expert routed once displace one
//! that is routed every few tokens. Strata's adaptive tier instead counts
//! routings per (layer, expert), multiplies the counts by a decay after
//! each round, and every round swaps a layer's most-routed missing
//! experts for its least-routed resident ones, when the candidate's count
//! beats the victim's by a margin. This is that rule, as a pure function
//! of the counts and the residency.

/// The rule's knobs. Defaults are Strata's for a tier that holds 15-65%
/// of the experts (its #4870 mid-coverage values).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecayedPolicy {
    /// Decode steps between rounds.
    pub every: usize,
    /// What the counts are multiplied by after each round.
    pub decay: f32,
    /// A missing expert must have been routed at least this much.
    pub min_count: f32,
    /// ... and beat its victim by this much.
    pub min_gain: f32,
    /// Swaps per round, across all layers, best gain first.
    pub max_swaps: usize,
}

impl Default for DecayedPolicy {
    fn default() -> Self {
        Self {
            every: 2,
            decay: 0.92,
            min_count: 2.0,
            min_gain: 1.5,
            max_swaps: 16,
        }
    }
}

/// One swap: `admit` replaces `evict` in `layer`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Swap {
    pub layer: usize,
    pub admit: u32,
    pub evict: u32,
    pub gain: f32,
}

/// The round's swaps. `usage` is `[layer][expert]`; `resident(layer)`
/// lists the experts the tier holds there.
pub fn plan_swaps(
    policy: &DecayedPolicy,
    usage: &[f32],
    experts: usize,
    resident: impl Fn(usize) -> Vec<u32>,
) -> Vec<Swap> {
    let layers = usage.len() / experts.max(1);
    let mut swaps = Vec::new();
    let mut held = vec![false; experts];
    for layer in 0..layers {
        let u = &usage[layer * experts..(layer + 1) * experts];
        held.fill(false);
        let mut victims: Vec<(f32, u32)> = Vec::new();
        for e in resident(layer) {
            if let Some(h) = held.get_mut(e as usize) {
                *h = true;
                victims.push((u[e as usize], e));
            }
        }
        if victims.is_empty() {
            continue;
        }
        let mut candidates: Vec<(f32, u32)> = u
            .iter()
            .enumerate()
            .filter(|&(e, &c)| !held[e] && c >= policy.min_count)
            .map(|(e, &c)| (c, e as u32))
            .collect();
        if candidates.is_empty() {
            continue;
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        victims.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (c, v) in candidates.iter().zip(&victims) {
            if c.0 < v.0 + policy.min_gain {
                break;
            }
            swaps.push(Swap {
                layer,
                admit: c.1,
                evict: v.1,
                gain: c.0 - v.0,
            });
        }
    }
    swaps.sort_by(|a, b| b.gain.total_cmp(&a.gain));
    swaps.truncate(policy.max_swaps);
    swaps
}

/// The experts a second card's tier takes, per layer: the profile's
/// ranking first, then every expert it does not rank, both skipping what
/// the primary tier already holds (`primary(layer, expert)`), until
/// `budget` bytes are spent. `blob_bytes[layer]` is one expert's size.
///
/// The ranking orders by routing frequency, so the peer holds the next
/// hottest experts after the primary's. The unranked rest go last, layer
/// by layer within each expert index so no layer is favoured.
pub fn plan_peer(
    ranked: &[(u16, u16)],
    experts: usize,
    blob_bytes: &[usize],
    budget: u64,
    primary: impl Fn(usize, usize) -> bool,
) -> Vec<Vec<i32>> {
    let layers = blob_bytes.len();
    let mut taken = vec![false; layers * experts];
    let mut plan = vec![Vec::new(); layers];
    let mut left = budget;
    let unranked = (0..experts).flat_map(|e| (0..layers).map(move |l| (l, e)));
    let order = ranked
        .iter()
        .map(|&(l, e)| (l as usize, e as usize))
        .chain(unranked);
    for (l, e) in order {
        if l >= layers || e >= experts || taken[l * experts + e] || primary(l, e) {
            continue;
        }
        let bytes = blob_bytes[l] as u64;
        if bytes > left {
            break;
        }
        left -= bytes;
        taken[l * experts + e] = true;
        plan[l].push(e as i32);
    }
    plan
}

/// A card that could hold a peer expert tier.
#[derive(Debug, Clone, Copy)]
pub struct PeerCandidate {
    pub ordinal: usize,
    /// Free memory now, bytes.
    pub free: u64,
    /// Total memory, bytes.
    pub total: u64,
}

/// The share of a peer card kept free for other work, such as models
/// cortex cold-loads there: one eighth, 4 GiB of a 32 GB card.
pub const PEER_RESERVE_SHARE: u64 = 8;

/// A peer tier smaller than this does not pay for the traffic it adds.
pub const MIN_PEER_TIER: u64 = 2 << 30;

/// Bytes of `card` a peer tier may take: its free memory less the
/// reserve, which is `reserve` when set and a fixed share otherwise.
pub fn peer_budget(card: &PeerCandidate, reserve: Option<u64>) -> u64 {
    let reserve = reserve.unwrap_or(card.total / PEER_RESERVE_SHARE);
    card.free.saturating_sub(reserve)
}

/// The card to hold a peer tier: the one with the most room after its
/// reserve, if that room reaches [`MIN_PEER_TIER`]. Candidates are the
/// other cards whose kernels this build runs.
pub fn choose_peer(candidates: &[PeerCandidate], reserve: Option<u64>) -> Option<usize> {
    candidates
        .iter()
        .map(|c| (c.ordinal, peer_budget(c, reserve)))
        .filter(|&(_, budget)| budget >= MIN_PEER_TIER)
        .max_by_key(|&(ordinal, budget)| (budget, std::cmp::Reverse(ordinal)))
        .map(|(ordinal, _)| ordinal)
}

#[cfg(test)]
mod peer_choice_tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn card(ordinal: usize, free_gib: u64, total_gib: u64) -> PeerCandidate {
        PeerCandidate {
            ordinal,
            free: free_gib * GIB,
            total: total_gib * GIB,
        }
    }

    #[test]
    fn an_idle_card_keeps_an_eighth_free() {
        let c = card(1, 31, 32);
        assert_eq!(peer_budget(&c, None), 27 * GIB);
        assert_eq!(choose_peer(&[c], None), Some(1));
    }

    #[test]
    fn a_set_reserve_replaces_the_share() {
        let c = card(1, 31, 32);
        assert_eq!(peer_budget(&c, Some(8 * GIB)), 23 * GIB);
    }

    #[test]
    fn a_card_without_room_is_not_used() {
        // 5 GiB free of 24: 3 GiB reserved leaves 2 GiB, just enough;
        // 4 GiB free leaves 1 GiB, which is not.
        assert_eq!(choose_peer(&[card(1, 5, 24)], None), Some(1));
        assert_eq!(choose_peer(&[card(1, 4, 24)], None), None);
        assert_eq!(choose_peer(&[], None), None);
    }

    #[test]
    fn the_card_with_most_room_wins_and_ties_go_to_the_lower_ordinal() {
        let cards = [card(1, 10, 32), card(2, 20, 32), card(3, 20, 32)];
        assert_eq!(choose_peer(&cards, None), Some(2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> DecayedPolicy {
        DecayedPolicy {
            max_swaps: 100,
            ..DecayedPolicy::default()
        }
    }

    /// The hottest missing expert replaces the coldest resident one, and
    /// a candidate that does not clear the margin swaps nothing.
    #[test]
    fn the_hottest_miss_replaces_the_coldest_resident() {
        // One layer of 6: 0 and 1 resident (counts 5 and 1), 2..6 missing.
        let usage = [5.0, 1.0, 9.0, 2.0, 0.0, 2.4];
        let swaps = plan_swaps(&policy(), &usage, 6, |_| vec![0, 1]);
        // 9 beats 1 (gain 8); 2.4 against 5 does not clear 1.5.
        assert_eq!(
            swaps,
            [Swap {
                layer: 0,
                admit: 2,
                evict: 1,
                gain: 8.0
            }]
        );
    }

    #[test]
    fn a_rarely_routed_miss_never_displaces_anything() {
        // 1.9 is below the count floor even though the resident is at 0.
        let usage = [0.0, 1.9];
        assert!(plan_swaps(&policy(), &usage, 2, |_| vec![0]).is_empty());
    }

    /// Swaps are taken best gain first across layers, up to the cap.
    #[test]
    fn the_cap_keeps_the_best_gains_across_layers() {
        let usage = [
            0.0, 4.0, // layer 0: gain 4
            1.0, 9.0, // layer 1: gain 8
            0.0, 3.0, // layer 2: gain 3
        ];
        let capped = DecayedPolicy {
            max_swaps: 2,
            ..policy()
        };
        let swaps = plan_swaps(&capped, &usage, 2, |_| vec![0]);
        let picked: Vec<(usize, u32, u32)> =
            swaps.iter().map(|s| (s.layer, s.admit, s.evict)).collect();
        assert_eq!(picked, [(1, 1, 0), (0, 1, 0)]);
    }

    /// Several swaps in one layer pair hottest with coldest, in order,
    /// and stop at the first pair that does not clear the margin.
    #[test]
    fn pairs_go_hottest_with_coldest_until_the_margin_fails() {
        // Resident 0..3 at 0, 3, 6; missing 3..6 at 10, 7, 5.
        let usage = [0.0, 3.0, 6.0, 10.0, 7.0, 5.0];
        let swaps = plan_swaps(&policy(), &usage, 6, |_| vec![0, 1, 2]);
        let picked: Vec<(u32, u32)> = swaps.iter().map(|s| (s.admit, s.evict)).collect();
        // 10/0 and 7/3 clear 1.5; 5 against 6 does not.
        assert_eq!(picked, [(3, 0), (4, 1)]);
    }

    /// The peer takes the ranking's experts the primary lacks, in rank
    /// order, then the unranked rest, and stops at its budget.
    #[test]
    fn the_peer_takes_the_next_hottest_after_the_primary() {
        // 2 layers x 4 experts of 10 bytes; the primary holds (0, 1).
        let ranked = [(0, 1), (1, 3), (0, 2), (1, 3)];
        let primary = |l: usize, e: usize| (l, e) == (0, 1);
        let plan = plan_peer(&ranked, 4, &[10, 10], 30, primary);
        // (1, 3), (0, 2), then the first unranked: (0, 0).
        assert_eq!(plan, [vec![2, 0], vec![3]]);
        // A budget that is not a whole blob takes nothing more.
        assert_eq!(
            plan_peer(&ranked, 4, &[10, 10], 19, primary),
            [vec![], vec![3]]
        );
    }

    /// With room for everything the peer holds every expert the primary
    /// does not, each once.
    #[test]
    fn a_large_peer_holds_everything_the_primary_does_not() {
        let primary = |l: usize, e: usize| e == l;
        let plan = plan_peer(&[(1, 0)], 3, &[5, 7], u64::MAX, primary);
        assert_eq!(plan, [vec![1, 2], vec![0, 2]]);
    }
}
