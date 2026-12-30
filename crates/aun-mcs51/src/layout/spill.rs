//! Chooses which call-tree frame bytes move to XData when Data and IData are exhausted.
//!
//! An XData access needs `mov dptr` + `movx`, so frames give up their least used bytes per byte
//! saved instead of whatever lands beyond the RAM limit. Accesses are weighted by loop depth.
use aun_ir::{BlockId, IrFunction, IrInst, SlotId, ValueId, cfg::Cfg};
use std::collections::HashMap;

/// Bounds the re-layout loop; bytes still over budget afterwards use the ordinary tail spill.
const MAX_STEPS: usize = 64;

/// `(slot weights, value weights)` of `f`, counting each access `8^loop_depth` times.
/// Values in `aliases` are read from their slot.
pub(super) fn access_weights(
    f: &IrFunction,
    aliases: &HashMap<ValueId, SlotId>,
) -> (HashMap<SlotId, u64>, HashMap<ValueId, u64>) {
    let cfg = Cfg::build(f);
    let mut depth: HashMap<BlockId, u32> = HashMap::new();
    for l in cfg.natural_loops() {
        for &b in &l.body {
            *depth.entry(b).or_default() += 1;
        }
    }
    let mut slots: HashMap<SlotId, u64> = HashMap::new();
    let mut vals: HashMap<ValueId, u64> = HashMap::new();
    let mut read = |slots: &mut HashMap<SlotId, u64>, v: ValueId, w: u64| match aliases.get(&v) {
        Some(&slot) => *slots.entry(slot).or_default() += w,
        None => *vals.entry(v).or_default() += w,
    };
    for bb in &f.blocks {
        let w = 8u64.pow(depth.get(&bb.id).copied().unwrap_or(0).min(4));
        for inst in &bb.insts {
            match inst {
                // An aliased load emits no code.
                IrInst::LoadLocal { dst, .. } if aliases.contains_key(dst) => continue,
                IrInst::LoadLocal { slot, .. }
                | IrInst::StoreLocal { slot, .. }
                | IrInst::AddrLocal { slot, .. } => *slots.entry(*slot).or_default() += w,
                _ => {}
            }
            if let Some(d) = inst.dst() {
                read(&mut slots, d, w);
            }
            inst.for_each_use(|v| read(&mut slots, v, w));
        }
        bb.term.for_each_use(|v| read(&mut slots, v, w));
    }
    (slots, vals)
}

/// One Data-resident slot or value: frame offset, size, and access weight.
#[derive(Clone, Copy)]
pub(super) struct Item {
    pub off: u16,
    pub size: u16,
    pub weight: u64,
}

fn cost_above(items: &[Item], limit: u16) -> u64 {
    items
        .iter()
        .filter(|i| i.off + i.size > limit)
        .map(|i| i.weight * u64::from(i.size))
        .sum()
}

/// Functions stacked under the highest frame end, which together determine the tree size.
fn critical_chain(
    offsets: &HashMap<usize, u16>,
    sizes: &[u16],
    reach: &[Vec<usize>],
) -> Vec<usize> {
    let mut nodes: Vec<usize> = offsets.keys().copied().filter(|&f| sizes[f] > 0).collect();
    nodes.sort_unstable();
    let end = |f: usize| offsets[&f] + sizes[f];
    let related = |a: usize, b: usize| {
        reach[a].binary_search(&b).is_ok() || reach[b].binary_search(&a).is_ok()
    };
    let mut chain = Vec::new();
    let mut cur = nodes
        .iter()
        .copied()
        .max_by_key(|&f| (end(f), std::cmp::Reverse(f)));
    while let Some(f) = cur {
        chain.push(f);
        cur = nodes
            .iter()
            .copied()
            .find(|&g| end(g) == offsets[&f] && related(f, g));
    }
    chain
}

/// Returns the Data bytes to keep per function so that the tree fits in `avail`, or `None` when
/// the tail spill is at least as cheap. `layout` maps frame sizes to frame offsets.
pub(super) fn plan(
    sizes: &[u16],
    items: &[Vec<Item>],
    callees: &[Vec<usize>],
    avail: u16,
    mut layout: impl FnMut(&[u16]) -> HashMap<usize, u16>,
) -> Option<Vec<u16>> {
    let first = layout(sizes);
    let mut order: Vec<usize> = first.keys().copied().collect();
    order.sort_unstable();
    let tail_cost: u64 = order
        .iter()
        .map(|&f| cost_above(&items[f], avail.saturating_sub(first[&f])))
        .sum();
    let mut reach: Vec<Vec<usize>> = vec![Vec::new(); sizes.len()];
    for &f in &order {
        let mut r: Vec<usize> = super::collect_reachable(&[f], callees)
            .into_iter()
            .collect();
        r.sort_unstable();
        reach[f] = r;
    }

    let mut keep = sizes.to_vec();
    let mut offsets = first;
    for _ in 0..MAX_STEPS {
        let total = order.iter().map(|&f| offsets[&f] + keep[f]).max()?;
        if total <= avail {
            let cost: u64 = order.iter().map(|&f| cost_above(&items[f], keep[f])).sum();
            return (cost < tail_cost).then_some(keep);
        }
        let over = total - avail;
        let mut best: Option<(u64, u16, usize)> = None;
        for f in critical_chain(&offsets, &keep, &reach) {
            let saved = over.min(keep[f]);
            let added = cost_above(&items[f], keep[f] - saved) - cost_above(&items[f], keep[f]);
            // Compare `added / saved` without rounding.
            let better = best.is_none_or(|(a, s, g)| {
                let (l, r) = (added * u64::from(s), a * u64::from(saved));
                l < r || (l == r && f < g)
            });
            if better {
                best = Some((added, saved, f));
            }
        }
        let (_, saved, f) = best?;
        keep[f] -= saved;
        offsets = layout(&keep);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spills_cold_bytes_before_hot_outer_frame() {
        // 0 calls 1; the tail spill would evict the outer frame, which is the hot one here.
        let sizes = [4u16, 4];
        let item = |weight| {
            vec![Item {
                off: 0,
                size: 4,
                weight,
            }]
        };
        let callees = vec![vec![1], vec![]];
        let layout = |s: &[u16]| HashMap::from([(1, 0), (0, s[1])]);
        assert_eq!(
            plan(&sizes, &[item(64), item(1)], &callees, 4, layout),
            Some(vec![4, 0])
        );
        assert_eq!(
            plan(&sizes, &[item(1), item(64)], &callees, 4, layout),
            None
        );
    }
}
