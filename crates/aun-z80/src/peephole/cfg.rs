use super::*;
use crate::lir::{ControlFlow, LirInst, LirItem, LirLine};
mod typed;

pub(super) fn optimize_cfg(lines: &[LirLine]) -> (LineBuffer, bool) {
    let stream = lines;
    let (s0, c0) = typed::merge_ret_tails(stream);
    let (s1, c1) = typed::rewrite_cond_returns(&s0);
    let (s2, c2) = typed::remove_unreachable_bb_blocks(&s1);
    let (s3, c3) = typed::deduplicate_identical_blocks(&s2);
    let (s3b, c3b) = typed::deduplicate_identical_tail_regions(&s3);
    let (s4, c4) = typed::strip_unreferenced_bb_labels_and_invert_branches(&s3b);
    let (s5, c5) = typed::thread_empty_jumps(&s4);
    (s5.into(), c0 || c1 || c2 || c3 || c3b || c4 || c5)
}
