//! Size and cross-block rules over typed Z80 instructions.
//!
//! The rules are grouped by what they simplify. Slot rules work on a [`SlotBuf`], where a deleted
//! line leaves an empty slot, so liveness can be updated incrementally. Line rules rewrite a
//! `Vec<LirLine>`. The order in [`run_slot_rules`] and [`run_line_rules`] matters: later rules
//! match what earlier ones produce.

use super::buffer::LineBuffer;
use crate::lir::LirLine;

mod byte_values;
mod compare_sub;
mod countdown_helpers;
mod hl_pointer;
mod ldir_setup;
mod lir_query;
mod page_address;
mod register_moves;
mod slot_buf;
mod spill_reload;
mod stack_pairs;
#[cfg(test)]
mod tests;

pub(super) use hl_pointer::fold_adjacent_hl_sym_addrs_final;
pub(super) use spill_reload::forward_spilled_reg_reloads;
pub(super) use stack_pairs::coalesce_pop_push_pairs;

use slot_buf::{SlotBuf, count_label_preds, count_label_refs};

/// Rules tried in turn at each slot of the last scan.
const LOCAL_SLOT_RULES: [fn(&mut SlotBuf, usize) -> Option<usize>; 10] = [
    register_moves::zero_extend_c_without_hl,
    ldir_setup::keep_ldir_count_in_bc,
    page_address::fold_page_address_into_de,
    register_moves::drop_overwritten_hl_load,
    ldir_setup::keep_spilled_ldir_args_in_regs,
    page_address::fold_page_address_into_hl,
    byte_values::drop_dead_upper_shift_byte,
    byte_values::loop_long_zero_fill,
    byte_values::drop_a_reload_after_hl_store,
    ldir_setup::keep_ldir_wrapper_args_in_regs,
];

pub(super) fn run_slot_rules(lines: &LineBuffer) -> (LineBuffer, bool) {
    let mut buf = SlotBuf::new(lines);
    buf.scan(2, register_moves::fold_const_hl_into_ix);
    buf.scan(3, register_moves::drop_hl_reload_after_pop_ix);
    let label_refs = count_label_refs(&buf.out);
    buf.scan(9, |b, i| {
        byte_values::branch_to_shared_bool_blocks(b, &label_refs, i)
    });

    let preds = count_label_preds(&buf.out);
    buf.scan(4, |b, i| {
        compare_sub::reuse_u16_compare_difference(b, &preds, i)
    });
    let preds = if buf.changed {
        count_label_preds(&buf.out)
    } else {
        preds
    };
    buf.scan(7, |b, i| {
        compare_sub::reuse_u32_compare_difference(b, &preds, i)
    });
    buf.scan(9, ldir_setup::drop_ldir_dst_hl_save);
    buf.scan(5, page_address::step_page_address_with_inc_l);
    let preds = if buf.changed {
        count_label_preds(&buf.out)
    } else {
        preds
    };
    buf.scan(2, |b, i| {
        byte_values::drop_a_reload_after_cp_branch(b, &preds, i)
    });

    buf.scan(4, register_moves::store_bc_without_de_copy);
    byte_values::pair_constant_byte_stores(&mut buf);
    buf.scan(3, |b, i| {
        LOCAL_SLOT_RULES.iter().find_map(|rule| rule(b, i))
    });

    spill_reload::promote_late_dead_reg_u8_reads(&mut buf);
    if !buf.changed {
        return (LineBuffer::from(lines.to_vec()), false);
    }
    (LineBuffer::from(buf.into_lines(Vec::new())), true)
}

/// Whole-blob countdown-to-zero helper outlining (#430): runs once across all functions in a
/// resident or overlay blob so multiple single-site functions share `__aun_dec16_z`/`__aun_dec8_z`,
/// and child overlays reuse parent/resident helpers without re-emitting duplicate definitions.
pub(super) fn outline_countdown_helpers_blob(
    lines: &mut Vec<LirLine>,
    has_ext_dec16: bool,
    has_ext_dec8: bool,
) -> bool {
    let line_buf = LineBuffer::from(lines.clone());
    let mut buf = SlotBuf::new(&line_buf);
    let mut helpers: Vec<LirLine> = Vec::new();
    let changed = countdown_helpers::outline_countdown_to_zero_helpers(
        &mut buf.out,
        &mut helpers,
        &mut buf.live,
        &buf.label_idx,
        has_ext_dec16,
        has_ext_dec8,
    );
    if changed {
        *lines = buf.into_lines(helpers);
    }
    changed
}

pub(super) fn run_line_rules(buf: &LineBuffer) -> (LineBuffer, bool) {
    let mut lines: Vec<LirLine> = buf.to_vec();
    let changed = [
        byte_values::fold_consecutive_add_a_imm(&mut lines),
        register_moves::fold_dead_xor_a_and_ex_de_hl_call(&mut lines),
    ]
    .contains(&true);
    (LineBuffer::from(lines), changed)
}
