use super::*;
use crate::lir::builder as b;

/// CFG-aware register-value cache across basic blocks within each function:
/// Tracks which fixed/relocatable memory addresses currently match `HL`, `DE`, and `A`
/// (and which `(ix + d)` 16-bit pair currently matches `HL`, `DE`, `BC`, or private RAM),
/// propagating states into intra-function `_bb<digits>` labels via predecessor intersection.
fn r8_idx(name: &str) -> Option<usize> {
    match name {
        "b" => Some(0),
        "c" => Some(1),
        "d" => Some(2),
        "e" => Some(3),
        "h" => Some(4),
        "l" => Some(5),
        _ => None,
    }
}

fn r8_from_idx(idx: usize) -> crate::lir::Reg8 {
    match idx {
        0 => crate::lir::Reg8::B,
        1 => crate::lir::Reg8::C,
        2 => crate::lir::Reg8::D,
        3 => crate::lir::Reg8::E,
        4 => crate::lir::Reg8::H,
        _ => crate::lir::Reg8::L,
    }
}

#[derive(Clone, Default, PartialEq, Eq)]
struct RegCache {
    hl_addrs: HashSet<MemAddr>,
    de_addrs: HashSet<MemAddr>,
    a_addrs: HashSet<MemAddr>,
    hl_ix_disp: Option<i8>,
    de_ix_disp: Option<i8>,
    bc_ix_disp: Option<i8>,
    a_ix_disp: Option<i8>,
    a_iy_disp: Option<i8>,
    /// Single-byte `(ix + d)` / `(iy + d)` cache for `[B, C, D, E, H, L]` (#200).
    r8_ix_disp: [Option<i8>; 6],
    r8_iy_disp: [Option<i8>; 6],
    /// Private RAM slots currently holding the exact 16-bit value of `(ix + d)`.
    ix_disp_in_mem: HashMap<i8, MemAddr>,
    a_eq_reg: Option<char>,
    a_imm: Option<u8>,
    a_zero_flags: bool,
    hl_base_off: Option<(MemAddr, i16)>,
    de_imm: Option<u16>,
}

impl RegCache {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn clear_ix_caches(&mut self) {
        self.hl_ix_disp = None;
        self.de_ix_disp = None;
        self.bc_ix_disp = None;
        self.a_ix_disp = None;
        self.r8_ix_disp = [None; 6];
        self.ix_disp_in_mem.clear();
    }

    fn clear_iy_caches(&mut self) {
        self.a_iy_disp = None;
        self.r8_iy_disp = [None; 6];
    }

    fn invalidate_non_private_mem(
        &mut self,
        cur_private: Option<&[(u16, u16)]>,
        uchiguri_base: Option<u16>,
    ) {
        if let Some(priv_ranges) = cur_private {
            self.hl_addrs
                .retain(|&a| in_private_ranges(a, uchiguri_base, priv_ranges));
            self.de_addrs
                .retain(|&a| in_private_ranges(a, uchiguri_base, priv_ranges));
            self.a_addrs
                .retain(|&a| in_private_ranges(a, uchiguri_base, priv_ranges));
            if let Some((base, _)) = self.hl_base_off
                && !in_private_ranges(base, uchiguri_base, priv_ranges)
            {
                self.hl_base_off = None;
            }
        } else {
            self.hl_addrs.clear();
            self.de_addrs.clear();
            self.a_addrs.clear();
            self.hl_base_off = None;
        }
    }

    fn invalidate_ix_byte(&mut self, wd: i8) {
        if let Some(hd) = self.hl_ix_disp
            && (wd == hd || hd.checked_add(1) == Some(wd))
        {
            self.hl_ix_disp = None;
        }
        if let Some(dd) = self.de_ix_disp
            && (wd == dd || dd.checked_add(1) == Some(wd))
        {
            self.de_ix_disp = None;
        }
        if let Some(bd) = self.bc_ix_disp
            && (wd == bd || bd.checked_add(1) == Some(wd))
        {
            self.bc_ix_disp = None;
        }
        if self.a_ix_disp == Some(wd) {
            self.a_ix_disp = None;
        }
        for slot in &mut self.r8_ix_disp {
            if *slot == Some(wd) {
                *slot = None;
            }
        }
        self.ix_disp_in_mem
            .retain(|&d, _| wd != d && d.checked_add(1) != Some(wd));
    }

    fn invalidate_iy_byte(&mut self, wd: i8) {
        if self.a_iy_disp == Some(wd) {
            self.a_iy_disp = None;
        }
        for slot in &mut self.r8_iy_disp {
            if *slot == Some(wd) {
                *slot = None;
            }
        }
    }

    fn invalidate_r8(&mut self, reg: &str) {
        let idxs: &[usize] = match reg {
            "b" => &[0],
            "c" => &[1],
            "bc" => &[0, 1],
            "d" => &[2],
            "e" => &[3],
            "de" => &[2, 3],
            "h" => &[4],
            "l" => &[5],
            "hl" => &[4, 5],
            _ => &[],
        };
        for &k in idxs {
            self.r8_ix_disp[k] = None;
            self.r8_iy_disp[k] = None;
        }
        if let Some(c) = self.a_eq_reg
            && reg.contains(c)
        {
            self.a_eq_reg = None;
        }
    }

    fn find_r8_for_ix_byte(&self, d: i8) -> Option<crate::lir::Reg8> {
        for (idx, &slot) in self.r8_ix_disp.iter().enumerate() {
            if slot == Some(d) {
                return Some(r8_from_idx(idx));
            }
        }
        if self.hl_ix_disp == Some(d) {
            return Some(crate::lir::Reg8::L);
        }
        if self.hl_ix_disp.and_then(|hd| hd.checked_add(1)) == Some(d) {
            return Some(crate::lir::Reg8::H);
        }
        if self.de_ix_disp == Some(d) {
            return Some(crate::lir::Reg8::E);
        }
        if self.de_ix_disp.and_then(|dd| dd.checked_add(1)) == Some(d) {
            return Some(crate::lir::Reg8::D);
        }
        if self.bc_ix_disp == Some(d) {
            return Some(crate::lir::Reg8::C);
        }
        if self.bc_ix_disp.and_then(|bd| bd.checked_add(1)) == Some(d) {
            return Some(crate::lir::Reg8::B);
        }
        None
    }

    fn find_r8_for_iy_byte(&self, d: i8) -> Option<crate::lir::Reg8> {
        for (idx, &slot) in self.r8_iy_disp.iter().enumerate() {
            if slot == Some(d) {
                return Some(r8_from_idx(idx));
            }
        }
        None
    }

    fn intersect_with(&mut self, other: &RegCache) {
        fn keep_eq<T: PartialEq>(a: &mut Option<T>, b: &Option<T>) {
            if a != b {
                *a = None;
            }
        }
        self.hl_addrs.retain(|x| other.hl_addrs.contains(x));
        self.de_addrs.retain(|x| other.de_addrs.contains(x));
        self.a_addrs.retain(|x| other.a_addrs.contains(x));
        keep_eq(&mut self.hl_ix_disp, &other.hl_ix_disp);
        keep_eq(&mut self.de_ix_disp, &other.de_ix_disp);
        keep_eq(&mut self.bc_ix_disp, &other.bc_ix_disp);
        keep_eq(&mut self.a_ix_disp, &other.a_ix_disp);
        keep_eq(&mut self.a_iy_disp, &other.a_iy_disp);
        for k in 0..6 {
            keep_eq(&mut self.r8_ix_disp[k], &other.r8_ix_disp[k]);
            keep_eq(&mut self.r8_iy_disp[k], &other.r8_iy_disp[k]);
        }
        self.ix_disp_in_mem
            .retain(|k, v| other.ix_disp_in_mem.get(k) == Some(v));
        keep_eq(&mut self.a_eq_reg, &other.a_eq_reg);
        keep_eq(&mut self.a_imm, &other.a_imm);
        self.a_zero_flags &= other.a_zero_flags;
        keep_eq(&mut self.hl_base_off, &other.hl_base_off);
        keep_eq(&mut self.de_imm, &other.de_imm);
    }

    fn invalidate_addr_bytes(&mut self, addr: MemAddr, width: u16) {
        let (is_u, a_start) = match addr {
            MemAddr::Uchiguri(o) => (true, o as u32),
            MemAddr::Fixed(a) => (false, a as u32),
        };
        let a_end = a_start + width as u32;
        let overlaps = |x: MemAddr, reg_w: u16| -> bool {
            let (x_u, x_start) = match x {
                MemAddr::Uchiguri(o) => (true, o as u32),
                MemAddr::Fixed(a) => (false, a as u32),
            };
            if x_u != is_u {
                return false;
            }
            let x_end = x_start + reg_w as u32;
            !(x_end <= a_start || a_end <= x_start)
        };
        self.hl_addrs.retain(|&x| !overlaps(x, 2));
        self.de_addrs.retain(|&x| !overlaps(x, 2));
        self.a_addrs.retain(|&x| !overlaps(x, 1));
        self.ix_disp_in_mem.retain(|_, &mut x| !overlaps(x, 2));
        if let Some((base, _)) = self.hl_base_off
            && overlaps(base, 2)
        {
            self.hl_base_off = None;
        }
    }

    /// Drops cached memory-address facts for single-block scratch slots when
    /// crossing a `_bb` boundary so later `eliminate_dead_bb_scratch_stores`
    /// never sees a cross-BB dependency on a store it assumes is block-local.
    fn invalidate_range(&mut self, uchiguri_base: Option<u16>, lo: u16, hi: u16) {
        let in_sb = |x: MemAddr, w: u16| -> bool {
            let Some(a) = (match (x, uchiguri_base) {
                (MemAddr::Uchiguri(off), Some(base)) => base.checked_add(off),
                (MemAddr::Fixed(a), None) => Some(a),
                _ => None,
            }) else {
                return false;
            };
            let a_end = u32::from(a) + u32::from(w);
            u32::from(a) < u32::from(hi) && a_end > u32::from(lo)
        };
        self.hl_addrs.retain(|&x| !in_sb(x, 2));
        self.de_addrs.retain(|&x| !in_sb(x, 2));
        self.a_addrs.retain(|&x| !in_sb(x, 1));
        self.ix_disp_in_mem.retain(|_, &mut x| !in_sb(x, 2));
        if let Some((base, _)) = self.hl_base_off
            && in_sb(base, 2)
        {
            self.hl_base_off = None;
        }
    }
}

fn format_mem_addr(addr: MemAddr) -> b::Arg {
    b::mem(addr.format_imm())
}

fn inst_touches_de(inst: &crate::lir::LirInst) -> bool {
    use crate::lir::{LirInst, Reg16, RegSet};
    let effects = inst.effects();
    effects.unknown
        || (effects.reads | effects.writes).intersects(RegSet::r16(Reg16::DE))
        || matches!(
            inst,
            LirInst::ExDeHl | LirInst::ExSpHl | LirInst::ExSpIndex(_)
        )
}

fn inst_writes_hl(inst: &crate::lir::LirInst) -> bool {
    use crate::lir::{LirInst, Reg16, RegSet};
    let effects = inst.effects();
    effects.unknown
        || effects.writes.intersects(RegSet::r16(Reg16::HL))
        || matches!(
            inst,
            LirInst::ExDeHl | LirInst::ExSpHl | LirInst::ExSpIndex(_)
        )
}

/// Checks whether a straight-line basic block after `ld (ix + wd), l; ld (ix + wd + 1), h`
/// clobbers `HL` and then reloads `(ix + wd)` into `HL` or `DE` while `DE` is completely
/// unused in between and dead after the reload (making `ld d, h; ld e, l` a net size & cycle win).
#[allow(clippy::too_many_arguments)]
fn should_save_ix_store_to_de(
    lines: &[LirLine],
    kinds: &[RuleKind],
    start_idx: usize,
    wd: i8,
    fn_start: usize,
    fn_end: usize,
    cur_private: Option<&Vec<(u16, u16)>>,
    uchiguri_base: Option<u16>,
) -> bool {
    let mut hl_clobbered = false;
    let mut j = start_idx;
    while j < kinds.len() {
        match &kinds[j] {
            RuleKind::EmptyOrComment => {
                if lines[j].is_barrier() {
                    return false;
                }
                j += 1;
            }
            RuleKind::Label(_) | RuleKind::Directive => return false,
            RuleKind::Inst {
                mnemonic,
                ops,
                inst,
            } => {
                let effects = inst.effects();
                if effects.unknown || effects.flow != crate::lir::ControlFlow::Next {
                    return false;
                }
                // Check for a 16-bit reload of `(ix + wd)` into `HL` or `DE`.
                if mnemonic == "ld"
                    && ops.len() == 2
                    && (ops[0].eq_ignore_ascii_case("l") || ops[0].eq_ignore_ascii_case("e"))
                    && ix_displacement(&ops[1]) == Some(wd)
                    && let Some(nj) = next_non_comment(kinds, j + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[nj]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ((ops[0].eq_ignore_ascii_case("l") && ops2[0].eq_ignore_ascii_case("h"))
                        || (ops[0].eq_ignore_ascii_case("e") && ops2[0].eq_ignore_ascii_case("d")))
                    && ix_displacement(&ops2[1]) == wd.checked_add(1)
                {
                    if !hl_clobbered {
                        return false;
                    }
                    if ops[0].eq_ignore_ascii_case("e") {
                        // Reload writes DE directly, so DE is dead before the reload.
                        return true;
                    }
                    // Reload writes HL; saving into DE is safe only if DE is dead after the reload.
                    return reg_pair_dead_after(lines, fn_start, fn_end, nj + 1, 'd', 'e');
                }

                // If DE is touched before the reload, we cannot use DE as a free holding pair.
                if inst_touches_de(inst) {
                    return false;
                }
                if effects
                    .writes
                    .intersects(crate::lir::RegSet::r16(crate::lir::Reg16::IX))
                {
                    return false;
                }
                for access in effects.memory.iter().flatten() {
                    use crate::lir::{MemoryAddress, MemoryKind, MemorySize, Reg16};
                    if access.kind == MemoryKind::Read {
                        continue;
                    }
                    match access.address {
                        MemoryAddress::Indirect {
                            base: Reg16::SP, ..
                        } => {} // Disjoint hardware stack.
                        MemoryAddress::Indirect {
                            base: Reg16::IX,
                            displacement,
                        } if matches!(inst, LirInst::LdInd8 { .. }) => {
                            let MemorySize::Bytes(width) = access.size else {
                                return false;
                            };
                            let start = i32::from(displacement);
                            let end = start + i32::from(width);
                            let target = i32::from(wd);
                            if start < target + 2 && target < end {
                                return false;
                            }
                        }
                        MemoryAddress::Fixed(expr) => {
                            let Some(addr) = view::expression_address(expr) else {
                                return false;
                            };
                            let MemorySize::Bytes(width) = access.size else {
                                return false;
                            };
                            let start = match (addr, uchiguri_base) {
                                (MemAddr::Fixed(a), None) => Some(a),
                                (MemAddr::Uchiguri(off), Some(base)) => base.checked_add(off),
                                _ => None,
                            };
                            if !start.is_some_and(|start| {
                                cur_private.is_some_and(|ranges| {
                                    ranges.iter().any(|&(lo, hi)| {
                                        start >= lo
                                            && u32::from(start) + u32::from(width) <= u32::from(hi)
                                    })
                                })
                            }) {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }

                if inst_writes_hl(inst) {
                    hl_clobbered = true;
                }
                j += 1;
            }
        }
    }
    false
}

fn inst_touches_bc(inst: &crate::lir::LirInst) -> bool {
    use crate::lir::{LirInst, Reg16, RegSet};
    let effects = inst.effects();
    effects.unknown
        || (effects.reads | effects.writes).intersects(RegSet::r16(Reg16::BC))
        || matches!(inst, LirInst::Djnz(_))
}

/// Conservative CFG check within `fn_start..fn_end`: returns `true` iff `B` and `C` are never
/// read along any reachable path from `from_idx` before being overwritten or returning from a
/// function that is already permitted to clobber `BC` (`!no_bc_fns`).
fn bc_dead_after_in_clobber_fn(
    lines: &[LirLine],
    kinds: &[RuleKind],
    fn_start: usize,
    fn_end: usize,
    from_idx: usize,
) -> bool {
    use crate::lir::{ControlFlow, Reg16, RegSet};
    let mut label_pos: HashMap<&str, usize> = HashMap::new();
    for (idx, kind) in kinds[fn_start..fn_end].iter().enumerate() {
        if let RuleKind::Label(lbl) = kind {
            label_pos.insert(lbl.as_str(), fn_start + idx);
        }
    }
    let mut visited: HashSet<(usize, u16)> = HashSet::new();
    let mut work: Vec<(usize, RegSet)> = vec![(from_idx, RegSet::r16(Reg16::BC))];
    while let Some((mut cur, mut rem)) = work.pop() {
        while cur < fn_end {
            if rem == RegSet::NONE {
                break;
            }
            if !visited.insert((cur, rem.bits())) {
                break;
            }
            if visited.len() > 256 {
                return false;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment => {
                    if matches!(
                        lines[cur].annotations.region,
                        Some(LirRegion::AsmBegin | LirRegion::VolatileBegin)
                    ) {
                        return false;
                    }
                    cur += 1;
                }
                RuleKind::Label(_) => cur += 1,
                RuleKind::Directive => return false,
                RuleKind::Inst {
                    mnemonic,
                    ops,
                    inst,
                } => {
                    let eff = inst.effects();
                    if eff.unknown
                        || matches!(
                            eff.flow,
                            ControlFlow::Unknown | ControlFlow::Indirect { .. }
                        )
                        || eff.reads.intersects(rem)
                    {
                        return false;
                    }
                    rem = rem.without(eff.writes);
                    if rem == RegSet::NONE {
                        break;
                    }
                    match mnemonic.as_str() {
                        "ret" => {
                            if ops.is_empty() {
                                break;
                            }
                            cur += 1;
                        }
                        "reti" | "retn" | "halt" | "call" | "rst" => return false,
                        "jp" | "jr" if ops.len() == 1 => {
                            let Some(&tp) = label_pos.get(ops[0].as_str()) else {
                                return false;
                            };
                            work.push((tp, rem));
                            break;
                        }
                        "jp" | "jr" | "djnz" => {
                            let Some(t) = ops.last() else {
                                return false;
                            };
                            let Some(&tp) = label_pos.get(t.as_str()) else {
                                return false;
                            };
                            work.push((tp, rem));
                            cur += 1;
                        }
                        _ => cur += 1,
                    }
                }
            }
        }
        if cur >= fn_end && rem != RegSet::NONE {
            return false;
        }
    }
    true
}

/// Checks whether a straight-line basic block after `ld (ix + wd), l; ld (ix + wd + 1), h`
/// clobbers `HL` and reloads `(ix + wd)` into `HL` or `DE` while `BC` is completely unused
/// in between and dead along all subsequent paths in a `BC`-clobbering function (#551).
#[allow(clippy::too_many_arguments)]
fn should_save_ix_store_to_bc(
    lines: &[LirLine],
    kinds: &[RuleKind],
    start_idx: usize,
    wd: i8,
    fn_start: usize,
    fn_end: usize,
    cur_private: Option<&Vec<(u16, u16)>>,
    uchiguri_base: Option<u16>,
) -> bool {
    let mut hl_clobbered = false;
    let mut j = start_idx;
    while j < kinds.len() {
        match &kinds[j] {
            RuleKind::EmptyOrComment => {
                if lines[j].is_barrier() {
                    return false;
                }
                j += 1;
            }
            RuleKind::Label(_) | RuleKind::Directive => return false,
            RuleKind::Inst {
                mnemonic,
                ops,
                inst,
            } => {
                let effects = inst.effects();
                if effects.unknown || effects.flow != crate::lir::ControlFlow::Next {
                    return false;
                }
                if mnemonic == "ld"
                    && ops.len() == 2
                    && (ops[0].eq_ignore_ascii_case("l") || ops[0].eq_ignore_ascii_case("e"))
                    && ix_displacement(&ops[1]) == Some(wd)
                    && let Some(nj) = next_non_comment(kinds, j + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[nj]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ((ops[0].eq_ignore_ascii_case("l") && ops2[0].eq_ignore_ascii_case("h"))
                        || (ops[0].eq_ignore_ascii_case("e") && ops2[0].eq_ignore_ascii_case("d")))
                    && ix_displacement(&ops2[1]) == wd.checked_add(1)
                {
                    if !hl_clobbered {
                        return false;
                    }
                    return bc_dead_after_in_clobber_fn(lines, kinds, fn_start, fn_end, nj + 1);
                }
                if inst_touches_bc(inst) {
                    return false;
                }
                if effects
                    .writes
                    .intersects(crate::lir::RegSet::r16(crate::lir::Reg16::IX))
                {
                    return false;
                }
                for access in effects.memory.iter().flatten() {
                    use crate::lir::{MemoryAddress, MemoryKind, MemorySize, Reg16};
                    if access.kind == MemoryKind::Read {
                        continue;
                    }
                    match access.address {
                        MemoryAddress::Indirect {
                            base: Reg16::SP, ..
                        } => {}
                        MemoryAddress::Indirect {
                            base: Reg16::IX,
                            displacement,
                        } if matches!(inst, LirInst::LdInd8 { .. }) => {
                            let MemorySize::Bytes(width) = access.size else {
                                return false;
                            };
                            let start = i32::from(displacement);
                            let end = start + i32::from(width);
                            let target = i32::from(wd);
                            if start < target + 2 && target < end {
                                return false;
                            }
                        }
                        MemoryAddress::Fixed(expr) => {
                            let Some(addr) = view::expression_address(expr) else {
                                return false;
                            };
                            let MemorySize::Bytes(width) = access.size else {
                                return false;
                            };
                            let start = match (addr, uchiguri_base) {
                                (MemAddr::Fixed(a), None) => Some(a),
                                (MemAddr::Uchiguri(off), Some(base)) => base.checked_add(off),
                                _ => None,
                            };
                            if !start.is_some_and(|start| {
                                cur_private.is_some_and(|ranges| {
                                    ranges.iter().any(|&(lo, hi)| {
                                        start >= lo
                                            && u32::from(start) + u32::from(width) <= u32::from(hi)
                                    })
                                })
                            }) {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
                if inst_writes_hl(inst) {
                    hl_clobbered = true;
                }
                j += 1;
            }
        }
    }
    false
}

fn immediate_value(op: &Operand) -> Option<u16> {
    op.immediate()
}

fn next_plain_inst(lines: &[LirLine], kinds: &[RuleKind], start: usize) -> Option<usize> {
    for idx in start..kinds.len() {
        match &kinds[idx] {
            RuleKind::EmptyOrComment => {
                if lines[idx].is_barrier() {
                    return None;
                }
            }
            RuleKind::Inst { .. } => return Some(idx),
            RuleKind::Label(_) | RuleKind::Directive => return None,
        }
    }
    None
}

#[cfg(test)]
pub(super) fn eliminate_redundant_reg_reloads(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    eliminate_redundant_reg_reloads_with_bc(
        lines,
        fn_private_ranges,
        fn_sb_ranges,
        &HashSet::new(),
        None,
    )
}

pub(super) fn eliminate_redundant_reg_reloads_with_bc(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
    rom_syms: Option<&HashSet<String>>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let mut fn_bounds: Vec<(usize, usize)> = vec![(0, lines.len()); lines.len()];
    {
        let mut cur_start = 0usize;
        let mut cur_fn_name: Option<&str> = None;
        let mut in_asm = false;
        for (idx, kind) in kinds.iter().enumerate() {
            let region = lines[idx].annotations.region;
            if region == Some(LirRegion::AsmBegin) {
                in_asm = true;
                continue;
            }
            if region == Some(LirRegion::AsmEnd) {
                in_asm = false;
                continue;
            }
            if in_asm {
                continue;
            }
            let is_new_fn = match kind {
                RuleKind::Label(lbl) => {
                    cur_fn_name.is_none()
                        || fn_private_ranges.contains_key(lbl)
                        || !is_intra_fn_label(lbl, cur_fn_name)
                }
                RuleKind::Directive => true,
                _ => false,
            };
            if is_new_fn {
                if idx > cur_start {
                    for b in &mut fn_bounds[cur_start..idx] {
                        *b = (cur_start, idx);
                    }
                }
                if let RuleKind::Label(lbl) = kind {
                    cur_start = idx;
                    cur_fn_name = Some(lbl.as_str());
                } else {
                    cur_start = idx + 1;
                    cur_fn_name = None;
                }
            }
        }
        if cur_start < lines.len() {
            for b in &mut fn_bounds[cur_start..lines.len()] {
                *b = (cur_start, lines.len());
            }
        }
    }

    // First, count incoming edges for every `_bb<digits>` label so we know whether we have
    // seen all predecessors (straight-line / forward-DAG blocks only; loop headers reset).
    let mut label_pos: HashMap<String, usize> = HashMap::new();
    for (idx, k) in kinds.iter().enumerate() {
        if let RuleKind::Label(lbl) = k {
            label_pos.insert(lbl.clone(), idx);
        }
    }
    let mut has_back_edge: HashSet<String> = HashSet::new();
    let mut in_cmp_ovf_stub = false;
    for (idx, k) in kinds.iter().enumerate() {
        match k {
            RuleKind::EmptyOrComment => {}
            RuleKind::Label(lbl) => {
                in_cmp_ovf_stub = lbl.contains("_cmp_ovf_");
            }
            RuleKind::Directive => {
                in_cmp_ovf_stub = false;
            }
            RuleKind::Inst { mnemonic, ops, .. } => {
                if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                    if !in_cmp_ovf_stub
                        && let Some(target) = ops.last()
                        && let Some(&tpos) = label_pos.get(target.as_str())
                        && tpos <= idx
                    {
                        has_back_edge.insert(target.to_string());
                    }
                } else if mnemonic != "ret" {
                    in_cmp_ovf_stub = false;
                }
            }
        }
    }

    let mut incoming: HashMap<String, Option<RegCache>> = HashMap::new();
    let record_edge =
        |target: &str, state: &RegCache, map: &mut HashMap<String, Option<RegCache>>| {
            if !is_bb_label(target) {
                return;
            }
            match map.get_mut(target) {
                None => {
                    map.insert(target.to_string(), Some(state.clone()));
                }
                Some(Some(existing)) => {
                    existing.intersect_with(state);
                }
                Some(None) => {}
            }
        };

    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;
    let mut cache = RegCache::default();
    let mut cur_private: Option<&Vec<(u16, u16)>> = None;
    let mut cur_sb: Option<(u16, u16)> = None;
    let mut cur_fn_prefix: Option<String> = None;
    let mut cur_can_use_bc = false;
    let mut cur_iy_is_rom = false;
    let mut reachable = true;
    let mut in_volatile = false;
    let mut in_asm = false;

    let mut i = 0usize;
    while i < lines.len() {
        match &kinds[i] {
            RuleKind::EmptyOrComment => {
                let t = lines[i].annotations.region;
                if t == Some(LirRegion::VolatileBegin) {
                    in_volatile = true;
                } else if t == Some(LirRegion::VolatileEnd) {
                    cache.invalidate_non_private_mem(cur_private.map(Vec::as_slice), uchiguri_base);
                    in_volatile = false;
                } else if t == Some(LirRegion::AsmBegin) {
                    cache.clear();
                    in_asm = true;
                } else if t == Some(LirRegion::AsmEnd) {
                    cache.clear();
                    in_asm = false;
                }
                out.push(lines[i].clone());
                i += 1;
            }
            RuleKind::Directive => {
                cache.clear();
                cur_private = None;
                cur_sb = None;
                cur_fn_prefix = None;
                cur_can_use_bc = false;
                cur_iy_is_rom = false;
                reachable = true;
                out.push(lines[i].clone());
                i += 1;
            }
            RuleKind::Label(lbl) => {
                if i == fn_bounds[i].0 {
                    cur_iy_is_rom = rom_syms.is_some_and(|rs| {
                        global_reload::fn_iy_is_rom(
                            lines,
                            &kinds,
                            fn_bounds[i].0,
                            fn_bounds[i].1,
                            rs,
                        )
                    });
                }
                if let Some(ranges) = fn_private_ranges.get(lbl) {
                    cur_private = Some(ranges);
                    cur_sb = fn_sb_ranges.get(lbl).copied();
                    cur_fn_prefix = Some(format!("{lbl}_"));
                    cur_can_use_bc = !no_bc_fns.contains(lbl);
                } else if !cur_fn_prefix.as_deref().is_some_and(|p| lbl.starts_with(p))
                    && !lbl.starts_with("__scan_cold_save_")
                    && !lbl.starts_with("__scan_reenter_")
                {
                    cur_private = None;
                    cur_sb = None;
                    cur_fn_prefix = None;
                    cur_can_use_bc = false;
                }
                if is_bb_label(lbl) && !has_back_edge.contains(lbl) {
                    if reachable {
                        record_edge(lbl, &cache, &mut incoming);
                    }
                    cache = incoming.remove(lbl).flatten().unwrap_or_default();
                    if let Some((lo, hi)) = cur_sb {
                        cache.invalidate_range(uchiguri_base, lo, hi);
                    }
                } else {
                    cache.clear();
                }
                reachable = true;
                out.push(lines[i].clone());
                i += 1;
            }
            RuleKind::Inst { mnemonic, ops, .. } => {
                if in_volatile || in_asm || lines[i].inline_asm {
                    let keep_priv = in_volatile
                        && !in_asm
                        && !lines[i].inline_asm
                        && matches!(
                            lines[i].item,
                            LirItem::Inst(
                                LirInst::StHlInd8 { .. }
                                    | LirInst::StMem8 { .. }
                                    | LirInst::St16Mem { .. }
                            )
                        );
                    if keep_priv {
                        cache.invalidate_non_private_mem(
                            cur_private.map(Vec::as_slice),
                            uchiguri_base,
                        );
                    } else {
                        cache.clear();
                    }
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }
                // Recognize 2-instruction `ld l, (ix + d); ld h, (ix + d+1)` and `ld e, (ix + d); ld d, (ix + d+1)`
                if mnemonic == "ld"
                    && ops.len() == 2
                    && (ops[0].eq_ignore_ascii_case("l") || ops[0].eq_ignore_ascii_case("e"))
                    && let Some(d0) = ix_displacement(&ops[1])
                    && let Some(ni) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[ni]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ((ops[0].eq_ignore_ascii_case("l") && ops2[0].eq_ignore_ascii_case("h"))
                        || (ops[0].eq_ignore_ascii_case("e") && ops2[0].eq_ignore_ascii_case("d")))
                    && ix_displacement(&ops2[1]) == d0.checked_add(1)
                {
                    let to_hl = ops[0].eq_ignore_ascii_case("l");
                    if (to_hl && cache.hl_ix_disp == Some(d0))
                        || (!to_hl && cache.de_ix_disp == Some(d0))
                    {
                        changed = true;
                        i = ni + 1;
                        continue;
                    }
                    cache.invalidate_r8(if to_hl { "hl" } else { "de" });
                    if to_hl && cache.de_ix_disp == Some(d0) {
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![
                                b::Arg::R8(crate::lir::Reg8::H),
                                b::Arg::R8(crate::lir::Reg8::D),
                            ],
                        )));
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![
                                b::Arg::R8(crate::lir::Reg8::L),
                                b::Arg::R8(crate::lir::Reg8::E),
                            ],
                        )));
                        cache.hl_addrs = cache.de_addrs.clone();
                        cache.hl_ix_disp = Some(d0);
                        cache.hl_base_off = None;
                        changed = true;
                        i = ni + 1;
                        continue;
                    }
                    if !to_hl && cache.hl_ix_disp == Some(d0) {
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![
                                b::Arg::R8(crate::lir::Reg8::D),
                                b::Arg::R8(crate::lir::Reg8::H),
                            ],
                        )));
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![
                                b::Arg::R8(crate::lir::Reg8::E),
                                b::Arg::R8(crate::lir::Reg8::L),
                            ],
                        )));
                        cache.de_addrs = cache.hl_addrs.clone();
                        cache.de_ix_disp = Some(d0);
                        cache.de_imm = None;
                        changed = true;
                        i = ni + 1;
                        continue;
                    }
                    if to_hl && cache.bc_ix_disp == Some(d0) {
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![
                                b::Arg::R8(crate::lir::Reg8::H),
                                b::Arg::R8(crate::lir::Reg8::B),
                            ],
                        )));
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![
                                b::Arg::R8(crate::lir::Reg8::L),
                                b::Arg::R8(crate::lir::Reg8::C),
                            ],
                        )));
                        cache.invalidate_r8("hl");
                        cache.hl_addrs.clear();
                        cache.hl_ix_disp = Some(d0);
                        cache.hl_base_off = None;
                        changed = true;
                        i = ni + 1;
                        continue;
                    }
                    if !to_hl && cache.bc_ix_disp == Some(d0) {
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![
                                b::Arg::R8(crate::lir::Reg8::D),
                                b::Arg::R8(crate::lir::Reg8::B),
                            ],
                        )));
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![
                                b::Arg::R8(crate::lir::Reg8::E),
                                b::Arg::R8(crate::lir::Reg8::C),
                            ],
                        )));
                        cache.invalidate_r8("de");
                        cache.de_addrs.clear();
                        cache.de_ix_disp = Some(d0);
                        cache.de_imm = None;
                        changed = true;
                        i = ni + 1;
                        continue;
                    }
                    if let Some(&mem_addr) = cache.ix_disp_in_mem.get(&d0) {
                        let mem_str = format_mem_addr(mem_addr);
                        if to_hl {
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![b::Arg::R16(crate::lir::Reg16::HL), b::arg(&(mem_str))],
                            )));
                            cache.invalidate_r8("hl");
                            cache.hl_addrs.clear();
                            cache.hl_addrs.insert(mem_addr);
                            cache.hl_ix_disp = Some(d0);
                            cache.hl_base_off = Some((mem_addr, 0));
                        } else {
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![b::Arg::R16(crate::lir::Reg16::DE), b::arg(&(mem_str))],
                            )));
                            cache.invalidate_r8("de");
                            cache.de_addrs.clear();
                            cache.de_addrs.insert(mem_addr);
                            cache.de_ix_disp = Some(d0);
                            cache.de_imm = None;
                        }
                        changed = true;
                        i = ni + 1;
                        continue;
                    }
                    if to_hl {
                        cache.invalidate_r8("hl");
                        cache.hl_addrs.clear();
                        cache.hl_ix_disp = Some(d0);
                        cache.hl_base_off = None;
                    } else {
                        cache.invalidate_r8("de");
                        cache.de_addrs.clear();
                        cache.de_ix_disp = Some(d0);
                        cache.de_imm = None;
                    }
                    out.push(lines[i].clone());
                    for line in &lines[i + 1..=ni] {
                        out.push(line.clone());
                    }
                    i = ni + 1;
                    continue;
                }

                if mnemonic == "ld" && ops.len() == 2 {
                    let dst_l = ops[0].to_ascii_lowercase();
                    let src_l = ops[1].to_ascii_lowercase();

                    if dst_l == "a"
                        && let Some(d) = ix_displacement(&ops[1])
                    {
                        if cache.a_ix_disp == Some(d) {
                            changed = true;
                            i += 1;
                            continue;
                        }
                        if let Some(reg) = cache.find_r8_for_ix_byte(d) {
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![b::Arg::R8(crate::lir::Reg8::A), b::Arg::R8(reg)],
                            )));
                            cache.a_addrs.clear();
                            cache.a_ix_disp = Some(d);
                            cache.a_iy_disp = None;
                            cache.a_eq_reg = match reg {
                                crate::lir::Reg8::B => Some('b'),
                                crate::lir::Reg8::C => Some('c'),
                                crate::lir::Reg8::D => Some('d'),
                                crate::lir::Reg8::E => Some('e'),
                                crate::lir::Reg8::H => Some('h'),
                                crate::lir::Reg8::L => Some('l'),
                                _ => None,
                            };
                            cache.a_imm = None;
                            changed = true;
                            i += 1;
                            continue;
                        }
                        cache.a_addrs.clear();
                        cache.a_ix_disp = Some(d);
                        cache.a_iy_disp = None;
                        cache.a_eq_reg = None;
                        cache.a_imm = None;
                        out.push(lines[i].clone());
                        i += 1;
                        continue;
                    }
                    if dst_l == "a"
                        && let Some(d) = iy_displacement(&ops[1])
                    {
                        if cache.a_iy_disp == Some(d) {
                            changed = true;
                            i += 1;
                            continue;
                        }
                        if let Some(reg) = cache.find_r8_for_iy_byte(d) {
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![b::Arg::R8(crate::lir::Reg8::A), b::Arg::R8(reg)],
                            )));
                            cache.a_addrs.clear();
                            cache.a_ix_disp = None;
                            cache.a_iy_disp = Some(d);
                            cache.a_eq_reg = match reg {
                                crate::lir::Reg8::B => Some('b'),
                                crate::lir::Reg8::C => Some('c'),
                                crate::lir::Reg8::D => Some('d'),
                                crate::lir::Reg8::E => Some('e'),
                                crate::lir::Reg8::H => Some('h'),
                                crate::lir::Reg8::L => Some('l'),
                                _ => None,
                            };
                            cache.a_imm = None;
                            changed = true;
                            i += 1;
                            continue;
                        }
                        cache.a_addrs.clear();
                        cache.a_ix_disp = None;
                        cache.a_iy_disp = Some(d);
                        cache.a_eq_reg = None;
                        cache.a_imm = None;
                        out.push(lines[i].clone());
                        i += 1;
                        continue;
                    }
                    if let Some(ri) = r8_idx(&dst_l)
                        && let Some(d) = ix_displacement(&ops[1])
                    {
                        let dst_reg = r8_from_idx(ri);
                        if cache.r8_ix_disp[ri] == Some(d) {
                            changed = true;
                            i += 1;
                            continue;
                        }
                        let fwd_reg = if cache.a_ix_disp == Some(d) {
                            Some(crate::lir::Reg8::A)
                        } else {
                            cache.find_r8_for_ix_byte(d)
                        };
                        cache.invalidate_r8(&dst_l);
                        match dst_l.as_str() {
                            "b" | "c" => {
                                cache.bc_ix_disp = None;
                                if cache.a_eq_reg == Some(dst_l.chars().next().unwrap()) {
                                    cache.a_eq_reg = None;
                                }
                            }
                            "d" | "e" => {
                                cache.de_addrs.clear();
                                cache.de_ix_disp = None;
                                cache.de_imm = None;
                            }
                            "h" | "l" => {
                                cache.hl_addrs.clear();
                                cache.hl_ix_disp = None;
                                cache.hl_base_off = None;
                            }
                            _ => {}
                        }
                        cache.r8_ix_disp[ri] = Some(d);
                        if let Some(sr) = fwd_reg {
                            if sr == crate::lir::Reg8::A {
                                cache.a_eq_reg = dst_l.chars().next();
                            }
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![b::Arg::R8(dst_reg), b::Arg::R8(sr)],
                            )));
                            changed = true;
                        } else {
                            out.push(lines[i].clone());
                        }
                        i += 1;
                        continue;
                    }
                    if let Some(ri) = r8_idx(&dst_l)
                        && let Some(d) = iy_displacement(&ops[1])
                    {
                        let dst_reg = r8_from_idx(ri);
                        if cache.r8_iy_disp[ri] == Some(d) {
                            changed = true;
                            i += 1;
                            continue;
                        }
                        let fwd_reg = if cache.a_iy_disp == Some(d) {
                            Some(crate::lir::Reg8::A)
                        } else {
                            cache.find_r8_for_iy_byte(d)
                        };
                        cache.invalidate_r8(&dst_l);
                        match dst_l.as_str() {
                            "b" | "c" => {
                                cache.bc_ix_disp = None;
                                if cache.a_eq_reg == Some(dst_l.chars().next().unwrap()) {
                                    cache.a_eq_reg = None;
                                }
                            }
                            "d" | "e" => {
                                cache.de_addrs.clear();
                                cache.de_ix_disp = None;
                                cache.de_imm = None;
                            }
                            "h" | "l" => {
                                cache.hl_addrs.clear();
                                cache.hl_ix_disp = None;
                                cache.hl_base_off = None;
                            }
                            _ => {}
                        }
                        cache.r8_iy_disp[ri] = Some(d);
                        if let Some(sr) = fwd_reg {
                            if sr == crate::lir::Reg8::A {
                                cache.a_eq_reg = dst_l.chars().next();
                            }
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![b::Arg::R8(dst_reg), b::Arg::R8(sr)],
                            )));
                            changed = true;
                        } else {
                            out.push(lines[i].clone());
                        }
                        i += 1;
                        continue;
                    }

                    // Check if `ld reg, (mem)` is already satisfied by the register cache!
                    if let Some(addr) = memory_address(&ops[1]) {
                        // Sequential `(HL)` pointer walking (Patterns A and B)
                        if dst_l == "hl"
                            && let Some((cur_base, cur_off)) = cache.hl_base_off
                            && addr == cur_base
                        {
                            let (fn_start, fn_end) = fn_bounds[i];
                            // Pattern B: `ld hl, (cur_base); ld de, <imm>; add hl, de`
                            if let Some(i1) = next_plain_inst(lines, &kinds, i + 1)
                                && let RuleKind::Inst {
                                    mnemonic: m1,
                                    ops: ops1,
                                    ..
                                } = &kinds[i1]
                                && m1 == "ld"
                                && ops1.len() == 2
                                && ops1[0].eq_ignore_ascii_case("de")
                                && let Some(imm) = immediate_value(&ops1[1])
                                && let Some(i2) = next_plain_inst(lines, &kinds, i1 + 1)
                                && let RuleKind::Inst {
                                    mnemonic: m2,
                                    ops: ops2,
                                    ..
                                } = &kinds[i2]
                                && m2 == "add"
                                && ops2.len() == 2
                                && ops2[0].eq_ignore_ascii_case("hl")
                                && ops2[1].eq_ignore_ascii_case("de")
                            {
                                let target_off = imm as i16;
                                let delta = (target_off as i32) - (cur_off as i32);
                                if (-3..=3).contains(&delta)
                                    && reg_pair_dead_after(
                                        lines,
                                        fn_start,
                                        fn_end,
                                        i2 + 1,
                                        'd',
                                        'e',
                                    )
                                    && flags_carry_dead_after(lines, fn_start, fn_end, i2 + 1)
                                {
                                    let step_inst = if delta > 0 {
                                        LirInst::Inc16(crate::lir::Reg16::HL)
                                    } else {
                                        LirInst::Dec16(crate::lir::Reg16::HL)
                                    };
                                    for _ in 0..delta.abs() {
                                        out.push(LirLine::from(step_inst.clone()));
                                    }
                                    cache.invalidate_r8("hl");
                                    cache.hl_addrs.clear();
                                    cache.hl_ix_disp = None;
                                    cache.hl_base_off = Some((cur_base, target_off));
                                    cache.de_imm = None;
                                    changed = true;
                                    i = i2 + 1;
                                    continue;
                                }
                            }

                            // Pattern A: `ld hl, (cur_base)` followed by k (0..=3) consecutive `inc hl`/`dec hl`
                            let mut dir: i16 = 0;
                            let mut matched_end = i;
                            let mut k: usize = 0;
                            let mut cur = i;
                            while k < 3 {
                                let Some(ni) = next_plain_inst(lines, &kinds, cur + 1) else {
                                    break;
                                };
                                let RuleKind::Inst {
                                    mnemonic: nm,
                                    ops: nops,
                                    ..
                                } = &kinds[ni]
                                else {
                                    break;
                                };
                                let step_dir = if nm == "inc"
                                    && nops.len() == 1
                                    && nops[0].eq_ignore_ascii_case("hl")
                                {
                                    1i16
                                } else if nm == "dec"
                                    && nops.len() == 1
                                    && nops[0].eq_ignore_ascii_case("hl")
                                {
                                    -1i16
                                } else {
                                    break;
                                };
                                if dir == 0 {
                                    dir = step_dir;
                                } else if dir != step_dir {
                                    break;
                                }
                                k += 1;
                                matched_end = ni;
                                cur = ni;
                            }
                            let target_off = (k as i16) * dir;
                            let delta = (target_off as i32) - (cur_off as i32);
                            let can_fold = (-3..=3).contains(&delta)
                                && ((k == 0 && delta.abs() <= 2) || (k >= 1 && delta.abs() <= 3));
                            if can_fold && !(k == 0 && delta == 0 && cache.hl_addrs.contains(&addr))
                            {
                                let step_inst = if delta > 0 {
                                    LirInst::Inc16(crate::lir::Reg16::HL)
                                } else {
                                    LirInst::Dec16(crate::lir::Reg16::HL)
                                };
                                for _ in 0..delta.abs() {
                                    out.push(LirLine::from(step_inst.clone()));
                                }
                                cache.invalidate_r8("hl");
                                cache.hl_addrs.clear();
                                cache.hl_ix_disp = None;
                                cache.hl_base_off = Some((cur_base, target_off));
                                changed = true;
                                i = matched_end + 1;
                                continue;
                            }
                        }

                        let already_loaded = match dst_l.as_str() {
                            "hl" => cache.hl_addrs.contains(&addr),
                            "de" => cache.de_addrs.contains(&addr),
                            "a" => cache.a_addrs.contains(&addr),
                            _ => false,
                        };
                        if already_loaded {
                            changed = true;
                            i += 1;
                            continue;
                        }
                        // Cross-register copy from already-cached 16-bit pair (2B/8T vs 3B/16T)
                        if dst_l == "hl" && cache.de_addrs.contains(&addr) {
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![
                                    b::Arg::R8(crate::lir::Reg8::H),
                                    b::Arg::R8(crate::lir::Reg8::D),
                                ],
                            )));
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![
                                    b::Arg::R8(crate::lir::Reg8::L),
                                    b::Arg::R8(crate::lir::Reg8::E),
                                ],
                            )));
                            cache.hl_addrs = cache.de_addrs.clone();
                            cache.hl_ix_disp = cache.de_ix_disp;
                            cache.hl_base_off = None;
                            changed = true;
                            i += 1;
                            continue;
                        }
                        if dst_l == "de" && cache.hl_addrs.contains(&addr) {
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![
                                    b::Arg::R8(crate::lir::Reg8::D),
                                    b::Arg::R8(crate::lir::Reg8::H),
                                ],
                            )));
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![
                                    b::Arg::R8(crate::lir::Reg8::E),
                                    b::Arg::R8(crate::lir::Reg8::L),
                                ],
                            )));
                            cache.de_addrs = cache.hl_addrs.clone();
                            cache.de_ix_disp = cache.hl_ix_disp;
                            cache.de_imm = None;
                            changed = true;
                            i += 1;
                            continue;
                        }
                        // Byte-slice reload from already-cached 16-bit register (e.g., 16->8 cast!)
                        if dst_l == "a" {
                            if cache.hl_addrs.contains(&addr) {
                                out.push(LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::A),
                                        b::Arg::R8(crate::lir::Reg8::L),
                                    ],
                                )));
                                cache.a_addrs.clear();
                                cache.a_addrs.insert(addr);
                                cache.a_ix_disp = None;
                                cache.a_eq_reg = None;
                                cache.a_imm = None;
                                changed = true;
                                i += 1;
                                continue;
                            }
                            if let Some(prev) = addr.sub_one()
                                && cache.hl_addrs.contains(&prev)
                            {
                                out.push(LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::A),
                                        b::Arg::R8(crate::lir::Reg8::H),
                                    ],
                                )));
                                cache.a_addrs.clear();
                                cache.a_addrs.insert(addr);
                                cache.a_ix_disp = None;
                                cache.a_eq_reg = None;
                                cache.a_imm = None;
                                changed = true;
                                i += 1;
                                continue;
                            }
                            if cache.de_addrs.contains(&addr) {
                                out.push(LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::A),
                                        b::Arg::R8(crate::lir::Reg8::E),
                                    ],
                                )));
                                cache.a_addrs.clear();
                                cache.a_addrs.insert(addr);
                                cache.a_ix_disp = None;
                                cache.a_eq_reg = None;
                                cache.a_imm = None;
                                changed = true;
                                i += 1;
                                continue;
                            }
                            if let Some(prev) = addr.sub_one()
                                && cache.de_addrs.contains(&prev)
                            {
                                out.push(LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::A),
                                        b::Arg::R8(crate::lir::Reg8::D),
                                    ],
                                )));
                                cache.a_addrs.clear();
                                cache.a_addrs.insert(addr);
                                cache.a_ix_disp = None;
                                cache.a_eq_reg = None;
                                cache.a_imm = None;
                                changed = true;
                                i += 1;
                                continue;
                            }
                        }
                        // Update cache for the loaded register
                        cache.invalidate_r8(&dst_l);
                        match dst_l.as_str() {
                            "hl" => {
                                cache.hl_addrs.clear();
                                cache.hl_addrs.insert(addr);
                                cache.hl_ix_disp = None;
                                cache.hl_base_off = Some((addr, 0));
                            }
                            "de" => {
                                cache.de_addrs.clear();
                                cache.de_addrs.insert(addr);
                                cache.de_ix_disp = None;
                                cache.de_imm = None;
                            }
                            "a" => {
                                cache.a_addrs.clear();
                                cache.a_addrs.insert(addr);
                                cache.a_ix_disp = None;
                                cache.a_iy_disp = None;
                                cache.a_eq_reg = None;
                                cache.a_imm = None;
                            }
                            "h" | "l" => {
                                cache.hl_addrs.clear();
                                cache.hl_ix_disp = None;
                                cache.hl_base_off = None;
                            }
                            "d" | "e" => {
                                cache.de_addrs.clear();
                                cache.de_ix_disp = None;
                                cache.de_imm = None;
                            }
                            "b" => {
                                cache.bc_ix_disp = None;
                                if cache.a_eq_reg == Some('b') {
                                    cache.a_eq_reg = None;
                                }
                            }
                            "c" => {
                                cache.bc_ix_disp = None;
                                if cache.a_eq_reg == Some('c') {
                                    cache.a_eq_reg = None;
                                }
                            }
                            "bc" => {
                                cache.bc_ix_disp = None;
                                cache.a_eq_reg = None;
                            }
                            "ix" => {
                                cache.clear_ix_caches();
                            }
                            "iy" => {
                                cache.clear_iy_caches();
                            }
                            _ => {}
                        }
                        out.push(lines[i].clone());
                        i += 1;
                        continue;
                    }

                    // Store `ld (mem), reg`: invalidate overlapping cached addresses, then record `addr`
                    if let Some(addr) = memory_address(&ops[0]) {
                        let w = fixed_memory_accesses(&kinds[i])
                            .find_map(|(target, size, kind)| {
                                if target == addr
                                    && kind != crate::lir::MemoryKind::Read
                                    && let crate::lir::MemorySize::Bytes(width) = size
                                {
                                    Some(width)
                                } else {
                                    None
                                }
                            })
                            .expect("typed fixed store width");
                        // A cached value written back unchanged is a no-op only
                        // for private RAM. Preserve global/MMIO and volatile writes,
                        // and require the entire access to lie in the private range.
                        let start = match (addr, uchiguri_base) {
                            (MemAddr::Uchiguri(off), Some(base)) => base.checked_add(off),
                            (MemAddr::Fixed(a), None) => Some(a),
                            _ => None,
                        };
                        let private = start.is_some_and(|a| {
                            cur_private.is_some_and(|ranges| {
                                ranges.iter().any(|&(lo, hi)| {
                                    a >= lo && u32::from(a) + u32::from(w) <= u32::from(hi)
                                })
                            })
                        });
                        let unchanged = match src_l.as_str() {
                            "hl" => cache.hl_addrs.contains(&addr),
                            "de" => cache.de_addrs.contains(&addr),
                            "a" => cache.a_addrs.contains(&addr),
                            _ => false,
                        };
                        if private && unchanged {
                            changed = true;
                            i += 1;
                            continue;
                        }
                        cache.invalidate_addr_bytes(addr, w);
                        // Storing to a non-escaping local/scratch in this function cannot alias `(ix + d)`.
                        let is_priv_store =
                            cur_private.is_some_and(|r| in_private_ranges(addr, uchiguri_base, r));
                        if !is_priv_store {
                            cache.clear_ix_caches();
                            if !cur_iy_is_rom {
                                cache.clear_iy_caches();
                            }
                        }
                        match src_l.as_str() {
                            "hl" => {
                                cache.hl_addrs.insert(addr);
                                if cache.hl_base_off.is_none() {
                                    cache.hl_base_off = Some((addr, 0));
                                }
                                if private && let Some(d) = cache.hl_ix_disp {
                                    cache.ix_disp_in_mem.insert(d, addr);
                                }
                            }
                            "de" => {
                                cache.de_addrs.insert(addr);
                                if private && let Some(d) = cache.de_ix_disp {
                                    cache.ix_disp_in_mem.insert(d, addr);
                                }
                            }
                            "a" => {
                                cache.a_addrs.insert(addr);
                            }
                            _ => {}
                        }
                        out.push(lines[i].clone());
                        i += 1;
                        continue;
                    }

                    // Indirect memory write `ld (ix + d), ...`: only invalidates ix_disp if overlapping,
                    // and retains non-escaping private locals/scratch that pointers cannot alias.
                    if dst_l.contains('(') {
                        cache.invalidate_non_private_mem(
                            cur_private.map(Vec::as_slice),
                            uchiguri_base,
                        );
                        if let Some(wd) = ix_displacement(&ops[0]) {
                            cache.invalidate_ix_byte(wd);
                            if !cur_iy_is_rom {
                                cache.clear_iy_caches();
                            }
                            if src_l == "a" {
                                cache.a_ix_disp = Some(wd);
                            } else if let Some(ri) = r8_idx(&src_l) {
                                cache.r8_ix_disp[ri] = Some(wd);
                            }
                            if (src_l == "l" || src_l == "e")
                                && let Some(ni) = next_plain_inst(lines, &kinds, i + 1)
                                && let RuleKind::Inst {
                                    mnemonic: m2,
                                    ops: ops2,
                                    ..
                                } = &kinds[ni]
                                && m2 == "ld"
                                && ops2.len() == 2
                                && ix_displacement(&ops2[0]) == wd.checked_add(1)
                                && ((src_l == "l" && ops2[1].eq_ignore_ascii_case("h"))
                                    || (src_l == "e" && ops2[1].eq_ignore_ascii_case("d")))
                            {
                                let wd1 = wd + 1;
                                cache.invalidate_ix_byte(wd1);
                                if src_l == "l" {
                                    cache.hl_ix_disp = Some(wd);
                                } else {
                                    cache.de_ix_disp = Some(wd);
                                }
                                out.push(lines[i].clone());
                                for line in &lines[i + 1..=ni] {
                                    out.push(line.clone());
                                }
                                // If HL is about to be clobbered before a same-block reload of `(ix + wd)`
                                // and DE is completely free in between, copy HL -> DE right after the store
                                // so the later reload becomes a fast register copy (or is eliminated).
                                if src_l == "l" {
                                    let (fn_start, fn_end) = fn_bounds[i];
                                    if should_save_ix_store_to_de(
                                        lines,
                                        &kinds,
                                        ni + 1,
                                        wd,
                                        fn_start,
                                        fn_end,
                                        cur_private,
                                        uchiguri_base,
                                    ) {
                                        out.push(LirLine::from(b::build(
                                            b::Opcode::Ld,
                                            vec![
                                                b::Arg::R8(crate::lir::Reg8::D),
                                                b::Arg::R8(crate::lir::Reg8::H),
                                            ],
                                        )));
                                        out.push(LirLine::from(b::build(
                                            b::Opcode::Ld,
                                            vec![
                                                b::Arg::R8(crate::lir::Reg8::E),
                                                b::Arg::R8(crate::lir::Reg8::L),
                                            ],
                                        )));
                                        cache.de_addrs = cache.hl_addrs.clone();
                                        cache.de_ix_disp = Some(wd);
                                        cache.de_imm = None;
                                        changed = true;
                                    } else if cur_can_use_bc
                                        && should_save_ix_store_to_bc(
                                            lines,
                                            &kinds,
                                            ni + 1,
                                            wd,
                                            fn_start,
                                            fn_end,
                                            cur_private,
                                            uchiguri_base,
                                        )
                                    {
                                        out.push(LirLine::from(b::build(
                                            b::Opcode::Ld,
                                            vec![
                                                b::Arg::R8(crate::lir::Reg8::B),
                                                b::Arg::R8(crate::lir::Reg8::H),
                                            ],
                                        )));
                                        out.push(LirLine::from(b::build(
                                            b::Opcode::Ld,
                                            vec![
                                                b::Arg::R8(crate::lir::Reg8::C),
                                                b::Arg::R8(crate::lir::Reg8::L),
                                            ],
                                        )));
                                        cache.invalidate_r8("bc");
                                        cache.bc_ix_disp = Some(wd);
                                        cache.a_eq_reg = None;
                                        changed = true;
                                    }
                                }
                                i = ni + 1;
                                continue;
                            }
                        } else if let Some(wd) = iy_displacement(&ops[0]) {
                            cache.invalidate_iy_byte(wd);
                            cache.clear_ix_caches();
                            if src_l == "a" {
                                cache.a_iy_disp = Some(wd);
                            } else if let Some(ri) = r8_idx(&src_l) {
                                cache.r8_iy_disp[ri] = Some(wd);
                            }
                        } else {
                            cache.clear_ix_caches();
                            if !cur_iy_is_rom {
                                cache.clear_iy_caches();
                            }
                        }
                        out.push(lines[i].clone());
                        i += 1;
                        continue;
                    }

                    // Eliminate redundant `ld a, r` or `ld r, a` when A already equals `r` (#601).
                    let is_noop_a_reg = matches!(
                        (dst_l.as_str(), src_l.as_str(), cache.a_eq_reg),
                        ("a", "b", Some('b'))
                            | ("b", "a", Some('b'))
                            | ("a", "c", Some('c'))
                            | ("c", "a", Some('c'))
                            | ("a", "d", Some('d'))
                            | ("d", "a", Some('d'))
                            | ("a", "e", Some('e'))
                            | ("e", "a", Some('e'))
                            | ("a", "h", Some('h'))
                            | ("h", "a", Some('h'))
                            | ("a", "l", Some('l'))
                            | ("l", "a", Some('l'))
                    );
                    if is_noop_a_reg {
                        changed = true;
                        i += 1;
                        continue;
                    }

                    // Fold `ld l, <op8>; ld h, 0; ld de, 0xXX00; add hl, de` -> `ld l, <op8>; ld h, 0xXX`
                    if dst_l == "l"
                        && let Some(i1) = next_plain_inst(lines, &kinds, i + 1)
                        && let RuleKind::Inst {
                            mnemonic: m1,
                            ops: ops1,
                            ..
                        } = &kinds[i1]
                        && m1 == "ld"
                        && ops1.len() == 2
                        && ops1[0].eq_ignore_ascii_case("h")
                        && immediate_value(&ops1[1]) == Some(0)
                        && let Some(i2) = next_plain_inst(lines, &kinds, i1 + 1)
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[i2]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ops2[0].eq_ignore_ascii_case("de")
                        && let Some(base) = immediate_value(&ops2[1])
                        && (base & 0xFF) == 0
                        && let Some(i3) = next_plain_inst(lines, &kinds, i2 + 1)
                        && let RuleKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                            ..
                        } = &kinds[i3]
                        && m3 == "add"
                        && ops3.len() == 2
                        && ops3[0].eq_ignore_ascii_case("hl")
                        && ops3[1].eq_ignore_ascii_case("de")
                        && {
                            let (fn_start, fn_end) = fn_bounds[i];
                            reg_pair_dead_after(lines, fn_start, fn_end, i3 + 1, 'd', 'e')
                                && flags_carry_dead_after(lines, fn_start, fn_end, i3 + 1)
                        }
                    {
                        let hi = (base >> 8) as u8;
                        out.push(lines[i].clone());
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![b::Arg::R8(crate::lir::Reg8::H), b::arg(&(hi))],
                        )));
                        cache.invalidate_r8("hl");
                        cache.hl_addrs.clear();
                        cache.hl_ix_disp = None;
                        cache.hl_base_off = None;
                        changed = true;
                        i = i3 + 1;
                        continue;
                    }

                    // Propagate `HL <-> DE` 16-bit register copies (`ld d, h; ld e, l` or `ld h, d; ld l, e`)
                    if ((dst_l == "d" && src_l == "h") || (dst_l == "e" && src_l == "l"))
                        && let Some(ni) = next_plain_inst(lines, &kinds, i + 1)
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ((dst_l == "d"
                            && ops2[0].eq_ignore_ascii_case("e")
                            && ops2[1].eq_ignore_ascii_case("l"))
                            || (dst_l == "e"
                                && ops2[0].eq_ignore_ascii_case("d")
                                && ops2[1].eq_ignore_ascii_case("h")))
                    {
                        cache.de_addrs = cache.hl_addrs.clone();
                        cache.de_ix_disp = cache.hl_ix_disp;
                        cache.invalidate_r8("de");
                        cache.de_imm = None;
                        out.push(lines[i].clone());
                        for line in &lines[i + 1..=ni] {
                            out.push(line.clone());
                        }
                        i = ni + 1;
                        continue;
                    }
                    if ((dst_l == "h" && src_l == "d") || (dst_l == "l" && src_l == "e"))
                        && let Some(ni) = next_plain_inst(lines, &kinds, i + 1)
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ((dst_l == "h"
                            && ops2[0].eq_ignore_ascii_case("l")
                            && ops2[1].eq_ignore_ascii_case("e"))
                            || (dst_l == "l"
                                && ops2[0].eq_ignore_ascii_case("h")
                                && ops2[1].eq_ignore_ascii_case("d")))
                    {
                        cache.hl_addrs = cache.de_addrs.clone();
                        cache.hl_ix_disp = cache.de_ix_disp;
                        cache.invalidate_r8("hl");
                        cache.hl_base_off = None;
                        out.push(lines[i].clone());
                        for line in &lines[i + 1..=ni] {
                            out.push(line.clone());
                        }
                        i = ni + 1;
                        continue;
                    }

                    if ((dst_l == "b" && src_l == "h") || (dst_l == "c" && src_l == "l"))
                        && let Some(ni) = next_plain_inst(lines, &kinds, i + 1)
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ((dst_l == "b"
                            && ops2[0].eq_ignore_ascii_case("c")
                            && ops2[1].eq_ignore_ascii_case("l"))
                            || (dst_l == "c"
                                && ops2[0].eq_ignore_ascii_case("b")
                                && ops2[1].eq_ignore_ascii_case("h")))
                    {
                        cache.bc_ix_disp = cache.hl_ix_disp;
                        cache.invalidate_r8("bc");
                        cache.a_eq_reg = None;
                        out.push(lines[i].clone());
                        for line in &lines[i + 1..=ni] {
                            out.push(line.clone());
                        }
                        i = ni + 1;
                        continue;
                    }
                    if ((dst_l == "b" && src_l == "d") || (dst_l == "c" && src_l == "e"))
                        && let Some(ni) = next_plain_inst(lines, &kinds, i + 1)
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ((dst_l == "b"
                            && ops2[0].eq_ignore_ascii_case("c")
                            && ops2[1].eq_ignore_ascii_case("e"))
                            || (dst_l == "c"
                                && ops2[0].eq_ignore_ascii_case("b")
                                && ops2[1].eq_ignore_ascii_case("d")))
                    {
                        cache.bc_ix_disp = cache.de_ix_disp;
                        cache.invalidate_r8("bc");
                        cache.a_eq_reg = None;
                        out.push(lines[i].clone());
                        for line in &lines[i + 1..=ni] {
                            out.push(line.clone());
                        }
                        i = ni + 1;
                        continue;
                    }
                    if ((dst_l == "h" && src_l == "b") || (dst_l == "l" && src_l == "c"))
                        && let Some(ni) = next_plain_inst(lines, &kinds, i + 1)
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ((dst_l == "h"
                            && ops2[0].eq_ignore_ascii_case("l")
                            && ops2[1].eq_ignore_ascii_case("c"))
                            || (dst_l == "l"
                                && ops2[0].eq_ignore_ascii_case("h")
                                && ops2[1].eq_ignore_ascii_case("b")))
                    {
                        cache.hl_addrs.clear();
                        cache.hl_ix_disp = cache.bc_ix_disp;
                        cache.invalidate_r8("hl");
                        cache.hl_base_off = None;
                        out.push(lines[i].clone());
                        for line in &lines[i + 1..=ni] {
                            out.push(line.clone());
                        }
                        i = ni + 1;
                        continue;
                    }

                    // #793: `ld hl, IMM; ld de, (addr)` when `HL` already holds `(addr)` ->
                    // `ex de, hl; ld hl, IMM` (-3 B, -16 T).
                    if dst_l == "hl"
                        && !cache.hl_addrs.is_empty()
                        && matches!(
                            lines[i].item,
                            LirItem::Inst(LirInst::Ld16Imm {
                                dst: crate::lir::Reg16::HL,
                                ..
                            })
                        )
                        && let Some(ni) = next_plain_inst(lines, &kinds, i + 1)
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ops2[0].eq_ignore_ascii_case("de")
                        && memory_address(&ops2[1]).is_some_and(|a| cache.hl_addrs.contains(&a))
                    {
                        out.push(LirLine::from(LirInst::ExDeHl));
                        out.push(lines[i].clone());
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        cache.de_addrs = std::mem::take(&mut cache.hl_addrs);
                        cache.de_ix_disp = cache.hl_ix_disp.take();
                        cache.de_imm = None;
                        cache.hl_base_off = None;
                        cache.invalidate_r8("hl");
                        cache.invalidate_r8("de");
                        changed = true;
                        i = ni + 1;
                        continue;
                    }

                    // Register-to-register or immediate load invalidates only the modified register
                    cache.invalidate_r8(&dst_l);
                    match dst_l.as_str() {
                        "hl" => {
                            cache.hl_addrs.clear();
                            cache.hl_ix_disp = None;
                            cache.hl_base_off = None;
                        }
                        "h" | "l" => {
                            cache.hl_addrs.clear();
                            cache.hl_ix_disp = None;
                            cache.hl_base_off = None;
                            if src_l == "a" {
                                cache.a_eq_reg = dst_l.chars().next();
                            }
                        }
                        "de" => {
                            cache.de_addrs.clear();
                            cache.de_ix_disp = None;
                            cache.de_imm = immediate_value(&ops[1]);
                        }
                        "d" | "e" => {
                            cache.de_addrs.clear();
                            cache.de_ix_disp = None;
                            cache.de_imm = None;
                            if src_l == "a" {
                                cache.a_eq_reg = dst_l.chars().next();
                            }
                        }
                        "a" => {
                            let imm8 = immediate_value(&ops[1]).and_then(|v| u8::try_from(v).ok());
                            if let Some(k) = imm8
                                && cache.a_imm == Some(k)
                            {
                                // Redundant `ld a, k` when A already holds `k` (flags untouched).
                                changed = true;
                                i += 1;
                                continue;
                            }
                            cache.a_addrs.clear();
                            cache.a_ix_disp = None;
                            cache.a_iy_disp = None;
                            cache.a_eq_reg = match src_l.as_str() {
                                "b" => Some('b'),
                                "c" => Some('c'),
                                "d" => Some('d'),
                                "e" => Some('e'),
                                "h" => Some('h'),
                                "l" => Some('l'),
                                _ => None,
                            };
                            cache.a_imm = imm8;
                        }
                        "b" | "c" => {
                            cache.bc_ix_disp = None;
                            if src_l == "a" {
                                cache.a_eq_reg = dst_l.chars().next();
                            }
                        }
                        "bc" => {
                            cache.bc_ix_disp = None;
                        }
                        "ix" => {
                            cache.clear_ix_caches();
                        }
                        "iy" => {
                            cache.clear_iy_caches();
                        }
                        _ => {}
                    }
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }

                // `ex de, hl` swaps `hl_addrs` and `de_addrs` (and `hl_ix_disp` / `de_ix_disp`)!
                if mnemonic == "ex"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("de")
                    && ops[1].eq_ignore_ascii_case("hl")
                {
                    std::mem::swap(&mut cache.hl_addrs, &mut cache.de_addrs);
                    std::mem::swap(&mut cache.hl_ix_disp, &mut cache.de_ix_disp);
                    cache.r8_ix_disp.swap(2, 4);
                    cache.r8_ix_disp.swap(3, 5);
                    cache.r8_iy_disp.swap(2, 4);
                    cache.r8_iy_disp.swap(3, 5);
                    cache.hl_base_off = None;
                    cache.de_imm = None;
                    cache.a_eq_reg = match cache.a_eq_reg {
                        Some('d') => Some('h'),
                        Some('h') => Some('d'),
                        Some('e') => Some('l'),
                        Some('l') => Some('e'),
                        other => other,
                    };
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }

                // Pure flag-only instructions preserve caches (but overwrite flags!)
                if matches!(mnemonic.as_str(), "bit" | "cp") {
                    cache.a_zero_flags = false;
                    if mnemonic == "cp"
                        && ops.len() == 1
                        && let Some(reg) = ix_displacement(&ops[0])
                            .and_then(|d| {
                                if cache.a_ix_disp == Some(d) {
                                    Some(crate::lir::Reg8::A)
                                } else {
                                    cache.find_r8_for_ix_byte(d)
                                }
                            })
                            .or_else(|| {
                                iy_displacement(&ops[0]).and_then(|d| {
                                    if cache.a_iy_disp == Some(d) {
                                        Some(crate::lir::Reg8::A)
                                    } else {
                                        cache.find_r8_for_iy_byte(d)
                                    }
                                })
                            })
                    {
                        out.push(LirLine::from(b::build(
                            b::Opcode::Cp,
                            vec![b::Arg::R8(reg)],
                        )));
                        changed = true;
                        i += 1;
                        continue;
                    }
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }
                if matches!(
                    mnemonic.as_str(),
                    "add"
                        | "adc"
                        | "sub"
                        | "sbc"
                        | "and"
                        | "or"
                        | "xor"
                        | "cpl"
                        | "neg"
                        | "rlca"
                        | "rrca"
                        | "rla"
                        | "rra"
                ) {
                    let mut emitted_alu_override: Option<LirLine> = None;
                    if let Some(alu_op) = match mnemonic.as_str() {
                        "or" if ops.len() == 1 => Some((b::Opcode::Or, 0usize, false)),
                        "and" if ops.len() == 1 => Some((b::Opcode::And, 0usize, false)),
                        "xor" if ops.len() == 1 => Some((b::Opcode::Xor, 0usize, false)),
                        "sub" if ops.len() == 1 => Some((b::Opcode::Sub, 0usize, false)),
                        "add" if ops.len() == 2 && ops[0].eq_ignore_ascii_case("a") => {
                            Some((b::Opcode::Add, 1usize, true))
                        }
                        "adc" if ops.len() == 2 && ops[0].eq_ignore_ascii_case("a") => {
                            Some((b::Opcode::Adc, 1usize, true))
                        }
                        "sbc" if ops.len() == 2 && ops[0].eq_ignore_ascii_case("a") => {
                            Some((b::Opcode::Sbc, 1usize, true))
                        }
                        _ => None,
                    } {
                        let (opcode, rhs_idx, has_a_dst) = alu_op;
                        let rhs_op = &ops[rhs_idx];
                        let fwd_reg = ix_displacement(rhs_op)
                            .and_then(|d| {
                                if cache.a_ix_disp == Some(d) {
                                    Some(crate::lir::Reg8::A)
                                } else {
                                    cache.find_r8_for_ix_byte(d)
                                }
                            })
                            .or_else(|| {
                                iy_displacement(rhs_op).and_then(|d| {
                                    if cache.a_iy_disp == Some(d) {
                                        Some(crate::lir::Reg8::A)
                                    } else {
                                        cache.find_r8_for_iy_byte(d)
                                    }
                                })
                            });
                        if let Some(reg) = fwd_reg {
                            let args = if has_a_dst {
                                vec![b::Arg::R8(crate::lir::Reg8::A), b::Arg::R8(reg)]
                            } else {
                                vec![b::Arg::R8(reg)]
                            };
                            emitted_alu_override = Some(LirLine::from(b::build(opcode, args)));
                            changed = true;
                        }
                    }
                    if ops.first().is_some_and(|o| o.eq_ignore_ascii_case("hl")) {
                        cache.a_zero_flags = false;
                        cache.hl_addrs.clear();
                        cache.hl_ix_disp = None;
                        cache.invalidate_r8("hl");
                        if mnemonic == "add"
                            && ops.get(1).is_some_and(|o| o.eq_ignore_ascii_case("de"))
                            && let (Some((b, o)), Some(k)) = (cache.hl_base_off, cache.de_imm)
                        {
                            cache.hl_base_off = Some((b, o.wrapping_add(k as i16)));
                        } else {
                            cache.hl_base_off = None;
                        }
                    } else if ops.first().is_some_and(|o| o.eq_ignore_ascii_case("ix")) {
                        cache.a_zero_flags = false;
                        cache.clear_ix_caches();
                    } else if ops.first().is_some_and(|o| o.eq_ignore_ascii_case("iy")) {
                        cache.a_zero_flags = false;
                        cache.clear_iy_caches();
                    } else {
                        let is_or_a =
                            mnemonic == "or" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("a");
                        let is_xor_a =
                            mnemonic == "xor" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("a");
                        if is_xor_a {
                            if cache.a_imm == Some(0)
                                && (cache.a_zero_flags || flags_dead_after(&kinds, i + 1))
                            {
                                // Redundant `xor a` when A is already 0 and flags already match or are dead (#67-5).
                                changed = true;
                                i += 1;
                                continue;
                            }
                            cache.a_addrs.clear();
                            cache.a_ix_disp = None;
                            cache.a_iy_disp = None;
                            cache.a_eq_reg = None;
                            cache.a_imm = Some(0);
                            cache.a_zero_flags = true;
                        } else if !is_or_a {
                            cache.a_addrs.clear();
                            cache.a_ix_disp = None;
                            cache.a_iy_disp = None;
                            cache.a_eq_reg = None;
                            cache.a_imm = None;
                            cache.a_zero_flags = false;
                        } else {
                            cache.a_zero_flags = false;
                        }
                    }
                    out.push(emitted_alu_override.unwrap_or_else(|| lines[i].clone()));
                    i += 1;
                    continue;
                }

                // Branches: propagate current cache to target `_bb<digits>` label!
                if matches!(mnemonic.as_str(), "jp" | "jr") {
                    if let Some(target) = ops.last() {
                        record_edge(target, &cache, &mut incoming);
                    }
                    if ops.len() == 1 {
                        // Unconditional jump: next line is unreachable until next label
                        cache.clear();
                        reachable = false;
                    }
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }
                if matches!(mnemonic.as_str(), "ret" | "reti" | "halt") && ops.is_empty() {
                    cache.clear();
                    reachable = false;
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }

                // `push` modifies SP/stack only, preserving all register & RAM caches.
                if mnemonic == "push" {
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }
                // `inc`/`dec` and single-register bit/shift ops invalidate only the target register.
                let reg_target = match mnemonic.as_str() {
                    "inc" | "dec" | "sla" | "sra" | "srl" | "rl" | "rr" | "rlc" | "rrc"
                        if ops.len() == 1 && !ops[0].contains('(') =>
                    {
                        Some(ops[0].to_ascii_lowercase())
                    }
                    "set" | "res" if ops.len() == 2 && !ops[1].contains('(') => {
                        Some(ops[1].to_ascii_lowercase())
                    }
                    _ => None,
                };
                if let Some(r) = reg_target {
                    cache.invalidate_r8(&r);
                    if matches!(r.as_str(), "a" | "b" | "c" | "d" | "e" | "h" | "l" | "af") {
                        cache.a_zero_flags = false;
                    }
                    match r.as_str() {
                        "hl" | "h" | "l" => {
                            cache.hl_addrs.clear();
                            cache.hl_ix_disp = None;
                            if mnemonic == "inc" && r == "hl" {
                                cache.hl_base_off =
                                    cache.hl_base_off.map(|(b, o)| (b, o.wrapping_add(1)));
                            } else if mnemonic == "dec" && r == "hl" {
                                cache.hl_base_off =
                                    cache.hl_base_off.map(|(b, o)| (b, o.wrapping_sub(1)));
                            } else {
                                cache.hl_base_off = None;
                            }
                        }
                        "de" | "d" | "e" => {
                            cache.de_addrs.clear();
                            cache.de_ix_disp = None;
                            cache.de_imm = None;
                        }
                        "a" | "af" => {
                            cache.a_addrs.clear();
                            cache.a_ix_disp = None;
                            cache.a_iy_disp = None;
                            cache.a_eq_reg = None;
                            cache.a_imm = None;
                        }
                        "iy" => {
                            cache.clear_iy_caches();
                        }
                        "b" => {
                            cache.bc_ix_disp = None;
                            if cache.a_eq_reg == Some('b') {
                                cache.a_eq_reg = None;
                            }
                        }
                        "c" => {
                            cache.bc_ix_disp = None;
                            if cache.a_eq_reg == Some('c') {
                                cache.a_eq_reg = None;
                            }
                        }
                        "bc" => {
                            cache.bc_ix_disp = None;
                            cache.a_eq_reg = None;
                        }
                        "ix" => {
                            cache.clear_ix_caches();
                        }
                        _ => {}
                    }
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }

                // `di` and `push` preserve all cached registers and private RAM (#682).
                if matches!(mnemonic.as_str(), "di" | "push") {
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }
                // `out` and `ei` preserve CPU registers and private RAM, invalidating
                // only non-private and IX/IY memory caches (#682).
                if matches!(mnemonic.as_str(), "out" | "ei") {
                    cache.invalidate_non_private_mem(cur_private.map(Vec::as_slice), uchiguri_base);
                    cache.clear_ix_caches();
                    if !cur_iy_is_rom {
                        cache.clear_iy_caches();
                    }
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }
                // `pop af` modifies only A and flags (#682).
                if mnemonic == "pop" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("af") {
                    cache.a_addrs.clear();
                    cache.a_ix_disp = None;
                    cache.a_iy_disp = None;
                    cache.a_eq_reg = None;
                    cache.a_imm = None;
                    cache.a_zero_flags = false;
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }

                // Anything else (calls, ldir, pop, indirect inc/dec): conservatively clear
                cache.clear();
                out.push(lines[i].clone());
                i += 1;
            }
        }
    }
    (out, changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue551_forwards_ix_store_through_bc_across_de_clobber_and_bb_edge() {
        let asm = "\
__aun_ram = 0xC000
nudge:
    ld l, (ix + 5)
    ld h, (ix + 6)
    ld de, (__aun_ram + 10)
    add hl, de
    ld (ix + 5), l
    ld (ix + 6), h
    ld l, (ix + 7)
    ld h, (ix + 8)
    ld de, (__aun_ram + 12)
    add hl, de
    ld (ix + 7), l
    ld (ix + 8), h
    ld l, (ix + 5)
    ld h, (ix + 6)
    ld de, 0xFF16
    or a
    sbc hl, de
    jp nc, nudge_bb42
    ret
nudge_bb42:
    ld hl, 0x00EA
    ld e, (ix + 5)
    ld d, (ix + 6)
    or a
    sbc hl, de
    ret";
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(ToString::to_string).collect::<Vec<_>>());
        let priv_ranges = HashMap::from([("nudge".to_string(), vec![(0xC000u16, 0xC020u16)])]);
        let (out, changed) = eliminate_redundant_reg_reloads_with_bc(
            &lines,
            &priv_ranges,
            &HashMap::new(),
            &HashSet::new(),
            None,
        );
        assert!(changed);
        let text = out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            text.contains("ld b, h\n    ld c, l")
                && text.contains("ld h, b\n    ld l, c")
                && text.contains("ld d, b\n    ld e, c"),
            "expected BC store-to-load forwarding:\n{text}"
        );
        assert_eq!(text.matches("ld l, (ix + 5)").count(), 1, "{text}");
        assert!(!text.contains("ld e, (ix + 5)"), "{text}");

        let (out_no_bc, _) = eliminate_redundant_reg_reloads_with_bc(
            &lines,
            &priv_ranges,
            &HashMap::new(),
            &HashSet::from(["nudge".to_string()]),
            None,
        );
        let text_no_bc = out_no_bc
            .iter()
            .map(|l| &**l)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!text_no_bc.contains("ld b, h"), "{text_no_bc}");
    }
}
