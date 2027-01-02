//! Reuses values that a register or frame slot already holds after allocation.
//!
//! Spilled and rematerialized values are reloaded in front of every use, although the register
//! often still holds them, also across branches and joins. This numbers the contents of each
//! physical register byte and each private frame slot byte over the whole function, then drops
//! loads, constants, copies and stores that would not change anything.

use super::*;
use crate::vmir::offset_sym;
use crate::vmir::opt::sym_ranges_may_overlap;

/// Passes over the blocks before giving up on a fixed point.
const MAX_ROUNDS: usize = 12;
/// Tracked frame slot bytes, which bounds the state kept per block.
const MAX_SLOT_BYTES: usize = 64;
/// Tracked bytes of global memory, within blocks that execute right after each other.
const MAX_MEM_BYTES: usize = 32;

/// Register bytes: the fourteen 8-bit registers, then both halves of `IX` and `IY`.
const REG_BYTES: usize = 18;

type ValueId = u32;

#[derive(Clone, PartialEq, Eq, Hash)]
enum Value {
    Const(u8),
    SymLo(SymExpr),
    SymHi(SymExpr),
    SlotLo(FrameSlotId, i16),
    SlotHi(FrameSlotId, i16),
    /// Contents of a location on entry.
    Entry(usize),
    /// Written by an instruction.
    Def(usize, usize, usize),
    /// Left over when `Def` of the same place runs again.
    Stale(usize, usize, usize),
    /// Merged at the start of a block.
    Phi(usize, usize),
}

#[derive(Default)]
struct Numbering {
    ids: HashMap<Value, ValueId>,
    values: Vec<Value>,
}

impl Numbering {
    fn id(&mut self, v: Value) -> ValueId {
        if let Some(&id) = self.ids.get(&v) {
            return id;
        }
        let id = self.values.len() as ValueId;
        self.values.push(v.clone());
        self.ids.insert(v, id);
        id
    }
}

/// Index of `r` in [`PhysReg8`] order.
fn reg_byte(r: PhysReg8) -> usize {
    r as usize
}

/// Low and high byte locations of a register.
fn loc_bytes(loc: PhysLoc) -> Option<(usize, Option<usize>)> {
    match loc {
        PhysLoc::Reg8(r) => Some((reg_byte(r), None)),
        PhysLoc::Reg16(PhysReg16::IX) => Some((14, Some(15))),
        PhysLoc::Reg16(PhysReg16::IY) => Some((16, Some(17))),
        PhysLoc::Reg16(r) => r.halves().map(|(h, l)| (reg_byte(l), Some(reg_byte(h)))),
        _ => None,
    }
}

struct Reuse<'a> {
    func: &'a VmirFunction,
    /// First state index of each tracked slot.
    slots: Vec<Option<usize>>,
    /// Addresses of the tracked global bytes, whose states follow those of the slots.
    mem: Vec<SymExpr>,
    first_mem: usize,
    numbers: Numbering,
    places: usize,
}

type State = Vec<ValueId>;

impl Reuse<'_> {
    fn bytes(&self, v: VReg) -> Option<(usize, Option<usize>)> {
        loc_bytes(*self.func.allocated.get(&v)?)
    }

    fn slot_byte(&self, slot: FrameSlotId, offset: i16) -> Option<usize> {
        let first = self.slots.get(slot.0 as usize).copied().flatten()?;
        let size = i32::from(self.func.frame_slots[slot.0 as usize].size);
        (0..size)
            .contains(&i32::from(offset))
            .then(|| first + offset as usize)
    }

    fn mem_byte(&self, addr: &SymExpr, offset: i16) -> Option<usize> {
        let addr = offset_sym(addr, offset);
        let k = self.mem.iter().position(|a| *a == addr)?;
        Some(self.first_mem + k)
    }

    /// Records a store of `width` bytes from `src` to `addr`.
    fn store_mem(&mut self, at: &mut State, site: (usize, usize), addr: &SymExpr, src: VReg) {
        let from = self.bytes(src);
        let bytes = [from.map(|f| f.0), from.and_then(|f| f.1)];
        let width = if bytes[1].is_some() { 2 } else { 1 };
        for k in 0..self.mem.len() {
            if sym_ranges_may_overlap(addr, width, &self.mem[k], 1) {
                self.define(at, site.0, site.1, self.first_mem + k);
            }
        }
        for (k, from) in bytes.into_iter().enumerate() {
            if let (Some(p), Some(f)) = (self.mem_byte(addr, k as i16), from) {
                at[p] = at[f];
            }
        }
    }

    fn forget_mem(&mut self, at: &mut State, bi: usize, ii: usize) {
        for k in 0..self.mem.len() {
            self.define(at, bi, ii, self.first_mem + k);
        }
    }

    /// Values that `inst` writes to the low and high byte of its destination, when they are
    /// known without executing it.
    fn source(&mut self, inst: &VmirInst, at: &State) -> Option<(VReg, ValueId, Option<ValueId>)> {
        let pair = |(l, h): (usize, Option<usize>)| (at[l], h.map(|h| at[h]));
        Some(match inst {
            VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src } => {
                let (l, h) = pair(self.bytes(*src)?);
                (*dst, l, h)
            }
            VmirInst::Const8 { dst, val } => (*dst, self.numbers.id(Value::Const(*val)), None),
            VmirInst::ConstHi8 { dst, addr } => {
                (*dst, self.numbers.id(Value::SymHi(addr.clone())), None)
            }
            VmirInst::Const16 { dst, val } => {
                let (l, h) = match val {
                    SymExpr::Addr(k) => (Value::Const(*k as u8), Value::Const((*k >> 8) as u8)),
                    _ => (Value::SymLo(val.clone()), Value::SymHi(val.clone())),
                };
                (*dst, self.numbers.id(l), Some(self.numbers.id(h)))
            }
            VmirInst::FrameAddr { dst, slot, offset } => {
                let l = self.numbers.id(Value::SlotLo(*slot, *offset));
                (
                    *dst,
                    l,
                    Some(self.numbers.id(Value::SlotHi(*slot, *offset))),
                )
            }
            VmirInst::LoadFrame8 { dst, slot, offset } => {
                (*dst, at[self.slot_byte(*slot, *offset)?], None)
            }
            VmirInst::LoadFrame16 { dst, slot, offset } => {
                let l = at[self.slot_byte(*slot, *offset)?];
                (*dst, l, Some(at[self.slot_byte(*slot, *offset + 1)?]))
            }
            VmirInst::LoadMem8 { dst, addr } => (*dst, at[self.mem_byte(addr, 0)?], None),
            VmirInst::LoadMem16 { dst, addr } => {
                let l = at[self.mem_byte(addr, 0)?];
                (*dst, l, Some(at[self.mem_byte(addr, 1)?]))
            }
            VmirInst::PairJoin { dst, hi, lo } => {
                let (l, h) = (self.bytes(*lo)?.0, self.bytes(*hi)?.0);
                (*dst, at[l], Some(at[h]))
            }
            _ => return None,
        })
    }

    /// Gives place `p` a value that no other place holds.
    fn define(&mut self, at: &mut State, bi: usize, ii: usize, p: usize) {
        let id = self.numbers.id(Value::Def(bi, ii, p));
        for (q, v) in at.iter_mut().enumerate() {
            if *v == id && q != p {
                *v = self.numbers.id(Value::Stale(bi, ii, q));
            }
        }
        at[p] = id;
    }

    fn step(&mut self, at: &mut State, bi: usize, ii: usize, inst: &VmirInst) {
        if let Some((dst, l, h)) = self.source(inst, at)
            && let Some((dl, dh)) = self.bytes(dst)
            && dh.is_some() == h.is_some()
        {
            at[dl] = l;
            if let (Some(dh), Some(h)) = (dh, h) {
                at[dh] = h;
            }
            return;
        }
        match *inst {
            VmirInst::PairSplit { hi, lo, src } => {
                if let (Some((dh, None)), Some((dl, None)), Some((l, Some(h)))) =
                    (self.bytes(hi), self.bytes(lo), self.bytes(src))
                {
                    let (l, h) = (at[l], at[h]);
                    at[dh] = h;
                    at[dl] = l;
                    return;
                }
            }
            VmirInst::StoreFrame8 { slot, offset, src } => {
                if let Some(p) = self.slot_byte(slot, offset) {
                    match self.bytes(src) {
                        Some((l, None)) => at[p] = at[l],
                        _ => self.define(at, bi, ii, p),
                    }
                }
                return;
            }
            VmirInst::StoreFrame16 { slot, offset, src } => {
                let from = self.bytes(src);
                for (k, from) in [from.map(|f| f.0), from.and_then(|f| f.1)]
                    .into_iter()
                    .enumerate()
                {
                    if let Some(p) = self.slot_byte(slot, offset + k as i16) {
                        match from {
                            Some(f) => at[p] = at[f],
                            None => self.define(at, bi, ii, p),
                        }
                    }
                }
                return;
            }
            _ => {}
        }
        match inst {
            VmirInst::StoreMem8 { addr, src } | VmirInst::StoreMem16 { addr, src } => {
                self.store_mem(at, (bi, ii), addr, *src);
                return;
            }
            VmirInst::StoreInd8 { .. }
            | VmirInst::StoreInd16 { .. }
            | VmirInst::RmwInd { .. }
            | VmirInst::Call { .. }
            | VmirInst::CallInd { .. }
            | VmirInst::InlineAsm { .. }
            | VmirInst::Ldi
            | VmirInst::Ldir
            | VmirInst::PortIn { .. }
            | VmirInst::PortOut { .. }
            | VmirInst::PortOutReg { .. }
            | VmirInst::Di
            | VmirInst::Ei
            | VmirInst::VolatileBegin
            | VmirInst::VolatileEnd => self.forget_mem(at, bi, ii),
            _ => {}
        }
        let mut killed = inst.extra_clobbers();
        inst.for_each_def(|v| {
            killed = killed.union(match self.func.allocated.get(&v) {
                Some(l) => l.mask(),
                None => RegMask(u32::MAX as _),
            });
        });
        // `pop` also reloads the other half of the pair.
        if let VmirInst::RestoreByte(v) = inst {
            for r in PhysReg16::ALL_MAIN_GPR
                .into_iter()
                .chain(PhysReg16::ALL_ALT_GPR)
            {
                if killed.intersects(r.mask()) && self.func.allocated.contains_key(v) {
                    killed = killed.union(r.mask());
                }
            }
        }
        self.kill(at, bi, ii, killed);
    }

    fn kill(&mut self, at: &mut State, bi: usize, ii: usize, killed: RegMask) {
        if killed == RegMask::NONE {
            return;
        }
        for p in 0..REG_BYTES {
            if killed.intersects(byte_mask(p)) {
                self.define(at, bi, ii, p);
            }
        }
    }

    /// State after the terminator of `bi`.
    fn finish(&mut self, at: &mut State, bi: usize) {
        let mut killed = RegMask::NONE;
        self.func.blocks[bi].term.for_each_def(|v| {
            if let Some(l) = self.func.allocated.get(&v) {
                killed = killed.union(l.mask());
            }
        });
        self.kill(at, bi, self.func.blocks[bi].insts.len(), killed);
    }

    /// State at the start of `bi`, where paths not visited yet are assumed to agree.
    fn merge(&mut self, bi: usize, preds: &[&State]) -> State {
        let mut names: HashMap<Vec<ValueId>, ValueId> = HashMap::new();
        (0..self.places)
            .map(|p| {
                // An interrupt may change memory while a loop waits for it.
                if p >= self.first_mem && preds.len() > 1 {
                    return self.numbers.id(Value::Phi(bi, p));
                }
                let incoming: Vec<ValueId> = preds.iter().map(|s| s[p]).collect();
                let v = incoming[0];
                // A value merged here by an earlier visit is not the one merged now.
                let own = matches!(self.numbers.values[v as usize], Value::Phi(b, _) if b == bi);
                if !own && incoming.iter().all(|&x| x == v) {
                    return v;
                }
                let numbers = &mut self.numbers;
                *names
                    .entry(incoming)
                    .or_insert_with(|| numbers.id(Value::Phi(bi, p)))
            })
            .collect()
    }
}

fn byte_mask(p: usize) -> RegMask {
    if let Some(r) = PhysReg8::ALL_MAIN
        .into_iter()
        .chain(ALT_BYTES)
        .find(|&r| reg_byte(r) == p)
    {
        r.mask()
    } else if p < 16 {
        PhysReg16::IX.mask()
    } else {
        PhysReg16::IY.mask()
    }
}

const ALT_BYTES: [PhysReg8; 7] = [
    PhysReg8::AAlt,
    PhysReg8::BAlt,
    PhysReg8::CAlt,
    PhysReg8::DAlt,
    PhysReg8::EAlt,
    PhysReg8::HAlt,
    PhysReg8::LAlt,
];

/// Bytes that direct loads read, leaving out those that volatile code accesses.
fn tracked_memory(func: &VmirFunction) -> Vec<SymExpr> {
    let mut out: Vec<SymExpr> = Vec::new();
    let mut volatile_bytes: Vec<SymExpr> = Vec::new();
    for bb in &func.blocks {
        let mut volatile = 0u32;
        for inst in &bb.insts {
            let (addr, width) = match inst {
                VmirInst::VolatileBegin => {
                    volatile += 1;
                    continue;
                }
                VmirInst::VolatileEnd => {
                    volatile = volatile.saturating_sub(1);
                    continue;
                }
                VmirInst::LoadMem8 { addr, .. } => (addr, 1),
                VmirInst::LoadMem16 { addr, .. } => (addr, 2),
                _ => continue,
            };
            for k in 0..width {
                let a = offset_sym(addr, k);
                if volatile > 0 {
                    volatile_bytes.push(a);
                } else if out.len() < MAX_MEM_BYTES && !out.contains(&a) {
                    out.push(a);
                }
            }
        }
    }
    out.retain(|a| !volatile_bytes.contains(a));
    out
}

/// Frame slots that only the loads and stores of this activation touch.
pub(super) fn private_slots(func: &VmirFunction) -> Vec<bool> {
    // `addr_taken` also marks slots that merely have a fixed home, such as parameters in memory.
    // Callers write those, possibly from within a call made here.
    let mut calls = false;
    let mut pinned = vec![false; func.frame_slots.len()];
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        match inst {
            VmirInst::Call { .. } | VmirInst::CallInd { .. } | VmirInst::InlineAsm { .. } => {
                calls = true;
            }
            VmirInst::FrameAddr { slot, .. } => pinned[slot.0 as usize] = true,
            _ => {}
        }
    }
    func.frame_slots
        .iter()
        .zip(pinned)
        .map(|(s, pinned)| !s.addr_taken || !calls && !pinned)
        .collect()
}

/// Drops reloads, constants, copies and stores whose destination already has the value, and
/// turns reloads into copies when another register has it.
pub(crate) fn reuse_held_values(func: &mut VmirFunction, vcfg: &VmirCfg) {
    let mut places = REG_BYTES;
    let slots = func
        .frame_slots
        .iter()
        .zip(private_slots(func))
        .map(|(s, private)| {
            let fits = private && places + s.size as usize <= REG_BYTES + MAX_SLOT_BYTES;
            fits.then(|| {
                let first = places;
                places += s.size as usize;
                first
            })
        })
        .collect();
    let mem = tracked_memory(func);
    let first_mem = places;
    places += mem.len();
    let mut reuse = Reuse {
        func,
        slots,
        mem,
        first_mem,
        numbers: Numbering::default(),
        places,
    };
    let nb = func.blocks.len();
    let mut entry: Vec<Option<State>> = vec![None; nb];
    let mut exit: Vec<Option<State>> = vec![None; nb];
    let start: State = (0..places)
        .map(|p| reuse.numbers.id(Value::Entry(p)))
        .collect();
    let mut stable = false;
    for _ in 0..MAX_ROUNDS {
        stable = true;
        for &bi in &vcfg.rpo {
            let mut preds: Vec<&State> = vcfg.preds[bi]
                .iter()
                .filter_map(|&p| exit[p].as_ref())
                .collect();
            if bi == 0 {
                preds.insert(0, &start);
            }
            if preds.is_empty() {
                return;
            }
            let at = reuse.merge(bi, &preds);
            if entry[bi].as_ref() == Some(&at) {
                continue;
            }
            stable = false;
            let mut out = at.clone();
            entry[bi] = Some(at);
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                reuse.step(&mut out, bi, ii, inst);
            }
            reuse.finish(&mut out, bi);
            exit[bi] = Some(out);
        }
        if stable {
            break;
        }
    }
    if !stable {
        return;
    }
    let mut edits: Vec<(usize, usize, Edit)> = Vec::new();
    for &bi in &vcfg.rpo {
        let Some(mut at) = entry[bi].take() else {
            continue;
        };
        let mut volatile = 0u32;
        for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
            match inst {
                VmirInst::VolatileBegin => volatile += 1,
                VmirInst::VolatileEnd => volatile = volatile.saturating_sub(1),
                _ => {}
            }
            let pairs = matches!(inst, VmirInst::Const8 { .. })
                && [ii.checked_sub(1), Some(ii + 1)]
                    .into_iter()
                    .flatten()
                    .any(|k| {
                        func.blocks[bi]
                            .insts
                            .get(k)
                            .is_some_and(|i| sets_other_half(func, inst, i))
                    });
            if volatile == 0
                && let Some(e) = reuse.improve(inst, &at)
                // `ld bc,nn` loads both halves for the price of a constant and a copy.
                && !(pairs && matches!(e, Edit::Copy(_)))
            {
                edits.push((bi, ii, e));
            }
            reuse.step(&mut at, bi, ii, inst);
        }
    }
    apply(func, edits);
}

/// `true` when `a` and `b` are constants for the two halves of one pair.
fn sets_other_half(func: &VmirFunction, a: &VmirInst, b: &VmirInst) -> bool {
    let reg = |i: &VmirInst| match i {
        VmirInst::Const8 { dst, .. } => func.allocated.get(dst).copied(),
        _ => None,
    };
    let (Some(a), Some(b)) = (reg(a), reg(b)) else {
        return false;
    };
    PhysReg16::ALL_MAIN_GPR
        .into_iter()
        .filter_map(PhysReg16::halves)
        .any(|(h, l)| {
            let (h, l) = (PhysLoc::Reg8(h), PhysLoc::Reg8(l));
            (a, b) == (h, l) || (a, b) == (l, h)
        })
}

enum Edit {
    Drop,
    /// Copy from a register instead.
    Copy(PhysLoc),
    /// Only this half of the pair differs.
    Half(PhysReg8, u8),
    /// This register holds the operand.
    Operand(PhysReg8),
}

impl Reuse<'_> {
    /// A main register that holds the constant `k`.
    fn holder_of(&mut self, k: u8, at: &State) -> Option<PhysReg8> {
        let id = self.numbers.id(Value::Const(k));
        std::iter::once(PhysReg8::A)
            .chain(PhysReg8::ALL_MAIN_GPR)
            .find(|&r| at[reg_byte(r)] == id)
    }

    fn improve(&mut self, inst: &VmirInst, at: &State) -> Option<Edit> {
        match *inst {
            VmirInst::StoreFrame8 { slot, offset, src } => {
                let held = at[self.slot_byte(slot, offset)?];
                return (held == at[self.bytes(src)?.0]).then_some(Edit::Drop);
            }
            VmirInst::StoreFrame16 { slot, offset, src } => {
                let (l, h) = self.bytes(src)?;
                let held = (
                    at[self.slot_byte(slot, offset)?],
                    at[self.slot_byte(slot, offset + 1)?],
                );
                return (held == (at[l], at[h?])).then_some(Edit::Drop);
            }
            VmirInst::StoreInd8 {
                base,
                src: VOp8::Imm(k),
                ..
            } => {
                let base = self.func.allocated.get(&base)?.mask();
                let from_a_only =
                    base.intersects(RegMask::BC.union(RegMask::DE).union(RegMask::SHADOW_GPR));
                return self
                    .holder_of(k, at)
                    .filter(|&r| !from_a_only || r == PhysReg8::A)
                    .map(Edit::Operand);
            }
            VmirInst::Alu8 {
                rhs: VOp8::Imm(k), ..
            } => {
                return self
                    .holder_of(k, at)
                    .filter(|&r| r != PhysReg8::A)
                    .map(Edit::Operand);
            }
            // `srl a` rather than `ld a,h; srl a` when `A` already equals `H`.
            VmirInst::Shift8 { dst, src, .. }
            | VmirInst::Inc8 { dst, src }
            | VmirInst::Dec8 { dst, src } => {
                let (d, s) = (self.bytes(dst)?.0, self.bytes(src)?.0);
                let PhysLoc::Reg8(r) = *self.func.allocated.get(&dst)? else {
                    return None;
                };
                return (d != s && at[d] == at[s]).then_some(Edit::Operand(r));
            }
            VmirInst::PairSplit { hi, lo, src } => {
                let (l, h) = self.bytes(src)?;
                let same = at[self.bytes(lo)?.0] == at[l] && at[self.bytes(hi)?.0] == at[h?];
                return same.then_some(Edit::Drop);
            }
            _ => {}
        }
        let (dst, l, h) = self.source(inst, at)?;
        let (dl, dh) = self.bytes(dst)?;
        if dh.is_some() != h.is_some() {
            return None;
        }
        let same_hi = match (dh, h) {
            (Some(dh), Some(h)) => at[dh] == h,
            _ => true,
        };
        if at[dl] == l && same_hi {
            return Some(Edit::Drop);
        }
        let loc = *self.func.allocated.get(&dst)?;
        let alt = loc.mask().intersects(RegMask::SHADOW_ALL);
        match (inst, loc) {
            (VmirInst::LoadFrame8 { .. } | VmirInst::LoadMem8 { .. }, PhysLoc::Reg8(_))
            | (VmirInst::Const8 { val: 1.., .. } | VmirInst::ConstHi8 { .. }, PhysLoc::Reg8(_)) => {
                let bank = if alt { ALT_BYTES } else { PhysReg8::ALL_MAIN };
                bank.into_iter()
                    .find(|&r| at[reg_byte(r)] == l)
                    .map(|r| Edit::Copy(PhysLoc::Reg8(r)))
            }
            (VmirInst::LoadFrame16 { .. } | VmirInst::LoadMem16 { .. }, PhysLoc::Reg16(r))
                if r.halves().is_some() =>
            {
                let bank = if alt {
                    PhysReg16::ALL_ALT_GPR
                } else {
                    PhysReg16::ALL_MAIN_GPR
                };
                bank.into_iter()
                    .find(|r| {
                        r.halves().is_some_and(|(rh, rl)| {
                            at[reg_byte(rl)] == l && Some(at[reg_byte(rh)]) == h
                        })
                    })
                    .map(|r| Edit::Copy(PhysLoc::Reg16(r)))
            }
            (VmirInst::Const16 { val, .. }, PhysLoc::Reg16(r)) => {
                let (SymExpr::Addr(k), Some((rh, rl))) = (val, r.halves()) else {
                    return None;
                };
                if same_hi {
                    Some(Edit::Half(rl, *k as u8))
                } else if at[dl] == l {
                    Some(Edit::Half(rh, (*k >> 8) as u8))
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

fn apply(func: &mut VmirFunction, edits: Vec<(usize, usize, Edit)>) {
    let mut drops: Vec<(usize, usize)> = Vec::new();
    for (bi, ii, e) in edits {
        match e {
            Edit::Drop => drops.push((bi, ii)),
            Edit::Copy(loc) => {
                let src = held_vreg(func, loc);
                let inst = &mut func.blocks[bi].insts[ii];
                let mut dst = None;
                inst.for_each_def(|d| dst = Some(d));
                let Some(dst) = dst else { continue };
                *inst = match loc {
                    PhysLoc::Reg8(_) => VmirInst::Mov8 { dst, src },
                    _ => VmirInst::Mov16 { dst, src },
                };
            }
            Edit::Operand(r) => {
                let v = held_vreg(func, PhysLoc::Reg8(r));
                match &mut func.blocks[bi].insts[ii] {
                    VmirInst::StoreInd8 { src: rhs, .. } | VmirInst::Alu8 { rhs, .. } => {
                        *rhs = VOp8::VReg(v);
                    }
                    VmirInst::Shift8 { src, .. }
                    | VmirInst::Inc8 { src, .. }
                    | VmirInst::Dec8 { src, .. } => *src = v,
                    _ => {}
                }
            }
            Edit::Half(r, val) => {
                let dst = held_vreg(func, PhysLoc::Reg8(r));
                func.blocks[bi].insts[ii] = VmirInst::Const8 { dst, val };
            }
        }
    }
    for (bi, ii) in drops.into_iter().rev() {
        func.blocks[bi].insts.remove(ii);
    }
}

/// A name for whatever `loc` holds.
pub(super) fn held_vreg(func: &mut VmirFunction, loc: PhysLoc) -> VReg {
    let class = match loc {
        PhysLoc::Reg8(r) => RegClass::Fixed8(r),
        PhysLoc::Reg16(r) => RegClass::Fixed16(r),
        _ => unreachable!("values are held in registers"),
    };
    let v = func.new_unspillable_vreg(class);
    func.allocated.insert(v, loc);
    v
}
