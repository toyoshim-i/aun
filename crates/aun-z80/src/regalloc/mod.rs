//! Z80 register-first local allocator (`B`, `C`, `BC`) and interprocedural
//! register clobber analysis (IPRA).

mod clobbers;
pub use clobbers::compute_fn_clobbers;

use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Bitmask of Z80 registers tracked for local allocation and IPRA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RegMask(pub u8);

impl RegMask {
    pub const NONE: Self = Self(0);
    pub const B: Self = Self(1 << 0);
    pub const C: Self = Self(1 << 1);
    pub const BC: Self = Self(Self::B.0 | Self::C.0);
    pub const IX: Self = Self(1 << 2);
    pub const D: Self = Self(1 << 3);
    pub const E: Self = Self(1 << 4);
    pub const DE: Self = Self(Self::D.0 | Self::E.0);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Hardware register location assigned to a promotable local slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegLoc {
    C,
    B,
    BC,
    E,
    D,
    DE,
}

impl RegLoc {
    pub const fn mask(self) -> RegMask {
        match self {
            RegLoc::C => RegMask::C,
            RegLoc::B => RegMask::B,
            RegLoc::BC => RegMask::BC,
            RegLoc::E => RegMask::E,
            RegLoc::D => RegMask::D,
            RegLoc::DE => RegMask::DE,
        }
    }

    pub const fn byte_size(self) -> u16 {
        match self {
            RegLoc::C | RegLoc::B | RegLoc::E | RegLoc::D => 1,
            RegLoc::BC | RegLoc::DE => 2,
        }
    }

    pub const fn reg8_name(self) -> &'static str {
        match self {
            RegLoc::B => "b",
            RegLoc::C | RegLoc::BC => "c",
            RegLoc::D => "d",
            RegLoc::E | RegLoc::DE => "e",
        }
    }
}

/// Per-function register allocation assignments and per-call live masks.
#[derive(Debug, Clone, Default)]
pub struct FnRegAlloc {
    pub slot_regs: HashMap<SlotId, RegLoc>,
    pub call_live_masks: HashMap<(usize, usize), RegMask>,
}

impl FnRegAlloc {
    pub fn slot_reg(&self, slot: SlotId) -> Option<RegLoc> {
        self.slot_regs.get(&slot).copied()
    }

    pub fn uses_c(&self) -> bool {
        self.slot_regs
            .values()
            .any(|r| r.mask().intersects(RegMask::C))
    }

    pub fn uses_b(&self) -> bool {
        self.slot_regs
            .values()
            .any(|r| r.mask().intersects(RegMask::B))
    }

    pub fn uses_bc(&self) -> bool {
        self.slot_regs
            .values()
            .any(|r| r.mask().intersects(RegMask::BC))
    }

    pub fn uses_de(&self) -> bool {
        self.slot_regs
            .values()
            .any(|r| r.mask().intersects(RegMask::DE))
    }

    pub fn used_mask(&self) -> RegMask {
        self.slot_regs
            .values()
            .fold(RegMask::NONE, |acc, r| acc.union(r.mask()))
    }

    pub fn call_live_mask(&self, bb_idx: usize, inst_idx: usize) -> RegMask {
        self.call_live_masks
            .get(&(bb_idx, inst_idx))
            .copied()
            .unwrap_or(RegMask::NONE)
    }
}

pub(crate) fn parse_reg_mask(reg: &str) -> RegMask {
    match reg.to_ascii_lowercase().as_str() {
        "b" => RegMask::B,
        "c" => RegMask::C,
        "bc" => RegMask::BC,
        "d" => RegMask::D,
        "e" => RegMask::E,
        "de" => RegMask::DE,
        "ix" => RegMask::IX,
        "all" => RegMask(RegMask::BC.0 | RegMask::DE.0 | RegMask::IX.0),
        _ => RegMask::NONE,
    }
}

/// Returns the mask of tracked registers read as args, clobbered, or returned by `ef`.
pub fn extern_clobber_mask(ef: &IrExternFn) -> RegMask {
    let mut mask = RegMask::NONE;
    for (_, _, r) in &ef.params {
        mask = mask.union(parse_reg_mask(r));
    }
    match &ef.clobbers {
        Some(cs) => {
            for r in cs {
                mask = mask.union(parse_reg_mask(r));
            }
        }
        None => {
            // Omitted `clobbers(...)` on Z80 defaults to caller-saved `AF, BC, DE, HL`.
            mask = mask.union(RegMask::BC).union(RegMask::DE);
        }
    }
    if let Some((_, r)) = &ef.ret {
        mask = mask.union(parse_reg_mask(r));
    }
    mask
}

/// Returns `true` if `func` contains an `ExternCall` or `CallIndirect` that writes or clobbers
/// `IX` (`in IX`, `-> ... in IX`, or `clobbers(..., IX)`) (#641).
pub fn fn_modifies_ix_via_ext_or_indirect(program: &IrProgram, func: &IrFunction) -> bool {
    func.blocks.iter().any(|bb| {
        bb.insts.iter().any(|inst| match inst {
            IrInst::ExternCall { extern_fn, .. } => {
                extern_clobber_mask(&program.externs[*extern_fn as usize]).intersects(RegMask::IX)
            }
            IrInst::CallIndirect {
                sig: Some(sig_id), ..
            } => {
                fn_ptr_clobber_mask(&program.fn_ptr_sigs[*sig_id as usize]).intersects(RegMask::IX)
            }
            _ => false,
        })
    })
}

/// Returns the mask of tracked registers read as args, clobbered, or returned by a typed `FnPtr` signature.
pub fn fn_ptr_clobber_mask(sig: &aun_ir::IrFnPtrSig) -> RegMask {
    let mut mask = RegMask::NONE;
    for (_, r) in &sig.params {
        mask = mask.union(parse_reg_mask(r));
    }
    match &sig.clobbers {
        Some(cs) => {
            for r in cs {
                mask = mask.union(parse_reg_mask(r));
            }
        }
        None => {
            mask = mask.union(RegMask::BC).union(RegMask::DE);
        }
    }
    if let Some((_, r)) = &sig.ret {
        mask = mask.union(parse_reg_mask(r));
    }
    mask
}

/// Conservative whitelist of instructions guaranteed not to clobber `D`/`E`/`DE`.
/// Any instruction not proven `DE`-clean returns `RegMask::DE`.
/// Excludes `Call`/`CallIndirect`/`ExternCall` (handled via `fn_clobbers`/`extern_clobber_mask`).
fn inst_de_clobber_mask(
    program: &IrProgram,
    inst: &IrInst,
    const_ints: &HashMap<ValueId, i64>,
) -> RegMask {
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::AddrFn { .. }
        | IrInst::PortIn { .. }
        | IrInst::PortOut { .. }
        | IrInst::DelayCycles { .. }
        | IrInst::Call { .. }
        | IrInst::CallIndirect { .. }
        | IrInst::ExternCall { .. } => RegMask::NONE,
        IrInst::LoadLocal { ty, .. } | IrInst::StoreLocal { ty, .. } => {
            if program.type_size(ty) <= 2 {
                RegMask::NONE
            } else {
                RegMask::DE
            }
        }
        IrInst::LoadPtr { ty, .. } | IrInst::StorePtr { ty, .. } => {
            if program.type_size(ty) == 1 {
                RegMask::NONE
            } else {
                RegMask::DE
            }
        }
        IrInst::UnOp { op, ty, .. } => {
            if program.type_size(ty) == 1 && matches!(op, IrUnOp::Neg | IrUnOp::Not) {
                RegMask::NONE
            } else {
                RegMask::DE
            }
        }
        IrInst::BitCount { .. } => RegMask::NONE,
        IrInst::Cast { from_ty, to_ty, .. } => {
            let fixed_shift: i8 = match (from_ty, to_ty) {
                (IrType::Int(_), IrType::Fixed { frac_bits, .. }) => *frac_bits as i8,
                (IrType::Fixed { frac_bits, .. }, IrType::Int(_)) => -(*frac_bits as i8),
                (IrType::Fixed { frac_bits: f1, .. }, IrType::Fixed { frac_bits: f2, .. }) => {
                    (*f2 as i8) - (*f1 as i8)
                }
                _ => 0,
            };
            if fixed_shift == 0 && program.type_size(from_ty) <= 2 && program.type_size(to_ty) <= 2
            {
                RegMask::NONE
            } else {
                RegMask::DE
            }
        }
        IrInst::BinOp {
            op,
            ty,
            lhs,
            rhs,
            mode,
            ..
        } => {
            let sz = program.type_size(ty);
            if sz == 2 {
                // 16-bit zero-compare (`or h/l`) and small-const add/sub (`inc/dec hl`) never touch `DE`.
                if matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    && (const_ints.get(rhs) == Some(&0) || const_ints.get(lhs) == Some(&0))
                {
                    return RegMask::NONE;
                }
                if *mode != ArithMode::Saturating
                    && matches!(op, IrBinOp::Add | IrBinOp::Sub)
                    && const_ints.get(rhs).is_some_and(|&c| (0..=3).contains(&c))
                {
                    return RegMask::NONE;
                }
                if *mode != ArithMode::Saturating
                    && *op == IrBinOp::Add
                    && const_ints.get(lhs).is_some_and(|&c| (0..=3).contains(&c))
                {
                    return RegMask::NONE;
                }
                return RegMask::DE;
            }
            if sz != 1 {
                return RegMask::DE;
            }
            let signed = crate::analysis::is_signed_ty(ty);
            let is_fixed = matches!(ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0);
            match op {
                IrBinOp::Add | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                    if (*mode != ArithMode::Saturating
                        || (*mode == ArithMode::Saturating && *op == IrBinOp::Add))
                        && (const_ints.contains_key(rhs) || const_ints.contains_key(lhs))
                    {
                        RegMask::NONE
                    } else {
                        // 8-bit non-constant ALU fallback uses `D` as scratch; `E` is preserved.
                        RegMask::D
                    }
                }
                IrBinOp::Sub => {
                    if const_ints.contains_key(rhs)
                        || (*mode != ArithMode::Saturating
                            && const_ints.get(lhs).is_some_and(|&c| (c & 0xFF) == 0))
                    {
                        RegMask::NONE
                    } else {
                        RegMask::D
                    }
                }
                IrBinOp::Mul | IrBinOp::MulFixedTrunc => {
                    if *mode != ArithMode::Saturating
                        && !is_fixed
                        && (const_ints.contains_key(rhs) || const_ints.contains_key(lhs))
                    {
                        RegMask::D
                    } else {
                        RegMask::DE
                    }
                }
                IrBinOp::Shl | IrBinOp::Shr => {
                    if const_ints.contains_key(rhs) {
                        RegMask::NONE
                    } else {
                        RegMask::DE
                    }
                }
                IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Ge => {
                    if const_ints.contains_key(rhs)
                        || (matches!(op, IrBinOp::Eq | IrBinOp::Ne) && const_ints.contains_key(lhs))
                    {
                        RegMask::NONE
                    } else {
                        RegMask::D
                    }
                }
                IrBinOp::Le | IrBinOp::Gt => {
                    if const_ints.contains_key(lhs)
                        || (!signed && const_ints.get(rhs).is_some_and(|&c| (0..255).contains(&c)))
                    {
                        RegMask::NONE
                    } else {
                        RegMask::D
                    }
                }
                _ => RegMask::DE,
            }
        }
        IrInst::FieldAddr { byte_offset, .. } if *byte_offset <= 3 => RegMask::NONE,
        IrInst::InlineAsm(asm) => RegMask(
            inline_asm_clobber_mask(
                &asm.template,
                &asm.inputs,
                &asm.outputs,
                &asm.dst,
                &asm.clobbers,
            )
            .0 & RegMask::DE.0,
        ),
        _ => RegMask::DE,
    }
}

/// Returns `true` when an `IrInst::InlineAsm` template is stack-balanced and non-escaping, so
/// the caller may safely wrap it in `push de`/`push bc` ... `pop bc`/`pop de` around the block
/// (#578). Rejects templates that reference `sp`, return/trap, perform indirect `jp (rr)`, or
/// have unbalanced/branched `push`/`pop`.
pub(crate) fn inline_asm_can_caller_save(template: &str) -> bool {
    // Compiler-synthesized computed-entry `ldi` run (`jp (iy)` into internal `__aun_ldi_run_*`
    // or `__aun_ldi8_*` followed purely by `ldi` / `jp pe`) is stack-balanced and non-escaping
    // (#743, #771, #873, #880).
    if template.contains("__aun_ldi_run_")
        && template.lines().all(|l| {
            let s = l.trim();
            s.is_empty()
                || s == "jp (iy)"
                || s == "ldi"
                || (s.starts_with("__aun_ldi_run_") && s.ends_with(':'))
        })
    {
        return true;
    }
    if template.contains("__aun_ldi8_")
        && template.lines().all(|l| {
            let s = l.trim();
            s.is_empty()
                || s == "ldi"
                || s == "jp (iy)"
                || s == "push de"
                || s == "pop de"
                || s == "ld a, c"
                || s == "neg"
                || s == "and 7"
                || s == "add a, a"
                || s == "ld e, a"
                || s == "ld d, 0"
                || s == "add iy, de"
                || s.starts_with("ld iy, __aun_ldi8_")
                || s.starts_with("jp pe, __aun_ldi8_")
                || (s.starts_with("__aun_ldi8_") && s.ends_with(':'))
        })
    {
        return true;
    }
    let mut push_count: i32 = 0;
    let mut pop_count: i32 = 0;
    let mut has_branch = false;
    let stmts: Vec<&str> = if template.contains('\n') {
        template
            .lines()
            .map(|l| l.split(';').next().unwrap_or("").trim())
            .collect()
    } else {
        template.split(';').map(str::trim).collect()
    };
    for raw_stmt in stmts {
        let stmt = if let Some((_, rest)) = raw_stmt.split_once(':') {
            rest.trim()
        } else {
            raw_stmt
        };
        if stmt.is_empty() {
            continue;
        }
        let lower = stmt.to_ascii_lowercase();
        let mut tokens = lower
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|t| !t.is_empty());
        let Some(mn) = tokens.next() else {
            continue;
        };
        if matches!(mn, "ret" | "reti" | "retn" | "rst") {
            return false;
        }
        if mn == "jp" && lower.contains('(') {
            return false;
        }
        if matches!(mn, "jr" | "jp" | "djnz") {
            has_branch = true;
        }
        if mn == "push" {
            push_count += 1;
        } else if mn == "pop" {
            pop_count += 1;
            if pop_count > push_count {
                return false;
            }
        }
        if tokens.any(|tok| tok == "sp") {
            return false;
        }
    }
    push_count == pop_count && (!has_branch || push_count == 0)
}

/// Returns `true` when every non-empty, non-comment instruction in a Z80 `asm!` template
/// is a known register- and memory-preserving instruction (`nop`, `di`, `ei`, `halt`) (#749).
fn is_z80_clobber_free_template(template: &str) -> bool {
    let mut saw_inst = false;
    for raw in template.lines() {
        let line = raw.split(';').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        saw_inst = true;
        if !matches!(
            line.to_ascii_lowercase().as_str(),
            "nop" | "di" | "ei" | "halt"
        ) {
            return false;
        }
    }
    saw_inst
}

/// Computes the exact Z80 `RegMask` clobbered by an `IrInst::InlineAsm`.
/// - `clobbers == None` (omitted): derives empty clobbers for known register-preserving
///   templates (`nop` / `di` / `ei` / `halt`, #749); otherwise conservative fallback (`BC | DE | IX`).
/// - `clobbers == Some(cs)` (explicit, including `clobbers()`): exact union of
///   `cs`, `inputs`, `outputs`, `dst`, plus `DE` if any pair output may use the indirect `pop de` fallback.
pub(crate) fn inline_asm_clobber_mask(
    template: &str,
    inputs: &[(String, ValueId, IrType)],
    outputs: &[(String, ValueId, IrType)],
    dst: &Option<(String, ValueId, IrType)>,
    clobbers: &Option<Vec<String>>,
) -> RegMask {
    let empty: &[String] = &[];
    let cs: &[String] = match clobbers {
        Some(cs) => cs.as_slice(),
        None if is_z80_clobber_free_template(template) => empty,
        None => return RegMask(RegMask::BC.0 | RegMask::DE.0 | RegMask::IX.0),
    };
    let mut m = RegMask::NONE.0;
    for r in cs
        .iter()
        .map(String::as_str)
        .chain(inputs.iter().map(|(r, _, _)| r.as_str()))
        .chain(outputs.iter().map(|(r, _, _)| r.as_str()))
        .chain(dst.iter().map(|(r, _, _)| r.as_str()))
    {
        match r.to_ascii_lowercase().as_str() {
            "b" => m |= RegMask::B.0,
            "c" => m |= RegMask::C.0,
            "bc" => m |= RegMask::BC.0,
            "d" => m |= RegMask::D.0,
            "e" => m |= RegMask::E.0,
            "de" | "hlde" | "dehl" => m |= RegMask::DE.0,
            "ix" | "ixh" | "ixl" => m |= RegMask::IX.0,
            _ => {}
        }
    }
    // Pair outputs in `state_pool.rs` may fall back to `pop de` for indirect addresses.
    if outputs.iter().any(|(r, _, _)| {
        matches!(
            r.to_ascii_lowercase().as_str(),
            "hl" | "de" | "bc" | "ix" | "iy" | "hlde" | "dehl"
        )
    }) {
        m |= RegMask::DE.0;
    }
    RegMask(m)
}

/// Returns the `RegMask` of fixed scratch/loop registers clobbered internally by emitting `inst`.
/// Excludes interprocedural `Call`/`ExternCall` targets (handled by `fn_clobbers`/`call_sites`).
pub(crate) fn inst_internal_clobber_mask(
    program: &IrProgram,
    inst: &IrInst,
    const_ints: &HashMap<ValueId, i64>,
) -> RegMask {
    let de = inst_de_clobber_mask(program, inst, const_ints);
    let bc = match inst {
        IrInst::InlineAsm(asm) => inline_asm_clobber_mask(
            &asm.template,
            &asm.inputs,
            &asm.outputs,
            &asm.dst,
            &asm.clobbers,
        ),
        IrInst::BcdCompare { .. }
        | IrInst::BcdRight { .. }
        | IrInst::BcdChain { .. }
        | IrInst::BcdFromInt { .. } => RegMask::BC,
        IrInst::BcdChainConst { .. } => RegMask::NONE,
        IrInst::PoolAlloc { .. }
        | IrInst::PoolFree { .. }
        | IrInst::PoolElemAddr { .. }
        | IrInst::StateTransition { .. }
        | IrInst::StateDispatch { .. } => RegMask::BC,
        IrInst::QueuePush { elem_ty, .. } => {
            if !elem_ty.is_scalar() || program.type_size(elem_ty) >= 4 {
                RegMask::BC
            } else {
                RegMask::NONE
            }
        }
        IrInst::QueuePop { elem_size, .. } => {
            if *elem_size >= 3 {
                RegMask::BC
            } else {
                RegMask::NONE
            }
        }
        IrInst::PortIn { port, .. } | IrInst::PortOut { port, .. } => {
            if const_ints.contains_key(port) {
                RegMask::NONE
            } else {
                RegMask::C
            }
        }
        IrInst::MemSet { len, .. } => {
            if *len <= 1 {
                RegMask::NONE
            } else if *len < 12 {
                RegMask::B
            } else {
                RegMask::BC
            }
        }
        IrInst::MemCopy { len, .. } => {
            if *len == 0 {
                RegMask::NONE
            } else {
                RegMask::BC
            }
        }
        IrInst::MemFill {
            count, elem_size, ..
        } => {
            if *count <= 1 || *elem_size == 0 {
                RegMask::NONE
            } else {
                RegMask::BC
            }
        }
        IrInst::FixedInt { .. } => RegMask::B,
        // Saturating `*|` always calls a helper that clobbers `BC`, constant operands included.
        IrInst::BinOp {
            op: IrBinOp::Mul | IrBinOp::MulFixedTrunc,
            mode: ArithMode::Saturating,
            ..
        } => RegMask::BC,
        IrInst::BinOp {
            op: op @ (IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem),
            ty,
            lhs,
            rhs,
            ..
        } => {
            let sz = program.type_size(ty);
            let fixed_frac = match ty {
                IrType::Fixed { frac_bits, .. } => *frac_bits,
                _ => 0,
            };
            if sz == 4 || matches!(*op, IrBinOp::Div | IrBinOp::Rem) {
                RegMask::BC
            } else if matches!(*op, IrBinOp::Mul | IrBinOp::MulFixedTrunc) && fixed_frac > 0 {
                let signed = crate::analysis::is_signed_ty(ty);
                let is_fast_const = |c: i64| -> bool {
                    if c == 0 {
                        return true;
                    }
                    if sz == 1 {
                        if signed {
                            let v = c as i8;
                            v > 0 && (v as u8).is_power_of_two()
                        } else {
                            (c as u8).is_power_of_two()
                        }
                    } else if sz == 2 {
                        if signed {
                            let v = c as i16;
                            v > 0 && (v as u16).is_power_of_two()
                        } else {
                            (c as u16).is_power_of_two()
                        }
                    } else {
                        false
                    }
                };
                let both_const = const_ints.contains_key(lhs) && const_ints.contains_key(rhs);
                let pow2_const = const_ints.get(lhs).is_some_and(|&c| is_fast_const(c))
                    || const_ints.get(rhs).is_some_and(|&c| is_fast_const(c));
                if both_const || pow2_const {
                    RegMask::NONE
                } else {
                    RegMask::BC
                }
            } else if sz == 1
                && matches!(*op, IrBinOp::Mul | IrBinOp::MulFixedTrunc)
                && !const_ints.contains_key(lhs)
                && !const_ints.contains_key(rhs)
            {
                RegMask::B
            } else if sz == 2
                && matches!(*op, IrBinOp::Mul | IrBinOp::MulFixedTrunc)
                && !const_ints.contains_key(lhs)
                && !const_ints.contains_key(rhs)
            {
                RegMask::BC
            } else {
                RegMask::NONE
            }
        }
        IrInst::BinOp {
            op: op @ (IrBinOp::Shl | IrBinOp::Shr),
            ty,
            rhs,
            ..
        } => {
            let sz = program.type_size(ty);
            let unrolled = if let Some(&k_raw) = const_ints.get(rhs) {
                match (sz, *op, k_raw) {
                    (1, IrBinOp::Shl, _) => true,
                    (1, IrBinOp::Shr, k) => {
                        let kc = k.clamp(0, 8);
                        matches!(kc, 0..=3 | 8)
                            || (matches!(kc, 4..=7) && !crate::analysis::is_signed_ty(ty))
                    }
                    (2, IrBinOp::Shl | IrBinOp::Shr, _) => true,
                    (4, IrBinOp::Shl, k) => k <= 3 || (8..=11).contains(&k) || k >= 16,
                    (4, IrBinOp::Shr, k) => k <= 2 || (8..=10).contains(&k) || k >= 16,
                    _ => false,
                }
            } else {
                false
            };
            if unrolled { RegMask::NONE } else { RegMask::B }
        }
        _ => RegMask::NONE,
    };
    bc.union(de)
}

/// Returns `(internal_clobber_mask, can_use_c, can_use_b, can_use_e, can_use_d)` for `func`.
/// Function-wide disables (`can_use_* = false`) apply only where codegen cannot isolate fixed
/// register use cleanly (inline asm, pool/state ops, and extern FFI args/rets using `B`/`C`/`BC`/`D`/`E`/`DE`);
/// intra-block shift/mul/fixed-int/DE clobbers are modeled as point intervals in `allocate_fn_regs`.
fn analyze_internal_reg_constraints(
    program: &IrProgram,
    func: &IrFunction,
) -> (RegMask, bool, bool, bool, bool) {
    let mut clob = RegMask::NONE;
    let can_use_c = true;
    let mut can_use_b = true;
    let can_use_e = true;
    let can_use_d = true;
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();

    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
                continue;
            }
            clob = clob.union(inst_internal_clobber_mask(program, inst, &const_ints));
            match inst {
                IrInst::InlineAsm(_) => {
                    // Clobbers are already tracked precisely via `inst_internal_clobber_mask`
                    // and point-interval interference in `allocate_fn_regs_full` (#269).
                }
                IrInst::CallIndirect { sig, .. } => {
                    if let Some(sig_id) = sig {
                        let fsig = &program.fn_ptr_sigs[*sig_id as usize];
                        let fm = fn_ptr_clobber_mask(fsig);
                        clob = clob.union(fm);
                    } else {
                        clob = clob.union(RegMask::BC).union(RegMask::DE);
                    }
                }
                IrInst::ExternCall { extern_fn, .. } => {
                    let ef = &program.externs[*extern_fn as usize];
                    let em = extern_clobber_mask(ef);
                    clob = clob.union(em);
                }
                _ => {}
            }
        }
    }

    if !can_use_c {
        can_use_b = false;
    }
    (clob, can_use_c, can_use_b, can_use_e, can_use_d)
}

/// Allocates non-overlapping local slots of `func` to hardware registers `C`, `B`, and `BC`
/// using live-interval coloring and computes live register masks across every call site.
pub fn allocate_fn_regs(
    program: &IrProgram,
    func: &IrFunction,
    reg_p1: bool,
    ix_param_slot: Option<SlotId>,
) -> FnRegAlloc {
    allocate_fn_regs_with_clobbers(program, func, reg_p1, ix_param_slot, None)
}

/// Same as `allocate_fn_regs`, using whole-program `fn_clobbers` (when known) so per-register
/// `live_calls` profitability reflects whether callees actually clobber `B` vs `C`.
pub fn allocate_fn_regs_with_clobbers(
    program: &IrProgram,
    func: &IrFunction,
    reg_p1: bool,
    ix_param_slot: Option<SlotId>,
    fn_clobbers: Option<&[RegMask]>,
) -> FnRegAlloc {
    let empty_iy = HashMap::new();
    let empty_iy_stepped = HashSet::new();
    let ix_excluded: HashSet<SlotId> = ix_param_slot.into_iter().collect();
    allocate_fn_regs_full(
        program,
        func,
        reg_p1,
        false,
        &[],
        &ix_excluded,
        &empty_iy_stepped,
        fn_clobbers,
        &[],
        &empty_iy,
    )
}

/// Full local register allocator accounting for IPRA callee clobber masks, `ByteCopyLoop`
/// regions, and single-block `IY` pointer promotions.
#[allow(clippy::too_many_arguments)]
pub fn allocate_fn_regs_full(
    program: &IrProgram,
    func: &IrFunction,
    reg_p1: bool,
    reg_p2: bool,
    extra_reg_params: &[(usize, RegLoc)],
    ix_excluded_slots: &HashSet<SlotId>,
    iy_stepped_slots: &HashSet<SlotId>,
    fn_clobbers: Option<&[RegMask]>,
    byte_copy_loops: &[crate::analysis::ByteCopyLoop],
    iy_bb_ptrs: &HashMap<usize, ValueId>,
) -> FnRegAlloc {
    if func.locals.is_empty() || func.blocks.iter().all(|b| b.insts.is_empty()) {
        return FnRegAlloc::default();
    }

    let (_, can_use_c, can_use_b, can_use_e, can_use_d) =
        analyze_internal_reg_constraints(program, func);
    if !can_use_c && !can_use_b && !can_use_e && !can_use_d {
        return FnRegAlloc::default();
    }

    let n_slots = func.locals.len();
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut id_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(func.blocks.len());
    for (bi, bb) in func.blocks.iter().enumerate() {
        id_to_idx.insert(bb.id, bi);
    }
    let bb_weight = cfg.block_weights(func);

    let mut addr_taken = vec![false; n_slots];
    let mut uses = vec![0usize; n_slots];
    let mut w_uses = vec![0usize; n_slots];
    let mut max_use_bw = vec![0usize; n_slots];
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    // Values proven to alias `IX + disp` (`disp <= 127`) so `FieldAddr` and 2-byte `LoadPtr`/`StorePtr`
    // on them are folded into `(ix + disp)` without clobbering `DE`.
    let mut ix_vals: HashMap<ValueId, i16> = HashMap::new();
    // `IX`/`IY` step values (`ix_val + k` with `k in -2..=2`) that lower to `inc/dec ix/iy`
    // without clobbering `DE` (`k == 3` lowers to `ld de, 3; add ix, de` and clobbers `DE`).
    let mut ix_step_de_clean: HashSet<ValueId> = HashSet::new();
    // Values proven to be compile-time constant RAM addresses (`AddrLocal`/`AddrGlobal` + const
    // `FieldAddr`) so `FieldAddr` and <=2-byte non-volatile `LoadPtr`/`StorePtr` emit no `DE` clobber.
    let mut const_addr_vals: HashSet<ValueId> = HashSet::new();
    let fn_has_calls = func.blocks.iter().any(|bb| {
        bb.insts.iter().any(|inst| {
            matches!(
                inst,
                IrInst::Call { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
            )
        })
    });
    // Values whose MIR type is 1-byte (`u8`/`i8`/`bool`), so `IndexAddr(const_addr, u8_idx, elem_size=1)`
    // can be lowered without clobbering `DE` in call-free leaf functions (`local_addr.rs`).
    let mut u8_vals: HashSet<ValueId> = HashSet::new();
    let mut use_sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); func.blocks.len()];
    let mut def_sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); func.blocks.len()];

    for &bi in cfg.rpo_indices() {
        let bb = &func.blocks[bi];
        let bw = bb_weight[bi];
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, ty, val } => {
                    const_ints.insert(*dst, *val);
                    if program.type_size(ty) == 1 {
                        u8_vals.insert(*dst);
                    }
                }
                IrInst::ConstBool { dst, .. } | IrInst::BitCount { dst, .. } => {
                    u8_vals.insert(*dst);
                }
                IrInst::LoadPtr { dst, ty, .. }
                | IrInst::BinOp { dst, ty, .. }
                | IrInst::UnOp { dst, ty, .. }
                    if program.type_size(ty) == 1 =>
                {
                    u8_vals.insert(*dst);
                }
                IrInst::Cast { dst, to_ty, .. } if program.type_size(to_ty) == 1 => {
                    u8_vals.insert(*dst);
                }
                IrInst::AddrLocal { dst, slot } => {
                    if let Some(f) = addr_taken.get_mut(*slot as usize) {
                        *f = true;
                    }
                    const_addr_vals.insert(*dst);
                }
                IrInst::AddrGlobal { dst, global } => {
                    let g = &program.globals[*global as usize];
                    if !g.in_rom && !g.is_extern {
                        const_addr_vals.insert(*dst);
                    }
                }
                IrInst::LoadLocal { dst, slot, ty } => {
                    if program.type_size(ty) == 1 {
                        u8_vals.insert(*dst);
                    }
                    if ix_excluded_slots.contains(slot) || iy_stepped_slots.contains(slot) {
                        ix_vals.insert(*dst, 0);
                    }
                    let s = *slot as usize;
                    if s < n_slots {
                        uses[s] += 1;
                        w_uses[s] += bw;
                        max_use_bw[s] = max_use_bw[s].max(bw);
                        if !def_sets[bi].contains(&s) {
                            use_sets[bi].insert(s);
                        }
                    }
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&d) = ix_vals.get(base) {
                        let nd = d.saturating_add(*byte_offset as i16);
                        if (0..=125).contains(&nd) {
                            ix_vals.insert(*dst, nd);
                        }
                    }
                    if const_addr_vals.contains(base) {
                        const_addr_vals.insert(*dst);
                    }
                }
                IrInst::BinOp {
                    dst,
                    op: op @ (IrBinOp::Add | IrBinOp::Sub),
                    mode,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if *mode != ArithMode::Saturating && program.type_size(ty) == 2 => {
                    let small_step = match op {
                        IrBinOp::Add => {
                            (ix_vals.get(lhs) == Some(&0)
                                && const_ints.get(rhs).is_some_and(|&c| (-2..=2).contains(&c)))
                                || (ix_vals.get(rhs) == Some(&0)
                                    && const_ints.get(lhs).is_some_and(|&c| (-2..=2).contains(&c)))
                        }
                        IrBinOp::Sub => {
                            ix_vals.get(lhs) == Some(&0)
                                && const_ints.get(rhs).is_some_and(|&c| (-2..=2).contains(&c))
                        }
                        _ => false,
                    };
                    if small_step {
                        ix_step_de_clean.insert(*dst);
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots {
                        uses[s] += 1;
                        w_uses[s] += bw;
                        max_use_bw[s] = max_use_bw[s].max(bw);
                        def_sets[bi].insert(s);
                    }
                }
                _ => {}
            }
        }
    }

    // Iterative backward dataflow liveness over reachable CFG blocks:
    //   live_out[B] = union_{S in succ(B)} live_in[S]
    //   live_in[B]  = use[B] union (live_out[B] - def[B])
    let mut live_in: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); func.blocks.len()];
    let mut live_out: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); func.blocks.len()];
    loop {
        let mut changed = false;
        for &bi in cfg.rpo_indices().iter().rev() {
            let mut out = BTreeSet::new();
            for &succ_id in cfg.succs(func.blocks[bi].id) {
                if let Some(&sbi) = id_to_idx.get(&succ_id) {
                    out.extend(live_in[sbi].iter().copied());
                }
            }
            let mut in_set = use_sets[bi].clone();
            for &s in &out {
                if !def_sets[bi].contains(&s) {
                    in_set.insert(s);
                }
            }
            if out != live_out[bi] {
                live_out[bi] = out;
                changed = true;
            }
            if in_set != live_in[bi] {
                live_in[bi] = in_set;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Build exact per-slot interference graph, per-slot clobber blocks, call-clobber counts,
    // and live-across-call slot sets by walking each reachable block backward.
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_slots];
    let mut blocked_b = vec![false; n_slots];
    let mut blocked_c = vec![false; n_slots];
    let mut blocked_d = vec![false; n_slots];
    let mut blocked_e = vec![false; n_slots];
    let mut live_c = vec![0usize; n_slots];
    let mut live_b = vec![0usize; n_slots];
    let mut live_bc = vec![0usize; n_slots];
    let mut live_d = vec![0usize; n_slots];
    let mut live_e = vec![0usize; n_slots];
    let mut live_de = vec![0usize; n_slots];
    let mut w_live_c = vec![0usize; n_slots];
    let mut w_live_b = vec![0usize; n_slots];
    let mut w_live_bc = vec![0usize; n_slots];
    let mut w_live_d = vec![0usize; n_slots];
    let mut w_live_e = vec![0usize; n_slots];
    let mut w_live_de = vec![0usize; n_slots];
    let mut call_live_slots: Vec<((usize, usize), BTreeSet<usize>)> = Vec::new();

    if reg_p1 {
        // Prologue unpacks p2 and p0 before p1 (which arrives in E/DE), so keep p0/p2 out of D/E.
        for s in [0usize, 2usize] {
            if s < n_slots {
                blocked_d[s] = true;
                blocked_e[s] = true;
            }
        }
    }

    // An extra param stays in its incoming register (`B` / `D`) until the prologue has placed
    // params 0..3, so no other param may be allocated to that incoming register. The extra param
    // itself may still be moved into another non-colliding register (e.g. `ld c, b`) so a loop
    // countdown counter can claim `B` for `djnz` (#952).
    for &(p, reg) in extra_reg_params {
        for s in 0..func.param_count.min(n_slots) {
            let blocked = match reg {
                RegLoc::B => &mut blocked_b,
                _ => &mut blocked_d,
            };
            blocked[s] |= s != p;
        }
    }
    let is_reg_param = |s: usize| {
        s == 0
            || (s == 1 && reg_p1)
            || (s == 2 && reg_p2)
            || extra_reg_params.iter().any(|&(p, _)| p == s)
    };

    let mut bcl_slots: BTreeSet<SlotId> = BTreeSet::new();
    let mut bcl_bb_clobbers: HashMap<usize, RegMask> = HashMap::new();
    for bcl in byte_copy_loops {
        bcl_slots.insert(bcl.src_slot);
        bcl_slots.insert(bcl.dst_slot);
        bcl_slots.insert(bcl.cnt_slot);
        let mask = if bcl.is_u8_cnt {
            RegMask::B.union(RegMask::DE)
        } else {
            RegMask::BC.union(RegMask::DE)
        };
        for bid in [bcl.hdr_bb, bcl.step_bb] {
            if let Some(&bi) = id_to_idx.get(&bid) {
                bcl_bb_clobbers
                    .entry(bi)
                    .and_modify(|m| *m = m.union(mask))
                    .or_insert(mask);
            }
        }
    }

    let mut val_slot: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { dst, slot, .. } = inst {
                val_slot.insert(*dst, *slot as usize);
            }
        }
    }

    for &bi in cfg.rpo_indices() {
        let bb = &func.blocks[bi];
        let call_bw = bb_weight[bi];
        let mut live = live_out[bi].clone();
        // Per-block coalesced call-save clusters (#560): consecutive calls in the same basic
        // block with no intervening use/def of slot `s` (or asm/pool/state barriers) coalesce
        // `pop rr; ...; push rr` into a single save/restore pair for `s`.
        let mut cluster_c = vec![false; n_slots];
        let mut cluster_b = vec![false; n_slots];
        let mut cluster_bc = vec![false; n_slots];
        let mut cluster_d = vec![false; n_slots];
        let mut cluster_e = vec![false; n_slots];
        let mut cluster_de = vec![false; n_slots];
        let clear_slot_clusters = |s: usize,
                                   cc: &mut [bool],
                                   cb: &mut [bool],
                                   cbc: &mut [bool],
                                   cd: &mut [bool],
                                   ce: &mut [bool],
                                   cde: &mut [bool]| {
            cc[s] = false;
            cb[s] = false;
            cbc[s] = false;
            cd[s] = false;
            ce[s] = false;
            cde[s] = false;
        };
        let clear_all_clusters = |cc: &mut [bool],
                                  cb: &mut [bool],
                                  cbc: &mut [bool],
                                  cd: &mut [bool],
                                  ce: &mut [bool],
                                  cde: &mut [bool]| {
            cc.fill(false);
            cb.fill(false);
            cbc.fill(false);
            cd.fill(false);
            ce.fill(false);
            cde.fill(false);
        };
        if let Some(&bm) = bcl_bb_clobbers.get(&bi) {
            for &s in &live {
                if bm.intersects(RegMask::B) {
                    blocked_b[s] = true;
                }
                if bm.intersects(RegMask::C) {
                    blocked_c[s] = true;
                }
                if bm.intersects(RegMask::D) {
                    blocked_d[s] = true;
                }
                if bm.intersects(RegMask::E) {
                    blocked_e[s] = true;
                }
            }
        }
        for (ii, inst) in bb.insts.iter().enumerate().rev() {
            match inst {
                IrInst::StoreLocal { slot, val, ty } => {
                    let s = *slot as usize;
                    if s < n_slots {
                        clear_slot_clusters(
                            s,
                            &mut cluster_c,
                            &mut cluster_b,
                            &mut cluster_bc,
                            &mut cluster_d,
                            &mut cluster_e,
                            &mut cluster_de,
                        );
                        for &other in &live {
                            if other != s {
                                adj[s].insert(other);
                                adj[other].insert(s);
                            }
                        }
                        live.remove(&s);
                    }
                    let ix_iy_clobbers_de = (ix_excluded_slots.contains(slot)
                        || iy_stepped_slots.contains(slot))
                        && !ix_step_de_clean.contains(val)
                        && !const_addr_vals.contains(val)
                        && !const_ints.contains_key(val)
                        && !ix_vals.get(val).is_some_and(|&d| (-2..=2).contains(&d));
                    if program.type_size(ty) > 2 || ix_iy_clobbers_de {
                        for &other in &live {
                            blocked_d[other] = true;
                            blocked_e[other] = true;
                        }
                    }
                }
                IrInst::Call {
                    func: cid, args, ..
                } => {
                    if args.len() >= 2 {
                        let callee = &program.functions[*cid as usize];
                        let p0_sz = callee
                            .locals
                            .first()
                            .map(|p| program.type_size(&p.ty))
                            .unwrap_or(0);
                        let p1_sz = callee
                            .locals
                            .get(1)
                            .map(|p| program.type_size(&p.ty))
                            .unwrap_or(0);
                        // Call lowering loads arg 1 into `E` (1B) or `DE` (2B) before args 0, 2,
                        // and `IX`-arg; only 2-byte arg 1 (or 4-byte arg 0 in `HLDE`) clobbers `D` (#627).
                        let arg1_clobbers_d = p1_sz >= 2 || p0_sz == 4;
                        for (i, &arg) in args.iter().enumerate() {
                            if i != 1
                                && let Some(&s) = val_slot.get(&arg)
                                && s < n_slots
                            {
                                if arg1_clobbers_d {
                                    blocked_d[s] = true;
                                }
                                blocked_e[s] = true;
                            }
                        }
                    }
                    let cm = fn_clobbers
                        .and_then(|m| m.get(*cid as usize).copied())
                        .unwrap_or(RegMask::BC.union(RegMask::DE));
                    for &s in &live {
                        if cm.intersects(RegMask::C) && !cluster_c[s] {
                            live_c[s] += 1;
                            w_live_c[s] += call_bw;
                            cluster_c[s] = true;
                        }
                        if cm.intersects(RegMask::B) && !cluster_b[s] {
                            live_b[s] += 1;
                            w_live_b[s] += call_bw;
                            cluster_b[s] = true;
                        }
                        if cm.intersects(RegMask::BC) && !cluster_bc[s] {
                            live_bc[s] += 1;
                            w_live_bc[s] += call_bw;
                            cluster_bc[s] = true;
                        }
                        if cm.intersects(RegMask::D) && !cluster_d[s] {
                            live_d[s] += 1;
                            w_live_d[s] += call_bw;
                            cluster_d[s] = true;
                        }
                        if cm.intersects(RegMask::E) && !cluster_e[s] {
                            live_e[s] += 1;
                            w_live_e[s] += call_bw;
                            cluster_e[s] = true;
                        }
                        if cm.intersects(RegMask::DE) && !cluster_de[s] {
                            live_de[s] += 1;
                            w_live_de[s] += call_bw;
                            cluster_de[s] = true;
                        }
                    }
                    if !live.is_empty() {
                        call_live_slots.push(((bi, ii), live.clone()));
                    }
                }
                IrInst::CallIndirect {
                    addr, args, sig, ..
                } => {
                    if let Some(sig_id) = sig {
                        let fsig = &program.fn_ptr_sigs[*sig_id as usize];
                        let block_c =
                            fsig.params.iter().any(|(_, r)| {
                                matches!(r.to_ascii_lowercase().as_str(), "c" | "bc")
                            }) || fsig.ret.as_ref().is_some_and(|(_, r)| {
                                matches!(r.to_ascii_lowercase().as_str(), "b" | "c" | "bc")
                            });
                        let block_b = block_c
                            || fsig.params.iter().any(|(_, r)| {
                                matches!(r.to_ascii_lowercase().as_str(), "b" | "bc")
                            });
                        let block_de = fsig.params.iter().any(|(_, r)| {
                            matches!(r.to_ascii_lowercase().as_str(), "d" | "e" | "de")
                        }) || fsig.ret.as_ref().is_some_and(|(_, r)| {
                            matches!(r.to_ascii_lowercase().as_str(), "d" | "e" | "de")
                        });
                        if block_c || block_b || block_de {
                            let mut affected: Vec<usize> = live.iter().copied().collect();
                            if let Some(&s) = val_slot.get(addr)
                                && s < n_slots
                            {
                                affected.push(s);
                            }
                            for &(arg, _) in args {
                                if let Some(&s) = val_slot.get(&arg)
                                    && s < n_slots
                                {
                                    affected.push(s);
                                }
                            }
                            for s in affected {
                                if block_c {
                                    blocked_c[s] = true;
                                }
                                if block_b {
                                    blocked_b[s] = true;
                                }
                                if block_de {
                                    blocked_d[s] = true;
                                    blocked_e[s] = true;
                                }
                            }
                        }
                    } else if args.len() >= 2 {
                        if let Some(&s) = val_slot.get(addr)
                            && s < n_slots
                        {
                            blocked_d[s] = true;
                            blocked_e[s] = true;
                        }
                        for (i, &(arg, _)) in args.iter().enumerate() {
                            if i != 1
                                && let Some(&s) = val_slot.get(&arg)
                                && s < n_slots
                            {
                                blocked_d[s] = true;
                                blocked_e[s] = true;
                            }
                        }
                    }
                    let cm = match sig {
                        Some(sig_id) => fn_ptr_clobber_mask(&program.fn_ptr_sigs[*sig_id as usize]),
                        None => RegMask::BC.union(RegMask::DE),
                    };
                    for &s in &live {
                        if cm.intersects(RegMask::C) {
                            live_c[s] += 1;
                            w_live_c[s] += call_bw;
                        }
                        if cm.intersects(RegMask::B) {
                            live_b[s] += 1;
                            w_live_b[s] += call_bw;
                        }
                        if cm.intersects(RegMask::BC) {
                            live_bc[s] += 1;
                            w_live_bc[s] += call_bw;
                        }
                        if cm.intersects(RegMask::D) {
                            live_d[s] += 1;
                            w_live_d[s] += call_bw;
                        }
                        if cm.intersects(RegMask::E) {
                            live_e[s] += 1;
                            w_live_e[s] += call_bw;
                        }
                        if cm.intersects(RegMask::DE) {
                            live_de[s] += 1;
                            w_live_de[s] += call_bw;
                        }
                    }
                    clear_all_clusters(
                        &mut cluster_c,
                        &mut cluster_b,
                        &mut cluster_bc,
                        &mut cluster_d,
                        &mut cluster_e,
                        &mut cluster_de,
                    );
                    if !live.is_empty() {
                        call_live_slots.push(((bi, ii), live.clone()));
                    }
                }
                IrInst::ExternCall {
                    extern_fn, args, ..
                } => {
                    let ef = &program.externs[*extern_fn as usize];
                    // Caller-live `DE`/`BC` are saved with `push de`/`push bc` BEFORE argument
                    // setup and restored BEFORE storing `ef.ret` (#574). Therefore:
                    // - Return registers still block all `live` slots in the overlapping pair.
                    // - Parameter registers only block slots passed in `args` that could be
                    //   overwritten by another parameter before being read (not non-arg `live`
                    //   slots, and `b`/`c` are tracked independently).
                    let ret_blocks_bc = ef.ret.as_ref().is_some_and(|(_, r)| {
                        matches!(r.to_ascii_lowercase().as_str(), "b" | "c" | "bc")
                    });
                    let ret_blocks_de = ef.ret.as_ref().is_some_and(|(_, r)| {
                        matches!(r.to_ascii_lowercase().as_str(), "d" | "e" | "de")
                    });
                    if ret_blocks_bc || ret_blocks_de {
                        for &s in &live {
                            if ret_blocks_bc {
                                blocked_b[s] = true;
                                blocked_c[s] = true;
                            }
                            if ret_blocks_de {
                                blocked_d[s] = true;
                                blocked_e[s] = true;
                            }
                        }
                    }
                    let has_stack_args = ef
                        .params
                        .iter()
                        .any(|(_, _, r)| r.eq_ignore_ascii_case("stack"));
                    let has_4b_stack_arg = ef.params.iter().any(|(_, pty, r)| {
                        r.eq_ignore_ascii_case("stack") && program.type_size(pty) == 4
                    });
                    // When every non-A, non-stack param preserves `A` (1-byte constants or 2-byte
                    // args, no 4-byte reg args), `call.rs` can load an `in A` register-allocated
                    // arg BEFORE overwriting `B`/`C`/`D`/`E` with other params (#581).
                    // More generally, for a 1-byte slot passed only in `A` with no stack args
                    // (#585), `call.rs` schedules non-conflicting RAM args first and falls back to
                    // `ld a, src_r; push af; ...; pop af` only if a param targeting `src_r` itself
                    // (or `in HLDE`) clobbers `A`, so `B`/`C`/`D`/`E` never need to be blocked.
                    let all_non_a_reg_preserve_a =
                        ef.params.iter().enumerate().all(|(j, (_, pty, r))| {
                            let r_lo = r.to_ascii_lowercase();
                            if r_lo == "stack" || r_lo == "a" {
                                return true;
                            }
                            match program.type_size(pty) {
                                1 => args.get(j).is_some_and(|a| const_ints.contains_key(a)),
                                2 => true,
                                _ => false,
                            }
                        });
                    let mut arg_slots: Vec<usize> = Vec::new();
                    for arg in args {
                        if let Some(&s) = val_slot.get(arg)
                            && s < n_slots
                            && !arg_slots.contains(&s)
                        {
                            arg_slots.push(s);
                        }
                    }
                    for s in arg_slots {
                        let slot_sz = program.type_size(&func.locals[s].ty);
                        let used_in_non_a_reg = args.iter().enumerate().any(|(j, a)| {
                            val_slot.get(a) == Some(&s)
                                && ef.params.get(j).is_some_and(|(_, _, r)| {
                                    let r_lo = r.to_ascii_lowercase();
                                    r_lo != "a" && r_lo != "stack"
                                })
                        });
                        if !used_in_non_a_reg
                            && (all_non_a_reg_preserve_a || (!has_stack_args && slot_sz == 1))
                        {
                            if has_4b_stack_arg {
                                blocked_d[s] = true;
                                blocked_e[s] = true;
                            }
                            continue;
                        }
                        let mut writes_b_other = false;
                        let mut writes_c_other = false;
                        let mut writes_d_other = has_4b_stack_arg;
                        let mut writes_e_other = has_4b_stack_arg;
                        for (j, (_, _, r)) in ef.params.iter().enumerate() {
                            let same_slot =
                                args.get(j).is_some_and(|a| val_slot.get(a) == Some(&s));
                            match r.to_ascii_lowercase().as_str() {
                                "b" => {
                                    if !(same_slot && slot_sz == 1) {
                                        writes_b_other = true;
                                    }
                                }
                                "c" => {
                                    if !(same_slot && slot_sz == 1) {
                                        writes_c_other = true;
                                    }
                                }
                                "bc" => {
                                    if !(same_slot && slot_sz == 2) {
                                        writes_b_other = true;
                                        writes_c_other = true;
                                    }
                                }
                                "d" => {
                                    if !(same_slot && slot_sz == 1) {
                                        writes_d_other = true;
                                    }
                                }
                                "e" => {
                                    if !(same_slot && slot_sz == 1) {
                                        writes_e_other = true;
                                    }
                                }
                                "de" => {
                                    if !(same_slot && slot_sz == 2) {
                                        writes_d_other = true;
                                        writes_e_other = true;
                                    }
                                }
                                "hlde" | "dehl" => {
                                    writes_d_other = true;
                                    writes_e_other = true;
                                }
                                _ => {}
                            }
                        }
                        if writes_b_other {
                            blocked_b[s] = true;
                        }
                        if writes_c_other {
                            blocked_c[s] = true;
                        }
                        if writes_d_other {
                            blocked_d[s] = true;
                        }
                        if writes_e_other {
                            blocked_e[s] = true;
                        }
                    }
                    let em = extern_clobber_mask(ef);
                    let ext_uses_known = ef.params.iter().all(|(_, _, reg)| {
                        let r = reg.to_ascii_lowercase();
                        r == "stack"
                            || r.chars()
                                .all(|c| matches!(c, 'a' | 'b' | 'c' | 'd' | 'e' | 'h' | 'l'))
                    });
                    for &s in &live {
                        if em.intersects(RegMask::C) && (!ext_uses_known || !cluster_c[s]) {
                            live_c[s] += 1;
                            w_live_c[s] += call_bw;
                            cluster_c[s] = ext_uses_known;
                        }
                        if em.intersects(RegMask::B) && (!ext_uses_known || !cluster_b[s]) {
                            live_b[s] += 1;
                            w_live_b[s] += call_bw;
                            cluster_b[s] = ext_uses_known;
                        }
                        if em.intersects(RegMask::BC) && (!ext_uses_known || !cluster_bc[s]) {
                            live_bc[s] += 1;
                            w_live_bc[s] += call_bw;
                            cluster_bc[s] = ext_uses_known;
                        }
                        if em.intersects(RegMask::D) && (!ext_uses_known || !cluster_d[s]) {
                            live_d[s] += 1;
                            w_live_d[s] += call_bw;
                            cluster_d[s] = ext_uses_known;
                        }
                        if em.intersects(RegMask::E) && (!ext_uses_known || !cluster_e[s]) {
                            live_e[s] += 1;
                            w_live_e[s] += call_bw;
                            cluster_e[s] = ext_uses_known;
                        }
                        if em.intersects(RegMask::DE) && (!ext_uses_known || !cluster_de[s]) {
                            live_de[s] += 1;
                            w_live_de[s] += call_bw;
                            cluster_de[s] = ext_uses_known;
                        }
                    }
                    if !ext_uses_known {
                        clear_all_clusters(
                            &mut cluster_c,
                            &mut cluster_b,
                            &mut cluster_bc,
                            &mut cluster_d,
                            &mut cluster_e,
                            &mut cluster_de,
                        );
                    }
                    if !live.is_empty() {
                        call_live_slots.push(((bi, ii), live.clone()));
                    }
                }
                IrInst::InlineAsm(asm) => {
                    let InlineAsmInst {
                        template,
                        inputs,
                        outputs,
                        dst,
                        clobbers,
                    } = asm.as_ref();
                    clear_all_clusters(
                        &mut cluster_c,
                        &mut cluster_b,
                        &mut cluster_bc,
                        &mut cluster_d,
                        &mut cluster_e,
                        &mut cluster_de,
                    );
                    let am = inline_asm_clobber_mask(template, inputs, outputs, dst, clobbers);
                    // Output address slots are used after the asm! body executes (and may not be
                    // in `live` if dead afterward), so keep blocking clobbered regs for them.
                    for (_, addr_v, _) in outputs {
                        if let Some(&s) = val_slot.get(addr_v)
                            && s < n_slots
                        {
                            if am.intersects(RegMask::B) {
                                blocked_b[s] = true;
                            }
                            if am.intersects(RegMask::C) {
                                blocked_c[s] = true;
                            }
                            if am.intersects(RegMask::D) {
                                blocked_d[s] = true;
                            }
                            if am.intersects(RegMask::E) {
                                blocked_e[s] = true;
                            }
                        }
                    }
                    // Stack-balanced, non-escaping `InlineAsm` blocks can caller-save live `BC`/`DE`
                    // with `push`/`pop` (just like `Call`/`ExternCall`), allowing hot loop locals
                    // to stay in registers across cold-branch `asm!` calls (#578).
                    if inline_asm_can_caller_save(template) {
                        let out_uses_pair = |r: &str| match r.to_ascii_lowercase().as_str() {
                            "b" | "c" | "bc" => (true, false),
                            "d" | "e" | "de" | "hlde" | "dehl" => (false, true),
                            _ => (false, false),
                        };
                        let mut out_blocks_bc = false;
                        let mut out_blocks_de = false;
                        if let Some((r, _, _)) = dst {
                            let (bc, de) = out_uses_pair(r);
                            out_blocks_bc |= bc;
                            out_blocks_de |= de;
                        }
                        for (r, _, _) in outputs {
                            let (bc, de) = out_uses_pair(r);
                            out_blocks_bc |= bc;
                            out_blocks_de |= de;
                            if matches!(
                                r.to_ascii_lowercase().as_str(),
                                "hl" | "de" | "bc" | "ix" | "iy" | "hlde" | "dehl"
                            ) {
                                out_blocks_de = true;
                            }
                        }
                        for &s in &live {
                            if out_blocks_bc && am.intersects(RegMask::BC) {
                                blocked_b[s] = true;
                                blocked_c[s] = true;
                            } else {
                                if am.intersects(RegMask::C) {
                                    live_c[s] += 1;
                                    w_live_c[s] += call_bw;
                                }
                                if am.intersects(RegMask::B) {
                                    live_b[s] += 1;
                                    w_live_b[s] += call_bw;
                                }
                                if am.intersects(RegMask::BC) {
                                    live_bc[s] += 1;
                                    w_live_bc[s] += call_bw;
                                }
                            }
                            if out_blocks_de && am.intersects(RegMask::DE) {
                                blocked_d[s] = true;
                                blocked_e[s] = true;
                            } else {
                                if am.intersects(RegMask::D) {
                                    live_d[s] += 1;
                                    w_live_d[s] += call_bw;
                                }
                                if am.intersects(RegMask::E) {
                                    live_e[s] += 1;
                                    w_live_e[s] += call_bw;
                                }
                                if am.intersects(RegMask::DE) {
                                    live_de[s] += 1;
                                    w_live_de[s] += call_bw;
                                }
                            }
                        }
                        if !live.is_empty() {
                            call_live_slots.push(((bi, ii), live.clone()));
                        }
                    } else {
                        for &s in &live {
                            if am.intersects(RegMask::B) {
                                blocked_b[s] = true;
                            }
                            if am.intersects(RegMask::C) {
                                blocked_c[s] = true;
                            }
                            if am.intersects(RegMask::D) {
                                blocked_d[s] = true;
                            }
                            if am.intersects(RegMask::E) {
                                blocked_e[s] = true;
                            }
                        }
                    }
                    // When loading multiple inputs, prevent register-load collisions between
                    // register-allocated input slots and the target registers of other inputs.
                    if inputs.len() > 1 {
                        let mut in_mask = RegMask::NONE.0;
                        for (r, _, _) in inputs {
                            match r.to_ascii_lowercase().as_str() {
                                "b" => in_mask |= RegMask::B.0,
                                "c" => in_mask |= RegMask::C.0,
                                "bc" => in_mask |= RegMask::BC.0,
                                "d" => in_mask |= RegMask::D.0,
                                "e" => in_mask |= RegMask::E.0,
                                "de" | "hlde" | "dehl" => in_mask |= RegMask::DE.0,
                                _ => {}
                            }
                        }
                        let im = RegMask(in_mask);
                        for (_, val, _) in inputs {
                            if let Some(&s) = val_slot.get(val)
                                && s < n_slots
                            {
                                if im.intersects(RegMask::B) {
                                    blocked_b[s] = true;
                                }
                                if im.intersects(RegMask::C) {
                                    blocked_c[s] = true;
                                }
                                if im.intersects(RegMask::D) {
                                    blocked_d[s] = true;
                                }
                                if im.intersects(RegMask::E) {
                                    blocked_e[s] = true;
                                }
                            }
                        }
                    }
                }
                IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => {}
                IrInst::LoadLocal { slot, ty, .. } => {
                    let s = *slot as usize;
                    if program.type_size(ty) > 2 {
                        for &other in &live {
                            blocked_d[other] = true;
                            blocked_e[other] = true;
                        }
                    }
                    if s < n_slots {
                        clear_slot_clusters(
                            s,
                            &mut cluster_c,
                            &mut cluster_b,
                            &mut cluster_bc,
                            &mut cluster_d,
                            &mut cluster_e,
                            &mut cluster_de,
                        );
                        live.insert(s);
                    }
                }
                IrInst::PoolAlloc { .. }
                | IrInst::PoolFree { .. }
                | IrInst::PoolElemAddr { .. }
                | IrInst::StateTransition { .. }
                | IrInst::StateDispatch { .. } => {
                    clear_all_clusters(
                        &mut cluster_c,
                        &mut cluster_b,
                        &mut cluster_bc,
                        &mut cluster_d,
                        &mut cluster_e,
                        &mut cluster_de,
                    );
                    let mut affected: Vec<usize> = live.iter().copied().collect();
                    inst.for_each_use(|v| {
                        if let Some(&s) = val_slot.get(&v)
                            && s < n_slots
                        {
                            affected.push(s);
                        }
                    });
                    for s in affected {
                        blocked_b[s] = true;
                        blocked_c[s] = true;
                        blocked_d[s] = true;
                        blocked_e[s] = true;
                    }
                }
                other => {
                    let mut ic = inst_internal_clobber_mask(program, other, &const_ints);
                    // `FieldAddr` / 2-byte `LoadPtr` / 2-byte `StorePtr` directly on `IX + disp`,
                    // and `IY + const` pointer additions folded into `(iy + d)` emit no `DE` clobber.
                    let iy_base = iy_bb_ptrs.get(&bi).copied();
                    let ix_or_iy_de_clean = match other {
                        IrInst::FieldAddr { dst, .. } => {
                            ix_vals.contains_key(dst) || const_addr_vals.contains(dst)
                        }
                        IrInst::IndexAddr {
                            base,
                            index,
                            elem_size: 1,
                            ..
                        } => {
                            !fn_has_calls
                                && const_addr_vals.contains(base)
                                && u8_vals.contains(index)
                        }
                        IrInst::LoadPtr {
                            addr,
                            ty,
                            volatile: false,
                            ..
                        }
                        | IrInst::StorePtr {
                            addr,
                            ty,
                            volatile: false,
                            ..
                        } => {
                            program.type_size(ty) <= 2
                                && (ix_vals.contains_key(addr) || const_addr_vals.contains(addr))
                        }
                        IrInst::BinOp {
                            op: IrBinOp::Add,
                            ty,
                            lhs,
                            rhs,
                            ..
                        } if program.type_size(ty) == 2 && iy_base.is_some() => {
                            let ib = iy_base.unwrap();
                            (*lhs == ib
                                && const_ints
                                    .get(rhs)
                                    .is_some_and(|&c| (-128..=127).contains(&c)))
                                || (*rhs == ib
                                    && const_ints
                                        .get(lhs)
                                        .is_some_and(|&c| (-128..=127).contains(&c)))
                        }
                        _ => false,
                    };
                    if ix_or_iy_de_clean {
                        ic = RegMask(ic.0 & !RegMask::DE.0);
                    }
                    if ic.intersects(RegMask::B) {
                        for &s in &live {
                            blocked_b[s] = true;
                        }
                    }
                    if ic.intersects(RegMask::C) {
                        // A dynamic `PortIn`/`PortOut` whose `port` operand is `LoadLocal(s)`
                        // (with `s` not overwritten between the load and the port op) already
                        // wants `s` in `C` and does not clobber `s` when `s` is allocated to `C` (#683).
                        let self_port_slot = match other {
                            IrInst::PortIn { port, .. } | IrInst::PortOut { port, .. } => {
                                val_slot.get(port).copied().filter(|&ps| {
                                    let load_pos = bb.insts[..ii]
                                        .iter()
                                        .rposition(|x| x.dst() == Some(*port));
                                    load_pos.is_some_and(|lp| {
                                        !bb.insts[lp + 1..ii].iter().any(|x| {
                                            matches!(x, IrInst::StoreLocal { slot, .. } if *slot as usize == ps)
                                        })
                                    })
                                })
                            }
                            _ => None,
                        };
                        for &s in &live {
                            if self_port_slot != Some(s) {
                                blocked_c[s] = true;
                            }
                        }
                    }
                    if ic.intersects(RegMask::D) {
                        for &s in &live {
                            blocked_d[s] = true;
                        }
                    }
                    if ic.intersects(RegMask::E) {
                        for &s in &live {
                            blocked_e[s] = true;
                        }
                    }
                }
            }
            // Any SSA value loaded from a local slot (`val_slot`) aliases that slot's register
            // until its last use; mark the backing slot live at every use site and end any
            // coalesced call-save cluster for that slot since its register is read here.
            inst.for_each_use(|v| {
                if let Some(&s) = val_slot.get(&v)
                    && s < n_slots
                {
                    clear_slot_clusters(
                        s,
                        &mut cluster_c,
                        &mut cluster_b,
                        &mut cluster_bc,
                        &mut cluster_d,
                        &mut cluster_e,
                        &mut cluster_de,
                    );
                    live.insert(s);
                }
            });
        }
        if let Some(&bm) = bcl_bb_clobbers.get(&bi) {
            for &s in &live {
                if bm.intersects(RegMask::B) {
                    blocked_b[s] = true;
                }
                if bm.intersects(RegMask::C) {
                    blocked_c[s] = true;
                }
                if bm.intersects(RegMask::D) {
                    blocked_d[s] = true;
                }
                if bm.intersects(RegMask::E) {
                    blocked_e[s] = true;
                }
            }
        }
    }

    // Register-passed params (0, optionally 1, optionally 2) are initialized at prologue entry (`bb0`),
    // so they incur an entry store (counted in `uses`/`w_uses` when live) and mutually interfere
    // with each other and with every slot in `live_in[entry]`.
    if let Some(&entry_bi) = cfg.rpo_indices().first() {
        let entry_bw = bb_weight[entry_bi];
        let mut reg_params: Vec<usize> = Vec::new();
        for s in 0..func.param_count {
            if is_reg_param(s) && !addr_taken[s] && !ix_excluded_slots.contains(&(s as SlotId)) {
                // Only add the implicit entry-store cost for params used 2+ times in the body
                // (or read inside a loop, #560); single-use straight-line params stay in
                // A/E/HL or RAM so leaf callees keep clean IPRA masks.
                if uses[s] >= 2 || (uses[s] == 1 && max_use_bw[s] > 2) {
                    uses[s] += 1;
                    w_uses[s] += entry_bw;
                }
                reg_params.push(s);
            }
        }
        for (idx, &p) in reg_params.iter().enumerate() {
            for &q in &reg_params[idx + 1..] {
                adj[p].insert(q);
                adj[q].insert(p);
            }
            for &other in &live_in[entry_bi] {
                if other != p {
                    adj[p].insert(other);
                    adj[other].insert(p);
                }
            }
        }
    }

    // Identify 1-byte countdown latch counters (`slot -= 1; slot != 0`) so they prefer `B` for `djnz`.
    let countdown_slots: std::collections::HashSet<SlotId> = func
        .blocks
        .iter()
        .filter_map(|bb| {
            crate::codegen::func::detect_countdown_latch(program, func, bb, &const_ints)
                .map(|(_, slot, _, _)| slot)
        })
        .collect();

    // Collect profitable candidates sorted by descending net savings score.
    #[derive(Clone, Copy)]
    struct Cand {
        slot: SlotId,
        sz: u16,
        uses: usize,
        live_c: usize,
        live_b: usize,
        live_bc: usize,
        live_e: usize,
        live_d: usize,
        live_de: usize,
        score: isize,
    }
    let is_single_bb_leaf = func.blocks.len() == 1
        && func.blocks[0].insts.iter().all(|i| {
            !matches!(
                i,
                IrInst::Call { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::InlineAsm(_)
                    | IrInst::MemCopy { .. }
                    | IrInst::MemFill { .. }
                    | IrInst::MemSet { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::BinOp {
                        op: IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem,
                        ..
                    }
            )
        });
    let incoming_param_reg = |s: usize| -> Option<RegLoc> {
        if s >= func.param_count || s >= func.locals.len() {
            return None;
        }
        if is_single_bb_leaf && program.type_size(&func.locals[s].ty) == 2 {
            return match s {
                1 if reg_p1 => Some(RegLoc::DE),
                2 if reg_p2 => Some(RegLoc::BC),
                _ => None,
            };
        }
        if program.type_size(&func.locals[s].ty) != 1 {
            return None;
        }
        if s == 1 && reg_p1 {
            Some(RegLoc::E)
        } else if s == 2 && reg_p2 {
            Some(RegLoc::C)
        } else {
            extra_reg_params
                .iter()
                .find_map(|&(p, reg)| (p == s).then_some(reg))
        }
    };
    let speed_goal = program.fn_opt_goal(func.id) == OptGoal::Speed;
    let is_profitable = |s: usize, u: usize, lc: usize, wlc: usize| {
        if lc == 0 {
            u >= 2
        } else if u > lc + 1 {
            true
        } else if max_use_bw[s] > 2 && u >= 2 && w_uses[s] >= 2 * wlc {
            // Hot loop locals whose uses outweigh discounted cold-branch call saves (#560):
            // 1-byte locals break even or shrink at `u >= lc` (2B+ saved per use vs 2B per
            // coalesced push/pop) and eliminate 13 T/access RAM spills on hot skip paths;
            // 2-byte locals require `u > lc`.
            let sz = program.type_size(&func.locals[s].ty);
            if sz == 1 { u >= lc } else { u > lc }
        } else if max_use_bw[s] > 2
            && program.type_size(&func.locals[s].ty) == 1
            && countdown_slots.contains(&(s as SlotId))
            && lc == 0
        {
            // #857: Keep call-free 8-bit loop countdown counters in registers even under
            // OptGoal::Size (zero push/pop overhead).
            true
        } else if speed_goal && u >= 2 {
            let wu = w_uses[s];
            if countdown_slots.contains(&(s as SlotId)) {
                wu > wlc
            } else {
                wu >= wlc + 4
            }
        } else {
            false
        }
    };
    // #627: A 1-byte param arriving in `E`/`C`/`B`/`D` already occupies that register in
    // `fn_clobbers`; keeping it in its exact incoming register when `lc == 0` saves the 4B
    // prologue spill (`ld a, r; ld (slot), a`) plus the 3-4B reload even for a single use!
    let is_profitable_for_reg = |s: usize, target_reg: RegLoc, u: usize, lc: usize, wlc: usize| {
        (lc == 0
            && u >= 1
            && (incoming_param_reg(s) == Some(target_reg)
                || (is_single_bb_leaf
                    && s < func.param_count
                    && program.type_size(&func.locals[s].ty) == 2
                    // A scalar arriving in HL can be consumed directly. A reference
                    // may feed several accesses from one LoadLocal (#597, #900).
                    && (s != 0 || matches!(func.locals[s].ty, IrType::Ref { .. })
                        || func.blocks[0].insts.iter().any(|i| matches!(i, IrInst::LoadPtr {..} | IrInst::StorePtr {..})))
                    && matches!(target_reg, RegLoc::BC | RegLoc::DE))))
            || is_profitable(s, u, lc, wlc)
    };
    let mut cands: Vec<Cand> = Vec::new();
    for (s, local) in func.locals.iter().enumerate() {
        let sid = s as SlotId;
        if addr_taken[s]
            || ix_excluded_slots.contains(&sid)
            || iy_stepped_slots.contains(&sid)
            || bcl_slots.contains(&sid)
            || uses[s] == 0
        {
            continue;
        }
        let sz = program.type_size(&local.ty);
        if sz != 1 && sz != 2 {
            continue;
        }
        if s < func.param_count && (!is_reg_param(s) || !func.fixed_abi_stack_params.is_empty()) {
            continue;
        }
        let u = uses[s];
        let lc = live_c[s];
        let lb = live_b[s];
        let lbc = live_bc[s];
        let le = live_e[s];
        let ld = live_d[s];
        let lde = live_de[s];
        let w_min_calls_opt = match sz {
            1 => {
                let mut best: Option<usize> = None;
                let mut consider = |ok: bool, w: usize| {
                    if ok {
                        best = Some(best.map_or(w, |b| b.min(w)));
                    }
                };
                consider(
                    can_use_c
                        && !blocked_c[s]
                        && is_profitable_for_reg(s, RegLoc::C, u, lc, w_live_c[s]),
                    w_live_c[s],
                );
                consider(
                    can_use_b
                        && !blocked_b[s]
                        && is_profitable_for_reg(s, RegLoc::B, u, lb, w_live_b[s]),
                    w_live_b[s],
                );
                consider(
                    can_use_e
                        && !blocked_e[s]
                        && is_profitable_for_reg(s, RegLoc::E, u, le, w_live_e[s]),
                    w_live_e[s],
                );
                consider(
                    can_use_d
                        && !blocked_d[s]
                        && is_profitable_for_reg(s, RegLoc::D, u, ld, w_live_d[s]),
                    w_live_d[s],
                );
                best
            }
            2 => {
                let mut best: Option<usize> = None;
                let mut consider = |ok: bool, w: usize| {
                    if ok {
                        best = Some(best.map_or(w, |b| b.min(w)));
                    }
                };
                consider(
                    can_use_b
                        && can_use_c
                        && !blocked_b[s]
                        && !blocked_c[s]
                        && is_profitable_for_reg(s, RegLoc::BC, u, lbc, w_live_bc[s]),
                    w_live_bc[s],
                );
                consider(
                    can_use_d
                        && can_use_e
                        && !blocked_d[s]
                        && !blocked_e[s]
                        && is_profitable_for_reg(s, RegLoc::DE, u, lde, w_live_de[s]),
                    w_live_de[s],
                );
                best
            }
            _ => None,
        };
        if let Some(w_min_calls) = w_min_calls_opt {
            let mut score = (w_uses[s] as isize) * 2 - (w_min_calls as isize) * 2;
            if let Some(in_reg) = incoming_param_reg(s) {
                let in_free = match in_reg {
                    RegLoc::BC => {
                        can_use_b && can_use_c && !blocked_b[s] && !blocked_c[s] && lbc == 0
                    }
                    RegLoc::DE => {
                        can_use_d && can_use_e && !blocked_d[s] && !blocked_e[s] && lde == 0
                    }
                    RegLoc::B => can_use_b && !blocked_b[s] && lb == 0,
                    RegLoc::C => can_use_c && !blocked_c[s] && lc == 0,
                    RegLoc::D => can_use_d && !blocked_d[s] && ld == 0,
                    RegLoc::E => can_use_e && !blocked_e[s] && le == 0,
                };
                if in_free {
                    // Reflects avoiding the 4-byte entry spill + 3-byte reload (#627).
                    score += 6;
                }
            }
            if countdown_slots.contains(&sid) {
                // Countdown latch counters (`djnz` / `dec r; jp nz` / `dec bc`) save instructions
                // and cycles on every loop back-edge and should beat generic RAM-slot spills.
                score += 12;
            }
            cands.push(Cand {
                slot: sid,
                sz,
                uses: u,
                live_c: lc,
                live_b: lb,
                live_bc: lbc,
                live_e: le,
                live_d: ld,
                live_de: lde,
                score,
            });
        }
    }
    cands.sort_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.sz.cmp(&b.sz))
            .then_with(|| b.uses.cmp(&a.uses))
            .then_with(|| a.slot.cmp(&b.slot))
    });

    let mut slot_regs: HashMap<SlotId, RegLoc> = HashMap::new();
    let neighbors_use_mask = |s: usize, slot_regs: &HashMap<SlotId, RegLoc>| -> RegMask {
        let mut m = RegMask::NONE;
        for &n in &adj[s] {
            if let Some(&r) = slot_regs.get(&(n as SlotId)) {
                m = m.union(r.mask());
            }
        }
        m
    };

    let pick_u8_reg = |c: &Cand, used: RegMask, yield_b_to_countdown: bool| -> Option<RegLoc> {
        let s = c.slot as usize;
        let is_countdown = countdown_slots.contains(&c.slot);
        let in_reg = incoming_param_reg(s);
        // Evaluate candidates in tie-break priority order; strictly lower `live_*` wins.
        // When a non-countdown local interferes with an unallocated `djnz` countdown neighbor
        // that can use `B`, prefer `C`/`E`/`D` over `B` so the countdown counter wins `B` (#952).
        let b_prio = if is_countdown {
            0
        } else if yield_b_to_countdown {
            5
        } else if in_reg == Some(RegLoc::B) {
            0
        } else {
            2
        };
        let order: [(RegLoc, bool, usize, u8); 4] = [
            (
                RegLoc::B,
                can_use_b
                    && !blocked_b[s]
                    && is_profitable_for_reg(s, RegLoc::B, c.uses, c.live_b, w_live_b[s])
                    && !used.intersects(RegMask::B),
                w_live_b[s],
                b_prio,
            ),
            (
                RegLoc::C,
                can_use_c
                    && !blocked_c[s]
                    && is_profitable_for_reg(s, RegLoc::C, c.uses, c.live_c, w_live_c[s])
                    && !used.intersects(RegMask::C),
                w_live_c[s],
                if in_reg == Some(RegLoc::C) { 0 } else { 1 },
            ),
            (
                RegLoc::E,
                can_use_e
                    && !blocked_e[s]
                    && is_profitable_for_reg(s, RegLoc::E, c.uses, c.live_e, w_live_e[s])
                    && !used.intersects(RegMask::E),
                w_live_e[s],
                if in_reg == Some(RegLoc::E) { 0 } else { 3 },
            ),
            (
                RegLoc::D,
                can_use_d
                    && !blocked_d[s]
                    && is_profitable_for_reg(s, RegLoc::D, c.uses, c.live_d, w_live_d[s])
                    && !used.intersects(RegMask::D),
                w_live_d[s],
                if in_reg == Some(RegLoc::D) { 0 } else { 4 },
            ),
        ];
        order
            .into_iter()
            .filter(|&(_, ok, _, _)| ok)
            .min_by_key(|&(_, _, lc, prio)| (lc, prio))
            .map(|(reg, _, _, _)| reg)
    };

    for (ci, &c) in cands.iter().enumerate() {
        let s = c.slot as usize;
        let used = neighbors_use_mask(s, &slot_regs);
        match c.sz {
            1 => {
                let yield_b = !countdown_slots.contains(&c.slot)
                    && cands[ci + 1..].iter().any(|nc| {
                        let ns = nc.slot as usize;
                        nc.sz == 1
                            && countdown_slots.contains(&nc.slot)
                            && adj[s].contains(&ns)
                            && can_use_b
                            && !blocked_b[ns]
                            && is_profitable_for_reg(
                                ns,
                                RegLoc::B,
                                nc.uses,
                                nc.live_b,
                                w_live_b[ns],
                            )
                            && !neighbors_use_mask(ns, &slot_regs).intersects(RegMask::B)
                    });
                let mut tried = used;
                while let Some(reg) = pick_u8_reg(&c, tried, yield_b) {
                    // Do not let a single long-lived `u8` local starve 2+ mutually non-interfering
                    // `u8` neighbors that have no alternative register and whose combined score
                    // exceeds `c.score` (e.g. an outer OSR IV stealing `B` from inner loop temps
                    // once an extern's clobbers are narrowed).
                    let mut starved = false;
                    if !countdown_slots.contains(&c.slot) {
                        let mut sim_regs = slot_regs.clone();
                        let mut starved_score = 0isize;
                        let mut starved_count = 0usize;
                        for &nc in &cands[ci + 1..] {
                            if nc.sz != 1 || !adj[s].contains(&(nc.slot as usize)) {
                                continue;
                            }
                            let ns = nc.slot as usize;
                            let nused = neighbors_use_mask(ns, &sim_regs);
                            let can_use_reg = match reg {
                                RegLoc::B => {
                                    can_use_b
                                        && !blocked_b[ns]
                                        && is_profitable_for_reg(
                                            ns,
                                            RegLoc::B,
                                            nc.uses,
                                            nc.live_b,
                                            w_live_b[ns],
                                        )
                                }
                                RegLoc::C => {
                                    can_use_c
                                        && !blocked_c[ns]
                                        && is_profitable_for_reg(
                                            ns,
                                            RegLoc::C,
                                            nc.uses,
                                            nc.live_c,
                                            w_live_c[ns],
                                        )
                                }
                                RegLoc::D => {
                                    can_use_d
                                        && !blocked_d[ns]
                                        && is_profitable_for_reg(
                                            ns,
                                            RegLoc::D,
                                            nc.uses,
                                            nc.live_d,
                                            w_live_d[ns],
                                        )
                                }
                                RegLoc::E => {
                                    can_use_e
                                        && !blocked_e[ns]
                                        && is_profitable_for_reg(
                                            ns,
                                            RegLoc::E,
                                            nc.uses,
                                            nc.live_e,
                                            w_live_e[ns],
                                        )
                                }
                                _ => false,
                            };
                            if !can_use_reg || nused.intersects(reg.mask()) {
                                continue;
                            }
                            // Only count neighbors that would actually be spilled without `reg`.
                            if let Some(alt_reg) = pick_u8_reg(&nc, nused.union(reg.mask()), false)
                            {
                                sim_regs.insert(nc.slot, alt_reg);
                                continue;
                            }
                            sim_regs.insert(nc.slot, reg);
                            starved_score += nc.score;
                            starved_count += 1;
                        }
                        if starved_count >= 2 && starved_score > c.score {
                            starved = true;
                        }
                    }
                    if !starved {
                        slot_regs.insert(c.slot, reg);
                        break;
                    }
                    tried = tried.union(reg.mask());
                }
            }
            2 => {
                let ok_bc = can_use_b
                    && can_use_c
                    && !blocked_b[s]
                    && !blocked_c[s]
                    && is_profitable_for_reg(s, RegLoc::BC, c.uses, c.live_bc, w_live_bc[s])
                    && !used.intersects(RegMask::BC);
                let ok_de = can_use_d
                    && can_use_e
                    && !blocked_d[s]
                    && !blocked_e[s]
                    && is_profitable_for_reg(s, RegLoc::DE, c.uses, c.live_de, w_live_de[s])
                    && !used.intersects(RegMask::DE);
                // Prefer `DE` for param 1 (arrives in `DE` with zero entry copy) or when `BC` is
                // unavailable / has more call clobbers.
                let prefer_de = ok_de
                    && (!ok_bc
                        || (reg_p1 && s == 1 && c.live_de <= c.live_bc)
                        || c.live_de < c.live_bc);
                let mut allocated_de = false;
                if prefer_de {
                    // Do not let one `u16` (`DE`) candidate starve two interfering `u8` loop locals
                    // whose combined savings exceed the single `DE` allocation.
                    let mut sim_regs = slot_regs.clone();
                    let mut u8_score_sum = 0isize;
                    let mut u8_count = 0usize;
                    for &nc in &cands[ci + 1..] {
                        if nc.sz != 1 || !adj[s].contains(&(nc.slot as usize)) {
                            continue;
                        }
                        let ns = nc.slot as usize;
                        let nused = neighbors_use_mask(ns, &sim_regs);
                        let ok_e = can_use_e
                            && !blocked_e[ns]
                            && is_profitable(ns, nc.uses, nc.live_e, w_live_e[ns])
                            && !nused.intersects(RegMask::E);
                        let ok_d = can_use_d
                            && !blocked_d[ns]
                            && is_profitable(ns, nc.uses, nc.live_d, w_live_d[ns])
                            && !nused.intersects(RegMask::D);
                        let npick = match (ok_e, ok_d) {
                            (true, true) => {
                                if nc.live_d < nc.live_e {
                                    Some(RegLoc::D)
                                } else {
                                    Some(RegLoc::E)
                                }
                            }
                            (true, false) => Some(RegLoc::E),
                            (false, true) => Some(RegLoc::D),
                            (false, false) => None,
                        };
                        if let Some(nreg) = npick {
                            sim_regs.insert(nc.slot, nreg);
                            u8_score_sum += nc.score;
                            u8_count += 1;
                            if u8_count >= 2 {
                                break;
                            }
                        }
                    }
                    if !(u8_count >= 2 && u8_score_sum > c.score) {
                        slot_regs.insert(c.slot, RegLoc::DE);
                        allocated_de = true;
                    }
                }
                if !allocated_de && ok_bc {
                    // Do not let one `u16` (`BC`) candidate starve two interfering `u8` loop locals
                    // whose combined savings exceed the single `BC` allocation.
                    let mut sim_regs = slot_regs.clone();
                    let mut u8_score_sum = 0isize;
                    let mut u8_count = 0usize;
                    for &nc in &cands[ci + 1..] {
                        if nc.sz != 1 || !adj[s].contains(&(nc.slot as usize)) {
                            continue;
                        }
                        let ns = nc.slot as usize;
                        let nused = neighbors_use_mask(ns, &sim_regs);
                        let ok_c = can_use_c
                            && !blocked_c[ns]
                            && is_profitable(ns, nc.uses, nc.live_c, w_live_c[ns])
                            && !nused.intersects(RegMask::C);
                        let ok_b = can_use_b
                            && !blocked_b[ns]
                            && is_profitable(ns, nc.uses, nc.live_b, w_live_b[ns])
                            && !nused.intersects(RegMask::B);
                        let npick = match (ok_c, ok_b) {
                            (true, true) => {
                                if nc.live_b < nc.live_c {
                                    Some(RegLoc::B)
                                } else {
                                    Some(RegLoc::C)
                                }
                            }
                            (true, false) => Some(RegLoc::C),
                            (false, true) => Some(RegLoc::B),
                            (false, false) => None,
                        };
                        if let Some(nreg) = npick {
                            sim_regs.insert(nc.slot, nreg);
                            u8_score_sum += nc.score;
                            u8_count += 1;
                        }
                    }
                    if !(u8_count >= 2 && u8_score_sum > c.score) {
                        slot_regs.insert(c.slot, RegLoc::BC);
                    } else if ok_de {
                        slot_regs.insert(c.slot, RegLoc::DE);
                    }
                }
            }
            _ => {}
        }
    }

    // Compute per-call-site live register mask from exact live slot sets.
    let mut call_live_masks: HashMap<(usize, usize), RegMask> = HashMap::new();
    for (site, live_slots) in call_live_slots {
        let mut mask = RegMask::NONE;
        for s in live_slots {
            if let Some(&reg) = slot_regs.get(&(s as SlotId)) {
                mask = mask.union(reg.mask());
            }
        }
        if mask != RegMask::NONE {
            call_live_masks.insert(site, mask);
        }
    }

    FnRegAlloc {
        slot_regs,
        call_live_masks,
    }
}

#[cfg(test)]
mod tests;
