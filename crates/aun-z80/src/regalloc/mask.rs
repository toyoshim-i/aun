//! 16-bit Z80 register bitmask, local register locations, and symmetric FFI/inline-asm clobbers.

use aun_ir::*;
use std::collections::HashMap;

/// Bitmask of Z80 registers tracked for local allocation, WPO-IPRA, and shadow-register ISR saving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RegMask(pub u16);

impl RegMask {
    pub const NONE: Self = Self(0);
    // Main register file (bits 0..=8)
    pub const B: Self = Self(1 << 0);
    pub const C: Self = Self(1 << 1);
    pub const BC: Self = Self(Self::B.0 | Self::C.0);
    pub const IX: Self = Self(1 << 2);
    pub const D: Self = Self(1 << 3);
    pub const E: Self = Self(1 << 4);
    pub const DE: Self = Self(Self::D.0 | Self::E.0);
    pub const A: Self = Self(1 << 5);
    pub const H: Self = Self(1 << 6);
    pub const L: Self = Self(1 << 7);
    pub const HL: Self = Self(Self::H.0 | Self::L.0);
    pub const IY: Self = Self(1 << 8);
    // Alternate / shadow register file (bits 9..=15)
    pub const A_ALT: Self = Self(1 << 9);
    pub const B_ALT: Self = Self(1 << 10);
    pub const C_ALT: Self = Self(1 << 11);
    pub const BC_ALT: Self = Self(Self::B_ALT.0 | Self::C_ALT.0);
    pub const D_ALT: Self = Self(1 << 12);
    pub const E_ALT: Self = Self(1 << 13);
    pub const DE_ALT: Self = Self(Self::D_ALT.0 | Self::E_ALT.0);
    pub const H_ALT: Self = Self(1 << 14);
    pub const L_ALT: Self = Self(1 << 15);
    pub const HL_ALT: Self = Self(Self::H_ALT.0 | Self::L_ALT.0);

    pub const SHADOW_AF: Self = Self::A_ALT;
    pub const SHADOW_GPR: Self = Self(Self::BC_ALT.0 | Self::DE_ALT.0 | Self::HL_ALT.0);
    pub const SHADOW_ALL: Self = Self(Self::SHADOW_AF.0 | Self::SHADOW_GPR.0);
    pub const MAIN_CALLER_SAVED: Self = Self(Self::A.0 | Self::BC.0 | Self::DE.0 | Self::HL.0);
    pub const ALL: Self = Self(0xFFFF);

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

/// Parses a Z80 register name (main or alternate/shadow) into its [`RegMask`].
pub(crate) fn parse_reg_mask(reg: &str) -> RegMask {
    match reg.to_ascii_lowercase().as_str() {
        "a" | "af" => RegMask::A,
        "b" => RegMask::B,
        "c" => RegMask::C,
        "bc" => RegMask::BC,
        "d" => RegMask::D,
        "e" => RegMask::E,
        "de" => RegMask::DE,
        "h" => RegMask::H,
        "l" => RegMask::L,
        "hl" => RegMask::HL,
        "dehl" | "hlde" => RegMask::DE.union(RegMask::HL),
        "ix" | "ixh" | "ixl" => RegMask::IX,
        "iy" | "iyh" | "iyl" => RegMask::IY,
        "a'" | "f'" | "af'" => RegMask::SHADOW_AF,
        "b'" => RegMask::B_ALT,
        "c'" => RegMask::C_ALT,
        "bc'" => RegMask::BC_ALT,
        "d'" => RegMask::D_ALT,
        "e'" => RegMask::E_ALT,
        "de'" => RegMask::DE_ALT,
        "h'" => RegMask::H_ALT,
        "l'" => RegMask::L_ALT,
        "hl'" => RegMask::HL_ALT,
        "all" => RegMask::ALL,
        _ => RegMask::NONE,
    }
}

/// Returns the mask of tracked registers read as args, clobbered, or returned by `ef`.
///
/// Strictly symmetric `clobbers(...)` semantics:
/// - `Some(cs)`: exact listed clobbers (no implicit shadow clobbers).
/// - `None`: conservative caller-saved main (`AF, BC, DE, HL`) plus all shadow registers (`SHADOW_ALL`).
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
            mask = mask
                .union(RegMask::MAIN_CALLER_SAVED)
                .union(RegMask::SHADOW_ALL);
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
            mask = mask
                .union(RegMask::MAIN_CALLER_SAVED)
                .union(RegMask::SHADOW_ALL);
        }
    }
    if let Some((_, r)) = &sig.ret {
        mask = mask.union(parse_reg_mask(r));
    }
    mask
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
///   templates (`nop` / `di` / `ei` / `halt`, #749); otherwise conservative fallback
///   (`MAIN_CALLER_SAVED | IX | IY | SHADOW_ALL`).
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
        None => {
            return RegMask::MAIN_CALLER_SAVED
                .union(RegMask::IX)
                .union(RegMask::IY)
                .union(RegMask::SHADOW_ALL);
        }
    };
    let mut m = RegMask::NONE;
    for r in cs
        .iter()
        .map(String::as_str)
        .chain(inputs.iter().map(|(r, _, _)| r.as_str()))
        .chain(outputs.iter().map(|(r, _, _)| r.as_str()))
        .chain(dst.iter().map(|(r, _, _)| r.as_str()))
    {
        m = m.union(parse_reg_mask(r));
    }
    // Pair outputs in `state_pool.rs` may fall back to `pop de` for indirect addresses.
    if outputs.iter().any(|(r, _, _)| {
        matches!(
            r.to_ascii_lowercase().as_str(),
            "hl" | "de" | "bc" | "ix" | "iy" | "hlde" | "dehl"
        )
    }) {
        m = m.union(RegMask::DE);
    }
    m
}
