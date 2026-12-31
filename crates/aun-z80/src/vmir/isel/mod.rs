//! Address-independent MIR -> [`VmirFunction`] instruction selection (Phase 4.4.3d).
//!
//! Lowers eligible scalar/pointer/loop/call Aun MIR functions directly to virtual-register
//! [`VmirFunction`] without premature concrete RAM addresses:
//! - Non-escaping 1-byte and 2-byte `LocalSlot`s map directly to persistent [`VReg`]s with
//!   optional `home_slot`s, so values fitting in main + opt-in shadow registers consume **0 bytes**
//!   of *Uchiguri* RAM.
//! - Global addresses stay symbolic (`__aun_vmir_g{gid}`) and constant `FieldAddr`/`IndexAddr`
//!   offsets fold into direct `LoadMem8`/`StoreMem8`/`LoadMem16`/`StoreMem16`.
//! - `Cmp` + `Terminator::Branch` fuses into Z80 flag branches, and countdown `u8` loop latches
//!   fuse directly into `VmirTerm::Djnz`.
//! - Unsupported MIR constructs cleanly return `None` so callers fall back to legacy codegen.

mod arith;
mod control;
mod hsm;
mod inst;
mod mul_div;
pub(crate) mod rot1;
mod special;
mod wide32;

pub(crate) use control::program_uses_cmp_s16_helper;

use wide32::{is_scalar_32, parse_z80_pair32_locs};

use super::liveness::pack_live_frame_slots;
use super::regalloc::{RegAllocConfig, RegAllocStats};
use super::shadow_bank::{ShadowSwitchStats, allocate_and_switch};
use super::*;
use crate::analysis::{FnAnalysis, z80_sym};
use crate::regalloc::RegLoc;
use aun_ir::*;
use std::collections::{HashMap, HashSet};

/// A fully register-allocated, bank-switched VMIR function with post-regalloc *Uchiguri* frame
/// offsets and exact 16-bit WPO-IPRA clobber mask.
#[derive(Debug, Clone)]
pub struct VmirCompiledFn {
    pub vmir: VmirFunction,
    pub slot_offsets: HashMap<FrameSlotId, u16>,
    pub frame_bytes: u16,
    pub clobber_mask: RegMask,
}

/// Options controlling MIR -> VMIR instruction selection (bounds/overflow/transition checks,
/// SMC self-drop metadata, HSM overlay boundaries, and `OptGoal::Size` helper outlining).
#[derive(Debug, Clone, Copy)]
pub struct VmirIselOpts<'a> {
    pub check_bounds: bool,
    pub check_overflow: bool,
    pub check_transitions: bool,
    pub check_asserts: bool,
    pub check_range: bool,
    pub check_bank: bool,
    pub smc_self_dropped: &'a HashSet<(u32, String)>,
    pub machine_has_boundaries: &'a [bool],
    pub use_memzero_helper: bool,
    pub use_cmp_s16_helper: bool,
    pub swap_callee_clobbers: Option<RegMask>,
    pub static_global_addrs: Option<&'a HashMap<u32, u16>>,
}

fn default_machine_has_boundaries(program: &IrProgram) -> Vec<bool> {
    program
        .machines
        .iter()
        .map(|m| {
            m.states
                .iter()
                .any(|s| s.swap_boundary || s.overlay_slot.is_some())
        })
        .collect()
}

/// Lowers `func` from MIR to VMIR, runs unified allocation + lazy shadow mode switching, and packs
/// surviving live frame slots. Returns `Ok(None)` if `func` uses constructs outside the VMIR subset.
#[allow(clippy::too_many_arguments)]
pub fn compile_mir_fn_via_vmir(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    all_fns: &[FnAnalysis],
    fn_clobbers: &[RegMask],
    cfg: &RegAllocConfig,
    check_bounds: bool,
    check_overflow: bool,
) -> Result<Option<(VmirCompiledFn, RegAllocStats, ShadowSwitchStats)>, String> {
    let empty_smc = HashSet::new();
    let machine_has_boundaries = default_machine_has_boundaries(program);
    let isel_opts = VmirIselOpts {
        check_bounds,
        check_overflow,
        check_transitions: check_bounds,
        check_asserts: check_bounds,
        check_range: check_bounds,
        check_bank: check_bounds,
        smc_self_dropped: &empty_smc,
        machine_has_boundaries: &machine_has_boundaries,
        use_memzero_helper: false,
        use_cmp_s16_helper: false,
        swap_callee_clobbers: None,
        static_global_addrs: None,
    };
    compile_mir_fn_via_vmir_with_opts(program, func, fa, all_fns, fn_clobbers, cfg, isel_opts)
}

/// Same as [`compile_mir_fn_via_vmir`], accepting full [`VmirIselOpts`] (HSM boundaries,
/// SMC self-drop info, transition-check policy, and `memzero` helper outlining).
#[allow(clippy::too_many_arguments)]
pub fn compile_mir_fn_via_vmir_with_opts(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    all_fns: &[FnAnalysis],
    fn_clobbers: &[RegMask],
    cfg: &RegAllocConfig,
    isel_opts: VmirIselOpts<'_>,
) -> Result<Option<(VmirCompiledFn, RegAllocStats, ShadowSwitchStats)>, String> {
    let can_use_index = cfg.has_index_regs && !(cfg.reserved_ix && cfg.reserved_iy);
    let can_use_iy = cfg.has_index_regs
        && !cfg.reserved_iy
        && !program
            .target
            .as_ref()
            .is_some_and(|t| t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case("iy")));
    for bb in &func.blocks {
        for inst in &bb.insts {
            if matches!(inst, IrInst::PortBitIn { .. } | IrInst::PortBitOut { .. }) {
                return Err("io_bit_in/io_bit_out is not supported on Z80 targets".to_string());
            }
        }
    }
    if fa.uses_ix_static_fast_entry(isel_opts.check_bounds)
        && (!cfg.has_index_regs || cfg.reserved_ix)
    {
        return Ok(None);
    }
    let Some(mut vmir) = lower_mir_to_vmir_inner(
        program,
        func,
        fa,
        all_fns,
        fn_clobbers,
        isel_opts,
        can_use_index,
        can_use_iy,
        cfg.save_ix_if_used,
    ) else {
        return Ok(None);
    };
    let size_mode = program.fn_opt_goal(func.id) == OptGoal::Size && func.cycle_budget.is_none();
    super::opt::optimize_vmir_pre_alloc(&mut vmir, size_mode);
    let (alloc_stats, switch_stats) = allocate_and_switch(&mut vmir, cfg)?;
    let (slot_offsets, frame_bytes) = pack_live_frame_slots(&vmir);
    let clobber_mask = vmir.clobber_mask;
    Ok(Some((
        VmirCompiledFn {
            vmir,
            slot_offsets,
            frame_bytes,
            clobber_mask,
        },
        alloc_stats,
        switch_stats,
    )))
}

fn is_scalar_1_or_2(program: &IrProgram, ty: &IrType) -> Option<VRegWidth> {
    match ty {
        IrType::Bool
        | IrType::Int(IntType::U8 | IntType::I8)
        | IrType::Fixed {
            base: IntType::U8 | IntType::I8,
            ..
        }
        | IrType::Handle(_) => Some(VRegWidth::W8),
        IrType::Int(IntType::U16 | IntType::I16)
        | IrType::Fixed {
            base: IntType::U16 | IntType::I16,
            ..
        }
        | IrType::Ref { .. }
        | IrType::VolatileRef { .. }
        | IrType::FnPtr(_) => Some(VRegWidth::W16),
        IrType::Enum { .. } => match program.type_size(ty) {
            1 => Some(VRegWidth::W8),
            2 => Some(VRegWidth::W16),
            _ => None,
        },
        _ => None,
    }
}

fn is_signed_int(ty: &IrType) -> bool {
    matches!(
        ty,
        IrType::Int(IntType::I8 | IntType::I16 | IntType::I32)
            | IrType::Fixed {
                base: IntType::I8 | IntType::I16 | IntType::I32,
                ..
            }
    )
}

/// Maps a function's WPO-ABI register parameter slot index to its incoming [`PhysLoc`].
fn abi_param_loc(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    param_idx: usize,
) -> Option<PhysLoc> {
    let sz = program.type_size(&func.locals[param_idx].ty);
    if fa.ix_in_reg && fa.ix_param_slot == Some(param_idx as SlotId) && sz == 2 {
        return Some(PhysLoc::Reg16(PhysReg16::IX));
    }
    if param_idx == 0 {
        return match sz {
            1 => Some(PhysLoc::Reg8(PhysReg8::A)),
            2 => Some(PhysLoc::Reg16(PhysReg16::HL)),
            _ => None,
        };
    }
    if param_idx == 1 && fa.uses_reg_param1 {
        return match sz {
            1 => Some(PhysLoc::Reg8(PhysReg8::E)),
            2 => Some(PhysLoc::Reg16(PhysReg16::DE)),
            _ => None,
        };
    }
    if param_idx == 2 && fa.uses_reg_param2 {
        return match sz {
            1 => Some(PhysLoc::Reg8(PhysReg8::C)),
            2 => Some(PhysLoc::Reg16(PhysReg16::BC)),
            _ => None,
        };
    }
    for &(idx, reg) in &fa.extra_reg_params {
        if idx == param_idx && sz == 1 {
            return Some(match reg {
                RegLoc::B => PhysLoc::Reg8(PhysReg8::B),
                RegLoc::C => PhysLoc::Reg8(PhysReg8::C),
                RegLoc::D => PhysLoc::Reg8(PhysReg8::D),
                RegLoc::E => PhysLoc::Reg8(PhysReg8::E),
                _ => return None,
            });
        }
    }
    None
}

fn abi_ret_loc(program: &IrProgram, ret_ty: &IrType) -> Option<Option<PhysLoc>> {
    if matches!(ret_ty, IrType::Unit | IrType::Never) {
        return Some(None);
    }
    match is_scalar_1_or_2(program, ret_ty)? {
        VRegWidth::W8 => Some(Some(PhysLoc::Reg8(PhysReg8::A))),
        VRegWidth::W16 => Some(Some(PhysLoc::Reg16(PhysReg16::HL))),
    }
}

#[derive(Debug, Clone, Copy)]
enum ConstSlicePtr {
    Global(u32, i16),
    Addr(u16),
    Frame(FrameSlotId, i16),
}

#[derive(Debug, Clone)]
enum ValBinding {
    VReg(VReg),
    Const8(u8),
    Const16(u16),
    GlobalAddr(u32, i16),
    FrameAddr(FrameSlotId, i16),
    /// Non-escaping scalar local slot address (`AddrLocal`) consumed only by non-volatile
    /// same-type `LoadPtr`/`StorePtr`, lowered via `slot_vreg` without RAM pinning.
    LocalSlotAddr(SlotId),
    /// Direct function address from `IrInst::AddrFn` (devirtualizes `CallIndirect` or
    /// materializes via `Const16(SymExpr::Sym(fn_sym))`).
    FnAddr(u32),
    /// Lazy `(ix+d)` / `(iy+d)` struct/array field address (materializes via `Inc16`/`Add16`
    /// if used as a plain pointer value, or folds into `LoadInd*`/`StoreInd*` if dereferenced).
    IndexedPtr(VReg, i8),
    /// 32-bit scalar or 4-byte slice split into `(lo16, hi16)` virtual registers.
    /// For `Slice`/`ConstSlice`, `lo16` is the pointer and `hi16` is the length.
    Pair32(VReg, VReg),
    /// Lazy 32-bit constant.
    Const32(u32),
    /// Lazy constant 4-byte slice `(ptr, len)`.
    ConstSlice(ConstSlicePtr, u16),
}

struct Ldi8HoistPlan {
    v_hdr: VBlockId,
    v_pre: VBlockId,
    outer_body: std::collections::BTreeSet<BlockId>,
    pre_block: VmirBlock,
}

enum Ldi8BclSite {
    HoistedIy { lbl: String, iy_v: VReg },
    ConstCount { lbl: String, count: u16 },
}

struct IselCtx<'a> {
    program: &'a IrProgram,
    func: &'a IrFunction,
    fa: &'a FnAnalysis,
    all_fns: &'a [FnAnalysis],
    fn_clobbers: &'a [RegMask],
    check_bounds: bool,
    check_overflow: bool,
    pub(super) check_transitions: bool,
    pub(super) check_asserts: bool,
    pub(super) check_range: bool,
    pub(super) check_bank: bool,
    pub(super) smc_self_dropped: &'a HashSet<(u32, String)>,
    pub(super) machine_has_boundaries: &'a [bool],
    pub(super) use_memzero_helper: bool,
    pub(super) use_cmp_s16_helper: bool,
    pub(super) swap_callee_clobbers_cache: Option<RegMask>,
    pub(super) static_global_addrs: Option<&'a HashMap<u32, u16>>,
    can_use_index: bool,
    can_use_iy: bool,
    pub(super) ix_entry_vreg: Option<VReg>,
    pub(super) ix_hoisted_index_vals: HashSet<ValueId>,
    vmir: VmirFunction,
    /// Non-escaping 1B/2B local slots mapped directly to persistent virtual registers.
    slot_vreg: HashMap<SlotId, VReg>,
    /// Non-escaping 4B local slots mapped directly to persistent `(lo16, hi16)` virtual registers.
    slot_vreg32: HashMap<SlotId, (VReg, VReg)>,
    /// Slots written at most once (immutable locals / params) can be read directly without a copy.
    immutable_slots: HashSet<SlotId>,
    /// Escaped or aggregate local slots backed by pinned abstract frame slots.
    slot_frame: HashMap<SlotId, FrameSlotId>,
    /// MIR `ValueId` -> current binding (materialized lazily when constant/address).
    vals: HashMap<ValueId, ValBinding>,
    /// MIR `ValueId` -> width (for 1B/2B values).
    val_width: HashMap<ValueId, VRegWidth>,
    /// 32-bit values known to fit in `u8` (for inline 8-iteration `u16 * u8 -> u32` loop).
    u8_bounded32: HashSet<ValueId>,
    /// 32-bit values known to fit in `u16` (for fast `__aun_mulu16_32`).
    u16_bounded32: HashSet<ValueId>,
    /// 32-bit values known to fit in `i16` (for fast `__aun_muls16_32`).
    i16_bounded32: HashSet<ValueId>,
    /// MIR `BlockId` -> `VBlockId`.
    bb_map: HashMap<BlockId, VBlockId>,
    /// Number of MIR uses per `ValueId` (for branch-compare & djnz fusion).
    use_counts: HashMap<ValueId, usize>,
    /// `ValueId`s whose `LoadLocal` can bind directly to the local's persistent `VReg`(s) with
    /// zero copy because all transitive uses finish within the same block before any
    /// subsequent `StoreLocal` to that slot.
    direct_load_vals: HashSet<ValueId>,
    /// Memory-passed non-escaping 1B/2B parameters `(slot, pinned_frame_slot, vreg)` loaded at `bb0`.
    mem_param_slots: Vec<(SlotId, FrameSlotId, VReg)>,
    /// Memory-passed non-escaping 4B parameters `(slot, pinned_frame_slot, (lo16, hi16))` loaded at `bb0`.
    mem_param_slots32: Vec<(SlotId, FrameSlotId, (VReg, VReg))>,
    /// Next synthetic block ID for multi-block lowerings (e.g. `Switch`, saturating ops, shifts).
    next_vbid: u32,
    /// Currently lowered MIR block index / ID and instruction index (for lockstep IX & in-place inc).
    cur_mir_bb_idx: usize,
    cur_mir_bb_id: BlockId,
    cur_mir_inst_idx: usize,
    /// Active block ID while lowering a MIR block (changes when `split_cur_block` splits mid-block).
    cur_vbid: VBlockId,
    /// First flushed chunk of the currently lowered MIR block (preserved at `lowered[bi]`).
    cur_first_block: Option<VmirBlock>,
    /// Additional synthetic blocks generated during mid-block or terminator lowering.
    extra_blocks: Vec<VmirBlock>,
    /// Most recent dynamic port register `C` emitted in the current VMIR block (#936).
    pub(super) last_port_c: Option<(VBlockId, usize, ValueId, VReg)>,
    /// Policy for lowering general signed 16-bit compares via `__aun_cmp_s16` (#546).
    pub(super) cmp_s16_mode: control::CmpS16Mode,
    /// MIR blocks belonging to a natural loop (used by `CmpS16Mode::ColdBlocksOnly`).
    pub(super) loop_bbs: HashSet<BlockId>,
    /// Fused `u8` 1-bit rotates (`dst -> (src, is_right)`) detected by `rot1` (#827).
    pub(super) rot1_u8: HashMap<ValueId, (ValueId, bool)>,
    /// Fused carry-wrap branches (`cmp_dst -> want_carry`) immediately after `rot1_u8` (#827).
    pub(super) rot1_carry_branch: HashMap<ValueId, bool>,
    /// MIR instructions `(bb_idx, inst_idx)` already fused into an earlier instruction (e.g. `#151` div+rem).
    pub(super) skip_mir_insts: HashSet<(usize, usize)>,
}

/// Lowers `func` from MIR to an unallocated [`VmirFunction`], returning `None` if `func` uses
/// constructs outside the supported VMIR subset.
pub fn lower_mir_to_vmir(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    all_fns: &[FnAnalysis],
    fn_clobbers: &[RegMask],
    check_bounds: bool,
    check_overflow: bool,
) -> Option<VmirFunction> {
    lower_mir_to_vmir_with_index(
        program,
        func,
        fa,
        all_fns,
        fn_clobbers,
        check_bounds,
        check_overflow,
        true,
    )
}

fn slot_is_read(func: &IrFunction, target: SlotId) -> bool {
    func.blocks.iter().any(|bb| {
        bb.insts.iter().any(|i| {
            matches!(
                i,
                IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. }
                    if *slot == target
            )
        })
    })
}

/// Builds a pure-VMIR `abs(v: i16) -> i16` leaf (`bit 7, h; ret z; xor a; sub l; ld l, a;
/// sbc a, a; sub h; ld h, a; ret`) with 0B RAM and exact `A | HL` clobbers.
fn build_abs_i16_leaf_vmir(func: &IrFunction) -> VmirFunction {
    let sym = z80_sym(&func.name);
    let mut vmir = VmirFunction::new(func.id, func.name.clone(), sym);
    let r_hl = PhysLoc::Reg16(PhysReg16::HL);
    let r_h = PhysLoc::Reg8(PhysReg8::H);
    let r_l = PhysLoc::Reg8(PhysReg8::L);
    let r_a = PhysLoc::Reg8(PhysReg8::A);

    let v_in = vmir.new_vreg(RegClass::Fixed16(PhysReg16::HL));
    vmir.entry_params.push((v_in, r_hl));

    let h = vmir.new_vreg_with_hint(RegClass::Gpr8, r_h);
    let l = vmir.new_vreg_with_hint(RegClass::Gpr8, r_l);
    let out_pos = vmir.new_vreg_with_hint(RegClass::Gpr16, r_hl);

    let a0 = vmir.new_vreg_with_hint(RegClass::Acc8, r_a);
    let a1 = vmir.new_vreg_with_hint(RegClass::Acc8, r_a);
    let l2 = vmir.new_vreg_with_hint(RegClass::Gpr8, r_l);
    let a2 = vmir.new_vreg_with_hint(RegClass::Acc8, r_a);
    let a3 = vmir.new_vreg_with_hint(RegClass::Acc8, r_a);
    let h2 = vmir.new_vreg_with_hint(RegClass::Gpr8, r_h);
    let out = vmir.new_vreg_with_hint(RegClass::Gpr16, r_hl);

    let bb0 = VBlockId(0);
    let bb1_ret = VBlockId(1);
    let bb2_neg = VBlockId(2);

    vmir.blocks = vec![
        VmirBlock {
            id: bb0,
            label: None,
            insts: vec![
                VmirInst::PairSplit {
                    hi: h,
                    lo: l,
                    src: v_in,
                },
                VmirInst::Bit {
                    bit: 7,
                    target: VOp8::VReg(h),
                },
            ],
            term: VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: bb1_ret,
                else_bb: bb2_neg,
            },
        },
        VmirBlock {
            id: bb1_ret,
            label: None,
            insts: vec![VmirInst::PairJoin {
                dst: out_pos,
                hi: h,
                lo: l,
            }],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(out_pos, r_hl)],
            },
        },
        VmirBlock {
            id: bb2_neg,
            label: None,
            insts: vec![
                VmirInst::Const8 { dst: a0, val: 0 },
                VmirInst::Alu8 {
                    op: AluOp8::Sub,
                    dst: Some(a1),
                    lhs: a0,
                    rhs: VOp8::VReg(l),
                },
                VmirInst::Mov8 { dst: l2, src: a1 },
                VmirInst::Alu8 {
                    op: AluOp8::Sbc,
                    dst: Some(a2),
                    lhs: a1,
                    rhs: VOp8::VReg(a1),
                },
                VmirInst::Alu8 {
                    op: AluOp8::Sub,
                    dst: Some(a3),
                    lhs: a2,
                    rhs: VOp8::VReg(h),
                },
                VmirInst::Mov8 { dst: h2, src: a3 },
                VmirInst::PairJoin {
                    dst: out,
                    hi: h2,
                    lo: l2,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(out, r_hl)],
            },
        },
    ];
    vmir
}

#[allow(clippy::too_many_arguments)]
pub fn lower_mir_to_vmir_with_index(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    all_fns: &[FnAnalysis],
    fn_clobbers: &[RegMask],
    check_bounds: bool,
    check_overflow: bool,
    can_use_index: bool,
) -> Option<VmirFunction> {
    let empty_smc = HashSet::new();
    let machine_has_boundaries = default_machine_has_boundaries(program);
    let isel_opts = VmirIselOpts {
        check_bounds,
        check_overflow,
        check_transitions: check_bounds,
        check_asserts: check_bounds,
        check_range: check_bounds,
        check_bank: check_bounds,
        smc_self_dropped: &empty_smc,
        machine_has_boundaries: &machine_has_boundaries,
        use_memzero_helper: false,
        use_cmp_s16_helper: false,
        swap_callee_clobbers: None,
        static_global_addrs: None,
    };
    lower_mir_to_vmir_with_opts(
        program,
        func,
        fa,
        all_fns,
        fn_clobbers,
        isel_opts,
        can_use_index,
        fa.save_ix,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn lower_mir_to_vmir_with_opts(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    all_fns: &[FnAnalysis],
    fn_clobbers: &[RegMask],
    isel_opts: VmirIselOpts<'_>,
    can_use_index: bool,
    save_ix_if_used: bool,
) -> Option<VmirFunction> {
    let can_use_iy = can_use_index
        && !program
            .target
            .as_ref()
            .is_some_and(|t| t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case("iy")));
    lower_mir_to_vmir_inner(
        program,
        func,
        fa,
        all_fns,
        fn_clobbers,
        isel_opts,
        can_use_index,
        can_use_iy,
        save_ix_if_used,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_mir_to_vmir_inner(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    all_fns: &[FnAnalysis],
    fn_clobbers: &[RegMask],
    isel_opts: VmirIselOpts<'_>,
    can_use_index: bool,
    can_use_iy: bool,
    save_ix_if_used: bool,
) -> Option<VmirFunction> {
    if func.is_test || func.blocks.is_empty() {
        return None;
    }

    if fa.is_abs_i16_leaf
        && func.param_count == 1
        && func.fixed_abi_stack_params.is_empty()
        && func.interrupt_source.is_none()
    {
        return Some(build_abs_i16_leaf_vmir(func));
    }

    let has_fixed_stack_params = !func.fixed_abi_stack_params.is_empty();
    let use_ix_fast_entry = fa.uses_ix_static_fast_entry(isel_opts.check_bounds);
    if use_ix_fast_entry && (!can_use_index || has_fixed_stack_params) {
        return None;
    }

    if !is_scalar_32(program, &func.ret_ty) {
        let _ = abi_ret_loc(program, &func.ret_ty)?;
    }

    let sym = z80_sym(&func.name);
    let mut vmir = VmirFunction::new(func.id, func.name.clone(), sym);
    vmir.size_mode = program.fn_opt_goal(func.id) == OptGoal::Size && func.cycle_budget.is_none();
    if func.interrupt_source.is_some() {
        vmir.is_isr = true;
    }
    if has_fixed_stack_params {
        vmir.fixed_stack_prologue = Some(VmirFixedStackPrologue {
            spill_p0: slot_is_read(func, 0),
            spill_p1: fa.uses_reg_param1 && slot_is_read(func, 1),
        });
        let mut extra = RegMask::A.union(RegMask::HL).union(RegMask::BC);
        if (func.param_count > 0
            && !func.fixed_abi_stack_params.contains(&0)
            && program.type_size(&func.locals[0].ty) == 4)
            || (fa.uses_reg_param1
                && func.param_count > 1
                && !func.fixed_abi_stack_params.contains(&1))
        {
            extra = extra.union(RegMask::DE);
        }
        vmir.extra_clobbers = vmir.extra_clobbers.union(extra);
    }

    let only_fast = fa.uses_ix_static_only_fast(isel_opts.check_bounds);
    let mut ix_entry_vreg: Option<VReg> = None;
    let mut ix_hoisted_index_vals: HashSet<ValueId> = HashSet::new();
    let mut dead_ix_hoist_slot: Option<SlotId> = None;
    if use_ix_fast_entry {
        let ise = fa.ix_static_elem.as_ref()?;
        let idx_slot = ise.hoist_param?;
        let ix_v = vmir.new_vreg(RegClass::Fixed16(PhysReg16::IX));
        vmir.entry_params
            .push((ix_v, PhysLoc::Reg16(PhysReg16::IX)));
        ix_entry_vreg = Some(ix_v);
        ix_hoisted_index_vals = ise.index_vals.iter().copied().collect();
        if ise.hoist_param_dead_in_body {
            dead_ix_hoist_slot = Some(idx_slot);
        }
        if !only_fast {
            vmir.ix_fast_entry = Some(VmirIxFastEntry {
                idx_slot,
                global: ise.global,
                base_offset: ise.base_offset,
                elem_size: ise.elem_size,
                len: u32::from(ise.len),
                hoist_param_dead_in_body: ise.hoist_param_dead_in_body,
                save_ix: save_ix_if_used,
                uses_reg_param1: fa.uses_reg_param1,
                uses_reg_param2: fa.uses_reg_param2,
                extra_uses_b: fa.extra_reg_params.iter().any(|&(_, r)| r == RegLoc::B),
                extra_uses_d: fa.extra_reg_params.iter().any(|&(_, r)| r == RegLoc::D),
            });
            let mut extra = RegMask::A.union(RegMask::DE).union(RegMask::HL);
            if !save_ix_if_used {
                extra = extra.union(RegMask::IX);
            }
            vmir.extra_clobbers = vmir.extra_clobbers.union(extra);
        }
    }

    // Collect `AddrLocal` definitions, local slot stores, and SSA value use counts.
    let mut addr_local_defs: HashMap<ValueId, SlotId> = HashMap::new();
    let mut store_counts: HashMap<SlotId, usize> = HashMap::new();
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { dst, slot } = inst {
                addr_local_defs.insert(*dst, *slot);
            }
            if let IrInst::StoreLocal { slot, .. } = inst {
                *store_counts.entry(*slot).or_insert(0) += 1;
            }
            inst.for_each_use(|v| {
                *use_counts.entry(v).or_insert(0) += 1;
            });
        }
        match &bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *use_counts.entry(*v).or_insert(0) += 1;
            }
            Terminator::Switch(sw) => {
                if !is_scalar_32(program, &sw.ty) {
                    is_scalar_1_or_2(program, &sw.ty)?;
                }
                *use_counts.entry(sw.discr).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    // Match legacy `analysis/ix/mod.rs`: only mark a scalar 1-2B local as `addr_taken` if an
    // `AddrLocal` value has any use other than non-volatile same-type `LoadPtr` (or non-volatile
    // same-type `StorePtr` for non-param locals, with `val != addr`).
    let mut addr_taken: HashSet<SlotId> = HashSet::new();
    let mut addr_store_slots: HashSet<SlotId> = HashSet::new();
    for &slot in addr_local_defs.values() {
        let eligible = func
            .locals
            .get(slot as usize)
            .is_some_and(|l| is_scalar_1_or_2(program, &l.ty).is_some());
        if !eligible {
            addr_taken.insert(slot);
        }
    }
    if !addr_local_defs.is_empty() {
        for bb in &func.blocks {
            for inst in &bb.insts {
                inst.for_each_use(|v| {
                    let Some(&slot) = addr_local_defs.get(&v) else {
                        return;
                    };
                    if addr_taken.contains(&slot) {
                        return;
                    }
                    let local_ty = &func.locals[slot as usize].ty;
                    match inst {
                        IrInst::LoadPtr {
                            addr,
                            ty,
                            volatile: false,
                            ..
                        } if *addr == v && ty == local_ty => {}
                        IrInst::StorePtr {
                            addr,
                            val,
                            ty,
                            volatile: false,
                        } if *addr == v
                            && *val != v
                            && (slot as usize) >= func.param_count
                            && ty == local_ty =>
                        {
                            *store_counts.entry(slot).or_insert(0) += 1;
                            addr_store_slots.insert(slot);
                        }
                        _ => {
                            addr_taken.insert(slot);
                        }
                    }
                });
            }
            match &bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if let Some(&slot) = addr_local_defs.get(v) {
                        addr_taken.insert(slot);
                    }
                }
                Terminator::Switch(sw) => {
                    if let Some(&slot) = addr_local_defs.get(&sw.discr) {
                        addr_taken.insert(slot);
                    }
                }
                _ => {}
            }
        }
    }

    let mir_cfg = aun_ir::cfg::Cfg::build(func);
    let mut in_loop_bb: HashSet<BlockId> = HashSet::new();
    for lp in mir_cfg.natural_loops() {
        for &bid in &lp.body {
            in_loop_bb.insert(bid);
        }
    }
    let mut param_read_in_loop: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        if !in_loop_bb.contains(&bb.id) {
            continue;
        }
        for inst in &bb.insts {
            match inst {
                IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. }
                    if (*slot as usize) < func.param_count =>
                {
                    param_read_in_loop.insert(*slot);
                }
                IrInst::LoadPtr { addr, .. } => {
                    if let Some(&slot) = addr_local_defs.get(addr)
                        && (slot as usize) < func.param_count
                    {
                        param_read_in_loop.insert(slot);
                    }
                }
                _ => {}
            }
        }
    }

    let mut slot_vreg = HashMap::new();
    let mut slot_vreg32 = HashMap::new();
    let mut immutable_slots = HashSet::new();
    let mut slot_frame = HashMap::new();
    let mut mem_param_slots: Vec<(SlotId, FrameSlotId, VReg)> = Vec::new();
    let mut mem_param_slots32: Vec<(SlotId, FrameSlotId, (VReg, VReg))> = Vec::new();

    for (idx, local) in func.locals.iter().enumerate() {
        let escaped = addr_taken.contains(&local.id);
        let is_param = idx < func.param_count;
        // Immutable memory-passed parameters never read inside loops load lazily from their
        // pinned `FrameSlotId` at each use site instead of eagerly at `bb0` entry (avoiding
        // wasted loads before early returns and spill self-copies).
        let is_lazy_mem_param = is_param
            && !escaped
            && store_counts.get(&local.id).copied().unwrap_or(0) == 0
            && !param_read_in_loop.contains(&local.id);
        if is_param {
            if has_fixed_stack_params {
                if is_scalar_32(program, &local.ty) {
                    let fsid = vmir.new_frame_slot(
                        4,
                        FrameSlotKind::Local(local.id),
                        local.name.clone(),
                        true,
                    );
                    if escaped || is_lazy_mem_param {
                        slot_frame.insert(local.id, fsid);
                    } else {
                        let lo = vmir.new_vreg(RegClass::Any16);
                        let hi = vmir.new_vreg(RegClass::Any16);
                        slot_vreg32.insert(local.id, (lo, hi));
                        if slot_is_read(func, local.id) {
                            mem_param_slots32.push((local.id, fsid, (lo, hi)));
                        }
                        if store_counts.get(&local.id).copied().unwrap_or(0) == 0 {
                            immutable_slots.insert(local.id);
                        }
                    }
                    continue;
                }
                let w = is_scalar_1_or_2(program, &local.ty)?;
                let fsid = vmir.new_frame_slot(
                    program.type_size(&local.ty).max(1),
                    FrameSlotKind::Local(local.id),
                    local.name.clone(),
                    true,
                );
                if escaped || is_lazy_mem_param {
                    slot_frame.insert(local.id, fsid);
                } else {
                    let v = vmir.new_vreg(match w {
                        VRegWidth::W8 => RegClass::Any8,
                        VRegWidth::W16 => RegClass::Any16,
                    });
                    vmir.vregs[v.0 as usize].home_slot = Some(fsid);
                    slot_vreg.insert(local.id, v);
                    if slot_is_read(func, local.id) {
                        mem_param_slots.push((local.id, fsid, v));
                    }
                    if store_counts.get(&local.id).copied().unwrap_or(0) == 0 {
                        immutable_slots.insert(local.id);
                    }
                }
                continue;
            }
            if dead_ix_hoist_slot == Some(local.id) {
                let w = is_scalar_1_or_2(program, &local.ty)?;
                if !only_fast && abi_param_loc(program, func, fa, idx).is_none() {
                    // Slow `{sym}:` wrapper reads memory-passed `idx_slot` from Uchiguri RAM.
                    let _ = vmir.new_frame_slot(
                        program.type_size(&local.ty).max(1),
                        FrameSlotKind::Local(local.id),
                        local.name.clone(),
                        true,
                    );
                }
                let v = vmir.new_vreg(match w {
                    VRegWidth::W8 => RegClass::Any8,
                    VRegWidth::W16 => RegClass::Any16,
                });
                slot_vreg.insert(local.id, v);
                immutable_slots.insert(local.id);
                continue;
            }
            if is_scalar_32(program, &local.ty) {
                if idx == 0 {
                    let lo = vmir.new_vreg(RegClass::Any16);
                    let hi = vmir.new_vreg(RegClass::Any16);
                    vmir.entry_params.push((lo, PhysLoc::Reg16(PhysReg16::DE)));
                    vmir.entry_params.push((hi, PhysLoc::Reg16(PhysReg16::HL)));
                    if escaped {
                        let fsid = vmir.new_frame_slot(
                            4,
                            FrameSlotKind::Local(local.id),
                            local.name.clone(),
                            true,
                        );
                        slot_frame.insert(local.id, fsid);
                        slot_vreg32.insert(local.id, (lo, hi));
                    } else {
                        slot_vreg32.insert(local.id, (lo, hi));
                        if store_counts.get(&local.id).copied().unwrap_or(0) == 0 {
                            immutable_slots.insert(local.id);
                        }
                    }
                } else {
                    // 4-byte param >= 1 passed via pinned 4-byte Uchiguri parameter slot.
                    let fsid = vmir.new_frame_slot(
                        4,
                        FrameSlotKind::Local(local.id),
                        local.name.clone(),
                        true,
                    );
                    if escaped || is_lazy_mem_param {
                        slot_frame.insert(local.id, fsid);
                    } else {
                        let lo = vmir.new_vreg(RegClass::Any16);
                        let hi = vmir.new_vreg(RegClass::Any16);
                        slot_vreg32.insert(local.id, (lo, hi));
                        if slot_is_read(func, local.id) {
                            mem_param_slots32.push((local.id, fsid, (lo, hi)));
                        }
                        if store_counts.get(&local.id).copied().unwrap_or(0) == 0 {
                            immutable_slots.insert(local.id);
                        }
                    }
                }
                continue;
            }
            let w = is_scalar_1_or_2(program, &local.ty)?;
            if let Some(loc) = abi_param_loc(program, func, fa, idx) {
                if escaped {
                    let fsid = vmir.new_frame_slot(
                        program.type_size(&local.ty).max(1),
                        FrameSlotKind::Local(local.id),
                        local.name.clone(),
                        true,
                    );
                    slot_frame.insert(local.id, fsid);
                    let pv = vmir.new_vreg(match w {
                        VRegWidth::W8 => RegClass::Any8,
                        VRegWidth::W16 => RegClass::Any16,
                    });
                    vmir.entry_params.push((pv, loc));
                    slot_vreg.insert(local.id, pv);
                } else {
                    let home = vmir.new_frame_slot(
                        program.type_size(&local.ty).max(1),
                        FrameSlotKind::Local(local.id),
                        local.name.clone(),
                        false,
                    );
                    let v = vmir.new_vreg(match w {
                        VRegWidth::W8 => RegClass::Any8,
                        VRegWidth::W16 => RegClass::Any16,
                    });
                    vmir.vregs[v.0 as usize].home_slot = Some(home);
                    vmir.entry_params.push((v, loc));
                    slot_vreg.insert(local.id, v);
                    if store_counts.get(&local.id).copied().unwrap_or(0) == 0 {
                        immutable_slots.insert(local.id);
                    }
                }
            } else {
                // Parameter passed via Uchiguri memory parameter slot (e.g. param 1+ of `pub fn`).
                // Pin its frame slot so `uchiguri` exports its exact address in `layout.slot_addrs`.
                let fsid = vmir.new_frame_slot(
                    program.type_size(&local.ty).max(1),
                    FrameSlotKind::Local(local.id),
                    local.name.clone(),
                    true,
                );
                if escaped || is_lazy_mem_param {
                    slot_frame.insert(local.id, fsid);
                } else {
                    let v = vmir.new_vreg(match w {
                        VRegWidth::W8 => RegClass::Any8,
                        VRegWidth::W16 => RegClass::Any16,
                    });
                    vmir.vregs[v.0 as usize].home_slot = Some(fsid);
                    slot_vreg.insert(local.id, v);
                    if slot_is_read(func, local.id) {
                        mem_param_slots.push((local.id, fsid, v));
                    }
                    if store_counts.get(&local.id).copied().unwrap_or(0) == 0 {
                        immutable_slots.insert(local.id);
                    }
                }
            }
        } else if !escaped && let Some(w) = is_scalar_1_or_2(program, &local.ty) {
            let home = vmir.new_frame_slot(
                program.type_size(&local.ty).max(1),
                FrameSlotKind::Local(local.id),
                local.name.clone(),
                false,
            );
            let v = vmir.new_vreg(match w {
                VRegWidth::W8 => RegClass::Any8,
                VRegWidth::W16 => RegClass::Any16,
            });
            vmir.vregs[v.0 as usize].home_slot = Some(home);
            slot_vreg.insert(local.id, v);
            // Immutable if stored only once in entry block 0 (never via `StorePtr`).
            let stores_in_entry = func.blocks[0]
                .insts
                .iter()
                .filter(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == local.id))
                .count();
            if store_counts.get(&local.id).copied().unwrap_or(0) == 1
                && stores_in_entry == 1
                && !addr_store_slots.contains(&local.id)
            {
                immutable_slots.insert(local.id);
            }
        } else if !escaped && is_scalar_32(program, &local.ty) {
            let lo = vmir.new_vreg(RegClass::Any16);
            let hi = vmir.new_vreg(RegClass::Any16);
            slot_vreg32.insert(local.id, (lo, hi));
            let stores_in_entry = func.blocks[0]
                .insts
                .iter()
                .filter(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == local.id))
                .count();
            if store_counts.get(&local.id).copied().unwrap_or(0) == 1 && stores_in_entry == 1 {
                immutable_slots.insert(local.id);
            }
        } else {
            let sz = program.type_size(&local.ty).max(1);
            let fsid =
                vmir.new_frame_slot(sz, FrameSlotKind::Local(local.id), local.name.clone(), true);
            slot_frame.insert(local.id, fsid);
        }
    }

    let mut bb_map = HashMap::new();
    let mut next_vbid = func.blocks.len() as u32;
    for bb in &func.blocks {
        // Preserve original MIR `bb.id` in `VBlockId` so emitted `{sym}_bb{id}` labels
        // match `IrFunction::loop_bounds` for WCET even after MIR block removal/rotation.
        bb_map.insert(bb.id, VBlockId(bb.id));
        next_vbid = next_vbid.max(bb.id.saturating_add(1));
    }

    // Identify `LoadLocal` values whose transitive uses stay in the same block and finish
    // before any later `StoreLocal` to the same slot (enabling zero-copy direct VReg binding).
    let mut def_bb: HashMap<ValueId, usize> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                def_bb.insert(d, bi);
            }
        }
    }
    let mut used_outside_def_bb: HashSet<ValueId> = HashSet::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                if def_bb.get(&v).copied() != Some(bi) {
                    used_outside_def_bb.insert(v);
                }
            });
        }
        match &bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                if def_bb.get(v).copied() != Some(bi) {
                    used_outside_def_bb.insert(*v);
                }
            }
            Terminator::Switch(sw) => {
                if def_bb.get(&sw.discr).copied() != Some(bi) {
                    used_outside_def_bb.insert(sw.discr);
                }
            }
            _ => {}
        }
    }
    // Collect SSA values that instruction selection may fold to a compile-time constant
    // (`ValBinding::Const8` / `Const16` / `Const32` / `ConstSlice`) in RPO order so constants
    // defined in dominating blocks are visible when analyzing later blocks.
    let mut const_vals: HashSet<ValueId> = HashSet::new();
    let mut const_slice_len: HashSet<ValueId> = HashSet::new();
    for &bi in mir_cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } => {
                    const_vals.insert(*dst);
                }
                IrInst::AddrGlobal { dst, global }
                    if program
                        .globals
                        .get(*global as usize)
                        .is_some_and(|g| !g.is_extern && g.fixed_addr.is_some()) =>
                {
                    const_vals.insert(*dst);
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } => {
                    let fixed_shift = match (from_ty, to_ty) {
                        (IrType::Int(_), IrType::Fixed { frac_bits, .. }) => i16::from(*frac_bits),
                        (IrType::Fixed { frac_bits, .. }, IrType::Int(_)) => -i16::from(*frac_bits),
                        (
                            IrType::Fixed { frac_bits: f1, .. },
                            IrType::Fixed { frac_bits: f2, .. },
                        ) => i16::from(*f2) - i16::from(*f1),
                        _ => 0,
                    };
                    if const_vals.contains(val) || fixed_shift.unsigned_abs() >= 8 {
                        const_vals.insert(*dst);
                    }
                }
                IrInst::FixedInt { dst, val, .. } | IrInst::BitCount { dst, val, .. } => {
                    if const_vals.contains(val) {
                        const_vals.insert(*dst);
                    }
                }
                IrInst::UnOp {
                    dst,
                    op,
                    mode,
                    ty,
                    val,
                    ..
                } => {
                    if const_vals.contains(val)
                        || (*op == IrUnOp::Neg
                            && *mode == ArithMode::Saturating
                            && !is_signed_int(ty))
                    {
                        const_vals.insert(*dst);
                    }
                }
                IrInst::BinOp {
                    dst, op, lhs, rhs, ..
                } => {
                    if (const_vals.contains(lhs) && const_vals.contains(rhs))
                        || (matches!(
                            op,
                            IrBinOp::Mul
                                | IrBinOp::MulFixedTrunc
                                | IrBinOp::Shl
                                | IrBinOp::Shr
                                | IrBinOp::Rem
                        ) && (const_vals.contains(lhs) || const_vals.contains(rhs)))
                    {
                        const_vals.insert(*dst);
                    }
                }
                IrInst::Select {
                    dst,
                    cond,
                    true_val,
                    false_val,
                    ..
                } => {
                    if (const_vals.contains(true_val) && const_vals.contains(false_val))
                        || (const_vals.contains(cond)
                            && (const_vals.contains(true_val) || const_vals.contains(false_val)))
                    {
                        const_vals.insert(*dst);
                    }
                }
                IrInst::MakeSlice { dst, ptr, len, .. } => {
                    if const_vals.contains(len) {
                        const_slice_len.insert(*dst);
                        if const_vals.contains(ptr) {
                            const_vals.insert(*dst);
                        }
                    }
                }
                IrInst::SliceLen { dst, slice } => {
                    if const_vals.contains(slice) || const_slice_len.contains(slice) {
                        const_vals.insert(*dst);
                    }
                }
                IrInst::SlicePtr { dst, slice, .. } => {
                    if const_vals.contains(slice) {
                        const_vals.insert(*dst);
                    }
                }
                _ => {}
            }
        }
    }

    let mut direct_load_vals: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        let mut last_use: HashMap<ValueId, usize> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            inst.for_each_use(|v| {
                last_use.insert(v, ii);
            });
        }
        match &bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                last_use.insert(*v, bb.insts.len());
            }
            Terminator::Switch(sw) => {
                last_use.insert(sw.discr, bb.insts.len());
            }
            _ => {}
        }
        // Propagate transitive last-use and cross-block escape back through all lazy/zero-copy
        // and identity-folded bindings (`FieldAddr`, `IndexAddr`, `Cast`, `Slice*`, `FixedInt`,
        // `PoolElemAddr`, constant-operand `BinOp`, and `Select`) so overwriting a local slot
        // before a derived/aliased value's last use never aliases the live local VReg.
        let mut trans_outside = used_outside_def_bb.clone();
        let propagate = |dst: ValueId,
                         src: ValueId,
                         trans_outside: &mut HashSet<ValueId>,
                         last_use: &mut HashMap<ValueId, usize>| {
            if trans_outside.contains(&dst) {
                trans_outside.insert(src);
            }
            if let Some(&du) = last_use.get(&dst) {
                let entry = last_use.entry(src).or_insert(du);
                if du > *entry {
                    *entry = du;
                }
            }
        };
        for inst in bb.insts.iter().rev() {
            match inst {
                IrInst::FieldAddr { dst, base, .. }
                | IrInst::IndexAddr { dst, base, .. }
                | IrInst::Cast { dst, val: base, .. }
                | IrInst::SlicePtr {
                    dst, slice: base, ..
                }
                | IrInst::SliceLen { dst, slice: base }
                | IrInst::FixedInt { dst, val: base, .. }
                | IrInst::PoolElemAddr {
                    dst,
                    pool_addr: base,
                    ..
                } => {
                    propagate(*dst, *base, &mut trans_outside, &mut last_use);
                }
                IrInst::MakeSlice { dst, ptr, len, .. } => {
                    propagate(*dst, *ptr, &mut trans_outside, &mut last_use);
                    propagate(*dst, *len, &mut trans_outside, &mut last_use);
                }
                IrInst::BinOp { dst, lhs, rhs, .. }
                    if const_vals.contains(lhs) || const_vals.contains(rhs) =>
                {
                    propagate(*dst, *lhs, &mut trans_outside, &mut last_use);
                    propagate(*dst, *rhs, &mut trans_outside, &mut last_use);
                }
                IrInst::Select {
                    dst,
                    true_val,
                    false_val,
                    ..
                } => {
                    propagate(*dst, *true_val, &mut trans_outside, &mut last_use);
                    propagate(*dst, *false_val, &mut trans_outside, &mut last_use);
                }
                _ => {}
            }
        }
        let mut slot_stores: HashMap<SlotId, Vec<usize>> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    slot_stores.entry(*slot).or_default().push(ii);
                }
                IrInst::StorePtr { addr, .. } => {
                    if let Some(&slot) = addr_local_defs.get(addr)
                        && !addr_taken.contains(&slot)
                    {
                        slot_stores.entry(slot).or_default().push(ii);
                    }
                }
                _ => {}
            }
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            let load_slot = match inst {
                IrInst::LoadLocal { dst, slot, .. } => Some((*dst, *slot)),
                IrInst::LoadPtr {
                    dst,
                    addr,
                    volatile: false,
                    ..
                } => addr_local_defs
                    .get(addr)
                    .copied()
                    .filter(|s| !addr_taken.contains(s))
                    .map(|s| (*dst, s)),
                _ => None,
            };
            if let Some((dst, slot)) = load_slot
                && (slot_vreg.contains_key(&slot) || slot_vreg32.contains_key(&slot))
                && !slot_frame.contains_key(&slot)
                && !trans_outside.contains(&dst)
            {
                let lu = last_use.get(&dst).copied().unwrap_or(ii);
                let overwritten_before_lu = slot_stores
                    .get(&slot)
                    .is_some_and(|st| st.iter().any(|&si| si > ii && si < lu));
                if !overwritten_before_lu {
                    direct_load_vals.insert(dst);
                }
            }
        }
    }

    let entry_vbid = bb_map[&func.blocks[0].id];
    let mut ctx = IselCtx {
        program,
        func,
        fa,
        all_fns,
        fn_clobbers,
        check_bounds: isel_opts.check_bounds,
        check_overflow: isel_opts.check_overflow,
        check_transitions: isel_opts.check_transitions,
        check_asserts: isel_opts.check_asserts,
        check_range: isel_opts.check_range,
        check_bank: isel_opts.check_bank,
        smc_self_dropped: isel_opts.smc_self_dropped,
        machine_has_boundaries: isel_opts.machine_has_boundaries,
        use_memzero_helper: isel_opts.use_memzero_helper,
        use_cmp_s16_helper: isel_opts.use_cmp_s16_helper,
        swap_callee_clobbers_cache: isel_opts.swap_callee_clobbers,
        static_global_addrs: isel_opts.static_global_addrs,
        can_use_index,
        can_use_iy,
        ix_entry_vreg,
        ix_hoisted_index_vals,
        vmir,
        slot_vreg,
        slot_vreg32,
        immutable_slots,
        slot_frame,
        vals: HashMap::new(),
        val_width: HashMap::new(),
        u8_bounded32: HashSet::new(),
        u16_bounded32: HashSet::new(),
        i16_bounded32: HashSet::new(),
        bb_map,
        use_counts,
        direct_load_vals,
        mem_param_slots,
        mem_param_slots32,
        next_vbid,
        cur_mir_bb_idx: 0,
        cur_mir_bb_id: func.blocks[0].id,
        cur_mir_inst_idx: 0,
        cur_vbid: entry_vbid,
        cur_first_block: None,
        extra_blocks: Vec::new(),
        last_port_c: None,
        cmp_s16_mode: control::CmpS16Mode::Inline,
        loop_bbs: HashSet::new(),
        rot1_u8: HashMap::new(),
        rot1_carry_branch: HashMap::new(),
        skip_mir_insts: HashSet::new(),
    };

    ctx.lower_all_blocks()?;
    Some(ctx.vmir)
}

impl<'a> IselCtx<'a> {
    fn global_sym(&self, gid: u32, offset: i16) -> SymExpr {
        let g = &self.program.globals[gid as usize];
        let name = if g.in_rom || g.is_extern {
            g.name.clone()
        } else {
            format!("__aun_vmir_g{gid}")
        };
        if offset == 0 {
            SymExpr::Sym(name)
        } else {
            SymExpr::SymOffset(name, offset)
        }
    }

    fn materialize_vreg(&mut self, vid: ValueId, insts: &mut Vec<VmirInst>) -> Option<VReg> {
        let binding = self.vals.get(&vid)?.clone();
        match binding {
            ValBinding::VReg(v) => Some(v),
            ValBinding::Const8(b) => {
                let dst = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Const8 { dst, val: b });
                Some(dst)
            }
            ValBinding::Const16(w) => {
                let dst = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Const16 {
                    dst,
                    val: SymExpr::Addr(w),
                });
                Some(dst)
            }
            ValBinding::GlobalAddr(gid, off) => {
                let dst = self.vmir.new_vreg(RegClass::Any16);
                let sym = self.global_sym(gid, off);
                insts.push(VmirInst::Const16 { dst, val: sym });
                Some(dst)
            }
            ValBinding::FrameAddr(sid, off) => {
                let dst = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::FrameAddr {
                    dst,
                    slot: sid,
                    offset: off,
                });
                Some(dst)
            }
            ValBinding::FnAddr(fid) => {
                let sym = z80_sym(&self.program.functions.get(fid as usize)?.name);
                let dst = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Const16 {
                    dst,
                    val: SymExpr::Sym(sym),
                });
                Some(dst)
            }
            ValBinding::IndexedPtr(base, disp) => {
                let off = u16::try_from(disp).ok()?;
                Some(self.emit_ptr_add_const(base, off, insts))
            }
            ValBinding::LocalSlotAddr(_)
            | ValBinding::Pair32(_, _)
            | ValBinding::Const32(_)
            | ValBinding::ConstSlice(_, _) => None,
        }
    }

    fn emit_ptr_add_const(&mut self, base: VReg, off: u16, insts: &mut Vec<VmirInst>) -> VReg {
        if off == 0 {
            return base;
        }
        if off <= 3 {
            let out = self.vmir.new_vreg(RegClass::Any16);
            insts.push(VmirInst::Inc16 {
                dst: out,
                src: base,
            });
            for _ in 1..off {
                insts.push(VmirInst::Inc16 { dst: out, src: out });
            }
            out
        } else {
            // Emit `Mov16` before `Const16` so `Const16` + `Add16` stay adjacent even when `base`
            // remains live after the offset computation (preventing split `exx` ping-pong).
            let out = self.vmir.new_vreg(RegClass::Ptr16);
            insts.push(VmirInst::Mov16 {
                dst: out,
                src: base,
            });
            let c = self.vmir.new_vreg(RegClass::BcDe16);
            insts.push(VmirInst::Const16 {
                dst: c,
                val: SymExpr::Addr(off),
            });
            insts.push(VmirInst::Add16 {
                dst: out,
                lhs: out,
                rhs: c,
            });
            out
        }
    }

    fn const_u8_in_bb(&self, bb: &BasicBlock, vid: ValueId) -> Option<u8> {
        if let Some(ValBinding::Const8(b)) = self.vals.get(&vid) {
            return Some(*b);
        }
        bb.insts.iter().find_map(|i| match i {
            IrInst::ConstInt {
                dst,
                ty: IrType::Int(IntType::U8 | IntType::I8),
                val,
            } if *dst == vid => Some(*val as u8),
            _ => None,
        })
    }

    fn materialize_acc8(&mut self, vid: ValueId, insts: &mut Vec<VmirInst>) -> Option<VReg> {
        let binding = self.vals.get(&vid)?.clone();
        match binding {
            ValBinding::Const8(b) => {
                let dst = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Const8 { dst, val: b });
                Some(dst)
            }
            ValBinding::VReg(v) => {
                let acc = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Mov8 { dst: acc, src: v });
                Some(acc)
            }
            _ => None,
        }
    }

    fn materialize_vop8(&mut self, vid: ValueId) -> Option<VOp8> {
        let binding = self.vals.get(&vid)?.clone();
        match binding {
            ValBinding::Const8(b) => Some(VOp8::Imm(b)),
            ValBinding::VReg(v) => Some(VOp8::VReg(v)),
            _ => None,
        }
    }

    fn lower_all_blocks(&mut self) -> Option<()> {
        let byte_shifts = aun_ir::byte_shift::plan(self.func, 2);
        // Initialize any escaped register entry parameters into their pinned frame slots and load
        // any Uchiguri memory-passed parameters into their persistent VRegs at bb0 start.
        let mut entry_prefix: Vec<VmirInst> = Vec::new();
        for local in self.func.locals.iter().take(self.func.param_count) {
            if let Some(&fsid) = self.slot_frame.get(&local.id)
                && let Some(&pv) = self.slot_vreg.get(&local.id)
            {
                match self.vmir.vregs[pv.0 as usize].width {
                    VRegWidth::W8 => {
                        let a = self.vmir.new_vreg(RegClass::Acc8);
                        entry_prefix.push(VmirInst::Mov8 { dst: a, src: pv });
                        entry_prefix.push(VmirInst::StoreFrame8 {
                            slot: fsid,
                            offset: 0,
                            src: a,
                        });
                    }
                    VRegWidth::W16 => {
                        entry_prefix.push(VmirInst::StoreFrame16 {
                            slot: fsid,
                            offset: 0,
                            src: pv,
                        });
                    }
                }
            } else if let Some(&fsid) = self.slot_frame.get(&local.id)
                && let Some(&(lo, hi)) = self.slot_vreg32.get(&local.id)
            {
                entry_prefix.push(VmirInst::StoreFrame16 {
                    slot: fsid,
                    offset: 0,
                    src: lo,
                });
                entry_prefix.push(VmirInst::StoreFrame16 {
                    slot: fsid,
                    offset: 2,
                    src: hi,
                });
            }
        }
        let mem_params = std::mem::take(&mut self.mem_param_slots);
        let mem_params32 = std::mem::take(&mut self.mem_param_slots32);
        // Defer loading memory-passed parameters that are unused in `bb0` to the end of `bb0`
        // (right before `bb0`'s terminator) whenever `bb0` has no calls/asm. This avoids false
        // live-range interference with register entry params and `bb0` setup temps (e.g., `DE`
        // used by `off0 + 0xC000` in a loop preheader), letting the param stay in `DE`/`BC`
        // across the loop instead of spilling back to RAM.
        let bb0_has_call_or_asm = self.func.blocks[0].insts.iter().any(|i| {
            matches!(
                i,
                IrInst::Call { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::InlineAsm { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
            )
        });
        let mut bb0_touched_slots: HashSet<SlotId> = HashSet::new();
        for inst in &self.func.blocks[0].insts {
            match inst {
                IrInst::LoadLocal { slot, .. }
                | IrInst::StoreLocal { slot, .. }
                | IrInst::AddrLocal { slot, .. } => {
                    bb0_touched_slots.insert(*slot);
                }
                _ => {}
            }
        }
        if let Some(ise) = self.fa.ix_static_elem.as_ref()
            && let Some(hp) = ise.hoist_param
        {
            bb0_touched_slots.insert(hp);
        }
        let mut bb0_late_mem_loads: Vec<VmirInst> = Vec::new();
        for (slot, fsid, v) in mem_params {
            let target = if !bb0_has_call_or_asm && !bb0_touched_slots.contains(&slot) {
                &mut bb0_late_mem_loads
            } else {
                &mut entry_prefix
            };
            match self.vmir.vregs[v.0 as usize].width {
                VRegWidth::W8 => {
                    let a = self.vmir.new_vreg(RegClass::Acc8);
                    target.push(VmirInst::LoadFrame8 {
                        dst: a,
                        slot: fsid,
                        offset: 0,
                    });
                    target.push(VmirInst::Mov8 { dst: v, src: a });
                }
                VRegWidth::W16 => {
                    target.push(VmirInst::LoadFrame16 {
                        dst: v,
                        slot: fsid,
                        offset: 0,
                    });
                }
            }
        }
        for (slot, fsid, (lo, hi)) in mem_params32 {
            let target = if !bb0_has_call_or_asm && !bb0_touched_slots.contains(&slot) {
                &mut bb0_late_mem_loads
            } else {
                &mut entry_prefix
            };
            target.push(VmirInst::LoadFrame16 {
                dst: lo,
                slot: fsid,
                offset: 0,
            });
            target.push(VmirInst::LoadFrame16 {
                dst: hi,
                slot: fsid,
                offset: 2,
            });
        }

        // Hoist a function-wide `ix_static_elem` base pointer in `bb0` even when this function
        // does not itself expose a `__ix` fast entry (e.g., overlay/top-level drivers that index
        // `GLOBAL[param]` multiple times or forward `IX` to `ix_static_fast_calls` callees).
        let ix_res = self
            .program
            .target
            .as_ref()
            .is_some_and(|t| t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case("ix")));
        if self.ix_entry_vreg.is_none()
            && self.can_use_index
            && !ix_res
            && let Some(ise) = self.fa.ix_static_elem.as_ref()
            && let Some(hp) = ise.hoist_param
            && (!self.check_bounds || ise.len == 0)
        {
            let idx_v_opt = self.slot_vreg.get(&hp).copied().or_else(|| {
                let &fsid = self.slot_frame.get(&hp)?;
                let sz = self.program.type_size(&self.func.locals[hp as usize].ty);
                match sz {
                    1 => {
                        let a = self.vmir.new_vreg(RegClass::Acc8);
                        entry_prefix.push(VmirInst::LoadFrame8 {
                            dst: a,
                            slot: fsid,
                            offset: 0,
                        });
                        Some(a)
                    }
                    2 => {
                        let v = self.vmir.new_vreg(RegClass::Any16);
                        entry_prefix.push(VmirInst::LoadFrame16 {
                            dst: v,
                            slot: fsid,
                            offset: 0,
                        });
                        Some(v)
                    }
                    _ => None,
                }
            });
            if let Some(idx_v) = idx_v_opt
                && let Some(addr) =
                    self.emit_ix_static_elem_addr_from_vreg(ise, idx_v, &mut entry_prefix)
            {
                let cls = if !self.fa.ix_static_fast_calls.is_empty() {
                    RegClass::Fixed16(PhysReg16::IX)
                } else {
                    RegClass::Index16
                };
                let ix_v = self.vmir.new_vreg(cls);
                entry_prefix.push(VmirInst::Mov16 {
                    dst: ix_v,
                    src: addr,
                });
                self.ix_entry_vreg = Some(ix_v);
                self.ix_hoisted_index_vals = ise.index_vals.iter().copied().collect();
            }
        }

        // Visit reachable blocks in RPO order so dominating SSA ValueIds are always lowered
        // before their cross-block uses, while preserving block layout order (`blocks[0]` entry).
        let mir_cfg = aun_ir::cfg::Cfg::build(self.func);
        for lp in mir_cfg.natural_loops() {
            self.loop_bbs.extend(lp.body.iter().copied());
        }
        self.cmp_s16_mode = if self.use_cmp_s16_helper {
            let (total_cmps, _) =
                control::count_fn_general_signed_i16_cmps(self.program, self.func, &self.loop_bbs);
            control::compute_cmp_s16_mode(self.program, self.func, self.fa, total_cmps)
        } else {
            control::CmpS16Mode::Inline
        };
        let n_blocks = self.func.blocks.len();
        let mut lowered: Vec<Option<VmirBlock>> = vec![None; n_blocks];

        // Pre-detect `#827` 1-bit rotate + carry-wrap fusions directly on MIR (keeping
        // `detect_fused_djnz` and `detect_fused_branch_cmp` inside the RPO block loop so they see
        // constants lowered in dominating blocks via `self.vals`).
        let mut fn_consts: HashMap<ValueId, i64> = HashMap::new();
        let mut fused_cmp_dsts: std::collections::BTreeSet<ValueId> =
            std::collections::BTreeSet::new();
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    fn_consts.insert(*dst, *val);
                }
            }
            if let Terminator::Branch { cond, .. } = bb.term
                && self.use_counts.get(&cond).copied().unwrap_or(0) == 1
                && let Some(IrInst::BinOp {
                    dst,
                    op:
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ..
                }) = bb.insts.last()
                && *dst == cond
            {
                fused_cmp_dsts.insert(cond);
            }
        }
        let mut rot1_skip_insts: HashSet<(usize, usize)> = HashSet::new();
        let rot1_fusions = rot1::detect_rot1_fusions(
            self.func,
            self.fa,
            &fn_consts,
            &fused_cmp_dsts,
            &mut rot1_skip_insts,
        );
        // If `rot1_u8` delays reading `chosen_src` across a `StoreLocal` in its block, prevent
        // `direct_load_vals` from aliasing the overwritten slot's persistent VReg.
        if !rot1_fusions.rot1_u8.is_empty() {
            for bb in &self.func.blocks {
                for (ii, inst) in bb.insts.iter().enumerate() {
                    if let Some(dst) = inst.dst()
                        && let Some(&(src_v, _)) = rot1_fusions.rot1_u8.get(&dst)
                        && self.direct_load_vals.contains(&src_v)
                        && let Some(def_ii) =
                            bb.insts[..ii].iter().position(|x| x.dst() == Some(src_v))
                        && bb.insts[def_ii + 1..ii]
                            .iter()
                            .any(|x| matches!(x, IrInst::StoreLocal { .. }))
                    {
                        self.direct_load_vals.remove(&src_v);
                    }
                }
            }
        }
        self.rot1_u8 = rot1_fusions.rot1_u8;
        self.rot1_carry_branch = rot1_fusions.carry_branch;

        // Sentinel-free `byte_copy_loops` lower directly to hardware `ldir` (21T/B) on `hdr_bb`,
        // skipping `step_bb` when distinct. Sentinel-guarded loops lower through normal VMIR.
        let mut bcl_by_hdr: HashMap<BlockId, usize> = HashMap::new();
        let mut bcl_skip_steps: HashSet<BlockId> = HashSet::new();
        for (bi_bcl, bcl) in self.fa.byte_copy_loops.iter().enumerate() {
            if bcl.sentinel.is_none() {
                bcl_by_hdr.insert(bcl.hdr_bb, bi_bcl);
                if bcl.step_bb != bcl.hdr_bb {
                    bcl_skip_steps.insert(bcl.step_bb);
                }
            }
        }

        // Pre-detect `#609` 16-bit -> `u8 in lo..=hi` saturating clamp diamonds.
        let mut bb_preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
        for bb in &self.func.blocks {
            bb.term.for_each_succ(|t| {
                let entry = bb_preds.entry(t).or_default();
                if !entry.contains(&bb.id) {
                    entry.push(bb.id);
                }
            });
        }
        let mut clamp_forbidden: HashSet<BlockId> = HashSet::new();
        clamp_forbidden.extend(bcl_by_hdr.keys().copied());
        clamp_forbidden.extend(bcl_skip_steps.iter().copied());
        let clamp16_plans = crate::analysis::clamp::detect_clamp16_to_u8(
            self.program,
            self.func,
            self.fa,
            &fn_consts,
            &bb_preds,
            &clamp_forbidden,
        );
        let clamp16_skip_blocks: HashSet<BlockId> = clamp16_plans
            .values()
            .flat_map(|p| p.skip_blocks.iter().copied())
            .collect();

        // Pre-detect `#885` 2D `#[unroll]` 8x `ldi` slide plans (both volatile-lowered `ldir`
        // `InlineAsm` and non-volatile `u8`-count `byte_copy_loops` inside unrolled outer loops).
        let rpo_blocks: HashSet<BlockId> = mir_cfg
            .rpo_indices()
            .iter()
            .map(|&idx| self.func.blocks[idx].id)
            .collect();
        let (ldi8_hoists, ldi8_asm_sites, ldi8_bcl_sites) = self.plan_unrolled_2d_ldi8(
            &mir_cfg,
            &rpo_blocks,
            &fn_consts,
            &bcl_by_hdr,
            &clamp16_skip_blocks,
        );
        let mut hoist_inside_vblocks: Vec<HashSet<VBlockId>> =
            vec![HashSet::new(); ldi8_hoists.len()];

        for &bi in mir_cfg.rpo_indices() {
            let bb = &self.func.blocks[bi];
            if bcl_skip_steps.contains(&bb.id) || clamp16_skip_blocks.contains(&bb.id) {
                continue;
            }
            let vbid = self.bb_map[&bb.id];
            let extra_start = self.extra_blocks.len();
            self.cur_mir_bb_idx = bi;
            self.cur_mir_bb_id = bb.id;
            self.cur_mir_inst_idx = 0;
            self.cur_vbid = vbid;
            self.cur_first_block = None;
            let mut insts = if bi == 0 {
                std::mem::take(&mut entry_prefix)
            } else {
                Vec::new()
            };

            if let Some(&bcl_idx) = bcl_by_hdr.get(&bb.id) {
                let bcl = &self.fa.byte_copy_loops[bcl_idx];
                let &src_v = self.slot_vreg.get(&bcl.src_slot)?;
                let &dst_v = self.slot_vreg.get(&bcl.dst_slot)?;
                let &cnt_v = self.slot_vreg.get(&bcl.cnt_slot)?;
                let cnt16 = if bcl.is_u8_cnt {
                    let hi = self.vmir.new_vreg(RegClass::Gpr8);
                    insts.push(VmirInst::Const8 { dst: hi, val: 0 });
                    let pair = self.vmir.new_vreg(RegClass::Gpr16);
                    insts.push(VmirInst::PairJoin {
                        dst: pair,
                        hi,
                        lo: cnt_v,
                    });
                    pair
                } else {
                    cnt_v
                };
                let mut defs = Vec::new();
                let dst_out_opt = bcl.dst_live_out.then(|| {
                    let d = self.vmir.new_vreg(RegClass::Any16);
                    defs.push((d, PhysLoc::Reg16(PhysReg16::DE)));
                    d
                });
                let mut uses = vec![
                    (src_v, PhysLoc::Reg16(PhysReg16::HL)),
                    (dst_v, PhysLoc::Reg16(PhysReg16::DE)),
                ];
                let template = match ldi8_bcl_sites.get(&bb.id) {
                    Some(Ldi8BclSite::HoistedIy { lbl, iy_v }) => {
                        uses.push((cnt16, PhysLoc::Reg16(PhysReg16::BC)));
                        uses.push((*iy_v, PhysLoc::Reg16(PhysReg16::IY)));
                        Self::ldi8_duff_template(lbl)
                    }
                    Some(Ldi8BclSite::ConstCount { count, .. }) if *count < 8 => {
                        crate::loop_opt::ldi_run_template(*count)
                    }
                    Some(Ldi8BclSite::ConstCount { lbl, count }) => {
                        uses.push((cnt16, PhysLoc::Reg16(PhysReg16::BC)));
                        let rem = *count % 8;
                        let head = if rem > 0 {
                            format!("{}\n", crate::loop_opt::ldi_run_template(rem))
                        } else {
                            String::new()
                        };
                        format!(
                            "{head}{lbl}:\n{}\njp pe, {lbl}",
                            crate::loop_opt::ldi_run_template(8)
                        )
                    }
                    None => {
                        uses.push((cnt16, PhysLoc::Reg16(PhysReg16::BC)));
                        "ldir".to_string()
                    }
                };
                insts.push(VmirInst::InlineAsm {
                    template,
                    uses,
                    defs,
                    clobbers: RegMask::BC.union(RegMask::DE).union(RegMask::HL),
                });
                if let Some(dst_out) = dst_out_opt {
                    insts.push(VmirInst::Mov16 {
                        dst: dst_v,
                        src: dst_out,
                    });
                }
                lowered[bi] = Some(VmirBlock {
                    id: vbid,
                    label: None,
                    insts,
                    term: VmirTerm::Jump(self.bb_map[&bcl.exit_bound_bb]),
                });
                for (hi_idx, hoist) in ldi8_hoists.iter().enumerate() {
                    if hoist.outer_body.contains(&bb.id) {
                        hoist_inside_vblocks[hi_idx].insert(vbid);
                    }
                }
                continue;
            }

            let clamp_plan = clamp16_plans.get(&bb.id);
            let (fused_branch_cmp, fused_djnz) = if clamp_plan.is_some() {
                (None, None)
            } else {
                (self.detect_fused_branch_cmp(bb), self.detect_fused_djnz(bb))
            };
            let mut skip_indices: HashSet<usize> = match clamp_plan {
                Some(plan) => plan.skip_head_insts.clone(),
                None => match &fused_djnz {
                    Some(dj) => dj.skip_insts.iter().copied().collect(),
                    None => fused_branch_cmp.as_ref().map_or_else(HashSet::new, |fc| {
                        let mut s = HashSet::from([fc.cmp_idx]);
                        s.extend(fc.bit_and_idx);
                        s
                    }),
                },
            };
            for ii in 0..bb.insts.len() {
                if rot1_skip_insts.contains(&(bi, ii)) {
                    skip_indices.insert(ii);
                }
            }

            for (ii, inst) in bb.insts.iter().enumerate() {
                if skip_indices.contains(&ii) || self.skip_mir_insts.contains(&(bi, ii)) {
                    continue;
                }
                self.cur_mir_inst_idx = ii;
                if let Some(step) = byte_shifts.get(&(bi, ii)) {
                    if let Some(step) = step {
                        self.lower_byte_shift(*step, &mut insts)?;
                    }
                    continue;
                }
                if let Some((target, store)) = self.fa.bank_calls.get(&(bb.id, ii)) {
                    if let Some(index) = store {
                        skip_indices.insert(*index);
                    }
                    insts.push(VmirInst::Call {
                        target: target.clone(),
                        args: vec![],
                        rets: vec![],
                        clobbers: RegMask::A,
                        caller_save: RegMask::NONE,
                    });
                    continue;
                }
                if let Some((lbl, iy_v)) = ldi8_asm_sites.get(&(bi, ii))
                    && let IrInst::InlineAsm(asm) = inst
                {
                    let mut uses = Vec::with_capacity(asm.inputs.len() + 1);
                    for (reg, val, _) in &asm.inputs {
                        let loc = match reg.to_ascii_lowercase().as_str() {
                            "hl" => PhysLoc::Reg16(PhysReg16::HL),
                            "de" => PhysLoc::Reg16(PhysReg16::DE),
                            "b" => PhysLoc::Reg8(PhysReg8::B),
                            "c" => PhysLoc::Reg8(PhysReg8::C),
                            _ => return None,
                        };
                        uses.push((self.materialize_vreg(*val, &mut insts)?, loc));
                    }
                    uses.push((*iy_v, PhysLoc::Reg16(PhysReg16::IY)));
                    insts.push(VmirInst::InlineAsm {
                        template: Self::ldi8_duff_template(lbl),
                        uses,
                        defs: Vec::new(),
                        clobbers: RegMask::BC.union(RegMask::DE).union(RegMask::HL),
                    });
                    continue;
                }
                self.lower_inst(inst, &mut insts)?;
            }
            if bi == 0 && !bb0_late_mem_loads.is_empty() {
                insts.append(&mut bb0_late_mem_loads);
            }

            let term = if let Some(plan) = clamp_plan {
                self.lower_clamp16_plan(plan, &mut insts)?
            } else if let Some(dj) = fused_djnz {
                let sv = self.slot_vreg[&dj.slot];
                VmirTerm::Djnz {
                    counter_in: sv,
                    counter_out: sv,
                    target: self.bb_map[&dj.target_bb],
                    fallthrough: self.bb_map[&dj.fallthrough_bb],
                }
            } else if let Some(fc) = fused_branch_cmp {
                let cmp_rot_carry = bb.insts[fc.cmp_idx]
                    .dst()
                    .and_then(|d| self.rot1_carry_branch.get(&d).copied());
                if let Some(want_c) = cmp_rot_carry {
                    VmirTerm::CondJump {
                        cond: if want_c { Cond::C } else { Cond::NC },
                        then_bb: self.bb_map[&fc.then_bb],
                        else_bb: self.bb_map[&fc.else_bb],
                    }
                } else if let Some((val, bit, cond)) = fc.bit_test {
                    let vx = self.materialize_vreg(val, &mut insts)?;
                    insts.push(VmirInst::Bit {
                        bit,
                        target: VOp8::VReg(vx),
                    });
                    VmirTerm::CondJump {
                        cond,
                        then_bb: self.bb_map[&fc.then_bb],
                        else_bb: self.bb_map[&fc.else_bb],
                    }
                } else {
                    self.emit_fused_branch_cmp(
                        &bb.insts[fc.cmp_idx],
                        fc.then_bb,
                        fc.else_bb,
                        &mut insts,
                    )?
                }
            } else {
                self.lower_terminator(&bb.term, &mut insts)?
            };

            special::reuse_carry(&mut insts, &term);
            let tail_blk = VmirBlock {
                id: self.cur_vbid,
                label: None,
                insts,
                term,
            };
            let tail_id = tail_blk.id;
            if let Terminator::Branch {
                then_bb, else_bb, ..
            } = bb.term
                && let Some(hint) = self.func.branch_hints.get(&bb.id)
            {
                let hot = match hint {
                    aun_ir::BranchHint::Likely => then_bb,
                    aun_ir::BranchHint::Unlikely => else_bb,
                };
                if let Some(&target) = self.bb_map.get(&hot) {
                    self.vmir.hot_successors.insert(tail_id, target);
                }
            }
            if let Some(first) = self.cur_first_block.take() {
                lowered[bi] = Some(first);
                self.extra_blocks.push(tail_blk);
            } else {
                lowered[bi] = Some(tail_blk);
            }
            for (hi_idx, hoist) in ldi8_hoists.iter().enumerate() {
                if hoist.outer_body.contains(&bb.id) {
                    hoist_inside_vblocks[hi_idx].insert(vbid);
                    hoist_inside_vblocks[hi_idx].insert(tail_id);
                    for eb in &self.extra_blocks[extra_start..] {
                        hoist_inside_vblocks[hi_idx].insert(eb.id);
                    }
                }
            }
        }

        self.vmir.blocks = lowered.into_iter().flatten().collect();
        self.vmir.blocks.append(&mut self.extra_blocks);

        // Emit hoisted outer-loop `IY` preheaders for `#885` 2D unrolled 8x `ldi` slides and
        // redirect outside-loop edges targeting `outer_hdr` through `v_pre`.
        for (hoist, inside_vblocks) in ldi8_hoists.into_iter().zip(hoist_inside_vblocks) {
            let retarget = |slot: &mut VBlockId| {
                if *slot == hoist.v_hdr {
                    *slot = hoist.v_pre;
                }
            };
            for blk in &mut self.vmir.blocks {
                if inside_vblocks.contains(&blk.id) {
                    continue;
                }
                match &mut blk.term {
                    VmirTerm::Jump(t) => retarget(t),
                    VmirTerm::CondJump {
                        then_bb, else_bb, ..
                    } => {
                        retarget(then_bb);
                        retarget(else_bb);
                    }
                    VmirTerm::Djnz {
                        target,
                        fallthrough,
                        ..
                    } => {
                        retarget(target);
                        retarget(fallthrough);
                    }
                    _ => {}
                }
            }
            self.vmir.blocks.push(hoist.pre_block);
        }
        Some(())
    }

    fn ldi8_duff_template(lbl: &str) -> String {
        format!(
            "jp (iy)\n{lbl}:\n{}\njp pe, {lbl}",
            crate::loop_opt::ldi_run_template(8)
        )
    }

    fn try_hoist_ldi8_iy(
        &mut self,
        outer_hdr: BlockId,
        outer_body: &std::collections::BTreeSet<BlockId>,
        inv_cnt_slot: SlotId,
        uid: &mut usize,
        hoists: &mut Vec<Ldi8HoistPlan>,
    ) -> Option<(String, VReg)> {
        let lbl = format!("__aun_ldi8_2d_{}_{}", self.func.id, *uid);
        let mut pre_insts = Vec::with_capacity(10);
        let a0 = self.vmir.new_vreg(RegClass::Acc8);
        if let Some(&cnt_v) = self.slot_vreg.get(&inv_cnt_slot) {
            pre_insts.push(VmirInst::Mov8 {
                dst: a0,
                src: cnt_v,
            });
        } else if let Some(&fsid) = self.slot_frame.get(&inv_cnt_slot) {
            pre_insts.push(VmirInst::LoadFrame8 {
                dst: a0,
                slot: fsid,
                offset: 0,
            });
        } else {
            return None;
        }
        *uid += 1;
        let a1 = self.vmir.new_vreg(RegClass::Acc8);
        pre_insts.push(VmirInst::Neg { dst: a1, src: a0 });
        let a2 = self.emit_alu8_acc(AluOp8::And, a1, VOp8::Imm(7), &mut pre_insts);
        let a3 = self.emit_alu8_acc(AluOp8::Add, a2, VOp8::VReg(a2), &mut pre_insts);
        let (z_hi, lo_g) = (
            self.vmir.new_vreg(RegClass::Gpr8),
            self.emit_mov8_to(a3, RegClass::Gpr8, &mut pre_insts),
        );
        pre_insts.push(VmirInst::Const8 { dst: z_hi, val: 0 });
        let off16 = self.vmir.new_vreg(RegClass::BcDe16);
        pre_insts.push(VmirInst::PairJoin {
            dst: off16,
            hi: z_hi,
            lo: lo_g,
        });
        let iy_v = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::IY));
        pre_insts.push(VmirInst::Const16 {
            dst: iy_v,
            val: SymExpr::Sym(lbl.clone()),
        });
        pre_insts.push(VmirInst::Add16 {
            dst: iy_v,
            lhs: iy_v,
            rhs: off16,
        });
        let (v_pre, v_hdr) = (self.alloc_vbid(), self.bb_map[&outer_hdr]);
        hoists.push(Ldi8HoistPlan {
            v_hdr,
            v_pre,
            outer_body: outer_body.clone(),
            pre_block: VmirBlock {
                id: v_pre,
                label: None,
                insts: pre_insts,
                term: VmirTerm::Jump(v_hdr),
            },
        });
        Some((lbl, iy_v))
    }

    /// Plans `#885` 8x `ldi` slides for `#[unroll]` 2D `ldir` loops (hoisting `IY` entry setup
    /// into an outer-loop preheader when `IY` is available and the inner `u8` count is invariant).
    #[allow(clippy::type_complexity)]
    fn plan_unrolled_2d_ldi8(
        &mut self,
        mir_cfg: &aun_ir::cfg::Cfg,
        rpo_blocks: &HashSet<BlockId>,
        fn_consts: &HashMap<ValueId, i64>,
        bcl_by_hdr: &HashMap<BlockId, usize>,
        clamp_skip_blocks: &HashSet<BlockId>,
    ) -> (
        Vec<Ldi8HoistPlan>,
        HashMap<(usize, usize), (String, VReg)>,
        HashMap<BlockId, Ldi8BclSite>,
    ) {
        let (mut hoists, mut asm_sites, mut bcl_sites) =
            (Vec::new(), HashMap::new(), HashMap::new());
        if !self.func.unroll_hints.values().any(|&p| p > 0) {
            return (hoists, asm_sites, bcl_sites);
        }
        let val_load_slot: HashMap<ValueId, SlotId> = self
            .func
            .blocks
            .iter()
            .flat_map(|bb| &bb.insts)
            .filter_map(|i| match i {
                IrInst::LoadLocal { dst, slot, ty } if self.program.type_size(ty) == 1 => {
                    Some((*dst, *slot))
                }
                _ => None,
            })
            .collect();
        let bb_index: HashMap<BlockId, usize> = self
            .func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, bb)| (bb.id, i))
            .collect();
        let (entry_id, mut uid, mut claimed) = (self.func.blocks[0].id, 0usize, HashSet::new());

        for lp in mir_cfg.natural_loops() {
            if !claimed.insert(lp.header)
                || lp.header == entry_id
                || !rpo_blocks.contains(&lp.header)
                || clamp_skip_blocks.contains(&lp.header)
                || !lp
                    .body
                    .iter()
                    .any(|b| self.func.unroll_hints.get(b).is_some_and(|&p| p > 0))
                || !mir_cfg
                    .preds(lp.header)
                    .iter()
                    .any(|p| rpo_blocks.contains(p) && !lp.body.contains(p))
            {
                continue;
            }
            let (mut written, mut ldir_asms, mut bcl_cands, mut ok) =
                (HashSet::new(), Vec::new(), Vec::new(), true);
            for &bid in &lp.body {
                if let Some(&bcl_idx) = bcl_by_hdr.get(&bid)
                    && bid != lp.header
                {
                    if self.fa.byte_copy_loops[bcl_idx].is_u8_cnt {
                        bcl_cands.push(bid);
                    }
                    continue;
                }
                let Some(&bi) = bb_index.get(&bid) else {
                    continue;
                };
                for (ii, inst) in self.func.blocks[bi].insts.iter().enumerate() {
                    match inst {
                        IrInst::StoreLocal { slot, .. } => {
                            written.insert(*slot);
                        }
                        IrInst::Call { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::ExternCall { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. } => {
                            ok = false;
                            break;
                        }
                        IrInst::InlineAsm(asm) => {
                            let has_r = |n: &str| {
                                asm.inputs.iter().any(|(r, _, _)| r.eq_ignore_ascii_case(n))
                            };
                            let u8_ldir = asm.template.trim() == "ldir"
                                && asm.outputs.is_empty()
                                && asm.dst.is_none()
                                && asm.inputs.len() == 4
                                && has_r("hl")
                                && has_r("de")
                                && asm.inputs.iter().any(|(r, v, _)| {
                                    r.eq_ignore_ascii_case("b") && fn_consts.get(v) == Some(&0)
                                });
                            if !u8_ldir {
                                ok = false;
                                break;
                            }
                            if let Some((_, cv, _)) = asm
                                .inputs
                                .iter()
                                .find(|(r, _, _)| r.eq_ignore_ascii_case("c"))
                                && let Some(&cs) = val_load_slot.get(cv)
                            {
                                ldir_asms.push((bi, ii, cs));
                            }
                        }
                        _ => {}
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }
            let is_inv = |s: SlotId| {
                !written.contains(&s)
                    && !self
                        .fa
                        .escaped_locals
                        .get(s as usize)
                        .copied()
                        .unwrap_or(true)
            };
            if self.can_use_iy && ldir_asms.len() == 1 && bcl_cands.is_empty() {
                let (abi, aii, inv) = ldir_asms[0];
                if is_inv(inv)
                    && let Some(site) =
                        self.try_hoist_ldi8_iy(lp.header, &lp.body, inv, &mut uid, &mut hoists)
                {
                    asm_sites.insert((abi, aii), site);
                }
            } else if bcl_cands.len() == 1 && ldir_asms.is_empty() {
                let bcl_hdr = bcl_cands[0];
                let bcl = &self.fa.byte_copy_loops[bcl_by_hdr[&bcl_hdr]];
                let (mut const_cnt, mut inv_cand, mut mixed) = (None, None, false);
                for &bid in &lp.body {
                    if bid == bcl.hdr_bb || bid == bcl.step_bb {
                        continue;
                    }
                    let Some(&bi) = bb_index.get(&bid) else {
                        continue;
                    };
                    for inst in &self.func.blocks[bi].insts {
                        let IrInst::StoreLocal { slot, val, .. } = inst else {
                            continue;
                        };
                        if *slot != bcl.cnt_slot {
                            continue;
                        }
                        if let Some(&c) = fn_consts.get(val)
                            && (1..=255).contains(&c)
                        {
                            let k = c as u16;
                            mixed |= inv_cand.is_some() || const_cnt.is_some_and(|p| p != k);
                            const_cnt = Some(k);
                        } else if let Some(&ss) = val_load_slot.get(val)
                            && ss != bcl.cnt_slot
                            && is_inv(ss)
                        {
                            mixed |= const_cnt.is_some() || inv_cand.is_some_and(|p| p != ss);
                            inv_cand = Some(ss);
                        } else {
                            mixed = true;
                        }
                    }
                }
                if mixed {
                    continue;
                }
                if let Some(count) = const_cnt {
                    let lbl = format!("__aun_ldi8_2d_{}_{}", self.func.id, uid);
                    uid += 1;
                    bcl_sites.insert(bcl_hdr, Ldi8BclSite::ConstCount { lbl, count });
                } else if self.can_use_iy
                    && let Some(inv) = inv_cand
                    && let Some((lbl, iy_v)) =
                        self.try_hoist_ldi8_iy(lp.header, &lp.body, inv, &mut uid, &mut hoists)
                {
                    bcl_sites.insert(bcl_hdr, Ldi8BclSite::HoistedIy { lbl, iy_v });
                }
            }
        }
        (hoists, asm_sites, bcl_sites)
    }

    pub(super) fn alloc_vbid(&mut self) -> VBlockId {
        let id = VBlockId(self.next_vbid);
        self.next_vbid += 1;
        id
    }

    /// Flushes the current in-progress VMIR block chunk with `term` and switches active emission
    /// to `next_vbid`, preserving entry block `0` at `lowered[0]` even when `bb0` splits.
    pub(super) fn split_cur_block(
        &mut self,
        insts: &mut Vec<VmirInst>,
        term: VmirTerm,
        next_vbid: VBlockId,
    ) {
        self.split_cur_block_labeled(insts, None, term, next_vbid);
    }

    /// Flushes the current block with an optional explicit label and switches to `next_vbid`.
    pub(super) fn split_cur_block_labeled(
        &mut self,
        insts: &mut Vec<VmirInst>,
        label: Option<String>,
        term: VmirTerm,
        next_vbid: VBlockId,
    ) {
        let blk = VmirBlock {
            id: self.cur_vbid,
            label,
            insts: std::mem::take(insts),
            term,
        };
        if self.cur_first_block.is_none() {
            self.cur_first_block = Some(blk);
        } else {
            self.extra_blocks.push(blk);
        }
        self.cur_vbid = next_vbid;
    }

    fn lower_terminator(
        &mut self,
        term: &Terminator,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        match term {
            Terminator::Goto(target) => Some(VmirTerm::Jump(self.bb_map[target])),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let a = self.materialize_acc8(*cond, insts)?;
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Or,
                    dst: None,
                    lhs: a,
                    rhs: VOp8::VReg(a),
                });
                Some(VmirTerm::CondJump {
                    cond: Cond::NZ,
                    then_bb: self.bb_map[then_bb],
                    else_bb: self.bb_map[else_bb],
                })
            }
            Terminator::Return(val) => {
                if let Some(ref src_name) = self.func.interrupt_source {
                    if val.is_some() {
                        return None;
                    }
                    if let Some(target) = &self.program.target {
                        for ic in &target.interrupt_controllers {
                            if let Some(src) = ic.sources.iter().find(|s| &s.name == src_name) {
                                let ops = if !src.rearm.is_empty() {
                                    &src.rearm
                                } else {
                                    &ic.default_rearm
                                };
                                for op in ops {
                                    self.lower_port_write_op(op, insts)?;
                                }
                            }
                        }
                    }
                    return Some(VmirTerm::Reti);
                }
                let mut vals = Vec::new();
                if let Some(v) = *val {
                    if is_scalar_32(self.program, &self.func.ret_ty) {
                        let (lo, hi) = self.materialize_pair32(v, insts)?;
                        vals.push((lo, PhysLoc::Reg16(PhysReg16::DE)));
                        vals.push((hi, PhysLoc::Reg16(PhysReg16::HL)));
                    } else {
                        let loc = abi_ret_loc(self.program, &self.func.ret_ty)??;
                        let vr = self.materialize_vreg(v, insts)?;
                        vals.push((vr, loc));
                    }
                }
                Some(VmirTerm::Ret { cond: None, vals })
            }
            Terminator::Unreachable => Some(VmirTerm::Unreachable),
            Terminator::Switch(sw) => self.lower_switch(sw, insts),
        }
    }
}
