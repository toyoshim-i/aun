//! Target-independent intermediate representation (`aun-ir`) and middle-end passes.

pub mod add_carry;
pub mod analysis;
pub mod backend;
pub mod bcd;
pub mod bitcount;
pub mod blob_synth;
pub use bitcount::BitCountOp;
pub mod c_header;
pub mod call_graph;
pub mod cfg;
pub mod checks;
pub mod cluster;
pub mod cluster_osr;
pub mod codegen_util;
pub mod const_div;
pub mod cost_model;
mod critical_context;
mod cubic;
pub mod disk_cache;
pub mod finite;

pub use cost_model::{DefaultCostModel, TargetCostModel};
pub mod byte_shift;
pub mod frame_alloc;
pub mod gvn;
pub mod inline;
pub mod known_bits;
pub mod le16;
pub mod licm;
pub mod lir_opt;
pub mod loop_opt;
mod loop_shadow;
pub mod opt;
pub mod osr;
pub mod outline;
pub mod overlay;
pub mod parallel;
pub mod pipeline;
pub mod regalloc;
pub mod rotate;
pub mod saturating;
pub mod sccp;
pub mod schedule;
pub mod select;
pub mod slice_params;
pub mod specialize;
pub mod ssa;
pub mod state_exit;
pub mod switch_detect;
pub mod tabulate;
mod target;
pub mod timings;
pub mod transition;
pub mod verify;
pub mod vrp;

pub use target::*;

use std::collections::HashMap;
use std::fmt;

pub type ValueId = u32;
pub type SlotId = u32;
pub type BlockId = u32;

/// Source span identifier mapped to `file:line:col` for diagnostics and `.sym` manifests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Span {
    pub file_id: u16,
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub const fn new(file_id: u16, start: u32, end: u32) -> Self {
        Self {
            file_id,
            start,
            end,
        }
    }
}

/// Dynamic check categories that can be toggled globally or per module/function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CheckKind {
    Bounds,
    Transition,
    Overflow,
    Bank,
}

/// Runtime panic codes emitted to the user-defined `#[panic_handler]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PanicCode {
    Bounds = 1,
    InvalidHandle = 2,
    InvalidTransition = 3,
    Overflow = 4,
    DivByZero = 5,
    BankMismatch = 6,
    AssertionFailed = 7,
    UserPanic = 8,
    InvalidEnum = 9,
    InvalidBcd = 10,
}

impl PanicCode {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "Bounds" => Some(Self::Bounds),
            "InvalidHandle" => Some(Self::InvalidHandle),
            "InvalidTransition" => Some(Self::InvalidTransition),
            "Overflow" => Some(Self::Overflow),
            "DivByZero" => Some(Self::DivByZero),
            "BankMismatch" => Some(Self::BankMismatch),
            "AssertionFailed" => Some(Self::AssertionFailed),
            "UserPanic" => Some(Self::UserPanic),
            "InvalidEnum" => Some(Self::InvalidEnum),
            "InvalidBcd" => Some(Self::InvalidBcd),
            _ => None,
        }
    }
}

/// Arithmetic overflow behavior selected by operator (`+`, `+|`, `+%`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArithMode {
    Checked,
    Wrapping,
    Saturating,
}

/// Base integer width and signedness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IntType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
}

impl IntType {
    pub const fn byte_size(self) -> u16 {
        match self {
            IntType::U8 | IntType::I8 => 1,
            IntType::U16 | IntType::I16 => 2,
            IntType::U32 | IntType::I32 => 4,
        }
    }

    pub const fn bit_width(self) -> u8 {
        (self.byte_size() * 8) as u8
    }

    pub const fn is_signed(self) -> bool {
        matches!(self, IntType::I8 | IntType::I16 | IntType::I32)
    }

    pub const fn min_i64(self) -> i64 {
        match self {
            IntType::U8 | IntType::U16 | IntType::U32 => 0,
            IntType::I8 => i8::MIN as i64,
            IntType::I16 => i16::MIN as i64,
            IntType::I32 => i32::MIN as i64,
        }
    }

    pub const fn max_i64(self) -> i64 {
        match self {
            IntType::U8 => u8::MAX as i64,
            IntType::I8 => i8::MAX as i64,
            IntType::U16 => u16::MAX as i64,
            IntType::I16 => i16::MAX as i64,
            IntType::U32 => u32::MAX as i64,
            IntType::I32 => i32::MAX as i64,
        }
    }
}

impl fmt::Display for IntType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            IntType::U8 => "u8",
            IntType::I8 => "i8",
            IntType::U16 => "u16",
            IntType::I16 => "i16",
            IntType::U32 => "u32",
            IntType::I32 => "i32",
        };
        f.write_str(s)
    }
}

/// Core lowered IR type.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IrType {
    Unit,
    Never,
    Bool,
    /// Front-end 1-bit integer (`u1`); erased to [`IrType::Bool`] after type checking.
    U1,
    Int(IntType),
    /// Nominal front-end enum; erased to its representation after type checking.
    Enum {
        name: String,
        repr: IntType,
    },
    Fixed {
        base: IntType,
        frac_bits: u8,
    },
    /// Packed, unsigned decimal; odd widths reserve the highest nibble as zero.
    Bcd {
        digits: u8,
    },
    Struct(u32),
    Machine(u32),
    Array {
        elem: Box<IrType>,
        len: u32,
    },
    Pool {
        elem: Box<IrType>,
        capacity: u16,
    },
    Queue {
        elem: Box<IrType>,
        capacity: u16,
    },
    Handle(Box<IrType>),
    Ref {
        mutable: bool,
        inner: Box<IrType>,
    },
    /// Storable 2-byte pointer to a volatile scalar (`&volatile T` / `&mut volatile T`).
    VolatileRef {
        mutable: bool,
        inner: Box<IrType>,
    },
    /// Storable 2-byte typed `extern "asm"` function pointer (index into `IrProgram::fn_ptr_sigs`).
    FnPtr(u32),
    Slice {
        mutable: bool,
        elem: Box<IrType>,
    },
    ConstSlice(Box<IrType>),
}

impl IrType {
    pub fn byte_size(&self, structs: &[StructDef]) -> u16 {
        self.byte_size_with_machines(structs, &[])
    }

    pub fn byte_size_with_machines(&self, structs: &[StructDef], machines: &[MachineDef]) -> u16 {
        self.byte_size_with_layout(structs, machines, TargetArch::Z80.data_layout())
    }

    pub fn byte_size_u32_with_layout(
        &self,
        structs: &[StructDef],
        machines: &[MachineDef],
        layout: DataLayout,
    ) -> u32 {
        match self {
            IrType::Unit | IrType::Never => 0,
            IrType::Bool | IrType::U1 => 1,
            IrType::Int(i) | IrType::Enum { repr: i, .. } => u32::from(i.byte_size()),
            IrType::Fixed { base, .. } => u32::from(base.byte_size()),
            IrType::Bcd { digits } => u32::from(*digits).div_ceil(2),
            IrType::Struct(id) => u32::from(structs[*id as usize].size),
            IrType::Machine(id) => u32::from(
                machines
                    .get(*id as usize)
                    .map(|m| m.total_size)
                    .unwrap_or(2),
            ),
            IrType::Array { elem, len } => elem
                .byte_size_u32_with_layout(structs, machines, layout)
                .saturating_mul(*len),
            IrType::Pool { elem, capacity } => {
                // Element storage + 1-byte alive bitmap per 8 slots (rounded up)
                let cap = u32::from(*capacity);
                let elem_bytes = elem
                    .byte_size_u32_with_layout(structs, machines, layout)
                    .saturating_mul(cap);
                elem_bytes.saturating_add(cap.div_ceil(8))
            }
            IrType::Queue { elem, capacity } => {
                // Ring storage [T; N] + 1-byte head + 1-byte tail
                let cap = u32::from(*capacity);
                let elem_bytes = elem
                    .byte_size_u32_with_layout(structs, machines, layout)
                    .saturating_mul(cap);
                elem_bytes.saturating_add(2)
            }
            IrType::Handle(_) => 1, // Always 1-byte u8 (AD-12)
            IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::FnPtr(_) => {
                u32::from(layout.pointer_bytes)
            }
            IrType::Slice { .. } | IrType::ConstSlice(_) => u32::from(layout.slice_bytes),
        }
    }

    pub fn byte_size_with_layout(
        &self,
        structs: &[StructDef],
        machines: &[MachineDef],
        layout: DataLayout,
    ) -> u16 {
        self.byte_size_u32_with_layout(structs, machines, layout)
            .min(u32::from(u16::MAX)) as u16
    }

    pub fn is_ref(&self) -> bool {
        matches!(self, IrType::Ref { .. })
    }

    pub fn is_scalar(&self) -> bool {
        matches!(
            self,
            IrType::Bool
                | IrType::U1
                | IrType::Int(_)
                | IrType::Enum { .. }
                | IrType::Fixed { .. }
                | IrType::Handle(_)
                | IrType::Ref { .. }
                | IrType::VolatileRef { .. }
                | IrType::FnPtr(_)
                | IrType::Slice { .. }
                | IrType::ConstSlice(_)
        )
    }

    pub fn is_aggregate(&self) -> bool {
        !self.is_scalar() && !matches!(self, IrType::Unit | IrType::Never)
    }
}

#[derive(Debug, Clone)]
pub struct StructDef {
    pub name: String,
    pub fields: Vec<(String, IrType, u16)>,
    pub size: u16,
    /// Explicit minimum alignment (`>= 1`) declared via `#[align(N)]` on the struct or its fields.
    pub align: u16,
    pub export_asm_layout: Option<String>,
}

/// Nominal integer-backed enum definition (retained for asm layout equates).
#[derive(Debug, Clone)]
pub struct EnumDef {
    pub name: String,
    pub repr: IntType,
    pub variants: Vec<(String, i64)>,
    pub export_asm_layout: Option<String>,
}

#[derive(Debug, Clone)]
pub struct StateDef {
    pub id: u8,
    pub name: String,
    pub parent: Option<u8>,
    pub is_leaf: bool,
    pub initial_child: Option<u8>,
    pub leaf_range: (u8, u8),
    pub fields: Vec<(String, IrType, u16)>,
    pub size: u16,
    pub on_enter: Option<u32>,
    pub on_exit: Option<u32>,
    pub methods: HashMap<String, u32>,
    pub overlay_slot: Option<String>,
    pub swap_boundary: bool,
    pub code_space: Option<String>,
    /// Additional disjoint code spaces listed on `#[swap_boundary(Space1, Space2, ...)]` (#69).
    pub extra_code_spaces: Vec<String>,
}

/// First-class state machine definition with overlaid state-local RAM (*Uchiguri*).
#[derive(Debug, Clone)]
pub struct MachineDef {
    pub id: u32,
    pub name: String,
    pub strict_transitions: bool,
    pub smc: bool,
    pub shared_fields: Vec<(String, IrType, u16)>,
    pub states: Vec<StateDef>,
    pub initial_state: u8,
    /// Bitmask of permitted target states per source state ID.
    pub transitions: Vec<u32>,
    /// Byte offset of the 2-byte state tag field, whose first byte is the state ID.
    pub tag_offset: u16,
    /// Byte offset where mutually exclusive state-local fields are overlaid.
    pub payload_offset: u16,
    /// Total byte size = `payload_offset + max(state.size)`.
    pub total_size: u16,
}

impl MachineDef {
    pub fn is_transition_allowed(&self, from: u8, to: u8) -> bool {
        self.transitions
            .get(from as usize)
            .is_some_and(|&mask| (mask & (1u32 << to)) != 0)
    }

    /// Returns root-to-`state_id` inclusive ancestor IDs.
    pub fn ancestors(&self, mut state_id: u8) -> Vec<u8> {
        let mut chain = Vec::new();
        for _ in 0..=self.states.len() {
            let Some(st) = self.states.get(state_id as usize) else {
                break;
            };
            chain.push(state_id);
            match st.parent {
                Some(p) if p != state_id => state_id = p,
                _ => break,
            }
        }
        chain.reverse();
        chain
    }

    /// Returns `true` if `anc == desc` or `anc` is a strict ancestor of `desc`.
    pub fn is_ancestor(&self, anc: u8, mut desc: u8) -> bool {
        for _ in 0..=self.states.len() {
            if desc == anc {
                return true;
            }
            match self.states.get(desc as usize).and_then(|s| s.parent) {
                Some(p) if p != desc => desc = p,
                _ => return false,
            }
        }
        false
    }

    /// Returns the lowest common ancestor state ID of `a` and `b` (`None` if LCA is machine root).
    pub fn lca(&self, a: u8, b: u8) -> Option<u8> {
        let aa = self.ancestors(a);
        let ab = self.ancestors(b);
        let mut common = None;
        for (&x, &y) in aa.iter().zip(ab.iter()) {
            if x == y {
                common = Some(x);
            } else {
                break;
            }
        }
        common
    }

    /// The innermost state that stays active in a transition between leaves (`None` if only the
    /// machine does). A self-transition leaves its state and enters it again.
    fn kept_state(&self, from: u8, to: u8) -> Option<u8> {
        if from == to {
            self.states.get(from as usize).and_then(|s| s.parent)
        } else {
            self.lca(from, to)
        }
    }

    fn states_below(&self, kept: Option<u8>, leaf: u8) -> Vec<u8> {
        let mut chain = self.ancestors(leaf);
        chain.retain(|&s| kept.is_none_or(|k| s != k && self.is_ancestor(k, s)));
        chain
    }

    /// States left by a transition, innermost first: the order of their `on_exit` hooks.
    pub fn left_states(&self, from: u8, to: u8) -> Vec<u8> {
        let mut left = self.states_below(self.kept_state(from, to), from);
        left.reverse();
        left
    }

    /// States entered by a transition, outermost first: the order of their `on_enter` hooks.
    pub fn entered_states(&self, from: u8, to: u8) -> Vec<u8> {
        self.states_below(self.kept_state(from, to), to)
    }

    /// Returns `true` if entering `state_id` defines a code/memory swap boundary.
    pub fn is_boundary_state(&self, state_id: u8) -> bool {
        self.states
            .get(state_id as usize)
            .is_some_and(|s| s.swap_boundary || s.overlay_slot.is_some())
    }

    /// Nearest enclosing ancestor (including `state_id`) that declares a swap/overlay boundary.
    pub fn enclosing_boundary(&self, mut state_id: u8) -> Option<u8> {
        for _ in 0..=self.states.len() {
            let st = self.states.get(state_id as usize)?;
            if st.swap_boundary || st.overlay_slot.is_some() {
                return Some(state_id);
            }
            match st.parent {
                Some(p) if p != state_id => state_id = p,
                _ => return None,
            }
        }
        None
    }

    /// Follows `initial_child` links down to a leaf state ID.
    pub fn resolve_to_leaf(&self, mut state_id: u8) -> u8 {
        for _ in 0..=self.states.len() {
            let Some(st) = self.states.get(state_id as usize) else {
                break;
            };
            if st.is_leaf {
                return state_id;
            }
            match st.initial_child {
                Some(c) if c != state_id => state_id = c,
                _ => break,
            }
        }
        state_id
    }
}

/// Target memory address space classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum IrAddrSpace {
    #[default]
    Flat,
    Code,
    Ram,
    SramCode,
    StateFrame,
    DirectPage,
    Data,
    IData,
    XData,
}

impl IrAddrSpace {
    pub fn parse_name(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "flat" => Some(Self::Flat),
            "code" | "rom" | "flash" | "xip" => Some(Self::Code),
            "ram" | "sram" => Some(Self::Ram),
            "sram_code" | "sramcode" | "fast_code" | "ram_code" => Some(Self::SramCode),
            "state_frame" | "stateframe" | "state_ram" | "stateram" => Some(Self::StateFrame),
            "direct_page" | "directpage" | "dp" | "zero_page" | "zeropage" | "zp" => {
                Some(Self::DirectPage)
            }
            "data" => Some(Self::Data),
            "idata" => Some(Self::IData),
            "xdata" | "xram" => Some(Self::XData),
            _ => None,
        }
    }
}

/// Hardware memory space or stack region (`space` / `stack`).
#[derive(Debug, Clone)]
pub struct SpaceDef {
    pub name: String,
    pub kind: IrAddrSpace,
    pub start: u32,
    pub end: u32,
}

/// Single bank within a `bank_group`.
#[derive(Debug, Clone)]
pub struct BankDef {
    pub name: String,
    pub start: u16,
    pub end: u16,
    pub requires_di: bool,
}

impl BankDef {
    pub fn overlaps(&self, other: &BankDef) -> bool {
        self.start <= other.end && other.start <= self.end
    }
}

/// Port write action inside a bank switch or interrupt rearm block.
#[derive(Debug, Clone)]
pub struct PortWriteOp {
    pub port: u8,
    pub val_expr: String,
}

/// Multi-banked address window (`bank_group`).
#[derive(Debug, Clone)]
pub struct BankGroupDef {
    pub name: String,
    pub start: u16,
    pub end: u16,
    pub banks: Vec<BankDef>,
    pub default_banks: Vec<String>,
    /// `(target_bank_combo, raw port writes)`
    pub switches: Vec<(Vec<String>, Vec<PortWriteOp>)>,
}

/// Single interrupt source inside an `interrupt_controller`.
#[derive(Debug, Clone)]
pub struct IntSourceDef {
    pub name: String,
    pub mode: String,
    pub vector_addr: u16,
    pub rearm: Vec<PortWriteOp>,
}

/// Hardware interrupt controller declaration.
#[derive(Debug, Clone)]
pub struct IntCtrlDef {
    pub name: String,
    pub disable_asm: String,
    pub enable_asm: String,
    /// Optional target-independent interrupt vector table `(base_addr, entry_count)` (#828).
    pub vector_table: Option<(u16, u16)>,
    /// Controller-level default rearm port writes applied to ISRs without per-source `rearm`
    /// and to the synthesized spurious-interrupt handler (#828).
    pub default_rearm: Vec<PortWriteOp>,
    pub sources: Vec<IntSourceDef>,
}

/// Code overlay slot loaded from disk (`overlay_slot`).
#[derive(Debug, Clone)]
pub struct OverlaySlotDef {
    pub name: String,
    pub start: u16,
    pub end: u16,
    pub space: Option<String>,
    pub load_fn: Option<String>,
}

/// Top-level compiled IR program.
/// Optimization priority goal (per-program default and per-function override).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptGoal {
    #[default]
    Speed,
    Size,
}

/// Signature of a typed `extern "asm"` function pointer (`IrType::FnPtr(sig_id)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrFnPtrSig {
    pub params: Vec<(IrType, String)>,
    pub ret: Option<(IrType, String)>,
    pub clobbers: Option<Vec<String>>,
    pub requires_di: bool,
    pub requires_banks: Vec<String>,
    pub wcet_tstates: Option<u32>,
    pub stack_bytes: Option<u16>,
}

/// Assembly body and export metadata for a `#[naked]` function registered in `IrProgram::externs` (#177).
#[derive(Debug, Clone)]
pub struct NakedAsmBody {
    /// Assembly template with `@aun_sym(...)` placeholders and local labels.
    pub template: String,
    /// `true` if declared `pub fn` (exported with `.globl` / `::` in `sdasz80`).
    pub is_pub: bool,
    /// Optional `#[export]` / `#[export("...")]` explicit ABI symbol name.
    pub export_name: Option<String>,
}

/// Explicit recursion budget declared via `#[reentrant(max_depth = N)]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReentrantBudget {
    /// Maximum allowed concurrent active frames (`N >= 1`).
    pub max_depth: u16,
    /// `true` only when the function enforces its budget with a terminating entry
    /// `if !recursion_budget_ok() { return ...; }` guard so static stack analysis
    /// can prove a finite stack bound.
    pub enforced: bool,
}

#[derive(Debug, Clone, Default)]
pub struct IrProgram {
    pub target: Option<TargetDef>,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub machines: Vec<MachineDef>,
    pub globals: Vec<IrGlobal>,
    pub externs: Vec<IrExternFn>,
    pub fn_ptr_sigs: Vec<IrFnPtrSig>,
    /// Function symbol and promised stack bytes at typed coercions, before DCE.
    pub fn_stack_checks: std::collections::BTreeSet<(String, u16)>,
    pub functions: Vec<IrFunction>,
    pub sites: Vec<Span>,
    /// Assembly bodies for `#[naked]` functions (`extern_id -> NakedAsmBody`) (#177).
    pub naked_bodies: HashMap<u32, NakedAsmBody>,
    /// `#[naked]` per-state method implementations: `(machine_id, method_name) -> { state_id -> extern_id }` (#177).
    pub naked_state_methods: HashMap<(u32, String), HashMap<u8, u32>>,
    /// Synthetic dispatch-entry `extern_id` for `#[naked]` machine methods: `(machine_id, method_name) -> extern_id` (#177).
    pub naked_dispatch_externs: HashMap<(u32, String), u32>,
    /// Compiled source file paths indexed by `Span::file_id`.
    pub source_files: Vec<String>,
    /// Default optimization goal (`Speed` unless overridden by `aun.toml` or `--opt`).
    pub opt_goal: OptGoal,
    /// Optional binary-image entry function pinned at `code_origin` (`#[entry]` or `aun.toml` `entry_fn`).
    pub entry_fn: Option<u32>,
    /// Optional XIP-resident pre-initialization hook (`#[pre_init]`) called at startup before
    /// SRAM code copy, `.bss` zero-fill, and `.data` initializer copy (#929).
    pub pre_init_fn: Option<u32>,
}

impl IrProgram {
    /// Looks up a function by its `id` (`O(1)` when densely indexed).
    pub fn func(&self, fn_id: u32) -> Option<&IrFunction> {
        self.functions
            .get(fn_id as usize)
            .filter(|f| f.id == fn_id)
            .or_else(|| self.functions.iter().find(|f| f.id == fn_id))
    }

    /// Mutably looks up a function by its `id`.
    pub fn func_mut(&mut self, fn_id: u32) -> Option<&mut IrFunction> {
        let fast = self
            .functions
            .get(fn_id as usize)
            .is_some_and(|f| f.id == fn_id);
        if fast {
            self.functions.get_mut(fn_id as usize)
        } else {
            self.functions.iter_mut().find(|f| f.id == fn_id)
        }
    }

    pub fn fn_opt_goal(&self, fn_id: u32) -> OptGoal {
        self.func(fn_id)
            .and_then(|f| f.opt_goal)
            .unwrap_or(self.opt_goal)
    }

    pub fn fn_source_file(&self, fn_id: u32) -> Option<&str> {
        let fid = self.func(fn_id)?.source_file?;
        self.source_files.get(fid as usize).map(String::as_str)
    }
    pub fn intern_site(&mut self, span: Span) -> u16 {
        let id = self.sites.len() as u16;
        self.sites.push(span);
        id
    }

    pub fn data_layout(&self) -> DataLayout {
        self.target
            .as_ref()
            .map(TargetDef::data_layout)
            .unwrap_or_else(|| TargetArch::Z80.data_layout())
    }

    pub fn type_size(&self, ty: &IrType) -> u16 {
        ty.byte_size_with_layout(&self.structs, &self.machines, self.data_layout())
    }

    pub fn type_size_u32(&self, ty: &IrType) -> u32 {
        ty.byte_size_u32_with_layout(&self.structs, &self.machines, self.data_layout())
    }

    /// Returns `(dst, byte_size)` for any IR instruction that produces a value,
    /// using this program's target [`DataLayout`]. Comparison `BinOp`s return `1` (bool).
    pub fn inst_dst_and_size(&self, inst: &IrInst) -> Option<(ValueId, u16)> {
        let ptr_sz = self.data_layout().pointer_bytes;
        let slice_sz = self.data_layout().slice_bytes;
        match inst {
            IrInst::ConstInt { dst, ty, .. } => Some((*dst, self.type_size(ty))),
            IrInst::ConstBool { dst, .. } => Some((*dst, 1)),
            IrInst::BitCount { dst, .. } => Some((*dst, 1)),
            IrInst::FixedInt { dst, base, .. } => Some((*dst, base.byte_size())),
            IrInst::LoadLocal { dst, ty, .. }
            | IrInst::LoadPtr { dst, ty, .. }
            | IrInst::UnOp { dst, ty, .. }
            | IrInst::Cast { dst, to_ty: ty, .. }
            | IrInst::Select { dst, ty, .. }
            | IrInst::Phi { dst, ty, .. } => Some((*dst, self.type_size(ty))),
            IrInst::BinOp { dst, op, ty, .. } => {
                let sz = match op {
                    IrBinOp::Eq
                    | IrBinOp::Ne
                    | IrBinOp::Lt
                    | IrBinOp::Le
                    | IrBinOp::Gt
                    | IrBinOp::Ge => 1,
                    _ => self.type_size(ty),
                };
                Some((*dst, sz))
            }
            IrInst::AddrLocal { dst, .. }
            | IrInst::AddrGlobal { dst, .. }
            | IrInst::AddrFn { dst, .. }
            | IrInst::FieldAddr { dst, .. }
            | IrInst::IndexAddr { dst, .. }
            | IrInst::SlicePtr { dst, .. }
            | IrInst::PoolElemAddr { dst, .. } => Some((*dst, ptr_sz)),
            IrInst::MakeSlice { dst, .. } => Some((*dst, slice_sz)),
            IrInst::SliceLen { dst, .. } => Some((*dst, 2)),
            IrInst::Call {
                dst: Some(dst),
                func,
                ..
            } => {
                let sz = self
                    .functions
                    .iter()
                    .find(|f| f.id == *func)
                    .map(|f| self.type_size(&f.ret_ty))
                    .unwrap_or(0);
                Some((*dst, sz))
            }
            IrInst::CallIndirect {
                dst: Some(dst),
                sig,
                ..
            } => {
                let sz = sig
                    .and_then(|sid| self.fn_ptr_sigs.get(sid as usize))
                    .and_then(|s| s.ret.as_ref())
                    .map(|(ty, _)| self.type_size(ty))
                    .unwrap_or(0);
                Some((*dst, sz))
            }
            IrInst::ExternCall {
                dst: Some(dst),
                extern_fn,
                ..
            } => {
                let sz = self
                    .externs
                    .get(*extern_fn as usize)
                    .and_then(|e| e.ret.as_ref())
                    .map(|(ty, _)| self.type_size(ty))
                    .unwrap_or(0);
                Some((*dst, sz))
            }
            IrInst::InlineAsm(asm) => asm
                .dst
                .as_ref()
                .map(|(_, dst, ty)| (*dst, self.type_size(ty))),
            IrInst::StateDispatch {
                dst: Some(dst),
                machine_id,
                method,
                ..
            } => {
                let sz = self
                    .machines
                    .get(*machine_id as usize)
                    .and_then(|m| {
                        m.states.iter().find_map(|s| {
                            s.methods.iter().find(|(name, _)| *name == method).and_then(
                                |(_, fid)| {
                                    self.functions
                                        .iter()
                                        .find(|f| f.id == *fid)
                                        .map(|f| self.type_size(&f.ret_ty))
                                },
                            )
                        })
                    })
                    .unwrap_or(0);
                Some((*dst, sz))
            }
            IrInst::StateTag { dst, .. }
            | IrInst::PoolAlloc { dst, .. }
            | IrInst::QueuePush { dst, .. }
            | IrInst::QueuePop { dst, .. }
            | IrInst::QueueIsEmpty { dst, .. }
            | IrInst::QueueLen { dst, .. }
            | IrInst::PortIn { dst, .. }
            | IrInst::PortBitIn { dst, .. }
            | IrInst::BcdCompare { dst, .. }
            | IrInst::BcdChain { dst, .. }
            | IrInst::BcdChainConst { dst: Some(dst), .. }
            | IrInst::BcdShiftByte { dst, .. } => Some((*dst, 1)),
            IrInst::BcdByte { dst, .. } => Some((*dst, 2)),
            IrInst::AddCarry { dst, part, ty, .. } => Some((
                *dst,
                match part {
                    CarryPart::Sum => ty.byte_size(),
                    CarryPart::Carry => 1,
                },
            )),
            _ => None,
        }
    }

    /// Returns `true` if `func` is a hardware ISR (`#[interrupt]`) or C-side ISR entry (`#[isr_entry]`).
    pub fn is_isr_root(&self, func: &IrFunction) -> bool {
        func.is_isr_root()
    }

    /// Returns the interrupt priority level of `func` if it is an ISR root (`Some(0)` default).
    pub fn isr_priority(&self, func: &IrFunction) -> Option<u8> {
        func.isr_priority()
    }
}

/// Static global variable or ROM constant aggregate.
#[derive(Debug, Clone)]
pub struct IrGlobal {
    pub name: String,
    pub ty: IrType,
    pub is_pub: bool,
    pub mutable: bool,
    pub in_rom: bool,
    pub volatile: bool,
    pub fixed_addr: Option<u32>,
    pub is_extern: bool,
    pub align: u16,
    pub soa: bool,
    pub space: Option<String>,
    pub owner_state: Option<(u32, u8)>,
    pub owned_by_irq: Option<String>,
    pub export_name: Option<String>,
    pub zero_on_enter: bool,
    pub export_asm_layout: Option<String>,
    pub init: Vec<u8>,
}

/// Register-explicit FFI declaration (`extern "asm"`).
#[derive(Debug, Clone)]
pub struct IrExternFn {
    pub name: String,
    pub params: Vec<(String, IrType, String)>,
    pub ret: Option<(IrType, String)>,
    pub clobbers: Option<Vec<String>>,
    pub requires_di: bool,
    pub requires_banks: Vec<String>,
    pub fixed_addr: Option<u32>,
    pub no_callback: bool,
    pub owner_state: Option<(u32, u8)>,
    pub wcet_tstates: Option<u32>,
    pub stack_bytes: Option<u16>,
    pub max_iters: Option<u32>,
    pub loop_bounds: HashMap<String, u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrFnTarget {
    Fn(u32),
    Extern(u32),
}

#[derive(Debug, Clone)]
pub struct LocalSlot {
    pub id: SlotId,
    pub name: String,
    pub ty: IrType,
    pub mutable: bool,
    /// Explicit local memory-space annotation (`#[space(Name)] let x: T = ...`, #241).
    pub space: Option<String>,
    /// Verified integer value-range annotation (`u8 in lo..=hi`), preserved past release
    /// assert stripping (#583, #584).
    pub range: Option<(i64, i64)>,
}

impl LocalSlot {
    pub fn new(id: SlotId, name: String, ty: IrType, mutable: bool) -> Self {
        Self {
            id,
            name,
            ty,
            mutable,
            space: None,
            range: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InlineHint {
    #[default]
    Auto,
    Always,
    Never,
}

/// Branch probability hint attached to a `Terminator::Branch` block (`likely` / `unlikely`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchHint {
    /// `then_bb` is the expected hot fallthrough path; `else_bb` is cold.
    Likely,
    /// `else_bb` is the expected hot fallthrough path; `then_bb` is cold.
    Unlikely,
}

impl BranchHint {
    pub const fn inverted(self) -> Self {
        match self {
            Self::Likely => Self::Unlikely,
            Self::Unlikely => Self::Likely,
        }
    }
}

/// IR function (CFG of basic blocks).
#[derive(Debug, Clone)]
pub struct IrFunction {
    pub id: u32,
    pub name: String,
    pub is_pub: bool,
    pub inline_hint: InlineHint,
    /// Explicit `#[hot]` function attribute (mutually exclusive with `#[cold]`).
    pub is_hot: bool,
    /// Explicit `#[cold]` function attribute (stops transitive `#[space(..., recursive)]` propagation).
    pub is_cold: bool,
    pub param_count: usize,
    pub locals: Vec<LocalSlot>,
    pub ret_ty: IrType,
    pub is_test: bool,
    pub expected_panic: Option<PanicCode>,
    pub is_reentrant: bool,
    /// Explicit recursion depth budget for `#[reentrant(max_depth = N)]` functions.
    pub reentrant_budget: Option<ReentrantBudget>,
    pub interrupt_source: Option<String>,
    /// Priority for C-called ISR roots marked `#[isr_entry]` / `#[isr_entry(prio = N)]`.
    pub isr_entry: Option<u8>,
    /// Explicit interrupt priority override for `#[interrupt(Src, prio = N)]`.
    pub isr_priority: Option<u8>,
    pub isr_using: Option<u8>,
    pub allow_regs: Vec<String>,
    pub requires_banks: Vec<String>,
    pub requires_di: bool,
    pub overlay_state: Option<(String, String)>,
    pub owner_state: Option<(u32, u8)>,
    pub mock_target: Option<String>,
    pub export_name: Option<String>,
    pub cycle_budget: Option<(Option<String>, u32)>,
    /// Defining `file_id` (index into `IrProgram::source_files`).
    pub source_file: Option<u16>,
    /// Per-function optimization goal override (`None` inherits `IrProgram::opt_goal`).
    pub opt_goal: Option<OptGoal>,
    /// Explicit `#[specialize(param, ...)]` parameter slot indices (#191).
    pub specialize_params: Vec<usize>,
    /// Explicit function code-space annotation (`#[space(Name)]`).
    pub space: Option<String>,
    /// `true` when `#[space(Name, recursive)]` propagates transitively to callees (#263).
    pub space_recursive: bool,
    /// Non-naked function whose parameter/return registers are pinned via explicit `in REG`
    /// annotations to the target's fixed standard register ABI (#543).
    pub is_fixed_abi: bool,
    /// Explicit `in stack` (callee-pop) parameter indices for non-naked `is_fixed_abi` functions (#699).
    pub fixed_abi_stack_params: Vec<usize>,
    /// Explicit register bindings (`in REG`) for non-naked `is_fixed_abi` parameters (#1055).
    pub param_regs: Vec<Option<String>>,
    /// Explicit return register binding (`-> T in REG`) for non-naked `is_fixed_abi` functions (#1055).
    pub ret_reg: Option<String>,
    /// `true` if this function contains a `match` over an `IrType::Enum` scrutinee,
    /// preserved across enum erasure so `finite::fold_proven_branches` can prune dead arms (#754).
    pub has_enum_match: bool,
    /// `true` if annotated with `#[track_caller]`.
    pub track_caller: bool,
    pub loop_bounds: HashMap<BlockId, u32>,
    pub branch_hints: HashMap<BlockId, BranchHint>,
    /// Optional per-loop target efficiency percentage from `#[unroll(P%)]` (`0..=100`).
    /// `0` suppresses unrolling; `100` requests full unrolling; `1..=99` selects the smallest
    /// exact divisor achieving at least `P%` useful work (`B / (B + J/U) >= P/100`).
    pub unroll_hints: HashMap<BlockId, u8>,
    pub blocks: Vec<BasicBlock>,
    pub next_val: ValueId,
}

impl Default for IrFunction {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            is_pub: false,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            is_cold: false,
            param_count: 0,
            locals: Vec::new(),
            ret_ty: IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            reentrant_budget: None,
            interrupt_source: None,
            isr_entry: None,
            isr_priority: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            source_file: None,
            opt_goal: None,
            specialize_params: Vec::new(),
            space: None,
            space_recursive: false,
            is_fixed_abi: false,
            fixed_abi_stack_params: Vec::new(),
            param_regs: Vec::new(),
            ret_reg: None,
            has_enum_match: false,
            track_caller: false,
            loop_bounds: HashMap::new(),
            branch_hints: HashMap::new(),
            unroll_hints: HashMap::new(),
            blocks: Vec::new(),
            next_val: 0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct BasicBlock {
    pub id: BlockId,
    pub insts: Vec<IrInst>,
    pub term: Terminator,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrBinOp {
    Add,
    Sub,
    Mul,
    /// Fixed-point multiplication rounding toward zero (truncating magnitude instead of flooring).
    MulFixedTrunc,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    /// Rotate an unsigned value left. The count has its own integer type and is taken modulo
    /// the bit width.
    ///
    /// Formed late by [`rotate::form_rotates`] and only for the widths and counts the target's
    /// [`pipeline::TargetOptProfile::native_rotate`] declares.
    RotL,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrUnOp {
    Neg,
    Not,
}

/// Which half of an [`IrInst::AddCarry`] result an instruction yields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CarryPart {
    /// Low `ty.bit_width()` bits, of type `ty`.
    Sum,
    /// Outgoing carry (or borrow), of type `Bool`.
    Carry,
}

/// Category of an [`IrInst::Assert`] instruction for selective `--checks=<list>` retention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssertKind {
    /// User-written `assert!(cond)`.
    User,
    /// Compiler-inserted range-annotation check (parameter, return, assignment, `as!`).
    Range,
    /// Compiler-inserted sub-slice runtime bounds check.
    Bounds,
}

/// Boxed payload for [`IrInst::InlineAsm`] to keep `size_of::<IrInst>()` compact.
#[derive(Debug, Clone)]
pub struct InlineAsmInst {
    pub template: String,
    /// `(reg_name, value, type)` inputs loaded into registers before executing `template`.
    pub inputs: Vec<(String, ValueId, IrType)>,
    /// `(reg_name, dst_addr, elem_type)` memory outputs stored from registers after executing `template`.
    pub outputs: Vec<(String, ValueId, IrType)>,
    /// Optional single direct SSA register output `(reg_name, dst_val, elem_type)` (#269 Phase 2),
    /// avoiding `AddrLocal` escaping and RAM round-trips for `out("reg") local_var`.
    pub dst: Option<(String, ValueId, IrType)>,
    /// `None` when `clobbers(...)` was omitted (conservative fallback);
    /// `Some(vec)` when explicitly specified (including empty `clobbers()`).
    pub clobbers: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub enum IrInst {
    /// Lexicographic comparison of equally wide canonical packed values.
    BcdCompare {
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        digits: u8,
        op: IrBinOp,
    },
    /// Decimal right shift into disjoint or identical packed storage.
    BcdRight {
        out: ValueId,
        val: ValueId,
        digits: u8,
        amount: u8,
    },
    /// Numeric integer conversion into canonical packed storage, modulo 10^digits.
    BcdFromInt {
        out: ValueId,
        val: ValueId,
        int: IntType,
        digits: u8,
    },
    /// Low-to-high packed-byte arithmetic, preserving decimal carry/borrow.
    /// Reads each input byte before writing the corresponding output byte.
    /// Frontend value semantics provide snapshotted input ranges. Returns decimal
    /// overflow/borrow; every output byte, including odd padding, is canonical.
    BcdChain {
        dst: ValueId,
        out: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        digits: u8,
        subtract: bool,
    },
    BcdChainConst {
        dst: Option<ValueId>,
        out: ValueId,
        lhs: ValueId,
        imm0: u8,
        digits: u8,
        subtract: bool,
        in_place: bool,
    },
    /// Decimal byte addition/subtraction. Inputs are canonical packed bytes and
    /// carry/borrow 0 or 1. Result is `(carry_or_borrow << 8) | packed_byte`.
    BcdByte {
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        carry: ValueId,
        subtract: bool,
    },
    /// One half of the exact `ty.bit_width() + 1`-bit result of `lhs + rhs + carry`
    /// (or `lhs - rhs - carry`) on unsigned operands. `carry` is a `Bool`.
    ///
    /// A carry chain step is a `Sum` and a `Carry` with the same operands; either half may be
    /// absent when unused. Pure, so the two halves move and deduplicate like any other
    /// expression, and backends with an add-with-carry instruction may compute both at once.
    AddCarry {
        dst: ValueId,
        part: CarryPart,
        ty: IntType,
        lhs: ValueId,
        rhs: ValueId,
        carry: ValueId,
        subtract: bool,
    },
    /// Shift one packed byte by a decimal digit, returning its outgoing digit.
    /// `left` maps to Z80 RLD; right maps to RRD. Mutates `addr`.
    BcdShiftByte {
        dst: ValueId,
        addr: ValueId,
        carry: ValueId,
        left: bool,
    },
    /// Runtime check with a dynamic source site (shared compiler-generated helpers).
    /// `None` is unconditional policy, e.g. malformed packed decimal input.
    Check {
        cond: ValueId,
        site: ValueId,
        code: PanicCode,
        kind: Option<CheckKind>,
    },
    ConstInt {
        dst: ValueId,
        ty: IrType,
        val: i64,
    },
    ConstBool {
        dst: ValueId,
        val: bool,
    },
    BinOp {
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        ty: IrType,
        lhs: ValueId,
        rhs: ValueId,
        site_id: u16,
    },
    UnOp {
        dst: ValueId,
        op: IrUnOp,
        mode: ArithMode,
        ty: IrType,
        val: ValueId,
        site_id: u16,
    },
    /// Bit-counting intrinsic (`ctz`, `clz`, `popcnt`) on unsigned `src_ty`, producing `u8`.
    BitCount {
        dst: ValueId,
        op: BitCountOp,
        src_ty: IntType,
        val: ValueId,
        non_zero: bool,
    },
    Cast {
        dst: ValueId,
        val: ValueId,
        from_ty: IrType,
        to_ty: IrType,
    },
    FixedInt {
        dst: ValueId,
        val: ValueId,
        base: IntType,
        frac_bits: u8,
    },
    LoadLocal {
        dst: ValueId,
        slot: SlotId,
        ty: IrType,
    },
    StoreLocal {
        slot: SlotId,
        val: ValueId,
        ty: IrType,
    },
    AddrLocal {
        dst: ValueId,
        slot: SlotId,
    },
    AddrGlobal {
        dst: ValueId,
        global: u32,
    },
    FieldAddr {
        dst: ValueId,
        base: ValueId,
        byte_offset: u16,
    },
    IndexAddr {
        dst: ValueId,
        base: ValueId,
        index: ValueId,
        elem_size: u16,
        len: u32,
        site_id: u16,
    },
    LoadPtr {
        dst: ValueId,
        addr: ValueId,
        ty: IrType,
        volatile: bool,
    },
    StorePtr {
        addr: ValueId,
        val: ValueId,
        ty: IrType,
        volatile: bool,
    },
    MemSet {
        dst_addr: ValueId,
        val: ValueId,
        len: u16,
    },
    MemCopy {
        dst_addr: ValueId,
        src_addr: ValueId,
        len: u16,
    },
    /// Replicates element 0 (`elem_size` bytes already stored at `dst_addr`) across
    /// `count` consecutive elements (`1..count`). Keeps `MemCopy` strictly non-overlapping.
    MemFill {
        dst_addr: ValueId,
        elem_size: u16,
        count: u16,
    },
    /// Branchless scalar select: `dst = if cond != 0 { true_val } else { false_val }`.
    /// Only materialized for targets with `TargetOptProfile::has_native_select = true`.
    Select {
        dst: ValueId,
        ty: IrType,
        cond: ValueId,
        true_val: ValueId,
        false_val: ValueId,
    },
    MakeSlice {
        dst: ValueId,
        ptr: ValueId,
        len: ValueId,
        ty: IrType,
    },
    SlicePtr {
        dst: ValueId,
        slice: ValueId,
        ty: IrType,
    },
    SliceLen {
        dst: ValueId,
        slice: ValueId,
    },
    AddrFn {
        dst: ValueId,
        target: IrFnTarget,
    },
    CallIndirect {
        dst: Option<ValueId>,
        addr: ValueId,
        args: Vec<(ValueId, IrType)>,
        /// `Some(sig_id)` for a typed `extern "asm"` function pointer call (`IrProgram::fn_ptr_sigs`),
        /// `None` for legacy unsafe `call_u16`.
        sig: Option<u32>,
    },
    /// First-class state machine transition.
    /// `from_state: Some(s)` = statically verified; `None` = dynamically checked in Debug.
    StateTransition {
        machine_addr: ValueId,
        machine_id: u32,
        from_state: Option<u8>,
        to_state: u8,
        /// `(rel_offset_from_payload, value_id, field_ty)` evaluated before `on_exit`.
        field_vals: Vec<(u16, ValueId, IrType)>,
        site_id: u16,
    },
    /// Dispatches a method on a state machine according to its current state tag.
    StateDispatch {
        dst: Option<ValueId>,
        machine_addr: ValueId,
        machine_id: u32,
        method: String,
        args: Vec<ValueId>,
    },
    /// Reads the current state ID tag (`u8`) of a state machine.
    StateTag {
        dst: ValueId,
        machine_addr: ValueId,
        machine_id: u32,
    },
    /// Allocates a slot in a `Pool<T, N>`, returning a 1-byte `Handle<T>` (`0xFF` if full).
    PoolAlloc {
        dst: ValueId,
        pool_addr: ValueId,
        init_addr: ValueId,
        elem_size: u16,
        capacity: u16,
    },
    /// Frees a slot in a `Pool<T, N>` (traps `InvalidHandle` in Debug if invalid/already free).
    PoolFree {
        pool_addr: ValueId,
        handle: ValueId,
        elem_size: u16,
        capacity: u16,
        site_id: u16,
    },
    /// Computes element address in a `Pool<T, N>` (traps `InvalidHandle` in Debug if dead/OOB).
    PoolElemAddr {
        dst: ValueId,
        pool_addr: ValueId,
        handle: ValueId,
        elem_size: u16,
        capacity: u16,
        site_id: u16,
    },
    Call {
        dst: Option<ValueId>,
        func: u32,
        args: Vec<ValueId>,
        /// Call-site source span ID attached when calling a `#[track_caller]` function.
        site_id: Option<u16>,
    },
    ExternCall {
        dst: Option<ValueId>,
        extern_fn: u32,
        args: Vec<ValueId>,
    },
    PortOut {
        port: ValueId,
        val: ValueId,
    },
    PortIn {
        dst: ValueId,
        port: ValueId,
    },
    PortBitOut {
        port: ValueId,
        bit: ValueId,
        val: ValueId,
    },
    PortBitIn {
        dst: ValueId,
        port: ValueId,
        bit: ValueId,
    },
    Assert {
        cond: ValueId,
        site_id: u16,
        kind: AssertKind,
    },
    InlineAsm(Box<InlineAsmInst>),
    /// Enters a `with bank(...)` scope, disabling interrupts if required and switching banks.
    BankEnter {
        group: String,
        banks: Vec<String>,
        needs_di: bool,
    },
    /// Exits a `with bank(...)` scope, restoring previous banks and re-enabling interrupts if needed.
    BankExit {
        group: String,
        restore_banks: Vec<String>,
        restore_ei: bool,
    },
    /// Enters a `critical { ... }` section by disabling interrupts (`di`).
    CriticalEnter,
    /// Exits a `critical { ... }` section by re-enabling interrupts (`ei`).
    CriticalExit,
    /// Hardware timing delay of at least `cycles` target CPU cycles (preserved through DCE/peephole, #829).
    DelayCycles {
        cycles: u32,
    },
    /// Lock-free SPSC ring buffer push: returns `true` if enqueued, `false` if full.
    QueuePush {
        dst: ValueId,
        queue_addr: ValueId,
        val: ValueId,
        elem_ty: IrType,
        capacity: u16,
    },
    /// Lock-free SPSC ring buffer pop into `out_addr`: returns `true` if dequeued, `false` if empty.
    QueuePop {
        dst: ValueId,
        queue_addr: ValueId,
        out_addr: ValueId,
        elem_size: u16,
        capacity: u16,
    },
    /// Lock-free SPSC ring buffer emptiness check (`head == tail`).
    QueueIsEmpty {
        dst: ValueId,
        queue_addr: ValueId,
        elem_size: u16,
        capacity: u16,
    },
    /// Lock-free SPSC ring buffer element count (`(tail - head) & (capacity - 1)`).
    QueueLen {
        dst: ValueId,
        queue_addr: ValueId,
        elem_size: u16,
        capacity: u16,
    },
    Panic {
        code: PanicCode,
        site_id: u16,
    },
    /// Static Single Assignment phi node selecting a value based on the predecessor block.
    ///
    /// Must only appear at the beginning of a basic block (before any non-`Phi` instruction).
    Phi {
        dst: ValueId,
        ty: IrType,
        incoming: Vec<(BlockId, ValueId)>,
    },
}

impl IrFunction {
    /// Returns `true` if this function is a hardware ISR (`#[interrupt]`) or C-side ISR entry (`#[isr_entry]`).
    pub fn is_isr_root(&self) -> bool {
        self.interrupt_source.is_some() || self.isr_entry.is_some()
    }

    /// Returns the interrupt priority level if this function is an ISR root (`Some(0)` default).
    pub fn isr_priority(&self) -> Option<u8> {
        if let Some(prio) = self.isr_entry {
            Some(prio)
        } else if self.interrupt_source.is_some() {
            Some(self.isr_priority.unwrap_or(0))
        } else {
            None
        }
    }

    /// Looks up a local slot by its `SlotId` (`O(1)` when slots are densely indexed).
    pub fn local_slot(&self, id: SlotId) -> Option<&LocalSlot> {
        self.locals
            .get(id as usize)
            .filter(|l| l.id == id)
            .or_else(|| self.locals.iter().find(|l| l.id == id))
    }

    /// Mutably looks up a local slot by its `SlotId`.
    pub fn local_slot_mut(&mut self, id: SlotId) -> Option<&mut LocalSlot> {
        let fast = self.locals.get(id as usize).is_some_and(|l| l.id == id);
        if fast {
            self.locals.get_mut(id as usize)
        } else {
            self.locals.iter_mut().find(|l| l.id == id)
        }
    }

    /// Returns the verified integer `(min, max)` range recorded on `slot`, if any.
    pub fn local_range(&self, id: SlotId) -> Option<(i64, i64)> {
        self.local_slot(id).and_then(|l| l.range)
    }

    /// Returns the explicit `#[space(Name)]` annotation recorded on `slot`, if any.
    pub fn local_space(&self, id: SlotId) -> Option<&str> {
        self.local_slot(id).and_then(|l| l.space.as_deref())
    }

    /// Returns a bit-vec marking local slots whose address escapes (i.e. `AddrLocal` value is
    /// used by anything other than direct `LoadPtr(addr)` or `StorePtr(addr, val != addr)`).
    pub fn escaped_locals(&self) -> Vec<bool> {
        let mut escaped = vec![false; self.locals.len()];
        for bb in &self.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrLocal { dst, slot } = inst {
                    let s = *slot as usize;
                    if s < escaped.len() && !escaped[s] {
                        let escapes = self.blocks.iter().any(|b| {
                            b.insts.iter().any(|u| {
                                u.uses_val(*dst)
                                    && !matches!(u, IrInst::LoadPtr { addr, .. } if *addr == *dst)
                                    && !matches!(
                                        u,
                                        IrInst::StorePtr { addr, val, .. } if *addr == *dst && *val != *dst
                                    )
                            }) || b.term.uses_val(*dst)
                        });
                        if escapes {
                            escaped[s] = true;
                        }
                    }
                }
            }
        }
        escaped
    }
}

impl IrInst {
    /// Returns the SSA `ValueId` defined by this instruction, if any.
    pub fn dst(&self) -> Option<ValueId> {
        match self {
            IrInst::BcdCompare { dst, .. }
            | IrInst::BcdChain { dst, .. }
            | IrInst::BcdByte { dst, .. }
            | IrInst::AddCarry { dst, .. }
            | IrInst::BcdShiftByte { dst, .. }
            | IrInst::ConstInt { dst, .. }
            | IrInst::ConstBool { dst, .. }
            | IrInst::BinOp { dst, .. }
            | IrInst::UnOp { dst, .. }
            | IrInst::BitCount { dst, .. }
            | IrInst::Cast { dst, .. }
            | IrInst::FixedInt { dst, .. }
            | IrInst::LoadLocal { dst, .. }
            | IrInst::AddrLocal { dst, .. }
            | IrInst::AddrGlobal { dst, .. }
            | IrInst::AddrFn { dst, .. }
            | IrInst::FieldAddr { dst, .. }
            | IrInst::IndexAddr { dst, .. }
            | IrInst::LoadPtr { dst, .. }
            | IrInst::Select { dst, .. }
            | IrInst::MakeSlice { dst, .. }
            | IrInst::SlicePtr { dst, .. }
            | IrInst::SliceLen { dst, .. }
            | IrInst::StateTag { dst, .. }
            | IrInst::PoolAlloc { dst, .. }
            | IrInst::PoolElemAddr { dst, .. }
            | IrInst::QueuePush { dst, .. }
            | IrInst::QueuePop { dst, .. }
            | IrInst::QueueIsEmpty { dst, .. }
            | IrInst::QueueLen { dst, .. }
            | IrInst::PortIn { dst, .. }
            | IrInst::PortBitIn { dst, .. }
            | IrInst::Phi { dst, .. } => Some(*dst),
            IrInst::Call { dst, .. }
            | IrInst::CallIndirect { dst, .. }
            | IrInst::ExternCall { dst, .. }
            | IrInst::StateDispatch { dst, .. }
            | IrInst::BcdChainConst { dst, .. } => *dst,
            IrInst::InlineAsm(asm) => asm.dst.as_ref().map(|(_, d, _)| *d),
            _ => None,
        }
    }

    /// Returns a mutable reference to the SSA `ValueId` defined by this instruction, if any.
    pub fn dst_mut(&mut self) -> Option<&mut ValueId> {
        match self {
            IrInst::BcdCompare { dst, .. }
            | IrInst::BcdChain { dst, .. }
            | IrInst::BcdByte { dst, .. }
            | IrInst::AddCarry { dst, .. }
            | IrInst::BcdShiftByte { dst, .. }
            | IrInst::ConstInt { dst, .. }
            | IrInst::ConstBool { dst, .. }
            | IrInst::BinOp { dst, .. }
            | IrInst::UnOp { dst, .. }
            | IrInst::BitCount { dst, .. }
            | IrInst::Cast { dst, .. }
            | IrInst::FixedInt { dst, .. }
            | IrInst::LoadLocal { dst, .. }
            | IrInst::AddrLocal { dst, .. }
            | IrInst::AddrGlobal { dst, .. }
            | IrInst::AddrFn { dst, .. }
            | IrInst::FieldAddr { dst, .. }
            | IrInst::IndexAddr { dst, .. }
            | IrInst::LoadPtr { dst, .. }
            | IrInst::Select { dst, .. }
            | IrInst::MakeSlice { dst, .. }
            | IrInst::SlicePtr { dst, .. }
            | IrInst::SliceLen { dst, .. }
            | IrInst::StateTag { dst, .. }
            | IrInst::PoolAlloc { dst, .. }
            | IrInst::PoolElemAddr { dst, .. }
            | IrInst::QueuePush { dst, .. }
            | IrInst::QueuePop { dst, .. }
            | IrInst::QueueIsEmpty { dst, .. }
            | IrInst::QueueLen { dst, .. }
            | IrInst::PortIn { dst, .. }
            | IrInst::PortBitIn { dst, .. }
            | IrInst::Phi { dst, .. } => Some(dst),
            IrInst::Call { dst, .. }
            | IrInst::CallIndirect { dst, .. }
            | IrInst::ExternCall { dst, .. }
            | IrInst::StateDispatch { dst, .. }
            | IrInst::BcdChainConst { dst, .. } => dst.as_mut(),
            IrInst::InlineAsm(asm) => asm.dst.as_mut().map(|(_, d, _)| d),
            _ => None,
        }
    }

    /// Invokes `f` on every SSA `ValueId` operand read by this instruction.
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match self {
            IrInst::BcdCompare { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            IrInst::BcdRight { out, val, .. } | IrInst::BcdFromInt { out, val, .. } => {
                f(*out);
                f(*val);
            }
            IrInst::BcdChain { out, lhs, rhs, .. } => {
                f(*out);
                f(*lhs);
                f(*rhs);
            }
            IrInst::BcdChainConst { out, lhs, .. } => {
                f(*out);
                f(*lhs);
            }
            IrInst::BcdByte {
                lhs, rhs, carry, ..
            }
            | IrInst::AddCarry {
                lhs, rhs, carry, ..
            } => {
                f(*lhs);
                f(*rhs);
                f(*carry);
            }
            IrInst::BcdShiftByte { addr, carry, .. } => {
                f(*addr);
                f(*carry);
            }
            IrInst::Check { cond, site, .. } => {
                f(*cond);
                f(*site);
            }
            IrInst::BinOp { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            IrInst::UnOp { val, .. }
            | IrInst::BitCount { val, .. }
            | IrInst::Cast { val, .. }
            | IrInst::FixedInt { val, .. }
            | IrInst::StoreLocal { val, .. }
            | IrInst::FieldAddr { base: val, .. }
            | IrInst::LoadPtr { addr: val, .. }
            | IrInst::StateTag {
                machine_addr: val, ..
            }
            | IrInst::PortIn { port: val, .. }
            | IrInst::Assert { cond: val, .. } => f(*val),
            IrInst::IndexAddr { base, index, .. } => {
                f(*base);
                f(*index);
            }
            IrInst::StorePtr { addr, val, .. } => {
                f(*addr);
                f(*val);
            }
            IrInst::MemSet { dst_addr, val, .. } => {
                f(*dst_addr);
                f(*val);
            }
            IrInst::MemCopy {
                dst_addr, src_addr, ..
            } => {
                f(*dst_addr);
                f(*src_addr);
            }
            IrInst::MemFill { dst_addr, .. } => f(*dst_addr),
            IrInst::Select {
                cond,
                true_val,
                false_val,
                ..
            } => {
                f(*cond);
                f(*true_val);
                f(*false_val);
            }
            IrInst::MakeSlice { ptr, len, .. } => {
                f(*ptr);
                f(*len);
            }
            IrInst::SlicePtr { slice, .. } | IrInst::SliceLen { slice, .. } => f(*slice),
            IrInst::PortOut { port, val } => {
                f(*port);
                f(*val);
            }
            IrInst::PortBitIn { port, bit, .. } => {
                f(*port);
                f(*bit);
            }
            IrInst::PortBitOut { port, bit, val } => {
                f(*port);
                f(*bit);
                f(*val);
            }
            IrInst::Call { args, .. } | IrInst::ExternCall { args, .. } => {
                for &a in args {
                    f(a);
                }
            }
            IrInst::CallIndirect { addr, args, .. } => {
                f(*addr);
                for &(a, _) in args {
                    f(a);
                }
            }
            IrInst::StateTransition {
                machine_addr,
                field_vals,
                ..
            } => {
                f(*machine_addr);
                for &(_, v, _) in field_vals {
                    f(v);
                }
            }
            IrInst::StateDispatch {
                machine_addr, args, ..
            } => {
                f(*machine_addr);
                for &a in args {
                    f(a);
                }
            }
            IrInst::PoolAlloc {
                pool_addr,
                init_addr,
                ..
            } => {
                f(*pool_addr);
                f(*init_addr);
            }
            IrInst::PoolFree {
                pool_addr, handle, ..
            }
            | IrInst::PoolElemAddr {
                pool_addr, handle, ..
            } => {
                f(*pool_addr);
                f(*handle);
            }
            IrInst::QueuePush {
                queue_addr, val, ..
            } => {
                f(*queue_addr);
                f(*val);
            }
            IrInst::QueuePop {
                queue_addr,
                out_addr,
                ..
            } => {
                f(*queue_addr);
                f(*out_addr);
            }
            IrInst::QueueIsEmpty { queue_addr, .. } | IrInst::QueueLen { queue_addr, .. } => {
                f(*queue_addr);
            }
            IrInst::InlineAsm(asm) => {
                for (_, val, _) in &asm.inputs {
                    f(*val);
                }
                for (_, addr, _) in &asm.outputs {
                    f(*addr);
                }
            }
            IrInst::Phi { incoming, .. } => {
                for &(_, val) in incoming {
                    f(val);
                }
            }
            _ => {}
        }
    }

    /// Invokes `f` mutably on every SSA `ValueId` operand read by this instruction.
    pub fn for_each_use_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            IrInst::BcdCompare { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            IrInst::BcdRight { out, val, .. } | IrInst::BcdFromInt { out, val, .. } => {
                f(out);
                f(val);
            }
            IrInst::BcdChain { out, lhs, rhs, .. } => {
                f(out);
                f(lhs);
                f(rhs);
            }
            IrInst::BcdChainConst { out, lhs, .. } => {
                f(out);
                f(lhs);
            }
            IrInst::BcdByte {
                lhs, rhs, carry, ..
            }
            | IrInst::AddCarry {
                lhs, rhs, carry, ..
            } => {
                f(lhs);
                f(rhs);
                f(carry);
            }
            IrInst::BcdShiftByte { addr, carry, .. } => {
                f(addr);
                f(carry);
            }
            IrInst::Check { cond, site, .. } => {
                f(cond);
                f(site);
            }
            IrInst::BinOp { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            IrInst::UnOp { val, .. }
            | IrInst::BitCount { val, .. }
            | IrInst::Cast { val, .. }
            | IrInst::FixedInt { val, .. }
            | IrInst::StoreLocal { val, .. }
            | IrInst::FieldAddr { base: val, .. }
            | IrInst::LoadPtr { addr: val, .. }
            | IrInst::StateTag {
                machine_addr: val, ..
            }
            | IrInst::PortIn { port: val, .. }
            | IrInst::Assert { cond: val, .. } => f(val),
            IrInst::IndexAddr { base, index, .. } => {
                f(base);
                f(index);
            }
            IrInst::StorePtr { addr, val, .. } => {
                f(addr);
                f(val);
            }
            IrInst::MemSet { dst_addr, val, .. } => {
                f(dst_addr);
                f(val);
            }
            IrInst::MemCopy {
                dst_addr, src_addr, ..
            } => {
                f(dst_addr);
                f(src_addr);
            }
            IrInst::MemFill { dst_addr, .. } => f(dst_addr),
            IrInst::Select {
                cond,
                true_val,
                false_val,
                ..
            } => {
                f(cond);
                f(true_val);
                f(false_val);
            }
            IrInst::MakeSlice { ptr, len, .. } => {
                f(ptr);
                f(len);
            }
            IrInst::SlicePtr { slice, .. } | IrInst::SliceLen { slice, .. } => f(slice),
            IrInst::PortOut { port, val } => {
                f(port);
                f(val);
            }
            IrInst::PortBitIn { port, bit, .. } => {
                f(port);
                f(bit);
            }
            IrInst::PortBitOut { port, bit, val } => {
                f(port);
                f(bit);
                f(val);
            }
            IrInst::Call { args, .. } | IrInst::ExternCall { args, .. } => {
                for a in args {
                    f(a);
                }
            }
            IrInst::CallIndirect { addr, args, .. } => {
                f(addr);
                for (a, _) in args {
                    f(a);
                }
            }
            IrInst::StateTransition {
                machine_addr,
                field_vals,
                ..
            } => {
                f(machine_addr);
                for (_, v, _) in field_vals {
                    f(v);
                }
            }
            IrInst::StateDispatch {
                machine_addr, args, ..
            } => {
                f(machine_addr);
                for a in args {
                    f(a);
                }
            }
            IrInst::PoolAlloc {
                pool_addr,
                init_addr,
                ..
            } => {
                f(pool_addr);
                f(init_addr);
            }
            IrInst::PoolFree {
                pool_addr, handle, ..
            }
            | IrInst::PoolElemAddr {
                pool_addr, handle, ..
            } => {
                f(pool_addr);
                f(handle);
            }
            IrInst::QueuePush {
                queue_addr, val, ..
            } => {
                f(queue_addr);
                f(val);
            }
            IrInst::QueuePop {
                queue_addr,
                out_addr,
                ..
            } => {
                f(queue_addr);
                f(out_addr);
            }
            IrInst::QueueIsEmpty { queue_addr, .. } | IrInst::QueueLen { queue_addr, .. } => {
                f(queue_addr);
            }
            IrInst::InlineAsm(asm) => {
                for (_, val, _) in &mut asm.inputs {
                    f(val);
                }
                for (_, addr, _) in &mut asm.outputs {
                    f(addr);
                }
            }
            IrInst::Phi { incoming, .. } => {
                for (_, val) in incoming {
                    f(val);
                }
            }
            _ => {}
        }
    }

    /// Returns `true` if `target` is read as an operand of this instruction.
    pub fn uses_val(&self, target: ValueId) -> bool {
        let mut found = false;
        self.for_each_use(|v| {
            if v == target {
                found = true;
            }
        });
        found
    }
}

/// Payload for [`Terminator::Switch`]: multi-way constant integer dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwitchTerm {
    pub discr: ValueId,
    pub ty: IrType,
    /// Ordered `(case_value, target_block)` pairs; first matching case wins.
    pub cases: Vec<(i64, BlockId)>,
    pub default_bb: BlockId,
}

#[derive(Debug, Clone, Default)]
pub enum Terminator {
    #[default]
    Unreachable,
    Return(Option<ValueId>),
    Goto(BlockId),
    Branch {
        cond: ValueId,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    /// Multi-way constant integer dispatch. Automatically lowered to branch chains in
    /// [`crate::pipeline::prepare`] when [`crate::pipeline::TargetOptProfile::has_native_switch`]
    /// is `false`.
    Switch(Box<SwitchTerm>),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int_type_sizes() {
        assert_eq!(IntType::U8.byte_size(), 1);
        assert_eq!(IntType::I16.byte_size(), 2);
        assert_eq!(IntType::U32.bit_width(), 32);
        assert!(IntType::I8.is_signed());
        assert!(!IntType::U16.is_signed());
    }

    #[test]
    fn ir_inst_size_stays_compact() {
        assert!(
            std::mem::size_of::<IrInst>() <= 80,
            "IrInst grew to {} bytes",
            std::mem::size_of::<IrInst>()
        );
    }
}
