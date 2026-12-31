//! Abstract Syntax Tree (AST) for Aun.

use aun_ir::{ArithMode, Span};

#[derive(Debug, Clone)]
pub struct File {
    pub items: Vec<Item>,
}

#[derive(Debug, Clone)]
pub struct Attr {
    pub name: String,
    pub args: Vec<String>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum Item {
    Fn(FnDecl),
    Struct(StructDecl),
    Enum(EnumDecl),
    TypeAlias(TypeAliasDecl),
    Impl(ImplDecl),
    Machine(MachineDecl),
    Target(TargetDecl),
    Static(StaticDecl),
    Const(ConstDecl),
    ExternAsm(ExternAsmBlock),
    Include {
        path: String,
        span: Span,
    },
    Mod {
        attrs: Vec<Attr>,
        is_pub: bool,
        name: String,
        items: Option<Vec<Item>>,
        span: Span,
    },
    Use(UseDecl),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenericParam {
    Type {
        name: String,
        span: Span,
    },
    Const {
        name: String,
        ty: String,
        span: Span,
    },
}

/// Lightweight constant expression AST used inside `TypeExpr` (array lengths, const generic args)
/// so `TypeExpr` retains `PartialEq` / `Eq`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConstAstExpr {
    Int(i64),
    Name(String),
    EnumCount(Box<TypeExpr>),
    Neg(Box<ConstAstExpr>),
    BinOp {
        op: BinOp,
        lhs: Box<ConstAstExpr>,
        rhs: Box<ConstAstExpr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenericArg {
    Type(TypeExpr),
    Const(ConstAstExpr),
}

#[derive(Debug, Clone)]
pub struct TypeAliasDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub generics: Vec<GenericParam>,
    pub ty: TypeExpr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ImplDecl {
    pub attrs: Vec<Attr>,
    pub generics: Vec<GenericParam>,
    pub target: String,
    pub target_args: Vec<GenericArg>,
    pub methods: Vec<FnDecl>,
    pub on_blocks: Vec<OnStateBlock>,
    pub consts: Vec<ConstDecl>,
    pub extern_asms: Vec<ExternAsmBlock>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct UseDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub tree: UseTree,
    pub span: Span,
}

impl Item {
    pub fn attrs(&self) -> &[Attr] {
        match self {
            Item::Fn(d) => &d.attrs,
            Item::Struct(d) => &d.attrs,
            Item::Enum(d) => &d.attrs,
            Item::TypeAlias(d) => &d.attrs,
            Item::Impl(d) => &d.attrs,
            Item::Machine(d) => &d.attrs,
            Item::Static(d) => &d.attrs,
            Item::Const(d) => &d.attrs,
            Item::ExternAsm(d) => &d.attrs,
            Item::Mod { attrs, .. } => attrs,
            Item::Use(d) => &d.attrs,
            Item::Target(_) | Item::Include { .. } => &[],
        }
    }

    pub fn is_cfg_test(&self) -> bool {
        self.attrs()
            .iter()
            .any(|a| a.name == "cfg" && a.args.iter().any(|arg| arg == "test"))
    }
}

#[derive(Debug, Clone)]
pub enum UseTree {
    Path { seg: String, rest: Box<UseTree> },
    Name { name: String, alias: Option<String> },
    Glob,
    Group(Vec<UseTree>),
}

#[derive(Debug, Clone)]
pub struct TargetDecl {
    pub encoding: TextEncoding,
    pub name: String,
    pub arch: String,
    pub variant: Option<String>,
    pub spaces: Vec<(String, Option<String>, u32, u32, Span)>,
    pub stacks: Vec<(String, u32, u32, Span)>,
    pub bank_groups: Vec<BankGroupDecl>,
    pub interrupt_controllers: Vec<IntCtrlDecl>,
    pub on_swap_fn: Option<String>,
    pub reserved_regs: Vec<String>,
    pub allow_regs: Vec<String>,
    pub span: Span,
}

pub type BankSwitchSpec = (Vec<String>, Vec<(u8, String)>);
pub type IntCtrlSourceSpec = (String, String, u32, Vec<(u8, String)>, Span);

#[derive(Debug, Clone)]
pub struct BankGroupDecl {
    pub name: String,
    pub start: u32,
    pub end: u32,
    pub banks: Vec<(String, u32, u32, bool /* requires_di */, Span)>,
    pub default_banks: Vec<String>,
    pub switches: Vec<BankSwitchSpec>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct IntCtrlDecl {
    pub name: String,
    pub disable_asm: Option<String>,
    pub enable_asm: Option<String>,
    /// Optional `vector_table @ <addr>, count = <N>;` (#828).
    pub vector_table: Option<(u32, u32, Span)>,
    /// Optional controller-level default `rearm => ...;` (#828).
    pub default_rearm: Vec<(u8, String)>,
    pub sources: Vec<IntCtrlSourceSpec>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct MachineDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub shared_fields: Vec<(String, TypeExpr, Span)>,
    pub states: Vec<StateDecl>,
    pub initial_state: Option<String>,
    pub transitions: Vec<(String, Vec<String>, Span)>,
    pub methods: Vec<FnDecl>,
    pub on_blocks: Vec<OnStateBlock>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct StateDecl {
    pub attrs: Vec<Attr>,
    pub name: String,
    pub fields: Vec<(String, TypeExpr, Span)>,
    pub children: Vec<StateDecl>,
    pub initial_child: Option<String>,
    pub statics: Vec<StaticDecl>,
    pub consts: Vec<ConstDecl>,
    pub fns: Vec<FnDecl>,
    pub extern_asms: Vec<ExternAsmBlock>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct OnStateBlock {
    pub state_name: String,
    pub methods: Vec<FnDecl>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct FnDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub is_exported: bool,
    pub is_unsafe: bool,
    pub name: String,
    pub generics: Vec<GenericParam>,
    pub params: Vec<Param>,
    pub ret_ty: Option<TypeExpr>,
    /// Optional return register (`-> T in REG`) for `#[naked]` asm-bodied functions (#177).
    pub ret_reg: Option<String>,
    /// Optional `clobbers(...)` list for `#[naked]` asm-bodied functions (#177).
    pub clobbers: Vec<String>,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub ty: TypeExpr,
    /// Optional parameter register (`p: T in REG`) for `#[naked]` asm-bodied functions (#177).
    pub reg: Option<String>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct StructDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub generics: Vec<GenericParam>,
    pub fields: Vec<(String, TypeExpr, Option<Expr>, Span)>,
    pub field_aligns: Vec<Option<u16>>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct EnumDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub name: String,
    pub repr: Option<TypeExpr>,
    pub variants: Vec<(String, Option<u64>, Span)>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct StaticDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub is_exported: bool,
    pub is_volatile: bool,
    pub is_mut: bool,
    pub name: String,
    pub ty: TypeExpr,
    pub fixed_addr: Option<Expr>,
    pub init: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ConstDecl {
    pub attrs: Vec<Attr>,
    pub is_pub: bool,
    pub is_exported: bool,
    pub name: String,
    pub ty: TypeExpr,
    pub value: Expr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ExternAsmBlock {
    pub attrs: Vec<Attr>,
    pub fns: Vec<ExternFnDecl>,
    pub statics: Vec<ExternStaticDecl>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ExternStaticDecl {
    pub name: String,
    pub is_volatile: bool,
    pub is_mut: bool,
    pub in_rom: bool,
    pub space: Option<String>,
    pub ty: TypeExpr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ExternFnDecl {
    pub attrs: Vec<Attr>,
    pub name: String,
    pub params: Vec<ExternParam>,
    pub ret: Option<(TypeExpr, String)>,
    pub requires_banks: Vec<String>,
    pub requires_di: bool,
    pub clobbers: Option<Vec<String>>,
    pub fixed_addr: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ExternParam {
    pub name: String,
    pub ty: TypeExpr,
    pub reg: String,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RangeBound {
    Int(i64),
    Fixed { neg: bool, text: String },
    Const { neg: bool, name: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeExpr {
    Unit,
    Never,
    Named(String),
    Fixed {
        base: Box<TypeExpr>,
        frac_bits: u8,
    },
    Bcd {
        digits: u8,
    },
    Ref {
        mutable: bool,
        inner: Box<TypeExpr>,
    },
    VolatileRef {
        mutable: bool,
        inner: Box<TypeExpr>,
    },
    FnPtr {
        is_extern_asm: bool,
        params: Vec<(TypeExpr, String)>,
        ret: Option<(Box<TypeExpr>, String)>,
        requires_di: bool,
        requires_banks: Vec<String>,
        clobbers: Option<Vec<String>>,
    },
    ConstSlice(Box<TypeExpr>),
    Slice {
        mutable: bool,
        inner: Box<TypeExpr>,
    },
    Array {
        elem: Box<TypeExpr>,
        len: u32,
    },
    ArrayConst {
        elem: Box<TypeExpr>,
        len: ConstAstExpr,
    },
    Generic {
        name: String,
        args: Vec<GenericArg>,
    },
    Pool {
        elem: Box<TypeExpr>,
        capacity: u16,
    },
    Queue {
        elem: Box<TypeExpr>,
        capacity: u16,
    },
    Handle(Box<TypeExpr>),
    Infer,
    Ranged {
        base: Box<TypeExpr>,
        min: RangeBound,
        max: RangeBound,
        inclusive: bool,
    },
}

#[derive(Debug, Clone)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct ConcatBinding {
    pub name: String,
    pub ty: TypeExpr,
    pub mutable: bool,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    LetConcat {
        bindings: Vec<ConcatBinding>,
        init: Expr,
        span: Span,
    },
    Let {
        mutable: bool,
        name: String,
        ty: Option<TypeExpr>,
        space: Option<String>,
        init: Expr,
        span: Span,
    },
    Assign {
        target: Expr,
        op: AssignOp,
        value: Expr,
        span: Span,
    },
    Expr(Expr),
    Return(Option<Expr>, Span),
    Break(Span),
    Continue(Span),
    While {
        cond: Expr,
        body: Block,
        max_iters: Option<u32>,
        unroll_pct: Option<u8>,
        span: Span,
    },
    Loop {
        body: Block,
        max_iters: Option<u32>,
        unroll_pct: Option<u8>,
        span: Span,
    },
    For {
        var: String,
        start: Expr,
        end: Expr,
        inclusive: bool,
        body: Block,
        max_iters: Option<u32>,
        unroll_pct: Option<u8>,
        span: Span,
    },
    /// Bounded numeric digit traversal, snapshotting and validating once.
    ForBcd {
        var: String,
        value: Expr,
        msd: bool,
        padded: bool,
        body: Block,
        max_iters: Option<u32>,
        unroll_pct: Option<u8>,
        span: Span,
    },
    /// `for h in pool.iter_handles()` / `for item in pool.iter_mut()`.
    ForPool {
        var: String,
        pool: Expr,
        by_ref: bool,
        body: Block,
        max_iters: Option<u32>,
        unroll_pct: Option<u8>,
        span: Span,
    },
    /// Scalar-state `#[iterable]` traversal (`for x in container` / `for x in container.iter()`).
    ForIterable {
        var: String,
        iterable: Expr,
        by_ref_mut: bool,
        body: Block,
        max_iters: Option<u32>,
        unroll_pct: Option<u8>,
        span: Span,
    },
    /// `for plane in [VramB, VramR, VramG] { with bank(plane) { ... } }` (#826).
    ForBank {
        var: String,
        banks: Vec<String>,
        body: Block,
        span: Span,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
    BitAndAssign,
    BitOrAssign,
    BitXorAssign,
    ShlAssign,
    ShrAssign,
    RotLAssign,
    RotRAssign,
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastMode {
    Plain,
    Saturating,
    Wrapping,
    Checked,
}

#[derive(Debug, Clone)]
pub struct AsmOperand {
    /// Register name (`"r0"`, `a`, ...) or the register class `reg` (#508).
    pub reg: String,
    /// Position among all `in`/`out` operands in source order; `{N}` in the template names it.
    pub pos: usize,
    pub expr: Expr,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum StructLitRest {
    None,
    /// `Struct { f: v, .. }` / `Struct { .. }` — fill omitted fields with declared defaults or type defaults.
    Default,
    /// `Struct { f: v, ..base }` — copy omitted fields from `base`.
    Base(Box<Expr>),
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    IntLit {
        value: u64,
        suffix: Option<String>,
    },
    FixedLit {
        text: String,
        suffix: Option<String>,
    },
    BoolLit(bool),
    ByteLit(u8),
    StrLit(TextLiteral),
    ByteStrLit(Vec<u8>),
    Ident(String),
    Path(Vec<String>),
    BcdFrom {
        digits: u8,
        bytes: Box<Expr>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        mode: ArithMode,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Cast {
        expr: Box<Expr>,
        ty: TypeExpr,
        mode: CastMode,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    MethodCall {
        receiver: Box<Expr>,
        method: String,
        args: Vec<Expr>,
    },
    Field {
        base: Box<Expr>,
        field: String,
    },
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    SliceIndex {
        base: Box<Expr>,
        start: Option<Box<Expr>>,
        end: Option<Box<Expr>>,
        inclusive: bool,
    },
    StructLit {
        name: String,
        fields: Vec<(String, Expr)>,
        rest: StructLitRest,
    },
    ArrayLit(Vec<Expr>),
    /// `{high, .., low}`: bit concatenation of unsigned integers, as a value or an assignment target.
    Concat(Vec<Expr>),
    ArrayRepeat {
        val: Box<Expr>,
        len: u32,
    },
    Ref {
        mutable: bool,
        expr: Box<Expr>,
    },
    Deref(Box<Expr>),
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<(Expr, Expr)>,
    },
    If {
        cond: Box<Expr>,
        then_block: Block,
        else_branch: Option<Box<Expr>>,
    },
    IfConst {
        cond: Box<Expr>,
        then_block: Block,
        else_branch: Option<Box<Expr>>,
    },
    ConstAssert {
        cond: Box<Expr>,
        message: Option<String>,
    },
    TypeIntrinsic {
        name: String,
        ty: TypeExpr,
    },
    GenericPath {
        base: Vec<String>,
        args: Vec<GenericArg>,
        tail: Vec<String>,
    },
    Block(Block),
    WithBank {
        banks: Vec<String>,
        body: Block,
    },
    Critical {
        body: Block,
    },
    Unsafe {
        body: Block,
    },
    Transit {
        state_name: String,
        fields: Vec<(String, Expr)>,
    },
    IsState {
        expr: Box<Expr>,
        segments: Vec<String>,
    },
    Assert {
        cond: Box<Expr>,
    },
    InlineAsm {
        template: String,
        inputs: Vec<AsmOperand>,
        outputs: Vec<AsmOperand>,
        /// `None` when `clobbers(...)` was omitted (conservative fallback);
        /// `Some(vec)` when explicitly specified (including empty `clobbers()`).
        clobbers: Option<Vec<String>>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    /// `<|<`: rotate left within the operand width.
    RotL,
    /// `>|>`: rotate right within the operand width.
    RotR,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextEncoding {
    #[default]
    Utf8,
    Sjis,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextLiteral {
    pub encoding: Option<TextEncoding>,
    pub parts: Vec<TextPart>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextPart {
    Text(String),
    Byte(u8),
}
