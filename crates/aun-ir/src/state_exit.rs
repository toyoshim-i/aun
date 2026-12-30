//! Ends the processing of the states that a transition leaves.
//!
//! A handler of a state may reach a transition through other functions. Once the state is
//! left, its fields are overlaid by those of the new state and its code may be replaced, so no
//! caller up to the outermost handler of a left state may continue. This pass finds the
//! transitions concerned from the call graph. Each of them only records its target and payload;
//! the functions in between return at once, restoring banks and interrupts, and the first
//! caller that survives performs the transition.
//!
//! A transition whose own function is the only one to end stays as it is, so the common case
//! costs nothing.

use crate::{
    ArithMode, BasicBlock, BlockId, IntType, IrBinOp, IrFunction, IrGlobal, IrInst, IrProgram,
    IrType, SlotId, Terminator, ValueId,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

/// A transition that cannot be compiled, with the site to report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateExitError {
    pub site_id: u16,
    pub message: String,
}

/// What a machine pointer refers to, as seen from one function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Obj {
    Global(u32, u32),
    Param(usize, u32),
    /// Local slot of the given function.
    Local(usize, SlotId, u32),
    /// Any other value of the given function.
    Value(usize, ValueId, u32),
}

impl Obj {
    fn offset(self, by: u32) -> Self {
        match self {
            Obj::Global(g, o) => Obj::Global(g, o + by),
            Obj::Param(p, o) => Obj::Param(p, o + by),
            Obj::Local(f, s, o) => Obj::Local(f, s, o + by),
            Obj::Value(f, v, o) => Obj::Value(f, v, o + by),
        }
    }
}

/// The objects a parameter may refer to; `None` if they are not all known.
type ObjSet = Option<BTreeSet<Obj>>;
const MAX_PARAM_OBJECTS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Site {
    func: usize,
    block: usize,
    inst: usize,
}

struct CallEdge {
    site: Site,
    args: Vec<ValueId>,
    /// The callee is a lifecycle hook that a transition runs.
    hook: bool,
}

#[derive(Debug, Clone)]
struct Transit {
    site: Site,
    machine: u32,
    from: Option<u8>,
    to: u8,
    site_id: u16,
}

const DIES: u8 = 1;
const LIVES: u8 = 2;

/// Work at one call: transitions that end the caller, and those the caller performs.
#[derive(Default)]
struct CallPlan {
    dies: BTreeSet<usize>,
    lives: BTreeSet<usize>,
}

struct Analysis<'a> {
    program: &'a IrProgram,
    resolved: Vec<HashMap<ValueId, Obj>>,
    callers: Vec<Vec<CallEdge>>,
    params: Vec<Vec<ObjSet>>,
    /// Functions called from outside the program, or through an address it hands out.
    external: Vec<bool>,
    hooks: HashSet<usize>,
    single: Vec<bool>,
}

fn machine_instances(program: &IrProgram, ty: &IrType, machine: u32, depth: u32) -> u32 {
    if depth > 32 {
        return 2;
    }
    let inner = |t: &IrType| machine_instances(program, t, machine, depth + 1);
    match ty {
        IrType::Machine(m) if *m == machine => 1,
        IrType::Machine(m) => {
            let def = &program.machines[*m as usize];
            def.shared_fields
                .iter()
                .chain(def.states.iter().flat_map(|s| &s.fields))
                .map(|(_, t, _)| inner(t))
                .fold(0, u32::saturating_add)
        }
        IrType::Struct(s) => program.structs[*s as usize]
            .fields
            .iter()
            .map(|f| inner(&f.1))
            .fold(0, u32::saturating_add),
        IrType::Array { elem, len } => inner(elem).saturating_mul((*len).min(2)),
        IrType::Pool { elem, .. } | IrType::Queue { elem, .. } => inner(elem).saturating_mul(2),
        _ => 0,
    }
}

impl<'a> Analysis<'a> {
    fn new(program: &'a IrProgram) -> Self {
        let n = program.functions.len();
        let mut external = vec![false; n];
        let mut taken = BTreeSet::new();
        for (i, f) in program.functions.iter().enumerate() {
            external[i] = f.is_test
                || f.name == "main"
                || f.export_name.is_some()
                || program.entry_fn == Some(f.id)
                || program.pre_init_fn == Some(f.id)
                || program.is_isr_root(f);
            for inst in f.blocks.iter().flat_map(|b| &b.insts) {
                if let IrInst::AddrFn { target, .. } = inst
                    && let crate::IrFnTarget::Fn(t) = target
                {
                    taken.insert(*t as usize);
                }
            }
        }
        let mut hooks = HashSet::new();
        for st in program.machines.iter().flat_map(|m| &m.states) {
            hooks.extend(st.on_enter.iter().chain(&st.on_exit).map(|&h| h as usize));
        }
        let single = program
            .machines
            .iter()
            .map(|m| {
                let globals = program
                    .globals
                    .iter()
                    .map(|g| machine_instances(program, &g.ty, m.id, 0));
                // Slots with reserved names hold values on their way to their final place.
                let locals = program.functions.iter().flat_map(|f| {
                    f.locals
                        .iter()
                        .filter(|l| !l.name.starts_with("__"))
                        .map(|l| machine_instances(program, &l.ty, m.id, 0))
                });
                globals.chain(locals).fold(0, u32::saturating_add) == 1
            })
            .collect();
        let mut a = Self {
            program,
            resolved: (0..n).map(|f| resolve_objects(program, f)).collect(),
            callers: (0..n).map(|_| Vec::new()).collect(),
            params: Vec::new(),
            external,
            hooks,
            single,
        };
        a.collect_calls(&taken);
        for &t in &taken {
            // The address may also reach code outside the program.
            a.external[t] = true;
        }
        a.collect_params();
        a
    }

    fn collect_calls(&mut self, taken: &BTreeSet<usize>) {
        let program = self.program;
        for (func, f) in program.functions.iter().enumerate() {
            for (block, bb) in f.blocks.iter().enumerate() {
                for (inst, i) in bb.insts.iter().enumerate() {
                    let site = Site { func, block, inst };
                    let mut call = |callee: usize, args: Vec<ValueId>, hook| {
                        self.callers[callee].push(CallEdge { site, args, hook });
                    };
                    match i {
                        IrInst::Call { func, args, .. } => {
                            call(*func as usize, args.clone(), false)
                        }
                        IrInst::StateDispatch {
                            machine_addr,
                            machine_id,
                            method,
                            args,
                            ..
                        } => {
                            let targets: BTreeSet<u32> = program.machines[*machine_id as usize]
                                .states
                                .iter()
                                .filter_map(|s| s.methods.get(method).copied())
                                .collect();
                            let mut all = vec![*machine_addr];
                            all.extend(args);
                            for t in targets {
                                call(t as usize, all.clone(), false);
                            }
                        }
                        IrInst::CallIndirect { args, .. } => {
                            for &t in taken {
                                if program.functions[t].param_count == args.len() {
                                    call(t, args.iter().map(|a| a.0).collect(), false);
                                }
                            }
                        }
                        IrInst::StateTransition {
                            machine_addr,
                            machine_id,
                            to_state,
                            ..
                        } => {
                            let m = &program.machines[*machine_id as usize];
                            let enters = m
                                .ancestors(*to_state)
                                .into_iter()
                                .filter_map(|s| m.states[s as usize].on_enter);
                            let exits = m.states.iter().filter_map(|s| s.on_exit);
                            for h in enters.chain(exits).collect::<BTreeSet<_>>() {
                                call(h as usize, vec![*machine_addr], true);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    /// Collects the objects that reach each parameter.
    fn collect_params(&mut self) {
        let functions = &self.program.functions;
        self.params = functions
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let init = (!self.external[i]).then(BTreeSet::new);
                vec![init; f.param_count]
            })
            .collect();
        // Sets only grow up to a bound and then become unknown, so this ends.
        loop {
            let mut changed = false;
            for callee in 0..functions.len() {
                for p in 0..self.params[callee].len() {
                    let Some(mut set) = self.params[callee][p].clone() else {
                        continue;
                    };
                    let before = set.len();
                    let mut known = true;
                    for e in &self.callers[callee] {
                        let arg = e.args.get(p).map(|&v| self.object(e.site.func, v));
                        match arg.and_then(|o| self.concrete(e.site.func, o)) {
                            Some(objs) => set.extend(objs),
                            None => known = false,
                        }
                    }
                    if !known || set.len() > MAX_PARAM_OBJECTS {
                        self.params[callee][p] = None;
                        changed = true;
                    } else if set.len() != before {
                        self.params[callee][p] = Some(set);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn object(&self, f: usize, v: ValueId) -> Obj {
        self.resolved[f]
            .get(&v)
            .copied()
            .unwrap_or(Obj::Value(f, v, 0))
    }

    fn concrete(&self, f: usize, o: Obj) -> ObjSet {
        match o {
            Obj::Param(p, off) => self.params[f]
                .get(p)?
                .as_ref()
                .map(|s| s.iter().map(|o| o.offset(off)).collect()),
            _ => Some(BTreeSet::from([o])),
        }
    }

    /// Whether two pointers of function `f` to machine `m` refer to the same object;
    /// `None` if that is not known.
    fn same(&self, f: usize, m: u32, a: Obj, b: Obj) -> Option<bool> {
        if a == b || self.single[m as usize] {
            return Some(true);
        }
        let (a, b) = (self.concrete(f, a)?, self.concrete(f, b)?);
        let distinct = |x: &Obj, y: &Obj| {
            x != y && !matches!(x, Obj::Value(..)) && !matches!(y, Obj::Value(..))
        };
        if a.len() == 1 && a == b {
            Some(true)
        } else if a.iter().all(|x| b.iter().all(|y| distinct(x, y))) {
            Some(false)
        } else {
            None
        }
    }

    /// Whether a handler of state `s` ends with the transition, if the machine can be in that
    /// state when it happens.
    fn leaves(&self, t: &Transit, s: u8) -> Option<bool> {
        let m = &self.program.machines[t.machine as usize];
        let mut possible = None;
        for l in m.states.iter().filter(|l| l.is_leaf) {
            if m.is_ancestor(s, l.id)
                && t.from.is_none_or(|f| f == l.id)
                && m.is_transition_allowed(l.id, t.to)
            {
                let leaves = !m.is_ancestor(s, t.to) || (l.id == t.to && s == l.id);
                possible = Some(possible.unwrap_or(false) || leaves);
            }
        }
        possible
    }
}

/// Resolves pointers to the global, parameter, or local slot they are derived from.
fn resolve_objects(program: &IrProgram, func: usize) -> HashMap<ValueId, Obj> {
    let f = &program.functions[func];
    let insts = || f.blocks.iter().flat_map(|b| &b.insts);
    // Lowering accesses a local through its address, so an address that is only used for
    // whole loads and stores does not hide anything.
    let slots: HashMap<ValueId, SlotId> = insts()
        .filter_map(|i| match i {
            IrInst::AddrLocal { dst, slot } => Some((*dst, *slot)),
            _ => None,
        })
        .collect();
    let mut stored: HashMap<SlotId, Option<ValueId>> = HashMap::new();
    let mut consts = HashMap::new();
    let mut store = |slot: SlotId, val: Option<ValueId>| {
        let val = val.filter(|_| slot as usize >= f.param_count);
        stored.entry(slot).and_modify(|v| *v = None).or_insert(val);
    };
    for i in insts() {
        match i {
            IrInst::StoreLocal { slot, val, .. } => store(*slot, Some(*val)),
            IrInst::StorePtr { addr, val, .. } if slots.contains_key(addr) => {
                store(slots[addr], Some(*val));
                if let Some(&s) = slots.get(val) {
                    store(s, None);
                }
            }
            IrInst::LoadPtr { .. } => {}
            _ => i.for_each_use(|v| {
                if let Some(&s) = slots.get(&v) {
                    store(s, None);
                }
            }),
        }
        if let IrInst::ConstInt { dst, val, .. } = i {
            consts.insert(*dst, *val);
        }
    }
    let mut out: HashMap<ValueId, Obj> = HashMap::new();
    // Definitions precede uses in the order of lowering, except through slots.
    for _ in 0..2 {
        let load = |slot: SlotId, out: &HashMap<ValueId, Obj>| match stored.get(&slot) {
            None if (slot as usize) < f.param_count => Some(Obj::Param(slot as usize, 0)),
            Some(Some(v)) => out.get(v).copied(),
            _ => None,
        };
        for i in insts() {
            let obj = match i {
                IrInst::AddrGlobal { global, .. } => Some(Obj::Global(*global, 0)),
                IrInst::AddrLocal { slot, .. } => Some(Obj::Local(func, *slot, 0)),
                IrInst::LoadLocal { slot, .. } => load(*slot, &out),
                IrInst::LoadPtr { addr, .. } => slots.get(addr).and_then(|&s| load(s, &out)),
                IrInst::FieldAddr {
                    base, byte_offset, ..
                } => out.get(base).map(|o| o.offset(u32::from(*byte_offset))),
                IrInst::IndexAddr {
                    base,
                    index,
                    elem_size,
                    ..
                } => match (out.get(base), consts.get(index)) {
                    (Some(o), Some(&i)) if i >= 0 => {
                        Some(o.offset(i as u32 * u32::from(*elem_size)))
                    }
                    _ => None,
                },
                _ => None,
            };
            if let (Some(dst), Some(obj)) = (i.dst(), obj) {
                out.insert(dst, obj);
            }
        }
    }
    out
}

/// A function together with the machine object as it sees it.
type Node = (usize, Obj);

struct Paths {
    /// Whether a function returns early for the transition: `DIES`, `LIVES`, or both.
    status: HashMap<Node, u8>,
    /// The same for the callers alone.
    outer: HashMap<Node, u8>,
    /// Calls from each node's callers.
    edges: HashMap<Node, Vec<(Node, usize)>>,
}

impl Analysis<'_> {
    fn paths(&self, t: &Transit, start: Node) -> Result<Paths, String> {
        let mut edges: HashMap<Node, Vec<(Node, usize)>> = HashMap::new();
        let mut order = Vec::new();
        let mut queue = VecDeque::from([start]);
        while let Some(node @ (f, o)) = queue.pop_front() {
            if edges.contains_key(&node) {
                continue;
            }
            order.push(node);
            let mut up = Vec::new();
            for (k, e) in self.callers[f].iter().enumerate() {
                let g = e.site.func;
                let mapped = match o {
                    Obj::Param(p, off) => match e.args.get(p) {
                        Some(&v) => self.object(g, v).offset(off),
                        None => continue,
                    },
                    Obj::Global(..) => o,
                    // An object of this very function has no handler active in a caller, unless
                    // it was loaded from memory.
                    Obj::Local(..) => continue,
                    Obj::Value(..) => o,
                };
                up.push(((g, mapped), k));
                queue.push_back((g, mapped));
            }
            edges.insert(node, up);
        }
        let mut status: HashMap<Node, u8> = HashMap::new();
        let mut outer: HashMap<Node, u8> = HashMap::new();
        loop {
            let mut changed = false;
            for &node in &order {
                let (f, o) = node;
                let mut out = 0;
                if self.external[f] || edges[&node].is_empty() {
                    out |= LIVES;
                }
                for (p, _) in &edges[&node] {
                    out |= status.get(p).copied().unwrap_or(0);
                }
                let mut own = out;
                let func = &self.program.functions[f];
                if let Some((m, s)) = func.owner_state
                    && m == t.machine
                {
                    // Functions of a state without `self` belong to the handler that calls them,
                    // unless there is only one object they can work for.
                    let me = func.locals.first().filter(|l| {
                        func.param_count > 0 && l.name == "self" && is_machine_ref(&l.ty, m)
                    });
                    let same = match me {
                        Some(_) => self.same(f, m, o, Obj::Param(0, 0)),
                        None => Some(self.single[m as usize]),
                    };
                    let leaves = self.leaves(t, s);
                    match (same, leaves) {
                        (Some(true), None) => own = 0,
                        (Some(true), Some(true)) => own = DIES,
                        (None, Some(true)) => {
                            return Err(format!(
                                "cannot decide whether this transition ends `{}`, because it may change another `{}`",
                                func.name, self.program.machines[m as usize].name
                            ));
                        }
                        _ => {}
                    }
                }
                changed |= outer.insert(node, out) != Some(out);
                changed |= status.insert(node, own) != Some(own);
            }
            if !changed {
                break;
            }
        }
        Ok(Paths {
            status,
            outer,
            edges,
        })
    }
}

fn is_machine_ref(ty: &IrType, machine: u32) -> bool {
    match ty {
        IrType::Ref { inner, .. } | IrType::VolatileRef { inner, .. } => {
            matches!(**inner, IrType::Machine(m) if m == machine)
        }
        _ => false,
    }
}

/// Instructions that may be skipped without a visible effect when a function returns early.
fn is_skippable(i: &IrInst) -> bool {
    matches!(
        i,
        IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. }
            | IrInst::LoadLocal { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalExit
    )
}

/// Whether nothing but scope exits happens after `site` until the function returns.
fn is_tail(f: &IrFunction, site: Site) -> bool {
    let mut block = site.block;
    let mut from = site.inst + 1;
    for _ in 0..=f.blocks.len() {
        let bb = &f.blocks[block];
        if !bb.insts[from..].iter().all(is_skippable) {
            return false;
        }
        match bb.term {
            Terminator::Return(None) => return true,
            Terminator::Goto(next) => {
                let Some(i) = f.blocks.iter().position(|b| b.id == next) else {
                    return false;
                };
                (block, from) = (i, 0);
            }
            _ => return false,
        }
    }
    false
}

/// Whether the function already returns after the transition at `site`, as it does for a
/// transition that is known to leave its own handler.
fn returns_right_after(f: &IrFunction, site: Site) -> bool {
    let bb = &f.blocks[site.block];
    matches!(bb.term, Terminator::Return(_))
        && (f.is_reentrant || bb.insts[site.inst + 1..].iter().all(is_skippable))
}

/// The bank and interrupt scopes open after `site`, as the instructions that leave them on the
/// way to a return, or `None` if the function never returns from there.
fn scope_exits(f: &IrFunction, site: Site) -> Option<Vec<IrInst>> {
    let index: HashMap<BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut prev: HashMap<usize, usize> = HashMap::new();
    let mut queue = VecDeque::from([site.block]);
    let mut seen = HashSet::from([site.block]);
    let mut last = None;
    while let Some(b) = queue.pop_front() {
        if matches!(f.blocks[b].term, Terminator::Return(_)) {
            last = Some(b);
            break;
        }
        f.blocks[b].term.for_each_succ(|t| {
            let t = index[&t];
            if seen.insert(t) {
                prev.insert(t, b);
                queue.push_back(t);
            }
        });
    }
    let mut path = vec![last?];
    while let Some(&p) = prev.get(path.last()?) {
        path.push(p);
    }
    path.reverse();
    let mut depth = 0usize;
    let mut out = Vec::new();
    for (k, &b) in path.iter().enumerate() {
        let from = if k == 0 { site.inst + 1 } else { 0 };
        for i in &f.blocks[b].insts[from..] {
            match i {
                IrInst::BankEnter { .. } | IrInst::CriticalEnter => depth += 1,
                IrInst::BankExit { .. } | IrInst::CriticalExit if depth > 0 => depth -= 1,
                IrInst::BankExit { .. } | IrInst::CriticalExit => out.push(i.clone()),
                _ => {}
            }
        }
    }
    Some(out)
}

fn has_scopes(f: &IrFunction) -> bool {
    f.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i, IrInst::BankEnter { .. } | IrInst::CriticalEnter))
}

/// Makes every transition end the processing of the states it leaves.
pub fn end_left_states(program: &mut IrProgram) -> Result<(), Vec<StateExitError>> {
    let mut transits = Vec::new();
    for (func, f) in program.functions.iter().enumerate() {
        for (block, bb) in f.blocks.iter().enumerate() {
            for (inst, i) in bb.insts.iter().enumerate() {
                if let IrInst::StateTransition {
                    machine_id,
                    from_state,
                    to_state,
                    site_id,
                    ..
                } = i
                {
                    transits.push(Transit {
                        site: Site { func, block, inst },
                        machine: *machine_id,
                        from: *from_state,
                        to: *to_state,
                        site_id: *site_id,
                    });
                }
            }
        }
    }
    if transits.is_empty() {
        return Ok(());
    }

    let mut errors = Vec::new();
    let mut plans: BTreeMap<Site, CallPlan> = BTreeMap::new();
    let mut deferred = BTreeSet::new();
    let mut returns = BTreeSet::new();
    {
        let a = Analysis::new(program);
        for (k, t) in transits.iter().enumerate() {
            if let Err(message) = plan_transit(&a, k, t, &mut plans, &mut deferred, &mut returns) {
                errors.push(StateExitError {
                    site_id: t.site_id,
                    message,
                });
            }
        }
        for (site, plan) in &plans {
            if let Some(&k) = plan.dies.intersection(&plan.lives).next() {
                errors.push(StateExitError {
                    site_id: transits[k].site_id,
                    message: format!(
                        "cannot decide whether this transition ends `{}`",
                        program.functions[site.func].name
                    ),
                });
            }
        }
    }
    for m in 0..program.machines.len() as u32 {
        let mut of_machine = deferred.iter().filter(|&&k| transits[k].machine == m);
        if let Some(&k) = of_machine.nth(usize::from(u8::MAX)) {
            errors.push(StateExitError {
                site_id: transits[k].site_id,
                message: "too many transitions of this machine end their callers".into(),
            });
        }
    }
    if !errors.is_empty() {
        errors.sort_by_key(|e| e.site_id);
        errors.dedup();
        return Err(errors);
    }
    if !deferred.is_empty() || !returns.is_empty() {
        rewrite(program, &transits, &plans, &deferred, &returns);
    }
    Ok(())
}

fn plan_transit(
    a: &Analysis,
    k: usize,
    t: &Transit,
    plans: &mut BTreeMap<Site, CallPlan>,
    deferred: &mut BTreeSet<usize>,
    returns: &mut BTreeSet<usize>,
) -> Result<(), String> {
    let functions = &a.program.functions;
    let func = &functions[t.site.func];
    let IrInst::StateTransition { machine_addr, .. } = func.blocks[t.site.block].insts[t.site.inst]
    else {
        unreachable!("sites were collected from transitions");
    };
    let start = (t.site.func, a.object(t.site.func, machine_addr));
    let paths = a.paths(t, start)?;
    if paths.status[&start] & DIES == 0 {
        return Ok(());
    }
    let own_only = paths.outer[&start] & DIES == 0 && paths.status[&start] == DIES;
    if own_only {
        if a.hooks.contains(&t.site.func) {
            return Err(hook_error(func));
        }
        if !returns_right_after(func, t.site) {
            check_can_return(a.program, t.site)?;
            returns.insert(k);
        }
        for ((g, _), e) in &paths.edges[&start] {
            check_value(a, &a.callers[t.site.func][*e], func, &functions[*g])?;
        }
        return Ok(());
    }

    deferred.insert(k);
    let mut queue = VecDeque::from([(start, t.site)]);
    let mut seen = HashSet::from([start]);
    while let Some((node, site)) = queue.pop_front() {
        let f = &functions[node.0];
        if a.hooks.contains(&node.0) {
            return Err(hook_error(f));
        }
        if a.external[node.0] && paths.status[&node] == DIES {
            return Err(format!(
                "this transition ends `{}`, which code outside the program may call",
                f.name
            ));
        }
        if paths.status[&node] & LIVES != 0 && !(f.ret_ty == IrType::Unit && is_tail(f, site)) {
            return Err(format!(
                "this transition ends `{}` on some calls but not on others; let it return right after the transition, or use separate functions",
                f.name
            ));
        }
        check_can_return(a.program, site)?;
        for (caller, e) in &paths.edges[&node] {
            let edge = &a.callers[node.0][*e];
            let status = paths.status[caller];
            let plan = plans.entry(edge.site).or_default();
            if status & DIES != 0 {
                plan.dies.insert(k);
                // A function that dies only on some calls must be checked at each site.
                if status & LIVES != 0 && !is_tail(&functions[caller.0], edge.site) {
                    return Err(format!(
                        "this transition ends `{}` on some calls but not on others; let it return right after the transition, or use separate functions",
                        functions[caller.0].name
                    ));
                }
                check_can_return(a.program, edge.site)?;
                if seen.insert(*caller) {
                    queue.push_back((*caller, edge.site));
                }
            } else {
                plan.lives.insert(k);
                check_value(a, edge, f, &functions[caller.0])?;
            }
        }
    }
    Ok(())
}

fn hook_error(f: &IrFunction) -> String {
    format!(
        "this transition would end the lifecycle hook `{}`, which has to finish",
        f.name
    )
}

/// Rejects functions that cannot return early from `site`.
fn check_can_return(program: &IrProgram, site: Site) -> Result<(), String> {
    let f = &program.functions[site.func];
    if f.is_reentrant || f.reentrant_budget.is_some() {
        return Err(format!(
            "this transition would end the recursive function `{}`",
            f.name
        ));
    }
    if !has_scopes(f) {
        return Ok(());
    }
    let Some(exits) = scope_exits(f, site) else {
        return Err(format!(
            "this transition would end `{}` inside a bank or critical scope of a loop that never ends",
            f.name
        ));
    };
    for e in exits {
        if let IrInst::BankExit { group, .. } = e
            && program
                .globals
                .iter()
                .any(|g| g.name == format!("__aun_dyn_bank_{group}"))
        {
            return Err(format!(
                "this transition would end `{}` inside a `with bank` scope of group `{group}`, whose bank is selected at run time",
                f.name
            ));
        }
    }
    Ok(())
}

/// Rejects a transition that ends `callee` while the surviving `caller` needs its value.
fn check_value(
    a: &Analysis,
    edge: &CallEdge,
    callee: &IrFunction,
    caller: &IrFunction,
) -> Result<(), String> {
    let inst = &caller.blocks[edge.site.block].insts[edge.site.inst];
    let used = |v: ValueId| {
        let mut used = false;
        for b in &caller.blocks {
            for i in &b.insts {
                i.for_each_use(|u| used |= u == v);
            }
            b.term.for_each_use(|u| used |= u == v);
        }
        used
    };
    let returns_aggregate = callee
        .locals
        .iter()
        .take(callee.param_count)
        .any(|l| l.name == "__sret");
    let needs = returns_aggregate
        || (callee.ret_ty != IrType::Unit && !edge.hook && inst.dst().is_some_and(used));
    if needs {
        let m = callee
            .owner_state
            .map(|(m, _)| a.program.machines[m as usize].name.as_str());
        return Err(format!(
            "this transition leaves `{}`, but `{}` outside the state{} uses its return value; there is no value after a transition",
            callee.name,
            caller.name,
            m.map(|m| format!(" of `{m}`")).unwrap_or_default()
        ));
    }
    Ok(())
}

/// Globals that carry a recorded transition of one machine.
struct Record {
    pending: u32,
    object: u32,
    apply: u32,
    /// Transition index, identifier, and the staged fields.
    entries: Vec<(usize, u8, Vec<StagedField>)>,
}

/// Offset in the machine, the global that holds the value, and its type.
type StagedField = (u16, u32, IrType);

impl Record {
    fn new(program: &mut IrProgram, machine: u32, name: &str) -> Self {
        let pending = add_global(
            program,
            format!("__aun_transit_{name}"),
            IrType::Int(IntType::U8),
        );
        let object = add_global(
            program,
            format!("__aun_transit_{name}_object"),
            machine_ref(machine),
        );
        let apply = program.functions.len() as u32;
        program.functions.push(IrFunction {
            id: apply,
            name: format!("__aun_transit_{name}_apply"),
            ret_ty: IrType::Unit,
            ..Default::default()
        });
        Self {
            pending,
            object,
            apply,
            entries: Vec::new(),
        }
    }
}

struct Builder<'a> {
    f: &'a mut IrFunction,
    next_block: BlockId,
}

impl Builder<'_> {
    fn val(&mut self) -> ValueId {
        self.f.next_val += 1;
        self.f.next_val - 1
    }

    fn block(&mut self) -> BlockId {
        self.next_block += 1;
        self.next_block - 1
    }

    fn const_u8(&mut self, out: &mut Vec<IrInst>, val: u8) -> ValueId {
        let dst = self.val();
        out.push(IrInst::ConstInt {
            dst,
            ty: IrType::Int(IntType::U8),
            val: i64::from(val),
        });
        dst
    }

    fn addr(&mut self, out: &mut Vec<IrInst>, global: u32) -> ValueId {
        let dst = self.val();
        out.push(IrInst::AddrGlobal { dst, global });
        dst
    }

    fn load(&mut self, out: &mut Vec<IrInst>, global: u32, ty: IrType) -> ValueId {
        let addr = self.addr(out, global);
        let dst = self.val();
        out.push(IrInst::LoadPtr {
            dst,
            addr,
            ty,
            volatile: false,
        });
        dst
    }

    fn store(&mut self, out: &mut Vec<IrInst>, global: u32, val: ValueId, ty: IrType) {
        let addr = self.addr(out, global);
        out.push(IrInst::StorePtr {
            addr,
            val,
            ty,
            volatile: false,
        });
    }

    fn compare(&mut self, out: &mut Vec<IrInst>, op: IrBinOp, lhs: ValueId, with: u8) -> ValueId {
        let rhs = self.const_u8(out, with);
        let dst = self.val();
        out.push(IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            lhs,
            rhs,
            ty: IrType::Int(IntType::U8),
            site_id: 0,
        });
        dst
    }

    /// Ends `insts` with a return. The value of a function that ends is never used.
    fn return_early(&mut self, insts: &mut Vec<IrInst>) -> Terminator {
        let ty = self.f.ret_ty.clone();
        if ty == IrType::Unit {
            return Terminator::Return(None);
        }
        let dst = self.val();
        insts.push(if ty == IrType::Bool {
            IrInst::ConstBool { dst, val: false }
        } else {
            IrInst::ConstInt { dst, ty, val: 0 }
        });
        Terminator::Return(Some(dst))
    }
}

fn machine_ref(machine: u32) -> IrType {
    IrType::Ref {
        mutable: true,
        inner: Box::new(IrType::Machine(machine)),
    }
}

fn add_global(program: &mut IrProgram, name: String, ty: IrType) -> u32 {
    let id = program.globals.len() as u32;
    let size = program.type_size(&ty);
    program.globals.push(IrGlobal {
        name,
        ty,
        is_pub: false,
        mutable: true,
        in_rom: false,
        volatile: false,
        fixed_addr: None,
        is_extern: false,
        align: 1,
        soa: false,
        space: None,
        owner_state: None,
        owned_by_irq: None,
        export_name: None,
        zero_on_enter: false,
        export_asm_layout: None,
        init: vec![0; usize::from(size)],
    });
    id
}

fn rewrite(
    program: &mut IrProgram,
    transits: &[Transit],
    plans: &BTreeMap<Site, CallPlan>,
    deferred: &BTreeSet<usize>,
    returns: &BTreeSet<usize>,
) {
    let mut records: BTreeMap<u32, Record> = BTreeMap::new();
    for &k in deferred {
        let t = &transits[k];
        let name = program.machines[t.machine as usize]
            .name
            .replace("::", "__");
        let record = records
            .entry(t.machine)
            .or_insert_with(|| Record::new(program, t.machine, &name));
        let inst = &program.functions[t.site.func].blocks[t.site.block].insts[t.site.inst];
        let IrInst::StateTransition { field_vals, .. } = inst else {
            unreachable!("sites were collected from transitions");
        };
        let types: Vec<(u16, IrType)> = field_vals.iter().map(|f| (f.0, f.2.clone())).collect();
        let id = record.entries.len() as u8 + 1;
        let staged = types
            .into_iter()
            .map(|(off, ty)| {
                let global = add_global(
                    program,
                    format!("__aun_transit_{name}_{id}_{off}"),
                    ty.clone(),
                );
                (off, global, ty)
            })
            .collect();
        record.entries.push((k, id, staged));
    }

    for (&machine, r) in &records {
        let f = build_apply(program, machine, r, transits);
        program.functions[r.apply as usize] = f;
    }

    // Rewrite each function from its last site to the first, so that indices stay valid.
    let mut sites: BTreeSet<Site> = plans
        .iter()
        .filter(|(_, p)| !p.dies.is_empty() || !p.lives.is_empty())
        .map(|(s, _)| *s)
        .collect();
    sites.extend(deferred.iter().chain(returns).map(|&k| transits[k].site));
    let at: HashMap<Site, usize> = transits
        .iter()
        .enumerate()
        .map(|(k, t)| (t.site, k))
        .collect();
    let sizes: HashMap<u32, u16> = records
        .values()
        .flat_map(|r| &r.entries)
        .flat_map(|e| &e.2)
        .map(|(_, g, ty)| (*g, program.type_size(ty)))
        .collect();
    for &site in sites.iter().rev() {
        let f = &mut program.functions[site.func];
        let exits = scope_exits(f, site).unwrap_or_default();
        let next_block = f.blocks.iter().map(|b| b.id + 1).max().unwrap_or(0);
        let mut b = Builder { f, next_block };
        if let Some(&k) = at.get(&site) {
            rewrite_transit(
                &mut b,
                site,
                exits,
                records.get(&transits[k].machine),
                k,
                &sizes,
            );
        } else {
            rewrite_call(&mut b, site, exits, &plans[&site], transits, &records);
        }
    }
}

/// Records the transition instead of performing it, if it is deferred, and returns.
fn rewrite_transit(
    b: &mut Builder,
    site: Site,
    exits: Vec<IrInst>,
    record: Option<&Record>,
    k: usize,
    sizes: &HashMap<u32, u16>,
) {
    let mut insts = std::mem::take(&mut b.f.blocks[site.block].insts);
    insts.truncate(site.inst + 1);
    let entry = record.and_then(|r| Some((r, r.entries.iter().find(|e| e.0 == k)?)));
    if let Some((r, (_, id, staged))) = entry {
        let Some(IrInst::StateTransition {
            machine_addr,
            machine_id,
            field_vals,
            ..
        }) = insts.pop()
        else {
            unreachable!("sites were collected from transitions");
        };
        for ((_, val, _), (_, global, ty)) in field_vals.iter().zip(staged) {
            if ty.is_scalar() {
                b.store(&mut insts, *global, *val, ty.clone());
            } else if sizes[global] > 0 {
                let dst_addr = b.addr(&mut insts, *global);
                insts.push(IrInst::MemCopy {
                    dst_addr,
                    src_addr: *val,
                    len: sizes[global],
                });
            }
        }
        b.store(&mut insts, r.object, machine_addr, machine_ref(machine_id));
        let id = b.const_u8(&mut insts, *id);
        b.store(&mut insts, r.pending, id, IrType::Int(IntType::U8));
        insts.extend(exits);
    } else {
        // The transition itself runs after the scopes are left, like a recorded one.
        let t = insts.pop().expect("the transition is at the site");
        insts.extend(exits);
        insts.push(t);
    }
    let term = b.return_early(&mut insts);
    let id = b.f.blocks[site.block].id;
    b.f.branch_hints.remove(&id);
    let bb = &mut b.f.blocks[site.block];
    bb.insts = insts;
    bb.term = term;
}

/// Checks for a recorded transition after a call that may leave one.
fn rewrite_call(
    b: &mut Builder,
    site: Site,
    exits: Vec<IrInst>,
    plan: &CallPlan,
    transits: &[Transit],
    records: &BTreeMap<u32, Record>,
) {
    let u8_ty = IrType::Int(IntType::U8);
    let cont = b.block();
    let old = &mut b.f.blocks[site.block];
    let first = old.id;
    let rest = BasicBlock {
        id: cont,
        insts: old.insts.split_off(site.inst + 1),
        term: std::mem::take(&mut old.term),
    };
    if let Some(h) = b.f.branch_hints.remove(&first) {
        b.f.branch_hints.insert(cont, h);
    }
    let mut new = Vec::new();
    let mut insts = std::mem::take(&mut b.f.blocks[site.block].insts);
    let mut id = first;
    let mut leave = None;
    let machines: BTreeSet<u32> = plan
        .dies
        .iter()
        .chain(&plan.lives)
        .map(|&k| transits[k].machine)
        .collect();
    let last = machines.iter().next_back().copied();
    for m in machines {
        let r = &records[&m];
        let next = if last == Some(m) { cont } else { b.block() };
        let ids = |set: &BTreeSet<usize>| -> Vec<u8> {
            r.entries
                .iter()
                .filter(|e| set.contains(&e.0))
                .map(|e| e.1)
                .collect()
        };
        let (dies, lives) = (ids(&plan.dies), ids(&plan.lives));
        let pending = b.load(&mut insts, r.pending, u8_ty.clone());
        let mut end =
            |b: &mut Builder, insts: &mut Vec<IrInst>, id: &mut BlockId, cond, yes, no| {
                new.push(BasicBlock {
                    id: std::mem::replace(id, no),
                    insts: std::mem::take(insts),
                    term: Terminator::Branch {
                        cond,
                        then_bb: yes,
                        else_bb: no,
                    },
                });
                let _ = b;
            };
        if !dies.is_empty() {
            let leave = *leave.get_or_insert_with(|| b.block());
            if lives.is_empty() {
                let c = b.compare(&mut insts, IrBinOp::Ne, pending, 0);
                end(b, &mut insts, &mut id, c, leave, next);
                continue;
            }
            for d in dies {
                let c = b.compare(&mut insts, IrBinOp::Eq, pending, d);
                let no = b.block();
                end(b, &mut insts, &mut id, c, leave, no);
            }
        }
        let c = b.compare(&mut insts, IrBinOp::Ne, pending, 0);
        let apply = b.block();
        end(b, &mut insts, &mut id, c, apply, next);
        new.push(BasicBlock {
            id: apply,
            insts: vec![IrInst::Call {
                dst: None,
                func: r.apply,
                args: Vec::new(),
                site_id: None,
            }],
            term: Terminator::Goto(next),
        });
    }
    if let Some(leave) = leave {
        let mut insts = exits;
        let term = b.return_early(&mut insts);
        new.push(BasicBlock {
            id: leave,
            insts,
            term,
        });
    }
    new.push(rest);
    b.f.blocks.splice(site.block..=site.block, new);
}

/// Builds the function that performs the recorded transition of a machine.
fn build_apply(program: &IrProgram, machine: u32, r: &Record, transits: &[Transit]) -> IrFunction {
    let u8_ty = IrType::Int(IntType::U8);
    let mut f = program.functions[r.apply as usize].clone();
    let mut b = Builder {
        f: &mut f,
        next_block: 1,
    };
    let mut blocks = Vec::new();
    let mut insts = Vec::new();
    let mut id = 0;
    let pending = b.load(&mut insts, r.pending, u8_ty.clone());
    let zero = b.const_u8(&mut insts, 0);
    b.store(&mut insts, r.pending, zero, u8_ty);
    for (n, (k, tag, staged)) in r.entries.iter().enumerate() {
        let next = (n + 1 < r.entries.len()).then(|| {
            let c = b.compare(&mut insts, IrBinOp::Eq, pending, *tag);
            let (this, next) = (b.block(), b.block());
            blocks.push(BasicBlock {
                id: std::mem::replace(&mut id, this),
                insts: std::mem::take(&mut insts),
                term: Terminator::Branch {
                    cond: c,
                    then_bb: this,
                    else_bb: next,
                },
            });
            next
        });
        let machine_addr = b.load(&mut insts, r.object, machine_ref(machine));
        let field_vals = staged
            .iter()
            .map(|(off, g, ty)| {
                let v = if ty.is_scalar() {
                    b.load(&mut insts, *g, ty.clone())
                } else {
                    b.addr(&mut insts, *g)
                };
                (*off, v, ty.clone())
            })
            .collect();
        let t = &transits[*k];
        insts.push(IrInst::StateTransition {
            machine_addr,
            machine_id: machine,
            from_state: t.from,
            to_state: t.to,
            field_vals,
            site_id: t.site_id,
        });
        blocks.push(BasicBlock {
            id,
            insts: std::mem::take(&mut insts),
            term: Terminator::Return(None),
        });
        if let Some(next) = next {
            id = next;
        }
    }
    f.blocks = blocks;
    f
}
