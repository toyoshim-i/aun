//! Topological aggregate (`struct` and `machine`) layout with cycle detection and
//! checked 16-bit layout bounds (`#984`).

use super::*;
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum AggKey {
    Struct(u32),
    Machine(u32),
}

fn collect_type_deps(ty: &IrType, out: &mut Vec<AggKey>) {
    match ty {
        IrType::Struct(sid) => out.push(AggKey::Struct(*sid)),
        IrType::Machine(mid) => out.push(AggKey::Machine(*mid)),
        IrType::Array { elem, .. } | IrType::Pool { elem, .. } | IrType::Queue { elem, .. } => {
            collect_type_deps(elem, out);
        }
        _ => {}
    }
}

fn collect_state_field_deps(checker: &mut Checker, st: &StateDecl, out: &mut Vec<AggKey>) {
    for (_, fty, fspan) in &st.fields {
        let (ir_ty, _) = checker.resolve_type_with_range(fty, *fspan, false);
        collect_type_deps(&ir_ty, out);
    }
    for child in &st.children {
        collect_state_field_deps(checker, child, out);
    }
}

impl Checker {
    /// Pass 2: lays out all `struct` and `machine` definitions in topological dependency
    /// order so forward or cross-module nested aggregates always see exact inner sizes and
    /// alignments before computing outer offsets (`#984`).
    pub(super) fn layout_aggregates(&mut self, file: &File) {
        let mut struct_decls: HashMap<u32, &StructDecl> = HashMap::new();
        let mut machine_decls: HashMap<u32, &MachineDecl> = HashMap::new();
        let mut agg_order: Vec<AggKey> = Vec::new();

        for item in &file.items {
            match item {
                Item::Struct(s) => {
                    if let Some(&id) = self.struct_ids.get(&s.name) {
                        struct_decls.entry(id).or_insert_with(|| {
                            agg_order.push(AggKey::Struct(id));
                            s
                        });
                    }
                }
                Item::Machine(m) => {
                    if let Some(&id) = self.machine_ids.get(&m.name) {
                        machine_decls.entry(id).or_insert_with(|| {
                            agg_order.push(AggKey::Machine(id));
                            m
                        });
                    }
                }
                _ => {}
            }
        }

        // 0 / absent = unvisited, 1 = visiting (active DFS stack), 2 = laid out.
        let mut visit_state: HashMap<AggKey, u8> = HashMap::new();
        let mut cycle_reported: HashSet<AggKey> = HashSet::new();

        for key in agg_order {
            self.layout_aggregate_dfs(
                key,
                &struct_decls,
                &machine_decls,
                &mut visit_state,
                &mut cycle_reported,
            );
        }
    }

    fn layout_aggregate_dfs(
        &mut self,
        key: AggKey,
        struct_decls: &HashMap<u32, &StructDecl>,
        machine_decls: &HashMap<u32, &MachineDecl>,
        visit_state: &mut HashMap<AggKey, u8>,
        cycle_reported: &mut HashSet<AggKey>,
    ) {
        if visit_state.get(&key) == Some(&2) {
            return;
        }
        visit_state.insert(key, 1);

        match key {
            AggKey::Struct(id) => {
                let Some(&s) = struct_decls.get(&id) else {
                    visit_state.insert(key, 2);
                    return;
                };
                self.layout_struct_item(
                    id,
                    s,
                    struct_decls,
                    machine_decls,
                    visit_state,
                    cycle_reported,
                );
            }
            AggKey::Machine(id) => {
                let Some(&m) = machine_decls.get(&id) else {
                    visit_state.insert(key, 2);
                    return;
                };
                self.layout_machine_item(
                    id,
                    m,
                    struct_decls,
                    machine_decls,
                    visit_state,
                    cycle_reported,
                );
            }
        }

        visit_state.insert(key, 2);
    }

    fn layout_struct_item(
        &mut self,
        id: u32,
        s: &StructDecl,
        struct_decls: &HashMap<u32, &StructDecl>,
        machine_decls: &HashMap<u32, &MachineDecl>,
        visit_state: &mut HashMap<AggKey, u8>,
        cycle_reported: &mut HashSet<AggKey>,
    ) {
        let bits_attr = s.attrs.iter().find(|a| a.name == "bits");
        if let Some(ba) = bits_attr {
            if !ba.args.is_empty() {
                self.error("`#[bits]` does not take arguments", ba.span);
            }
            let mut bit_fields = Vec::with_capacity(s.fields.len());
            let mut cur_byte = 0u16;
            let mut cur_bit = 0u8;
            for (fname, fty, fdefault, fspan) in &s.fields {
                let (ir_ty, frange) = self.resolve_type_with_range(fty, *fspan, false);
                if let Some(dexpr) = fdefault {
                    self.struct_field_defaults.push((
                        id,
                        fname.clone(),
                        ir_ty.clone(),
                        frange,
                        dexpr.clone(),
                        *fspan,
                    ));
                }
                let (bit_width, value_range) = match &ir_ty {
                    IrType::Bool | IrType::U1 => (1u8, Some(IntRange::new(0, 1))),
                    IrType::Int(IntType::U8) => {
                        if let Some(r) = frange {
                            if r.min < 0 || r.max > 255 {
                                self.error(
                                    format!(
                                        "`#[bits]` field `{fname}` range must be within `0..=255`"
                                    ),
                                    *fspan,
                                );
                                (8u8, Some(IntRange::new(0, 255)))
                            } else {
                                let hi = r.max as u32;
                                let bw = if hi == 0 {
                                    1
                                } else {
                                    (32 - hi.leading_zeros()) as u8
                                };
                                (bw, Some(r))
                            }
                        } else {
                            (8u8, Some(IntRange::new(0, 255)))
                        }
                    }
                    IrType::Int(IntType::U16)
                        if frange.is_some_and(|r| r.min >= 0 && r.max <= 255) =>
                    {
                        let r = frange.unwrap();
                        let hi = r.max as u32;
                        let bw = if hi == 0 {
                            1
                        } else {
                            (32 - hi.leading_zeros()) as u8
                        };
                        (bw, Some(r))
                    }
                    IrType::Enum { name, .. } => {
                        if let Some((_, variants)) = self.enums.get(name) {
                            let min_v = variants.values().copied().min().unwrap_or(0);
                            let max_v = variants.values().copied().max().unwrap_or(0);
                            if min_v < 0 || max_v > 255 {
                                self.error(
                                    format!(
                                        "`#[bits]` enum field `{fname}` variants must be in `0..=255`"
                                    ),
                                    *fspan,
                                );
                                (8u8, Some(IntRange::new(0, 255)))
                            } else {
                                let hi = max_v as u32;
                                let bw = if hi == 0 {
                                    1
                                } else {
                                    (32 - hi.leading_zeros()) as u8
                                };
                                (bw, Some(IntRange::new(min_v, max_v)))
                            }
                        } else {
                            (8u8, None)
                        }
                    }
                    _ => {
                        self.error(
                            format!(
                                "unsupported field type for `{fname}` in `#[bits]` struct `{}`: expected `bool`, `u8` (optionally ranged), `u16 in 0..=255`, or `u8`-range `enum`",
                                s.name
                            ),
                            *fspan,
                        );
                        (8u8, None)
                    }
                };
                if cur_bit + bit_width > 8 {
                    cur_byte = cur_byte.saturating_add(1);
                    cur_bit = 0;
                }
                bit_fields.push(BitFieldInfo {
                    name: fname.clone(),
                    ty: ir_ty,
                    declared_range: frange,
                    value_range,
                    byte_offset: cur_byte,
                    bit_offset: cur_bit,
                    bit_width,
                });
                cur_bit += bit_width;
                if cur_bit == 8 {
                    cur_byte = cur_byte.saturating_add(1);
                    cur_bit = 0;
                }
            }
            let num_bytes = if cur_bit > 0 {
                cur_byte.saturating_add(1)
            } else {
                cur_byte.max(1)
            };
            let fields = (0..num_bytes)
                .map(|b| (format!("__bits_{b}"), IrType::Int(IntType::U8), b))
                .collect();
            let def = &mut self.program.structs[id as usize];
            def.fields = fields;
            def.size = num_bytes;
            self.bit_structs.insert(id, bit_fields);
            return;
        }

        // Phase A: resolve field types and collect embedded aggregate dependencies before
        // computing any field offsets or alignments.
        let mut resolved_fields = Vec::with_capacity(s.fields.len());
        let mut deps = Vec::new();
        for (fi, (fname, fty, fdefault, fspan)) in s.fields.iter().enumerate() {
            let (ir_ty, frange) = self.resolve_type_with_range(fty, *fspan, false);
            if let Some(dexpr) = fdefault {
                self.struct_field_defaults.push((
                    id,
                    fname.clone(),
                    ir_ty.clone(),
                    frange,
                    dexpr.clone(),
                    *fspan,
                ));
            }
            if let Some(r) = frange {
                self.struct_field_ranges.insert((id, fname.clone()), r);
            }
            if let Some(er) = self.resolve_array_elem_range(fty, *fspan) {
                self.struct_field_elem_ranges
                    .insert((id, fname.clone()), er);
            }
            collect_type_deps(&ir_ty, &mut deps);
            resolved_fields.push((fi, fname.clone(), ir_ty));
        }

        // Phase B: lay out every embedded struct/machine dependency first (rejecting cycles).
        let mut has_cycle = false;
        for dep in deps {
            if visit_state.get(&dep) == Some(&1) {
                has_cycle = true;
                if cycle_reported.insert(AggKey::Struct(id)) {
                    self.error(
                        format!(
                            "recursive type definition cycle involving struct `{}` (embedded aggregates must have finite size)",
                            s.name
                        ),
                        s.span,
                    );
                }
            } else if visit_state.get(&dep) != Some(&2) {
                self.layout_aggregate_dfs(
                    dep,
                    struct_decls,
                    machine_decls,
                    visit_state,
                    cycle_reported,
                );
            }
        }
        if has_cycle {
            let def = &mut self.program.structs[id as usize];
            def.fields.clear();
            def.size = 0;
            return;
        }

        // Phase C: compute offsets and total size in u32 so >64 KiB structs produce a clean
        // diagnostic instead of wrapping `u16` and panicking during initialization (#984).
        let mut offset = 0u32;
        let mut max_align = s
            .attrs
            .iter()
            .filter(|a| a.name == "align")
            .filter_map(|a| a.args.first().and_then(|v| v.parse::<u16>().ok()))
            .fold(1u16, u16::max);
        let mut fields = Vec::with_capacity(resolved_fields.len());
        for (fi, fname, ir_ty) in resolved_fields {
            let explicit_align = s.field_aligns.get(fi).copied().flatten().unwrap_or(1);
            let field_align = explicit_align.max(self.type_align(&ir_ty));
            if field_align > 1 {
                let fa = u32::from(field_align);
                offset = offset.div_ceil(fa).saturating_mul(fa);
                max_align = max_align.max(field_align);
            }
            let fsize = self.program.type_size_u32(&ir_ty);
            let clamped_off = offset.min(u32::from(u16::MAX)) as u16;
            fields.push((fname, ir_ty, clamped_off));
            offset = offset.saturating_add(fsize);
        }
        if offset > u32::from(u16::MAX) {
            self.error(
                format!(
                    "struct `{}` size ({offset} bytes) exceeds maximum struct layout size of {} bytes; split large arrays into separate `static mut` globals",
                    s.name,
                    u16::MAX
                ),
                s.span,
            );
        }
        if max_align > 1 {
            self.struct_aligns.insert(id, max_align);
        }
        let def = &mut self.program.structs[id as usize];
        def.fields = fields;
        def.size = offset.min(u32::from(u16::MAX)) as u16;
        def.align = max_align.max(1);
    }

    fn layout_machine_item(
        &mut self,
        id: u32,
        m: &MachineDecl,
        struct_decls: &HashMap<u32, &StructDecl>,
        machine_decls: &HashMap<u32, &MachineDecl>,
        visit_state: &mut HashMap<AggKey, u8>,
        cycle_reported: &mut HashSet<AggKey>,
    ) {
        // Resolve embedded struct/machine dependencies in shared and state fields first.
        let mut deps = Vec::new();
        let mut resolved_shared = Vec::with_capacity(m.shared_fields.len());
        for (fname, fty, fspan) in &m.shared_fields {
            let (ir_ty, frange) = self.resolve_type_with_range(fty, *fspan, false);
            if let Some(r) = frange {
                self.machine_shared_field_ranges
                    .insert((id, fname.clone()), r);
            }
            if let Some(er) = self.resolve_array_elem_range(fty, *fspan) {
                self.machine_shared_field_elem_ranges
                    .insert((id, fname.clone()), er);
            }
            collect_type_deps(&ir_ty, &mut deps);
            resolved_shared.push((fname.clone(), ir_ty));
        }
        for st in &m.states {
            collect_state_field_deps(self, st, &mut deps);
        }
        let mut has_cycle = false;
        for dep in deps {
            if visit_state.get(&dep) == Some(&1) {
                has_cycle = true;
                if cycle_reported.insert(AggKey::Machine(id)) {
                    self.error(
                        format!(
                            "recursive type definition cycle involving machine `{}` (embedded aggregates must have finite size)",
                            m.name
                        ),
                        m.span,
                    );
                }
            } else if visit_state.get(&dep) != Some(&2) {
                self.layout_aggregate_dfs(
                    dep,
                    struct_decls,
                    machine_decls,
                    visit_state,
                    cycle_reported,
                );
            }
        }
        if has_cycle {
            return;
        }

        let mut offset = 0u32;
        let mut shared_fields = Vec::with_capacity(resolved_shared.len());
        for (fname, ir_ty) in resolved_shared {
            let fsize = self.program.type_size_u32(&ir_ty);
            let clamped_off = offset.min(u32::from(u16::MAX)) as u16;
            shared_fields.push((fname, ir_ty, clamped_off));
            offset = offset.saturating_add(fsize);
        }
        let tag_offset_u32 = offset;
        let payload_offset_u32 = tag_offset_u32.saturating_add(2); // 2-byte tag field
        let tag_offset = tag_offset_u32.min(u32::from(u16::MAX)) as u16;
        let payload_offset = payload_offset_u32.min(u32::from(u16::MAX)) as u16;

        let mut states: Vec<StateDef> = Vec::new();
        let mut state_name_to_id: HashMap<String, u8> = HashMap::new();
        let mut init_child_names: Vec<Option<String>> = Vec::new();
        let mut pending_statics: Vec<(u8, StaticDecl)> = Vec::new();
        let mut state_limit_reported = false;

        #[allow(clippy::too_many_arguments)]
        fn flatten_state(
            checker: &mut Checker,
            machine_id: u32,
            st: &StateDecl,
            parent_id: Option<u8>,
            prefix: &str,
            base_off: u32,
            anc_slot: Option<&str>,
            states: &mut Vec<StateDef>,
            state_name_to_id: &mut HashMap<String, u8>,
            init_child_names: &mut Vec<Option<String>>,
            pending_statics: &mut Vec<(u8, StaticDecl)>,
            pending_consts: &mut Vec<(u8, ConstDecl)>,
            pending_fns: &mut Vec<(u8, FnDecl)>,
            pending_extern_asms: &mut Vec<(u8, ExternAsmBlock)>,
            state_limit_reported: &mut bool,
        ) -> u32 {
            if states.len() >= 32 {
                if !*state_limit_reported {
                    *state_limit_reported = true;
                    checker.error(
                        "state machine exceeds 32-state limit for 32-bit transition bitmasks",
                        st.span,
                    );
                }
                return 0;
            }
            let sid = states.len() as u8;
            let qname = if prefix.is_empty() {
                st.name.clone()
            } else {
                format!("{prefix}::{}", st.name)
            };
            state_name_to_id.insert(qname.clone(), sid);

            let mut soff = base_off;
            let mut sfields = Vec::new();
            for (fname, fty, fspan) in &st.fields {
                let (ir_ty, frange) = checker.resolve_type_with_range(fty, *fspan, false);
                if let Some(r) = frange {
                    checker
                        .machine_state_field_ranges
                        .insert((machine_id, sid, fname.clone()), r);
                }
                if let Some(er) = checker.resolve_array_elem_range(fty, *fspan) {
                    checker
                        .machine_state_field_elem_ranges
                        .insert((machine_id, sid, fname.clone()), er);
                }
                let fsize = checker.program.type_size_u32(&ir_ty);
                sfields.push((fname.clone(), ir_ty, soff.min(u32::from(u16::MAX)) as u16));
                soff = soff.saturating_add(fsize);
            }
            let own_size = soff.saturating_sub(base_off);

            for attr in &st.attrs {
                if attr.name != "swap_boundary" && attr.name != "cfg" {
                    checker.error(
                        format!(
                            "unknown or unsupported attribute `#[{}]` on state `{qname}`",
                            attr.name
                        ),
                        attr.span,
                    );
                }
            }

            let swap_attr = st.attrs.iter().find(|a| a.name == "swap_boundary");
            let swap_boundary = swap_attr.is_some();
            let code_space = swap_attr.and_then(|a| a.args.first().cloned());
            let extra_code_spaces: Vec<String> = swap_attr
                .map(|a| a.args.iter().skip(1).cloned().collect())
                .unwrap_or_default();
            let mut seen_spaces: HashSet<&str> = HashSet::new();
            for sp_name in code_space.iter().chain(extra_code_spaces.iter()) {
                if !seen_spaces.insert(sp_name.as_str()) {
                    checker.error(
                        format!(
                            "duplicate target space/bank `{sp_name}` in `#[swap_boundary(...)]`"
                        ),
                        st.span,
                    );
                    continue;
                }
                if checker.program.target.is_some() && checker.resolve_addr_space(sp_name).is_none()
                {
                    checker.error(
                        format!(
                            "unknown target space/bank `{sp_name}` in `#[swap_boundary({sp_name})]`"
                        ),
                        st.span,
                    );
                }
            }

            let is_leaf = st.children.is_empty();
            states.push(StateDef {
                id: sid,
                name: qname.clone(),
                parent: parent_id,
                is_leaf,
                initial_child: None,
                leaf_range: (sid, sid),
                fields: sfields,
                size: own_size.min(u32::from(u16::MAX)) as u16,
                on_enter: None,
                on_exit: None,
                methods: HashMap::new(),
                overlay_slot: None,
                swap_boundary,
                code_space,
                extra_code_spaces,
            });
            init_child_names.push(st.initial_child.clone());
            for sd in &st.statics {
                pending_statics.push((sid, sd.clone()));
            }
            for c in &st.consts {
                pending_consts.push((sid, c.clone()));
            }
            for f in &st.fns {
                pending_fns.push((sid, f.clone()));
            }
            for blk in &st.extern_asms {
                pending_extern_asms.push((sid, blk.clone()));
            }

            let next_anc_slot = anc_slot;
            let mut max_child_size = 0u32;
            for child in &st.children {
                let csz = flatten_state(
                    checker,
                    machine_id,
                    child,
                    Some(sid),
                    &qname,
                    soff,
                    next_anc_slot,
                    states,
                    state_name_to_id,
                    init_child_names,
                    pending_statics,
                    pending_consts,
                    pending_fns,
                    pending_extern_asms,
                    state_limit_reported,
                );
                max_child_size = max_child_size.max(csz);
            }
            let total_sub = own_size.saturating_add(max_child_size);
            states[sid as usize].size = total_sub.min(u32::from(u16::MAX)) as u16;
            total_sub
        }

        let mut pending_consts: Vec<(u8, ConstDecl)> = Vec::new();
        let mut pending_fns: Vec<(u8, FnDecl)> = Vec::new();
        let mut pending_extern_asms: Vec<(u8, ExternAsmBlock)> = Vec::new();
        let mut max_state_size = 0u32;
        for st in &m.states {
            let sub_sz = flatten_state(
                self,
                id,
                st,
                None,
                "",
                0,
                None,
                &mut states,
                &mut state_name_to_id,
                &mut init_child_names,
                &mut pending_statics,
                &mut pending_consts,
                &mut pending_fns,
                &mut pending_extern_asms,
                &mut state_limit_reported,
            );
            max_state_size = max_state_size.max(sub_sz);
        }

        let total_machine_size = payload_offset_u32.saturating_add(max_state_size);
        if total_machine_size > u32::from(u16::MAX) {
            self.error(
                format!(
                    "machine `{}` size ({total_machine_size} bytes) exceeds maximum layout size of {} bytes",
                    m.name,
                    u16::MAX
                ),
                m.span,
            );
        }

        // Resolve `initial_child` for composite states (default to first direct child)
        for sid in 0..states.len() {
            if states[sid].is_leaf {
                continue;
            }
            let parent_qname = states[sid].name.clone();
            let resolved = if let Some(ref ic) = init_child_names[sid] {
                let full = format!("{parent_qname}::{ic}");
                if let Some(&cid) = state_name_to_id
                    .get(&full)
                    .or_else(|| state_name_to_id.get(ic))
                {
                    Some(cid)
                } else {
                    self.error(
                        format!("unknown `initial {ic}` inside state `{parent_qname}`"),
                        m.span,
                    );
                    None
                }
            } else {
                states
                    .iter()
                    .find(|c| c.parent == Some(sid as u8))
                    .map(|c| c.id)
            };
            states[sid].initial_child = resolved;
        }

        // Compute descendant `leaf_range` for each state (contiguous in DFS pre-order)
        let parents: Vec<Option<u8>> = states.iter().map(|s| s.parent).collect();
        let is_leafs: Vec<bool> = states.iter().map(|s| s.is_leaf).collect();
        let is_anc = |anc: u8, mut desc: u8| -> bool {
            for _ in 0..=parents.len() {
                if desc == anc {
                    return true;
                }
                match parents[desc as usize] {
                    Some(p) if p != desc => desc = p,
                    _ => return false,
                }
            }
            false
        };
        for sid in 0..states.len() {
            let mut lo = u8::MAX;
            let mut hi = 0u8;
            for (cid, &is_leaf) in is_leafs.iter().enumerate().take(states.len()) {
                if is_leaf && is_anc(sid as u8, cid as u8) {
                    lo = lo.min(cid as u8);
                    hi = hi.max(cid as u8);
                }
            }
            if lo <= hi {
                states[sid].leaf_range = (lo, hi);
            }
        }

        let def_tmp = MachineDef {
            id,
            name: m.name.clone(),
            strict_transitions: false,
            smc: false,
            shared_fields: Vec::new(),
            states,
            initial_state: 0,
            transitions: Vec::new(),
            tag_offset,
            payload_offset,
            total_size: 0,
        };

        let raw_initial = if let Some(init_name) = &m.initial_state {
            if let Some(&sid) = state_name_to_id.get(init_name) {
                sid
            } else {
                self.error(
                    format!(
                        "unknown initial state `{init_name}` in machine `{}`",
                        m.name
                    ),
                    m.span,
                );
                0
            }
        } else {
            0
        };
        let initial_state = def_tmp.resolve_to_leaf(raw_initial);

        let mut transitions = vec![0u32; def_tmp.states.len()];
        for (from, targets, tspan) in &m.transitions {
            let Some(&fid) = state_name_to_id.get(from) else {
                self.error(
                    format!("unknown source state `{from}` in `transitions`"),
                    *tspan,
                );
                continue;
            };
            let f_leaves: Vec<u8> = def_tmp
                .states
                .iter()
                .filter(|s| s.is_leaf && def_tmp.is_ancestor(fid, s.id))
                .map(|s| s.id)
                .collect();
            for to in targets {
                if let Some(&tid) = state_name_to_id.get(to) {
                    let to_leaf = def_tmp.resolve_to_leaf(tid);
                    for fl in &f_leaves {
                        transitions[*fl as usize] |= 1u32 << to_leaf;
                    }
                } else {
                    self.error(
                        format!("unknown target state `{to}` in `transitions`"),
                        *tspan,
                    );
                }
            }
        }

        self.pending_state_statics.insert(id, pending_statics);
        self.pending_state_consts.insert(id, pending_consts);
        self.pending_state_fns.insert(id, pending_fns);
        self.pending_state_extern_asms
            .insert(id, pending_extern_asms);

        let def = &mut self.program.machines[id as usize];
        def.shared_fields = shared_fields;
        def.states = def_tmp.states;
        def.initial_state = initial_state;
        def.transitions = transitions;
        def.tag_offset = tag_offset;
        def.payload_offset = payload_offset;
        def.total_size = total_machine_size.min(u32::from(u16::MAX)) as u16;
    }
}
