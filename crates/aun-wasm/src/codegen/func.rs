use super::inst::emit_inst;
use super::*;

/// Emits parallel phi-edge copies for edge `from_bb -> to_bb`.
fn emit_phi_edge(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    phi_copies: &PhiCopyMap,
    from_bb: BlockId,
    to_bb: BlockId,
) {
    let Some(copies) = phi_copies.get(&(from_bb, to_bb)) else {
        return;
    };
    let program = ctx.program;
    // Push all scalar source values onto the Wasm operand stack first (zero-temp parallel swap!),
    // then pop them into destinations in reverse order.
    let mut scalar_dsts: Vec<(ValueId, u16)> = Vec::new();
    for (dst, src, ty) in copies {
        let sz = type_size(program, ty);
        if is_scalar_i32_ty(program, ty) {
            emit_val_read(ctx, fb, f, locs, *src, sz, is_signed_ty(ty));
            scalar_dsts.push((*dst, sz));
        } else if sz > 0 {
            emit_val_addr(ctx, fb, f, locs, *dst);
            fb.local_set(locs.tmp0);
            emit_val_addr(ctx, fb, f, locs, *src);
            fb.local_set(locs.tmp1);
            emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
        }
    }
    for (dst, sz) in scalar_dsts.into_iter().rev() {
        emit_val_write(ctx, fb, f, locs, dst, sz);
    }
}

fn emit_return_term(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    val: Option<ValueId>,
) {
    let ret_sz = type_size(ctx.program, &f.ret_ty);
    if let Some(v) = val {
        if ret_sz > 4 {
            if let Some(sr) = locs.sret_local {
                fb.local_get(sr);
                fb.local_set(locs.tmp0);
                emit_val_addr(ctx, fb, f, locs, v);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, ret_sz as u32);
            }
        } else if !matches!(f.ret_ty, IrType::Unit) {
            emit_val_read(ctx, fb, f, locs, v, ret_sz, is_signed_ty(&f.ret_ty));
        }
    } else if !matches!(f.ret_ty, IrType::Unit) && ret_sz <= 4 {
        // Diverging `Return(None)` (e.g. `goto` in a value-returning state method):
        // WebAssembly requires a value of the declared result type on the stack.
        fb.i32_const(0);
    }
    fb.return_();
}

#[derive(Clone, Copy)]
enum WasmLabel {
    If,
    LoopContinue(BlockId),
    LoopBreak(Option<BlockId>),
}

fn find_label_depth(labels: &[WasmLabel], target: BlockId) -> Option<u32> {
    for (depth, lbl) in labels.iter().rev().enumerate() {
        match *lbl {
            WasmLabel::LoopContinue(h) if h == target => return Some(depth as u32),
            WasmLabel::LoopBreak(Some(ex)) if ex == target => return Some(depth as u32),
            _ => {}
        }
    }
    None
}

/// Emits a basic block's instructions with LE16 load coalescing (#384) and 1-use
/// `FieldAddr`/`IndexAddr(const_base)` memarg offset folding (#384).
fn emit_block_insts(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    insts: &[IrInst],
) -> Result<(), String> {
    let program = ctx.program;
    let fn_consts_u32: HashMap<ValueId, (u32, u16)> = locs
        .fn_consts
        .iter()
        .map(|(&v, &(c, sz))| (v, (c as u32, sz)))
        .collect();
    let (le16_skip, le16_emit) = aun_ir::le16::detect_le16_loads(
        program,
        insts,
        &locs.total_uses,
        &fn_consts_u32,
        u16::MAX,
        |_, _| false,
    );

    let mut ii = 0usize;
    while ii < insts.len() {
        if le16_skip.contains(&ii) {
            ii += 1;
            continue;
        }
        if let Some(&c) = le16_emit.get(&ii) {
            let static_base = locs.const_addrs.get(&c.base).copied();
            if let Some(off) = c.byte_offset {
                if let Some(abs) = static_base.and_then(|b| b.checked_add(u32::from(off))) {
                    fb.i32_const(0);
                    emit_load_scalar(fb, 2, c.signed, abs);
                } else {
                    emit_val_read(ctx, fb, f, locs, c.base, 4, false);
                    emit_load_scalar(fb, 2, c.signed, u32::from(off));
                }
            } else {
                let idx_sz = val_size(ctx, f.id, c.index);
                if let Some(abs) = static_base {
                    emit_val_read(ctx, fb, f, locs, c.index, idx_sz, false);
                    emit_load_scalar(fb, 2, c.signed, abs);
                } else {
                    emit_val_read(ctx, fb, f, locs, c.base, 4, false);
                    emit_val_read(ctx, fb, f, locs, c.index, idx_sz, false);
                    fb.i32_add();
                    emit_load_scalar(fb, 2, c.signed, 0);
                }
            }
            emit_val_write(ctx, fb, f, locs, c.dst, c.dst_sz);
            ii += 1;
            continue;
        }
        // Fuse 1-use `FieldAddr` + immediately following scalar `LoadPtr`/`StorePtr` into memarg offset (#384).
        if ii + 1 < insts.len()
            && !le16_skip.contains(&(ii + 1))
            && !le16_emit.contains_key(&(ii + 1))
            && let IrInst::FieldAddr {
                dst: fa_dst,
                base,
                byte_offset,
            } = &insts[ii]
            && !locs.const_addrs.contains_key(fa_dst)
            && locs.total_uses.get(fa_dst).copied().unwrap_or(0) == 1
        {
            match &insts[ii + 1] {
                IrInst::LoadPtr { dst, addr, ty, .. }
                    if *addr == *fa_dst && is_scalar_i32_ty(program, ty) =>
                {
                    let sz = type_size(program, ty);
                    emit_val_read(ctx, fb, f, locs, *base, 4, false);
                    emit_load_scalar(fb, sz, is_signed_ty(ty), u32::from(*byte_offset));
                    emit_val_write(ctx, fb, f, locs, *dst, sz);
                    ii += 2;
                    continue;
                }
                IrInst::StorePtr { addr, val, ty, .. }
                    if *addr == *fa_dst && is_scalar_i32_ty(program, ty) =>
                {
                    let sz = type_size(program, ty);
                    emit_val_read(ctx, fb, f, locs, *base, 4, false);
                    emit_val_read(ctx, fb, f, locs, *val, sz, false);
                    emit_store_scalar(fb, sz, u32::from(*byte_offset));
                    ii += 2;
                    continue;
                }
                _ => {}
            }
        }
        // Fuse 1-use `IndexAddr` on a static `const_addrs` base + immediately following scalar
        // `LoadPtr`/`StorePtr` into `memarg.offset = base_addr` (#384).
        if ii + 1 < insts.len()
            && !le16_skip.contains(&(ii + 1))
            && !le16_emit.contains_key(&(ii + 1))
            && let IrInst::IndexAddr {
                dst: ia_dst,
                base,
                index,
                elem_size,
                ..
            } = &insts[ii]
            && let Some(&base_addr) = locs.const_addrs.get(base)
            && locs.total_uses.get(ia_dst).copied().unwrap_or(0) == 1
        {
            match &insts[ii + 1] {
                IrInst::LoadPtr { dst, addr, ty, .. }
                    if *addr == *ia_dst && is_scalar_i32_ty(program, ty) =>
                {
                    let sz = type_size(program, ty);
                    let idx_sz = val_size(ctx, f.id, *index);
                    emit_val_read(ctx, fb, f, locs, *index, idx_sz, false);
                    if *elem_size > 1 {
                        if elem_size.is_power_of_two() {
                            fb.i32_const(elem_size.trailing_zeros() as i32);
                            fb.i32_shl();
                        } else {
                            fb.i32_const(*elem_size as i32);
                            fb.i32_mul();
                        }
                    }
                    emit_load_scalar(fb, sz, is_signed_ty(ty), base_addr);
                    emit_val_write(ctx, fb, f, locs, *dst, sz);
                    ii += 2;
                    continue;
                }
                IrInst::StorePtr { addr, val, ty, .. }
                    if *addr == *ia_dst && is_scalar_i32_ty(program, ty) =>
                {
                    let sz = type_size(program, ty);
                    let idx_sz = val_size(ctx, f.id, *index);
                    emit_val_read(ctx, fb, f, locs, *index, idx_sz, false);
                    if *elem_size > 1 {
                        if elem_size.is_power_of_two() {
                            fb.i32_const(elem_size.trailing_zeros() as i32);
                            fb.i32_shl();
                        } else {
                            fb.i32_const(*elem_size as i32);
                            fb.i32_mul();
                        }
                    }
                    emit_val_read(ctx, fb, f, locs, *val, sz, false);
                    emit_store_scalar(fb, sz, base_addr);
                    ii += 2;
                    continue;
                }
                _ => {}
            }
        }
        emit_inst(ctx, fb, f, locs, &insts[ii])?;
        ii += 1;
    }
    Ok(())
}

fn emit_stackifier_cfg(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    phi_copies: &PhiCopyMap,
    plan: &crate::cfg_struct::StackifierPlan,
) -> Result<(), String> {
    let mut bb_map: HashMap<BlockId, usize> = HashMap::with_capacity(f.blocks.len());
    for (i, bb) in f.blocks.iter().enumerate() {
        bb_map.insert(bb.id, i);
    }
    let mut labels: Vec<WasmLabel> = Vec::new();

    for &tgt in &plan.top_blocks {
        fb.block_void();
        labels.push(WasmLabel::LoopBreak(Some(tgt)));
    }

    for (i, &bb_id) in plan.order.iter().enumerate() {
        if plan.block_closes.contains(&bb_id) {
            let popped = labels.pop();
            debug_assert!(matches!(popped, Some(WasmLabel::LoopBreak(Some(t))) if t == bb_id));
            fb.end();
        }
        if let Some(&hdr) = plan.loop_starts.get(&i) {
            fb.loop_void();
            labels.push(WasmLabel::LoopContinue(hdr));
            if let Some(inners) = plan.loop_inner_blocks.get(&hdr) {
                for &tgt in inners {
                    fb.block_void();
                    labels.push(WasmLabel::LoopBreak(Some(tgt)));
                }
            }
        }

        let bb = &f.blocks[bb_map[&bb_id]];
        let next_bb = plan.order.get(i + 1).copied();
        emit_block_insts(ctx, fb, f, locs, &bb.insts)?;

        match bb.term {
            Terminator::Return(v) => emit_return_term(ctx, fb, f, locs, v),
            Terminator::Unreachable => fb.unreachable(),
            Terminator::Goto(tgt) => {
                emit_phi_edge(ctx, fb, f, locs, phi_copies, bb_id, tgt);
                if next_bb != Some(tgt) {
                    let d = find_label_depth(&labels, tgt)
                        .ok_or_else(|| format!("wasm32 stackifier: unresolved label {tgt}"))?;
                    fb.br(d);
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let then_has_phi = phi_copies
                    .get(&(bb_id, then_bb))
                    .is_some_and(|v| !v.is_empty());
                let else_has_phi = phi_copies
                    .get(&(bb_id, else_bb))
                    .is_some_and(|v| !v.is_empty());
                if next_bb == Some(else_bb) && !else_has_phi {
                    emit_val_read(ctx, fb, f, locs, cond, 1, false);
                    if !then_has_phi && next_bb != Some(then_bb) {
                        let d = find_label_depth(&labels, then_bb).ok_or_else(|| {
                            format!("wasm32 stackifier: unresolved label {then_bb}")
                        })?;
                        fb.br_if(d);
                    } else if next_bb != Some(then_bb) || then_has_phi {
                        fb.if_void();
                        labels.push(WasmLabel::If);
                        emit_phi_edge(ctx, fb, f, locs, phi_copies, bb_id, then_bb);
                        if next_bb != Some(then_bb) {
                            let d = find_label_depth(&labels, then_bb).ok_or_else(|| {
                                format!("wasm32 stackifier: unresolved label {then_bb}")
                            })?;
                            fb.br(d);
                        }
                        labels.pop();
                        fb.end();
                    }
                } else if next_bb == Some(then_bb) && !then_has_phi {
                    emit_val_read(ctx, fb, f, locs, cond, 1, false);
                    fb.i32_eqz();
                    if !else_has_phi {
                        let d = find_label_depth(&labels, else_bb).ok_or_else(|| {
                            format!("wasm32 stackifier: unresolved label {else_bb}")
                        })?;
                        fb.br_if(d);
                    } else {
                        fb.if_void();
                        labels.push(WasmLabel::If);
                        emit_phi_edge(ctx, fb, f, locs, phi_copies, bb_id, else_bb);
                        let d = find_label_depth(&labels, else_bb).ok_or_else(|| {
                            format!("wasm32 stackifier: unresolved label {else_bb}")
                        })?;
                        fb.br(d);
                        labels.pop();
                        fb.end();
                    }
                } else {
                    emit_val_read(ctx, fb, f, locs, cond, 1, false);
                    fb.if_void();
                    labels.push(WasmLabel::If);
                    emit_phi_edge(ctx, fb, f, locs, phi_copies, bb_id, then_bb);
                    if next_bb != Some(then_bb) {
                        let d = find_label_depth(&labels, then_bb).ok_or_else(|| {
                            format!("wasm32 stackifier: unresolved label {then_bb}")
                        })?;
                        fb.br(d);
                    }
                    fb.else_();
                    emit_phi_edge(ctx, fb, f, locs, phi_copies, bb_id, else_bb);
                    if next_bb != Some(else_bb) {
                        let d = find_label_depth(&labels, else_bb).ok_or_else(|| {
                            format!("wasm32 stackifier: unresolved label {else_bb}")
                        })?;
                        fb.br(d);
                    }
                    labels.pop();
                    fb.end();
                }
            }
            Terminator::Switch(_) => {
                return Err(
                    "wasm32 stackifier: Terminator::Switch must be lowered before codegen"
                        .to_string(),
                );
            }
        }

        if let Some(ends) = plan.loop_ends.get(&i) {
            for &hdr in ends {
                let popped = labels.pop();
                debug_assert!(matches!(popped, Some(WasmLabel::LoopContinue(h)) if h == hdr));
                fb.end();
            }
        }
    }

    debug_assert!(labels.is_empty());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_structured_node(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    bb_map: &HashMap<BlockId, usize>,
    phi_copies: &PhiCopyMap,
    labels: &mut Vec<WasmLabel>,
    node: &crate::cfg_struct::StructNode,
) -> Result<(), String> {
    use crate::cfg_struct::{BlockExit, StructNode};
    match node {
        StructNode::Seq(nodes) => {
            for n in nodes {
                emit_structured_node(ctx, fb, f, locs, bb_map, phi_copies, labels, n)?;
            }
        }
        StructNode::Block { bb_id, exit } => {
            let bb = &f.blocks[bb_map[bb_id]];
            emit_block_insts(ctx, fb, f, locs, &bb.insts)?;
            match *exit {
                BlockExit::Return(v) => emit_return_term(ctx, fb, f, locs, v),
                BlockExit::Unreachable => fb.unreachable(),
                BlockExit::Fallthrough { to } => {
                    emit_phi_edge(ctx, fb, f, locs, phi_copies, *bb_id, to);
                }
                BlockExit::Branch { to } => {
                    emit_phi_edge(ctx, fb, f, locs, phi_copies, *bb_id, to);
                    let depth = find_label_depth(labels, to)
                        .ok_or_else(|| format!("wasm32 structured CFG: unresolved label {to}"))?;
                    fb.br(depth);
                }
            }
        }
        StructNode::If {
            bb_id,
            cond,
            then_node,
            else_node,
            ..
        } => {
            let bb = &f.blocks[bb_map[bb_id]];
            emit_block_insts(ctx, fb, f, locs, &bb.insts)?;
            emit_val_read(ctx, fb, f, locs, *cond, 1, false);
            fb.if_void();
            labels.push(WasmLabel::If);
            emit_structured_node(ctx, fb, f, locs, bb_map, phi_copies, labels, then_node)?;
            if let Some(en) = else_node {
                fb.else_();
                emit_structured_node(ctx, fb, f, locs, bb_map, phi_copies, labels, en)?;
            }
            labels.pop();
            fb.end();
        }
        StructNode::Loop { header, exit, body } => {
            if fb.simd128
                && crate::simd::try_emit_simd_loop(ctx, fb, f, locs, bb_map, *header, *exit, body)?
            {
                return Ok(());
            }
            fb.block_void();
            labels.push(WasmLabel::LoopBreak(*exit));
            fb.loop_void();
            labels.push(WasmLabel::LoopContinue(*header));
            emit_structured_node(ctx, fb, f, locs, bb_map, phi_copies, labels, body)?;
            labels.pop();
            fb.end();
            labels.pop();
            fb.end();
        }
        StructNode::Edge { from, to, branch } => {
            if *from != u32::MAX {
                emit_phi_edge(ctx, fb, f, locs, phi_copies, *from, *to);
            }
            if *branch {
                let depth = find_label_depth(labels, *to)
                    .ok_or_else(|| format!("wasm32 structured CFG: unresolved edge label {to}"))?;
                fb.br(depth);
            }
        }
    }
    Ok(())
}

pub(super) fn compile_function(ctx: &ModuleCtx<'_>, f: &IrFunction) -> Result<WasmDefFn, String> {
    let program = ctx.program;
    let locs = FnLocals::build(program, ctx.layout, ctx.state_model, ctx.relocatable, f);
    let mut fb = FuncBuilder::new_with_simd(
        ctx.relocatable,
        ctx.layout.variant == Wasm32Variant::Simd128,
    );

    // Prologue: spill escaped scalar params, slice params, and aggregate params into Uchiguri frame.
    let escaped = &ctx.layout.fn_escaped_locals[&f.id];
    for i in 0..f.param_count {
        let loc = &f.locals[i];
        let (p0, p1) = locs.param_locals[&loc.id];
        if let Some(len_l) = p1 {
            // Slice param `(ptr, len)` -> store at slot + 0, slot + 4.
            emit_slot_addr(ctx, &mut fb, f, &locs, loc.id);
            fb.local_tee(locs.tmp0);
            fb.local_get(p0);
            fb.i32_store(0, 0);
            fb.local_get(locs.tmp0);
            fb.local_get(len_l);
            fb.i32_store(0, 4);
        } else if escaped.contains(&loc.id) {
            let sz = type_size(program, &loc.ty);
            if is_scalar_i32_ty(program, &loc.ty) {
                emit_slot_addr(ctx, &mut fb, f, &locs, loc.id);
                fb.local_get(p0);
                emit_store_scalar(&mut fb, sz, 0);
            } else if sz > 0 {
                emit_slot_addr(ctx, &mut fb, f, &locs, loc.id);
                fb.local_set(locs.tmp0);
                fb.local_get(p0);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(&mut fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
            }
        }
    }

    // Collect phi copies per `(pred_bb, dst_bb)`.
    let mut phi_copies: PhiCopyMap = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrInst::Phi { dst, ty, incoming } = inst {
                for &(pred, src) in incoming {
                    phi_copies
                        .entry((pred, bb.id))
                        .or_default()
                        .push((*dst, src, ty.clone()));
                }
            }
        }
    }

    // Fast path 1: single-block function needs zero dispatch loop.
    if f.blocks.len() == 1 {
        let bb = &f.blocks[0];
        emit_block_insts(ctx, &mut fb, f, &locs, &bb.insts)?;
        match bb.term {
            Terminator::Return(v) => emit_return_term(ctx, &mut fb, f, &locs, v),
            Terminator::Unreachable => fb.unreachable(),
            Terminator::Goto(_) | Terminator::Branch { .. } | Terminator::Switch(_) => {
                fb.unreachable()
            }
        }
    } else if let Some(tree) = crate::cfg_struct::try_build_structured_cfg(f) {
        // Fast path 2: structured Wasm `block`/`loop`/`if`/`else` without `br_table`.
        let mut bb_map: HashMap<BlockId, usize> = HashMap::with_capacity(f.blocks.len());
        for (i, bb) in f.blocks.iter().enumerate() {
            bb_map.insert(bb.id, i);
        }
        let mut labels = Vec::new();
        emit_structured_node(
            ctx,
            &mut fb,
            f,
            &locs,
            &bb_map,
            &phi_copies,
            &mut labels,
            &tree,
        )?;
        let ret_sz = type_size(program, &f.ret_ty);
        if !matches!(f.ret_ty, IrType::Unit) && ret_sz <= 4 {
            fb.unreachable();
        }
    } else if let Some(plan) = crate::cfg_struct::try_build_stackifier_cfg(f) {
        // Fast path 3: Stackifier structured Wasm `block`/`loop`/`br` for any reducible CFG
        // (multi-exit loops, `&&`/`||` diamonds, early returns) with zero `br_table` (#382).
        emit_stackifier_cfg(ctx, &mut fb, f, &locs, &phi_copies, &plan)?;
        let ret_sz = type_size(program, &f.ret_ty);
        if !matches!(f.ret_ty, IrType::Unit) && ret_sz <= 4 {
            fb.unreachable();
        }
    } else {
        // Universal CFG dispatcher:
        //   $bb = 0
        //   loop $dispatch
        //     block $b_{N-1}
        //       ...
        //         block $b_0
        //           br_table 0 1 ... N-1 0 (local.get $bb)
        //         end
        //         <bb 0 body; set $bb = target; br $dispatch>
        //       ...
        //     end
        //     <bb N-1 body; set $bb = target; br $dispatch>
        //   end
        let n = f.blocks.len();
        let mut bb_to_idx: HashMap<BlockId, usize> = HashMap::new();
        for (i, bb) in f.blocks.iter().enumerate() {
            bb_to_idx.insert(bb.id, i);
        }

        fb.i32_const(0);
        fb.local_set(locs.bb_local);
        fb.loop_void();
        for _ in 0..n {
            fb.block_void();
        }
        fb.local_get(locs.bb_local);
        let targets: Vec<u32> = (0..n as u32).collect();
        fb.br_table(&targets, 0);

        for (bi, bb) in f.blocks.iter().enumerate() {
            fb.end(); // closes block $b_{bi}; remaining enclosing blocks = (n - 1 - bi), loop is at depth (n - 1 - bi)
            let loop_depth = (n - 1 - bi) as u32;
            emit_block_insts(ctx, &mut fb, f, &locs, &bb.insts)?;
            match bb.term {
                Terminator::Goto(tgt) => {
                    emit_phi_edge(ctx, &mut fb, f, &locs, &phi_copies, bb.id, tgt);
                    fb.i32_const(bb_to_idx[&tgt] as i32);
                    fb.local_set(locs.bb_local);
                    fb.br(loop_depth);
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    emit_val_read(ctx, &mut fb, f, &locs, cond, 1, false);
                    fb.if_void();
                    emit_phi_edge(ctx, &mut fb, f, &locs, &phi_copies, bb.id, then_bb);
                    fb.i32_const(bb_to_idx[&then_bb] as i32);
                    fb.local_set(locs.bb_local);
                    fb.br(loop_depth + 1);
                    fb.else_();
                    emit_phi_edge(ctx, &mut fb, f, &locs, &phi_copies, bb.id, else_bb);
                    fb.i32_const(bb_to_idx[&else_bb] as i32);
                    fb.local_set(locs.bb_local);
                    fb.br(loop_depth + 1);
                    fb.end();
                }
                Terminator::Return(v) => {
                    emit_return_term(ctx, &mut fb, f, &locs, v);
                }
                Terminator::Unreachable => {
                    fb.unreachable();
                }
                Terminator::Switch(_) => {
                    return Err(
                        "wasm32 codegen: Terminator::Switch must be lowered before codegen"
                            .to_string(),
                    );
                }
            }
        }
        fb.end(); // end loop
        fb.unreachable();
    }

    let ft = ctx.fn_wasm_sig(f);
    let type_idx = ctx.type_map[&ft];
    let sym = wasm_sym(&f.name);
    let export_name = if f.is_pub || f.name == "main" || f.export_name.is_some() {
        Some(f.export_name.clone().unwrap_or_else(|| sym.clone()))
    } else {
        None
    };

    Ok(WasmDefFn {
        name: sym,
        export_name,
        type_idx,
        extra_locals: locs.extra_locals,
        code: fb.code,
        wat_body: fb.wat,
        relocs: fb.relocs,
    })
}
