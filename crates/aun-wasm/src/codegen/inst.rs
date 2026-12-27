use super::*;
use aun_ir::codegen_util::ValExt;

fn emit_slice_arg_pair(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    arg: ValueId,
) {
    if let Some(&(p_l, len_l)) = locs.slice_val_locals.get(&arg) {
        fb.local_get(p_l);
        fb.local_get(len_l);
    } else {
        emit_val_addr(ctx, fb, f, locs, arg);
        fb.local_tee(locs.tmp0);
        fb.i32_load(0, 0);
        fb.local_get(locs.tmp0);
        fb.i32_load(0, 4);
    }
}

pub(super) fn emit_inst(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    inst: &IrInst,
) -> Result<(), String> {
    let program = ctx.program;
    match inst {
        IrInst::Phi { .. } | IrInst::CriticalEnter | IrInst::CriticalExit => {}
        IrInst::ConstInt { dst, val, ty } => {
            if locs.fn_consts.contains_key(dst) {
                return Ok(());
            }
            let sz = type_size(program, ty);
            fb.i32_const(*val as i32);
            emit_val_write(ctx, fb, f, locs, *dst, sz);
        }
        IrInst::ConstBool { dst, val } => {
            if locs.fn_consts.contains_key(dst) {
                return Ok(());
            }
            fb.i32_const(i32::from(*val));
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        IrInst::LoadLocal { dst, slot, ty } => {
            if locs.slice_val_locals.contains_key(dst) {
                return Ok(());
            }
            let sz = type_size(program, ty);
            if let Some(&sl) = locs.slot_local.get(slot) {
                let signed = is_signed_ty(ty);
                fb.local_get(sl);
                if !locs
                    .slot_ext
                    .get(slot)
                    .is_some_and(|e| e.satisfies(sz, signed))
                {
                    emit_mask_extend(fb, sz, signed);
                }
                emit_val_write(ctx, fb, f, locs, *dst, sz);
            } else if is_scalar_i32_ty(program, ty) {
                emit_slot_addr(ctx, fb, f, locs, *slot);
                emit_load_scalar(fb, sz, is_signed_ty(ty), 0);
                emit_val_write(ctx, fb, f, locs, *dst, sz);
            } else if sz > 0 {
                emit_val_addr(ctx, fb, f, locs, *dst);
                fb.local_set(locs.tmp0);
                emit_slot_addr(ctx, fb, f, locs, *slot);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
            }
        }
        IrInst::StoreLocal { slot, val, ty } => {
            let sz = type_size(program, ty);
            if let Some(&sl) = locs.slot_local.get(slot) {
                emit_val_read(ctx, fb, f, locs, *val, sz, is_signed_ty(ty));
                fb.local_set(sl);
            } else if is_scalar_i32_ty(program, ty) {
                emit_slot_addr(ctx, fb, f, locs, *slot);
                emit_val_read_trunc(ctx, fb, f, locs, *val, sz);
                emit_store_scalar(fb, sz, 0);
            } else if sz > 0 {
                emit_slot_addr(ctx, fb, f, locs, *slot);
                fb.local_set(locs.tmp0);
                emit_val_addr(ctx, fb, f, locs, *val);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
            }
        }
        IrInst::AddrLocal { dst, slot } => {
            if locs.const_addrs.contains_key(dst) || locs.elided_addrs.contains(dst) {
                return Ok(());
            }
            emit_slot_addr(ctx, fb, f, locs, *slot);
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::AddrGlobal { dst, global } => {
            if locs.const_addrs.contains_key(dst) || locs.elided_addrs.contains(dst) {
                return Ok(());
            }
            match ctx.layout.global_locs[&(*global as usize)] {
                GlobalLoc::RoData(addr) => ctx.emit_rodata_addr(fb, addr),
                GlobalLoc::Ram(off) => ctx.emit_ram_addr(fb, locs.ctx_local, off),
                GlobalLoc::Fixed(addr) => fb.i32_const(addr as i32),
            }
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::AddrFn { dst, target } => {
            let wasm_idx = match target {
                IrFnTarget::Fn(fid) => ctx.fn_func_idx[fid],
                IrFnTarget::Extern(eid) => ctx.extern_func_idx[eid],
            };
            let slot = ctx.fn_table_slot[&wasm_idx];
            let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
            fb.i32_const_table_idx(slot, sym_idx);
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::FieldAddr {
            dst,
            base,
            byte_offset,
        } => {
            if locs.const_addrs.contains_key(dst) || locs.elided_addrs.contains(dst) {
                return Ok(());
            }
            emit_val_read(ctx, fb, f, locs, *base, 4, false);
            if *byte_offset != 0 {
                fb.i32_const(*byte_offset as i32);
                fb.i32_add();
            }
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::IndexAddr {
            dst,
            base,
            index,
            elem_size,
            ..
        } => {
            let idx_sz = val_size(ctx, f.id, *index);
            if let Some(&stripped_root) = locs.stripped_index_addrs.get(dst) {
                if let Some(root) = stripped_root {
                    emit_addr_root(ctx, fb, f, locs, root);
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
                    fb.i32_add();
                } else {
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
                }
                emit_val_write(ctx, fb, f, locs, *dst, 4);
                return Ok(());
            }
            emit_val_read(ctx, fb, f, locs, *base, 4, false);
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
            fb.i32_add();
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::LoadPtr { dst, addr, ty, .. } => {
            let sz = type_size(program, ty);
            if is_scalar_i32_ty(program, ty) {
                if let Some(&abs) = locs.const_addrs.get(addr) {
                    fb.i32_const(0);
                    emit_load_scalar(fb, sz, is_signed_ty(ty), abs);
                } else if let Some(&(root, off)) = locs.addr_offsets.get(addr) {
                    emit_addr_root(ctx, fb, f, locs, root);
                    emit_load_scalar(fb, sz, is_signed_ty(ty), off);
                } else {
                    emit_val_read(ctx, fb, f, locs, *addr, 4, false);
                    emit_load_scalar(fb, sz, is_signed_ty(ty), 0);
                }
                emit_val_write(ctx, fb, f, locs, *dst, sz);
            } else if sz > 0 {
                emit_val_addr(ctx, fb, f, locs, *dst);
                fb.local_set(locs.tmp0);
                emit_val_read(ctx, fb, f, locs, *addr, 4, false);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
            }
        }
        IrInst::StorePtr { addr, val, ty, .. } => {
            let sz = type_size(program, ty);
            if is_scalar_i32_ty(program, ty) {
                if let Some(&abs) = locs.const_addrs.get(addr) {
                    fb.i32_const(0);
                    emit_val_read_trunc(ctx, fb, f, locs, *val, sz);
                    emit_store_scalar(fb, sz, abs);
                } else if let Some(&(root, off)) = locs.addr_offsets.get(addr) {
                    emit_addr_root(ctx, fb, f, locs, root);
                    emit_val_read_trunc(ctx, fb, f, locs, *val, sz);
                    emit_store_scalar(fb, sz, off);
                } else {
                    emit_val_read(ctx, fb, f, locs, *addr, 4, false);
                    emit_val_read_trunc(ctx, fb, f, locs, *val, sz);
                    emit_store_scalar(fb, sz, 0);
                }
            } else if sz > 0 {
                emit_val_read(ctx, fb, f, locs, *addr, 4, false);
                fb.local_set(locs.tmp0);
                emit_val_addr(ctx, fb, f, locs, *val);
                fb.local_set(locs.tmp1);
                emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, sz as u32);
            }
        }
        IrInst::MemCopy {
            dst_addr,
            src_addr,
            len,
        } => {
            emit_val_read(ctx, fb, f, locs, *dst_addr, 4, false);
            fb.local_set(locs.tmp0);
            emit_val_read(ctx, fb, f, locs, *src_addr, 4, false);
            fb.local_set(locs.tmp1);
            emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, *len as u32);
        }
        IrInst::MemSet { dst_addr, val, len } => {
            let l = *len as u32;
            emit_val_read(ctx, fb, f, locs, *dst_addr, 4, false);
            fb.local_set(locs.tmp0);
            emit_val_read(ctx, fb, f, locs, *val, 1, false);
            fb.local_set(locs.tmp1);
            if let Some(v128_l) = locs.tmp_v128 {
                crate::simd::emit_memset_simd(fb, locs.tmp0, locs.tmp1, locs.tmp2, v128_l, l);
                return Ok(());
            }
            fb.i32_const(l as i32);
            fb.local_set(locs.tmp2);
            fb.block_void();
            fb.loop_void();
            fb.local_get(locs.tmp2);
            fb.i32_eqz();
            fb.br_if(1);
            fb.local_get(locs.tmp0);
            fb.local_get(locs.tmp1);
            fb.i32_store8(0);
            fb.local_get(locs.tmp0);
            fb.i32_const(1);
            fb.i32_add();
            fb.local_set(locs.tmp0);
            fb.local_get(locs.tmp2);
            fb.i32_const(1);
            fb.i32_sub();
            fb.local_set(locs.tmp2);
            fb.br(0);
            fb.end();
            fb.end();
        }
        IrInst::SlicePtr { dst, slice, .. } => {
            if locs.elided_slice_extracts.contains(dst) {
                return Ok(());
            }
            if let Some(&(p_l, _)) = locs.slice_val_locals.get(slice) {
                fb.local_get(p_l);
            } else {
                emit_val_addr(ctx, fb, f, locs, *slice);
                fb.i32_load(0, 0);
            }
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::SliceLen { dst, slice, .. } => {
            if locs.elided_slice_extracts.contains(dst) {
                return Ok(());
            }
            if let Some(&(_, len_l)) = locs.slice_val_locals.get(slice) {
                fb.local_get(len_l);
            } else {
                emit_val_addr(ctx, fb, f, locs, *slice);
                fb.i32_load(0, 4);
            }
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::FixedInt {
            dst,
            val,
            base,
            frac_bits,
        } => {
            let sz = base.byte_size();
            let signed = matches!(base, IntType::I8 | IntType::I16 | IntType::I32);
            emit_val_read(ctx, fb, f, locs, *val, sz, signed);
            if *frac_bits > 0 {
                fb.i32_const(i32::from(*frac_bits));
                if signed {
                    fb.i32_shr_s();
                } else {
                    fb.i32_shr_u();
                }
            }
            emit_val_write(ctx, fb, f, locs, *dst, sz);
        }
        IrInst::Cast {
            dst,
            val,
            from_ty,
            to_ty,
        } => {
            let fsz = type_size(program, from_ty);
            let tsz = type_size(program, to_ty);
            let fsgn = is_signed_ty(from_ty);
            let tsgn = is_signed_ty(to_ty);
            emit_val_read(ctx, fb, f, locs, *val, fsz, fsgn);
            if matches!(to_ty, IrType::Bool) {
                fb.i32_const(0);
                fb.i32_ne();
            } else if !ValExt::from_load(fsz, fsgn).satisfies(tsz, tsgn) {
                emit_mask_extend(fb, tsz, tsgn);
            }
            emit_val_write(ctx, fb, f, locs, *dst, tsz);
        }
        IrInst::BitCount {
            dst,
            op,
            src_ty,
            val,
            non_zero,
        } => {
            let sz = src_ty.byte_size();
            let bits = i32::from(src_ty.bit_width());
            emit_val_read(ctx, fb, f, locs, *val, sz, false);
            match op {
                aun_ir::BitCountOp::Ctz => {
                    if !*non_zero && bits < 32 {
                        fb.i32_const(1i32 << bits);
                        fb.i32_or();
                    }
                    fb.i32_ctz();
                }
                aun_ir::BitCountOp::Clz => {
                    fb.i32_clz();
                    if bits < 32 {
                        fb.i32_const(32 - bits);
                        fb.i32_sub();
                    }
                }
                aun_ir::BitCountOp::Popcnt => {
                    fb.i32_popcnt();
                }
            }
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        IrInst::UnOp {
            dst, op, ty, val, ..
        } => {
            let sz = type_size(program, ty);
            let signed = is_signed_ty(ty);
            match op {
                IrUnOp::Neg => {
                    fb.i32_const(0);
                    emit_val_read_trunc(ctx, fb, f, locs, *val, sz);
                    fb.i32_sub();
                    emit_mask_extend(fb, sz, signed);
                }
                IrUnOp::Not => {
                    if matches!(ty, IrType::Bool) {
                        emit_val_read(ctx, fb, f, locs, *val, 1, false);
                        fb.i32_eqz();
                    } else if !signed && sz == 1 {
                        emit_val_read(ctx, fb, f, locs, *val, 1, false);
                        fb.i32_const(0xFF);
                        fb.i32_xor();
                    } else if !signed && sz == 2 {
                        emit_val_read(ctx, fb, f, locs, *val, 2, false);
                        fb.i32_const(0xFFFF);
                        fb.i32_xor();
                    } else {
                        emit_val_read(ctx, fb, f, locs, *val, sz, signed);
                        fb.i32_const(-1);
                        fb.i32_xor();
                    }
                }
            }
            emit_val_write(ctx, fb, f, locs, *dst, sz);
        }
        IrInst::BinOp {
            dst,
            op,
            ty,
            lhs,
            rhs,
            ..
        } => {
            emit_binop(ctx, fb, f, locs, *dst, *op, ty, *lhs, *rhs);
        }
        IrInst::Call {
            dst, func, args, ..
        } => {
            let callee = &program.functions[*func as usize];
            let ret_sz = type_size(program, &callee.ret_ty);
            let is_sret = ret_sz > 4;
            if let Some(cl) = locs.ctx_local {
                fb.local_get(cl);
            }
            if is_sret {
                if let Some(d) = dst {
                    emit_val_addr(ctx, fb, f, locs, *d);
                } else {
                    fb.i32_const(0);
                }
            }
            for (i, &arg) in args.iter().enumerate() {
                let pty = &callee.locals[i].ty;
                let psz = type_size(program, pty);
                if matches!(pty, IrType::Slice { .. }) {
                    emit_slice_arg_pair(ctx, fb, f, locs, arg);
                } else if is_scalar_i32_ty(program, pty) {
                    emit_val_read(ctx, fb, f, locs, arg, psz, is_signed_ty(pty));
                } else {
                    emit_val_addr(ctx, fb, f, locs, arg);
                }
            }
            let wasm_idx = ctx.fn_func_idx[func];
            let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
            fb.call(wasm_idx, sym_idx);
            if !matches!(callee.ret_ty, IrType::Unit) && !is_sret {
                if let Some(d) = dst {
                    emit_val_write(ctx, fb, f, locs, *d, ret_sz);
                } else {
                    fb.drop_val();
                }
            }
        }
        IrInst::ExternCall {
            dst,
            extern_fn,
            args,
        } => {
            let ef = &program.externs[*extern_fn as usize];
            let ret_sz = ef
                .ret
                .as_ref()
                .map(|(ty, _)| type_size(program, ty))
                .unwrap_or(0);
            for (i, &arg) in args.iter().enumerate() {
                let pty = &ef.params[i].1;
                let psz = type_size(program, pty);
                if matches!(pty, IrType::Slice { .. }) {
                    emit_slice_arg_pair(ctx, fb, f, locs, arg);
                } else if is_scalar_i32_ty(program, pty) {
                    emit_val_read(ctx, fb, f, locs, arg, psz, is_signed_ty(pty));
                } else {
                    emit_val_addr(ctx, fb, f, locs, arg);
                }
            }
            let wasm_idx = ctx.extern_func_idx[extern_fn];
            let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
            fb.call(wasm_idx, sym_idx);
            if ret_sz > 0 && ret_sz <= 4 {
                if let Some(d) = dst {
                    emit_val_write(ctx, fb, f, locs, *d, ret_sz);
                } else {
                    fb.drop_val();
                }
            }
        }
        IrInst::CallIndirect {
            dst,
            addr,
            args,
            sig,
        } => {
            let ret_sz = sig
                .and_then(|sid| program.fn_ptr_sigs.get(sid as usize))
                .and_then(|s| s.ret.as_ref())
                .map(|(ty, _)| type_size(program, ty))
                .unwrap_or(0);
            let is_sret = ret_sz > 4;
            if let Some(cl) = locs.ctx_local {
                fb.local_get(cl);
            }
            if is_sret {
                if let Some(d) = dst {
                    emit_val_addr(ctx, fb, f, locs, *d);
                } else {
                    fb.i32_const(0);
                }
            }
            for &(arg, ref pty) in args {
                let psz = type_size(program, pty);
                if matches!(pty, IrType::Slice { .. }) {
                    emit_slice_arg_pair(ctx, fb, f, locs, arg);
                } else if is_scalar_i32_ty(program, pty) {
                    emit_val_read(ctx, fb, f, locs, arg, psz, is_signed_ty(pty));
                } else {
                    emit_val_addr(ctx, fb, f, locs, arg);
                }
            }
            emit_val_read(ctx, fb, f, locs, *addr, 4, false);
            let ft = if let Some(sid) = sig {
                ctx.fn_ptr_wasm_sig(*sid)
            } else {
                let mut params = Vec::new();
                if ctx.state_model == StateModel::Context {
                    params.push(ValType::I32);
                }
                if is_sret {
                    params.push(ValType::I32);
                }
                for (_, pty) in args {
                    if matches!(pty, IrType::Slice { .. }) {
                        params.push(ValType::I32);
                        params.push(ValType::I32);
                    } else {
                        params.push(ValType::I32);
                    }
                }
                FuncType {
                    params,
                    results: vec![],
                }
            };
            let tidx = ctx.type_map[&ft];
            fb.call_indirect(tidx);
            if ret_sz > 0 && !is_sret {
                if let Some(d) = dst {
                    emit_val_write(ctx, fb, f, locs, *d, ret_sz);
                } else {
                    fb.drop_val();
                }
            }
        }
        IrInst::StateTransition {
            machine_id,
            machine_addr,
            to_state,
            field_vals,
            ..
        } => {
            let mdef = &program.machines[*machine_id as usize];
            // Invoke `on_exit` hook for the current state (if any state defines one).
            let exit_hooks: Vec<(u8, u32)> = mdef
                .states
                .iter()
                .filter_map(|st| st.on_exit.map(|fn_id| (st.id, fn_id)))
                .collect();
            if !exit_hooks.is_empty() {
                emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                fb.i32_load8_u(mdef.tag_offset as u32);
                fb.local_set(locs.tmp3);
                fb.block_void();
                for (st_id, exit_fn) in exit_hooks {
                    fb.local_get(locs.tmp3);
                    fb.i32_const(i32::from(st_id));
                    fb.i32_eq();
                    fb.if_void();
                    if let Some(cl) = locs.ctx_local {
                        fb.local_get(cl);
                    }
                    emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                    let wasm_idx = ctx.fn_func_idx[&exit_fn];
                    let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
                    fb.call(wasm_idx, sym_idx);
                    fb.br(1);
                    fb.end();
                }
                fb.end();
            }

            // Write new state tag and payload fields.
            emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
            fb.i32_const(i32::from(*to_state));
            fb.i32_store8(mdef.tag_offset as u32);
            for &(off, fv, ref fty) in field_vals {
                let fsz = type_size(program, fty);
                let total_off = (mdef.payload_offset + off) as u32;
                if is_scalar_i32_ty(program, fty) {
                    emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                    emit_val_read(ctx, fb, f, locs, fv, fsz, false);
                    emit_store_scalar(fb, fsz, total_off);
                } else if fsz > 0 {
                    emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                    if total_off != 0 {
                        fb.i32_const(total_off as i32);
                        fb.i32_add();
                    }
                    fb.local_set(locs.tmp0);
                    emit_val_addr(ctx, fb, f, locs, fv);
                    fb.local_set(locs.tmp1);
                    emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, fsz as u32);
                }
            }

            // Invoke `on_enter` hook for the target state (if defined).
            if let Some(enter_fn) = mdef
                .states
                .get(*to_state as usize)
                .and_then(|st| st.on_enter)
            {
                if let Some(cl) = locs.ctx_local {
                    fb.local_get(cl);
                }
                emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                let wasm_idx = ctx.fn_func_idx[&enter_fn];
                let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
                fb.call(wasm_idx, sym_idx);
            }
        }
        IrInst::StateDispatch {
            dst,
            machine_id,
            machine_addr,
            method,
            args,
        } => {
            let mdef = &program.machines[*machine_id as usize];
            emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
            fb.i32_load8_u(mdef.tag_offset as u32);
            fb.local_set(locs.tmp3);

            let mut entries: Vec<(u8, u32)> = Vec::new();
            for st in &mdef.states {
                if let Some(&fid) = st.methods.get(method) {
                    entries.push((st.id, fid));
                }
            }
            fb.block_void();
            for (sid, cfid) in entries {
                fb.local_get(locs.tmp3);
                fb.i32_const(i32::from(sid));
                fb.i32_eq();
                fb.if_void();
                let callee = &program.functions[cfid as usize];
                let ret_sz = type_size(program, &callee.ret_ty);
                let is_sret = ret_sz > 4;
                if let Some(cl) = locs.ctx_local {
                    fb.local_get(cl);
                }
                if is_sret {
                    if let Some(d) = dst {
                        emit_val_addr(ctx, fb, f, locs, *d);
                    } else {
                        fb.i32_const(0);
                    }
                }
                emit_val_read(ctx, fb, f, locs, *machine_addr, 4, false);
                for (i, &arg) in args.iter().enumerate() {
                    let pty = &callee.locals[i + 1].ty;
                    let psz = type_size(program, pty);
                    if matches!(pty, IrType::Slice { .. }) {
                        emit_val_addr(ctx, fb, f, locs, arg);
                        fb.local_tee(locs.tmp0);
                        fb.i32_load(0, 0);
                        fb.local_get(locs.tmp0);
                        fb.i32_load(0, 4);
                    } else if is_scalar_i32_ty(program, pty) {
                        emit_val_read(ctx, fb, f, locs, arg, psz, is_signed_ty(pty));
                    } else {
                        emit_val_addr(ctx, fb, f, locs, arg);
                    }
                }
                let wasm_idx = ctx.fn_func_idx[&cfid];
                let sym_idx = ctx.func_sym_idx.get(&wasm_idx).copied();
                fb.call(wasm_idx, sym_idx);
                if !matches!(callee.ret_ty, IrType::Unit) && !is_sret {
                    if let Some(d) = dst {
                        emit_val_write(ctx, fb, f, locs, *d, ret_sz);
                    } else {
                        fb.drop_val();
                    }
                }
                fb.br(1);
                fb.end();
            }
            fb.end();
        }
        IrInst::Assert { cond, .. } | IrInst::Check { cond, .. } => {
            emit_val_read(ctx, fb, f, locs, *cond, 1, false);
            fb.i32_eqz();
            fb.if_void();
            fb.unreachable();
            fb.end();
        }
        IrInst::Panic { .. } => {
            fb.unreachable();
        }
        IrInst::MemFill {
            dst_addr,
            elem_size,
            count,
        } => {
            let esz = *elem_size as u32;
            let cnt = *count as u32;
            if esz > 0 && cnt > 1 {
                // Element 0 is already at dst_addr; replicate to elements 1..cnt.
                emit_val_read(ctx, fb, f, locs, *dst_addr, 4, false);
                fb.local_set(locs.tmp1);
                if let Some(v128_l) = locs.tmp_v128
                    && crate::simd::try_emit_memfill_simd(
                        fb, locs.tmp0, locs.tmp1, locs.tmp2, v128_l, esz, cnt,
                    )
                {
                    return Ok(());
                }
                fb.local_get(locs.tmp1);
                fb.i32_const(esz as i32);
                fb.i32_add();
                fb.local_set(locs.tmp0);
                fb.i32_const((cnt - 1) as i32);
                fb.local_set(locs.tmp2);
                fb.block_void();
                fb.loop_void();
                fb.local_get(locs.tmp2);
                fb.i32_eqz();
                fb.br_if(1);
                let mut off = 0u32;
                while off < esz {
                    fb.local_get(locs.tmp0);
                    fb.local_get(locs.tmp1);
                    fb.i32_load8_u(off);
                    fb.i32_store8(off);
                    off += 1;
                }
                fb.local_get(locs.tmp0);
                fb.i32_const(esz as i32);
                fb.i32_add();
                fb.local_set(locs.tmp0);
                fb.local_get(locs.tmp2);
                fb.i32_const(1);
                fb.i32_sub();
                fb.local_set(locs.tmp2);
                fb.br(0);
                fb.end();
                fb.end();
            }
        }
        IrInst::Select {
            dst,
            ty,
            cond,
            true_val,
            false_val,
        } => {
            let sz = type_size(program, ty);
            let signed = is_signed_ty(ty);
            emit_val_read(ctx, fb, f, locs, *true_val, sz, signed);
            emit_val_read(ctx, fb, f, locs, *false_val, sz, signed);
            emit_val_read(ctx, fb, f, locs, *cond, 1, false);
            fb.select();
            emit_val_write(ctx, fb, f, locs, *dst, sz);
        }
        IrInst::MakeSlice { dst, ptr, len, .. } => {
            if let Some(&(p_l, len_l)) = locs.slice_val_locals.get(dst) {
                emit_val_read(ctx, fb, f, locs, *ptr, 4, false);
                fb.local_set(p_l);
                emit_val_read(ctx, fb, f, locs, *len, 4, false);
                fb.local_set(len_l);
            } else {
                emit_val_addr(ctx, fb, f, locs, *dst);
                fb.local_tee(locs.tmp0);
                emit_val_read(ctx, fb, f, locs, *ptr, 4, false);
                fb.i32_store(0, 0);
                fb.local_get(locs.tmp0);
                emit_val_read(ctx, fb, f, locs, *len, 4, false);
                fb.i32_store(0, 4);
            }
        }
        IrInst::PoolAlloc {
            dst,
            pool_addr,
            init_addr,
            elem_size,
            capacity,
        } => {
            let esz = *elem_size as u32;
            let cap = *capacity as u32;
            let bitmap_off = esz * cap;
            // tmp3 = found handle (0xFF = none), tmp2 = loop idx (0..cap)
            fb.i32_const(0xFF);
            fb.local_set(locs.tmp3);
            fb.i32_const(0);
            fb.local_set(locs.tmp2);
            fb.block_void();
            fb.loop_void();
            fb.local_get(locs.tmp2);
            fb.i32_const(cap as i32);
            fb.i32_ge_u();
            fb.br_if(1);
            // byte_addr = pool_addr + bitmap_off + (idx >> 3)
            emit_val_read(ctx, fb, f, locs, *pool_addr, 4, false);
            fb.i32_const(bitmap_off as i32);
            fb.i32_add();
            fb.local_get(locs.tmp2);
            fb.i32_const(3);
            fb.i32_shr_u();
            fb.i32_add();
            fb.local_tee(locs.tmp0);
            fb.i32_load8_u(0);
            // bit = 1 << (idx & 7)
            fb.i32_const(1);
            fb.local_get(locs.tmp2);
            fb.i32_const(7);
            fb.i32_and();
            fb.i32_shl();
            fb.local_tee(locs.tmp1);
            fb.i32_and();
            fb.i32_eqz();
            fb.if_void();
            // Mark bit set: mem[tmp0] |= tmp1
            fb.local_get(locs.tmp0);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(0);
            fb.local_get(locs.tmp1);
            fb.i32_or();
            fb.i32_store8(0);
            // Copy init_addr -> pool_addr + idx * esz
            emit_val_read(ctx, fb, f, locs, *pool_addr, 4, false);
            fb.local_get(locs.tmp2);
            if esz > 1 {
                fb.i32_const(esz as i32);
                fb.i32_mul();
            }
            fb.i32_add();
            fb.local_set(locs.tmp0);
            emit_val_read(ctx, fb, f, locs, *init_addr, 4, false);
            fb.local_set(locs.tmp1);
            // Save found handle before reusing tmp2 as copy counter.
            fb.local_get(locs.tmp2);
            fb.local_set(locs.tmp3);
            emit_copy_bytes_locals(fb, locs.tmp0, locs.tmp1, locs.tmp2, esz);
            fb.br(2);
            fb.end();
            fb.local_get(locs.tmp2);
            fb.i32_const(1);
            fb.i32_add();
            fb.local_set(locs.tmp2);
            fb.br(0);
            fb.end();
            fb.end();
            fb.local_get(locs.tmp3);
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        IrInst::PoolFree {
            pool_addr,
            handle,
            elem_size,
            capacity,
            ..
        } => {
            let bitmap_off = (*elem_size as u32) * (*capacity as u32);
            emit_val_read(ctx, fb, f, locs, *handle, 1, false);
            fb.local_tee(locs.tmp2);
            fb.i32_const(*capacity as i32);
            fb.i32_lt_u();
            fb.if_void();
            emit_val_read(ctx, fb, f, locs, *pool_addr, 4, false);
            fb.i32_const(bitmap_off as i32);
            fb.i32_add();
            fb.local_get(locs.tmp2);
            fb.i32_const(3);
            fb.i32_shr_u();
            fb.i32_add();
            fb.local_tee(locs.tmp0);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(0);
            fb.i32_const(1);
            fb.local_get(locs.tmp2);
            fb.i32_const(7);
            fb.i32_and();
            fb.i32_shl();
            fb.i32_const(-1);
            fb.i32_xor();
            fb.i32_and();
            fb.i32_store8(0);
            fb.end();
        }
        IrInst::PoolElemAddr {
            dst,
            pool_addr,
            handle,
            elem_size,
            ..
        } => {
            let esz = *elem_size as u32;
            emit_val_read(ctx, fb, f, locs, *pool_addr, 4, false);
            emit_val_read(ctx, fb, f, locs, *handle, 1, false);
            if esz > 1 {
                fb.i32_const(esz as i32);
                fb.i32_mul();
            }
            fb.i32_add();
            emit_val_write(ctx, fb, f, locs, *dst, 4);
        }
        IrInst::QueuePush {
            dst,
            queue_addr,
            val,
            elem_ty,
            capacity,
        } => {
            let esz = type_size(program, elem_ty) as u32;
            let cap = *capacity as u32;
            let mask = (cap - 1) as i32;
            let head_off = esz * cap;
            // tmp0 = head_addr, tmp1 = tail, tmp2 = next_tail, tmp3 = result (0 or 1)
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.i32_const(head_off as i32);
            fb.i32_add();
            fb.local_set(locs.tmp0);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(1); // tail
            fb.local_tee(locs.tmp1);
            fb.i32_const(1);
            fb.i32_add();
            fb.i32_const(mask);
            fb.i32_and();
            fb.local_tee(locs.tmp2); // next_tail
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(0); // head
            fb.i32_eq();
            fb.if_void();
            fb.i32_const(0);
            fb.local_set(locs.tmp3);
            fb.else_();
            // Store element at queue_addr + tail * esz
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.local_get(locs.tmp1);
            if esz > 1 {
                fb.i32_const(esz as i32);
                fb.i32_mul();
            }
            fb.i32_add();
            if is_scalar_i32_ty(program, elem_ty) {
                emit_val_read(ctx, fb, f, locs, *val, esz as u16, false);
                emit_store_scalar(fb, esz as u16, 0);
            } else {
                fb.local_set(locs.tmp1);
                emit_val_read(ctx, fb, f, locs, *val, 4, false);
                fb.local_set(locs.tmp3);
                let mut off = 0u32;
                while off < esz {
                    fb.local_get(locs.tmp1);
                    fb.local_get(locs.tmp3);
                    fb.i32_load8_u(off);
                    fb.i32_store8(off);
                    off += 1;
                }
            }
            // Write next_tail to head_addr + 1
            fb.local_get(locs.tmp0);
            fb.local_get(locs.tmp2);
            fb.i32_store8(1);
            fb.i32_const(1);
            fb.local_set(locs.tmp3);
            fb.end();
            fb.local_get(locs.tmp3);
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        IrInst::QueuePop {
            dst,
            queue_addr,
            out_addr,
            elem_size,
            capacity,
        } => {
            let esz = *elem_size as u32;
            let cap = *capacity as u32;
            let mask = (cap - 1) as i32;
            let head_off = esz * cap;
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.i32_const(head_off as i32);
            fb.i32_add();
            fb.local_set(locs.tmp0);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(0); // head
            fb.local_tee(locs.tmp1);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(1); // tail
            fb.i32_eq();
            fb.if_void();
            fb.i32_const(0);
            fb.local_set(locs.tmp3);
            fb.else_();
            // Copy queue_addr + head * esz -> out_addr
            emit_val_read(ctx, fb, f, locs, *out_addr, 4, false);
            fb.local_set(locs.tmp2);
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.local_get(locs.tmp1);
            if esz > 1 {
                fb.i32_const(esz as i32);
                fb.i32_mul();
            }
            fb.i32_add();
            fb.local_set(locs.tmp3);
            let mut off = 0u32;
            while off < esz {
                fb.local_get(locs.tmp2);
                fb.local_get(locs.tmp3);
                fb.i32_load8_u(off);
                fb.i32_store8(off);
                off += 1;
            }
            // head = (head + 1) & mask
            fb.local_get(locs.tmp0);
            fb.local_get(locs.tmp1);
            fb.i32_const(1);
            fb.i32_add();
            fb.i32_const(mask);
            fb.i32_and();
            fb.i32_store8(0);
            fb.i32_const(1);
            fb.local_set(locs.tmp3);
            fb.end();
            fb.local_get(locs.tmp3);
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        IrInst::QueueIsEmpty {
            dst,
            queue_addr,
            elem_size,
            capacity,
        } => {
            let head_off = (*elem_size as u32) * (*capacity as u32);
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.i32_const(head_off as i32);
            fb.i32_add();
            fb.local_tee(locs.tmp0);
            fb.i32_load8_u(0);
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(1);
            fb.i32_eq();
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        IrInst::QueueLen {
            dst,
            queue_addr,
            elem_size,
            capacity,
        } => {
            let head_off = (*elem_size as u32) * (*capacity as u32);
            let mask = (*capacity as i32) - 1;
            emit_val_read(ctx, fb, f, locs, *queue_addr, 4, false);
            fb.i32_const(head_off as i32);
            fb.i32_add();
            fb.local_tee(locs.tmp0);
            fb.i32_load8_u(1); // tail
            fb.local_get(locs.tmp0);
            fb.i32_load8_u(0); // head
            fb.i32_sub();
            fb.i32_const(mask);
            fb.i32_and();
            emit_val_write(ctx, fb, f, locs, *dst, 1);
        }
        other => {
            return Err(format!(
                "wasm32 backend: unsupported IR instruction {other:?}"
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_binop(
    ctx: &ModuleCtx<'_>,
    fb: &mut FuncBuilder,
    f: &IrFunction,
    locs: &FnLocals,
    dst: ValueId,
    op: IrBinOp,
    ty: &IrType,
    lhs: ValueId,
    rhs: ValueId,
) {
    let program = ctx.program;
    let sz = type_size(program, ty);
    let signed = is_signed_ty(ty);
    let frac_bits = match ty {
        IrType::Fixed { frac_bits, .. } => *frac_bits,
        _ => 0,
    };

    match op {
        IrBinOp::Add | IrBinOp::Sub => {
            emit_val_read_trunc(ctx, fb, f, locs, lhs, sz);
            emit_val_read_trunc(ctx, fb, f, locs, rhs, sz);
            if op == IrBinOp::Add {
                fb.i32_add();
            } else {
                fb.i32_sub();
            }
            emit_mask_extend(fb, sz, signed);
            emit_val_write(ctx, fb, f, locs, dst, sz);
        }
        IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
            emit_val_read(ctx, fb, f, locs, lhs, sz, signed);
            emit_val_read(ctx, fb, f, locs, rhs, sz, signed);
            match op {
                IrBinOp::BitAnd => fb.i32_and(),
                IrBinOp::BitOr => fb.i32_or(),
                _ => fb.i32_xor(),
            }
            emit_val_write(ctx, fb, f, locs, dst, sz);
        }
        IrBinOp::Shl | IrBinOp::Shr => {
            let r_sz = val_size(ctx, f.id, rhs);
            let mask = match sz {
                1 => 7,
                2 => 15,
                _ => 31,
            };
            if op == IrBinOp::Shl {
                emit_val_read_trunc(ctx, fb, f, locs, lhs, sz);
            } else {
                emit_val_read(ctx, fb, f, locs, lhs, sz, signed);
            }
            emit_val_read_trunc(ctx, fb, f, locs, rhs, r_sz);
            // Wasm `i32.shl`/`shr_s`/`shr_u` already mask the shift amount modulo 32 (#383).
            let need_mask = mask != 31
                && !locs
                    .fn_consts
                    .get(&rhs)
                    .is_some_and(|&(c, _)| (c as i32) >= 0 && (c as i32) <= mask);
            if need_mask {
                fb.i32_const(mask);
                fb.i32_and();
            }
            if op == IrBinOp::Shl {
                fb.i32_shl();
                emit_mask_extend(fb, sz, signed);
            } else if signed {
                fb.i32_shr_s();
            } else {
                fb.i32_shr_u();
            }
            emit_val_write(ctx, fb, f, locs, dst, sz);
        }
        IrBinOp::Mul | IrBinOp::MulFixedTrunc => {
            if frac_bits == 0 {
                emit_val_read_trunc(ctx, fb, f, locs, lhs, sz);
                emit_val_read_trunc(ctx, fb, f, locs, rhs, sz);
                fb.i32_mul();
                emit_mask_extend(fb, sz, signed);
            } else {
                // Native 64-bit fixed-point multiply via Wasm `i64` (#284).
                emit_val_read(ctx, fb, f, locs, lhs, sz, signed);
                if signed {
                    fb.i64_extend_i32_s();
                } else {
                    fb.i64_extend_i32_u();
                }
                emit_val_read(ctx, fb, f, locs, rhs, sz, signed);
                if signed {
                    fb.i64_extend_i32_s();
                } else {
                    fb.i64_extend_i32_u();
                }
                fb.i64_mul();
                if signed && op == IrBinOp::MulFixedTrunc {
                    fb.local_set(locs.tmp64);
                    fb.local_get(locs.tmp64);
                    fb.i64_const(0);
                    fb.i64_lt_s();
                    fb.if_i32();
                    fb.i64_const(0);
                    fb.i64_const(0);
                    fb.local_get(locs.tmp64);
                    fb.i64_sub();
                    fb.i64_const(i64::from(frac_bits));
                    fb.i64_shr_u();
                    fb.i64_sub();
                    fb.i32_wrap_i64();
                    fb.else_();
                    fb.local_get(locs.tmp64);
                    fb.i64_const(i64::from(frac_bits));
                    fb.i64_shr_u();
                    fb.i32_wrap_i64();
                    fb.end();
                } else {
                    fb.i64_const(i64::from(frac_bits));
                    if signed {
                        fb.i64_shr_s();
                    } else {
                        fb.i64_shr_u();
                    }
                    fb.i32_wrap_i64();
                }
                emit_mask_extend(fb, sz, signed);
            }
            emit_val_write(ctx, fb, f, locs, dst, sz);
        }
        IrBinOp::Div | IrBinOp::Rem => {
            emit_val_read(ctx, fb, f, locs, lhs, sz, signed);
            fb.local_set(locs.tmp0);
            emit_val_read(ctx, fb, f, locs, rhs, sz, signed);
            fb.local_set(locs.tmp1);
            // Guard against division by zero (Aun returns 0 on div-by-zero when unchecked).
            fb.local_get(locs.tmp1);
            fb.i32_eqz();
            fb.if_i32();
            fb.i32_const(0);
            fb.else_();
            if op == IrBinOp::Div && frac_bits > 0 {
                fb.local_get(locs.tmp0);
                if signed {
                    fb.i64_extend_i32_s();
                } else {
                    fb.i64_extend_i32_u();
                }
                fb.i64_const(i64::from(frac_bits));
                fb.i64_shl();
                fb.local_get(locs.tmp1);
                if signed {
                    fb.i64_extend_i32_s();
                    fb.i64_div_s();
                } else {
                    fb.i64_extend_i32_u();
                    fb.i64_div_u();
                }
                fb.i32_wrap_i64();
            } else {
                fb.local_get(locs.tmp0);
                fb.local_get(locs.tmp1);
                match (op, signed) {
                    (IrBinOp::Div, true) => fb.i32_div_s(),
                    (IrBinOp::Div, false) => fb.i32_div_u(),
                    (IrBinOp::Rem, true) => fb.i32_rem_s(),
                    _ => fb.i32_rem_u(),
                }
            }
            fb.end();
            if signed || frac_bits > 0 {
                emit_mask_extend(fb, sz, signed);
            }
            emit_val_write(ctx, fb, f, locs, dst, sz);
        }
        IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
            let l_sz = val_size(ctx, f.id, lhs);
            emit_val_read(ctx, fb, f, locs, lhs, l_sz, signed);
            emit_val_read(ctx, fb, f, locs, rhs, l_sz, signed);
            match (op, signed) {
                (IrBinOp::Eq, _) => fb.i32_eq(),
                (IrBinOp::Ne, _) => fb.i32_ne(),
                (IrBinOp::Lt, true) => fb.i32_lt_s(),
                (IrBinOp::Lt, false) => fb.i32_lt_u(),
                (IrBinOp::Le, true) => fb.i32_le_s(),
                (IrBinOp::Le, false) => fb.i32_le_u(),
                (IrBinOp::Gt, true) => fb.i32_gt_s(),
                (IrBinOp::Gt, false) => fb.i32_gt_u(),
                (IrBinOp::Ge, true) => fb.i32_ge_s(),
                (IrBinOp::Ge, false) => fb.i32_ge_u(),
                _ => unreachable!(),
            }
            emit_val_write(ctx, fb, f, locs, dst, 1);
        }
    }
}
