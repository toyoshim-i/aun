//! Enum and `u1` identity is needed for checking, but does not change the target ABI.
use aun_ir::*;

fn erase(ty: &mut IrType) {
    match ty {
        IrType::Enum { repr, .. } => *ty = IrType::Int(*repr),
        IrType::U1 => *ty = IrType::Bool,
        IrType::Array { elem, .. }
        | IrType::Pool { elem, .. }
        | IrType::Queue { elem, .. }
        | IrType::Handle(elem)
        | IrType::ConstSlice(elem)
        | IrType::Ref { inner: elem, .. }
        | IrType::VolatileRef { inner: elem, .. }
        | IrType::Slice { elem, .. } => erase(elem),
        _ => {}
    }
}

pub(super) fn erase_enums(p: &mut IrProgram) {
    for g in &mut p.globals {
        erase(&mut g.ty);
    }
    for s in &mut p.structs {
        for (_, ty, _) in &mut s.fields {
            erase(ty);
        }
    }
    for m in &mut p.machines {
        for (_, ty, _) in &mut m.shared_fields {
            erase(ty);
        }
        for st in &mut m.states {
            for (_, ty, _) in &mut st.fields {
                erase(ty);
            }
        }
    }
    for e in &mut p.externs {
        for (_, ty, _) in &mut e.params {
            erase(ty);
        }
        if let Some((ty, _)) = &mut e.ret {
            erase(ty);
        }
    }
    for sig in &mut p.fn_ptr_sigs {
        for (ty, _) in &mut sig.params {
            erase(ty);
        }
        if let Some((ty, _)) = &mut sig.ret {
            erase(ty);
        }
    }
    for f in &mut p.functions {
        erase(&mut f.ret_ty);
        for l in &mut f.locals {
            erase(&mut l.ty);
        }
        for i in f.blocks.iter_mut().flat_map(|b| &mut b.insts) {
            match i {
                IrInst::ConstInt { ty, .. }
                | IrInst::BinOp { ty, .. }
                | IrInst::UnOp { ty, .. }
                | IrInst::LoadLocal { ty, .. }
                | IrInst::StoreLocal { ty, .. }
                | IrInst::LoadPtr { ty, .. }
                | IrInst::StorePtr { ty, .. }
                | IrInst::MakeSlice { ty, .. }
                | IrInst::SlicePtr { ty, .. }
                | IrInst::Phi { ty, .. } => erase(ty),
                IrInst::Cast { from_ty, to_ty, .. } => {
                    erase(from_ty);
                    erase(to_ty);
                }
                IrInst::QueuePush { elem_ty, .. } => erase(elem_ty),
                IrInst::CallIndirect { args, .. } => {
                    for (_, ty) in args {
                        erase(ty);
                    }
                }
                IrInst::StateTransition { field_vals, .. } => {
                    for (_, _, ty) in field_vals {
                        erase(ty);
                    }
                }
                _ => {}
            }
        }
    }
}
