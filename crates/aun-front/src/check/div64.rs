//! Built-in exact 64-by-32 division synthesis (`udiv_u64_u32` and `sdiv_i64_i32`, #522).
//!
//! Synthesizes private helper functions on demand when user code calls `udiv_u64_u32(hi, lo, d)`
//! or `sdiv_i64_i32(hi, lo, d)`. Uses 16-bit-digit Knuth Algorithm D built on native `u32 / u32`
//! hardware division (with a 1-divide fast path for `hi == 0` and a 2-divide fast path for
//! `d < 65536`), so every backend — including `pi32v2`, `arm`, `aarch64`, `wasm32`, and `aun-interp`
//! — shares the exact same bit-accurate implementation without needing a 32-iteration restoring loop.

use super::*;

struct Div64Builder {
    func: IrFunction,
    cur_bb: BlockId,
}

impl Div64Builder {
    fn new(id: u32, name: &str, params: &[(&str, IrType)], ret_ty: IrType) -> Self {
        let locals = params
            .iter()
            .enumerate()
            .map(|(i, (pname, ty))| LocalSlot {
                id: i as SlotId,
                name: (*pname).to_string(),
                ty: ty.clone(),
                mutable: true,
            })
            .collect();
        Self {
            func: IrFunction {
                id,
                name: name.to_string(),
                is_pub: false,
                inline_hint: InlineHint::Auto,
                is_hot: false,
                branch_hints: Default::default(),
                unroll_hints: Default::default(),
                param_count: params.len(),
                locals,
                ret_ty,
                is_test: false,
                expected_panic: None,
                is_reentrant: false,
                interrupt_source: None,
                isr_using: None,
                requires_banks: Vec::new(),
                requires_di: false,
                overlay_state: None,
                owner_state: None,
                mock_target: None,
                export_name: None,
                cycle_budget: None,
                loop_bounds: HashMap::new(),
                blocks: vec![BasicBlock::default()],
                next_val: 0,
            },
            cur_bb: 0,
        }
    }

    fn val(&mut self) -> ValueId {
        let id = self.func.next_val;
        self.func.next_val += 1;
        id
    }

    fn local(&mut self, name: &str, ty: IrType) -> SlotId {
        let id = self.func.locals.len() as SlotId;
        self.func.locals.push(LocalSlot {
            id,
            name: name.to_string(),
            ty,
            mutable: true,
        });
        id
    }

    fn bb(&mut self) -> BlockId {
        let id = self.func.blocks.len() as BlockId;
        self.func.blocks.push(BasicBlock {
            id,
            insts: Vec::new(),
            term: Terminator::Unreachable,
        });
        id
    }

    fn switch(&mut self, bb: BlockId) {
        self.cur_bb = bb;
    }

    fn emit(&mut self, inst: IrInst) {
        self.func.blocks[self.cur_bb as usize].insts.push(inst);
    }

    fn term(&mut self, term: Terminator) {
        self.func.blocks[self.cur_bb as usize].term = term;
    }

    fn cu32(&mut self, v: u32) -> ValueId {
        let dst = self.val();
        self.emit(IrInst::ConstInt {
            dst,
            ty: IrType::Int(IntType::U32),
            val: i64::from(v),
        });
        dst
    }

    fn ci32(&mut self, v: i32) -> ValueId {
        let dst = self.val();
        self.emit(IrInst::ConstInt {
            dst,
            ty: IrType::Int(IntType::I32),
            val: i64::from(v),
        });
        dst
    }

    fn load(&mut self, slot: SlotId, ty: IrType) -> ValueId {
        let dst = self.val();
        self.emit(IrInst::LoadLocal { dst, slot, ty });
        dst
    }

    fn store(&mut self, slot: SlotId, val: ValueId, ty: IrType) {
        self.emit(IrInst::StoreLocal { slot, val, ty });
    }

    fn bin(&mut self, op: IrBinOp, ty: IrType, lhs: ValueId, rhs: ValueId) -> ValueId {
        let dst = self.val();
        self.emit(IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            ty,
            lhs,
            rhs,
            site_id: 0,
        });
        dst
    }

    fn cast(&mut self, val: ValueId, from_ty: IrType, to_ty: IrType) -> ValueId {
        let dst = self.val();
        self.emit(IrInst::Cast {
            dst,
            val,
            from_ty,
            to_ty,
        });
        dst
    }

    fn finish(self) -> IrFunction {
        self.func
    }
}

impl Checker {
    /// Returns the synthesized private `__aun_udiv_u64_u32(hi: u32, lo: u32, d: u32) -> u32`
    /// helper function ID, creating it once on first use.
    pub(super) fn ensure_udiv_u64_u32_fn(&mut self) -> u32 {
        if let Some(fid) = self.udiv_u64_u32_fn {
            return fid;
        }
        let u32t = IrType::Int(IntType::U32);
        let fid = self.program.functions.len() as u32;
        let mut b = Div64Builder::new(
            fid,
            "__aun_udiv_u64_u32",
            &[
                ("hi", u32t.clone()),
                ("lo", u32t.clone()),
                ("d", u32t.clone()),
            ],
            u32t.clone(),
        );
        let s_hi: SlotId = 0;
        let s_lo: SlotId = 1;
        let s_d: SlotId = 2;
        let s_s = b.local("s", u32t.clone());
        let s_v = b.local("v", u32t.clone());
        let s_v1 = b.local("v1", u32t.clone());
        let s_v0 = b.local("v0", u32t.clone());
        let s_un32 = b.local("un32", u32t.clone());
        let s_un1 = b.local("un1", u32t.clone());
        let s_un0 = b.local("un0", u32t.clone());
        let s_q = b.local("q", u32t.clone());
        let s_rhat = b.local("rhat", u32t.clone());
        let s_q1 = b.local("q1", u32t.clone());

        // bb0: Fast path 1: if hi == 0 -> return lo / d
        let bb_fast_hi0 = b.bb();
        let bb_chk_small_d = b.bb();
        let hi0 = b.load(s_hi, u32t.clone());
        let z0 = b.cu32(0);
        let c_hi0 = b.bin(IrBinOp::Eq, u32t.clone(), hi0, z0);
        b.term(Terminator::Branch {
            cond: c_hi0,
            then_bb: bb_fast_hi0,
            else_bb: bb_chk_small_d,
        });

        b.switch(bb_fast_hi0);
        let lo_f = b.load(s_lo, u32t.clone());
        let d_f = b.load(s_d, u32t.clone());
        let q_f = b.bin(IrBinOp::Div, u32t.clone(), lo_f, d_f);
        b.term(Terminator::Return(Some(q_f)));

        // bb_chk_small_d: Fast path 2: if (d >> 16) == 0 -> 2 hardware divides
        let bb_small_d = b.bb();
        let bb_knuth = b.bb();
        b.switch(bb_chk_small_d);
        let d_s = b.load(s_d, u32t.clone());
        let c16 = b.cu32(16);
        let d_hi16 = b.bin(IrBinOp::Shr, u32t.clone(), d_s, c16);
        let z1 = b.cu32(0);
        let c_small_d = b.bin(IrBinOp::Eq, u32t.clone(), d_hi16, z1);
        b.term(Terminator::Branch {
            cond: c_small_d,
            then_bb: bb_small_d,
            else_bb: bb_knuth,
        });

        b.switch(bb_small_d);
        let hi_sd = b.load(s_hi, u32t.clone());
        let lo_sd = b.load(s_lo, u32t.clone());
        let d_sd = b.load(s_d, u32t.clone());
        let c16_a = b.cu32(16);
        let cffff = b.cu32(0xFFFF);
        let hi_sh = b.bin(IrBinOp::Shl, u32t.clone(), hi_sd, c16_a);
        let lo_hi = b.bin(IrBinOp::Shr, u32t.clone(), lo_sd, c16_a);
        let u1 = b.bin(IrBinOp::BitOr, u32t.clone(), hi_sh, lo_hi);
        let q1_sd = b.bin(IrBinOp::Div, u32t.clone(), u1, d_sd);
        let prod1 = b.bin(IrBinOp::Mul, u32t.clone(), q1_sd, d_sd);
        let rem1 = b.bin(IrBinOp::Sub, u32t.clone(), u1, prod1);
        let rem1_sh = b.bin(IrBinOp::Shl, u32t.clone(), rem1, c16_a);
        let lo_lo = b.bin(IrBinOp::BitAnd, u32t.clone(), lo_sd, cffff);
        let u0 = b.bin(IrBinOp::BitOr, u32t.clone(), rem1_sh, lo_lo);
        let q0_sd = b.bin(IrBinOp::Div, u32t.clone(), u0, d_sd);
        let q1_sh = b.bin(IrBinOp::Shl, u32t.clone(), q1_sd, c16_a);
        let q_sd = b.bin(IrBinOp::BitOr, u32t.clone(), q1_sh, q0_sd);
        b.term(Terminator::Return(Some(q_sd)));

        // bb_knuth: 4-step binary search for s = clz(d) in 0..=15, v = d << s
        b.switch(bb_knuth);
        let d_k = b.load(s_d, u32t.clone());
        let z_s = b.cu32(0);
        b.store(s_v, d_k, u32t.clone());
        b.store(s_s, z_s, u32t.clone());
        for (shift_test, step) in [(24u32, 8u32), (28, 4), (30, 2), (31, 1)] {
            let bb_do = b.bb();
            let bb_next = b.bb();
            let v_cur = b.load(s_v, u32t.clone());
            let sh = b.cu32(shift_test);
            let top = b.bin(IrBinOp::Shr, u32t.clone(), v_cur, sh);
            let z = b.cu32(0);
            let is_z = b.bin(IrBinOp::Eq, u32t.clone(), top, z);
            b.term(Terminator::Branch {
                cond: is_z,
                then_bb: bb_do,
                else_bb: bb_next,
            });
            b.switch(bb_do);
            let v_in = b.load(s_v, u32t.clone());
            let st_c = b.cu32(step);
            let v_sh = b.bin(IrBinOp::Shl, u32t.clone(), v_in, st_c);
            b.store(s_v, v_sh, u32t.clone());
            let s_in = b.load(s_s, u32t.clone());
            let s_next = b.bin(IrBinOp::Add, u32t.clone(), s_in, st_c);
            b.store(s_s, s_next, u32t.clone());
            b.term(Terminator::Goto(bb_next));
            b.switch(bb_next);
        }

        // Normalize (hi, lo) by s (guarded for s == 0 to avoid shift by 32).
        let bb_norm_sh = b.bb();
        let bb_norm_zero = b.bb();
        let bb_norm_done = b.bb();
        let s_val = b.load(s_s, u32t.clone());
        let z_n = b.cu32(0);
        let c_s_nz = b.bin(IrBinOp::Ne, u32t.clone(), s_val, z_n);
        b.term(Terminator::Branch {
            cond: c_s_nz,
            then_bb: bb_norm_sh,
            else_bb: bb_norm_zero,
        });

        b.switch(bb_norm_sh);
        let hi_n = b.load(s_hi, u32t.clone());
        let lo_n = b.load(s_lo, u32t.clone());
        let s_n = b.load(s_s, u32t.clone());
        let c32 = b.cu32(32);
        let rsh = b.bin(IrBinOp::Sub, u32t.clone(), c32, s_n);
        let hi_l = b.bin(IrBinOp::Shl, u32t.clone(), hi_n, s_n);
        let lo_r = b.bin(IrBinOp::Shr, u32t.clone(), lo_n, rsh);
        let un32_sh = b.bin(IrBinOp::BitOr, u32t.clone(), hi_l, lo_r);
        let un10_sh = b.bin(IrBinOp::Shl, u32t.clone(), lo_n, s_n);
        let c16_n = b.cu32(16);
        let cffff_n = b.cu32(0xFFFF);
        let un1_sh = b.bin(IrBinOp::Shr, u32t.clone(), un10_sh, c16_n);
        let un0_sh = b.bin(IrBinOp::BitAnd, u32t.clone(), un10_sh, cffff_n);
        b.store(s_un32, un32_sh, u32t.clone());
        b.store(s_un1, un1_sh, u32t.clone());
        b.store(s_un0, un0_sh, u32t.clone());
        b.term(Terminator::Goto(bb_norm_done));

        b.switch(bb_norm_zero);
        let hi_z = b.load(s_hi, u32t.clone());
        let lo_z = b.load(s_lo, u32t.clone());
        let c16_z = b.cu32(16);
        let cffff_z = b.cu32(0xFFFF);
        let un1_z = b.bin(IrBinOp::Shr, u32t.clone(), lo_z, c16_z);
        let un0_z = b.bin(IrBinOp::BitAnd, u32t.clone(), lo_z, cffff_z);
        b.store(s_un32, hi_z, u32t.clone());
        b.store(s_un1, un1_z, u32t.clone());
        b.store(s_un0, un0_z, u32t.clone());
        b.term(Terminator::Goto(bb_norm_done));

        b.switch(bb_norm_done);
        let v_f = b.load(s_v, u32t.clone());
        let c16_v = b.cu32(16);
        let cffff_v = b.cu32(0xFFFF);
        let v1_val = b.bin(IrBinOp::Shr, u32t.clone(), v_f, c16_v);
        let v0_val = b.bin(IrBinOp::BitAnd, u32t.clone(), v_f, cffff_v);
        b.store(s_v1, v1_val, u32t.clone());
        b.store(s_v0, v0_val, u32t.clone());

        // Helper closure to emit one Knuth D 16-bit digit step (for un1 then un0).
        let emit_digit = |b: &mut Div64Builder, num_slot: SlotId, low_digit_slot: SlotId| {
            let num = b.load(num_slot, u32t.clone());
            let v1 = b.load(s_v1, u32t.clone());
            let q_init = b.bin(IrBinOp::Div, u32t.clone(), num, v1);
            let qv1 = b.bin(IrBinOp::Mul, u32t.clone(), q_init, v1);
            let rhat_init = b.bin(IrBinOp::Sub, u32t.clone(), num, qv1);
            b.store(s_q, q_init, u32t.clone());
            b.store(s_rhat, rhat_init, u32t.clone());

            let bb_chk_q = b.bb();
            let bb_chk_r = b.bb();
            let bb_chk_prod = b.bb();
            let bb_dec = b.bb();
            let bb_done = b.bb();
            b.term(Terminator::Goto(bb_chk_q));

            b.switch(bb_chk_q);
            let q_c = b.load(s_q, u32t.clone());
            let base_c = b.cu32(0x1_0000);
            let q_ge_b = b.bin(IrBinOp::Ge, u32t.clone(), q_c, base_c);
            b.term(Terminator::Branch {
                cond: q_ge_b,
                then_bb: bb_dec,
                else_bb: bb_chk_r,
            });

            b.switch(bb_chk_r);
            let r_c = b.load(s_rhat, u32t.clone());
            let base_r = b.cu32(0x1_0000);
            let r_ge_b = b.bin(IrBinOp::Ge, u32t.clone(), r_c, base_r);
            b.term(Terminator::Branch {
                cond: r_ge_b,
                then_bb: bb_done,
                else_bb: bb_chk_prod,
            });

            b.switch(bb_chk_prod);
            let q_p = b.load(s_q, u32t.clone());
            let v0_p = b.load(s_v0, u32t.clone());
            let lhs_p = b.bin(IrBinOp::Mul, u32t.clone(), q_p, v0_p);
            let r_p = b.load(s_rhat, u32t.clone());
            let c16_p = b.cu32(16);
            let r_sh = b.bin(IrBinOp::Shl, u32t.clone(), r_p, c16_p);
            let un_d = b.load(low_digit_slot, u32t.clone());
            let rhs_p = b.bin(IrBinOp::BitOr, u32t.clone(), r_sh, un_d);
            let need_dec = b.bin(IrBinOp::Gt, u32t.clone(), lhs_p, rhs_p);
            b.term(Terminator::Branch {
                cond: need_dec,
                then_bb: bb_dec,
                else_bb: bb_done,
            });

            b.switch(bb_dec);
            let q_d = b.load(s_q, u32t.clone());
            let one = b.cu32(1);
            let q_sub = b.bin(IrBinOp::Sub, u32t.clone(), q_d, one);
            b.store(s_q, q_sub, u32t.clone());
            let r_d = b.load(s_rhat, u32t.clone());
            let v1_d = b.load(s_v1, u32t.clone());
            let r_add = b.bin(IrBinOp::Add, u32t.clone(), r_d, v1_d);
            b.store(s_rhat, r_add, u32t.clone());
            b.term(Terminator::Goto(bb_chk_q));

            b.switch(bb_done);
        };

        // Digit 1 (q1)
        emit_digit(&mut b, s_un32, s_un1);
        let q1_v = b.load(s_q, u32t.clone());
        b.store(s_q1, q1_v, u32t.clone());
        // un21 = ((un32 << 16) | un1) - q1 * v  (reuses s_un32)
        let un32_cur = b.load(s_un32, u32t.clone());
        let c16_m = b.cu32(16);
        let un32_sh = b.bin(IrBinOp::Shl, u32t.clone(), un32_cur, c16_m);
        let un1_cur = b.load(s_un1, u32t.clone());
        let un321 = b.bin(IrBinOp::BitOr, u32t.clone(), un32_sh, un1_cur);
        let v_cur = b.load(s_v, u32t.clone());
        let q1v = b.bin(IrBinOp::Mul, u32t.clone(), q1_v, v_cur);
        let un21 = b.bin(IrBinOp::Sub, u32t.clone(), un321, q1v);
        b.store(s_un32, un21, u32t.clone());

        // Digit 0 (q0)
        emit_digit(&mut b, s_un32, s_un0);
        let q1_fin = b.load(s_q1, u32t.clone());
        let q0_fin = b.load(s_q, u32t.clone());
        let c16_fin = b.cu32(16);
        let q1_hi = b.bin(IrBinOp::Shl, u32t.clone(), q1_fin, c16_fin);
        let q_fin = b.bin(IrBinOp::BitOr, u32t.clone(), q1_hi, q0_fin);
        b.term(Terminator::Return(Some(q_fin)));

        self.program.functions.push(b.finish());
        self.udiv_u64_u32_fn = Some(fid);
        fid
    }

    /// Returns the synthesized private `__aun_sdiv_i64_i32(hi: i32, lo: u32, d: i32) -> i32`
    /// helper function ID (truncating toward zero), creating it once on first use.
    pub(super) fn ensure_sdiv_i64_i32_fn(&mut self) -> u32 {
        if let Some(fid) = self.sdiv_i64_i32_fn {
            return fid;
        }
        let udiv_fid = self.ensure_udiv_u64_u32_fn();
        let u32t = IrType::Int(IntType::U32);
        let i32t = IrType::Int(IntType::I32);
        let fid = self.program.functions.len() as u32;
        let mut b = Div64Builder::new(
            fid,
            "__aun_sdiv_i64_i32",
            &[
                ("hi", i32t.clone()),
                ("lo", u32t.clone()),
                ("d", i32t.clone()),
            ],
            i32t.clone(),
        );
        let s_hi: SlotId = 0;
        let s_lo: SlotId = 1;
        let s_d: SlotId = 2;
        let s_uhi = b.local("uhi", u32t.clone());
        let s_ulo = b.local("ulo", u32t.clone());
        let s_ud = b.local("ud", u32t.clone());
        let s_sign = b.local("sign", i32t.clone());

        // sign = hi ^ d
        let hi0 = b.load(s_hi, i32t.clone());
        let d0 = b.load(s_d, i32t.clone());
        let sign_v = b.bin(IrBinOp::BitXor, i32t.clone(), hi0, d0);
        b.store(s_sign, sign_v, i32t.clone());
        let uhi0 = b.cast(hi0, i32t.clone(), u32t.clone());
        let lo0 = b.load(s_lo, u32t.clone());
        b.store(s_uhi, uhi0, u32t.clone());
        b.store(s_ulo, lo0, u32t.clone());

        // If hi < 0, negate 64-bit (uhi:ulo).
        let bb_neg_n = b.bb();
        let bb_chk_d = b.bb();
        let zi0 = b.ci32(0);
        let n_neg = b.bin(IrBinOp::Lt, i32t.clone(), hi0, zi0);
        b.term(Terminator::Branch {
            cond: n_neg,
            then_bb: bb_neg_n,
            else_bb: bb_chk_d,
        });

        b.switch(bb_neg_n);
        let uhi_n = b.load(s_uhi, u32t.clone());
        let ulo_n = b.load(s_ulo, u32t.clone());
        let zu0 = b.cu32(0);
        let neg_lo = b.bin(IrBinOp::Sub, u32t.clone(), zu0, ulo_n);
        let neg_hi0 = b.bin(IrBinOp::Sub, u32t.clone(), zu0, uhi_n);
        let bb_borrow = b.bb();
        let bb_no_borrow = b.bb();
        let lo_nz = b.bin(IrBinOp::Ne, u32t.clone(), ulo_n, zu0);
        b.store(s_ulo, neg_lo, u32t.clone());
        b.store(s_uhi, neg_hi0, u32t.clone());
        b.term(Terminator::Branch {
            cond: lo_nz,
            then_bb: bb_borrow,
            else_bb: bb_no_borrow,
        });
        b.switch(bb_borrow);
        let nh = b.load(s_uhi, u32t.clone());
        let one = b.cu32(1);
        let nh_b = b.bin(IrBinOp::Sub, u32t.clone(), nh, one);
        b.store(s_uhi, nh_b, u32t.clone());
        b.term(Terminator::Goto(bb_no_borrow));
        b.switch(bb_no_borrow);
        b.term(Terminator::Goto(bb_chk_d));

        // If d < 0, ud = 0 -% (d as u32), else d as u32.
        b.switch(bb_chk_d);
        let d1 = b.load(s_d, i32t.clone());
        let ud1 = b.cast(d1, i32t.clone(), u32t.clone());
        b.store(s_ud, ud1, u32t.clone());
        let bb_neg_d = b.bb();
        let bb_call = b.bb();
        let zi1 = b.ci32(0);
        let d_neg = b.bin(IrBinOp::Lt, i32t.clone(), d1, zi1);
        b.term(Terminator::Branch {
            cond: d_neg,
            then_bb: bb_neg_d,
            else_bb: bb_call,
        });

        b.switch(bb_neg_d);
        let ud_cur = b.load(s_ud, u32t.clone());
        let zu1 = b.cu32(0);
        let neg_ud = b.bin(IrBinOp::Sub, u32t.clone(), zu1, ud_cur);
        b.store(s_ud, neg_ud, u32t.clone());
        b.term(Terminator::Goto(bb_call));

        b.switch(bb_call);
        let arg_hi = b.load(s_uhi, u32t.clone());
        let arg_lo = b.load(s_ulo, u32t.clone());
        let arg_d = b.load(s_ud, u32t.clone());
        let q_u = b.val();
        b.emit(IrInst::Call {
            dst: Some(q_u),
            func: udiv_fid,
            args: vec![arg_hi, arg_lo, arg_d],
            site_id: None,
        });
        let q_i = b.cast(q_u, u32t.clone(), i32t.clone());
        let sign_chk = b.load(s_sign, i32t.clone());
        let zi2 = b.ci32(0);
        let res_neg = b.bin(IrBinOp::Lt, i32t.clone(), sign_chk, zi2);
        let bb_ret_neg = b.bb();
        let bb_ret_pos = b.bb();
        b.term(Terminator::Branch {
            cond: res_neg,
            then_bb: bb_ret_neg,
            else_bb: bb_ret_pos,
        });

        b.switch(bb_ret_neg);
        let zi3 = b.ci32(0);
        let neg_q = b.bin(IrBinOp::Sub, i32t.clone(), zi3, q_i);
        b.term(Terminator::Return(Some(neg_q)));

        b.switch(bb_ret_pos);
        b.term(Terminator::Return(Some(q_i)));

        self.program.functions.push(b.finish());
        self.sdiv_i64_i32_fn = Some(fid);
        fid
    }
}
