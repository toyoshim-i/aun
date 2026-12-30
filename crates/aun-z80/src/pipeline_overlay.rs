//! Per-blob Z80 overlay compilation and HSM depth-wave partitioning.
//!
//! Sibling states at the same HSM ancestor depth never share ancestor/descendant
//! symbol or address-span dependencies, so they can be compiled, peephole-optimized,
//! outlined, and assembled in parallel across worker threads while preserving
//! bit-for-bit deterministic output in canonical blob index order.

use std::collections::{BTreeSet, HashMap, HashSet};

fn collect_runtime_helpers(syms: &HashMap<String, u16>) -> BTreeSet<String> {
    syms.keys()
        .filter(|k| {
            k.starts_with("__aun_") && !k.starts_with("__aun_out_") && !k.starts_with("__aun_jt_")
        })
        .cloned()
        .collect()
}

fn synth_extra_flags(
    available_runtime_helpers: &BTreeSet<String>,
    resident_jp_thunks: &HashMap<String, String>,
    owned_smc_states: &[u8],
    reuse_dispatch: bool,
    size_mode: bool,
    external_outliners: &[outliner::ExternalOutliner],
) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    h ^= u64::from(reuse_dispatch) | (u64::from(size_mode) << 1);
    h = h.wrapping_mul(0x100000001b3);
    for &st in owned_smc_states {
        h ^= u64::from(st);
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= 0xfe;
    h = h.wrapping_mul(0x100000001b3);
    for name in available_runtime_helpers {
        for &b in name.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    if !resident_jp_thunks.is_empty() {
        let mut sorted: Vec<(&str, &str)> = resident_jp_thunks
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        sorted.sort_unstable();
        h ^= 0xfd;
        h = h.wrapping_mul(0x100000001b3);
        for (k, v) in sorted {
            for &b in k.as_bytes().iter().chain(b"=").chain(v.as_bytes()) {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
            h ^= 0xff;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    if !external_outliners.is_empty() {
        h ^= 0xfc;
        h = h.wrapping_mul(0x100000001b3);
        for ext in external_outliners {
            for &b in ext.sym.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
            h ^= 0xfb;
            h = h.wrapping_mul(0x100000001b3);
            for inst in &ext.seq {
                for b in format!("{inst:?}").bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x100000001b3);
                }
                h ^= 0xfa;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
    }
    h
}

use aun_ir::blob_synth::{BlobContentKey, BlobSynthCache, partition_hsm_depth_waves};
use aun_ir::{IrFunction, IrProgram};

use crate::{
    CompileOptions, ExternalAsm, analysis, asm, codegen, jumptable, lir, outliner, overlay,
    peephole, superopt, uchiguri,
};

/// Address-independent synthesized LIR for a single overlay blob, cached across
/// size probes (`probe_blob`) and final emission (`overlay_blob`), and optionally
/// persisted to the Level 2 disk cache (`<cache_dir>/blobs/`).
pub(crate) struct SynthesizedOverlayBlob {
    pub items: Vec<lir::LirItem>,
    pub external_text: String,
    pub blob_local_defs: HashSet<String>,
}

const BLOB_CODEC_MAGIC: &[u8; 8] = b"AUNBLOB1";

fn push_len_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn read_len_str<'a>(buf: &'a [u8], pos: &mut usize) -> Option<&'a str> {
    if buf.len().saturating_sub(*pos) < 4 {
        return None;
    }
    let len = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().ok()?) as usize;
    *pos += 4;
    if buf.len().saturating_sub(*pos) < len {
        return None;
    }
    let s = std::str::from_utf8(&buf[*pos..*pos + len]).ok()?;
    *pos += len;
    Some(s)
}

fn encode_synth_blob(blob: &SynthesizedOverlayBlob) -> Vec<u8> {
    let lir_text = lir::format_zilog_lir(&blob.items);
    let mut defs: Vec<&str> = blob.blob_local_defs.iter().map(String::as_str).collect();
    defs.sort_unstable();
    let mut out = Vec::with_capacity(16 + lir_text.len() + blob.external_text.len());
    out.extend_from_slice(BLOB_CODEC_MAGIC);
    push_len_str(&mut out, &lir_text);
    push_len_str(&mut out, &blob.external_text);
    out.extend_from_slice(&(defs.len() as u32).to_le_bytes());
    for d in defs {
        push_len_str(&mut out, d);
    }
    out
}

fn decode_synth_blob(bytes: &[u8]) -> Option<SynthesizedOverlayBlob> {
    if bytes.len() < BLOB_CODEC_MAGIC.len() || &bytes[..8] != BLOB_CODEC_MAGIC {
        return None;
    }
    let mut pos = 8;
    let lir_text = read_len_str(bytes, &mut pos)?;
    let external_text = read_len_str(bytes, &mut pos)?.to_string();
    if bytes.len().saturating_sub(pos) < 4 {
        return None;
    }
    let def_count = u32::from_le_bytes(bytes[pos..pos + 4].try_into().ok()?) as usize;
    pos += 4;
    let mut blob_local_defs = HashSet::with_capacity(def_count);
    for _ in 0..def_count {
        blob_local_defs.insert(read_len_str(bytes, &mut pos)?.to_string());
    }
    if pos != bytes.len() {
        return None;
    }
    let items = lir::parse_zilog_to_lir(lir_text);
    Some(SynthesizedOverlayBlob {
        items,
        external_text,
        blob_local_defs,
    })
}

fn hash_fn_analysis(h: &mut aun_ir::disk_cache::Sha256, fa: &analysis::FnAnalysis) {
    use std::collections::BTreeMap;
    h.update_str(&format!(
        "{}{}{}{}{}{:?}{:?}{:?}{:?}{:?}{:?}{:?}{}{}{}{}{:?}{:?}{:?}{:?}{:?}{:?}{:?}{:?}{}",
        fa.is_leaf,
        fa.is_loop_hot,
        fa.has_inline_asm,
        fa.uses_reg_param1,
        fa.uses_reg_param2,
        fa.extra_reg_params,
        fa.ix_param_slot,
        fa.ix_local_slot,
        fa.ix_extra_local_slots,
        fa.ix_static_elem,
        fa.ix_inner_region,
        fa.ix_loop_lockstep,
        fa.ix_in_reg,
        fa.has_ix_static_fast_entry,
        fa.ix_static_only_fast,
        fa.save_ix,
        fa.iy_param_slot,
        fa.iy_local_slot,
        fa.iy_stepped_slot,
        fa.iy_extra_stepped_slots,
        fa.iy_fn_ptr,
        fa.escaped_locals,
        fa.fused_cmp_dsts,
        fa.byte_copy_loops,
        fa.is_abs_i16_leaf,
    ));
    let m1: BTreeMap<_, _> = fa.ix_param_alias_slots.iter().collect();
    let m2: BTreeMap<_, _> = fa.ix_local_alias_slots.iter().collect();
    let m3: BTreeMap<_, _> = fa.ix_local_entry_addrs.iter().collect();
    let s1: BTreeSet<_> = fa.ix_static_fast_calls.iter().collect();
    let m4: BTreeMap<_, _> = fa.iy_bb_ptrs.iter().collect();
    let m5: BTreeMap<_, _> = fa.iy_param_alias_slots.iter().collect();
    let m6: BTreeMap<_, _> = fa.reg_alloc.slot_regs.iter().collect();
    let m7: BTreeMap<_, _> = fa.reg_alloc.call_live_masks.iter().collect();
    let m8: BTreeMap<_, _> = fa.val_sizes.iter().collect();
    let m9: BTreeMap<_, _> = fa.direct_reg_dsts.iter().collect();
    let m10: BTreeMap<_, _> = fa.remat_global_slots.iter().collect();
    let m11: BTreeMap<_, _> = fa.remat_global_vals.iter().collect();
    let s2: BTreeSet<_> = fa.remat_dead_loads.iter().collect();
    let m12: BTreeMap<_, _> = fa.entry_direct_params.iter().collect();
    h.update_str(&format!(
        "{m1:?}{m2:?}{m3:?}{s1:?}{m4:?}{m5:?}{m6:?}{m7:?}{m8:?}{m9:?}{m10:?}{m11:?}{s2:?}{m12:?}"
    ));
}

fn hash_fn_write_summary(h: &mut aun_ir::disk_cache::Sha256, w: &analysis::FnWriteSummary) {
    let syms: BTreeSet<&str> = w.written_syms.iter().map(String::as_str).collect();
    h.update_str(&format!(
        "{}{:?}{syms:?}{:?}{}{}",
        w.may_write_any, w.fixed_ranges, w.param_writes, w.clobbers_ix, w.clobbers_iy
    ));
}

fn hash_fn_ix_base_info(h: &mut aun_ir::disk_cache::Sha256, ix: &analysis::FnIxBaseInfo) {
    let tsyms: BTreeSet<&str> = ix.target_syms.iter().map(String::as_str).collect();
    let shifted: BTreeSet<&str> = ix.shifted_ix_callees.iter().map(String::as_str).collect();
    h.update_str(&format!(
        "{:?}{tsyms:?}{}{shifted:?}",
        ix.target_ranges, ix.known_targets
    ));
}

#[allow(clippy::too_many_arguments)]
fn compute_blob_disk_key(
    env: &OverlayCompileEnv<'_>,
    blob: &overlay::LoadOpSpec,
    content_key: &BlobContentKey,
    available_runtime_helpers: &BTreeSet<String>,
    owned_smc_states: &[u8],
    reuse_dispatch: bool,
    size_mode: bool,
    external_outliners: &[outliner::ExternalOutliner],
    effective_fn_alias: &(dyn Fn(&IrFunction) -> Option<String> + Sync),
) -> Option<String> {
    if !env.synth_cache.has_disk_dir() {
        return None;
    }
    use aun_ir::disk_cache::Sha256;
    use std::collections::BTreeMap;

    let mut h = Sha256::new();
    h.update_str("z80-blob-stage1-v3");
    h.update_str(aun_ir::disk_cache::compiler_fingerprint());

    // 1. BlobContentKey & Stage 1 flags
    h.update(&[content_key.blob_id]);
    h.update_u32(content_key.machine_id);
    h.update(&[content_key.state_id]);
    h.update_str(&content_key.space_name);
    h.update_bool(content_key.is_primary);
    h.update_u64(content_key.extra_flags);
    h.update_u64(external_outliners.len() as u64);
    for ext in external_outliners {
        h.update_str(&ext.sym);
        h.update_str(&format!("{:?}", ext.seq));
    }
    // #814: Explicitly hash owned ROM globals and external ASM indices so multi-space
    // spilling a `const` global out of a primary blob always invalidates the disk key.
    let mut rom_gids = blob.rom_global_ids.clone();
    rom_gids.sort_unstable();
    h.update_u64(rom_gids.len() as u64);
    for gid in rom_gids {
        h.update_u32(gid as u32);
    }
    let mut ext_asms = blob.ext_asm_indices.clone();
    ext_asms.sort_unstable();
    h.update_u64(ext_asms.len() as u64);
    for idx in ext_asms {
        h.update_u32(idx as u32);
    }
    h.update_bool(reuse_dispatch);
    h.update_bool(size_mode);
    h.update_u64(owned_smc_states.len() as u64);
    h.update(owned_smc_states);
    h.update_u64(available_runtime_helpers.len() as u64);
    for helper in available_runtime_helpers {
        h.update_str(helper);
    }

    // 2. CompileOptions affecting Stage 1 LIR
    let o = env.opts;
    h.update_bool(o.release);
    h.update_bool(o.check_bounds);
    h.update_bool(o.check_transitions);
    h.update_bool(o.check_overflow);
    h.update_bool(o.check_bank);
    h.update_bool(o.check_asserts);
    h.update_bool(o.check_range);
    h.update_u16(o.code_origin);
    h.update_u16(o.ram_base);
    h.update_bool(o.auto_ram_base);
    h.update_bool(o.max_pack_effort);
    h.update_u16(o.overlay_load_align);
    h.update_bool(o.relocatable_ram);
    h.update_bool(o.no_shadow_regs);
    h.update_str(o.symbol_prefix.as_deref().unwrap_or(""));

    // 3. Target, type definitions, externs, fn_ptr_sigs, opt_goal
    h.update_str(&format!("{:?}", env.program.target));
    h.update_str(&format!("{:?}", env.program.structs));
    h.update_str(&format!("{:?}", env.program.enums));
    h.update_str(&format!("{:?}", env.program.fn_ptr_sigs));
    h.update_str(&format!("{:?}", env.program.opt_goal));
    h.update_u64(env.program.externs.len() as u64);
    for ef in &env.program.externs {
        h.update_str(&ef.name);
        h.update_str(&format!(
            "{:?}{:?}{:?}{}{:?}{:?}{}{:?}",
            ef.params,
            ef.ret,
            ef.clobbers,
            ef.requires_di,
            ef.requires_banks,
            ef.fixed_addr,
            ef.no_callback,
            ef.owner_state
        ));
    }

    // 4. Machines metadata (deterministic: sort state methods by name)
    h.update_u64(env.program.machines.len() as u64);
    for m in &env.program.machines {
        h.update_u32(m.id);
        h.update_str(&m.name);
        h.update_bool(m.smc);
        h.update(&[m.initial_state]);
        h.update_u64(m.states.len() as u64);
        for st in &m.states {
            h.update(&[st.id]);
            h.update_str(&st.name);
            h.update_str(&format!(
                "{:?}{:?}{:?}{:?}{}",
                st.parent, st.on_enter, st.on_exit, st.fields, st.swap_boundary
            ));
            let sorted_methods: BTreeMap<&str, u32> =
                st.methods.iter().map(|(k, &v)| (k.as_str(), v)).collect();
            for (mname, fid) in sorted_methods {
                h.update_str(mname);
                h.update_u32(fid);
            }
        }
    }
    let mut smc_dropped: Vec<(u32, &str)> = env
        .analysis
        .smc_self_dropped
        .iter()
        .map(|(m, s)| (*m, s.as_str()))
        .collect();
    smc_dropped.sort_unstable();
    for (m, s) in smc_dropped {
        h.update_u32(m);
        h.update_str(s);
    }

    // 5. Collect functions referenced by this blob (own functions + direct callees + machine methods)
    let mut referenced_fns: BTreeSet<usize> = BTreeSet::new();
    for &fid in &blob.fn_ids {
        referenced_fns.insert(fid);
        if let Some(f) = env.program.functions.get(fid) {
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        aun_ir::IrInst::Call { func, .. } => {
                            referenced_fns.insert(*func as usize);
                        }
                        aun_ir::IrInst::AddrFn {
                            target: aun_ir::IrFnTarget::Fn(cid),
                            ..
                        } => {
                            referenced_fns.insert(*cid as usize);
                        }
                        aun_ir::IrInst::StateDispatch { machine_id, .. }
                        | aun_ir::IrInst::StateTransition { machine_id, .. } => {
                            if let Some(m) = env.program.machines.get(*machine_id as usize) {
                                for st in &m.states {
                                    referenced_fns
                                        .extend(st.methods.values().map(|&id| id as usize));
                                    if let Some(id) = st.on_enter {
                                        referenced_fns.insert(id as usize);
                                    }
                                    if let Some(id) = st.on_exit {
                                        referenced_fns.insert(id as usize);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    if let Some(m) = env.program.machines.get(blob.machine_id as usize) {
        for &st_id in owned_smc_states {
            if let Some(st) = m.states.get(st_id as usize) {
                referenced_fns.extend(st.methods.values().map(|&id| id as usize));
                if let Some(id) = st.on_exit {
                    referenced_fns.insert(id as usize);
                }
            }
        }
    }

    // 6. Full IR + RAM layout + aliases for functions owned by this blob
    // (Hash loop_bounds and branch_hints via BTreeMap for cross-process determinism.)
    h.update_u64(blob.fn_ids.len() as u64);
    for &fid in &blob.fn_ids {
        let f = &env.program.functions[fid];
        h.update_u32(f.id);
        h.update_str(&f.name);
        h.update_str(&format!(
            "{}{:?}{}{}{:?}{:?}{}{:?}{}{:?}{:?}{:?}{}{:?}{:?}{:?}{:?}{:?}{}",
            f.is_pub,
            f.inline_hint,
            f.is_hot,
            f.param_count,
            f.locals,
            f.ret_ty,
            f.is_test,
            f.expected_panic,
            f.is_reentrant,
            f.interrupt_source,
            f.isr_using,
            f.requires_banks,
            f.requires_di,
            f.overlay_state,
            f.owner_state,
            f.mock_target,
            f.export_name,
            f.cycle_budget,
            f.next_val
        ));
        let sorted_loops: BTreeMap<u32, u32> =
            f.loop_bounds.iter().map(|(&k, &v)| (k, v)).collect();
        h.update_str(&format!("{sorted_loops:?}"));
        let sorted_hints: BTreeMap<u32, aun_ir::BranchHint> =
            f.branch_hints.iter().map(|(&k, &v)| (k, v)).collect();
        h.update_str(&format!("{sorted_hints:?}"));
        let sorted_unroll: BTreeMap<u32, u8> =
            f.unroll_hints.iter().map(|(&k, &v)| (k, v)).collect();
        h.update_str(&format!("{sorted_unroll:?}"));
        h.update_str(&format!("{:?}", f.blocks));
        h.update_str(&format!("{:?}", env.program.fn_opt_goal(f.id)));
        h.update_str(&format!("{:?}", f.allow_regs));
        h.update_bool(env.opts.no_shadow_regs);
        h.update_bool(f.is_fixed_abi);
        h.update_str(&format!("{:?}", f.fixed_abi_stack_params));
        h.update_str(effective_fn_alias(f).as_deref().unwrap_or(""));
        h.update_str(&format!("{:?}", env.layout.fn_scratch_bases.get(&f.id)));
        h.update_str(&format!("{:?}", env.layout.fn_sb_scratch_ranges.get(&f.id)));
        h.update_str(&format!(
            "{:?}",
            env.layout.fn_outer_ix_spill_addrs.get(&f.id)
        ));
        h.update_str(&format!("{:?}", env.layout.fn_val_offsets.get(&f.id)));
        for (slot_id, loc) in f.locals.iter().enumerate() {
            let key = (f.id, slot_id as u32);
            if let Some(&addr) = env.layout.slot_addrs.get(&key) {
                h.update_u32(slot_id as u32);
                h.update_u16(addr);
            }
            if let Some(sp) = loc.space.as_deref() {
                h.update_str(sp);
            }
            if let Some((lo, hi)) = loc.range {
                h.update_u64(lo as u64);
                h.update_u64(hi as u64);
            }
        }
    }

    // 7. Signatures, WPO-ABI, clobbers, and peephole summaries for referenced functions
    h.update_u64(referenced_fns.len() as u64);
    for &fid in &referenced_fns {
        if let Some(f) = env.program.functions.get(fid) {
            let sym = analysis::z80_sym(&f.name);
            h.update_u32(f.id);
            h.update_str(&f.name);
            h.update_str(&format!(
                "{}{:?}{:?}{:?}",
                f.param_count,
                &f.locals[..f.param_count.min(f.locals.len())],
                f.ret_ty,
                f.export_name
            ));
            if let Some(fa) = env.analysis.fns.get(fid) {
                hash_fn_analysis(&mut h, fa);
            }
            if let Some(clob) = env.analysis.fn_clobbers.get(fid) {
                h.update_str(&format!("{clob:?}"));
            }
            if let Some(ranges) = env.fn_private_ranges.get(&sym) {
                h.update_str(&format!("{ranges:?}"));
            }
            if let Some(sb) = env.fn_sb_ranges.get(&sym) {
                h.update_u16(sb.0);
                h.update_u16(sb.1);
            }
            h.update_bool(env.no_bc_fns.contains(&sym));
            h.update_bool(env.forbidden_calls.contains(&sym));
            if let Some(w) = env.remat_info.fn_writes.get(&sym) {
                hash_fn_write_summary(&mut h, w);
            }
            if let Some(ix) = env.remat_info.fn_ix_bases.get(&sym) {
                hash_fn_ix_base_info(&mut h, ix);
            }
            h.update_bool(env.remat_info.rom_ix_fns.contains(&sym));
        }
    }

    // 8. Relevant globals (resident + this state's ancestor chain + blob's ROM globals)
    let ancestor_states: BTreeSet<u8> = env
        .program
        .machines
        .get(blob.machine_id as usize)
        .map(|m| {
            let mut s: BTreeSet<u8> = m.ancestors(blob.state_id).into_iter().collect();
            s.insert(blob.state_id);
            s
        })
        .unwrap_or_default();
    let blob_rom_set: BTreeSet<usize> = blob.rom_global_ids.iter().copied().collect();
    h.update_u16(env.layout.ram_base);
    if let Some(&(b_base, b_end)) = env
        .layout
        .boundary_ram_regions
        .get(&(blob.machine_id, blob.state_id))
    {
        h.update_u16(b_base);
        h.update_u16(b_end);
    }
    h.update_str(&format!("{:?}", env.layout.machine_stage_addr));
    for (gid, g) in env.program.globals.iter().enumerate() {
        let relevant = match g.owner_state {
            None => true,
            Some((mid, st)) => mid != blob.machine_id || ancestor_states.contains(&st),
        } || blob_rom_set.contains(&gid);
        if !relevant {
            continue;
        }
        h.update_u32(gid as u32);
        h.update_bool(blob_rom_set.contains(&gid));
        h.update_str(&g.name);
        h.update_str(&format!(
            "{:?}{}{}{}{:?}{}{}{:?}{:?}{}",
            g.ty,
            g.mutable,
            g.in_rom,
            g.volatile,
            g.fixed_addr,
            g.align,
            g.soa,
            g.space,
            g.owner_state,
            g.zero_on_enter
        ));
        if let Some(&addr) = env.layout.global_addrs.get(&(gid as u32)) {
            h.update_u16(addr);
        }
        if blob_rom_set.contains(&gid) || g.in_rom {
            h.update_len_prefixed(&g.init);
        }
    }

    // 9. Volatile/ROM remat sets
    h.update_str(&format!("{:?}", env.remat_info.volatile_or_irq_ranges));
    h.update_str(&format!("{:?}", env.remat_info.static_global_ranges));
    let mut rom_syms: Vec<&str> = env
        .remat_info
        .rom_const_syms
        .iter()
        .map(String::as_str)
        .collect();
    rom_syms.sort_unstable();
    for s in rom_syms {
        h.update_str(s);
    }
    let mut vol_syms: Vec<&str> = env
        .remat_info
        .volatile_or_irq_syms
        .iter()
        .map(String::as_str)
        .collect();
    vol_syms.sort_unstable();
    for s in vol_syms {
        h.update_str(s);
    }

    // 10. Naked bodies & external asms owned by this blob
    if content_key.is_primary {
        let mut naked_ids: Vec<u32> = env.program.naked_bodies.keys().copied().collect();
        naked_ids.sort_unstable();
        for eid in naked_ids {
            let ef = &env.program.externs[eid as usize];
            if ef.owner_state == Some((blob.machine_id, blob.state_id)) {
                let body = &env.program.naked_bodies[&eid];
                h.update_u32(eid);
                h.update_str(&format!("{body:?}"));
            }
        }
    }
    for &idx in &blob.ext_asm_indices {
        let ext = &env.external_asms[idx];
        h.update_str(&ext.name);
        h.update_str(&ext.source);
        h.update_bool(ext.is_startup);
    }

    Some(h.finalize_hex())
}

/// Read-only compilation environment shared across parallel overlay blob workers.
pub(crate) struct OverlayCompileEnv<'a> {
    pub program: &'a IrProgram,
    pub analysis: &'a analysis::ProgramAnalysis,
    pub layout: &'a uchiguri::RamLayout,
    pub opts: &'a CompileOptions,
    pub fn_private_ranges: &'a HashMap<String, Vec<(u16, u16)>>,
    pub fn_sb_ranges: &'a HashMap<String, (u16, u16)>,
    pub no_bc_fns: &'a HashSet<String>,
    pub forbidden_calls: &'a HashSet<String>,
    pub external_asms: &'a [ExternalAsm],
    pub implicit_global_externs: &'a HashSet<String>,
    pub remat_info: &'a analysis::RematProgramInfo,
    pub synth_cache: &'a BlobSynthCache<SynthesizedOverlayBlob>,
    pub stage1_cache: &'a peephole::Stage1FnCache,
}

/// Output of compiling and assembling a single overlay blob.
pub(crate) struct CompiledOverlayBlob {
    pub input: asm::AssemblyInput,
    pub asm_listing: String,
    pub assembled: asm::AsmOutput,
}

/// #840: Adds descendant boundary blobs' state methods (`owner_state.is_some()`) into an
/// ancestor `#[swap_boundary]` blob's `visible_syms` so narrowed `match` dispatch resolves
/// across the 2-pass fixpoint loop (0xBEEF placeholder on iter 0, concrete on iter >= 1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn inject_descendant_narrowed_state_syms(
    program: &IrProgram,
    plan: &overlay::OverlayPlan,
    bi: usize,
    local_syms: &HashMap<usize, HashMap<String, u16>>,
    wave_blob_syms: &[HashMap<String, u16>],
    wave_prev_syms: &[HashMap<String, u16>],
    has_ix_entry_label: impl Fn(usize) -> bool,
    effective_fn_alias: &(dyn Fn(&IrFunction) -> Option<String> + Sync),
    visible_syms: &mut HashMap<String, u16>,
    inherited_names: &mut HashSet<String>,
) {
    let blob = &plan.blobs[bi];
    let mdef = &program.machines[blob.machine_id as usize];
    for (dbi, dblob) in plan.blobs.iter().enumerate() {
        if dbi == bi
            || dblob.machine_id != blob.machine_id
            || dblob.state_id == blob.state_id
            || !mdef.ancestors(dblob.state_id).contains(&blob.state_id)
        {
            continue;
        }
        let src_map = if let Some(m) = local_syms.get(&dbi) {
            m
        } else if !wave_blob_syms[dbi].is_empty() {
            &wave_blob_syms[dbi]
        } else {
            &wave_prev_syms[dbi]
        };
        for &fid in &dblob.fn_ids {
            let f = &program.functions[fid];
            if f.owner_state.is_none() {
                continue;
            }
            let sym = analysis::z80_sym(&f.name);
            let addr = src_map.get(&sym).copied().unwrap_or(0xBEEF);
            visible_syms.entry(sym.clone()).or_insert(addr);
            inherited_names.insert(sym.clone());
            if has_ix_entry_label(fid) {
                let ix_sym = format!("{sym}__ix");
                let ix_addr = src_map.get(&ix_sym).copied().unwrap_or(0xBEEF);
                visible_syms.entry(ix_sym.clone()).or_insert(ix_addr);
                inherited_names.insert(ix_sym);
            }
            if let Some(alias) = effective_fn_alias(f) {
                let a_addr = src_map.get(&alias).copied().unwrap_or(0xBEEF);
                visible_syms.entry(alias.clone()).or_insert(a_addr);
                inherited_names.insert(alias);
            }
        }
    }
}

/// Filters Resident's `__aun_out_*` outliner catalog to symbols present in `res_syms` and
/// deduplicates by instruction sequence, matching [`collect_external_outliners_for_blob`] so
/// `prewarm_overlay_blobs`, `probe_blob`, and root primary `overlay_blob` compilations share
/// identical `BlobSynthCache` keys.
pub(crate) fn canonicalize_res_outliners(
    res_outliners: &[outliner::ExternalOutliner],
    res_syms: &HashMap<String, u16>,
) -> Vec<outliner::ExternalOutliner> {
    let mut out = Vec::with_capacity(res_outliners.len());
    let mut seen_seqs: HashSet<&[lir::LirInst]> = HashSet::with_capacity(res_outliners.len());
    for ext in res_outliners {
        if res_syms.contains_key(&ext.sym) && seen_seqs.insert(ext.seq.as_slice()) {
            out.push(ext.clone());
        }
    }
    out
}

/// #853: Collects reusable `__aun_out_*` outliner helpers from Resident, ancestor boundary
/// blobs, and already-compiled co-resident primary/earlier blobs of the same state, injecting
/// their concrete addresses into `visible_syms` and `inherited_names`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_external_outliners_for_blob(
    program: &IrProgram,
    plan: &overlay::OverlayPlan,
    bi: usize,
    res_outliners: &[outliner::ExternalOutliner],
    res_syms: &HashMap<String, u16>,
    local_outliners: &HashMap<usize, Vec<outliner::ExternalOutliner>>,
    local_outliner_addrs: &HashMap<usize, HashMap<String, u16>>,
    wave_blob_outliners: &[Vec<outliner::ExternalOutliner>],
    wave_blob_outliner_addrs: &[HashMap<String, u16>],
    visible_syms: &mut HashMap<String, u16>,
    inherited_names: &mut HashSet<String>,
) -> Vec<outliner::ExternalOutliner> {
    let blob = &plan.blobs[bi];
    let mdef = &program.machines[blob.machine_id as usize];
    let mut catalog: Vec<outliner::ExternalOutliner> = Vec::new();
    let mut seen_seqs: HashSet<Vec<lir::LirInst>> = HashSet::new();
    for ext in res_outliners {
        if let Some(&addr) = res_syms.get(&ext.sym)
            && seen_seqs.insert(ext.seq.clone())
        {
            visible_syms.insert(ext.sym.clone(), addr);
            inherited_names.insert(ext.sym.clone());
            catalog.push(ext.clone());
        }
    }
    for aid in mdef.ancestors(blob.state_id) {
        for &abi in plan.blobs_for_state(blob.machine_id, aid) {
            if abi == bi {
                continue;
            }
            let (src_cat, src_addrs) = if let (Some(c), Some(a)) =
                (local_outliners.get(&abi), local_outliner_addrs.get(&abi))
            {
                (c.as_slice(), a)
            } else {
                (
                    wave_blob_outliners[abi].as_slice(),
                    &wave_blob_outliner_addrs[abi],
                )
            };
            for ext in src_cat {
                if let Some(&addr) = src_addrs.get(&ext.sym)
                    && seen_seqs.insert(ext.seq.clone())
                {
                    visible_syms.insert(ext.sym.clone(), addr);
                    inherited_names.insert(ext.sym.clone());
                    catalog.push(ext.clone());
                }
            }
        }
    }
    catalog
}

/// #853: Extracts concrete addresses of a blob's own `__aun_out_ovl{id}_*` helpers from its
/// assembled symbol table.
pub(crate) fn extract_own_outliner_addrs(
    assembled_syms: &HashMap<String, u16>,
    out_prefix: &str,
) -> HashMap<String, u16> {
    assembled_syms
        .iter()
        .filter(|(k, _)| k.starts_with(out_prefix))
        .map(|(k, &v)| (k.clone(), v))
        .collect()
}

/// #844: Builds `probe_blob`'s visible symbol table with `0xBEEF` placeholders for ancestor,
/// co-resident sibling, and descendant narrowed-match state symbols.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_probe_visible_syms(
    program: &IrProgram,
    plan: &overlay::OverlayPlan,
    bi: usize,
    res_syms: &HashMap<String, u16>,
    res_outliners: &[outliner::ExternalOutliner],
    is_internal_lir_sym: impl Fn(&str) -> bool,
    has_ix_entry_label: impl Fn(usize) -> bool,
    effective_fn_alias: &(dyn Fn(&IrFunction) -> Option<String> + Sync),
    collect_ext_asm_syms: impl Fn(usize) -> Vec<String>,
) -> HashMap<String, u16> {
    let blob = &plan.blobs[bi];
    let mdef = &program.machines[blob.machine_id as usize];
    let mut vis: HashMap<String, u16> = res_syms
        .iter()
        .filter(|(k, _)| !is_internal_lir_sym(k))
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    for ext in res_outliners {
        if let Some(&addr) = res_syms.get(&ext.sym) {
            vis.insert(ext.sym.clone(), addr);
        }
    }
    for aid in mdef.ancestors(blob.state_id) {
        for &sbi in plan.blobs_for_state(blob.machine_id, aid) {
            if sbi == bi {
                continue;
            }
            for &fid in &plan.blobs[sbi].fn_ids {
                let f = &program.functions[fid];
                vis.entry(analysis::z80_sym(&f.name)).or_insert(0xBEEF);
                if has_ix_entry_label(fid) {
                    vis.entry(format!("{}__ix", analysis::z80_sym(&f.name)))
                        .or_insert(0xBEEF);
                }
                if let Some(alias) = effective_fn_alias(f) {
                    vis.entry(alias).or_insert(0xBEEF);
                }
            }
            for &gid in &plan.blobs[sbi].rom_global_ids {
                vis.entry(program.globals[gid].name.clone())
                    .or_insert(0xBEEF);
            }
            for &ext_idx in &plan.blobs[sbi].ext_asm_indices {
                for sym in collect_ext_asm_syms(ext_idx) {
                    vis.entry(sym).or_insert(0xBEEF);
                }
            }
            if plan.is_primary_blob(sbi) {
                for (&eid, body) in &program.naked_bodies {
                    let ef = &program.externs[eid as usize];
                    if ef.owner_state == Some((blob.machine_id, aid)) {
                        let sym = body
                            .export_name
                            .clone()
                            .unwrap_or_else(|| analysis::z80_sym(&ef.name));
                        vis.entry(sym).or_insert(0xBEEF);
                    }
                }
            }
        }
    }
    let empty_local = HashMap::new();
    let empty_wave: Vec<HashMap<String, u16>> = vec![HashMap::new(); plan.blobs.len()];
    let mut dummy_inherited = HashSet::new();
    inject_descendant_narrowed_state_syms(
        program,
        plan,
        bi,
        &empty_local,
        &empty_wave,
        &empty_wave,
        has_ix_entry_label,
        effective_fn_alias,
        &mut vis,
        &mut dummy_inherited,
    );
    vis
}

/// #841: Returns all SMC state-method / on_exit symbols referenced by any machine state's SMC
/// table that is NOT emitted inside `stream` (e.g., child `#[swap_boundary]` overlay tables
/// referencing a parent state's inherited forwarding method in Resident or an ancestor overlay).
pub(crate) fn external_smc_table_syms(
    program: &IrProgram,
    stream: &lir::LirEmission,
) -> HashSet<String> {
    let mut protected = HashSet::new();
    let local_labels: HashSet<&str> = stream
        .lines()
        .iter()
        .filter_map(|l| match &l.item {
            lir::LirItem::Label(lbl) => Some(lbl.as_str()),
            _ => None,
        })
        .collect();
    for mdef in &program.machines {
        if !mdef.smc {
            continue;
        }
        let has_boundaries = mdef
            .states
            .iter()
            .any(|s| s.swap_boundary || s.overlay_slot.is_some());
        if !has_boundaries {
            continue;
        }
        for st in &mdef.states {
            let in_boundary = mdef.ancestors(st.id).into_iter().any(|aid| {
                mdef.states
                    .get(aid as usize)
                    .is_some_and(|a| a.swap_boundary || a.overlay_slot.is_some())
            });
            if !in_boundary {
                continue;
            }
            let tbl_lbl = format!("{}_smc_tbl_s{}", mdef.name, st.id);
            if local_labels.contains(tbl_lbl.as_str()) {
                continue;
            }
            // #845: Walk ancestors of `st` so methods/on_exit inherited from a parent state
            // (and emitted into `st`'s external SMC table) are also protected.
            for aid in mdef.ancestors(st.id) {
                if let Some(ast) = mdef.states.get(aid as usize) {
                    for &fid in ast.methods.values().chain(ast.on_exit.iter()) {
                        if let Some(f) = program.functions.get(fid as usize) {
                            protected.insert(analysis::z80_sym(&f.name));
                        }
                    }
                }
                for ((mid, _), st_map) in &program.naked_state_methods {
                    if *mid == mdef.id
                        && let Some(&eid) = st_map.get(&aid)
                        && let Some(ef) = program.externs.get(eid as usize)
                    {
                        protected.insert(analysis::z80_sym(&ef.name));
                    }
                }
            }
        }
    }
    protected
}

pub(crate) fn overlay_protected_smc_syms(
    program: &IrProgram,
    machine_id: u32,
    state_id: u8,
    stream: &lir::LirEmission,
) -> HashSet<String> {
    let mut protected = external_smc_table_syms(program, stream);
    let local_labels: HashSet<&str> = stream
        .lines()
        .iter()
        .filter_map(|l| match &l.item {
            lir::LirItem::Label(lbl) => Some(lbl.as_str()),
            _ => None,
        })
        .collect();
    // #844: Preserve any state method defined in this blob that is directly called (e.g. via
    // narrowed `match`) from a function living outside this blob (Resident or ancestor boundary).
    for caller in &program.functions {
        if caller.blocks.is_empty() {
            continue;
        }
        let caller_sym = analysis::z80_sym(&caller.name);
        if local_labels.contains(caller_sym.as_str()) {
            continue;
        }
        for bb in &caller.blocks {
            for inst in &bb.insts {
                if let aun_ir::IrInst::Call { func: cid, .. } = inst
                    && let Some(callee) = program.functions.get(*cid as usize)
                    && callee.owner_state.is_some()
                {
                    let sym = analysis::z80_sym(&callee.name);
                    if local_labels.contains(sym.as_str()) {
                        protected.insert(sym);
                    }
                }
            }
        }
    }
    let Some(mdef) = program.machines.get(machine_id as usize) else {
        return protected;
    };
    if !mdef.smc {
        return protected;
    }
    let tbl_lbl = format!("{}_smc_tbl_s{}", mdef.name, state_id);
    let blob_owns_table = stream
        .lines()
        .iter()
        .any(|l| matches!(&l.item, lir::LirItem::Label(lbl) if lbl == &tbl_lbl));
    if !blob_owns_table || state_id == mdef.initial_state {
        if let Some(st) = mdef.states.get(state_id as usize) {
            for &fid in st.methods.values().chain(st.on_exit.iter()) {
                if let Some(f) = program.functions.get(fid as usize) {
                    protected.insert(analysis::z80_sym(&f.name));
                }
            }
        }
        for ((mid, _), st_map) in &program.naked_state_methods {
            if *mid == mdef.id
                && let Some(&eid) = st_map.get(&state_id)
                && let Some(ef) = program.externs.get(eid as usize)
            {
                protected.insert(analysis::z80_sym(&ef.name));
            }
        }
    }
    protected
}

/// Pre-synthesizes a set of overlay blobs in parallel into `env.synth_cache` (Stage 1 only,
/// address-independent), so subsequent `probe_blob` and final `overlay_blob` passes hit the
/// cache and only run lightweight Stage 2 assembly.
pub(crate) fn prewarm_overlay_blobs(
    env: &OverlayCompileEnv<'_>,
    plan: &overlay::OverlayPlan,
    blob_indices: &[usize],
    res_syms: &HashMap<String, u16>,
    res_outliners: &[outliner::ExternalOutliner],
    effective_fn_alias: &(dyn Fn(&IrFunction) -> Option<String> + Sync),
) -> Result<(), String> {
    if blob_indices.len() <= 1 {
        return Ok(());
    }
    let _t = aun_ir::timings::phase_detail("z80::prewarm_blobs", || {
        format!("{} blobs", blob_indices.len())
    });
    let available_runtime_helpers = collect_runtime_helpers(res_syms);
    let canon_res_outliners = canonicalize_res_outliners(res_outliners, res_syms);
    let res_outliners = canon_res_outliners.as_slice();
    let reuse_dispatch = res_syms.contains_key("__aun_jtbl_dispatch");
    let size_mode = env.program.opt_goal == aun_ir::OptGoal::Size;
    let results: Vec<Result<(), String>> =
        aun_ir::parallel::par_map_indexed(blob_indices, |_, &bi| {
            let blob = &plan.blobs[bi];
            let is_primary_blob = plan.is_primary_blob(blob.blob_id as usize);
            let owned_smc_states = codegen::owned_smc_table_states(env.program, plan, blob);
            let extra_flags = synth_extra_flags(
                &available_runtime_helpers,
                &env.remat_info.resident_jp_thunks,
                &owned_smc_states,
                reuse_dispatch,
                size_mode,
                res_outliners,
            );
            let key = BlobContentKey::from_spec(blob, is_primary_blob, extra_flags);
            let disk_key = compute_blob_disk_key(
                env,
                blob,
                &key,
                &available_runtime_helpers,
                &owned_smc_states,
                reuse_dispatch,
                size_mode,
                res_outliners,
                effective_fn_alias,
            );
            env.synth_cache.get_or_synthesize_with_disk(
                key,
                disk_key.as_deref(),
                encode_synth_blob,
                decode_synth_blob,
                |_| {
                    synthesize_overlay_blob_stage1(
                        env,
                        plan,
                        blob,
                        is_primary_blob,
                        &available_runtime_helpers,
                        &owned_smc_states,
                        reuse_dispatch,
                        size_mode,
                        res_outliners,
                        effective_fn_alias,
                    )
                },
            )?;
            Ok(())
        });
    for res in results {
        res?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn synthesize_overlay_blob_stage1(
    env: &OverlayCompileEnv<'_>,
    plan: &overlay::OverlayPlan,
    blob: &overlay::LoadOpSpec,
    is_primary_blob: bool,
    available_runtime_helpers: &BTreeSet<String>,
    owned_smc_states: &[u8],
    reuse_dispatch: bool,
    size_mode: bool,
    external_outliners: &[outliner::ExternalOutliner],
    effective_fn_alias: &(dyn Fn(&IrFunction) -> Option<String> + Sync),
) -> Result<SynthesizedOverlayBlob, String> {
    let raw_ovl = codegen::emit_overlay_blob_body_z80_lir(
        env.program,
        env.analysis,
        env.layout,
        env.opts.clone(),
        plan,
        blob,
        available_runtime_helpers,
    )?;
    let ovl_opt_asm = peephole::optimize_lir_full_with_goal_and_cache(
        raw_ovl,
        env.fn_private_ranges,
        env.fn_sb_ranges,
        env.no_bc_fns,
        Some(env.remat_info),
        size_mode,
        Some(env.stage1_cache),
    );
    let ovl_protected =
        overlay_protected_smc_syms(env.program, blob.machine_id, blob.state_id, &ovl_opt_asm);
    let ovl_opt_asm =
        peephole::collapse_smc_forwarding_stubs(ovl_opt_asm, env.program, &ovl_protected);
    let ovl_opt_asm = peephole::prune_unused_isr_main_saves(ovl_opt_asm, env.program, env.analysis);
    let ovl_opt_asm =
        peephole::fold_identical_isr_clones(ovl_opt_asm, env.program, env.layout, &ovl_protected);
    let ovl_opt_asm = peephole::expand_hot_ldir_to_ldi8(ovl_opt_asm, env.program, env.analysis);
    let (mut ovl_lir_items, mut ovl_lir_annots) = superopt::emission_parts(ovl_opt_asm);
    peephole::rewrite_external_jp_thunks(
        &mut ovl_lir_items,
        &env.remat_info.resident_jp_thunks,
        available_runtime_helpers,
    );
    let jtbl_prefix = format!("__aun_jt_ovl{}_", blob.blob_id);
    jumptable::compress_jump_tables_with_annots(
        env.program,
        &mut ovl_lir_items,
        &jtbl_prefix,
        reuse_dispatch,
        Some(&mut ovl_lir_annots),
    );
    let out_prefix = format!("__aun_out_ovl{}_", blob.blob_id);
    outliner::outline_lir_for_program_with_catalog(
        env.program,
        &mut ovl_lir_items,
        env.forbidden_calls,
        &out_prefix,
        external_outliners,
        Some(&mut ovl_lir_annots),
    );
    superopt::optimize_lir(&mut ovl_lir_items, &mut ovl_lir_annots);
    lir::relax_jp_to_jr(&mut ovl_lir_items);

    let mut ovl_fn_aliases: HashMap<String, String> = HashMap::new();
    for &fid in &blob.fn_ids {
        let f = &env.program.functions[fid];
        if !f.is_test
            && !f.blocks.is_empty()
            && let Some(alias) = effective_fn_alias(f)
        {
            ovl_fn_aliases.insert(analysis::z80_sym(&f.name), alias);
        }
    }
    let items = if ovl_fn_aliases.is_empty() {
        ovl_lir_items
    } else {
        let mut out = Vec::with_capacity(ovl_lir_items.len() + ovl_fn_aliases.len());
        for item in ovl_lir_items {
            if let lir::LirItem::Label(ref lbl) = item
                && let Some(alias) = ovl_fn_aliases.get(lbl)
            {
                out.push(lir::LirItem::Label(alias.clone()));
            }
            out.push(item);
        }
        out
    };

    let mut blob_local_defs: HashSet<String> = HashSet::new();
    for &fid in &blob.fn_ids {
        blob_local_defs.insert(analysis::z80_sym(&env.program.functions[fid].name));
    }
    if is_primary_blob {
        for (&eid, body) in &env.program.naked_bodies {
            let ef = &env.program.externs[eid as usize];
            if ef.owner_state == Some((blob.machine_id, blob.state_id)) {
                let sym = body
                    .export_name
                    .clone()
                    .unwrap_or_else(|| analysis::z80_sym(&ef.name));
                blob_local_defs.insert(sym);
            }
        }
    }
    for &gid in &blob.rom_global_ids {
        blob_local_defs.insert(env.program.globals[gid].name.clone());
    }
    if let Some(mdef) = env.program.machines.get(blob.machine_id as usize) {
        for &to_state in owned_smc_states {
            blob_local_defs.insert(format!("{}_smc_tbl_s{}", mdef.name, to_state));
        }
    }

    let mut external_text = String::new();
    codegen::append_overlay_naked_asms(&mut external_text, env.program, plan, blob);
    codegen::append_overlay_external_asms(&mut external_text, blob, env.external_asms);

    Ok(SynthesizedOverlayBlob {
        items,
        external_text,
        blob_local_defs,
    })
}

/// Compiles, optimizes, outlines, and assembles a single overlay blob at `origin`.
///
/// Address-independent LIR synthesis (codegen -> peephole -> jumptable -> outliner ->
/// superopt -> JP->JR relaxation) is cached in `env.synth_cache` keyed by [`BlobContentKey`]
/// so unchanged blobs probed during multi-space spill refinement are never re-peepholed
/// during final emission.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_overlay_blob(
    env: &OverlayCompileEnv<'_>,
    plan: &overlay::OverlayPlan,
    blob: &overlay::LoadOpSpec,
    origin: u16,
    visible_syms: &HashMap<String, u16>,
    external_outliners: &[outliner::ExternalOutliner],
    effective_fn_alias: &(dyn Fn(&IrFunction) -> Option<String> + Sync),
    timing_phase: &'static str,
    build_listing: bool,
) -> Result<CompiledOverlayBlob, String> {
    let _t_ovl = aun_ir::timings::phase_detail(timing_phase, || {
        format!("blob#{} {}", blob.blob_id, blob.space_name)
    });
    let is_primary_blob = plan.is_primary_blob(blob.blob_id as usize);
    let available_runtime_helpers = collect_runtime_helpers(visible_syms);
    let owned_smc_states = codegen::owned_smc_table_states(env.program, plan, blob);
    let reuse_dispatch = visible_syms.contains_key("__aun_jtbl_dispatch");
    let size_mode = env.program.opt_goal == aun_ir::OptGoal::Size;
    let extra_flags = synth_extra_flags(
        &available_runtime_helpers,
        &env.remat_info.resident_jp_thunks,
        &owned_smc_states,
        reuse_dispatch,
        size_mode,
        external_outliners,
    );
    let key = BlobContentKey::from_spec(blob, is_primary_blob, extra_flags);
    let disk_key = compute_blob_disk_key(
        env,
        blob,
        &key,
        &available_runtime_helpers,
        &owned_smc_states,
        reuse_dispatch,
        size_mode,
        external_outliners,
        effective_fn_alias,
    );

    let synth = env.synth_cache.get_or_synthesize_with_disk(
        key,
        disk_key.as_deref(),
        encode_synth_blob,
        decode_synth_blob,
        |_| {
            synthesize_overlay_blob_stage1(
                env,
                plan,
                blob,
                is_primary_blob,
                &available_runtime_helpers,
                &owned_smc_states,
                reuse_dispatch,
                size_mode,
                external_outliners,
                effective_fn_alias,
            )
        },
    )?;

    // Stage 2: Lightweight address-dependent header + assembly at `origin`.
    let global_names: HashSet<&str> = env
        .layout
        .global_entries
        .iter()
        .map(|g| g.name.as_str())
        .collect();
    let mut sorted_syms: Vec<(&String, &u16)> = visible_syms
        .iter()
        .filter(|(k, _)| {
            k.as_str() != "__aun_ram"
                && !global_names.contains(k.as_str())
                && !synth.lir.blob_local_defs.contains(k.as_str())
        })
        .collect();
    sorted_syms.sort_by_key(|(k, _)| k.as_str());

    let mut header_items: Vec<lir::LirItem> = Vec::with_capacity(2 + sorted_syms.len());
    header_items.push(lir::LirItem::Comment(format!(
        "; Overlay blob #{} ({}) in space `{}` linked at 0x{:04X}",
        blob.blob_id, blob.state_name, blob.space_name, origin
    )));
    header_items.push(lir::LirItem::Org(origin));
    for (name, &addr) in sorted_syms {
        header_items.push(lir::LirItem::Equ(name.clone(), addr));
    }

    let mut ovl_input = asm::AssemblyInput::new();
    ovl_input.push_items(&header_items);
    ovl_input.push_items(&synth.lir.items);
    ovl_input.push_external_text(&synth.lir.external_text);
    let asm_listing = if build_listing {
        ovl_input.listing().to_string()
    } else {
        String::new()
    };
    let assembled = asm::assemble_input(&ovl_input, origin, 0xC000, env.implicit_global_externs)?;

    Ok(CompiledOverlayBlob {
        input: ovl_input,
        asm_listing,
        assembled,
    })
}

/// Partitions `0..plan.blobs.len()` into HSM ancestor-depth waves via the shared
/// `aun_ir::blob_synth::partition_hsm_depth_waves` scheduler.
pub(crate) fn partition_overlay_waves(
    program: &IrProgram,
    plan: &overlay::OverlayPlan,
) -> Vec<Vec<Vec<usize>>> {
    partition_hsm_depth_waves(program, plan)
}

pub(crate) fn verify_pinned_entry(
    program: &IrProgram,
    external_asms: &[ExternalAsm],
    assembled: &asm::AsmOutput,
) -> Result<(), String> {
    if let Some(entry_fid) = program.entry_fn
        && !external_asms.iter().any(|a| a.is_startup)
        && let Some(entry_func) = program.functions.iter().find(|f| f.id == entry_fid)
    {
        let entry_sym = analysis::z80_sym(&entry_func.name);
        match assembled.symbols.get(&entry_sym).copied() {
            Some(addr) if addr == assembled.origin => {}
            Some(addr) => {
                return Err(format!(
                    "pinned entry function `{}` resolved at 0x{addr:04X}, expected code_origin 0x{:04X}",
                    entry_func.name, assembled.origin
                ));
            }
            None => {
                return Err(format!(
                    "pinned entry function `{}` missing from assembled binary symbols",
                    entry_func.name
                ));
            }
        }
    }
    Ok(())
}

/// Parses a compiler-generated transition trampoline label:
/// - `__aun_tr_m{mid}_f{from}_t{to}_{s}_{c}` -> `Some((mid, Some(from), to))`
/// - `__aun_tr_m{mid}_dyn_t{to}_{s}_{c}` -> `Some((mid, None, to))`
fn parse_trampoline_label(lbl: &str) -> Option<(usize, Option<u8>, u8)> {
    let rest = lbl.strip_prefix("__aun_tr_m")?;
    let (mid_s, rest) = rest.split_once('_')?;
    let mid: usize = mid_s.parse().ok()?;
    let (from_state, rest) = if let Some(after_dyn) = rest.strip_prefix("dyn_") {
        (None, after_dyn)
    } else if let Some(after_f) = rest.strip_prefix('f') {
        let (f_s, after) = after_f.split_once('_')?;
        (Some(f_s.parse::<u8>().ok()?), after)
    } else {
        return None;
    };
    let after_t = rest.strip_prefix('t')?;
    let (to_s, _) = after_t.split_once('_')?;
    let to_state: u8 = to_s.parse().ok()?;
    Some((mid, from_state, to_state))
}

/// Resolves raw numeric overlay addresses (`call 0x949B` / `jp 0x949B`) inside Resident LIR
/// back to symbolic overlay function names for static stack-depth analysis (#821).
///
/// Inside transition trampolines (`__aun_tr_*`), resolves `on_exit` / `on_enter` hooks
/// unambiguously by matching against the machine's states for that transition. Outside
/// trampolines (e.g. direct narrowed calls to overlay methods), resolves unique addresses
/// directly and synthesizes a zero-stack multi-way dispatch stub if multiple overlay
/// functions happen to share the same numeric address.
pub(crate) fn resolve_resident_overlay_targets_for_stack(
    program: &IrProgram,
    overlays: &[crate::OverlayOutput],
    resident_lir: &mut Vec<lir::LirItem>,
) {
    if overlays.is_empty() {
        return;
    }
    let mut fn_syms: HashSet<String> = HashSet::new();
    for f in &program.functions {
        if !f.is_test && !f.blocks.is_empty() {
            fn_syms.insert(analysis::z80_sym(&f.name));
        }
    }
    for ef in &program.externs {
        fn_syms.insert(ef.name.clone());
    }

    let mut sym_to_addr: HashMap<String, u16> = HashMap::new();
    let mut addr_to_syms: HashMap<u16, Vec<String>> = HashMap::new();
    for ovl in overlays {
        for (sym, &addr) in &ovl.symbols {
            if !fn_syms.contains(sym) {
                continue;
            }
            sym_to_addr.insert(sym.clone(), addr);
            let entry = addr_to_syms.entry(addr).or_default();
            if !entry.contains(sym) {
                entry.push(sym.clone());
            }
        }
    }
    if sym_to_addr.is_empty() {
        return;
    }
    for syms in addr_to_syms.values_mut() {
        syms.sort();
    }

    let mut cur_trampoline: Option<(usize, Option<u8>, u8)> = None;
    let mut ambig_stubs: HashMap<String, Vec<String>> = HashMap::new();

    for item in resident_lir.iter_mut() {
        match item {
            lir::LirItem::Label(lbl) => {
                if let Some(tr) = parse_trampoline_label(lbl) {
                    cur_trampoline = Some(tr);
                } else if !lbl.starts_with("__aun_tr_") {
                    cur_trampoline = None;
                }
            }
            lir::LirItem::Inst(
                lir::LirInst::Call { target, .. } | lir::LirInst::Jp { target, .. },
            ) => {
                let Some(hex) = target
                    .strip_prefix("0x")
                    .or_else(|| target.strip_prefix("0X"))
                else {
                    continue;
                };
                let Ok(addr) = u16::from_str_radix(hex, 16) else {
                    continue;
                };
                // 1. Inside a transition trampoline: match exact `on_exit`/`on_enter` hooks
                //    belonging to this transition's machine and states.
                if let Some((mid, from_state, to_state)) = cur_trampoline
                    && let Some(mdef) = program.machines.get(mid)
                {
                    let mut tr_matches: Vec<String> = Vec::new();
                    let mut push_if_addr = |fid: u32| {
                        let sym = analysis::z80_sym(&program.functions[fid as usize].name);
                        if sym_to_addr.get(&sym) == Some(&addr) && !tr_matches.contains(&sym) {
                            tr_matches.push(sym);
                        }
                    };
                    if let Some(from) = from_state {
                        let lca = mdef.lca(from, to_state);
                        for anc in mdef.ancestors(from) {
                            if lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc))
                                && let Some(exit_fn) = mdef.states[anc as usize].on_exit
                            {
                                push_if_addr(exit_fn);
                            }
                        }
                        for anc in mdef.ancestors(to_state) {
                            if lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc))
                                && let Some(enter_fn) = mdef.states[anc as usize].on_enter
                            {
                                push_if_addr(enter_fn);
                            }
                        }
                    } else {
                        for st in &mdef.states {
                            if let Some(exit_fn) = st.on_exit {
                                push_if_addr(exit_fn);
                            }
                        }
                        for anc in mdef.ancestors(to_state) {
                            if let Some(enter_fn) = mdef.states[anc as usize].on_enter {
                                push_if_addr(enter_fn);
                            }
                        }
                    }
                    if tr_matches.len() == 1 {
                        *target = tr_matches.pop().unwrap();
                        continue;
                    }
                    if tr_matches.len() > 1 {
                        tr_matches.sort();
                        let stub = format!("__aun_ovl_tr_{mid}_{to_state}_{addr:04X}");
                        ambig_stubs.entry(stub.clone()).or_insert(tr_matches);
                        *target = stub;
                        continue;
                    }
                }
                // 2. General Resident -> Overlay direct call/jump.
                if let Some(syms) = addr_to_syms.get(&addr) {
                    if syms.len() == 1 {
                        *target = syms[0].clone();
                    } else if syms.len() > 1 {
                        let stub = format!("__aun_ovl_addr_{addr:04X}");
                        ambig_stubs
                            .entry(stub.clone())
                            .or_insert_with(|| syms.clone());
                        *target = stub;
                    }
                }
            }
            _ => {}
        }
    }

    // Emit zero-stack multi-target stubs only for stack-depth analysis (never in real binary).
    let mut stub_names: Vec<String> = ambig_stubs.keys().cloned().collect();
    stub_names.sort();
    for stub in stub_names {
        let targets = &ambig_stubs[&stub];
        resident_lir.push(lir::LirItem::Label(stub));
        for (idx, sym) in targets.iter().enumerate() {
            let cond = if idx + 1 < targets.len() {
                Some(lir::Cond::Z)
            } else {
                None
            };
            resident_lir.push(lir::LirItem::Inst(lir::LirInst::Jp {
                cond,
                target: sym.clone(),
            }));
        }
    }
}

/// #842 / #846: Scopes labels that are defined in multiple mutually exclusive overlay blobs (such
/// as runtime helpers `__aun_udiv8`/`__aun_urem8`/`__aun_udiv16`/`__aun_urem16` emitted into
/// sibling `#[swap_boundary]` overlays when Resident does not use them) to their owning blob
/// during whole-program stack analysis so they never collide with `"is defined more than once"`,
/// and rewrites references in descendant/co-resident overlay blobs to their nearest ancestor
/// blob's `{label}__ovl_{ancestor_bi}`.
fn scope_duplicate_overlay_labels_for_stack(
    program: &IrProgram,
    plan: &overlay::OverlayPlan,
    resident_lir: &[lir::LirItem],
    blob_lir: &mut HashMap<usize, Vec<lir::LirItem>>,
) {
    let mut label_counts: HashMap<String, usize> = HashMap::new();
    let mut resident_defs: HashSet<String> = HashSet::new();
    for item in resident_lir {
        if let lir::LirItem::Label(lbl) = item {
            *label_counts.entry(lbl.clone()).or_default() += 1;
            resident_defs.insert(lbl.clone());
        }
    }
    let mut blob_defs: HashMap<usize, HashSet<String>> = HashMap::new();
    for (&bi, items) in blob_lir.iter() {
        let mut defs = HashSet::new();
        for item in items {
            if let lir::LirItem::Label(lbl) = item {
                *label_counts.entry(lbl.clone()).or_default() += 1;
                defs.insert(lbl.clone());
            }
        }
        blob_defs.insert(bi, defs);
    }
    for (&bi, items) in blob_lir.iter_mut() {
        let local_defs = blob_defs.get(&bi);
        let local_dups: HashSet<String> = local_defs
            .into_iter()
            .flat_map(|defs| defs.iter())
            .filter(|lbl| label_counts.get(*lbl).copied().unwrap_or(0) > 1)
            .cloned()
            .collect();
        let mut ref_rename: HashMap<String, String> = HashMap::new();
        for lbl in &local_dups {
            ref_rename.insert(lbl.clone(), format!("{lbl}__ovl_{bi}"));
        }
        // #846: Descendant (and co-resident) overlays inherit runtime helpers from their nearest
        // ancestor blob; rewrite their references to that ancestor's scoped label.
        if let Some(blob) = plan.blobs.get(bi)
            && let Some(mdef) = program.machines.get(blob.machine_id as usize)
        {
            for anc_sid in mdef.ancestors(blob.state_id).into_iter().rev() {
                for &abi in plan.blobs_for_state(blob.machine_id, anc_sid) {
                    if abi == bi {
                        continue;
                    }
                    let Some(adefs) = blob_defs.get(&abi) else {
                        continue;
                    };
                    for lbl in adefs {
                        if label_counts.get(lbl).copied().unwrap_or(0) > 1
                            && !resident_defs.contains(lbl)
                            && !local_defs.is_some_and(|d| d.contains(lbl))
                        {
                            ref_rename
                                .entry(lbl.clone())
                                .or_insert_with(|| format!("{lbl}__ovl_{abi}"));
                        }
                    }
                }
            }
        }
        if local_dups.is_empty() && ref_rename.is_empty() {
            continue;
        }
        let rename_ref = |s: &mut String| {
            if let Some(mapped) = ref_rename.get(s.as_str()) {
                *s = mapped.clone();
            }
        };
        for item in items.iter_mut() {
            match item {
                lir::LirItem::Label(lbl) => {
                    if local_dups.contains(lbl.as_str()) {
                        *lbl = format!("{lbl}__ovl_{bi}");
                    }
                }
                lir::LirItem::Inst(inst) => match inst {
                    lir::LirInst::Call { target, .. }
                    | lir::LirInst::Jp { target, .. }
                    | lir::LirInst::Jr { target, .. }
                    | lir::LirInst::Djnz(target) => rename_ref(target),
                    lir::LirInst::Ld16Imm {
                        val: lir::SymExpr::Sym(s) | lir::SymExpr::SymOffset(s, _),
                        ..
                    } => rename_ref(s),
                    _ => {}
                },
                _ => {}
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_program_stack(
    program: &IrProgram,
    external_asms: &[crate::ExternalAsm],
    plan: &overlay::OverlayPlan,
    overlays: &[crate::OverlayOutput],
    opts: &CompileOptions,
    mut resident_lir: Vec<lir::LirItem>,
    mut blob_lir: HashMap<usize, Vec<lir::LirItem>>,
    layout_warnings: &mut Vec<String>,
) -> crate::stack_depth::StackAnalysis {
    resolve_resident_overlay_targets_for_stack(program, overlays, &mut resident_lir);
    scope_duplicate_overlay_labels_for_stack(program, plan, &resident_lir, &mut blob_lir);
    let mut final_items = resident_lir;
    let mut blob_ids: Vec<_> = blob_lir.keys().copied().collect();
    blob_ids.sort_unstable();
    for bi in blob_ids {
        final_items.extend(blob_lir.remove(&bi).unwrap_or_default());
    }
    for (ei, ext) in external_asms.iter().enumerate() {
        let is_startup = ext.is_startup || overlay::contains_header_area(&ext.source);
        if !is_startup {
            final_items.extend(crate::stack_depth::parse_external_asm_for_stack(
                ei,
                &ext.source,
            ));
        }
    }
    crate::stack_depth::append_naked_stack_items(&mut final_items, program, external_asms.len());
    let mut stack_analysis = crate::stack_depth::analyze_program_with_contract(
        &final_items,
        program,
        &[],
        &opts.stack_contract,
    );
    for (ei, ext) in external_asms.iter().enumerate() {
        if plan.ext_asm_owner.get(ei) == Some(&overlay::OverlayOwner::Resident)
            && (ext.is_startup || overlay::contains_header_area(&ext.source))
        {
            let key = format!("<startup:{}>", ext.name);
            if let Some(&bytes) = opts
                .stack_contract
                .extern_bytes
                .get(&key)
                .or_else(|| opts.stack_contract.extern_bytes.get(&ext.name))
            {
                stack_analysis.note_assumption(
                    key,
                    format!("declared stack({bytes}) in aun.toml [stack.externs]"),
                    Some(bytes),
                );
            } else {
                stack_analysis.note_unknown(
                    key,
                    "external startup is outside the analyzed typed code".into(),
                );
            }
        }
    }
    if let Some(first) = stack_analysis.unknowns.first() {
        let budget_note = if program
            .target
            .as_ref()
            .is_some_and(|target| !target.stacks.is_empty())
        {
            "; declared stack budget is unverified"
        } else {
            ""
        };
        layout_warnings.push(format!(
            "stack upper bound is {} ({} unresolved symbols){budget_note}; {}: {}",
            stack_analysis,
            stack_analysis.unknowns.len(),
            first.symbol,
            first.reason
        ));
    }
    stack_analysis
}

/// Computes per-function T-state sums for resident functions and outliner helpers.
pub(crate) fn compute_resident_fn_tstates(
    program: &IrProgram,
    plan: &overlay::OverlayPlan,
    assembled: &asm::AsmOutput,
) -> HashMap<String, u32> {
    let mut top_syms: Vec<(u16, String)> = Vec::new();
    for f in &program.functions {
        let sym = analysis::z80_sym(&f.name);
        if !f.is_test
            && !plan.is_fn_in_overlay(f.id as usize)
            && let Some(&addr) = assembled.code_symbols.get(&sym)
        {
            top_syms.push((addr, f.name.clone()));
        }
    }
    for e in &program.externs {
        if let Some(&addr) = assembled.code_symbols.get(&e.name) {
            top_syms.push((addr, e.name.clone()));
        }
    }
    for sym_rt in [
        "__aun_start",
        "__aun_startup_init",
        "__aun_init_rom",
        "__aun_panic",
        "__aun_jtbl_dispatch",
    ] {
        if let Some(&addr) = assembled.code_symbols.get(sym_rt) {
            top_syms.push((addr, sym_rt.to_string()));
        }
    }
    for (sym, &addr) in &assembled.code_symbols {
        if sym.starts_with("__aun_out_") {
            top_syms.push((addr, sym.clone()));
        }
    }
    top_syms.sort_by_key(|(addr, _)| *addr);
    top_syms.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);

    let mut fn_tstates: HashMap<String, u32> = HashMap::new();
    for (idx, (start, name)) in top_syms.iter().enumerate() {
        let end = top_syms.get(idx + 1).map(|(a, _)| *a).unwrap_or(u16::MAX);
        let ts: u32 = assembled
            .inst_tstates
            .iter()
            .filter(|(pc, _)| *pc >= *start && *pc < end)
            .map(|(_, t)| *t as u32)
            .sum();
        fn_tstates.insert(name.clone(), ts);
    }
    fn_tstates
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompileOptions, compile_z80_with_options};

    #[test]
    fn parallel_overlay_waves_match_single_threaded_output() {
        let src = r#"
target TestZ80 : z80 {
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xDE00..0xDFFF;
    on_swap(ops: &const [LoadOp]) => noop_swap(ops);
}

fn noop_swap(_ops: &const [LoadOp]) {}

static mut RET: u8 = 0u8;

machine Game {
    #[swap_boundary]
    state Title { cursor: u8 };

    #[swap_boundary]
    state Play {
        score: u16,

        #[swap_boundary]
        state Stage1 { hp: u8 };

        #[swap_boundary]
        state Stage2 { wave: u8 };

        #[swap_boundary]
        state Stage3 { bonus: u8 };

        initial Stage1;
    }

    #[swap_boundary]
    state GameOver { code: u8 };

    transitions {
        Title -> Play;
        Play::Stage1 -> Play::Stage2;
        Play::Stage2 -> Play::Stage3;
        Play -> GameOver;
        GameOver -> Title;
    }

    on Title {
        fn tick(&mut self, x: u8) {
            let v: u8 = self.cursor +% x +% 1u8;
            RET = v;
            transit Play { score: v as u16, hp: 1u8 };
        }
    }

    on Play {
        fn add_score(&mut self, pts: u16) {
            self.score = self.score +% pts;
        }
    }

    on Play::Stage1 {
        fn tick(&mut self, x: u8) {
            let mut acc: u8 = x +% self.hp;
            let mut i: u8 = 0u8;
            while i < 4u8 {
                acc = acc +% i +% 3u8;
                i = i +% 1u8;
            }
            self.add_score(acc as u16);
            RET = acc;
            transit Play::Stage2 { wave: acc };
        }
    }

    on Play::Stage2 {
        fn tick(&mut self, x: u8) {
            let mut acc: u8 = x ^ self.wave;
            let mut i: u8 = 0u8;
            while i < 4u8 {
                acc = acc ^ (i +% 7u8);
                i = i +% 1u8;
            }
            self.add_score(acc as u16);
            RET = acc;
            transit Play::Stage3 { bonus: acc };
        }
    }

    on Play::Stage3 {
        fn tick(&mut self, x: u8) {
            let v: u8 = (x +% self.bonus +% 11u8) ^ 0x5Au8;
            self.add_score(v as u16);
            RET = v;
            transit GameOver { code: v };
        }
    }

    on GameOver {
        fn tick(&mut self, x: u8) {
            let v: u8 = (self.code ^ x) ^ 0xFFu8;
            RET = v;
            transit Title { cursor: v };
        }
    }
}

fn tick(g: &mut Game, x: u8) -> u8 {
    g.tick(x);
    RET
}

pub fn main() -> u8 {
    let mut g: Game = Game::new();
    let a: u8 = tick(&mut g, 1u8);
    let b: u8 = tick(&mut g, a);
    let c: u8 = tick(&mut g, b);
    let d: u8 = tick(&mut g, c);
    tick(&mut g, d)
}
"#;
        let program = aun_front::compile_str(0, src).expect("front compile should succeed");
        let plan =
            overlay::partition_program(&program, &[]).expect("overlay partition should succeed");
        let waves = partition_overlay_waves(&program, &plan);
        assert!(
            waves.len() >= 2,
            "expected at least 2 HSM depth waves, got {:?}",
            waves
        );
        assert!(
            waves.iter().any(|w| w.len() >= 3),
            "expected sibling states grouped into the same wave, got {:?}",
            waves
        );

        let opts = CompileOptions::release();
        aun_ir::parallel::set_jobs(1);
        let out_1 = compile_z80_with_options(&program, &[], opts.clone())
            .expect("single-threaded overlay compile should succeed");
        aun_ir::parallel::set_jobs(4);
        let out_4 = compile_z80_with_options(&program, &[], opts)
            .expect("4-thread overlay compile should succeed");
        aun_ir::parallel::set_jobs(0);

        assert_eq!(out_1.resident_bin, out_4.resident_bin);
        assert_eq!(out_1.asm_listing, out_4.asm_listing);
        assert_eq!(out_1.overlays.len(), out_4.overlays.len());
        assert!(out_1.overlays.len() >= 5);
        for (o1, o4) in out_1.overlays.iter().zip(out_4.overlays.iter()) {
            assert_eq!(o1.state_name, o4.state_name);
            assert_eq!(o1.origin, o4.origin);
            assert_eq!(o1.bin, o4.bin);
            assert_eq!(o1.asm_listing, o4.asm_listing);
            assert_eq!(o1.symbols, o4.symbols);
        }
    }

    #[test]
    fn issue731_multi_space_pruned_state_emits_smc_table_in_primary_blob() {
        // Reproduce #731: a `#[dispatch(patchable)]` machine has a multi-space overlay
        // slot (`spaces: [MainRam, HighRam]`) so spill probing initially creates two blobs
        // for each state (with the secondary blob owning `Game_smc_tbl_sN`), then prunes
        // the empty secondary blob when the state fits in MainRam. The final primary blob
        // must NOT reuse the cached table-less probe blob and must emit `Game_smc_tbl_sN`.
        let src = r#"
target pc88sr : z80 {
    space MainRam     @ 0x0100..0x7FFF;
    space HighMainRam @ 0x8000..0xBFFF;
    stack MainStack   @ 0xDE00..0xDFFF;
    on_swap(ops: &const [LoadOp]) => my_swap(ops);
}

static mut LAST_OPS: u8 = 0u8;
static mut RET: u8 = 0u8;

fn my_swap(ops: &const [LoadOp]) {
    LAST_OPS = ops.len() as u8;
}

#[dispatch(patchable)]
machine Game {
    #[swap_boundary(MainRam, HighMainRam)]
    state StateA { a: u8 };
    #[swap_boundary(MainRam, HighMainRam)]
    state StateB { b: u8 };

    transitions {
        StateA -> StateB;
        StateB -> StateA;
    }

    on StateA {
        fn step(&mut self, x: u8) {
            let v: u8 = x +% self.a;
            RET = v;
            transit StateB { b: v };
        }
        fn render(&mut self, x: u8) -> u8 {
            x ^ self.a
        }
        fn aux(&mut self, x: u8) -> u8 {
            x +% 3u8
        }
    }
    on StateB {
        fn step(&mut self, x: u8) {
            let v: u8 = x +% self.b;
            RET = v;
            transit StateA { a: v };
        }
        fn render(&mut self, x: u8) -> u8 {
            x ^ self.b
        }
        fn aux(&mut self, x: u8) -> u8 {
            x +% 5u8
        }
    }
}

fn step(g: &mut Game, x: u8) -> u8 {
    g.step(x);
    RET
}

pub fn main() -> u8 {
    let mut g: Game = Game::new();
    let v1: u8 = step(&mut g, 1u8) +% g.render(2u8) +% g.aux(3u8);
    let v2: u8 = step(&mut g, v1) +% g.render(v1) +% g.aux(v1);
    step(&mut g, v2)
}
"#;
        let program = aun_front::compile_str(0, src).expect("front compile should succeed");
        let mut opts = CompileOptions::release();
        opts.code_origin = 0x0100;
        opts.ram_base = 0xC000;
        let out = compile_z80_with_options(&program, &[], opts).expect(
            "issue #731: pruned multi-space state must emit its SMC table and link cleanly",
        );
        assert!(
            out.overlays
                .iter()
                .any(|o| o.symbols.keys().any(|k| k.starts_with("Game_smc_tbl_s"))),
            "expected at least one overlay blob to define a Game_smc_tbl_s* table"
        );
    }

    #[test]
    fn level2_blob_disk_cache_reuses_unchanged_overlay_on_partial_edit() {
        let mk_src = |stage2_add: u8| {
            format!(
                r#"
target TestZ80 : z80 {{
    space MainRam @ 0x0100..0xBFFF;
    stack MainStack @ 0xDE00..0xDFFF;
    on_swap(ops: &const [LoadOp]) => noop_swap(ops);
}}

fn noop_swap(_ops: &const [LoadOp]) {{}}

machine Game {{
    #[swap_boundary]
    state Title {{ cursor: u8 }};

    #[swap_boundary]
    state Stage1 {{ hp: u8 }};

    #[swap_boundary]
    state Stage2 {{ boss: u8 }};

    transitions {{
        Title -> Stage1;
        Stage1 -> Stage2;
    }}

    on Title {{
        fn tick(&mut self, x: u8) {{
            self.cursor = self.cursor +% x +% 1;
            if self.cursor > 5 {{
                transit Stage1 {{ hp: 10 }};
            }}
        }}
        fn value(&self) -> u8 {{ self.cursor }}
    }}

    on Stage1 {{
        fn tick(&mut self, x: u8) {{
            self.hp = self.hp +% x +% 3;
            if self.hp > 20 {{
                transit Stage2 {{ boss: 99 }};
            }}
        }}
        fn value(&self) -> u8 {{ self.hp }}
    }}

    on Stage2 {{
        fn tick(&mut self, x: u8) {{
            self.boss = self.boss +% x +% {stage2_add};
        }}
        fn value(&self) -> u8 {{ self.boss }}
    }}
}}

pub fn main() -> u8 {{
    let mut g: Game = Game::new();
    g.tick(2);
    g.tick(g.value());
    g.value()
}}
"#
            )
        };

        let tmp = std::env::temp_dir().join(format!(
            "aun_z80_l2_blob_cache_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));

        // 1. Cold build populates Level 2 blob cache (3 overlays: Title, Stage1, Stage2)
        let prog1 = aun_front::compile_str(0, &mk_src(7)).expect("v1 front");
        let mut opts1 = CompileOptions::release();
        opts1.disk_cache_dir = Some(tmp.clone());
        let out1 = compile_z80_with_options(&prog1, &[], opts1).expect("v1 z80");
        assert_eq!(out1.overlays.len(), 3);
        let stats1 = aun_ir::disk_cache::cache_stats(&tmp);
        assert_eq!(stats1.blob_entries, 3);

        // 2. Edit ONLY Stage2 -> Title and Stage1 must reuse disk blobs; only 1 new blob written (total = 4)
        let prog2 = aun_front::compile_str(0, &mk_src(19)).expect("v2 front");
        let mut opts2_cached = CompileOptions::release();
        opts2_cached.disk_cache_dir = Some(tmp.clone());
        let out2_cached = compile_z80_with_options(&prog2, &[], opts2_cached).expect("v2 cached");
        let stats2 = aun_ir::disk_cache::cache_stats(&tmp);
        assert_eq!(
            stats2.blob_entries, 4,
            "expected Title and Stage1 to hit Level 2 disk cache and only Stage2 to add a 4th blob"
        );

        // 3. Bit-identical output vs uncached compile of v2
        let opts2_uncached = CompileOptions::release();
        let out2_uncached =
            compile_z80_with_options(&prog2, &[], opts2_uncached).expect("v2 uncached");
        assert_eq!(out2_cached.resident_bin, out2_uncached.resident_bin);
        assert_eq!(out2_cached.overlays.len(), out2_uncached.overlays.len());
        for (a, b) in out2_cached
            .overlays
            .iter()
            .zip(out2_uncached.overlays.iter())
        {
            assert_eq!(a.bin, b.bin, "overlay {} bin mismatch", a.state_name);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn issue814_blob_disk_cache_key_tracks_rom_global_ids_across_multi_space_spill() {
        let src = r#"
target t : z80 {
    space MainRam @ 0x0100..0x0260;
    space HighMainRam @ 0xD000..0xDFFF;
    stack MainStack @ 0xBF00..0xBFFF;
    on_swap(ops: &const [LoadOp]) => swap(ops);
}
fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }

static mut OUT: u8 = 0u8;

machine M {
    #[swap_boundary]
    state A {
        const MASKS: [u8; 64] = [
            1u8, 2u8, 3u8, 4u8, 5u8, 6u8, 7u8, 8u8,
            9u8, 10u8, 11u8, 12u8, 13u8, 14u8, 15u8, 16u8,
            17u8, 18u8, 19u8, 20u8, 21u8, 22u8, 23u8, 24u8,
            25u8, 26u8, 27u8, 28u8, 29u8, 30u8, 31u8, 32u8,
            33u8, 34u8, 35u8, 36u8, 37u8, 38u8, 39u8, 40u8,
            41u8, 42u8, 43u8, 44u8, 45u8, 46u8, 47u8, 48u8,
            49u8, 50u8, 51u8, 52u8, 53u8, 54u8, 55u8, 56u8,
            57u8, 58u8, 59u8, 60u8, 61u8, 62u8, 63u8, 64u8,
        ];
    }
    #[swap_boundary]
    state B;
    transitions { A -> B; B -> A; }
    on A {
        #[inline(never)]
        fn use_masks(&self, i: u8) -> u8 {
            MASKS[i & 63u8] +% MASKS[(i +% 1u8) & 63u8]
        }

        fn step(&mut self, i: u8) {
            OUT = self.use_masks(i);
        }
    }
    on B {
        fn step(&mut self, _i: u8) {}
    }
    initial A;
}

static mut G_M: M = M::new();

pub fn main() {
    G_M.step(3u8);
}
"#;
        let tmp = std::env::temp_dir().join(format!(
            "aun_z80_issue814_cache_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let prog = aun_front::compile_str(0, src).expect("front #814");
        let mut opts1 = CompileOptions::release();
        opts1.disk_cache_dir = Some(tmp.clone());
        let out1 = compile_z80_with_options(&prog, &[], opts1).expect("v1 cached #814");

        // Second build with populated disk cache must not suffer a pre-spill/post-spill
        // cache collision (`undefined symbol 'MASKS'`) and must match uncached output.
        let mut opts2 = CompileOptions::release();
        opts2.disk_cache_dir = Some(tmp.clone());
        let out2 = compile_z80_with_options(&prog, &[], opts2).expect("v2 cached #814");

        let out_uncached =
            compile_z80_with_options(&prog, &[], CompileOptions::release()).expect("uncached #814");
        assert_eq!(out1.resident_bin, out_uncached.resident_bin);
        assert_eq!(out2.resident_bin, out_uncached.resident_bin);
        assert_eq!(out2.overlays.len(), out_uncached.overlays.len());
        for (a, b) in out2.overlays.iter().zip(out_uncached.overlays.iter()) {
            assert_eq!(a.bin, b.bin, "overlay {} mismatch", a.state_name);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn collect_runtime_helpers_excludes_internal_outliner_and_jt_labels() {
        let mut syms = HashMap::new();
        syms.insert("__aun_out_0".to_string(), 0x1000);
        syms.insert("__aun_out_ovl2_3".to_string(), 0x1010);
        syms.insert("__aun_jt_0".to_string(), 0x1020);
        syms.insert("__aun_jt_ovl1_2".to_string(), 0x1030);
        syms.insert("__aun_jtbl_dispatch".to_string(), 0x1040);
        syms.insert("__aun_udiv8".to_string(), 0x1050);
        syms.insert("__aun_panic".to_string(), 0x1060);
        syms.insert("user_fn".to_string(), 0x1070);

        let helpers = collect_runtime_helpers(&syms);
        assert!(helpers.contains("__aun_jtbl_dispatch"));
        assert!(helpers.contains("__aun_udiv8"));
        assert!(helpers.contains("__aun_panic"));
        assert!(!helpers.contains("__aun_out_0"));
        assert!(!helpers.contains("__aun_out_ovl2_3"));
        assert!(!helpers.contains("__aun_jt_0"));
        assert!(!helpers.contains("__aun_jt_ovl1_2"));
        assert!(!helpers.contains("user_fn"));
    }

    #[test]
    fn canonicalize_res_outliners_filters_missing_syms_and_dedups_sequences() {
        let seq_a = vec![lir::LirInst::ExDeHl, lir::LirInst::Ret(None)];
        let seq_b = vec![lir::LirInst::Ldi, lir::LirInst::Ret(None)];
        let raw = vec![
            outliner::ExternalOutliner {
                sym: "__aun_out_missing".to_string(),
                seq: seq_a.clone(),
            },
            outliner::ExternalOutliner {
                sym: "__aun_out_0".to_string(),
                seq: seq_a.clone(),
            },
            outliner::ExternalOutliner {
                sym: "__aun_out_1".to_string(),
                seq: seq_a,
            },
            outliner::ExternalOutliner {
                sym: "__aun_out_2".to_string(),
                seq: seq_b,
            },
        ];
        let mut res_syms = HashMap::new();
        res_syms.insert("__aun_out_0".to_string(), 0x1100);
        res_syms.insert("__aun_out_1".to_string(), 0x1110);
        res_syms.insert("__aun_out_2".to_string(), 0x1120);

        let canon = canonicalize_res_outliners(&raw, &res_syms);
        let syms: Vec<&str> = canon.iter().map(|e| e.sym.as_str()).collect();
        assert_eq!(syms, vec!["__aun_out_0", "__aun_out_2"]);
    }
}
