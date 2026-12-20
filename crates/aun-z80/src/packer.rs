//! Resident `_CODE` section packer for minimizing `.bndry` / `.align` padding (#66).
//!
//! When external `.s` modules contain alignment directives (e.g. `.bndry 256` for
//! page-aligned LUTs), linear concatenation (`startup -> aun_code -> ext_asm`)
//! can waste up to `N - 1` bytes of padding and cause discontinuous `+N` byte
//! jumps whenever code crosses a boundary.
//!
//! This packer partitions relocatable Aun LIR blocks (functions, RODATA tables,
//! runtime helpers, `__aun_startup_init`, `__aun_init_rom`) and unaligned
//! external `.s` modules into indivisible chunks, places aligned external `.s`
//! modules early, and backfills each pre-boundary gap using an exact 0/1
//! knapsack DP (with greedy Best-Fit Decreasing pre-pass for gaps > 1024B).

use crate::ExternalAsm;
use crate::asm::{self, AssemblyInput};
use crate::lir::{self, LirInst, LirItem};
use std::collections::HashMap;
use std::fmt::Write;

#[derive(Debug, Clone)]
struct RelocBlock {
    asm: AssemblyInput,
    size: usize,
    is_external: bool,
}

#[derive(Debug, Clone)]
struct AlignedExt<'a> {
    ext_idx: usize,
    ext: &'a ExternalAsm,
    align: usize,
    prefix_bytes: usize,
}

#[derive(Debug, Clone)]
enum AlignedBlock<'a> {
    Ext(AlignedExt<'a>),
    Lir {
        items: Vec<LirItem>,
        align: usize,
        prefix_bytes: usize,
    },
}

impl AlignedBlock<'_> {
    fn align(&self) -> usize {
        match self {
            Self::Ext(e) => e.align,
            Self::Lir { align, .. } => *align,
        }
    }

    fn prefix_bytes(&self) -> usize {
        match self {
            Self::Ext(e) => e.prefix_bytes,
            Self::Lir { prefix_bytes, .. } => *prefix_bytes,
        }
    }
}

#[derive(Debug, Clone)]
struct LirChunk {
    measurable: bool,
    size: usize,
    /// `(align, prefix_bytes)` of the first `LirItem::Bndry(a)` with `a > 1` in this chunk, if any.
    first_align: Option<(usize, usize)>,
    items: Vec<LirItem>,
}

/// Returns true if `item` terminates fallthrough control flow (or is pure data).
fn is_split_barrier(item: &LirItem) -> bool {
    match item {
        LirItem::DataBytes(_) | LirItem::DataWords(_) => true,
        LirItem::Inst(inst) => matches!(
            inst,
            LirInst::Ret(None)
                | LirInst::Reti
                | LirInst::Retn
                | LirInst::Jp { cond: None, .. }
                | LirInst::Jr { cond: None, .. }
                | LirInst::JpInd(_)
                | LirInst::Halt
        ),
        _ => false,
    }
}

/// Returns true if `lbl` is eligible to start a new independently relocatable chunk.
fn is_splittable_top_label(lbl: &str) -> bool {
    if lir::is_bb_label(lbl) || lir::is_tail_label(lbl) {
        return false;
    }
    // Keep contiguous `*_disp_base` + all `*_disp_*` 3-byte JP stubs together!
    if lbl.contains("_disp_") && !lbl.ends_with("_disp_base") {
        return false;
    }
    true
}

/// Partitions `body_items` into indivisible `(is_measurable, byte_len, items)` chunks.
///
/// Guarantees:
/// - Never splits across fallthrough (only splits after unconditional terminator or data).
/// - Never splits alias label pairs (`_foo:` + `foo:`).
/// - Never splits `*_disp_base` from its contiguous `*_disp_*` slots.
/// - Merges any chunks connected by a relative branch (`jr` / `djnz`) target.
/// - Marks any chunk containing `LirInst::Raw(_)` as non-measurable so it is never
///   used for gap-filling where exact byte length is required.
fn split_lir_into_chunks(body_items: &[LirItem]) -> Vec<LirChunk> {
    if body_items.is_empty() {
        return Vec::new();
    }

    // 1. Initial split at candidate top-level labels or `.bndry N` (`N > 1`) after a barrier.
    let mut raw_chunks: Vec<Vec<LirItem>> = Vec::new();
    let mut cur: Vec<LirItem> = Vec::new();
    let mut cur_bytes = 0usize;
    let mut last_meaningful_was_barrier = false;

    for item in body_items {
        let keep_attached_page_label = matches!(item, LirItem::Label(_))
            && cur_bytes > 0
            && cur_bytes.is_multiple_of(256)
            && cur
                .iter()
                .any(|it| matches!(it, LirItem::Bndry(a) if *a >= 256 && a.is_multiple_of(256)))
            && cur.iter().all(|it| {
                matches!(
                    it,
                    LirItem::Bndry(_)
                        | LirItem::Label(_)
                        | LirItem::DataBytes(_)
                        | LirItem::DataWords(_)
                        | LirItem::Comment(_)
                        | LirItem::Blank
                )
            });
        let starts_new_chunk = cur_bytes > 0
            && last_meaningful_was_barrier
            && !keep_attached_page_label
            && match item {
                LirItem::Label(lbl) => is_splittable_top_label(lbl),
                LirItem::Bndry(align) => *align > 1,
                _ => false,
            };
        if starts_new_chunk {
            raw_chunks.push(std::mem::take(&mut cur));
            cur_bytes = 0;
            last_meaningful_was_barrier = false;
        }

        let blen = item.byte_len();
        if blen > 0 {
            cur_bytes += blen;
            last_meaningful_was_barrier = is_split_barrier(item);
        }
        cur.push(item.clone());
    }
    if !cur.is_empty() {
        raw_chunks.push(cur);
    }

    // 2. Build label -> chunk_idx map (preserving all defining chunks for local labels) and merge
    //    only genuinely adjacent chunks coupled by `jr`/`djnz` targets (max ±128B displacement).
    let mut lbl_to_chunks: HashMap<String, Vec<usize>> = HashMap::new();
    let chunk_byte_lens: Vec<usize> = raw_chunks
        .iter()
        .map(|c| c.iter().map(LirItem::byte_len).sum())
        .collect();
    let mut chunk_offsets: Vec<usize> = Vec::with_capacity(raw_chunks.len() + 1);
    let mut acc_off = 0usize;
    for &len in &chunk_byte_lens {
        chunk_offsets.push(acc_off);
        acc_off += len;
    }
    chunk_offsets.push(acc_off);

    for (ci, chunk) in raw_chunks.iter().enumerate() {
        for item in chunk {
            if let LirItem::Label(lbl) = item {
                lbl_to_chunks.entry(lbl.clone()).or_default().push(ci);
            }
        }
    }

    let n = raw_chunks.len();
    let mut merge_end: Vec<usize> = (0..n).collect();
    for (ci, chunk) in raw_chunks.iter().enumerate() {
        for item in chunk {
            let target = match item {
                LirItem::Inst(LirInst::Jr { target, .. })
                | LirItem::Inst(LirInst::Djnz(target)) => Some(target.as_str()),
                _ => None,
            };
            if let Some(tgt) = target
                && let Some(def_chunks) = lbl_to_chunks.get(tgt)
            {
                // If the target label is defined in the same chunk, no cross-chunk merge is needed
                // (prevents duplicate local labels like `1$` from merging distant chunks, #442).
                if def_chunks.contains(&ci) {
                    continue;
                }
                // Pick the nearest defining chunk within Z80 `jr`/`djnz` range (~140B slack).
                let ci_off = chunk_offsets[ci];
                if let Some(&ti) = def_chunks
                    .iter()
                    .min_by_key(|&&cand| chunk_offsets[cand].abs_diff(ci_off))
                {
                    let lo = ci.min(ti);
                    let hi = ci.max(ti);
                    let span_bytes = chunk_offsets[hi].saturating_sub(chunk_offsets[lo + 1]);
                    if span_bytes <= 140 && merge_end[lo] < hi {
                        merge_end[lo] = hi;
                    }
                }
            }
        }
    }

    // Flatten overlapping [lo..=hi] merge intervals into final chunks.
    let mut final_chunks: Vec<LirChunk> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let mut end = merge_end[i];
        let mut j = i + 1;
        while j <= end {
            if merge_end[j] > end {
                end = merge_end[j];
            }
            j += 1;
        }
        let mut merged = Vec::new();
        for c in raw_chunks.iter().take(end + 1).skip(i) {
            merged.extend_from_slice(c);
        }
        let has_raw = merged
            .iter()
            .any(|it| matches!(it, LirItem::Inst(LirInst::Raw(_))));
        let mut first_align: Option<(usize, usize)> = None;
        let mut prefix = 0usize;
        for it in &merged {
            if first_align.is_none() {
                if let LirItem::Bndry(a) = it
                    && *a > 1
                {
                    first_align = Some((*a as usize, prefix));
                } else {
                    prefix += it.byte_len();
                }
            }
        }
        let total_len: usize = merged.iter().map(LirItem::byte_len).sum();
        final_chunks.push(LirChunk {
            measurable: !has_raw && total_len > 0,
            size: total_len,
            first_align,
            items: merged,
        });
        i = end + 1;
    }

    final_chunks
}

/// Selects a deterministic subset of unused relocatable blocks whose total byte
/// length is `<= gap`, maximizing total filled bytes (minimizing leftover padding).
fn select_gap_fillers(pool: &[RelocBlock], used: &[bool], mut gap: usize) -> Vec<usize> {
    if gap == 0 {
        return Vec::new();
    }

    let mut chosen: Vec<usize> = Vec::new();
    let mut temp_used = used.to_vec();

    // For large gaps (> 1024B), greedily pick largest fitting blocks until gap <= 1024.
    const DP_LIMIT: usize = 1024;
    while gap > DP_LIMIT {
        let best = pool
            .iter()
            .enumerate()
            .filter(|&(i, b)| !temp_used[i] && b.size > 0 && b.size <= gap)
            .max_by(|(i1, b1), (i2, b2)| b1.size.cmp(&b2.size).then_with(|| i2.cmp(i1)))
            .map(|(i, _)| i);
        let Some(idx) = best else {
            break;
        };
        temp_used[idx] = true;
        gap -= pool[idx].size;
        chosen.push(idx);
    }

    if gap == 0 || gap > DP_LIMIT {
        return chosen;
    }

    // Exact 0/1 Knapsack DP for `gap <= 1024`:
    // `parent[w] = Some((prev_w, block_idx))` if exact sum `w` is reachable.
    let mut reachable = vec![false; gap + 1];
    let mut parent: Vec<Option<(usize, usize)>> = vec![None; gap + 1];
    reachable[0] = true;
    let mut max_w = 0usize;

    for (i, blk) in pool.iter().enumerate() {
        if temp_used[i] || blk.size == 0 || blk.size > gap {
            continue;
        }
        let sz = blk.size;
        let upper = max_w.min(gap - sz);
        for w in (0..=upper).rev() {
            if reachable[w] && !reachable[w + sz] {
                reachable[w + sz] = true;
                parent[w + sz] = Some((w, i));
                if w + sz > max_w {
                    max_w = w + sz;
                }
            }
        }
        if max_w == gap {
            break;
        }
    }

    let mut dp_chosen = Vec::new();
    let mut cur_w = max_w;
    while cur_w > 0 {
        if let Some((prev_w, idx)) = parent[cur_w] {
            dp_chosen.push(idx);
            cur_w = prev_w;
        } else {
            break;
        }
    }
    dp_chosen.reverse();
    chosen.extend(dp_chosen);
    chosen
}

fn format_ext_block(ext_idx: usize, ext: &ExternalAsm) -> AssemblyInput {
    let mut s = String::new();
    let _ = writeln!(s, "\n        .area _CODE\n; @aun:ext_begin {ext_idx}");
    s.push_str(&ext.source);
    if !s.ends_with('\n') {
        s.push('\n');
    }
    s.push_str("; @aun:ext_end\n");
    AssemblyInput::external(&s)
}

/// Packs relocatable Resident code/data blocks around `.bndry`/`.align` external
/// `.s` modules to minimize alignment padding.
///
/// `listing` is `None` when no `resident_others` module contains a `_CODE` `.bndry`/`.align`,
/// or when a PC cannot be statically measured; the caller then uses the standard linear
/// layout. Every case that costs an aligned module its backfill is reported in `warnings`.
#[cfg(test)]
pub fn pack_resident_sections(
    code_origin: u16,
    startup_asm: &AssemblyInput,
    body_items: &[LirItem],
    init_bytes: &[u8],
    resident_others: &[(usize, &ExternalAsm)],
) -> PackOutcome {
    pack_resident_sections_with_im2(
        code_origin,
        startup_asm,
        body_items,
        init_bytes,
        resident_others,
        asm::BssInitMode::None,
        None,
    )
}

pub fn pack_resident_sections_with_im2(
    code_origin: u16,
    startup_asm: &AssemblyInput,
    body_items: &[LirItem],
    init_bytes: &[u8],
    resident_others: &[(usize, &ExternalAsm)],
    bss_mode: asm::BssInitMode,
    im2_setup: Option<(u16, Option<u16>)>,
) -> PackOutcome {
    let mut warnings = Vec::new();
    let listing = pack_listing(
        code_origin,
        startup_asm,
        body_items,
        init_bytes,
        resident_others,
        bss_mode,
        im2_setup,
        &mut warnings,
    );
    PackOutcome { listing, warnings }
}

#[derive(Debug, Default)]
pub struct PackOutcome {
    pub listing: Option<AssemblyInput>,
    pub warnings: Vec<String>,
}

/// True if the source text has an alignment directive, for modules that cannot be measured.
fn mentions_alignment(src: &str) -> bool {
    src.lines().any(|line| {
        let code = line.split(';').next().unwrap_or("").trim_start();
        code.starts_with(".bndry") || code.starts_with(".align")
    })
}

#[allow(clippy::too_many_arguments)]
fn pack_listing(
    code_origin: u16,
    startup_asm: &AssemblyInput,
    body_items: &[LirItem],
    init_bytes: &[u8],
    resident_others: &[(usize, &ExternalAsm)],
    bss_mode: asm::BssInitMode,
    im2_setup: Option<(u16, Option<u16>)>,
    warnings: &mut Vec<String>,
) -> Option<AssemblyInput> {
    // Check whether any resident external module or Aun LIR chunk has an alignment > 1.
    let mut aligned_blocks: Vec<AlignedBlock<'_>> = Vec::new();
    let mut reloc_pool: Vec<RelocBlock> = Vec::new();
    let mut unmeasured_tail: Vec<AssemblyInput> = Vec::new();

    for &(ei, ext) in resident_others {
        if let Some(prof) = asm::measure_code_profile(&ext.source, code_origin)
            && !prof.has_org
        {
            if let Some(align) = prof.first_align {
                aligned_blocks.push(AlignedBlock::Ext(AlignedExt {
                    ext_idx: ei,
                    ext,
                    align,
                    prefix_bytes: prof.prefix_bytes,
                }));
            } else {
                reloc_pool.push(RelocBlock {
                    asm: format_ext_block(ei, ext),
                    size: prof.prefix_bytes,
                    is_external: true,
                });
            }
        } else {
            if mentions_alignment(&ext.source) {
                warnings.push(format!(
                    "alignment gap backfill: `{}` stays at its linear position because it uses \
                     `.org` or cannot be measured",
                    ext.name
                ));
            }
            unmeasured_tail.push(format_ext_block(ei, ext));
        }
    }

    let has_lir_bndry = body_items
        .iter()
        .any(|it| matches!(it, LirItem::Bndry(a) if *a > 1));
    if aligned_blocks.is_empty() && !has_lir_bndry {
        return None;
    }

    let Some(startup_end) = asm::measure_input_advance(startup_asm, code_origin) else {
        warnings.push(
            "alignment gap backfill skipped: the end of the startup assembly cannot be \
             determined statically"
                .to_string(),
        );
        return None;
    };
    let mut cur_pc = startup_end as usize;

    // Partition Aun LIR body into indivisible relocatable or aligned chunks.
    let chunks = split_lir_into_chunks(body_items);
    for chunk in chunks {
        if let Some((align, prefix_bytes)) = chunk.first_align
            && chunk.measurable
        {
            aligned_blocks.push(AlignedBlock::Lir {
                items: chunk.items,
                align,
                prefix_bytes,
            });
            continue;
        }
        let mut formatted = AssemblyInput::new();
        formatted.push_items(&chunk.items);
        if chunk.measurable && chunk.first_align.is_none() {
            reloc_pool.push(RelocBlock {
                asm: formatted,
                size: chunk.size,
                is_external: false,
            });
        } else {
            let mut block = AssemblyInput::new();
            block.push_code_area();
            block.append(&formatted);
            unmeasured_tail.push(block);
        }
    }

    if aligned_blocks.is_empty() {
        if has_lir_bndry {
            warnings.push(
                "alignment gap backfill skipped: aligned Aun LIR chunk(s) could not be isolated \
                 as measurable blocks"
                    .to_string(),
            );
        }
        return None;
    }

    // Add `__aun_startup_init` and `__aun_init_rom` to the relocatable pool.
    {
        let init_fn =
            asm::startup_initializer_with_im2(!init_bytes.is_empty(), bss_mode, im2_setup);
        let init_fn_size =
            asm::startup_initializer_size(!init_bytes.is_empty(), bss_mode, im2_setup);
        reloc_pool.push(RelocBlock {
            asm: init_fn,
            size: init_fn_size,
            is_external: false,
        });
    }
    if !init_bytes.is_empty() {
        let rom = asm::initializer_rom(init_bytes);
        reloc_pool.push(RelocBlock {
            asm: rom,
            size: init_bytes.len(),
            is_external: false,
        });
    }

    // Place largest-alignment blocks first (stable sort preserves original order on ties).
    aligned_blocks.sort_by_key(|b| std::cmp::Reverse(b.align()));

    let mut used = vec![false; reloc_pool.len()];
    let mut out = AssemblyInput::new();
    let mut need_code_area = true;

    let emit_reloc = |out: &mut AssemblyInput, blk: &RelocBlock, need_code_area: &mut bool| {
        if blk.is_external {
            out.append(&blk.asm);
            *need_code_area = true;
        } else {
            if *need_code_area {
                out.push_code_area();
                *need_code_area = false;
            }
            out.append(&blk.asm);
        }
    };

    for ablock in &aligned_blocks {
        let pre_align_pc = cur_pc + ablock.prefix_bytes();
        let rem = pre_align_pc % ablock.align();
        let gap = if rem == 0 { 0 } else { ablock.align() - rem };

        let fillers = select_gap_fillers(&reloc_pool, &used, gap);
        for idx in fillers {
            used[idx] = true;
            emit_reloc(&mut out, &reloc_pool[idx], &mut need_code_area);
            cur_pc += reloc_pool[idx].size;
        }

        match ablock {
            AlignedBlock::Ext(aext) => {
                out.append(&format_ext_block(aext.ext_idx, aext.ext));
                need_code_area = true;
                let Some(end) = asm::measure_code_advance(&aext.ext.source, cur_pc as u16) else {
                    warnings.push(format!(
                        "alignment gap backfill skipped: the size of `{}` cannot be determined",
                        aext.ext.name
                    ));
                    return None;
                };
                cur_pc = end as usize;
            }
            AlignedBlock::Lir { items, .. } => {
                if need_code_area {
                    out.push_code_area();
                    need_code_area = false;
                }
                let mut tmp = AssemblyInput::new();
                tmp.push_items(items);
                let Some(end) = asm::measure_input_advance(&tmp, cur_pc as u16) else {
                    warnings.push(
                        "alignment gap backfill skipped: aligned Aun section size cannot be \
                         determined"
                            .to_string(),
                    );
                    return None;
                };
                out.append(&tmp);
                cur_pc = end as usize;
            }
        }
    }

    // Emit remaining relocatable blocks in deterministic order.
    for (i, blk) in reloc_pool.iter().enumerate() {
        if !used[i] {
            emit_reloc(&mut out, blk, &mut need_code_area);
        }
    }

    // Emit any non-measurable / `.org`-bearing blocks last.
    for blk in unmeasured_tail {
        out.append(&blk);
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ext(name: &str, source: &str) -> ExternalAsm {
        ExternalAsm {
            name: name.to_string(),
            source: source.to_string(),
            owner_state: None,
            is_startup: false,
        }
    }

    #[test]
    fn reports_why_an_aligned_module_gets_no_backfill() {
        let body = lir::parse_zilog_to_lir("main:\n    ret\n");
        let lut = ext(
            "lut.s",
            "    .area _CODE\n    .bndry 256\n_lut:\n    .ds 16\n",
        );
        let packed = pack_resident_sections(
            0x0100,
            &AssemblyInput::external("    jp main\n"),
            &body,
            &[],
            &[(0, &lut)],
        );
        assert!(
            packed.listing.is_some() && packed.warnings.is_empty(),
            "{packed:?}"
        );

        // The aligned module itself is placed absolutely.
        let fixed = ext(
            "fixed.s",
            "    .org 0x4000\n    .bndry 256\n_t:\n    .ds 4\n",
        );
        let packed = pack_resident_sections(
            0x0100,
            &AssemblyInput::external("    jp main\n"),
            &body,
            &[],
            &[(0, &fixed)],
        );
        assert!(packed.listing.is_none());
        assert!(
            packed.warnings.iter().any(|w| w.contains("fixed.s")),
            "{packed:?}"
        );

        // The startup ends at an address nothing here can evaluate.
        let packed = pack_resident_sections(
            0x0100,
            &AssemblyInput::external("    .org ELSEWHERE\n"),
            &body,
            &[],
            &[(0, &lut)],
        );
        assert!(packed.listing.is_none());
        assert!(
            packed.warnings.iter().any(|w| w.contains("startup")),
            "{packed:?}"
        );
    }

    #[test]
    fn knapsack_dp_finds_exact_zero_pad_subset() {
        // Greedy would pick 60 + 30 = 90 (10B waste), whereas DP finds 60 + 40 = 100 (0B waste).
        let mk = |size| RelocBlock {
            asm: AssemblyInput::new(),
            size,
            is_external: false,
        };
        let pool = vec![mk(60), mk(45), mk(40), mk(30)];
        let used = vec![false; 4];
        let chosen = select_gap_fillers(&pool, &used, 100);
        let filled: usize = chosen.iter().map(|&i| pool[i].size).sum();
        assert_eq!(filled, 100);
    }

    #[test]
    fn chunk_splitter_preserves_fallthrough_jr_and_disp_base() {
        let src = "\
__aun_mul_a_10:
    add a, a
__aun_mul_a_5:
    add a, a
    ret

fn_a:
    jr fn_a_mid
    nop
fn_a_mid:
    ret

Game_disp_base:
Game_disp_a:
    jp h1
Game_disp_b:
    jp h2

fn_b:
    xor a
    ret
";
        let items = lir::parse_zilog_to_lir(src);
        let chunks = split_lir_into_chunks(&items);
        // Should be exactly 4 indivisible chunks:
        // 1. __aun_mul_a_10 + __aun_mul_a_5 (fallthrough)
        // 2. fn_a + fn_a_mid (connected by jr)
        // 3. Game_disp_base + Game_disp_a + Game_disp_b (contiguous SMC table)
        // 4. fn_b
        assert_eq!(chunks.len(), 4, "chunks: {chunks:#?}");
        assert!(chunks.iter().all(|c| c.measurable));
        assert_eq!(chunks[2].size, 6); // 2 * 3B JP
    }

    #[test]
    fn issue436_backfills_aun_lir_bndry_256_gap_with_small_functions() {
        // Startup is 3 bytes at 0x0100 -> PC = 0x0103, leaving 253 bytes before 0x0200.
        // Without backfilling Aun `LirItem::Bndry(256)`, `_QSQ_LO0` would incur 253 bytes of dead pad.
        // With backfilling, small unaligned functions/data fill the gap so pad drops dramatically.
        let body = vec![
            // A 256B-aligned Aun LUT placed first in body_items:
            LirItem::Bndry(256),
            LirItem::Label("_QSQ_LO0".to_string()),
            LirItem::DataBytes(vec![0x11; 32]),
            // Follow with unaligned small functions/data totaling 252 bytes (+ 1B __aun_startup_init = 253B exact!):
            LirItem::Label("_fn_fill_a".to_string()),
            LirItem::DataBytes(vec![0xAA; 128]),
            LirItem::Label("_fn_fill_b".to_string()),
            LirItem::DataBytes(vec![0xBB; 124]),
        ];

        let startup = AssemblyInput::external("    jp _fn_fill_a\n");
        let packed = pack_resident_sections(0x0100, &startup, &body, &[], &[]);
        assert!(
            packed.listing.is_some() && packed.warnings.is_empty(),
            "expected Aun LIR `.bndry 256` packing to succeed: {packed:?}"
        );

        let mut full = startup.clone();
        full.append(packed.listing.as_ref().unwrap());
        let out = asm::assemble_input(&full, 0x0100, 0xC000, &std::collections::HashSet::new())
            .expect("assemble packed");
        assert_eq!(
            out.symbols.get("_QSQ_LO0").copied(),
            Some(0x0200),
            "_QSQ_LO0 must be 256-byte aligned"
        );
        assert!(
            out.alignment_pads.is_empty(),
            "issue #436: expected 0 bytes of alignment padding, got {:?}",
            out.alignment_pads
        );
    }

    #[test]
    fn issue442_duplicate_local_label_across_bndry256_does_not_merge_aligned_lut() {
        // An early function with inline asm (`Raw`) + local label `1$` and a late helper also
        // defining `1$` must NOT merge the intervening `#[align(256)]` LUT into a non-measurable chunk.
        let body = vec![
            LirItem::Label("_early_asm_fn".to_string()),
            LirItem::Inst(LirInst::Raw("nop".to_string())),
            LirItem::Label("1$".to_string()),
            LirItem::Inst(LirInst::Jr {
                cond: Some(crate::lir::Cond::NZ),
                target: "1$".to_string(),
            }),
            LirItem::Inst(LirInst::Ret(None)),
            LirItem::Label("DEBUG_FPS_ATTR".to_string()),
            LirItem::DataBytes(vec![0x88, 0x48]),
            LirItem::Blank,
            LirItem::Bndry(256),
            LirItem::Label("_QSQ_LO0".to_string()),
            LirItem::DataBytes(vec![0x11; 256]),
            LirItem::Label("_late_helper".to_string()),
            LirItem::Label("1$".to_string()),
            LirItem::Inst(LirInst::Jr {
                cond: Some(crate::lir::Cond::NZ),
                target: "1$".to_string(),
            }),
            LirItem::Inst(LirInst::Ret(None)),
            LirItem::Label("_filler".to_string()),
            LirItem::DataBytes(vec![0xAA; 200]),
        ];
        let startup = AssemblyInput::external("    jp _early_asm_fn\n");
        let packed = pack_resident_sections(0x0100, &startup, &body, &[], &[]);
        assert!(
            packed.listing.is_some() && packed.warnings.is_empty(),
            "issue #442: expected _QSQ_LO0 to be packed despite duplicate `1$` labels: {packed:?}"
        );
        let mut full = startup.clone();
        full.append(packed.listing.as_ref().unwrap());
        let out = asm::assemble_input(&full, 0x0100, 0xC000, &std::collections::HashSet::new())
            .expect("assemble packed");
        assert_eq!(out.symbols.get("_QSQ_LO0").copied(), Some(0x0200));
        let total_pad: usize = out.alignment_pads.iter().map(|&(_, p)| p as usize).sum();
        assert!(
            total_pad < 60,
            "issue #442: expected filler to backfill most of 253B gap, got {total_pad}B pad"
        );
    }
}
