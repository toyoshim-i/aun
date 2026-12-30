//! `--memory-report` for MCS-51: region usage, globals, call-tree frames, and code sizes.
use crate::codegen::fn_label;
use crate::layout::{Mcs51Layout, PtrSpace, SlotRegion};
use aun_ir::IrProgram;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;

/// Entries shown per list unless the full report is requested.
const TOP_ENTRIES: usize = 12;

/// Distinct bytes used in each RAM region.
#[derive(Debug, Clone, Default)]
struct RegionBytes {
    data: BTreeSet<u16>,
    idata: BTreeSet<u16>,
    xdata: BTreeSet<u16>,
}

impl RegionBytes {
    fn add(&mut self, loc: SlotRegion, size: u16) {
        let (set, start) = match loc {
            SlotRegion::Data(a) => (&mut self.data, u16::from(a)),
            SlotRegion::IData(a) => (&mut self.idata, u16::from(a)),
            SlotRegion::XData(a) => (&mut self.xdata, a),
        };
        set.extend((0..size).map(|i| start.saturating_add(i)));
    }

    fn merge(&mut self, other: &Self) {
        self.data.extend(&other.data);
        self.idata.extend(&other.idata);
        self.xdata.extend(&other.xdata);
    }

    fn sizes(&self) -> FrameSize {
        FrameSize {
            data: self.data.len(),
            idata: self.idata.len(),
            xdata: self.xdata.len(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FrameSize {
    pub data: usize,
    pub idata: usize,
    pub xdata: usize,
}

#[derive(Debug, Clone)]
pub struct GlobalEntry {
    pub name: String,
    pub space: &'static str,
    /// `None` for ROM constants, which are placed by label.
    pub addr: Option<u16>,
    pub bytes: u16,
}

/// Static frames of the functions reachable from main or from one ISR priority.
#[derive(Debug, Clone)]
pub struct TreeEntry {
    pub name: String,
    /// Bytes after sharing storage between functions that are never active together.
    pub total: FrameSize,
    pub functions: Vec<(String, FrameSize)>,
}

#[derive(Debug, Clone, Default)]
pub struct MemoryReport {
    pub code_bytes: usize,
    pub code_limit: u16,
    pub data: (usize, usize),
    pub idata_frames: usize,
    pub stack_bytes: u16,
    pub stack_free: u16,
    pub sp_init: u8,
    pub xdata: (usize, usize),
    /// Unused XData as inclusive address ranges.
    pub xdata_gaps: Vec<(u16, u16)>,
    pub globals: Vec<GlobalEntry>,
    pub trees: Vec<TreeEntry>,
    pub code: Vec<(String, u16)>,
    pub budget_errors: Vec<String>,
}

impl MemoryReport {
    pub(crate) fn new(
        program: &IrProgram,
        layout: &Mcs51Layout,
        symbols: &HashMap<String, u16>,
        code_bytes: usize,
    ) -> Self {
        let mut frames: HashMap<u32, RegionBytes> = HashMap::new();
        for f in &program.functions {
            let frame = frames.entry(f.id).or_default();
            for l in &f.locals {
                if let Some(&loc) = layout.slot_locs.get(&(f.id, l.id)) {
                    frame.add(loc, program.type_size(&l.ty).max(1));
                }
            }
            // Values without backing storage have size zero.
            for (v, size) in crate::layout::val_byte_sizes(program, f)
                .into_iter()
                .enumerate()
            {
                if let Some(&loc) = layout.val_locs.get(&(f.id, v as u32)) {
                    frame.add(loc, size);
                }
            }
        }
        for (&(fid, _), &loc) in &layout.slot_ptr_tags {
            frames.entry(fid).or_default().add(loc, 1);
        }
        for (&(fid, _), &loc) in &layout.val_ptr_tags {
            frames.entry(fid).or_default().add(loc, 1);
        }

        let mut used = RegionBytes::default();
        let mut trees = Vec::new();
        for (prio, members) in &layout.trees {
            let mut total = RegionBytes::default();
            let mut functions = Vec::new();
            for &fid in members {
                let frame = &frames[&(fid as u32)];
                total.merge(frame);
                let size = frame.sizes();
                if size != FrameSize::default() {
                    functions.push((program.functions[fid].name.clone(), size));
                }
            }
            functions.sort_by(|a, b| {
                let key = |s: &FrameSize| (s.data + s.idata, s.xdata);
                key(&b.1).cmp(&key(&a.1)).then_with(|| a.0.cmp(&b.0))
            });
            used.merge(&total);
            trees.push(TreeEntry {
                name: prio.map_or_else(|| "Main".to_string(), |p| format!("ISR priority {p}")),
                total: total.sizes(),
                functions,
            });
        }

        let mut globals = Vec::new();
        for ga in &layout.globals {
            let g = &program.globals[ga.global_id as usize];
            if g.is_extern {
                continue;
            }
            let space = match ga.space {
                PtrSpace::Data => {
                    used.add(SlotRegion::Data(ga.addr as u8), ga.size);
                    "Data"
                }
                PtrSpace::IData => {
                    used.add(SlotRegion::IData(ga.addr as u8), ga.size);
                    "IData"
                }
                PtrSpace::XData | PtrSpace::Mixed => {
                    used.add(SlotRegion::XData(ga.addr), ga.size);
                    "XData"
                }
                PtrSpace::Code => "Code",
            };
            globals.push(GlobalEntry {
                name: g.name.clone(),
                space,
                addr: (ga.rom_label.is_none()).then_some(ga.addr),
                bytes: ga.size,
            });
        }
        globals.sort_by(|a, b| {
            a.space
                .cmp(b.space)
                .then(b.bytes.cmp(&a.bytes))
                .then_with(|| a.name.cmp(&b.name))
        });

        // Fixed-address MMIO outside the default XData space is not RAM.
        let xdata: Vec<u16> = used
            .xdata
            .iter()
            .copied()
            .filter(|&a| a >= layout.xdata_start)
            .collect();
        let in_range = xdata.iter().filter(|&&a| a <= layout.xdata_limit).count();
        let mut xdata_gaps = Vec::new();
        let mut next = u32::from(layout.xdata_start);
        let end = u32::from(layout.xdata_limit) + 1;
        for a in xdata.iter().map(|&a| u32::from(a)).chain([end]) {
            let a = a.min(end);
            if a > next {
                xdata_gaps.push((next as u16, (a - 1) as u16));
            }
            next = next.max(a + 1);
        }

        let mut budget_errors = layout.budget_errors.clone();
        let code_limit = usize::from(layout.code_end) + 1;
        if code_bytes > code_limit {
            budget_errors.push(format!(
                "MCS-51 Code ROM overflow: {} bytes beyond limit 0x{:04X}",
                code_bytes - code_limit,
                layout.code_end
            ));
        }

        Self {
            code_bytes,
            code_limit: layout.code_end,
            data: (
                used.data.len(),
                usize::from(layout.data_limit) + 1 - usize::from(layout.data_start),
            ),
            idata_frames: used.idata.len(),
            stack_bytes: layout.max_stack_bytes,
            stack_free: layout
                .idata_range
                .1
                .saturating_sub(u16::from(layout.sp_init)),
            sp_init: layout.sp_init,
            xdata: (
                in_range,
                usize::from(layout.xdata_limit) + 1 - usize::from(layout.xdata_start),
            ),
            xdata_gaps,
            globals,
            trees,
            code: code_sizes(program, symbols, code_bytes),
            budget_errors,
        }
    }

    pub fn format(&self, full: bool) -> String {
        let mut out = String::new();
        let limit = if full { usize::MAX } else { TOP_ENTRIES };
        let _ = writeln!(out, "=== Aun Memory Report (MCS-51) ===");
        let _ = writeln!(
            out,
            "Code:  {} B (limit 0x{:04X})",
            self.code_bytes, self.code_limit
        );
        let _ = writeln!(out, "Data:  {} / {} B", self.data.0, self.data.1);
        let _ = writeln!(out, "IData: {} B of frames", self.idata_frames);
        let _ = writeln!(
            out,
            "Stack: {} B worst case, {} B available above SP=0x{:02X}",
            self.stack_bytes, self.stack_free, self.sp_init
        );
        let _ = writeln!(out, "XData: {} / {} B", self.xdata.0, self.xdata.1);
        let free: Vec<String> = self
            .xdata_gaps
            .iter()
            .map(|(a, b)| {
                format!(
                    "0x{a:04X}..0x{b:04X} ({} B)",
                    u32::from(*b) - u32::from(*a) + 1
                )
            })
            .collect();
        if !free.is_empty() {
            let _ = writeln!(out, "  Free: {}", free.join(", "));
        }

        let _ = writeln!(out, "Globals:");
        for space in ["Data", "IData", "XData", "Code"] {
            let list: Vec<_> = self.globals.iter().filter(|g| g.space == space).collect();
            for g in list.iter().take(limit) {
                let addr = g
                    .addr
                    .map_or_else(|| "ROM".to_string(), |a| format!("0x{a:04X}"));
                let _ = writeln!(out, "  {:>6} B  {space:<5} {addr:<6}  {}", g.bytes, g.name);
            }
            write_omitted(&mut out, list.len(), limit);
        }

        for t in &self.trees {
            let _ = writeln!(
                out,
                "Frames, {}: Data {} B, IData {} B, XData {} B",
                t.name, t.total.data, t.total.idata, t.total.xdata
            );
            for (name, s) in t.functions.iter().take(limit) {
                let _ = writeln!(
                    out,
                    "  Data {:>3}  IData {:>3}  XData {:>4}  {name}",
                    s.data, s.idata, s.xdata
                );
            }
            write_omitted(&mut out, t.functions.len(), limit);
        }

        let _ = writeln!(out, "Functions by code size:");
        for (name, bytes) in self.code.iter().take(limit) {
            let _ = writeln!(out, "  {bytes:>6} B  {name}");
        }
        write_omitted(&mut out, self.code.len(), limit);
        out
    }
}

fn write_omitted(out: &mut String, len: usize, limit: usize) {
    if len > limit {
        let _ = writeln!(out, "  ... {} more (`--memory-report=full`)", len - limit);
    }
}

/// Function sizes from label distances; blocks and local labels belong to their function.
fn code_sizes(
    program: &IrProgram,
    symbols: &HashMap<String, u16>,
    code_bytes: usize,
) -> Vec<(String, u16)> {
    let mut names: HashMap<String, &str> = HashMap::new();
    for f in &program.functions {
        names.insert(fn_label(program, f.id), &f.name);
    }
    // Runtime helpers and ROM tables start with `__aun_`.
    let mut starts: Vec<(u16, &str)> = symbols
        .iter()
        .filter_map(|(sym, &addr)| {
            names
                .get(sym)
                .copied()
                .or_else(|| sym.starts_with("__aun_").then_some(sym.as_str()))
                .map(|name| (addr, name))
        })
        .collect();
    starts.sort_unstable();
    let mut sizes = Vec::new();
    for (i, &(addr, name)) in starts.iter().enumerate() {
        let end = starts[i + 1..]
            .iter()
            .map(|s| usize::from(s.0))
            .find(|&a| a > usize::from(addr))
            .unwrap_or(code_bytes);
        let bytes = end.saturating_sub(usize::from(addr)) as u16;
        if bytes > 0 && !name.starts_with("__aun_") {
            sizes.push((name.to_string(), bytes));
        }
    }
    sizes.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    sizes
}
