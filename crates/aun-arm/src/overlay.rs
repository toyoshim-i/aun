//! ARM overlays share a VMA per machine. Their distinct, word-aligned
//! flash images are part of the normal BIN, UF2 and ELF load image.
use crate::layout::CodeSpace;
use aun_ir::{IrProgram, IrType};
#[derive(Debug, Clone)]
pub(crate) struct Image {
    pub machine: u32,
    pub state: u8,
    pub name: String,
    pub space: u8,
    pub hook: u32,
}
#[derive(Default, Debug, Clone)]
pub(crate) struct Plan {
    pub images: Vec<Image>,
    pub functions: Vec<Option<usize>>,
}
impl Plan {
    pub fn build(
        p: &IrProgram,
        graph: &[Vec<usize>],
        space: Option<&str>,
        placement: &mut [CodeSpace],
    ) -> Result<Self, String> {
        let mut plan = Self {
            functions: vec![None; p.functions.len()],
            ..Self::default()
        };
        if !p
            .machines
            .iter()
            .any(|m| m.states.iter().any(|s| s.swap_boundary))
        {
            return Ok(plan);
        }
        let target = p
            .target
            .as_ref()
            .ok_or("ARM swap_boundary requires a target")?;
        let space = space.ok_or("ARM swap_boundary requires an sram_code space")?;
        let sid = target
            .all_space_names()
            .iter()
            .position(|s| s.0 == space)
            .ok_or("unknown SRAM space")?;
        let hook = p
            .functions
            .iter()
            .find(|f| Some(&f.name) == target.on_swap_fn.as_ref() && !f.blocks.is_empty())
            .ok_or("ARM swap_boundary requires an on_swap handler")?;
        let valid_slice = match hook.locals.first().map(|local| &local.ty) {
            Some(
                IrType::ConstSlice(elem)
                | IrType::Slice {
                    mutable: false,
                    elem,
                },
            ) => {
                matches!(elem.as_ref(), IrType::Struct(id) if {
                    let ty = &p.structs[*id as usize];
                    ty.name == "LoadOp" && ty.size == 6
                })
            }
            _ => false,
        };
        if hook.is_reentrant || hook.param_count != 1 || hook.ret_ty != IrType::Unit || !valid_slice
        {
            return Err("ARM on_swap must be a non-reentrant fn(&const [LoadOp])".into());
        }
        for m in &p.machines {
            for s in m.states.iter().filter(|s| s.swap_boundary) {
                if s.code_space.as_deref() != Some(space)
                    || !s.extra_code_spaces.is_empty()
                    || s.parent.and_then(|id| m.enclosing_boundary(id)).is_some()
                {
                    return Err(format!(
                        "ARM requires non-nested #[swap_boundary({space})] on {}::{}",
                        m.name, s.name
                    ));
                }
                if plan.images.len() >= 256 {
                    return Err("ARM overlay blob_id exceeds u8".into());
                }
                plan.images.push(Image {
                    machine: m.id,
                    state: s.id,
                    name: format!("__aun_overlay_m{}_s{}", m.id, s.id),
                    space: sid.try_into().map_err(|_| "overlay space ID exceeds u8")?,
                    hook: hook.id,
                });
            }
        }
        for (i, owner) in aun_ir::inline::overlay_owners(p, graph)
            .into_iter()
            .enumerate()
        {
            if let Some(key) = owner
                && let Some(index) = plan
                    .images
                    .iter()
                    .position(|im| (im.machine, im.state) == key)
                && p.functions[i].space.as_deref().is_none_or(|sp| sp == space)
            {
                plan.functions[i] = Some(index);
                placement[i] = CodeSpace::Sram(0);
            }
        }
        Ok(plan)
    }
}
