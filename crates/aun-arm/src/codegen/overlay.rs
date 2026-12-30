use super::*;

impl Codegen<'_> {
    pub(super) fn emit_overlays(&mut self) -> Result<(), String> {
        for (idx, image) in self.layout.overlays.images.iter().enumerate() {
            let n = &image.name;
            // This header doubles as a cache tag. The reset code clears it
            // so the first dispatch also works without an explicit transition.
            writeln!(
                self.asm,
                ".sram_overlay {} {n}\n    .word {n}_lma",
                image.machine
            )
            .unwrap();
            for (fid, &owner) in self.layout.overlays.functions.iter().enumerate() {
                let f = &self.program.functions[fid];
                if owner == Some(idx) && !f.is_test && !f.blocks.is_empty() {
                    self.emit_function(fid as u32)?;
                }
            }
            writeln!(
                self.asm,
                ".end_sram_code\n{n}_op:\n    .byte {idx}, {}\n    .hword {n}_offset, {n}_size",
                image.space
            )
            .unwrap();
            writeln!(self.asm, ".align 4\n{n}_load:").unwrap();
            self.emit_mov_sym("r0", &format!("{n}_lma"));
            self.emit_mov_sym("r1", &format!("{n}_vma"));
            writeln!(
                self.asm,
                "    ldr r2, [r1, #0]\n    cmp r2, r0\n    beq {n}_done"
            )
            .unwrap();
            self.emit_mov_sym("r2", &format!("{n}_end"));
            writeln!(
                self.asm,
                "{n}_copy:
    ldr r3, [r0, #0]
    str r3, [r1, #0]
    add r0, r0, #4
    add r1, r1, #4
    cmp r1, r2
    blo {n}_copy
    dsb
    isb
{n}_done:
    bx lr"
            )
            .unwrap();
        }
        Ok(())
    }

    /// Loads the image holding `func` if it is an `on_exit` hook. Transitions call it from
    /// functions that may be resident, after another machine instance replaced the image.
    pub(super) fn ensure_exit_hook_image(&mut self, space: CodeSpace, func: u32) {
        let owner = self.program.functions[func as usize].owner_state;
        if let Some((mid, state)) = owner
            && self.program.machines[mid as usize].states[state as usize].on_exit == Some(func)
        {
            self.ensure_image(space, mid, state, false);
        }
    }

    pub(super) fn ensure_image(&mut self, space: CodeSpace, mid: u32, state: u8, notify: bool) {
        let Some(boundary) = self.program.machines[mid as usize].enclosing_boundary(state) else {
            return;
        };
        let Some(image) = self
            .layout
            .overlays
            .images
            .iter()
            .find(|i| i.machine == mid && i.state == boundary)
        else {
            return;
        };
        self.emit_call_xip_helper(space, &format!("{}_load", image.name));
        if notify {
            let dst = self.slot_loc(image.hook, 0);
            self.emit_mov_sym("r0", &format!("{}_op", image.name));
            self.emit_store_reg("r0", dst, 4);
            self.emit_mov32("r0", 1);
            self.emit_store_reg("r0", dst.offset(4), 4);
            self.emit_call_fn(space, image.hook);
        }
    }
}
