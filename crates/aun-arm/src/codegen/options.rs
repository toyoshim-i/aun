use aun_ir::ArmVariant;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub release: bool,
    pub check_overflow: bool,
    pub check_bounds: bool,
    pub check_transitions: bool,
    pub check_bank: bool,
    pub check_asserts: bool,
    pub check_range: bool,
    pub emit_uf2: bool,
    pub uf2_config: Option<aun_link::Uf2Config>,
}

impl CompileOptions {
    pub fn debug() -> Self {
        Self {
            release: false,
            check_overflow: true,
            check_bounds: true,
            check_transitions: true,
            check_bank: true,
            check_asserts: true,
            check_range: true,
            emit_uf2: true,
            uf2_config: Some(aun_link::Uf2Config::RP2350_ARM_S),
        }
    }

    pub fn release() -> Self {
        Self {
            release: true,
            check_overflow: false,
            check_bounds: false,
            check_transitions: false,
            check_bank: false,
            check_asserts: false,
            check_range: false,
            emit_uf2: true,
            uf2_config: Some(aun_link::Uf2Config::RP2350_ARM_S),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ArmOutput {
    pub variant: ArmVariant,
    pub overlay_images: BTreeMap<String, Vec<u8>>,
    pub resident_bin: Vec<u8>,
    pub uf2_bytes: Option<Vec<u8>>,
    pub elf_bytes: Vec<u8>,
    pub asm_listing: String,
    pub symbols: BTreeMap<String, u32>,
    pub xip_used_bytes: u32,
    pub sram_code_bytes: u32,
    pub sram_data_bytes: u32,
    pub max_stack_bytes: u32,
}
