use super::*;

#[test]
fn assemble_ex_sp_with_hl_and_index_registers() {
    let src = "    ex (sp), hl\n    ex (sp), ix\n    ex (sp), iy\n";
    let out = assemble_z80(src, 0x8000).expect("assemble should succeed");
    assert_eq!(out.bytes, vec![0xE3, 0xDD, 0xE3, 0xFD, 0xE3]);
}

#[test]
fn assemble_sdasz80_and_zilog() {
    let src = r#"
            .area _CODE
            .globl _hal_test
            .org 0x8000
        _hal_test:
            ld a, #0x42
            out (0xFE), a
        1$:
            dec a
            jr nz, 1$
            ld hl, (0xC000)
            jp (hl)
        "#;
    let out = assemble_z80(src, 0x8000).expect("assemble should succeed");
    assert_eq!(out.origin, 0x8000);
    assert_eq!(out.symbols.get("_hal_test"), Some(&0x8000));
    assert_eq!(
        out.bytes,
        vec![
            0x3E, 0x42, // ld a, 0x42
            0xD3, 0xFE, // out (0xFE), a
            0x3D, // dec a
            0x20, 0xFD, // jr nz, -3
            0x2A, 0x00, 0xC0, // ld hl, (0xC000)
            0xE9, // jp (hl)
        ]
    );
    assert_eq!(out.inst_tstates.len(), 6);
}

#[test]
fn assemble_cb_rotates_bits_equ_and_block_ops() {
    let src = r#"
            PORT .equ 0x40
            .org 0x0100
        start:
            sra h
            rr l
            rl h
            bit 7, a
            set 0, (hl)
            res 3, b
            ldir
            in a, (PORT)
            ret
        "#;
    let out = assemble_z80(src, 0x0100).expect("assemble should succeed");
    assert_eq!(out.symbols.get("PORT"), Some(&0x0040));
    assert_eq!(
        out.bytes,
        vec![
            0xCB, 0x2C, // sra h
            0xCB, 0x1D, // rr l
            0xCB, 0x14, // rl h
            0xCB, 0x7F, // bit 7, a
            0xCB, 0xC6, // set 0, (hl)
            0xCB, 0x98, // res 3, b
            0xED, 0xB0, // ldir
            0xDB, 0x40, // in a, (0x40)
            0xC9, // ret
        ]
    );
}

#[test]
fn sdasz80_data_area_ascii_and_ifdef() {
    let src = r#"
            .module ext_test
            .optsdcc -mz80 sdcccall(1)
            FEATURE_A = 1
            .area _DATA
            _ext_buf::
                .ds 4
            _ext_flag::
                .ds 1
            .area _CODE
            .globl _ext_fn
            _ext_fn::
            .ifdef FEATURE_A
                ld a, #0x11
            .else
                ld a, #0x99
            .endif
            .ifndef UNDEF_SYM
                ld (_ext_flag), a
            .endif
                ret
            _ext_msg::
                .ascii "A;"
                .asciz "Z"
        "#;
    let out = assemble_z80_with_ram(src, 0x8000, 0xC100).expect("assemble should succeed");
    assert_eq!(out.symbols.get("_ext_buf"), Some(&0xC100));
    assert_eq!(out.symbols.get("_ext_flag"), Some(&0xC104));
    assert_eq!(out.ram_end, 0xC105);
    assert_eq!(out.symbols.get("_ext_fn"), Some(&0x8000));
    assert_eq!(
        out.bytes,
        vec![
            0x3E, 0x11, // ld a, #0x11
            0x32, 0x04, 0xC1, // ld (0xC104), a
            0xC9, // ret
            b'A', b';', b'Z', 0, // .ascii "A;" + .asciz "Z"
        ]
    );
}

#[test]
fn assemble_inc_dec_ix_iy() {
    let src = r#"
            .org 0x8000
        start:
            inc ix
            dec ix
            inc iy
            dec iy
            INC IX
            DEC IY
        "#;
    let out = assemble_z80(src, 0x8000).expect("inc/dec ix/iy should assemble");
    assert_eq!(
        out.bytes,
        vec![
            0xDD, 0x23, // inc ix
            0xDD, 0x2B, // dec ix
            0xFD, 0x23, // inc iy
            0xFD, 0x2B, // dec iy
            0xDD, 0x23, // INC IX
            0xFD, 0x2B, // DEC IY
        ]
    );
    assert_eq!(out.inst_tstates.len(), 6);
    assert_eq!(out.total_tstates, 60);
}

#[test]
fn assemble_sdasz80_const_expressions_and_pc_dot() {
    let src = r#"
            CH_SIZE = 16
            MASK = ~0x0F & 0xFF
            .org 0x8000
        _chain_stub:
            jr .+2
            ld bc, #(_chain_stub_end - _chain_stub)
            ld a, #-6 & 0xFF
            ld d, #(0 * 80)
            ld e, #'A' + 1
            ld h, #>0x1234
            ld l, #<0x1234
            ld a, #(1 << 4) | (0b101 ^ 0x03)
            ld b, #$0a
            ld c, #0fh
        _chain_stub_end:
        table:
            .dw .-table, _chain_stub_end - _chain_stub
            .db MASK, 10 / 2 + 7 % 4, 'Z' >> 1
        buf:
            .ds 8 * CH_SIZE
        "#;
    let out = assemble_z80(src, 0x8000).expect("const exprs should assemble");
    // jr .+2 (2) + ld bc (3) + ld a (2) + ld d (2) + ld e (2) + ld h (2) + ld l (2)
    // + ld a (2) + ld b (2) + ld c (2) = 21 bytes
    let stub_len = out.symbols["_chain_stub_end"] - out.symbols["_chain_stub"];
    assert_eq!(stub_len, 21);
    assert_eq!(out.symbols["buf"], 0x8000 + 21 + 4 + 3);
    assert_eq!(out.bytes.len(), 21 + 4 + 3 + 128);
    assert_eq!(
        &out.bytes[..28],
        &[
            0x18,
            0x00, // jr .+2
            0x01,
            21,
            0x00, // ld bc, #(_chain_stub_end - _chain_stub)
            0x3E,
            0xFA, // ld a, #-6 & 0xFF
            0x16,
            0x00, // ld d, #(0 * 80)
            0x1E,
            b'B', // ld e, #'A' + 1
            0x26,
            0x12, // ld h, #>0x1234
            0x2E,
            0x34, // ld l, #<0x1234
            0x3E,
            0x16, // ld a, #(1 << 4) | (0b101 ^ 0x03)
            0x06,
            0x0A, // ld b, #$0a
            0x0E,
            0x0F, // ld c, #0fh
            0x00,
            0x00, // .dw .-table (at table, so 0)
            21,
            0x00,      // .dw _chain_stub_end - _chain_stub
            0xF0,      // MASK = ~0x0F & 0xFF
            8,         // 10 / 2 + 7 % 4 = 5 + 3
            b'Z' >> 1, // 'Z' >> 1 = 45
        ]
    );
}

#[test]
fn assemble_ir_im_and_indexed_cb_ops() {
    let src = r#"
            .org 0x0100
        start:
            ld i, a
            ld r, a
            ld a, i
            ld a, r
            im 0
            im 1
            im 2
            bit 2, 5(ix)
            set 3, -4(iy)
            res 7, (ix + 1)
            srl 2(ix)
            rlc (iy - 3)
            ret
        "#;
    let out = assemble_z80(src, 0x0100).expect("new z80 ops should assemble");
    assert_eq!(
        out.bytes,
        vec![
            0xED, 0x47, // ld i, a
            0xED, 0x4F, // ld r, a
            0xED, 0x57, // ld a, i
            0xED, 0x5F, // ld a, r
            0xED, 0x46, // im 0
            0xED, 0x56, // im 1
            0xED, 0x5E, // im 2
            0xDD, 0xCB, 0x05, 0x56, // bit 2, 5(ix)
            0xFD, 0xCB, 0xFC, 0xDE, // set 3, -4(iy)
            0xDD, 0xCB, 0x01, 0xBE, // res 7, (ix + 1)
            0xDD, 0xCB, 0x02, 0x3E, // srl 2(ix)
            0xFD, 0xCB, 0xFD, 0x06, // rlc (iy - 3)
            0xC9, // ret
        ]
    );
}

#[test]
fn assemble_header_abs_bndry_align_and_ram_bss_symbols() {
    let src = r#"
            __aun_ram = 0xC000
            .area _HEADER (ABS)
            .org 0x0100
        init:
            ld hl, #s__DATA
            ld bc, #l__DATA
            ld de, #s__BSS
            ld hl, #l__BSS
            ld hl, #__aun_ram_end
            ld bc, #__aun_ram_size
            .org 0x0200
        im2_vec:
            .dw 0x0100
            .area _CODE
        lut_pad_start:
            .db 0xAA
            .bndry 256
        lut256:
            .db 0x55
            .align 256
        after_align:
            .db 0x77
            .area _DATA
        ext_d:
            .ds 4
            .area _BSS
        ext_b:
            .ds 6
        "#;
    let out = assemble_z80_with_ram(src, 0x0100, 0xC010).expect("header/align/ram should assemble");
    assert_eq!(out.origin, 0x0100);
    assert_eq!(out.symbols.get("init"), Some(&0x0100));
    assert_eq!(out.symbols.get("im2_vec"), Some(&0x0200));
    assert_eq!(out.symbols.get("lut256"), Some(&0x0300));
    assert_eq!(out.symbols.get("after_align"), Some(&0x0400));
    assert_eq!(out.symbols.get("ext_d"), Some(&0xC010));
    assert_eq!(out.symbols.get("ext_b"), Some(&0xC014));
    assert_eq!(out.ram_end, 0xC01A);
    assert_eq!(out.symbols.get("__aun_ram_end"), Some(&0xC01A));
    assert_eq!(out.symbols.get("__aun_ram_size"), Some(&0x001A));
    assert_eq!(out.symbols.get("s__DATA"), Some(&0xC000));
    assert_eq!(out.symbols.get("l__DATA"), Some(&0x001A));
    assert_eq!(out.symbols.get("s__BSS"), Some(&0xC000));
    assert_eq!(out.symbols.get("l__BSS"), Some(&0x001A));
    assert_eq!(out.bytes[0x0300 - 0x0100], 0x55);
    assert_eq!(out.bytes[0x0400 - 0x0100], 0x77);

    // User-defined symbols must not be overwritten by synthesized defaults
    let custom = r#"
            s__DATA = 0xD000
            l__DATA = 0x0080
            .area _BSS
        my_bss:
            .ds 5
        "#;
    let out2 =
        assemble_z80_with_ram(custom, 0x0100, 0xC000).expect("custom bounds should assemble");
    assert_eq!(out2.symbols.get("s__DATA"), Some(&0xD000));
    assert_eq!(out2.symbols.get("l__DATA"), Some(&0x0080));
    assert_eq!(out2.symbols.get("s__BSS"), Some(&0xC000));
    assert_eq!(out2.symbols.get("l__BSS"), Some(&5));
}

#[test]
fn asm_per_file_external_scoping_isolates_private_labels_and_equates() {
    let src = r#"
main:
    call _mod_a_entry
    call _mod_b_entry
    ret
; @aun:ext_begin 0
BUF_SZ = 1
_mod_a_entry::
    ld b, BUF_SZ
_psp_loop:
    inc a
    djnz _psp_loop
    jr 1$
    nop
1$:
    call _shared_helper
    ret
_priv_tbl:
    .dw _psp_loop
; @aun:ext_end
; @aun:ext_begin 1
BUF_SZ = 3
_mod_b_entry::
    ld b, BUF_SZ
_psp_loop:
    dec a
    djnz _psp_loop
    jr 1$
    nop
1$:
    jp _shared_helper
    .globl _shared_helper
_shared_helper:
    ret
_priv_tbl:
    .dw _psp_loop
; @aun:ext_end
"#;
    let out = assemble_z80_with_ram(src, 0x0100, 0xC000).expect("scoping should assemble");
    assert!(out.symbols.contains_key("main"));
    assert!(out.symbols.contains_key("_mod_a_entry"));
    assert!(out.symbols.contains_key("_mod_b_entry"));
    assert!(out.symbols.contains_key("_shared_helper"));
    // Private labels and local equates must not leak into global symbol map.
    assert!(!out.symbols.contains_key("_psp_loop"));
    assert!(!out.symbols.contains_key("_priv_tbl"));
    assert!(!out.symbols.contains_key("BUF_SZ"));
    // Two _psp_loop targets must resolve to different addresses: mod_a's before mod_b's.
    let a_entry = out.symbols["_mod_a_entry"];
    let b_entry = out.symbols["_mod_b_entry"];
    assert!(a_entry < b_entry);
}

#[test]
fn asm_initializer_and_initialized_segment_synthesis() {
    // When no __aun_init_ram_end is defined, l__INITIALIZER = 0 and s__DATA == ram_base.
    let empty = r#"
            .area _CODE
        start:
            ret
            .area _BSS
        bss_var:
            .ds 4
        "#;
    let out_empty = assemble_z80_with_ram(empty, 0x0100, 0xC000).expect("empty init");
    assert_eq!(out_empty.symbols.get("s__INITIALIZED"), Some(&0xC000));
    assert_eq!(out_empty.symbols.get("l__INITIALIZER"), Some(&0));
    assert_eq!(out_empty.symbols.get("s__DATA"), Some(&0xC000));
    assert_eq!(out_empty.symbols.get("l__DATA"), Some(&4));

    // When __aun_init_rom and __aun_init_ram_end exist, s__DATA begins after initialized RAM.
    let with_init = r#"
            __aun_ram == 0xC000
            .area _CODE
        start:
            ld hl, s__INITIALIZER
            ld de, s__INITIALIZED
            ld bc, l__INITIALIZER
            ret
        __aun_init_rom:
            .db 0x12, 0x34, 0x56
        __aun_init_ram_end == 0xC003
            .area _BSS
        bss_only:
            .ds 2
        "#;
    let out_init = assemble_z80_with_ram(with_init, 0x0100, 0xC003).expect("with init");
    let init_rom = out_init.symbols["__aun_init_rom"];
    assert_eq!(out_init.symbols.get("s__INITIALIZER"), Some(&init_rom));
    assert_eq!(out_init.symbols.get("s__INITIALIZED"), Some(&0xC000));
    assert_eq!(out_init.symbols.get("l__INITIALIZER"), Some(&3));
    assert_eq!(out_init.symbols.get("s__DATA"), Some(&0xC003));
    assert_eq!(out_init.symbols.get("l__DATA"), Some(&2));
    assert_eq!(out_init.symbols.get("s__BSS"), Some(&0xC003));
    assert_eq!(out_init.symbols.get("l__BSS"), Some(&2));
}
