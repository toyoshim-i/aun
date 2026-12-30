use aun_mcs51::{CompileOptions, compile_mcs51};

const TARGET: &str = r#"
target ch559 : mcs51 {
    space Data : data @ 0x08..0x7F;
    space IData : idata @ 0x80..0xFF;
    space XData : xdata @ 0x0000..0x17FF;
    stack IStack @ 0x80..0xFF;
    interrupt_controller Ch559Int {
        disable => asm!("clr EA");
        enable => asm!("setb EA");
        source Timer0 @ irq(1);
    }
}
"#;

fn check(src: &str, opts: CompileOptions) -> Result<(), String> {
    let p = aun_front::compile_str(0, &format!("{TARGET}{src}")).unwrap();
    compile_mcs51(&p, opts)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

#[test]
fn public_isr_helper_only_needs_reentrancy_when_shared() {
    let src = r#"
 #[inline(never)]
 pub fn helper(){io_out(0xBAu8,1u8);}
 #[interrupt(Timer0, using(bank1))]
 fn timer(){helper();}
 pub fn main(){loop {}}
 "#;
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        check(src, opts.clone()).unwrap();
        let err = check(&src.replace("loop {}", "helper(); loop {}"), opts).unwrap_err();
        assert!(err.contains("both main thread and ISR"), "{err}");
    }
}

#[test]
fn explicit_inline_removes_shared_call_in_debug() {
    let src = r#"
 #[inline(always)]
 fn helper(x:u8)->u8{x +% 1u8}
 #[requires(di)]
 #[reentrant]
 fn shared(v:u8)->u8{helper(v)}
 #[interrupt(Timer0, using(bank1))]
 fn timer(){io_out(0xBAu8,shared(1u8));}
 pub fn main(){critical {io_out(0xBAu8,shared(2u8));}}
 "#;
    check(src, CompileOptions::debug()).unwrap();
    check(src, CompileOptions::release()).unwrap();
    assert!(
        check(
            &src.replace("#[inline(always)]", ""),
            CompileOptions::debug()
        )
        .unwrap_err()
        .contains("both main thread and ISR")
    );
}

#[test]
fn xdata_frame_below_high_pinned_buffer() {
    let src = r#"
 #[space(XData)]
 static mut HIGH:[u8;16] @ 0x17F0;
 pub fn main(){
    #[space(XData)]
    let mut tmp:[u8;16]=[0u8;16];
    tmp[io_in(0xBAu8) & 15u8]=1u8;
    HIGH[0]=tmp[0];
 }
 "#;
    check(src, CompileOptions::debug()).unwrap();
}

#[test]
fn nested_critical_helper_keeps_interrupts_disabled() {
    let src = r#"
 #[owned_by(Timer0)]
 static mut SHARED:u8 = 0u8;
 #[reentrant]
 #[inline(never)]
 fn read_shared()->u8{critical {SHARED}}
 #[interrupt(Timer0, using(bank1))]
 fn timer(){io_out(0xBAu8,read_shared());}
 pub fn main(){critical {io_out(0xBAu8,read_shared()); SHARED=1u8;} OUTSIDE}
 "#;
    for opts in [CompileOptions::debug(), CompileOptions::release()] {
        let enables = |outside: &str| {
            let src = format!("{TARGET}{}", src.replace("OUTSIDE", outside));
            let p = aun_front::compile_str(0, &src).unwrap();
            let asm = compile_mcs51(&p, opts.clone()).unwrap().asm_listing;
            asm.lines().filter(|l| l.trim() == "setb EA").count()
        };
        // Only `main` re-enables interrupts unless the helper is also called outside.
        assert_eq!(enables(""), 1);
        assert_eq!(enables("io_out(0xBAu8,read_shared());"), 2);
    }
}

#[test]
fn memory_report_covers_regions_and_overflow() {
    let src = r#"
 #[space(XData)]
 static mut DMA:[u8;16] @ 0x0100;
 #[space(XData)]
 static mut BUF:[u8;SIZE] = [0u8;SIZE];
 #[inline(never)]
 fn work(a:u8)->u8{let mut t:u8=a; let mut i:u8=0u8; while i<9u8 {t=t+%BUF[i]; i=i+%1u8;} t}
 #[interrupt(Timer0, using(bank1))]
 fn timer(){DMA[1]=io_in(0xBAu8);}
 pub fn main(){DMA[0]=work(io_in(0xBAu8)); BUF[0]=1u8;}
 "#;
    let build = |size: &str, allow_budget_overflow| {
        let src = format!("{TARGET}{}", src.replace("SIZE", size));
        let p = aun_front::compile_str(0, &src).unwrap();
        compile_mcs51(
            &p,
            CompileOptions {
                allow_budget_overflow,
                ..CompileOptions::release()
            },
        )
    };
    let out = build("32", true).unwrap();
    let r = &out.memory_report;
    assert!(r.budget_errors.is_empty());
    assert_eq!(r.code_bytes, out.resident_bin.len());
    assert_eq!(r.xdata, (48, 0x1800));
    assert_eq!(r.xdata_gaps, [(0x20, 0xFF), (0x110, 0x17FF)]);
    assert_eq!(r.trees.len(), 2);
    let work = r.trees[0].functions.iter().find(|f| f.0 == "work").unwrap();
    assert!(work.1.data > 0 && work.1.xdata == 0);
    assert!(r.code.iter().any(|(n, b)| n == "work" && *b > 0));
    let text = r.format(false);
    assert!(
        text.contains("0x0100  DMA") && text.contains("ISR priority 0"),
        "{text}"
    );

    // Over budget: an error normally, a full report when asked for one.
    assert!(
        build("6200", false)
            .unwrap_err()
            .contains("XData RAM overflow")
    );
    let over = build("6200", true).unwrap().memory_report;
    assert!(over.budget_errors[0].contains("XData RAM overflow"));
    assert!(over.format(true).contains("  6200 B  XData"));
}

#[test]
fn nonzero_code_origin_keeps_entry_jump_apart_from_startup() {
    let p = aun_front::compile_str(0, &format!("{TARGET} pub fn main(){{io_out(0xBAu8,1u8);}}"));
    let mut opts = CompileOptions::release();
    opts.code_origin = 0x2000;
    let out = compile_mcs51(&p.unwrap(), opts).unwrap();
    assert_eq!(out.symbols["__aun_start"], 0x2003);
}
