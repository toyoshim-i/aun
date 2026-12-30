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
