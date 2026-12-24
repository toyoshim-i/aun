use aun_front::compile_str;
use aun_ir::{
    IrInst, TargetArch,
    pipeline::{PrepareOptions, prepare},
};

fn target(src: &str) -> String {
    let p = compile_str(0, src).unwrap();
    let caller = p.functions.iter().find(|f| f.name == "run").unwrap();
    let id = caller
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find_map(|i| {
            if let IrInst::Call { func, .. } = i {
                Some(*func)
            } else {
                None
            }
        })
        .unwrap();
    p.functions[id as usize].name.clone()
}

#[test]
fn defaults_and_overrides() {
    let default = "#[weak] pub fn log(x:u8)->u8 {x} pub fn run()->u8 {log(3u8)}";
    assert_eq!(target(default), "log");
    for src in [
        format!("{default} pub fn log(x:u8)->u8 {{7u8}}"),
        format!("pub fn log(x:u8)->u8 {{7u8}} {default}"),
    ] {
        let p = compile_str(0, &src).unwrap();
        let id = p.functions.iter().find(|f| f.name == "log").unwrap().id;
        assert!(
            p.functions
                .iter()
                .find(|f| f.name == "run")
                .unwrap()
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i,IrInst::Call{func,..} if *func==id))
        );
    }
    assert_eq!(
        target(&format!(
            "{default} mod logger {{ #[override(log)] pub fn send(x:u8)->u8 {{9u8}} }}"
        )),
        "logger__send"
    );
}

#[test]
fn rejects_conflicts() {
    for src in [
        "#[weak] pub fn log(){} pub fn log(x:u8){}",
        "#[weak] pub fn log(){} #[weak] pub fn log(){}",
        "#[override(missing)] fn bad(){}",
        "#[weak] pub fn log(){} pub fn log(){} pub fn log(){}",
    ] {
        assert!(compile_str(0, src).is_err(), "{src}");
    }
}

#[test]
fn empty_hook_disappears() {
    let p = compile_str(
        0,
        "#[weak] pub fn log(x:u8, buf:&[u8]){} pub fn run(x:u8, buf:&[u8]){log(x +% 1u8,buf);}",
    )
    .unwrap();
    let opts = PrepareOptions::from_checks(true, false, false, false, false, false, false);
    let ir = prepare(&p, TargetArch::Mcs51, &opts);
    assert!(
        !ir.functions
            .iter()
            .any(|f| f.name == "log" && !f.blocks.is_empty()),
        "{:?}",
        ir.functions
    );
    assert!(
        !ir.functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i, IrInst::Call { .. } | IrInst::BinOp { .. }))
    );
}

#[test]
fn module_hook_uses_explicit_key() {
    let src = r#"
        mod usb {
            #[weak(usb_send)]
            pub fn trace(ep:u8, buf:&[u8]) {}
        }
        mod logger {
            #[override(usb_send)]
            fn record(ep:u8, buf:&[u8]) {}
        }
        pub fn run(buf:&[u8]) { usb::trace(1u8,buf); }
    "#;
    assert_eq!(target(src), "logger__record");
}

#[test]
fn empty_hook_preserves_argument_effects() {
    assert_eq!(
        target(
            r#"
        static mut COUNT:u8 = 0u8;
        fn tick()->u8 { COUNT = COUNT +% 1u8; COUNT }
        #[weak] pub fn trace(x:u8) {}
        pub fn run() { trace(tick()); }
    "#
        ),
        "tick"
    );
}
