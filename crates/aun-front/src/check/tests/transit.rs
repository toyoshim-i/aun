//! What a transition ends, and the errors about code that would need more than that.

/// Checks a program whose machine `M` has the states `A`, `P::X`, and `P::Y`.
fn check(handlers: &str, items: &str) -> Result<aun_ir::IrProgram, Vec<String>> {
    let src = format!(
        "machine M {{
            state A;
            state P {{ state X {{ n: u8 }}; state Y; initial X; }}
            initial A;
            transitions {{ A -> P; P -> A | P::Y; P::X -> P::Y | P::X; P::Y -> P::X; }}
            {handlers}
        }}
        static mut OUT: u8;
        {items}"
    );
    crate::compile_str(0, &src).map_err(|e| e.into_iter().map(|d| d.message).collect())
}

#[track_caller]
fn rejects(handlers: &str, items: &str, message: &str) {
    match check(handlers, items) {
        Ok(_) => panic!("accepted; expected an error with `{message}`"),
        Err(e) => assert!(e.iter().any(|m| m.contains(message)), "{e:?}"),
    }
}

const LEAVE: &str = "on P { fn leave(&mut self) { transit A; } }";
const RUN: &str = "static mut G: M; pub fn main() { G.run(); }";

#[test]
fn goto_is_reserved_and_names_its_replacement() {
    rejects(
        "on A { fn f(&mut self) { goto P::Y; } }",
        "",
        "use `transit`",
    );
    rejects("", "fn f(m: &mut M) { m.goto(A); }", "use `transit`");
}

#[test]
fn code_after_a_transition_that_ends_its_handler_is_an_error() {
    let unreachable = "unreachable code after `transit`";
    rejects(
        "on P::X { fn f(&mut self) { transit P::Y; OUT = 1u8; } }",
        "",
        unreachable,
    );
    rejects(
        "on P::X { fn f(&mut self) -> u8 { transit P::Y; 1u8 } }",
        "",
        unreachable,
    );
    rejects(
        "on P::X { fn f(&mut self) { if self.n > 1u8 { transit A; } else { transit P::Y; } OUT = 1u8; } }",
        "",
        unreachable,
    );
    check(
        "on P::X { fn f(&mut self) { if self.n > 1u8 { transit A; } OUT = 1u8; } }",
        "",
    )
    .expect("the transition is conditional");
    check(
        "on P::X { fn f(&mut self) -> u8 { if self.n > 1u8 { transit A; } else { transit P::Y; } } }",
        "",
    )
    .expect("both branches leave without a value");
    // `P` survives, so its handler goes on.
    check("on P { fn f(&mut self) { transit P::Y; OUT = 1u8; } }", "").expect("P goes on");
    check("", "fn f(m: &mut M) { m.transit(A); OUT = 1u8; }").expect("no handler ends");
}

#[test]
fn a_value_must_not_leave_the_state_that_ends() {
    let message = "there is no value after a transition";
    let next = "on P::X { fn next(&mut self) -> u8 { transit P::Y; } fn run(&mut self) { OUT = self.next(); } }
        on P::Y { fn next(&mut self) -> u8 { 1u8 } }";
    check(next, RUN).expect("the caller ends as well");
    check(next, "static mut G: M; pub fn main() { G.next(); }").expect("the value is not used");
    rejects(
        next,
        "static mut G: M; pub fn main() { OUT = G.next(); }",
        message,
    );
}

#[test]
fn transitions_with_undecidable_ends_are_errors() {
    rejects(
        &format!("{LEAVE} on P::X {{ fn on_exit(&mut self) {{ self.leave(); }} }}"),
        RUN,
        "lifecycle hook",
    );
    let other =
        "on P::X { fn run(&mut self, h: Handle<M>) { ALL.get_mut(h).transit(A); OUT = 1u8; } }";
    rejects(
        other,
        "static mut ALL: Pool<M, 2>; pub fn f(a: Handle<M>, b: Handle<M>) { ALL.get_mut(a).run(b); }",
        "cannot decide whether this transition ends",
    );
    check(
        "on P::X { fn run(&mut self) { OTHER.transit(A); OUT = 1u8; } }",
        "static mut OTHER: M; static mut G: M; pub fn main() { G.run(); }",
    )
    .expect("another machine changes");
}

#[test]
fn programs_without_nested_transitions_get_no_extra_state() {
    let direct = check("on P::X { fn run(&mut self) { transit A; } }", RUN).unwrap();
    assert!(
        direct
            .functions
            .iter()
            .all(|f| !f.name.starts_with("__aun_transit"))
    );
    let nested = check(
        &format!("{LEAVE} on P::X {{ fn run(&mut self) {{ self.leave(); OUT = 1u8; }} }}"),
        RUN,
    )
    .unwrap();
    assert!(
        nested
            .functions
            .iter()
            .any(|f| f.name == "__aun_transit_M_apply")
    );
}

#[test]
fn an_ending_handler_leaves_its_bank_scope() {
    let target = "target t : z80 {
        space MainRam @ 0x0100..0x7FFF;
        bank_group W @ 0xC000..0xFFFF {
            bank Main @ 0xC000..0xFFFF;
            bank Vram @ 0xC000..0xFFFF;
            default Main;
            switch(to) { Main => { io_out(0x5F, 0u8); } Vram => { io_out(0x5C, 0u8); } }
        }
    }";
    let run =
        "on P::X { fn run(&mut self) { with bank(Vram) { self.leave(); OUT = 1u8; } OUT = 2u8; } }";
    let p = check(&format!("{LEAVE} {run}"), &format!("{RUN} {target}")).unwrap();
    let run = p
        .functions
        .iter()
        .find(|f| f.name == "M::P::X::run")
        .unwrap();
    let count = |f: fn(&aun_ir::IrInst) -> bool| {
        run.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| f(i))
            .count()
    };
    assert_eq!(count(|i| matches!(i, aun_ir::IrInst::BankEnter { .. })), 1);
    // One on the path that goes on and one on the path that ends.
    assert_eq!(count(|i| matches!(i, aun_ir::IrInst::BankExit { .. })), 2);
}
