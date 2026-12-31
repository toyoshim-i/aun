//! `u1`, bit concatenation and rotate operators.

fn errors(body: &str) -> Vec<String> {
    let src = format!(
        "static mut G: u8 = 0u8;
         const K: u8 = 0x81u8 <|< 1;
         static mut ARR: [u8; 4] = [0u8; 4];
         fn next() -> u8 {{ G = G +% 1u8; G }}
         fn f(a: u8, b: u8, w: u16, s: i8, flag: bool) {{
             let mut c: u1 = 0; let mut r: u8 = a; let mut q: u8 = b; let mut x: u16 = w;
             let mut i: u8 = 0u8;
             {body}
         }}"
    );
    match crate::compile_str(0, &src) {
        Ok(_) => Vec::new(),
        Err(diags) => diags.into_iter().map(|d| d.message).collect(),
    }
}

#[test]
fn concatenations_and_rotates_accept_the_documented_forms() {
    for body in [
        "let {hi: u8, mut lo: u8} = w; lo = hi;",
        "let {borrow: u1, mut e: u8} = a - b; if borrow == 1 { e += 1; }",
        "let {a: u8, b: u8} = {b, a}; r = a; q = b;",
        "{c, r} = a + b;",
        "{c, r} = a + b + c;",
        "{c, r} = a - b - c;",
        "{c, r} = a + !b + c;",
        "{c, r} = a + c;",
        "{c, r} = a + 1;",
        "{c, r, q} = w + x + c;",
        "{r, q} = {r, q} << 1;",
        "{r, q} <<= 1; {r, q} += 1; {r, q} >|>= 3;",
        "x = {r, q}; {r, q} = x; {r, q} = {q, r};",
        "{c, r} = {r, c}; {r, c} >>= 1; {c, r} <|<= b;",
        "{c, r} = {c, a} <|< 1 >|> 2;",
        "r = r <|< 1; r >|>= b; x <|<= 4;",
        "c = flag as u1; c = a as u1; c = !c | 1; r = c as u8;",
        "if c == 1 { r = 0u8; }",
        "{G, ARR[1]} = w; {ARR[0], ARR[1]} <<= 1;",
        "r = match c { 0 => 1u8, 1 => 2u8 };",
        "r = K;",
    ] {
        assert_eq!(errors(body), Vec::<String>::new(), "rejected `{body}`");
    }
}

#[test]
fn concatenations_and_rotates_reject_ambiguous_forms() {
    for (body, expected) in [
        ("let {hi, lo} = w;", "explicit type"),
        ("let {hi: u8, hi: u8} = w;", "duplicate"),
        ("let {hi: u8, mut lo: u8} = w; hi = lo;", "immutable"),
        ("let {hi: u8, lo: u8} = a;", "type mismatch"),
        ("if c { r = 0u8; }", "bool"),
        ("c = c + c;", "`u1` supports only"),
        ("c = 2;", "out of range for `u1`"),
        ("c = flag;", "type mismatch"),
        ("r = c;", "type mismatch"),
        ("r = -c as u8;", "unary `-`"),
        ("{c, r} = a;", "9-bit concatenation needs"),
        ("{c, r} = {a, b};", "9-bit concatenation needs"),
        ("{c, r} = a + b + a;", "carry sum has the form"),
        ("{c, r} = a - b + c;", "carry sum has the form"),
        ("{c, r} = a + b + c + c;", "carry sum has the form"),
        ("{c, r} = c + a;", "carry sum has the form"),
        ("{c, r} = a +% b;", "plain `+` or `-`"),
        ("{c, r} = w + x;", "must be `u8`"),
        ("{r, c} = a + b;", "must be the first element"),
        ("{r, q} = a + b;", "type mismatch"),
        ("{c, r} <<= 9;", "not below the 9 bits"),
        ("{c, r} += 1;", "only shifts and rotations"),
        ("{r, r} = w;", "same place appears twice"),
        ("{i, ARR[i]} = w;", "index is assigned"),
        ("{ARR[next() & 3u8], r} <<= 1;", "cannot call functions"),
        ("x = {a, 0};", "type suffix"),
        ("x = {a, s};", "concatenation elements must be"),
        ("x = {a, b, c} as u16;", "17-bit concatenation can only"),
        ("x = {a, b, a};", "this one has 24"),
        ("x = {a, c, b};", "first or last element"),
        (
            "let v: i8 = s <|< 1;",
            "rotation requires an unsigned integer",
        ),
        ("{1u1, r} = a + b;", "can only be assigned to"),
    ] {
        let found = errors(body);
        assert!(
            found.iter().any(|m| m.contains(expected)),
            "`{body}`: expected `{expected}`, found {found:?}"
        );
    }
}

#[test]
fn braces_without_a_top_level_comma_stay_blocks() {
    let src = r#"
        struct Pair<T, const N: u8> { v: [T; N] }
        struct Outer<T> { inner: T }
        fn two(a: u8, b: u8) -> u8 { a + b }
        fn f(a: u8) -> u8 {
            { two(a, 1u8); }
            { sizeof::<Outer<Pair<u8, 2>>>(); two(a, a); }
            let m: u8 = match a { 0u8 => { two(a, a) }, _ => { [a, a][0] } };
            { m }
        }
    "#;
    crate::compile_str(0, src).expect("blocks still parse");

    // Telling a block from a concatenation must not reparse nested blocks at every level.
    let depth = 40;
    let nested = format!(
        "fn f(a: u8) {{ {} two(a, a); {} }} fn two(a: u8, b: u8) {{}}",
        "{ if a == 1u8 {".repeat(depth),
        "} }".repeat(depth)
    );
    // The unoptimized checker needs more stack than a test thread has.
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || crate::compile_str(0, &nested).map(drop))
        .expect("spawn")
        .join()
        .expect("join")
        .expect("deeply nested blocks parse quickly");
}
