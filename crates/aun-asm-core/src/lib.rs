//! Shared infrastructure for Aun's built-in two-pass assemblers:
//! - [`lex`]: comment stripping, balanced CSV/operand splitting, label peeling, ASCII parsing.
//! - [`expr`]: unified recursive-descent integer/symbol expression evaluator with ISA presets.
//! - [`segment`]: contiguous fixed-origin segment emitter and alignment helpers.
//! - [`link_helper`]: `aun-link` packaging helper for fixed-address assembled segments.

pub mod expr;
pub mod lex;
pub mod link_helper;
pub mod segment;

pub use expr::{
    ExprConfig, eval_expr_u16, eval_expr_u16_opt, eval_expr_u32, eval_expr_u32_opt, eval_expr_with,
};
pub use lex::{
    CommentStyle, CsvStyle, parse_escaped_ascii_bytes, parse_quoted_string_bytes, split_csv,
    strip_comment, strip_labels,
};
pub use link_helper::{ExtraSection, FixedLinkSpec, link_fixed_segments};
pub use segment::{SegmentEmitter, align_pad};
