//! Semantic tokens (`textDocument/semanticTokens/full`) powered by `aun-front`'s
//! lexer and workspace `SymbolIndex`.

use crate::position::byte_offset_to_position;
use crate::symbols::SymbolIndex;
use aun_front::lexer::{Lexer, TokenKind};
use lsp_types::{
    SemanticToken, SemanticTokenModifier, SemanticTokenType, SemanticTokens, SemanticTokensLegend,
    SymbolKind,
};
use std::collections::HashMap;

pub const TOKEN_TYPES: &[SemanticTokenType] = &[
    SemanticTokenType::TYPE,        // 0: struct / enum / type / machine / target
    SemanticTokenType::ENUM_MEMBER, // 1: state / enum variant
    SemanticTokenType::FUNCTION,    // 2: fn / method / extern fn
    SemanticTokenType::PARAMETER,   // 3: parameter
    SemanticTokenType::VARIABLE,    // 4: static / local
    SemanticTokenType::PROPERTY,    // 5: field
    SemanticTokenType::MACRO,       // 6: asm! / assert! / include!
    SemanticTokenType::NAMESPACE,   // 7: mod / space
    SemanticTokenType::KEYWORD,     // 8: unsafe highlight
];

pub const TOKEN_MODIFIERS: &[SemanticTokenModifier] = &[
    SemanticTokenModifier::STATIC,       // bit 0
    SemanticTokenModifier::READONLY,     // bit 1
    SemanticTokenModifier::MODIFICATION, // bit 2 (unsafe / raw hardware I/O)
];

pub fn legend() -> SemanticTokensLegend {
    SemanticTokensLegend {
        token_types: TOKEN_TYPES.to_vec(),
        token_modifiers: TOKEN_MODIFIERS.to_vec(),
    }
}

/// Tokenize `src` with `aun-front`'s lexer and emit delta-encoded LSP semantic tokens.
pub fn compute_semantic_tokens(file_id: u16, src: &str, symbols: &SymbolIndex) -> SemanticTokens {
    let Ok(tokens) = Lexer::new(file_id, src).tokenize() else {
        return SemanticTokens {
            result_id: None,
            data: Vec::new(),
        };
    };

    // Map identifier name -> (token_type_index, modifiers_bitset).
    let mut kind_map: HashMap<&str, (u32, u32)> = HashMap::new();
    for entry in &symbols.entries {
        let mapped = match entry.kind {
            SymbolKind::STRUCT
            | SymbolKind::ENUM
            | SymbolKind::CLASS
            | SymbolKind::TYPE_PARAMETER => (0, 0),
            SymbolKind::ENUM_MEMBER => (1, 0),
            SymbolKind::FUNCTION | SymbolKind::METHOD => (2, 0),
            SymbolKind::CONSTANT => (4, 0b011), // STATIC | READONLY
            SymbolKind::VARIABLE => (4, 0b001), // STATIC
            SymbolKind::FIELD => (5, 0),
            SymbolKind::MODULE | SymbolKind::NAMESPACE => (7, 0),
            _ => continue,
        };
        kind_map.entry(entry.name.as_str()).or_insert(mapped);
    }

    let mut data = Vec::new();
    let mut prev_line = 0u32;
    let mut prev_start = 0u32;

    for tok in &tokens {
        let (tok_type, mods) = match &tok.kind {
            TokenKind::Unsafe => (8, 0b100),
            TokenKind::Asm => (6, 0b100),
            TokenKind::Ident(name) => {
                if is_unsafe_intrinsic(name) {
                    (2, 0b100)
                } else if let Some(&pair) = kind_map.get(name.as_str()) {
                    pair
                } else {
                    continue;
                }
            }
            _ => continue,
        };

        let start_off = tok.span.start as usize;
        let end_off = (tok.span.end as usize).max(start_off);
        if end_off <= start_off || end_off > src.len() {
            continue;
        }
        let slice = &src[start_off..end_off];
        if slice.contains('\n') {
            continue;
        }
        let pos = byte_offset_to_position(src, start_off);
        let length: u32 = slice.chars().map(char::len_utf16).sum::<usize>() as u32;
        if length == 0 {
            continue;
        }

        let delta_line = pos.line.saturating_sub(prev_line);
        let delta_start = if delta_line == 0 {
            pos.character.saturating_sub(prev_start)
        } else {
            pos.character
        };

        data.push(SemanticToken {
            delta_line,
            delta_start,
            length,
            token_type: tok_type,
            token_modifiers_bitset: mods,
        });

        prev_line = pos.line;
        prev_start = pos.character;
    }

    SemanticTokens {
        result_id: None,
        data,
    }
}

fn is_unsafe_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "io_in"
            | "io_out"
            | "mem_read_u8"
            | "mem_write_u8"
            | "mem_read_u8_volatile"
            | "mem_write_u8_volatile"
            | "mem_read_u16"
            | "mem_write_u16"
            | "mem_read_u16_volatile"
            | "mem_write_u16_volatile"
            | "call_u16"
    )
}
