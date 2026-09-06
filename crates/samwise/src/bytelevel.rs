//! Helpers for the byte-level token alphabet.
//!
//! Byte-level BPE maps every byte to one printable Unicode char (GPT-2's scheme,
//! as implemented by `tokenizers`' `ByteLevel`): printable ASCII and Latin-1 map
//! to themselves, everything else to `U+0100 + n`. So a space is `Ġ`
//! (U+0120), a newline is `Ċ` (U+010A), and vocab strings look like `"Ġthe"`.

/// True for the byte-level chars that come from ASCII whitespace bytes
/// (tab, LF, VT, FF, CR, space). These delimit the "word runs" the superword
/// length cap counts.
#[inline]
pub fn is_whitespace_char(c: char) -> bool {
    matches!(c as u32, 0x120 | 0x109 | 0x10A | 0x10B | 0x10C | 0x10D)
}

/// Number of maximal non-whitespace runs in a byte-level token string — i.e.
/// how many words the token spans. `"Ġthe"` → 1, `"ĠbyĠtheĠway"` → 3, `"Ġ"` → 0.
pub fn word_count(token: &str) -> usize {
    let mut n = 0;
    let mut in_word = false;
    for c in token.chars() {
        let ws = is_whitespace_char(c);
        if !ws && !in_word {
            n += 1;
        }
        in_word = !ws;
    }
    n
}

/// True when a byte-level token spans more than one word (a SuperBPE "superword").
#[inline]
pub fn is_superword(token: &str) -> bool {
    word_count(token) > 1
}

/// Decode a byte-level token string back to raw bytes (the inverse of the
/// ByteLevel alphabet map). Chars outside the alphabet are passed through as
/// their UTF-8 encoding.
pub fn token_to_bytes(token: &str) -> Vec<u8> {
    let table = byte_to_char();
    let mut out = Vec::with_capacity(token.len());
    for c in token.chars() {
        match table.iter().position(|&x| x == c) {
            Some(b) => out.push(b as u8),
            None => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out
}

/// Human-readable form of a byte-level token: decoded bytes as (lossy) UTF-8.
pub fn token_to_text(token: &str) -> String {
    String::from_utf8_lossy(&token_to_bytes(token)).into_owned()
}

/// The GPT-2 byte→char table, indexed by byte value.
fn byte_to_char() -> [char; 256] {
    let mut t = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        t[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_counts() {
        assert_eq!(word_count("Ġthe"), 1);
        assert_eq!(word_count("the"), 1);
        assert_eq!(word_count("ĠbyĠtheĠway"), 3);
        assert_eq!(word_count("Ġ"), 0);
        assert_eq!(word_count("ĊĊ"), 0);
        assert_eq!(word_count("wayĠ"), 1);
        assert!(is_superword("ĠofĠthe"));
        assert!(!is_superword("Ġof"));
    }

    #[test]
    fn byte_table_roundtrips_text() {
        assert_eq!(token_to_text("Ġthe"), " the");
        assert_eq!(token_to_text("ĊHelloĉ"), "\nHello\t");
        // Multi-byte UTF-8 (é = C3 A9) → "Ã©" in byte-level form.
        assert_eq!(token_to_text("Ã©"), "é");
    }
}
