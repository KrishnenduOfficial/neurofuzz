#![allow(dead_code)]

use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::Path;

pub const MAX_TOKEN_BYTES: usize = 128;
pub const MAX_DICT_TOKENS: usize = 4_096;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TokenDictionary {
    tokens: Vec<Vec<u8>>,
    seen: HashSet<Vec<u8>>,
}

impl TokenDictionary {
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads an AFL / libFuzzer-compatible dictionary file (`"token"` or `name="token"`).
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let content = fs::read_to_string(path)?;
        Self::parse_str(&content)
    }

    pub fn parse_str(content: &str) -> io::Result<Self> {
        let mut dict = Self::new();
        for (line_idx, raw_line) in content.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let token = parse_dict_line(line).map_err(|msg| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("dictionary syntax error on line {}: {msg}", line_idx + 1),
                )
            })?;
            dict.add_token(token);
        }
        Ok(dict)
    }

    pub fn add_token(&mut self, mut token: Vec<u8>) -> bool {
        if token.is_empty() || self.tokens.len() >= MAX_DICT_TOKENS {
            return false;
        }
        if token.len() > MAX_TOKEN_BYTES {
            token.truncate(MAX_TOKEN_BYTES);
        }
        if self.seen.insert(token.clone()) {
            self.tokens.push(token);
            true
        } else {
            false
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn tokens(&self) -> &[Vec<u8>] {
        &self.tokens
    }
}

fn parse_dict_line(line: &str) -> Result<Vec<u8>, String> {
    let first_quote = line
        .find('"')
        .ok_or_else(|| format!("missing opening quote in `{line}`"))?;
    let last_quote = line
        .rfind('"')
        .ok_or_else(|| format!("missing closing quote in `{line}`"))?;
    if last_quote <= first_quote {
        return Err(format!("unmatched quote in `{line}`"));
    }

    let inner = &line[first_quote + 1..last_quote];
    unescape_token(inner.as_bytes())
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn unescape_token(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 >= bytes.len() {
                return Err("trailing backslash escape".to_string());
            }
            match bytes[i + 1] {
                b'x' | b'X' => {
                    if i + 3 >= bytes.len() {
                        return Err("truncated \\xHH hex escape".to_string());
                    }
                    let hi = hex_nibble(bytes[i + 2])
                        .ok_or_else(|| "invalid hex digit in \\xHH escape".to_string())?;
                    let lo = hex_nibble(bytes[i + 3])
                        .ok_or_else(|| "invalid hex digit in \\xHH escape".to_string())?;
                    out.push((hi << 4) | lo);
                    i += 4;
                }
                b'n' => {
                    out.push(b'\n');
                    i += 2;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 2;
                }
                b't' => {
                    out.push(b'\t');
                    i += 2;
                }
                b'0' => {
                    out.push(0);
                    i += 2;
                }
                b'\\' => {
                    out.push(b'\\');
                    i += 2;
                }
                b'"' => {
                    out.push(b'"');
                    i += 2;
                }
                other => {
                    out.push(other);
                    i += 2;
                }
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_afl_and_libfuzzer_dictionary_syntax() {
        let raw = r#"
# Comment line
png_sig="\x89PNG\r\n\x1a\n"
"IHDR"
escaped="\"\\\x00\xFF\t"
dup="IHDR"
"#;
        let dict = TokenDictionary::parse_str(raw).expect("dictionary should parse");
        assert_eq!(dict.len(), 3);
        assert_eq!(dict.tokens()[0], b"\x89PNG\r\n\x1a\n");
        assert_eq!(dict.tokens()[1], b"IHDR");
        assert_eq!(dict.tokens()[2], b"\"\\\x00\xFF\t");
    }

    #[test]
    fn test_invalid_hex_escape_errors_cleanly() {
        let err = TokenDictionary::parse_str(r#"bad="\xZZ""#).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
}
