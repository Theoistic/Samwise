//! Compact binary encoding for the `.samwise` payload: bincode (positional, no
//! field-name text) then gzip (pure-Rust miniz_oxide). A packed vocabulary is
//! several times smaller than the equivalent JSON and needs no JSON parse at load.

use std::io::{Read as _, Write as _};

use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::{Error, Result};

/// Ceiling on a decoded payload so a corrupt/malicious length field can't
/// allocate unboundedly. 256 MiB comfortably holds a multi-hundred-thousand
/// token vocabulary.
const MAX_BLOB: u64 = 256 * 1024 * 1024;

pub(crate) fn pack<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    use flate2::{write::GzEncoder, Compression};
    let bin = bincode::serialize(value).map_err(|e| Error::Format(format!("encoding: {e}")))?;
    let mut enc = GzEncoder::new(Vec::with_capacity(bin.len() / 2), Compression::best());
    enc.write_all(&bin)?;
    Ok(enc.finish()?)
}

pub(crate) fn unpack<T: DeserializeOwned>(blob: &[u8]) -> Result<T> {
    use flate2::read::GzDecoder;
    let mut bin = Vec::new();
    GzDecoder::new(blob)
        .take(MAX_BLOB)
        .read_to_end(&mut bin)
        .map_err(|e| Error::Format(format!("decompressing payload (bad or truncated gzip): {e}")))?;
    bincode::deserialize(&bin).map_err(|e| Error::Format(format!("decoding payload: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let v: Vec<(u32, String)> = (0..500).map(|i| (i, format!("token{i}"))).collect();
        let back: Vec<(u32, String)> = unpack(&pack(&v).unwrap()).unwrap();
        assert_eq!(v, back);
    }

    #[test]
    fn rejects_garbage() {
        assert!(unpack::<Vec<u8>>(&[0xde, 0xad, 0xbe, 0xef]).is_err());
    }
}
