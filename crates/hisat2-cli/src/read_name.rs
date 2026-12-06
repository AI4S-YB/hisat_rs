use std::{borrow::Borrow, ops::Deref};

#[derive(Clone, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ReadNameBytes(Vec<u8>);

impl ReadNameBytes {
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn into_vec(self) -> Vec<u8> {
        self.0
    }
}

impl From<Vec<u8>> for ReadNameBytes {
    fn from(value: Vec<u8>) -> Self {
        Self(value)
    }
}

impl From<&[u8]> for ReadNameBytes {
    fn from(value: &[u8]) -> Self {
        Self(value.to_vec())
    }
}

impl From<String> for ReadNameBytes {
    fn from(value: String) -> Self {
        Self(value.into_bytes())
    }
}

impl From<&str> for ReadNameBytes {
    fn from(value: &str) -> Self {
        Self(value.as_bytes().to_vec())
    }
}

impl AsRef<[u8]> for ReadNameBytes {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl Borrow<[u8]> for ReadNameBytes {
    fn borrow(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl Deref for ReadNameBytes {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_bytes()
    }
}

pub fn sam_qname_bytes(name: &[u8], omit_slash_mate: bool, trunc_qname: bool) -> &[u8] {
    let mut end = name.len();
    if omit_slash_mate
        && end >= 2
        && name[end - 2] == b'/'
        && matches!(name[end - 1], b'1' | b'2' | b'3')
    {
        end -= 2;
    }

    if trunc_qname {
        end = end.min(255);
        if let Some(space) = name[..end].iter().position(|byte| is_c_locale_space(*byte)) {
            end = space;
        }
    }

    &name[..end]
}

fn is_c_locale_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashSet};

    use super::{ReadNameBytes, sam_qname_bytes};

    #[test]
    fn read_name_bytes_preserves_owned_bytes() {
        let name = ReadNameBytes::from(vec![b'n', b'a', b'm', b'e', 0xff]);
        assert_eq!(name.as_bytes(), b"name\xff");
        assert_eq!(name.into_vec(), b"name\xff");
    }

    #[test]
    fn conversions_preserve_source_bytes_without_lossy_decoding() {
        assert_eq!(ReadNameBytes::from("name/1").as_bytes(), b"name/1");
        assert_eq!(
            ReadNameBytes::from(String::from("name/2")).as_bytes(),
            b"name/2"
        );
        assert_eq!(
            ReadNameBytes::from(b"name\x80\xff".as_slice()).as_bytes(),
            b"name\x80\xff"
        );
    }

    #[test]
    fn byte_identity_supports_migration_key_and_slice_contracts() {
        let lower = ReadNameBytes::from(b"name\x80".as_slice());
        let upper = ReadNameBytes::from(b"name\xff".as_slice());

        let mut hash_names = HashSet::new();
        hash_names.insert(lower.clone());
        assert!(hash_names.contains(b"name\x80".as_slice()));

        let ordered_names = BTreeSet::from([upper.clone(), lower.clone()]);
        assert_eq!(ordered_names.iter().next(), Some(&lower));
        assert_eq!(AsRef::<[u8]>::as_ref(&upper), b"name\xff");
        assert_eq!(&*upper, b"name\xff");
    }

    #[test]
    fn qname_preserves_non_utf8_bytes() {
        assert_eq!(sam_qname_bytes(b"name\xff", false, true), b"name\xff");
    }

    #[test]
    fn qname_only_removes_mate_suffix_at_full_name_end() {
        assert_eq!(sam_qname_bytes(b"name/1 note", true, true), b"name/1");
        assert_eq!(sam_qname_bytes(b"name/1", true, true), b"name");
        assert_eq!(sam_qname_bytes(b"name/2", true, true), b"name");
        assert_eq!(sam_qname_bytes(b"name/3", true, true), b"name");
        assert_eq!(sam_qname_bytes(b"name/1", false, true), b"name/1");
    }

    #[test]
    fn qname_applies_255_byte_cap_only_when_truncating() {
        let name_255 = vec![b'a'; 255];
        let name_256 = vec![b'a'; 256];

        assert_eq!(sam_qname_bytes(&name_255, false, true), name_255);
        assert_eq!(sam_qname_bytes(&name_256, false, true), &name_256[..255]);
        assert_eq!(sam_qname_bytes(&name_256, false, false), name_256);
    }

    #[test]
    fn qname_truncates_at_each_c_locale_space_byte() {
        for space in [b' ', b'\t', b'\n', 0x0b, 0x0c, b'\r'] {
            let name = [b"name".as_slice(), &[space], b"note"].concat();
            assert_eq!(sam_qname_bytes(&name, false, true), b"name");
        }
    }

    #[test]
    fn qname_no_trunc_keeps_length_and_whitespace_but_removes_terminal_mate() {
        let mut name = vec![b'a'; 256];
        name.extend_from_slice(b" note/3");

        let qname = sam_qname_bytes(&name, true, false);
        assert_eq!(qname, &name[..name.len() - 2]);
        assert_eq!(qname.len(), 261);
        assert!(qname.contains(&b' '));
    }

    #[test]
    fn qname_removes_terminal_mate_before_whitespace_truncation() {
        assert_eq!(sam_qname_bytes(b"name note/1", true, true), b"name");
    }
}
