//! Mechanical quality-encoding conversions from the C++ authority.
//!
//! Authority:
//! - `hisat2origin/qual.h:31-50` (`phredcToPhredq`, `solexaToPhred`)
//! - `hisat2origin/qual.h:102-172` (`charToPhred33`, `intToPhred33`)
//! - `hisat2origin/qual.cpp:57-84` (`solToPhred`)
//! - `hisat2origin/pat.cpp:699,1008-1009,1063-1064,1461-1462,1482-1483`
//! - `hisat2origin/read_qseq.cpp:156-157,177-178`
//! - `hisat2origin/Makefile:180,381-383` (release assertions are disabled)

use std::error::Error;
use std::fmt;

// Exact `solToPhred[]` entries for Solexa values -10 through 9.  The C++
// table is the identity mapping from 10 through 255.
const SOLEXA_TO_PHRED_BELOW_TEN: [u8; 20] = [
    0, 1, 1, 1, 1, 1, 1, 2, 2, 3, // -10 through -1
    3, 4, 4, 5, 5, 6, 7, 8, 9, 10, // 0 through 9
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityEncodingError {
    AsciiSpace,
    InvalidSolexaAscii { ascii: i32, converted: i32 },
    InvalidPhred64Ascii { ascii: i32 },
    InvalidPhred33Ascii { ascii: i32 },
    NegativePhred { quality: i32 },
    SolexaQualityAtLeast256 { quality: i32 },
}

impl fmt::Display for QualityEncodingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AsciiSpace => write!(
                f,
                "Saw a space but expected an ASCII-encoded quality value.\n\
                 Are quality values formatted as integers?  If so, try --integer-quals."
            ),
            Self::InvalidSolexaAscii { ascii, converted } => write!(
                f,
                "Saw ASCII character {ascii} but expected 64-based Solexa qual (converts to {converted}).\n\
                 Try not specifying --solexa-quals."
            ),
            Self::InvalidPhred64Ascii { ascii } => write!(
                f,
                "Saw ASCII character {ascii} but expected 64-based Phred qual.\n\
                 Try not specifying --solexa1.3-quals/--phred64-quals."
            ),
            Self::InvalidPhred33Ascii { ascii } => {
                write!(
                    f,
                    "Saw ASCII character {ascii} but expected 33-based Phred qual."
                )
            }
            Self::NegativePhred { quality } => {
                write!(f, "Saw negative Phred quality {quality}.")
            }
            Self::SolexaQualityAtLeast256 { quality } => {
                write!(f, "Solexa quality {quality} violates assert_lt(sol, 256).")
            }
        }
    }
}

impl Error for QualityEncodingError {}

/// C++ `phredcToPhredq`, `hisat2origin/qual.h:31-34`.
pub const fn phredc_to_phredq(ascii: u8) -> u8 {
    if ascii >= 33 { ascii - 33 } else { 0 }
}

/// C++ `solexaToPhred`, `hisat2origin/qual.h:36-50`, using the exact lookup
/// values from `hisat2origin/qual.cpp:57-84`.
pub fn solexa_to_phred(quality: i32) -> Result<u8, QualityEncodingError> {
    if quality >= 256 {
        return Err(QualityEncodingError::SolexaQualityAtLeast256 { quality });
    }
    if quality < -10 {
        return Ok(0);
    }
    if quality < 10 {
        return Ok(SOLEXA_TO_PHRED_BELOW_TEN[(quality + 10) as usize]);
    }
    Ok(quality as u8)
}

/// C++ `charToPhred33`, `hisat2origin/qual.h:102-147`.
///
/// Production call sites: `hisat2origin/pat.cpp:699,1063-1064,1482-1483` and
/// `hisat2origin/read_qseq.cpp:177-178`.
///
/// The authoritative x86-64 GCC build uses signed `char`.  Input bytes are
/// therefore converted through an 8-bit signed value before applying the C++
/// comparisons and diagnostics.
pub fn char_to_phred33(
    ascii: u8,
    solexa_qualities: bool,
    phred64_qualities: bool,
) -> Result<u8, QualityEncodingError> {
    let c = cpp_signed_char_from_byte(ascii);
    if c == i32::from(b' ') {
        return Err(QualityEncodingError::AsciiSpace);
    }

    if solexa_qualities {
        let converted = i32::from(solexa_to_phred(c - 64)?) + 33;
        let returned = cpp_signed_char_from_i32(converted);
        if returned < 33 {
            return Err(QualityEncodingError::InvalidSolexaAscii {
                ascii: c,
                converted: returned,
            });
        }
        return Ok(returned as u8);
    }

    if phred64_qualities {
        if c < 64 {
            return Err(QualityEncodingError::InvalidPhred64Ascii { ascii: c });
        }
        return Ok((c - (64 - 33)) as u8);
    }

    if c < 33 {
        return Err(QualityEncodingError::InvalidPhred33Ascii { ascii: c });
    }
    Ok(c as u8)
}

/// C++ `intToPhred33`, `hisat2origin/qual.h:149-172`.
///
/// Every production caller immediately applies `assert_geq(c, 33)` to the
/// returned signed `char` (`pat.cpp:1008-1009,1461-1462` and
/// `read_qseq.cpp:156-157`).  This function preserves the raw C++ return byte;
/// the tests separately pin the signed-char assertion boundary because release
/// authority builds compile that assertion out with `-DNDEBUG`
/// (`Makefile:180,381-383`).
pub fn int_to_phred33(quality: i32, solexa_qualities: bool) -> Result<u8, QualityEncodingError> {
    let encoded = if solexa_qualities {
        i32::from(solexa_to_phred(quality)?) + 33
    } else {
        if quality < 0 {
            return Err(QualityEncodingError::NegativePhred { quality });
        }
        quality.min(93) + 33
    };

    if encoded < 33 {
        return Err(QualityEncodingError::NegativePhred {
            quality: encoded - 33,
        });
    }

    Ok(encoded as u8)
}

const fn cpp_signed_char_from_byte(value: u8) -> i32 {
    (value as i8) as i32
}

const fn cpp_signed_char_from_i32(value: i32) -> i32 {
    cpp_signed_char_from_byte(value as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    // `hisat2origin/qual.h:31-34`.
    #[test]
    fn phredc_to_phredq_matches_cpp_unsigned_byte_boundaries() {
        assert_eq!(phredc_to_phredq(0), 0);
        assert_eq!(phredc_to_phredq(32), 0);
        assert_eq!(phredc_to_phredq(33), 0);
        assert_eq!(phredc_to_phredq(34), 1);
        assert_eq!(phredc_to_phredq(255), 222);
    }

    // `hisat2origin/qual.h:46-50`; table: `hisat2origin/qual.cpp:57-84`.
    #[test]
    fn solexa_to_phred_matches_every_cpp_table_entry_and_assert_boundary() {
        assert_eq!(solexa_to_phred(i32::MIN), Ok(0));
        assert_eq!(solexa_to_phred(-11), Ok(0));

        for (offset, expected) in SOLEXA_TO_PHRED_BELOW_TEN.into_iter().enumerate() {
            assert_eq!(solexa_to_phred(offset as i32 - 10), Ok(expected));
        }
        for quality in 10..=255 {
            assert_eq!(solexa_to_phred(quality), Ok(quality as u8));
        }

        assert_eq!(
            solexa_to_phred(256),
            Err(QualityEncodingError::SolexaQualityAtLeast256 { quality: 256 })
        );
        assert_eq!(
            solexa_to_phred(i32::MAX),
            Err(QualityEncodingError::SolexaQualityAtLeast256 { quality: i32::MAX })
        );
    }

    // `hisat2origin/qual.h:106-112`.
    #[test]
    fn ascii_space_error_precedes_all_quality_modes() {
        for (solexa, phred64) in [(false, false), (false, true), (true, false), (true, true)] {
            assert_eq!(
                char_to_phred33(b' ', solexa, phred64),
                Err(QualityEncodingError::AsciiSpace)
            );
        }
    }

    // `hisat2origin/qual.h:137-146`.
    #[test]
    fn phred33_ascii_boundaries_match_signed_cpp_char() {
        assert_eq!(
            char_to_phred33(0, false, false),
            Err(QualityEncodingError::InvalidPhred33Ascii { ascii: 0 })
        );
        assert_eq!(
            char_to_phred33(32, false, false),
            Err(QualityEncodingError::AsciiSpace)
        );
        assert_eq!(char_to_phred33(33, false, false), Ok(33));
        assert_eq!(char_to_phred33(34, false, false), Ok(34));
        assert_eq!(char_to_phred33(127, false, false), Ok(127));
        assert_eq!(
            char_to_phred33(128, false, false),
            Err(QualityEncodingError::InvalidPhred33Ascii { ascii: -128 })
        );
        assert_eq!(
            char_to_phred33(255, false, false),
            Err(QualityEncodingError::InvalidPhred33Ascii { ascii: -1 })
        );
    }

    // `hisat2origin/qual.h:126-136`.
    #[test]
    fn phred64_ascii_boundaries_match_signed_cpp_char() {
        assert_eq!(
            char_to_phred33(63, false, true),
            Err(QualityEncodingError::InvalidPhred64Ascii { ascii: 63 })
        );
        assert_eq!(char_to_phred33(64, false, true), Ok(33));
        assert_eq!(char_to_phred33(65, false, true), Ok(34));
        assert_eq!(char_to_phred33(127, false, true), Ok(96));
        assert_eq!(
            char_to_phred33(128, false, true),
            Err(QualityEncodingError::InvalidPhred64Ascii { ascii: -128 })
        );
        assert_eq!(
            char_to_phred33(255, false, true),
            Err(QualityEncodingError::InvalidPhred64Ascii { ascii: -1 })
        );
    }

    // `hisat2origin/qual.h:113-125`.
    #[test]
    fn solexa_ascii_boundaries_and_mode_precedence_match_cpp() {
        assert_eq!(char_to_phred33(0, true, false), Ok(33));
        assert_eq!(char_to_phred33(31, true, false), Ok(33));
        assert_eq!(char_to_phred33(33, true, false), Ok(33));
        assert_eq!(char_to_phred33(53, true, false), Ok(33));
        assert_eq!(char_to_phred33(54, true, false), Ok(33));
        assert_eq!(char_to_phred33(63, true, false), Ok(36));
        assert_eq!(char_to_phred33(64, true, false), Ok(36));
        assert_eq!(char_to_phred33(73, true, false), Ok(43));
        assert_eq!(char_to_phred33(74, true, false), Ok(43));
        assert_eq!(char_to_phred33(127, true, false), Ok(96));
        assert_eq!(char_to_phred33(128, true, false), Ok(33));
        assert_eq!(char_to_phred33(255, true, false), Ok(33));

        assert_eq!(char_to_phred33(63, true, true), Ok(36));
    }

    // `hisat2origin/qual.h:153-171`, especially `161-169`.
    #[test]
    fn integer_phred_boundaries_match_cpp_saturation_and_errors() {
        assert_eq!(
            int_to_phred33(i32::MIN, false),
            Err(QualityEncodingError::NegativePhred { quality: i32::MIN })
        );
        assert_eq!(
            int_to_phred33(-1, false),
            Err(QualityEncodingError::NegativePhred { quality: -1 })
        );
        assert_eq!(int_to_phred33(0, false), Ok(33));
        assert_eq!(int_to_phred33(1, false), Ok(34));
        assert_eq!(int_to_phred33(93, false), Ok(126));
        assert_eq!(int_to_phred33(94, false), Ok(126));
        assert_eq!(int_to_phred33(i32::MAX, false), Ok(126));
    }

    // `hisat2origin/qual.h:153-171`; caller assertions: `pat.cpp:1008-1009,
    // 1461-1462`, `read_qseq.cpp:156-157`; release `-DNDEBUG`: `Makefile:180`.
    #[test]
    fn integer_solexa_boundaries_preserve_raw_char_return_and_call_site_assertion() {
        assert_eq!(int_to_phred33(i32::MIN, true), Ok(33));
        assert_eq!(int_to_phred33(-11, true), Ok(33));
        assert_eq!(int_to_phred33(-10, true), Ok(33));
        assert_eq!(int_to_phred33(-9, true), Ok(34));
        assert_eq!(int_to_phred33(0, true), Ok(36));
        assert_eq!(int_to_phred33(9, true), Ok(43));
        assert_eq!(int_to_phred33(10, true), Ok(43));
        assert_eq!(int_to_phred33(93, true), Ok(126));
        assert_eq!(int_to_phred33(94, true), Ok(127));
        assert_eq!(int_to_phred33(95, true), Ok(128));
        assert_eq!(int_to_phred33(255, true), Ok(32));
        assert_eq!(cpp_signed_char_from_byte(127), 127);
        assert_eq!(cpp_signed_char_from_byte(128), -128);
        assert_eq!(cpp_signed_char_from_byte(32), 32);
        assert_eq!(
            int_to_phred33(256, true),
            Err(QualityEncodingError::SolexaQualityAtLeast256 { quality: 256 })
        );
    }

    // Explicit diagnostics: `hisat2origin/qual.h:108-143,166-168`.
    #[test]
    fn explicit_cpp_diagnostics_are_preserved() {
        assert_eq!(
            QualityEncodingError::AsciiSpace.to_string(),
            "Saw a space but expected an ASCII-encoded quality value.\nAre quality values formatted as integers?  If so, try --integer-quals."
        );
        assert_eq!(
            QualityEncodingError::InvalidSolexaAscii {
                ascii: 200,
                converted: -23,
            }
            .to_string(),
            "Saw ASCII character 200 but expected 64-based Solexa qual (converts to -23).\nTry not specifying --solexa-quals."
        );
        assert_eq!(
            QualityEncodingError::InvalidPhred64Ascii { ascii: 63 }.to_string(),
            "Saw ASCII character 63 but expected 64-based Phred qual.\nTry not specifying --solexa1.3-quals/--phred64-quals."
        );
        assert_eq!(
            QualityEncodingError::InvalidPhred33Ascii { ascii: 32 }.to_string(),
            "Saw ASCII character 32 but expected 33-based Phred qual."
        );
        assert_eq!(
            QualityEncodingError::NegativePhred { quality: -1 }.to_string(),
            "Saw negative Phred quality -1."
        );
    }
}
