const RESET_FRAGMENT_LEN: usize = u32::MAX as usize;

pub const HISAT2_DEFAULT_MIN_FRAGMENT_LEN: usize = 0;
pub const HISAT2_DEFAULT_MAX_FRAGMENT_LEN: usize = 1_000;

/// The four paired-end orientation policies from C++ `pe.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PePolicy {
    FF = 1,
    RR,
    FR,
    RF,
}

impl PePolicy {
    /// Map the expected mate orientations used by the HISAT2 CLI to a policy.
    pub const fn from_mate_orientations(mate1_forward: bool, mate2_forward: bool) -> Self {
        match (mate1_forward, mate2_forward) {
            (true, true) => Self::FF,
            (false, false) => Self::RR,
            (true, false) => Self::FR,
            (false, true) => Self::RF,
        }
    }

    /// Return the expected mate 1 and mate 2 orientations on the forward strand.
    pub const fn mate_orientations(self) -> (bool, bool) {
        match self {
            Self::FF => (true, true),
            Self::RR => (false, false),
            Self::FR => (true, false),
            Self::RF => (false, true),
        }
    }

    /// C++ `pePolicyCompat`.
    pub const fn compatible(
        self,
        mate1_left: bool,
        mate1_forward: bool,
        mate2_forward: bool,
    ) -> bool {
        match self {
            Self::FF => mate1_forward == mate2_forward && mate1_forward == mate1_left,
            Self::RR => mate1_forward == mate2_forward && mate1_forward != mate1_left,
            Self::FR => mate1_forward != mate2_forward && mate1_forward == mate1_left,
            Self::RF => mate1_forward != mate2_forward && mate1_forward != mate1_left,
        }
    }

    /// C++ `pePolicyMateDir`; returns `(other_is_left, other_is_forward)`.
    pub const fn mate_direction(
        self,
        aligned_is_mate1: bool,
        aligned_forward: bool,
    ) -> (bool, bool) {
        match self {
            Self::FF => (aligned_is_mate1 != aligned_forward, aligned_forward),
            Self::RR => (aligned_is_mate1 == aligned_forward, aligned_forward),
            Self::FR => (!aligned_forward, !aligned_forward),
            Self::RF => (aligned_forward, !aligned_forward),
        }
    }
}

/// The relative placement class returned by C++ `peClassifyPair`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PeAlignmentClass {
    Normal = 1,
    Overlap,
    Contain,
    Dovetail,
    Discord,
}

/// Paired-end alignment parameters and the C++ pair classifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairedEndPolicy {
    local: bool,
    policy: Option<PePolicy>,
    flipping_ok: bool,
    dovetail_ok: bool,
    contain_ok: bool,
    overlap_ok: bool,
    expand_to_fit: bool,
    max_fragment_len: usize,
    min_fragment_len: usize,
}

impl Default for PairedEndPolicy {
    fn default() -> Self {
        Self {
            local: false,
            policy: None,
            flipping_ok: false,
            dovetail_ok: false,
            contain_ok: false,
            overlap_ok: false,
            expand_to_fit: false,
            max_fragment_len: RESET_FRAGMENT_LEN,
            min_fragment_len: RESET_FRAGMENT_LEN,
        }
    }
}

impl PairedEndPolicy {
    pub fn hisat2_default(policy: PePolicy, local: bool) -> Self {
        Self::new(
            policy,
            HISAT2_DEFAULT_MAX_FRAGMENT_LEN,
            HISAT2_DEFAULT_MIN_FRAGMENT_LEN,
            local,
            false,
            false,
            true,
            true,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        policy: PePolicy,
        max_fragment_len: usize,
        min_fragment_len: usize,
        local: bool,
        flipping_ok: bool,
        dovetail_ok: bool,
        contain_ok: bool,
        overlap_ok: bool,
        expand_to_fit: bool,
    ) -> Self {
        let mut paired_end_policy = Self::default();
        paired_end_policy.init(
            policy,
            max_fragment_len,
            min_fragment_len,
            local,
            flipping_ok,
            dovetail_ok,
            contain_ok,
            overlap_ok,
            expand_to_fit,
        );
        paired_end_policy
    }

    /// Restore the same sentinel state as the C++ default constructor.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init(
        &mut self,
        policy: PePolicy,
        max_fragment_len: usize,
        min_fragment_len: usize,
        local: bool,
        flipping_ok: bool,
        dovetail_ok: bool,
        contain_ok: bool,
        overlap_ok: bool,
        expand_to_fit: bool,
    ) {
        self.policy = Some(policy);
        self.max_fragment_len = max_fragment_len;
        self.min_fragment_len = min_fragment_len;
        self.local = local;
        self.flipping_ok = flipping_ok;
        self.dovetail_ok = dovetail_ok;
        self.contain_ok = contain_ok;
        self.overlap_ok = overlap_ok;
        self.expand_to_fit = expand_to_fit;
    }

    pub const fn policy(&self) -> Option<PePolicy> {
        self.policy
    }

    pub const fn max_fragment_len(&self) -> usize {
        self.max_fragment_len
    }

    pub const fn min_fragment_len(&self) -> usize {
        self.min_fragment_len
    }

    /// Classify a pair using the same orientation and extent rules as C++
    /// `PairedEndPolicy::peClassifyPair`.
    #[allow(clippy::too_many_arguments)]
    pub fn classify_pair(
        &self,
        off1: i64,
        len1: usize,
        fw1: bool,
        off2: i64,
        len2: usize,
        fw2: bool,
    ) -> PeAlignmentClass {
        assert!(len1 > 0);
        assert!(len2 > 0);

        let mut max_fragment_len = self.max_fragment_len;
        if len1 > max_fragment_len && self.expand_to_fit {
            max_fragment_len = len1;
        }
        if len2 > max_fragment_len && self.expand_to_fit {
            max_fragment_len = len2;
        }
        let min_fragment_len = self.min_fragment_len.max(1);

        let one_left = match self.policy {
            Some(PePolicy::FF) => {
                if fw1 != fw2 {
                    return PeAlignmentClass::Discord;
                }
                fw1
            }
            Some(PePolicy::RR) => {
                if fw1 != fw2 {
                    return PeAlignmentClass::Discord;
                }
                !fw1
            }
            Some(PePolicy::FR) => {
                if fw1 == fw2 {
                    return PeAlignmentClass::Discord;
                }
                fw1
            }
            Some(PePolicy::RF) => {
                if fw1 == fw2 {
                    return PeAlignmentClass::Discord;
                }
                !fw1
            }
            None => false,
        };

        let len1 = i64::try_from(len1).expect("mate 1 length exceeds C++ int64_t");
        let len2 = i64::try_from(len2).expect("mate 2 length exceeds C++ int64_t");
        let end1 = off1
            .checked_add(len1)
            .expect("mate 1 reference extent exceeds C++ int64_t");
        let end2 = off2
            .checked_add(len2)
            .expect("mate 2 reference extent exceeds C++ int64_t");

        let fragment_low = off1.min(off2);
        let fragment_high = end1.max(end2);
        assert!(fragment_high > fragment_low);
        let fragment_len = usize::try_from(fragment_high - fragment_low)
            .expect("paired fragment length exceeds Rust usize");
        if fragment_len > max_fragment_len || fragment_len < min_fragment_len {
            return PeAlignmentClass::Discord;
        }

        let lo1 = off1;
        let hi1 = end1 - 1;
        let lo2 = off2;
        let hi2 = end2 - 1;
        let containment = (lo1 >= lo2 && hi1 <= hi2) || (lo2 >= lo1 && hi2 <= hi1);

        let mut class = PeAlignmentClass::Normal;
        let overlap = (lo1 <= lo2 && hi1 >= lo2) || (lo1 <= hi2 && hi1 >= hi2) || containment;
        if overlap {
            if !self.overlap_ok {
                return PeAlignmentClass::Discord;
            }
            class = PeAlignmentClass::Overlap;
        }

        if !overlap && ((one_left && lo2 < lo1) || (!one_left && lo1 < lo2)) {
            return PeAlignmentClass::Discord;
        }

        if containment {
            if !self.contain_ok {
                return PeAlignmentClass::Discord;
            }
            class = PeAlignmentClass::Contain;
        }

        let dovetail =
            (one_left && (hi1 > hi2 || lo2 < lo1)) || (!one_left && (hi2 > hi1 || lo1 < lo2));
        if dovetail {
            if !self.dovetail_ok {
                return PeAlignmentClass::Discord;
            }
            class = PeAlignmentClass::Dovetail;
        }

        class
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy_with(
        policy: PePolicy,
        dovetail_ok: bool,
        contain_ok: bool,
        overlap_ok: bool,
        expand_to_fit: bool,
    ) -> PairedEndPolicy {
        PairedEndPolicy::new(
            policy,
            1_000,
            0,
            false,
            false,
            dovetail_ok,
            contain_ok,
            overlap_ok,
            expand_to_fit,
        )
    }

    #[test]
    fn maps_mate_orientations_to_policies() {
        for (mate1_forward, mate2_forward, expected) in [
            (true, true, PePolicy::FF),
            (false, false, PePolicy::RR),
            (true, false, PePolicy::FR),
            (false, true, PePolicy::RF),
        ] {
            assert_eq!(
                PePolicy::from_mate_orientations(mate1_forward, mate2_forward),
                expected
            );
            assert_eq!(expected.mate_orientations(), (mate1_forward, mate2_forward));
        }
    }

    #[test]
    fn matches_cxx_policy_compatibility_and_mate_direction() {
        for policy in [PePolicy::FF, PePolicy::RR, PePolicy::FR, PePolicy::RF] {
            for mate1_left in [false, true] {
                for mate1_forward in [false, true] {
                    for mate2_forward in [false, true] {
                        let expected = match policy {
                            PePolicy::FF => {
                                mate1_forward == mate2_forward && mate1_forward == mate1_left
                            }
                            PePolicy::RR => {
                                mate1_forward == mate2_forward && mate1_forward != mate1_left
                            }
                            PePolicy::FR => {
                                mate1_forward != mate2_forward && mate1_forward == mate1_left
                            }
                            PePolicy::RF => {
                                mate1_forward != mate2_forward && mate1_forward != mate1_left
                            }
                        };
                        assert_eq!(
                            policy.compatible(mate1_left, mate1_forward, mate2_forward),
                            expected,
                            "policy={policy:?} mate1_left={mate1_left} mate1_forward={mate1_forward} mate2_forward={mate2_forward}"
                        );
                    }
                }
            }
        }

        for policy in [PePolicy::FF, PePolicy::RR, PePolicy::FR, PePolicy::RF] {
            for aligned_is_mate1 in [false, true] {
                for aligned_forward in [false, true] {
                    let expected = match policy {
                        PePolicy::FF => (aligned_is_mate1 != aligned_forward, aligned_forward),
                        PePolicy::RR => (aligned_is_mate1 == aligned_forward, aligned_forward),
                        PePolicy::FR => (!aligned_forward, !aligned_forward),
                        PePolicy::RF => (aligned_forward, !aligned_forward),
                    };
                    assert_eq!(
                        policy.mate_direction(aligned_is_mate1, aligned_forward),
                        expected,
                        "policy={policy:?} aligned_is_mate1={aligned_is_mate1} aligned_forward={aligned_forward}"
                    );
                }
            }
        }
    }

    #[test]
    fn reset_restores_cxx_sentinel_state() {
        let mut policy = policy_with(PePolicy::FR, false, true, true, true);

        policy.reset();

        assert_eq!(policy.policy(), None);
        assert_eq!(policy.max_fragment_len(), RESET_FRAGMENT_LEN);
        assert_eq!(policy.min_fragment_len(), RESET_FRAGMENT_LEN);
        assert!(!policy.local);
        assert!(!policy.flipping_ok);
        assert!(!policy.dovetail_ok);
        assert!(!policy.contain_ok);
        assert!(!policy.overlap_ok);
        assert!(!policy.expand_to_fit);
    }

    #[test]
    fn classifies_coordinate_sorted_policy_orientations() {
        for (policy, fw1, fw2) in [
            (PePolicy::FR, true, false),
            (PePolicy::RF, false, true),
            (PePolicy::FF, true, true),
            (PePolicy::RR, false, false),
        ] {
            assert_eq!(
                policy_with(policy, false, true, true, true)
                    .classify_pair(100, 50, fw1, 200, 50, fw2),
                PeAlignmentClass::Normal,
                "policy={policy:?}"
            );
        }
    }

    #[test]
    fn rejects_wrong_orientation_or_relative_order() {
        let policy = policy_with(PePolicy::FR, false, true, true, true);

        assert_eq!(
            policy.classify_pair(100, 50, true, 200, 50, true),
            PeAlignmentClass::Discord
        );
        assert_eq!(
            policy.classify_pair(100, 50, false, 200, 50, true),
            PeAlignmentClass::Discord
        );
    }

    #[test]
    fn matches_cxx_classifier_coordinate_boundaries() {
        let policy =
            PairedEndPolicy::new(PePolicy::FR, 200, 100, false, true, true, true, true, true);

        for (off2, len2, expected) in [
            (150, 50, PeAlignmentClass::Normal),
            (149, 50, PeAlignmentClass::Discord),
            (149, 51, PeAlignmentClass::Overlap),
            (100, 100, PeAlignmentClass::Contain),
            (99, 101, PeAlignmentClass::Dovetail),
            (299, 1, PeAlignmentClass::Normal),
            (1, 50, PeAlignmentClass::Discord),
            (250, 50, PeAlignmentClass::Normal),
            (250, 51, PeAlignmentClass::Discord),
        ] {
            assert_eq!(
                policy.classify_pair(100, 50, true, off2, len2, false),
                expected,
                "mate2 offset={off2} length={len2}"
            );
        }

        for (off1, len1, expected) in [
            (200, 50, PeAlignmentClass::Normal),
            (201, 49, PeAlignmentClass::Discord),
            (200, 51, PeAlignmentClass::Overlap),
            (200, 100, PeAlignmentClass::Contain),
            (200, 101, PeAlignmentClass::Dovetail),
            (100, 1, PeAlignmentClass::Normal),
            (400, 50, PeAlignmentClass::Discord),
            (100, 50, PeAlignmentClass::Normal),
            (99, 51, PeAlignmentClass::Discord),
        ] {
            assert_eq!(
                policy.classify_pair(off1, len1, true, 250, 50, false),
                expected,
                "mate1 offset={off1} length={len1}"
            );
        }
    }

    #[test]
    fn applies_overlap_containment_and_dovetail_settings_in_cxx_order() {
        assert_eq!(
            policy_with(PePolicy::FR, false, true, true, true)
                .classify_pair(100, 100, true, 150, 100, false),
            PeAlignmentClass::Overlap
        );
        assert_eq!(
            policy_with(PePolicy::FR, false, true, false, true)
                .classify_pair(100, 100, true, 150, 100, false),
            PeAlignmentClass::Discord
        );
        assert_eq!(
            policy_with(PePolicy::FR, false, true, true, true)
                .classify_pair(100, 1_200, true, 1_100, 200, false),
            PeAlignmentClass::Contain
        );
        assert_eq!(
            policy_with(PePolicy::FR, false, false, true, true)
                .classify_pair(100, 1_200, true, 1_100, 200, false),
            PeAlignmentClass::Discord
        );
        assert_eq!(
            policy_with(PePolicy::FR, true, true, true, true)
                .classify_pair(100, 150, true, 120, 50, false),
            PeAlignmentClass::Dovetail
        );
        assert_eq!(
            policy_with(PePolicy::FR, false, true, true, true)
                .classify_pair(100, 150, true, 120, 50, false),
            PeAlignmentClass::Discord
        );
    }

    #[test]
    fn enforces_fragment_bounds_and_expand_to_fit() {
        assert_eq!(
            policy_with(PePolicy::FR, false, true, true, false)
                .classify_pair(100, 1_200, true, 1_100, 200, false),
            PeAlignmentClass::Discord
        );
        assert_eq!(
            policy_with(PePolicy::FR, false, true, true, true)
                .classify_pair(100, 1_200, true, 1_100, 200, false),
            PeAlignmentClass::Contain
        );
        assert_eq!(
            PairedEndPolicy::new(
                PePolicy::FR,
                1_000,
                500,
                false,
                false,
                false,
                true,
                true,
                true,
            )
            .classify_pair(100, 50, true, 200, 50, false),
            PeAlignmentClass::Discord
        );
    }
}
