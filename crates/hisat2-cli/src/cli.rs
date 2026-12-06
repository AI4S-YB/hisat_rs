use std::error::Error;
use std::fmt;
use std::ops::Deref;

use crate::hisat2_scoring::{
    HISAT2_454_READ_GAP_CONSTANT, HISAT2_454_READ_GAP_LINEAR, HISAT2_454_REFERENCE_GAP_CONSTANT,
    HISAT2_454_REFERENCE_GAP_LINEAR, HISAT2_DEFAULT_GAP_BARRIER, HISAT2_DEFAULT_MATCH_BONUS,
    HISAT2_DEFAULT_MISMATCH_PENALTY_MAX, HISAT2_DEFAULT_MISMATCH_PENALTY_MIN,
    HISAT2_DEFAULT_N_PENALTY, HISAT2_DEFAULT_READ_GAP_LINEAR, HISAT2_DEFAULT_REFERENCE_GAP_LINEAR,
    Hisat2BwaSwLike, Hisat2CliScoring, Hisat2NCeil, Hisat2PenaltyModel, Hisat2ScoreMin,
};
use crate::pe::{
    HISAT2_DEFAULT_MAX_FRAGMENT_LEN, HISAT2_DEFAULT_MIN_FRAGMENT_LEN, PairedEndPolicy, PePolicy,
};
use crate::simple_func::{SimpleFunc, SimpleFuncType};
use crate::transcriptome_policy::{
    DEFAULT_MIN_ANCHOR_LEN, DEFAULT_MIN_ANCHOR_LEN_NONCANONICAL, RnaStrandness, TranscriptomePolicy,
};

const HISAT2_DEFAULT_MIN_INTRON_LEN: usize = 20;
const HISAT2_DEFAULT_MAX_INTRON_LEN: usize = 500_000;
const HISAT2_VERSION: &str = "2.2.2";

const DEFAULT_SEED_LEN: i32 = 22;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeedAlignmentPolicy {
    pub fail_streak: usize,
    pub seed_rounds: usize,
    pub seed_mms: i32,
    pub seed_len: i32,
    pub interval: SimpleFunc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeedMismatchAdjustment {
    pub original_mms: i32,
    pub seed_len: i32,
    pub effective_mms: i32,
}

impl SeedMismatchAdjustment {
    pub fn warning(self) -> String {
        format!(
            "Warning: seed mismatches ({}) is less than seed length ({}); setting mismatches to {} instead",
            self.original_mms,
            self.seed_len,
            self.original_mms.wrapping_sub(1)
        )
    }
}

impl SeedAlignmentPolicy {
    fn preset(preset: SeedPreset, local_align: bool) -> Self {
        let (fail_streak, seed_rounds, seed_len, interval_constant, interval_coefficient) =
            match (preset, local_align) {
                (SeedPreset::VeryFast, false) => (5, 1, 22, 0.0, 2.50),
                (SeedPreset::Fast, false) => (10, 2, 22, 0.0, 2.50),
                (SeedPreset::Sensitive, false) => (15, 2, 22, 1.0, 1.15),
                (SeedPreset::VerySensitive, false) => (20, 3, 20, 1.0, 0.50),
                (SeedPreset::VeryFast, true) => (5, 1, 25, 1.0, 2.00),
                (SeedPreset::Fast, true) => (10, 2, 22, 1.0, 1.75),
                (SeedPreset::Sensitive, true) => (15, 2, 20, 1.0, 0.75),
                (SeedPreset::VerySensitive, true) => (20, 3, 20, 1.0, 0.50),
            };
        Self {
            fail_streak,
            seed_rounds,
            seed_mms: 0,
            seed_len,
            interval: SimpleFunc::new(
                SimpleFuncType::Sqrt,
                1.0,
                f64::MAX,
                interval_constant,
                interval_coefficient,
            ),
        }
    }

    pub(crate) fn default_for_local(local_align: bool) -> Self {
        Self::preset(SeedPreset::Sensitive, local_align)
    }
}

impl Default for SeedAlignmentPolicy {
    fn default() -> Self {
        Self::preset(SeedPreset::Sensitive, false)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeedPreset {
    VeryFast,
    Fast,
    Sensitive,
    VerySensitive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeedPresetMode {
    Fixed(bool),
    FinalAlignmentMode,
}

impl SeedPresetMode {
    const fn local(self, final_local_align: bool) -> bool {
        match self {
            Self::Fixed(local) => local,
            Self::FinalAlignmentMode => final_local_align,
        }
    }
}

const ARG_DESC: &str = include_str!("arg_desc.txt");

const BASIC_WRAPPER_USAGE: &str = concat!(
    "HISAT2 version 2.2.2 by Daehwan Kim (infphilo@gmail.com, www.ccb.jhu.edu/people/infphilo)\n",
    "Usage: \n",
    "  hisat2 [options]* -x <ht2-idx> {-1 <m1> -2 <m2> | -U <r>} [-S <sam>]\n",
    "\n",
    "  <ht2-idx>  Index filename prefix (minus trailing .X.ht2).\n",
    "  <m1>       Files with #1 mates, paired with files in <m2>.\n",
    "             Could be gzip'ed (extension: .gz) or bzip2'ed (extension: .bz2).\n",
    "  <m2>       Files with #2 mates, paired with files in <m1>.\n",
    "             Could be gzip'ed (extension: .gz) or bzip2'ed (extension: .bz2).\n",
    "  <r>        Files with unpaired reads.\n",
    "             Could be gzip'ed (extension: .gz) or bzip2'ed (extension: .bz2).\n",
    "  <sam>      File for SAM output (default: stdout)\n",
    "\n",
    "  <m1>, <m2>, <r> can be comma-separated lists (no whitespace) and can be\n",
    "  specified many times.  E.g. '-U file1.fq,file2.fq -U file3.fq'.\n",
    "\n",
    "Options (defaults in parentheses):\n",
    "\n",
    " Input:\n",
    "  -q                 query input files are FASTQ .fq/.fastq (default)\n",
    "  --qseq             query input files are in Illumina's qseq format\n",
    "  -f                 query input files are (multi-)FASTA .fa/.mfa\n",
    "  -r                 query input files are raw one-sequence-per-line\n",
    "  -c                 <m1>, <m2>, <r> are sequences themselves, not files\n",
    "  -s/--skip <int>    skip the first <int> reads/pairs in the input (none)\n",
    "  -u/--upto <int>    stop after first <int> reads/pairs (no limit)\n",
    "  -5/--trim5 <int>   trim <int> bases from 5'/left end of reads (0)\n",
    "  -3/--trim3 <int>   trim <int> bases from 3'/right end of reads (0)\n",
    "  --phred33          qualities are Phred+33 (default)\n",
    "  --phred64          qualities are Phred+64\n",
    "  --int-quals        qualities encoded as space-delimited integers\n",
    "\n",
    " Presets:                 Same as:\n",
    "   --fast                 --no-repeat-index\n",
    "   --sensitive            --bowtie2-dp 1 -k 30 --score-min L,0,-0.5\n",
    "   --very-sensitive       --bowtie2-dp 2 -k 50 --score-min L,0,-1\n",
    "\n",
    " Alignment:\n",
    "  --bowtie2-dp <int> use Bowtie2's dynamic programming alignment algorithm (0) - 0: no dynamic programming, 1: conditional dynamic programming, and 2: unconditional dynamic programming (slowest)\n",
    "  --n-ceil <func>    func for max # non-A/C/G/Ts permitted in aln (L,0,0.15)\n",
    "  --ignore-quals     treat all quality values as 30 on Phred scale (off)\n",
    "  --nofw             do not align forward (original) version of read (off)\n",
    "  --norc             do not align reverse-complement version of read (off)\n",
    "  --no-repeat-index  do not use repeat index\n",
    "\n",
    " Spliced Alignment:\n",
    "  --pen-cansplice <int>              penalty for a canonical splice site (0)\n",
    "  --pen-noncansplice <int>           penalty for a non-canonical splice site (12)\n",
    "  --pen-canintronlen <func>          penalty for long introns (G,-8,1) with canonical splice sites\n",
    "  --pen-noncanintronlen <func>       penalty for long introns (G,-8,1) with noncanonical splice sites\n",
    "  --min-intronlen <int>              minimum intron length (20)\n",
    "  --max-intronlen <int>              maximum intron length (500000)\n",
    "  --known-splicesite-infile <path>   provide a list of known splice sites\n",
    "  --novel-splicesite-outfile <path>  report a list of splice sites\n",
    "  --novel-splicesite-infile <path>   provide a list of novel splice sites\n",
    "  --no-temp-splicesite               disable the use of splice sites found\n",
    "  --no-spliced-alignment             disable spliced alignment\n",
    "  --rna-strandness <string>          specify strand-specific information (unstranded)\n",
    "  --tmo                              reports only those alignments within known transcriptome\n",
    "  --dta                              reports alignments tailored for transcript assemblers\n",
    "  --dta-cufflinks                    reports alignments tailored specifically for cufflinks\n",
    "  --avoid-pseudogene                 tries to avoid aligning reads to pseudogenes (experimental option)\n",
    "  --no-templatelen-adjustment        disables template length adjustment for RNA-seq reads\n",
    "\n",
    " Scoring:\n",
    "  --mp <int>,<int>   max and min penalties for mismatch; lower qual = lower penalty <6,2>\n",
    "  --sp <int>,<int>   max and min penalties for soft-clipping; lower qual = lower penalty <2,1>\n",
    "  --no-softclip      no soft-clipping\n",
    "  --np <int>         penalty for non-A/C/G/Ts in read/ref (1)\n",
    "  --rdg <int>,<int>  read gap open, extend penalties (5,3)\n",
    "  --rfg <int>,<int>  reference gap open, extend penalties (5,3)\n",
    "  --score-min <func> min acceptable alignment score w/r/t read length\n",
    "                     (L,0.0,-0.2)\n",
    "\n",
    " Reporting:\n",
    "  -k <int>           It searches for at most <int> distinct, primary alignments for each read. Primary alignments mean \n",
    "                     alignments whose alignment score is equal to or higher than any other alignments. The search terminates \n",
    "                     when it cannot find more distinct valid alignments, or when it finds <int>, whichever happens first. \n",
    "                     The alignment score for a paired-end alignment equals the sum of the alignment scores of \n",
    "                     the individual mates. Each reported read or pair alignment beyond the first has the SAM ‘secondary’ bit \n",
    "                     (which equals 256) set in its FLAGS field. For reads that have more than <int> distinct, \n",
    "                     valid alignments, hisat2 does not guarantee that the <int> alignments reported are the best possible \n",
    "                     in terms of alignment score. Default: 5 (linear index) or 10 (graph index).\n",
    "                     Note: HISAT2 is not designed with large values for -k in mind, and when aligning reads to long, \n",
    "                     repetitive genomes, large -k could make alignment much slower.\n",
    "  --max-seeds <int>  HISAT2, like other aligners, uses seed-and-extend approaches. HISAT2 tries to extend seeds to \n",
    "                     full-length alignments. In HISAT2, --max-seeds is used to control the maximum number of seeds that \n",
    "                     will be extended. For DNA-read alignment (--no-spliced-alignment), HISAT2 extends up to these many seeds\n",
    "                     and skips the rest of the seeds. For RNA-read alignment, HISAT2 skips extending seeds and reports \n",
    "                     no alignments if the number of seeds is larger than the number specified with the option, \n",
    "                     to be compatible with previous versions of HISAT2. Large values for --max-seeds may improve alignment \n",
    "                     sensitivity, but HISAT2 is not designed with large values for --max-seeds in mind, and when aligning \n",
    "                     reads to long, repetitive genomes, large --max-seeds could make alignment much slower. \n",
    "                     The default value is the maximum of 5 and the value that comes with -k times 2.\n",
    "  -a/--all           HISAT2 reports all alignments it can find. Using the option is equivalent to using both --max-seeds \n",
    "                     and -k with the maximum value that a 64-bit signed integer can represent (9,223,372,036,854,775,807).\n",
    "  --repeat           report alignments to repeat sequences directly\n",
    "\n",
    " Paired-end:\n",
    "  -I/--minins <int>  minimum fragment length (0), only valid with --no-spliced-alignment\n",
    "  -X/--maxins <int>  maximum fragment length (500), only valid with --no-spliced-alignment\n",
    "  --fr/--rf/--ff     -1, -2 mates align fw/rev, rev/fw, fw/fw (--fr)\n",
    "  --no-mixed         suppress unpaired alignments for paired reads\n",
    "  --no-discordant    suppress discordant alignments for paired reads\n",
    "\n",
    " Output:\n",
    "  -t/--time          print wall-clock time taken by search phases\n",
    "  --un <path>           write unpaired reads that didn't align to <path>\n",
    "  --al <path>           write unpaired reads that aligned at least once to <path>\n",
    "  --un-conc <path>      write pairs that didn't align concordantly to <path>\n",
    "  --al-conc <path>      write pairs that aligned concordantly at least once to <path>\n",
    "  (Note: for --un, --al, --un-conc, or --al-conc, add '-gz' to the option name, e.g.\n",
    "  --un-gz <path>, to gzip compress output, or add '-bz2' to bzip2 compress output.)\n",
    "  --summary-file <path> print alignment summary to this file.\n",
    "  --new-summary         print alignment summary in a new style, which is more machine-friendly.\n",
    "  --quiet               print nothing to stderr except serious errors\n",
    "  --met-file <path>     send metrics to file at <path> (off)\n",
    "  --met-stderr          send metrics to stderr (off)\n",
    "  --met <int>           report internal counters & metrics every <int> secs (1)\n",
    "  --no-head             suppress header lines, i.e. lines starting with @\n",
    "  --no-sq               suppress @SQ header lines\n",
    "  --rg-id <text>        set read group id, reflected in @RG line and RG:Z: opt field\n",
    "  --rg <text>           add <text> (\"lab:value\") to @RG line of SAM header.\n",
    "                        Note: @RG line only printed when --rg-id is set.\n",
    "  --omit-sec-seq        put '*' in SEQ and QUAL fields for secondary alignments.\n",
    "\n",
    " Performance:\n",
    "  -o/--offrate <int> override offrate of index; must be >= index's offrate\n",
    "  -p/--threads <int> number of alignment threads to launch (1)\n",
    "  --reorder          force SAM output order to match order of input reads\n",
    "  --mm               use memory-mapped I/O for index; many 'hisat2's can share\n",
    "\n",
    " Other:\n",
    "  --temp-directory   set the directory for holding temporary files (/tmp)\n",
    "  --qc-filter        filter out reads that are bad according to QSEQ filter\n",
    "  --seed <int>       seed for random number generator (0)\n",
    "  --non-deterministic seed rand. gen. arbitrarily instead of using read attributes\n",
    "  --remove-chrname   remove 'chr' from reference names in alignment\n",
    "  --add-chrname      add 'chr' to reference names in alignment \n",
    "  --version          print version information and quit\n",
    "  -h/--help          print this usage message\n",
);

const DIRECT_USAGE: &str = concat!(
    "HISAT2 version 2.2.2 by Daehwan Kim (infphilo@gmail.com, www.ccb.jhu.edu/people/infphilo)\n",
    "Usage: \n",
    "  hisat2-align [options]* -x <ht2-idx> {-1 <m1> -2 <m2> | -U <r>} [-S <sam>]\n",
    "\n",
    "  <ht2-idx>  Index filename prefix (minus trailing .X.ht2).\n",
    "  <m1>       Files with #1 mates, paired with files in <m2>.\n",
    "  <m2>       Files with #2 mates, paired with files in <m1>.\n",
    "  <r>        Files with unpaired reads.\n",
    "  <sam>      File for SAM output (default: stdout)\n",
    "\n",
    "  <m1>, <m2>, <r> can be comma-separated lists (no whitespace) and can be\n",
    "  specified many times.  E.g. '-U file1.fq,file2.fq -U file3.fq'.\n",
    "\n",
    "Options (defaults in parentheses):\n",
    "\n",
    " Input:\n",
    "  -q                 query input files are FASTQ .fq/.fastq (default)\n",
    "  --qseq             query input files are in Illumina's qseq format\n",
    "  -f                 query input files are (multi-)FASTA .fa/.mfa\n",
    "  -r                 query input files are raw one-sequence-per-line\n",
    "  -c                 <m1>, <m2>, <r> are sequences themselves, not files\n",
    "  -s/--skip <int>    skip the first <int> reads/pairs in the input (none)\n",
    "  -u/--upto <int>    stop after first <int> reads/pairs (no limit)\n",
    "  -5/--trim5 <int>   trim <int> bases from 5'/left end of reads (0)\n",
    "  -3/--trim3 <int>   trim <int> bases from 3'/right end of reads (0)\n",
    "  --phred33          qualities are Phred+33 (default)\n",
    "  --phred64          qualities are Phred+64\n",
    "  --int-quals        qualities encoded as space-delimited integers\n",
    "\n",
    " Presets:                 Same as:\n",
    "   --fast                 --no-repeat-index\n",
    "   --sensitive            --bowtie2-dp 1 -k 30 --score-min L,0,-0.5\n",
    "   --very-sensitive       --bowtie2-dp 2 -k 50 --score-min L,0,-1\n",
    "\n",
    " Alignment:\n",
    "  --bowtie2-dp <int> use Bowtie2's dynamic programming alignment algorithm (0) - 0: no dynamic programming, 1: conditional dynamic programming, and 2: unconditional dynamic programming (slowest)\n",
    "  --n-ceil <func>    func for max # non-A/C/G/Ts permitted in aln (L,0,0.15)\n",
    "  --ignore-quals     treat all quality values as 30 on Phred scale (off)\n",
    "  --nofw             do not align forward (original) version of read (off)\n",
    "  --norc             do not align reverse-complement version of read (off)\n",
    "  --no-repeat-index  do not use repeat index\n",
    "\n",
    " Spliced Alignment:\n",
    "  --pen-cansplice <int>              penalty for a canonical splice site (0)\n",
    "  --pen-noncansplice <int>           penalty for a non-canonical splice site (12)\n",
    "  --pen-canintronlen <func>          penalty for long introns (G,-8,1) with canonical splice sites\n",
    "  --pen-noncanintronlen <func>       penalty for long introns (G,-8,1) with noncanonical splice sites\n",
    "  --min-intronlen <int>              minimum intron length (20)\n",
    "  --max-intronlen <int>              maximum intron length (500000)\n",
    "  --known-splicesite-infile <path>   provide a list of known splice sites\n",
    "  --novel-splicesite-outfile <path>  report a list of splice sites\n",
    "  --novel-splicesite-infile <path>   provide a list of novel splice sites\n",
    "  --no-temp-splicesite               disable the use of splice sites found\n",
    "  --no-spliced-alignment             disable spliced alignment\n",
    "  --rna-strandness <string>          specify strand-specific information (unstranded)\n",
    "  --tmo                              reports only those alignments within known transcriptome\n",
    "  --dta                              reports alignments tailored for transcript assemblers\n",
    "  --dta-cufflinks                    reports alignments tailored specifically for cufflinks\n",
    "  --avoid-pseudogene                 tries to avoid aligning reads to pseudogenes (experimental option)\n",
    "  --no-templatelen-adjustment        disables template length adjustment for RNA-seq reads\n",
    "\n",
    " Scoring:\n",
    "  --mp <int>,<int>   max and min penalties for mismatch; lower qual = lower penalty <6,2>\n",
    "  --sp <int>,<int>   max and min penalties for soft-clipping; lower qual = lower penalty <2,1>\n",
    "  --no-softclip      no soft-clipping\n",
    "  --np <int>         penalty for non-A/C/G/Ts in read/ref (1)\n",
    "  --rdg <int>,<int>  read gap open, extend penalties (5,3)\n",
    "  --rfg <int>,<int>  reference gap open, extend penalties (5,3)\n",
    "  --score-min <func> min acceptable alignment score w/r/t read length\n",
    "                     (L,0.0,-0.2)\n",
    "\n",
    " Reporting:\n",
    "  -k <int>           It searches for at most <int> distinct, primary alignments for each read. Primary alignments mean \n",
    "                     alignments whose alignment score is equal to or higher than any other alignments. The search terminates \n",
    "                     when it cannot find more distinct valid alignments, or when it finds <int>, whichever happens first. \n",
    "                     The alignment score for a paired-end alignment equals the sum of the alignment scores of \n",
    "                     the individual mates. Each reported read or pair alignment beyond the first has the SAM ‘secondary’ bit \n",
    "                     (which equals 256) set in its FLAGS field. For reads that have more than <int> distinct, \n",
    "                     valid alignments, hisat2 does not guarantee that the <int> alignments reported are the best possible \n",
    "                     in terms of alignment score. Default: 5 (linear index) or 10 (graph index).\n",
    "                     Note: HISAT2 is not designed with large values for -k in mind, and when aligning reads to long, \n",
    "                     repetitive genomes, large -k could make alignment much slower.\n",
    "  --max-seeds <int>  HISAT2, like other aligners, uses seed-and-extend approaches. HISAT2 tries to extend seeds to \n",
    "                     full-length alignments. In HISAT2, --max-seeds is used to control the maximum number of seeds that \n",
    "                     will be extended. For DNA-read alignment (--no-spliced-alignment), HISAT2 extends up to these many seeds\n",
    "                     and skips the rest of the seeds. For RNA-read alignment, HISAT2 skips extending seeds and reports \n",
    "                     no alignments if the number of seeds is larger than the number specified with the option, \n",
    "                     to be compatible with previous versions of HISAT2. Large values for --max-seeds may improve alignment \n",
    "                     sensitivity, but HISAT2 is not designed with large values for --max-seeds in mind, and when aligning \n",
    "                     reads to long, repetitive genomes, large --max-seeds could make alignment much slower. \n",
    "                     The default value is the maximum of 5 and the value that comes with -k times 2.\n",
    "  -a/--all           HISAT2 reports all alignments it can find. Using the option is equivalent to using both --max-seeds \n",
    "                     and -k with the maximum value that a 64-bit signed integer can represent (9,223,372,036,854,775,807).\n",
    "  --repeat           report alignments to repeat sequences directly\n",
    "\n",
    " Paired-end:\n",
    "  -I/--minins <int>  minimum fragment length (0), only valid with --no-spliced-alignment\n",
    "  -X/--maxins <int>  maximum fragment length (500), only valid with --no-spliced-alignment\n",
    "  --fr/--rf/--ff     -1, -2 mates align fw/rev, rev/fw, fw/fw (--fr)\n",
    "  --no-mixed         suppress unpaired alignments for paired reads\n",
    "  --no-discordant    suppress discordant alignments for paired reads\n",
    "\n",
    " Output:\n",
    "  -t/--time          print wall-clock time taken by search phases\n",
    "  --summary-file <path> print alignment summary to this file.\n",
    "  --new-summary         print alignment summary in a new style, which is more machine-friendly.\n",
    "  --quiet               print nothing to stderr except serious errors\n",
    "  --met-file <path>     send metrics to file at <path> (off)\n",
    "  --met-stderr          send metrics to stderr (off)\n",
    "  --met <int>           report internal counters & metrics every <int> secs (1)\n",
    "  --no-head             suppress header lines, i.e. lines starting with @\n",
    "  --no-sq               suppress @SQ header lines\n",
    "  --rg-id <text>        set read group id, reflected in @RG line and RG:Z: opt field\n",
    "  --rg <text>           add <text> (\"lab:value\") to @RG line of SAM header.\n",
    "                        Note: @RG line only printed when --rg-id is set.\n",
    "  --omit-sec-seq        put '*' in SEQ and QUAL fields for secondary alignments.\n",
    "\n",
    " Performance:\n",
    "  -o/--offrate <int> override offrate of index; must be >= index's offrate\n",
    "  -p/--threads <int> number of alignment threads to launch (1)\n",
    "  --reorder          force SAM output order to match order of input reads\n",
    "  --mm               use memory-mapped I/O for index; many 'hisat2's can share\n",
    "\n",
    " Other:\n",
    "  --qc-filter        filter out reads that are bad according to QSEQ filter\n",
    "  --seed <int>       seed for random number generator (0)\n",
    "  --non-deterministic seed rand. gen. arbitrarily instead of using read attributes\n",
    "  --remove-chrname   remove 'chr' from reference names in alignment\n",
    "  --add-chrname      add 'chr' to reference names in alignment \n",
    "  --version          print version information and quit\n",
    "  -h/--help          print this usage message\n",
);

pub const DIRECT_CALL_WARNING: &str = concat!(
    "\n",
    "*** Warning ***\n",
    "'hisat2-align' was run directly.  It is recommended that you run the wrapper script 'hisat2' instead.\n",
    "\n",
);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignOptions {
    pub argv0: String,
    pub wrapper: Option<String>,
    pub no_spliced_alignment: bool,
    pub avoid_pseudogene: bool,
    pub report_discordant: bool,
    pub report_mixed: bool,
    pub use_temp_splice_site: bool,
    pub known_splice_site_infile: Option<String>,
    pub novel_splice_site_infile: Option<String>,
    pub novel_splice_site_outfile: Option<String>,
    pub summary_file: Option<String>,
    pub new_summary: bool,
    pub quiet: bool,
    pub metrics_interval: u32,
    pub metrics_file: Option<String>,
    pub metrics_stderr: bool,
    pub metrics_per_read: bool,
    pub timing: bool,
    pub use_mm: bool,
    pub mm_sweep: bool,
    pub reorder: bool,
    pub threads: u32,
    pub all_hits: bool,
    pub khits: Option<usize>,
    pub max_seeds: Option<usize>,
    pub sort_by_score: bool,
    pub report_secondary: bool,
    pub qc_filter: bool,
    pub upto: Option<u32>,
    pub index: Option<String>,
    pub mate1: Vec<String>,
    pub mate2: Vec<String>,
    pub unpaired: Vec<String>,
    pub qualities: Vec<String>,
    pub qualities1: Vec<String>,
    pub qualities2: Vec<String>,
    pub output: Option<String>,
    pub read_format: ReadFormat,
    pub mapq_version: i32,
    pub n_penalty: i32,
    pub score_min: Option<String>,
    pub n_ceil: Option<String>,
    pub min_intron_len: usize,
    pub max_intron_len: usize,
    pub show_help: bool,
    pub show_version: bool,
}

impl AlignOptions {
    fn new(argv0: String) -> Self {
        Self {
            argv0,
            wrapper: None,
            no_spliced_alignment: false,
            avoid_pseudogene: false,
            report_discordant: true,
            report_mixed: true,
            use_temp_splice_site: true,
            known_splice_site_infile: None,
            novel_splice_site_infile: None,
            novel_splice_site_outfile: None,
            summary_file: None,
            new_summary: false,
            quiet: false,
            metrics_interval: 1,
            metrics_file: None,
            metrics_stderr: false,
            metrics_per_read: false,
            timing: false,
            use_mm: false,
            mm_sweep: false,
            reorder: false,
            threads: 1,
            all_hits: false,
            khits: None,
            max_seeds: None,
            sort_by_score: true,
            report_secondary: false,
            qc_filter: false,
            upto: None,
            index: None,
            mate1: Vec::new(),
            mate2: Vec::new(),
            unpaired: Vec::new(),
            qualities: Vec::new(),
            qualities1: Vec::new(),
            qualities2: Vec::new(),
            output: None,
            read_format: ReadFormat::Fastq,
            mapq_version: 2,
            n_penalty: HISAT2_DEFAULT_N_PENALTY,
            score_min: None,
            n_ceil: None,
            min_intron_len: HISAT2_DEFAULT_MIN_INTRON_LEN,
            max_intron_len: HISAT2_DEFAULT_MAX_INTRON_LEN,
            show_help: false,
            show_version: false,
        }
    }

    pub fn input_kind(&self) -> InputKind {
        self.input_kind_with_mates12(false)
    }

    fn input_kind_with_mates12(&self, has_mates12: bool) -> InputKind {
        let paired = has_mates12 || !self.mate1.is_empty() || !self.mate2.is_empty();
        let unpaired = !self.unpaired.is_empty();
        match (paired, unpaired) {
            (false, false) => InputKind::None,
            (true, false) => InputKind::Paired,
            (false, true) => InputKind::Unpaired,
            (true, true) => InputKind::Mixed,
        }
    }

    pub fn reports_all_hits(&self) -> bool {
        self.all_hits
    }

    pub fn validate(&self) -> Result<(), CliError> {
        self.validate_with_additional_input(false)
    }

    fn validate_with_additional_input(&self, has_additional_input: bool) -> Result<(), CliError> {
        if self.show_help || self.show_version {
            return Ok(());
        }
        if self.index.as_deref().unwrap_or_default().is_empty() {
            return Err(CliError::new("missing required index argument"));
        }
        if self.mate1.len() != self.mate2.len() {
            return Err(CliError::new(format!(
                "paired read lists have different lengths: -1 has {}, -2 has {}",
                self.mate1.len(),
                self.mate2.len()
            )));
        }
        if self.input_kind() == InputKind::None && !has_additional_input {
            return Err(CliError::new("missing read input argument"));
        }
        Hisat2ScoreMin::from_cli_value(self.score_min.as_deref())
            .map_err(|invalid| CliError::new(invalid.to_string()))?;
        Hisat2NCeil::from_cli_value(self.n_ceil.as_deref())
            .map_err(|invalid| CliError::new(invalid.to_string()))?;
        Ok(())
    }

    pub fn query_count(&self) -> usize {
        self.unpaired.len()
    }

    pub fn mate1_count(&self) -> usize {
        self.mate1.len()
    }

    pub fn mate2_count(&self) -> usize {
        self.mate2.len()
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct ReportingOptionOrder {
    saw_all: bool,
    saw_khits: bool,
    last: Option<ReportingOverride>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReportingOverride {
    All,
    KHits,
}

impl ReportingOptionOrder {
    fn record(&mut self, option: ReportingOverride) {
        match option {
            ReportingOverride::All => self.saw_all = true,
            ReportingOverride::KHits => self.saw_khits = true,
        }
        self.last = Some(option);
    }

    fn conflict_warning(self) -> Option<&'static str> {
        if !(self.saw_all && self.saw_khits) {
            return None;
        }
        match self.last {
            Some(ReportingOverride::All) => {
                Some("Warning: -M, -k and -a are mutually exclusive. -a will override\n")
            }
            Some(ReportingOverride::KHits) => {
                Some("Warning: -M, -k and -a are mutually exclusive. -k will override\n")
            }
            None => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SplicePolicySetting {
    CanonicalSplicePenalty(i32),
    NoncanonicalSplicePenalty(i32),
    ConflictingSplicePenalty(i32),
}

fn finalize_alignment_policy(
    local_align: bool,
    noisy_hpolymer: bool,
    ignore_quals: bool,
    policy_fragments: &[String],
    seed_presets: &[(SeedPreset, SeedPresetMode)],
    splice_settings: &[SplicePolicySetting],
    transcriptome_assembly: bool,
) -> Result<(Hisat2CliScoring, bool, SeedAlignmentPolicy, usize), CliError> {
    let mut scoring = Hisat2CliScoring::for_local(local_align);
    if ignore_quals {
        scoring = scoring.with_mismatch_penalties(
            Hisat2PenaltyModel::Constant,
            HISAT2_DEFAULT_MISMATCH_PENALTY_MAX,
            HISAT2_DEFAULT_MISMATCH_PENALTY_MIN,
        );
    }
    if noisy_hpolymer {
        scoring = scoring
            .with_read_gap_penalties(HISAT2_454_READ_GAP_CONSTANT, HISAT2_454_READ_GAP_LINEAR)
            .with_reference_gap_penalties(
                HISAT2_454_REFERENCE_GAP_CONSTANT,
                HISAT2_454_REFERENCE_GAP_LINEAR,
            );
    }

    let mut seed_policy = SeedAlignmentPolicy {
        fail_streak: 15,
        seed_rounds: 2,
        seed_mms: 0,
        seed_len: DEFAULT_SEED_LEN,
        interval: SimpleFunc::new(SimpleFuncType::Sqrt, 1.0, f64::MAX, 0.0, 1.15_f32 as f64),
    };
    let policy = build_final_policy_string(local_align, policy_fragments, seed_presets);
    let mut fail_streak_tmp = 0usize;
    parse_alignment_policy(
        &policy,
        noisy_hpolymer,
        &mut scoring,
        &mut seed_policy,
        &mut fail_streak_tmp,
    )?;
    if fail_streak_tmp > 0 {
        seed_policy.fail_streak = fail_streak_tmp;
    }

    for setting in splice_settings {
        match setting {
            SplicePolicySetting::CanonicalSplicePenalty(value) => {
                scoring = scoring.with_splice_penalties(
                    *value,
                    scoring.noncanonical_splice_penalty_value(),
                    scoring.conflicting_splice_penalty_value(),
                );
            }
            SplicePolicySetting::NoncanonicalSplicePenalty(value) => {
                scoring = scoring.with_splice_penalties(
                    scoring.canonical_splice_penalty_value(),
                    *value,
                    scoring.conflicting_splice_penalty_value(),
                );
            }
            SplicePolicySetting::ConflictingSplicePenalty(value) => {
                scoring = scoring.with_splice_penalties(
                    scoring.canonical_splice_penalty_value(),
                    scoring.noncanonical_splice_penalty_value(),
                    *value,
                );
            }
        }
    }

    let ignored_end_to_end_match_bonus = scoring.match_bonus_value() > 0 && !local_align;
    if ignored_end_to_end_match_bonus {
        scoring = scoring.with_match_bonus(HISAT2_DEFAULT_MATCH_BONUS);
    }
    if transcriptome_assembly {
        scoring = scoring.with_dta_noncanonical_intron_penalty();
    }
    Ok((
        scoring,
        ignored_end_to_end_match_bonus,
        seed_policy,
        fail_streak_tmp,
    ))
}

fn build_final_policy_string(
    local_align: bool,
    policy_fragments: &[String],
    seed_presets: &[(SeedPreset, SeedPresetMode)],
) -> String {
    let mut policy = preset_policy(SeedPreset::Sensitive, local_align).to_string();
    for fragment in policy_fragments {
        policy.push(';');
        policy.push_str(fragment);
    }
    for &(preset, preset_mode) in seed_presets {
        policy.push_str(preset_policy(preset, preset_mode.local(local_align)));
    }
    policy.trim_start_matches(';').to_string()
}

fn preset_policy(preset: SeedPreset, local_align: bool) -> &'static str {
    match (preset, local_align) {
        (SeedPreset::VeryFast, false) => ";SEED=0,22;DPS=5;ROUNDS=1;IVAL=S,0,2.50",
        (SeedPreset::Fast, false) => ";SEED=0,22;DPS=10;ROUNDS=2;IVAL=S,0,2.50",
        (SeedPreset::Sensitive, false) => ";SEED=0,22;DPS=15;ROUNDS=2;IVAL=S,1,1.15",
        (SeedPreset::VerySensitive, false) => ";SEED=0,20;DPS=20;ROUNDS=3;IVAL=S,1,0.50",
        (SeedPreset::VeryFast, true) => ";SEED=0,25;DPS=5;ROUNDS=1;IVAL=S,1,2.00",
        (SeedPreset::Fast, true) => ";SEED=0,22;DPS=10;ROUNDS=2;IVAL=S,1,1.75",
        (SeedPreset::Sensitive, true) => ";SEED=0,20;DPS=15;ROUNDS=2;IVAL=S,1,0.75",
        (SeedPreset::VerySensitive, true) => ";SEED=0,20;DPS=20;ROUNDS=3;IVAL=S,1,0.50",
    }
}

fn seed_preset_name(preset: SeedPreset, local_align: bool) -> &'static str {
    match (preset, local_align) {
        (SeedPreset::VeryFast, false) => "very-fast",
        (SeedPreset::Fast, false) => "fast",
        (SeedPreset::Sensitive, false) => "sensitive",
        (SeedPreset::VerySensitive, false) => "very-sensitive",
        (SeedPreset::VeryFast, true) => "very-fast-local",
        (SeedPreset::Fast, true) => "fast-local",
        (SeedPreset::Sensitive, true) => "sensitive-local",
        (SeedPreset::VerySensitive, true) => "very-sensitive-local",
    }
}

fn parse_alignment_policy(
    policy: &str,
    noisy_hpolymer: bool,
    scoring: &mut Hisat2CliScoring,
    seed_policy: &mut SeedAlignmentPolicy,
    fail_streak_tmp: &mut usize,
) -> Result<(), CliError> {
    if policy.is_empty() {
        return Ok(());
    }

    for (setting_index, setting) in policy.split_terminator(';').enumerate() {
        // `aligner_seed_policy.cpp` owns `etoks` and `ctoks` concurrently.
        // Both are fresh `EList<string>` instances with the default 128
        // source-element allocation once their first token is appended.
        let _policy_tokens_memory = crate::memory_tally::MemoryAllocation::allocate(
            crate::memory_tally::MISC_CAT,
            crate::memory_tally::pristine_elist_capacity(128, 1).wrapping_mul(2),
        );
        let setting_number = setting_index + 1;
        let equals_tokens = cxx_getline_tokens(setting, '=');
        if equals_tokens.len() != 2 {
            return Err(policy_error(
                format!(
                    "Error parsing alignment policy setting {setting_number}; must be bisected by = sign"
                ),
                format!(
                    "Error parsing alignment policy setting {setting_number}; must be bisected by = sign\nPolicy: {policy}\n"
                ),
            ));
        }

        let tag = equals_tokens[0];
        let value = equals_tokens[1];
        let value_tokens = cxx_getline_tokens(value, ',');
        if value_tokens.is_empty() {
            return Err(policy_error(
                format!(
                    "Error parsing alignment policy setting {setting_number}; RHS must have at least 1 token"
                ),
                format!(
                    "Error parsing alignment policy setting {setting_number}; RHS must have at least 1 token\nPolicy: {policy}\n"
                ),
            ));
        }
        if let Some(empty_index) = value_tokens.iter().position(|token| token.is_empty()) {
            return Err(policy_error(
                format!(
                    "Error parsing alignment policy setting {setting_number}; token {} on RHS had length=0",
                    empty_index + 1
                ),
                format!(
                    "Error parsing alignment policy setting {setting_number}; token {} on RHS had length=0\nPolicy: {policy}\n",
                    empty_index + 1
                ),
            ));
        }

        match tag {
            "MA" => {
                require_policy_token_count_exact(policy, setting_number, &value_tokens, 1)?;
                *scoring = scoring.with_match_bonus(parse_cxx_stream_i32(value_tokens[0]));
            }
            "MMP" => {
                if value_tokens.len() > 3 {
                    return Err(policy_tag_error(
                        policy,
                        tag,
                        "RHS must have at most 3 tokens",
                    ));
                }
                match value_tokens[0].as_bytes()[0] {
                    b'C' => {
                        let maximum = parse_cxx_stream_i32(&value_tokens[0][1..]);
                        *scoring = scoring.with_mismatch_penalties(
                            Hisat2PenaltyModel::Constant,
                            maximum,
                            maximum,
                        );
                    }
                    b'Q' => {
                        let maximum = value_tokens
                            .get(1)
                            .map_or(HISAT2_DEFAULT_MISMATCH_PENALTY_MAX, |token| {
                                parse_cxx_stream_i32(token)
                            });
                        let minimum = value_tokens
                            .get(2)
                            .map_or(HISAT2_DEFAULT_MISMATCH_PENALTY_MIN, |token| {
                                parse_cxx_stream_i32(token)
                            });
                        if minimum > maximum {
                            return Err(CliError::with_exact_stderr(
                                format!(
                                    "maximum mismatch penalty ({maximum}) is less than minimum penalty ({minimum})"
                                ),
                                format!(
                                    "Error: Maximum mismatch penalty ({maximum}) is less than minimum penalty ({minimum}\n"
                                ),
                            ));
                        }
                        *scoring = scoring.with_mismatch_penalties(
                            Hisat2PenaltyModel::Quality,
                            maximum,
                            minimum,
                        );
                    }
                    b'R' => {
                        *scoring = scoring.with_mismatch_penalties(
                            Hisat2PenaltyModel::RoundedQuality,
                            scoring.mismatch_penalty_max(),
                            scoring.mismatch_penalty_min(),
                        );
                    }
                    _ => {
                        return Err(policy_tag_error(
                            policy,
                            tag,
                            "RHS must start with C, Q or R",
                        ));
                    }
                }
            }
            "SCP" => {
                if value_tokens.len() > 3 {
                    return Err(policy_tag_error(
                        policy,
                        tag,
                        "SCP must have at most 3 tokens",
                    ));
                }
                let mut maximum = scoring.soft_clip_penalty_max();
                let mut minimum = scoring.soft_clip_penalty_min();
                if let Some(token) = value_tokens.get(1) {
                    maximum = parse_cxx_stream_i32(token);
                    minimum = parse_cxx_stream_i32(token);
                }
                if minimum > maximum {
                    return Err(CliError::with_exact_stderr(
                        format!("max ({maximum}) should be >= min ({minimum})"),
                        format!("max ({maximum}) should be >= min ({minimum})\n"),
                    ));
                }
                if minimum < 1 {
                    return Err(CliError::with_exact_stderr(
                        format!("min ({minimum}) should be greater than 0"),
                        format!("min ({minimum}) should be greater than 0\n"),
                    ));
                }
                *scoring = scoring.with_soft_clip_penalties(maximum, minimum);
            }
            "NP" => {
                if value_tokens.len() != 1 {
                    return Err(policy_tag_error(policy, tag, "RHS must have 1 token"));
                }
                match value_tokens[0].as_bytes()[0] {
                    b'C' => {
                        let penalty = parse_cxx_stream_i32(&value_tokens[0][1..]);
                        *scoring = scoring.with_n_penalty(Hisat2PenaltyModel::Constant, penalty);
                    }
                    b'Q' => {
                        *scoring = scoring
                            .with_n_penalty(Hisat2PenaltyModel::Quality, scoring.n_penalty());
                    }
                    b'R' => {
                        *scoring = scoring.with_n_penalty(
                            Hisat2PenaltyModel::RoundedQuality,
                            scoring.n_penalty(),
                        );
                    }
                    _ => {
                        return Err(policy_tag_error(
                            policy,
                            tag,
                            "RHS must start with C, Q or R",
                        ));
                    }
                }
            }
            "RDG" => {
                let constant = parse_cxx_stream_i32(value_tokens[0]);
                let linear = value_tokens.get(1).map_or(
                    if noisy_hpolymer {
                        HISAT2_454_READ_GAP_LINEAR
                    } else {
                        HISAT2_DEFAULT_READ_GAP_LINEAR
                    },
                    |token| parse_cxx_stream_i32(token),
                );
                *scoring = scoring.with_read_gap_penalties(constant, linear);
            }
            "RFG" => {
                let constant = parse_cxx_stream_i32(value_tokens[0]);
                let linear = value_tokens.get(1).map_or(
                    if noisy_hpolymer {
                        HISAT2_454_REFERENCE_GAP_LINEAR
                    } else {
                        HISAT2_DEFAULT_REFERENCE_GAP_LINEAR
                    },
                    |token| parse_cxx_stream_i32(token),
                );
                *scoring = scoring.with_reference_gap_penalties(constant, linear);
            }
            "MIN" => {
                let function =
                    apply_policy_function(scoring.score_min().function(), &value_tokens)?;
                *scoring = scoring.with_score_min(Hisat2ScoreMin::from_function(function));
            }
            "NCEIL" => {
                let function = apply_policy_function(scoring.n_ceil().function(), &value_tokens)?;
                *scoring = scoring.with_n_ceil(Hisat2NCeil::from_function(function));
            }
            "SEED" => {
                if value_tokens.len() > 2 {
                    return Err(policy_seed_count_error(
                        policy,
                        tag,
                        value_tokens.len(),
                        "1 or 2 tokens",
                    ));
                }
                seed_policy.seed_mms = parse_cxx_stream_i32(value_tokens[0]);
                if seed_policy.seed_mms > 1 {
                    return Err(CliError::with_exact_stderr(
                        format!(
                            "-N was set to {}, but cannot be set greater than 1",
                            seed_policy.seed_mms
                        ),
                        format!(
                            "Error: -N was set to {}, but cannot be set greater than 1\n",
                            seed_policy.seed_mms
                        ),
                    ));
                }
                if seed_policy.seed_mms < 0 {
                    return Err(CliError::with_exact_stderr(
                        format!(
                            "-N was set to a number less than 0 ({})",
                            seed_policy.seed_mms
                        ),
                        format!(
                            "Error: -N was set to a number less than 0 ({})\n",
                            seed_policy.seed_mms
                        ),
                    ));
                }
                seed_policy.seed_len = value_tokens
                    .get(1)
                    .map_or(DEFAULT_SEED_LEN, |token| parse_cxx_stream_i32(token));
            }
            "SEEDLEN" => {
                if value_tokens.len() > 1 {
                    return Err(policy_seed_count_error(
                        policy,
                        tag,
                        value_tokens.len(),
                        "1 token",
                    ));
                }
                seed_policy.seed_len = parse_cxx_stream_i32(value_tokens[0]);
            }
            "DPS" => {
                if value_tokens.len() > 1 {
                    return Err(policy_seed_count_error(
                        policy,
                        tag,
                        value_tokens.len(),
                        "1 token",
                    ));
                }
                *fail_streak_tmp = parse_cxx_stream_usize_or_zero(value_tokens[0]);
            }
            "ROUNDS" => {
                if value_tokens.len() > 1 {
                    return Err(policy_seed_count_error(
                        policy,
                        tag,
                        value_tokens.len(),
                        "1 token",
                    ));
                }
                seed_policy.seed_rounds = parse_cxx_stream_usize_or_zero(value_tokens[0]);
            }
            "IVAL" => {
                seed_policy.interval = apply_policy_function(seed_policy.interval, &value_tokens)?;
            }
            "CANINTRONLEN" => {
                let canonical =
                    apply_policy_function(scoring.canonical_intron_penalty(), &value_tokens)?;
                *scoring =
                    scoring.with_intron_penalties(canonical, scoring.noncanonical_intron_penalty());
            }
            "NONCANINTRONLEN" => {
                let noncanonical =
                    apply_policy_function(scoring.noncanonical_intron_penalty(), &value_tokens)?;
                *scoring =
                    scoring.with_intron_penalties(scoring.canonical_intron_penalty(), noncanonical);
            }
            _ => {
                return Err(CliError::with_exact_stderr(
                    format!("unexpected alignment policy setting '{tag}'"),
                    format!("Unexpected alignment policy setting '{tag}'\nPolicy: '{policy}'\n"),
                ));
            }
        }
    }
    Ok(())
}

fn apply_policy_function(current: SimpleFunc, tokens: &[&str]) -> Result<SimpleFunc, CliError> {
    // `SimpleFunc::parse` creates a third, nested `EList<string>` while the
    // policy parser's value-token list is still live.
    let _simple_func_tokens_memory = crate::memory_tally::MemoryAllocation::allocate(
        crate::memory_tally::MISC_CAT,
        crate::memory_tally::pristine_elist_capacity(128, tokens.len()),
    );
    let function_type = tokens[0]
        .parse::<SimpleFuncType>()
        .map_err(|error| CliError::bad_function_type(error.to_string(), error.value()))?;
    let constant = tokens
        .get(1)
        .map_or(current.constant(), |token| parse_cxx_stream_f64(token));
    let coefficient = tokens
        .get(2)
        .map_or(current.coefficient(), |token| parse_cxx_stream_f64(token));
    let mut minimum = tokens
        .get(3)
        .map_or(current.minimum(), |token| parse_cxx_stream_f64(token));
    if let Some(maximum_token) = tokens.get(4) {
        minimum = parse_cxx_stream_f64(maximum_token);
    }
    Ok(SimpleFunc::new(
        function_type,
        minimum,
        current.maximum(),
        constant,
        coefficient,
    ))
}

fn cxx_getline_tokens(value: &str, delimiter: char) -> Vec<&str> {
    if value.is_empty() {
        Vec::new()
    } else {
        value.split_terminator(delimiter).collect()
    }
}

fn parse_cxx_stream_usize_or_zero(value: &str) -> usize {
    parse_cxx_stream_usize("alignment policy", value).unwrap_or(0)
}

fn parse_cxx_stream_i32_or_zero(value: &str) -> i32 {
    let token = value.trim_start();
    let end = token
        .char_indices()
        .skip(usize::from(matches!(
            token.as_bytes().first(),
            Some(b'+' | b'-')
        )))
        .take_while(|(_, character)| character.is_ascii_digit())
        .map(|(index, character)| index + character.len_utf8())
        .last()
        .unwrap_or(0);
    token[..end].parse().unwrap_or(0)
}

fn policy_error(message: String, stderr: String) -> CliError {
    CliError::with_exact_stderr(message, stderr)
}

fn policy_tag_error(policy: &str, tag: &str, detail: &str) -> CliError {
    policy_error(
        format!("Error parsing alignment policy setting '{tag}'; {detail}"),
        format!("Error parsing alignment policy setting '{tag}'; {detail}\nPolicy: '{policy}'\n"),
    )
}

fn require_policy_token_count_exact(
    policy: &str,
    setting_number: usize,
    tokens: &[&str],
    expected: usize,
) -> Result<(), CliError> {
    if tokens.len() == expected {
        return Ok(());
    }
    Err(policy_error(
        format!(
            "Error parsing alignment policy setting {setting_number}; RHS must have {expected} token"
        ),
        format!(
            "Error parsing alignment policy setting {setting_number}; RHS must have {expected} token\nPolicy: {policy}\n"
        ),
    ))
}

fn policy_seed_count_error(policy: &str, tag: &str, actual: usize, expected: &str) -> CliError {
    policy_error(
        format!(
            "Error parsing alignment policy setting '{tag}'; RHS must have {expected}, had {actual}"
        ),
        format!(
            "Error parsing alignment policy setting '{tag}'; RHS must have {expected}, had {actual}.  Policy: '{policy}'\n"
        ),
    )
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
struct TranscriptomeCliState {
    rna_strandness: RnaStrandness,
    transcriptome_mapping_only: bool,
    transcriptome_assembly: bool,
    xs_only: bool,
    omit_sec_seq: bool,
    splicesite_db_only: bool,
}

impl TranscriptomeCliState {
    fn finalized_policy(
        self,
        min_intron_len: usize,
        max_intron_len: usize,
        no_spliced_alignment: bool,
        avoid_pseudogene: bool,
    ) -> TranscriptomePolicy {
        TranscriptomePolicy::from_fields(
            min_intron_len,
            max_intron_len,
            DEFAULT_MIN_ANCHOR_LEN,
            DEFAULT_MIN_ANCHOR_LEN_NONCANONICAL,
            no_spliced_alignment,
            self.transcriptome_mapping_only,
            self.transcriptome_assembly,
            self.xs_only,
            avoid_pseudogene,
        )
        .finalized()
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct GraphCliOptions {
    pub max_alts_tried: usize,
    pub use_haplotype: bool,
    pub enable_codis: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CoreDiagnosticCliOptions {
    pub verbose: bool,
    pub start_verbose: bool,
    pub sanity_check: bool,
    pub pause: bool,
    pub original_reference: String,
    pub reference_indexes: bool,
    pub partition_size: i32,
    pub shared_memory: bool,
    pub hadoop_output: bool,
    pub fuzzy_reads: bool,
    pub full_reference_names: bool,
    pub read_times: bool,
    pub test_25: bool,
}

impl Default for GraphCliOptions {
    fn default() -> Self {
        Self {
            max_alts_tried: 16,
            use_haplotype: false,
            enable_codis: false,
        }
    }
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct PatternSourceCliOptions {
    pub format: PatternSourceFormat,
    pub fasta_cont_len: u32,
    pub fasta_cont_freq: u32,
    pub file_parallel: bool,
    pub skip: u32,
    pub trim5: u32,
    pub trim3: u32,
    pub solexa_qualities: bool,
    pub phred64_qualities: bool,
    pub integer_qualities: bool,
    pub fuzzy: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedAlignOptions {
    pub align: AlignOptions,
    pub bwa_sw_like: bool,
    pub local_align: bool,
    pub bowtie2_dp: i32,
    pub scoring: Hisat2CliScoring,
    pub ignored_end_to_end_match_bonus: bool,
    pub transcriptome_policy: TranscriptomePolicy,
    pub rna_strandness: RnaStrandness,
    pub omit_sec_seq: bool,
    pub sam_no_sq: bool,
    pub sam_rg_id: Option<String>,
    pub sam_rg_fields: Vec<String>,
    pub chromosome_name_transform: ChromosomeNameTransform,
    pub splicesite_db_only: bool,
    pub match_bonus: i32,
    pub score_min_policy: Hisat2ScoreMin,
    pub seed_policy: SeedAlignmentPolicy,
    pub seed_mismatch_adjustment: Option<SeedMismatchAdjustment>,
    pub nofw: bool,
    pub norc: bool,
    pub random_seed: u32,
    pub non_deterministic: bool,
    pub sample_fraction: f32,
    pub show_rand_seed: bool,
    pub seed_summary: bool,
    pub read_passthrough: bool,
    pub unknown_presets: Vec<String>,
    pub verbose_presets: Vec<String>,
    pub final_policy_string: String,
    pub positional_output_warning: Option<String>,
    pub anchor_stop: bool,
    pub seed_offset: usize,
    pub seed_boost_threshold: i32,
    pub group_a: GroupAControlOptions,
    pub show_arg_desc: bool,
    pub no_unal: bool,
    pub sam_no_head: bool,
    pub sam_trunc_qname: bool,
    pub graph: GraphCliOptions,
    pub repeat: bool,
    pub use_repeat_index: bool,
    pub template_len_adjustment: bool,
    pub read_lengths: Vec<usize>,
    pub pattern_source: PatternSourceCliOptions,
    pub mates12: Vec<String>,
    pub pe_policy: PePolicy,
    pub min_fragment_len: usize,
    pub max_fragment_len: usize,
    pub cache: CacheCliOptions,
    pub descent: DescentCliOptions,
    pub extension: ExtensionControlOptions,
    pub core_diagnostics: CoreDiagnosticCliOptions,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct GroupAControlOptions {
    pub report_overhangs: bool,
    pub tighten: i32,
    pub dpad: usize,
    pub mapq_extra: bool,
    pub mapq_print_inputs: bool,
}

impl Default for GroupAControlOptions {
    fn default() -> Self {
        Self {
            // `gReportOverhangs` is initialized to true in aligner_seed.cpp.
            report_overhangs: true,
            tighten: 3,
            dpad: 15,
            mapq_extra: false,
            mapq_print_inputs: false,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ExtensionControlOptions {
    pub max_iters: usize,
    pub max_dp: usize,
    pub max_ug: usize,
    pub dp_fail_streak: usize,
    pub ee_fail_streak: usize,
    pub ug_fail_streak: usize,
    pub do_extend: bool,
    pub exact_upfront: bool,
    pub one_mm_upfront: bool,
    pub one_mm_min_len: usize,
}

impl Default for ExtensionControlOptions {
    fn default() -> Self {
        Self {
            max_iters: 400,
            max_dp: 300,
            max_ug: 300,
            dp_fail_streak: 15,
            ee_fail_streak: 15,
            ug_fail_streak: 15,
            do_extend: true,
            exact_upfront: true,
            one_mm_upfront: true,
            one_mm_min_len: 60,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct CacheCliOptions {
    pub limit: u32,
    pub size_bytes: u32,
    pub seed_cache_current_mb: u32,
    pub disabled: bool,
}

impl Default for CacheCliOptions {
    fn default() -> Self {
        Self {
            limit: 5,
            size_bytes: 0,
            seed_cache_current_mb: 20,
            disabled: true,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct DescentCliOptions {
    pub total_kb: SimpleFunc,
    pub landing: i32,
    pub exponent: f64,
    pub total_fmops: SimpleFunc,
}

impl Default for DescentCliOptions {
    fn default() -> Self {
        Self {
            total_kb: SimpleFunc::new(SimpleFuncType::Linear, 1024.0, f64::MAX, 0.0, 1024.0),
            landing: 20,
            exponent: 2.0,
            total_fmops: SimpleFunc::new(SimpleFuncType::Linear, 100.0, f64::MAX, 0.0, 10.0),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ChromosomeNameTransform {
    #[default]
    None,
    RemoveChr,
    AddChr,
    Conflict,
}

impl Deref for ParsedAlignOptions {
    type Target = AlignOptions;

    fn deref(&self) -> &Self::Target {
        &self.align
    }
}

impl ParsedAlignOptions {
    pub fn missing_read_group_id_warning(&self) -> Option<&'static str> {
        (!self.sam_rg_fields.is_empty() && self.sam_rg_id.is_none()).then_some(
            "Warning: --rg was specified without --rg-id also being specified.  @RG line is not printed unless --rg-id is specified.",
        )
    }

    pub fn uses_relaxed_score_min_probe(&self) -> bool {
        self.score_min_policy == Hisat2ScoreMin::Relaxed
    }

    pub fn input_kind(&self) -> InputKind {
        self.align.input_kind_with_mates12(!self.mates12.is_empty())
    }

    pub fn duplicate_mate_warnings(&self) -> Vec<String> {
        duplicate_mate_warnings(&self.align, &self.pattern_source)
    }

    pub fn validate(&self) -> Result<(), CliError> {
        if self.show_arg_desc || self.show_help || self.show_version {
            return Ok(());
        }
        if self.index.as_deref().is_some_and(|index| !index.is_empty())
            && self.min_intron_len > self.max_intron_len
        {
            return Err(CliError::new(format!(
                "--min-intronlen({}) should not be greater than --max-intronlen({})",
                self.min_intron_len, self.max_intron_len
            )));
        }
        self.align
            .validate_with_additional_input(!self.mates12.is_empty())?;
        Ok(())
    }

    pub fn paired_end_policy(&self) -> PairedEndPolicy {
        PairedEndPolicy::new(
            self.pe_policy,
            self.max_fragment_len,
            self.min_fragment_len,
            self.local_align,
            false,
            false,
            true,
            true,
            true,
        )
    }

    pub fn q_upto(&self) -> Option<u64> {
        self.upto
            .map(|upto| u64::from(self.pattern_source.skip) + u64::from(upto))
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum InputKind {
    None,
    Paired,
    Unpaired,
    Mixed,
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub enum PatternSourceFormat {
    Fasta,
    FastaContinuous,
    #[default]
    Fastq,
    TabMate5,
    TabMate6,
    Raw,
    CommandLine,
    Qseq,
}

impl PatternSourceFormat {
    pub fn trace_code(self) -> &'static str {
        match self {
            Self::Fasta => "1",
            Self::FastaContinuous => "2",
            Self::Fastq => "3",
            Self::TabMate5 => "4",
            Self::TabMate6 => "5",
            Self::Raw => "6",
            Self::CommandLine => "7",
            Self::Qseq => "8",
        }
    }

    pub fn trace_name(self) -> &'static str {
        match self {
            Self::Fasta => "FASTA",
            Self::FastaContinuous => "FASTA continuous",
            Self::Fastq => "FASTQ",
            Self::TabMate5 | Self::TabMate6 => "Tabbed mated",
            Self::Raw => "Raw",
            Self::CommandLine => "Command line",
            Self::Qseq => "Qseq",
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ReadFormat {
    Fasta,
    Fastq,
    Qseq,
}

impl ReadFormat {
    pub fn trace_code(self) -> &'static str {
        match self {
            Self::Fasta => "1",
            Self::Fastq => "3",
            Self::Qseq => "8",
        }
    }

    pub fn trace_name(self) -> &'static str {
        match self {
            Self::Fasta => "FASTA",
            Self::Fastq => "FASTQ",
            Self::Qseq => "QSEQ",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliError {
    message: String,
    rendering: CliErrorRendering,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CliErrorRendering {
    Default,
    Exact(String),
    Getopt {
        diagnostic: String,
        argv0: Option<String>,
        wrapper: Option<String>,
    },
}

impl CliError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            rendering: CliErrorRendering::Default,
        }
    }

    fn with_exact_stderr(message: impl Into<String>, stderr: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            rendering: CliErrorRendering::Exact(stderr.into()),
        }
    }

    fn missing_long_argument(name: &str) -> Self {
        Self::getopt(
            format!("option --{name} requires an argument"),
            format!("option '--{name}' requires an argument"),
        )
    }

    fn missing_short_argument(token: &str) -> Self {
        let option = token
            .chars()
            .nth(1)
            .expect("short option tokens always contain an option character");
        Self::getopt(
            format!("option {token} requires an argument"),
            format!("option requires an argument -- '{option}'"),
        )
    }

    fn no_argument_value(name: &str) -> Self {
        Self::getopt(
            format!("option --{name} does not take a value"),
            format!("option '--{name}' doesn't allow an argument"),
        )
    }

    fn unrecognized_long_option(name: &str) -> Self {
        Self::getopt(
            format!("unsupported option: --{name}"),
            format!("unrecognized option '--{name}'"),
        )
    }

    fn ambiguous_long_option(name: &str, possibilities: &[&str]) -> Self {
        let mut diagnostic = format!("option '--{name}' is ambiguous; possibilities:");
        for possibility in possibilities {
            diagnostic.push_str(" '--");
            diagnostic.push_str(possibility);
            diagnostic.push('\'');
        }
        Self::getopt(format!("unsupported option: --{name}"), diagnostic)
    }

    fn invalid_short_option(token: &str, option: char) -> Self {
        Self::getopt(
            format!("unsupported option: {token}"),
            format!("invalid option -- '{option}'"),
        )
    }

    fn getopt(message: impl Into<String>, diagnostic: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            rendering: CliErrorRendering::Getopt {
                diagnostic: diagnostic.into(),
                argv0: None,
                wrapper: None,
            },
        }
    }

    fn bad_function_type(message: impl Into<String>, value: &str) -> Self {
        Self::with_exact_stderr(
            message,
            format!(
                "Error: Bad function type '{value}'.  Should be C (constant), L (linear), S (square root) or G (natural log).\n"
            ),
        )
    }

    fn with_parser_context(mut self, argv0: &str, wrapper: Option<&str>) -> Self {
        match &mut self.rendering {
            CliErrorRendering::Getopt {
                argv0: error_argv0,
                wrapper: error_wrapper,
                ..
            } => {
                *error_argv0 = Some(argv0.to_string());
                *error_wrapper = wrapper.map(str::to_string);
            }
            CliErrorRendering::Default | CliErrorRendering::Exact(_) => {}
        }
        self
    }

    fn with_stderr_prefix(mut self, prefix: &str) -> Self {
        if prefix.is_empty() {
            return self;
        }
        let stderr = format!("{prefix}{}", self.render_stderr());
        self.rendering = CliErrorRendering::Exact(stderr);
        self
    }

    fn with_stderr_suffix(mut self, suffix: &str) -> Self {
        if suffix.is_empty() {
            return self;
        }
        let stderr = format!("{}{suffix}", self.render_stderr());
        self.rendering = CliErrorRendering::Exact(stderr);
        self
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    pub fn render_stderr(&self) -> String {
        match &self.rendering {
            CliErrorRendering::Default => format!("Error: {}\n", self.message),
            CliErrorRendering::Exact(stderr) => stderr.clone(),
            CliErrorRendering::Getopt {
                diagnostic,
                argv0,
                wrapper,
            } => format!(
                "{}: {diagnostic}\n{}",
                argv0.as_deref().unwrap_or("hisat2-rs"),
                usage_with_direct_warning(wrapper.as_deref())
            ),
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.message.fmt(f)
    }
}

impl Error for CliError {}

pub fn parse_align_args<I, S>(args: I) -> Result<ParsedAlignOptions, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    parse_align_args_impl(args, false)
}

pub fn parse_align_process_args<I, S>(args: I) -> Result<ParsedAlignOptions, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    parse_align_args_impl(args, true)
}

fn parse_align_args_impl<I, S>(
    args: I,
    process_positional_stage: bool,
) -> Result<ParsedAlignOptions, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let args: Vec<String> = args.into_iter().map(Into::into).collect();
    let argv0 = args
        .first()
        .cloned()
        .unwrap_or_else(|| "hisat2-rs".to_string());
    let mut options = AlignOptions::new(argv0.clone());
    let mut show_arg_desc = false;
    let mut no_unal = false;
    let mut sam_no_head = false;
    let mut sam_no_sq = false;
    let mut sam_rg_id = None;
    let mut sam_rg_fields = Vec::new();
    let mut chromosome_name_transform = ChromosomeNameTransform::None;
    let mut sam_trunc_qname = true;
    let mut graph = GraphCliOptions::default();
    let mut repeat = false;
    let mut use_repeat_index = true;
    let mut template_len_adjustment = true;
    let mut read_lengths = Vec::new();
    let mut pattern_source = PatternSourceCliOptions::default();
    let mut mates12 = Vec::new();
    let mut pe_policy = PePolicy::FR;
    let mut min_fragment_len = HISAT2_DEFAULT_MIN_FRAGMENT_LEN;
    let mut max_fragment_len = HISAT2_DEFAULT_MAX_FRAGMENT_LEN;
    let mut min_intron_len = HISAT2_DEFAULT_MIN_INTRON_LEN;
    let mut max_intron_len = HISAT2_DEFAULT_MAX_INTRON_LEN;
    let mut transcriptome = TranscriptomeCliState::default();
    let mut bwa_sw_like = false;
    let mut bowtie2_dp = 0;
    let mut sensitive = false;
    let mut very_sensitive = false;
    let mut gap_barrier = HISAT2_DEFAULT_GAP_BARRIER;
    let mut local_align = false;
    let mut noisy_hpolymer = false;
    let mut ignore_quals = false;
    let mut policy_fragments = Vec::new();
    let mut splice_settings = Vec::new();
    let mut seed_presets = Vec::new();
    let mut unknown_presets = Vec::new();
    let mut short_diagnostics = String::new();
    let mut nofw = false;
    let mut norc = false;
    let mut random_seed = 0;
    let mut non_deterministic = false;
    let mut sample_fraction = 1.1f32;
    let mut show_rand_seed = false;
    let mut seed_summary = false;
    let mut read_passthrough = false;
    let mut anchor_stop = true;
    let mut seed_offset = 0usize;
    let mut seed_boost_threshold = 300i32;
    let mut group_a = GroupAControlOptions::default();
    let mut cache = CacheCliOptions::default();
    let mut descent = DescentCliOptions::default();
    let mut extension = ExtensionControlOptions::default();
    let mut core_diagnostics = CoreDiagnosticCliOptions::default();
    let mut positionals = Vec::new();
    let mut reporting_option_order = ReportingOptionOrder::default();
    let mut index = 1;

    while index < args.len() {
        let token = &args[index];
        if token == "--" {
            positionals.extend(args[index + 1..].iter().cloned());
            break;
        }
        if let Some(long) = token.strip_prefix("--") {
            let (name, inline_value) = split_long_option(long);
            let long_option = resolve_long_option(name).map_err(|error| {
                let error = error.with_parser_context(&argv0, options.wrapper.as_deref());
                with_cxx_internal_exception(error, &args)
            })?;
            if inline_value.is_some() && !long_option.takes_value {
                let error = CliError::no_argument_value(long_option.name)
                    .with_parser_context(&argv0, options.wrapper.as_deref());
                return Err(with_cxx_internal_exception(error, &args));
            }
            let name = long_option.name;
            if let Err(error) = handle_long_option(
                name,
                inline_value,
                &args,
                &mut index,
                &mut options,
                &mut show_arg_desc,
                &mut no_unal,
                &mut sam_no_head,
                &mut sam_no_sq,
                &mut sam_rg_id,
                &mut sam_rg_fields,
                &mut chromosome_name_transform,
                &mut sam_trunc_qname,
                &mut graph,
                &mut repeat,
                &mut use_repeat_index,
                &mut template_len_adjustment,
                &mut read_lengths,
                &mut pattern_source,
                &mut mates12,
                &mut pe_policy,
                &mut min_fragment_len,
                &mut max_fragment_len,
                &mut min_intron_len,
                &mut max_intron_len,
                &mut transcriptome,
                &mut bwa_sw_like,
                &mut bowtie2_dp,
                &mut sensitive,
                &mut very_sensitive,
                &mut gap_barrier,
                &mut local_align,
                &mut noisy_hpolymer,
                &mut ignore_quals,
                &mut policy_fragments,
                &mut splice_settings,
                &mut seed_presets,
                &mut unknown_presets,
                &mut nofw,
                &mut norc,
                &mut random_seed,
                &mut non_deterministic,
                &mut sample_fraction,
                &mut show_rand_seed,
                &mut seed_summary,
                &mut read_passthrough,
                &mut anchor_stop,
                &mut seed_offset,
                &mut seed_boost_threshold,
                &mut group_a,
                &mut cache,
                &mut descent,
                &mut extension,
                &mut core_diagnostics,
            ) {
                if matches!(name, "cachelim" | "cachesz" | "seed-cache-sz")
                    && !error.message().starts_with("option --")
                {
                    let error = CliError::with_exact_stderr(
                        error.message(),
                        format!(
                            "{}\n{}",
                            error.message(),
                            usage_with_direct_warning(options.wrapper.as_deref())
                        ),
                    );
                    return Err(with_cxx_internal_exception(error, &args));
                }
                if name == "gbar" && error.message() == "--gbar must be no less than 1" {
                    return Err(CliError::with_exact_stderr(
                        error.message(),
                        format!(
                            "{}\n{}Error: Encountered internal HISAT2 exception (#1)\nCommand: {} \n",
                            error.message(),
                            usage_with_direct_warning(options.wrapper.as_deref()),
                            args.join(" ")
                        ),
                    ));
                }
                if matches!(
                    name,
                    "pen-cansplice"
                        | "pen-noncansplice"
                        | "pen-conflictsplice"
                        | "min-intronlen"
                        | "max-intronlen"
                        | "max-altstried"
                ) && error.message().starts_with("--")
                {
                    return Err(CliError::with_exact_stderr(
                        error.message(),
                        format!(
                            "{}\n{}",
                            error.message(),
                            usage_with_direct_warning(options.wrapper.as_deref())
                        ),
                    ));
                }
                if matches!(
                    name,
                    "dovetail"
                        | "no-dovetail"
                        | "contain"
                        | "no-contain"
                        | "overlap"
                        | "no-overlap"
                ) {
                    return Err(CliError::with_exact_stderr(
                        error.message(),
                        format!(
                            "{}Error: Encountered internal HISAT2 exception (#1)\nCommand: {} \n",
                            usage_with_direct_warning(options.wrapper.as_deref()),
                            args.join(" ")
                        ),
                    ));
                }
                let error = error.with_parser_context(&argv0, options.wrapper.as_deref());
                if matches!(
                    name,
                    "show-rand-seed"
                        | "filepar"
                        | "nofw"
                        | "norc"
                        | "sam-omit-sec-seq"
                        | "omit-sec-seq"
                        | "mapq-v"
                        | "qc-filter"
                        | "no-unal"
                ) {
                    let message = error.message().to_string();
                    return Err(CliError::with_exact_stderr(
                        message,
                        format!(
                            "{}Error: Encountered internal HISAT2 exception (#1)\nCommand: {} \n",
                            error.render_stderr(),
                            args.join(" ")
                        ),
                    ));
                }
                return Err(with_cxx_internal_exception(error, &args));
            }
            match name {
                "all" => reporting_option_order.record(ReportingOverride::All),
                "khits" => reporting_option_order.record(ReportingOverride::KHits),
                _ => {}
            }
            if show_arg_desc || options.show_help {
                break;
            }
        } else if token.starts_with('-') && token.len() > 1 {
            if let Err(error) = handle_short_options(
                token,
                &args,
                &mut index,
                &mut options,
                &mut pattern_source,
                &mut min_fragment_len,
                &mut max_fragment_len,
                &mut policy_fragments,
                &mut seed_presets,
                &mut unknown_presets,
                &mut seed_offset,
                &mut short_diagnostics,
                &mut reporting_option_order,
            ) {
                let error = error.with_parser_context(&argv0, options.wrapper.as_deref());
                return Err(with_cxx_internal_exception(error, &args));
            }
            if options.show_help {
                break;
            }
        } else {
            positionals.push(token.clone());
        }
        index += 1;
    }

    let exits_during_option_parsing = show_arg_desc || options.show_help;
    let unknown_preset_stderr = render_unknown_preset_diagnostics(&unknown_presets);
    let final_policy_string =
        build_final_policy_string(local_align, &policy_fragments, &seed_presets);
    let mut verbose_presets = vec![if local_align {
        "sensitive-local".to_string()
    } else {
        "sensitive".to_string()
    }];
    verbose_presets.extend(
        seed_presets
            .iter()
            .map(|&(preset, mode)| seed_preset_name(preset, mode.local(local_align)).to_string()),
    );
    let (mut scoring, ignored_end_to_end_match_bonus, mut seed_policy, fail_streak_tmp) =
        if exits_during_option_parsing {
            (
                Hisat2CliScoring::for_local(local_align),
                false,
                SeedAlignmentPolicy::preset(SeedPreset::Sensitive, local_align),
                0,
            )
        } else {
            match finalize_alignment_policy(
                local_align,
                noisy_hpolymer,
                ignore_quals,
                &policy_fragments,
                &seed_presets,
                &splice_settings,
                transcriptome.transcriptome_assembly,
            ) {
                Ok(finalized) => finalized,
                Err(error) if process_positional_stage => {
                    return Err(with_cxx_internal_exception(
                        error.with_stderr_prefix(&unknown_preset_stderr),
                        &args,
                    ));
                }
                Err(error) => return Err(error),
            }
        };
    if bwa_sw_like {
        scoring = scoring.with_bwa_sw_like(Some(Hisat2BwaSwLike::DEFAULT));
    }
    if fail_streak_tmp > 0 {
        extension.ee_fail_streak = fail_streak_tmp;
        extension.ug_fail_streak = fail_streak_tmp;
        extension.dp_fail_streak = fail_streak_tmp;
    }
    scoring = scoring.with_gap_barrier(gap_barrier);
    if sensitive {
        if bowtie2_dp == 0 {
            bowtie2_dp = 1;
        }
        if options.khits.unwrap_or(0) < 10 {
            options.khits = Some(10);
        }
        scoring = scoring.with_score_min(
            Hisat2ScoreMin::from_cli_value(Some("L,0,-0.5"))
                .map_err(|invalid| CliError::new(invalid.to_string()))?,
        );
    } else if very_sensitive {
        bowtie2_dp = 2;
        if options.khits.unwrap_or(0) < 30 {
            options.khits = Some(30);
        }
        scoring = scoring.with_score_min(
            Hisat2ScoreMin::from_cli_value(Some("L,0,-1"))
                .map_err(|invalid| CliError::new(invalid.to_string()))?,
        );
    }
    if process_positional_stage && !exits_during_option_parsing {
        validate_cpp_mate_count(&options).map_err(|error| {
            with_cxx_internal_exception(error.with_stderr_prefix(&unknown_preset_stderr), &args)
        })?;
        validate_cpp_quality_files(&options, &pattern_source).map_err(|error| {
            with_cxx_internal_exception(error.with_stderr_prefix(&unknown_preset_stderr), &args)
        })?;
    }
    options.min_intron_len = min_intron_len;
    options.max_intron_len = max_intron_len;
    let transcriptome_policy = transcriptome.finalized_policy(
        min_intron_len,
        max_intron_len,
        options.no_spliced_alignment,
        options.avoid_pseudogene,
    );
    let seed_mismatch_adjustment =
        (seed_policy.seed_mms >= seed_policy.seed_len).then(|| SeedMismatchAdjustment {
            original_mms: seed_policy.seed_mms,
            seed_len: seed_policy.seed_len,
            effective_mms: seed_policy.seed_len.wrapping_sub(1),
        });
    if let Some(adjustment) = seed_mismatch_adjustment {
        seed_policy.seed_mms = adjustment.effective_mms;
    }
    let all_hits_khits_warning = reporting_option_order.conflict_warning();
    let mut positional_output_warning = if exits_during_option_parsing || options.show_version {
        None
    } else if process_positional_stage {
        let mut diagnostics = short_diagnostics.clone();
        diagnostics.push_str(&unknown_preset_stderr);
        if let Some(warning) = all_hits_khits_warning {
            diagnostics.push_str(warning);
        }
        if core_diagnostics.verbose {
            for preset in &verbose_presets {
                diagnostics.push_str("Applying preset: '");
                diagnostics.push_str(preset);
                diagnostics.push_str("' using preset menu 'V0'\n");
            }
            diagnostics.push_str("Final policy string: '");
            diagnostics.push_str(&final_policy_string);
            diagnostics.push_str("'\n");
        }
        if core_diagnostics.start_verbose {
            diagnostics.push_str("Parsing index and read arguments: ");
            diagnostics.push_str(&cxx_local_hms());
            diagnostics.push('\n');
        }
        diagnostics.push_str(&render_duplicate_mate_diagnostics(
            &options,
            &pattern_source,
        ));
        if !sam_rg_fields.is_empty() && sam_rg_id.is_none() {
            diagnostics.push_str("Warning: --rg was specified without --rg-id also being specified.  @RG line is not printed unless --rg-id is specified.\n");
        }
        if let Some(adjustment) = seed_mismatch_adjustment {
            diagnostics.push_str(&adjustment.warning());
            diagnostics.push('\n');
        }
        let timing = options.timing;
        apply_process_positional_fallbacks(&mut options, !mates12.is_empty(), positionals).map_err(
            |error| {
                let error = error
                    .with_stderr_prefix(&diagnostics)
                    .with_stderr_suffix(if timing {
                        "Overall time: 00:00:00\n"
                    } else {
                        ""
                    });
                if error
                    .message()
                    .starts_with("unexpected positional argument:")
                {
                    with_cxx_internal_exception(error, &args)
                } else {
                    error
                }
            },
        )?
    } else {
        apply_positional_fallbacks(&mut options, !mates12.is_empty(), positionals)?
    };
    if let Some(warning) = all_hits_khits_warning {
        positional_output_warning = Some(format!(
            "{warning}{}",
            positional_output_warning.unwrap_or_default()
        ));
    }
    options.n_penalty = scoring.n_penalty();
    if options.score_min.is_some() {
        options.score_min = Some(scoring.score_min().to_cli_value());
    }
    if options.n_ceil.is_some() {
        options.n_ceil = Some(n_ceil_to_cli_value(scoring.n_ceil()));
    }
    Ok(ParsedAlignOptions {
        align: options,
        bwa_sw_like,
        local_align,
        bowtie2_dp,
        scoring,
        ignored_end_to_end_match_bonus,
        transcriptome_policy,
        rna_strandness: transcriptome.rna_strandness,
        omit_sec_seq: transcriptome.omit_sec_seq,
        sam_no_sq,
        sam_rg_id,
        sam_rg_fields,
        chromosome_name_transform,
        splicesite_db_only: transcriptome.splicesite_db_only,
        match_bonus: scoring.match_bonus_value(),
        score_min_policy: scoring.score_min(),
        seed_policy,
        seed_mismatch_adjustment,
        nofw,
        norc,
        random_seed,
        non_deterministic,
        sample_fraction,
        show_rand_seed,
        seed_summary,
        read_passthrough,
        unknown_presets,
        verbose_presets,
        final_policy_string,
        positional_output_warning,
        anchor_stop,
        seed_offset,
        seed_boost_threshold,
        group_a,
        show_arg_desc,
        no_unal,
        sam_no_head,
        sam_trunc_qname,
        graph,
        repeat,
        use_repeat_index,
        template_len_adjustment,
        read_lengths,
        pattern_source,
        mates12,
        pe_policy,
        min_fragment_len,
        max_fragment_len,
        cache,
        descent,
        extension,
        core_diagnostics,
    })
}

fn cxx_local_hms() -> String {
    #[cfg(unix)]
    unsafe {
        #[repr(C)]
        struct Tm {
            tm_sec: i32,
            tm_min: i32,
            tm_hour: i32,
            tm_mday: i32,
            tm_mon: i32,
            tm_year: i32,
            tm_wday: i32,
            tm_yday: i32,
            tm_isdst: i32,
            tm_gmtoff: i64,
            tm_zone: *const i8,
        }
        unsafe extern "C" {
            fn time(value: *mut i64) -> i64;
            fn localtime_r(value: *const i64, result: *mut Tm) -> *mut Tm;
        }
        let now = time(std::ptr::null_mut());
        let mut local = std::mem::MaybeUninit::<Tm>::uninit();
        if !localtime_r(&now, local.as_mut_ptr()).is_null() {
            let local = local.assume_init();
            return format!(
                "{:02}:{:02}:{:02}",
                local.tm_hour, local.tm_min, local.tm_sec
            );
        }
    }
    "00:00:00".to_string()
}

fn with_cxx_internal_exception(error: CliError, args: &[String]) -> CliError {
    let trailer = format!(
        "Error: Encountered internal HISAT2 exception (#1)\nCommand: {} \n",
        args.join(" ")
    );
    let rendered = error.render_stderr();
    if rendered.ends_with(&trailer) {
        return error;
    }
    let message = error.message().to_string();
    let stderr = format!("{rendered}{trailer}");
    CliError::with_exact_stderr(message, stderr)
}

pub fn usage(wrapper: Option<&str>) -> &'static str {
    if wrapper == Some("basic-0") {
        BASIC_WRAPPER_USAGE
    } else {
        DIRECT_USAGE
    }
}

fn usage_with_direct_warning(wrapper: Option<&str>) -> String {
    let mut rendered = usage(wrapper).to_string();
    if wrapper.unwrap_or_default().is_empty() {
        rendered.push_str(DIRECT_CALL_WARNING);
    }
    rendered
}

pub fn arg_desc() -> &'static str {
    ARG_DESC
}

pub fn version(argv0: &str) -> String {
    let bitness = match std::mem::size_of::<*const ()>() {
        4 => "32-bit".to_string(),
        8 => "64-bit".to_string(),
        size => format!("Neither 32- nor 64-bit: sizeof(void*) = {size}"),
    };
    format!(
        "{argv0} version {HISAT2_VERSION}\n\
{bitness}\n\
Built on {}\n\
Target: {}\n\
Compiler: {}\n\
Options: opt-level={}, debug={}\n\
Sizeof {{int, long, long long, void*, size_t, off_t}}: {{{}, {}, {}, {}, {}, {}}}\n",
        env!("HISAT2_BUILD_HOST"),
        env!("HISAT2_BUILD_TARGET"),
        env!("HISAT2_RUSTC_VERSION"),
        env!("HISAT2_BUILD_OPT_LEVEL"),
        env!("HISAT2_BUILD_DEBUG"),
        std::mem::size_of::<std::ffi::c_int>(),
        std::mem::size_of::<std::ffi::c_long>(),
        std::mem::size_of::<std::ffi::c_longlong>(),
        std::mem::size_of::<*const ()>(),
        std::mem::size_of::<usize>(),
        std::mem::size_of::<i64>(),
    )
}

fn split_long_option(option: &str) -> (&str, Option<&str>) {
    option
        .split_once('=')
        .map_or((option, None), |(name, value)| (name, Some(value)))
}

#[derive(Debug, Clone, Copy)]
struct LongOptionSpec {
    name: &'static str,
    takes_value: bool,
}

fn resolve_long_option(name: &str) -> Result<LongOptionSpec, CliError> {
    let mut exact = None;
    let mut possibilities = Vec::new();
    for line in ARG_DESC.lines().take_while(|line| *line != "f\t0") {
        let Some((candidate, arity)) = line.split_once('\t') else {
            continue;
        };
        let spec = LongOptionSpec {
            name: candidate,
            takes_value: arity == "1",
        };
        if candidate == name {
            exact = Some(spec);
        }
        if candidate.starts_with(name) {
            possibilities.push(spec);
        }
    }
    if let Some(exact) = exact {
        return Ok(exact);
    }
    match possibilities.as_slice() {
        [] => Err(CliError::unrecognized_long_option(name)),
        [only] => Ok(*only),
        multiple
            if multiple.iter().all(|option| {
                option.takes_value == multiple[0].takes_value
                    && getopt_long_identity(option.name) == getopt_long_identity(multiple[0].name)
            }) =>
        {
            Ok(multiple[0])
        }
        multiple => {
            let first = multiple[0];
            let possibilities = multiple
                .iter()
                .enumerate()
                .filter_map(|(index, option)| {
                    (index == 0
                        || option.takes_value != first.takes_value
                        || getopt_long_identity(option.name) != getopt_long_identity(first.name))
                    .then_some(option.name)
                })
                .collect::<Vec<_>>();
            Err(CliError::ambiguous_long_option(name, &possibilities))
        }
    }
}

fn getopt_long_identity(name: &'static str) -> &'static str {
    match name {
        "integer-quals" | "int-quals" => "ARG_INTEGER_QUALS",
        "metrics" | "met" => "ARG_METRIC_IVAL",
        "metrics-file" | "met-file" => "ARG_METRIC_FILE",
        "metrics-stderr" | "met-stderr" => "ARG_METRIC_STDERR",
        "metrics-per-read" | "met-read" => "ARG_METRIC_PER_READ",
        "qupto" | "upto" => "u",
        "phred33-quals" | "phred33" => "ARG_PHRED33",
        "phred64-quals" | "phred64" | "solexa1.3-quals" => "ARG_PHRED64",
        "sam-omit-sec-seq" | "omit-sec-seq" => "ARG_SAM_OMIT_SEC_SEQ",
        "sam-no-head" | "sam-nohead" | "sam-noHD" | "sam-no-hd" | "no-head" | "no-hd" | "no-HD" => {
            "ARG_SAM_NOHEAD"
        }
        "sam-nosq" | "sam-no-sq" | "sam-noSQ" | "no-sq" | "no-SQ" => "ARG_SAM_NOSQ",
        "sam-RG" | "sam-rg" | "RG" | "rg" => "ARG_SAM_RG",
        "sam-rg-id" | "rg-id" => "ARG_SAM_RGID",
        "seed-summ" | "seed-summary" => "ARG_SEED_SUMM",
        "454" | "ion-torrent" => "ARG_NOISY_HPOLY",
        "score-min" | "min-score" => "ARG_SCORE_MIN",
        "non-deterministic" | "nondeterministic" => "ARG_NON_DETERMINISTIC",
        "pen-intronlen" | "pen-canintronlen" => "ARG_PEN_CANINTRONLEN",
        "transcriptome-mapping-only" | "tmo" => "ARG_TRANSCRIPTOME_MAPPING_ONLY",
        "downstream-transcriptome-assembly" | "dta" => "ARG_TRANSCRIPTOME_ASSEMBLY",
        _ => name,
    }
}

fn handle_long_option(
    name: &str,
    inline_value: Option<&str>,
    args: &[String],
    index: &mut usize,
    options: &mut AlignOptions,
    show_arg_desc: &mut bool,
    no_unal: &mut bool,
    sam_no_head: &mut bool,
    sam_no_sq: &mut bool,
    sam_rg_id: &mut Option<String>,
    sam_rg_fields: &mut Vec<String>,
    chromosome_name_transform: &mut ChromosomeNameTransform,
    sam_trunc_qname: &mut bool,
    graph: &mut GraphCliOptions,
    repeat: &mut bool,
    use_repeat_index: &mut bool,
    template_len_adjustment: &mut bool,
    read_lengths: &mut Vec<usize>,
    pattern_source: &mut PatternSourceCliOptions,
    mates12: &mut Vec<String>,
    pe_policy: &mut PePolicy,
    min_fragment_len: &mut usize,
    max_fragment_len: &mut usize,
    min_intron_len: &mut usize,
    max_intron_len: &mut usize,
    transcriptome: &mut TranscriptomeCliState,
    bwa_sw_like: &mut bool,
    bowtie2_dp: &mut i32,
    sensitive: &mut bool,
    very_sensitive: &mut bool,
    gap_barrier: &mut i32,
    local_align: &mut bool,
    noisy_hpolymer: &mut bool,
    ignore_quals: &mut bool,
    policy_fragments: &mut Vec<String>,
    splice_settings: &mut Vec<SplicePolicySetting>,
    seed_presets: &mut Vec<(SeedPreset, SeedPresetMode)>,
    unknown_presets: &mut Vec<String>,
    nofw: &mut bool,
    norc: &mut bool,
    random_seed: &mut u32,
    non_deterministic: &mut bool,
    sample_fraction: &mut f32,
    show_rand_seed: &mut bool,
    seed_summary: &mut bool,
    read_passthrough: &mut bool,
    anchor_stop: &mut bool,
    seed_offset: &mut usize,
    seed_boost_threshold: &mut i32,
    group_a: &mut GroupAControlOptions,
    cache: &mut CacheCliOptions,
    descent: &mut DescentCliOptions,
    extension: &mut ExtensionControlOptions,
    core_diagnostics: &mut CoreDiagnosticCliOptions,
) -> Result<(), CliError> {
    match name {
        "help" | "usage" => set_no_value_flag(name, inline_value, || options.show_help = true),
        "version" => set_no_value_flag(name, inline_value, || options.show_version = true),
        "arg-desc" => set_no_value_flag(name, inline_value, || *show_arg_desc = true),
        "verbose" => set_no_value_flag(name, inline_value, || core_diagnostics.verbose = true),
        "startverbose" => {
            set_no_value_flag(name, inline_value, || core_diagnostics.start_verbose = true)
        }
        "sanity" => set_no_value_flag(name, inline_value, || core_diagnostics.sanity_check = true),
        "pause" => {
            set_no_value_flag(name, inline_value, || core_diagnostics.pause = true)?;
            Err(CliError::with_exact_stderr(
                "registered option --pause falls through to usage",
                format!(
                    "{}Error: Encountered internal HISAT2 exception (#1)\nCommand: {} \n",
                    usage_with_direct_warning(options.wrapper.as_deref()),
                    args.join(" ")
                ),
            ))
        }
        "orig" => {
            core_diagnostics.original_reference =
                take_long_value_preserving_empty(name, inline_value, args, index)?;
            if core_diagnostics.original_reference.is_empty() {
                return Err(CliError::with_exact_stderr(
                    "--orig arg must be followed by a string",
                    format!(
                        "--orig arg must be followed by a string\n{}",
                        usage_with_direct_warning(options.wrapper.as_deref())
                    ),
                ));
            }
            Ok(())
        }
        "refidx" => set_no_value_flag(name, inline_value, || {
            core_diagnostics.reference_indexes = true
        }),
        "partition" => {
            core_diagnostics.partition_size = parse_cxx_stream_i32_or_zero(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
            );
            Ok(())
        }
        "shmem" => set_no_value_flag(name, inline_value, || core_diagnostics.shared_memory = true),
        "hadoopout" => {
            set_no_value_flag(name, inline_value, || core_diagnostics.hadoop_output = true)
        }
        "fuzzy" => set_no_value_flag(name, inline_value, || {
            core_diagnostics.fuzzy_reads = true;
            pattern_source.fuzzy = true;
        }),
        "fullref" => set_no_value_flag(name, inline_value, || {
            core_diagnostics.full_reference_names = true
        }),
        "read-times" => {
            set_no_value_flag(name, inline_value, || core_diagnostics.read_times = true)
        }
        "test-25" => set_no_value_flag(name, inline_value, || core_diagnostics.test_25 = true),
        "metrics" | "met" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            options.metrics_interval = parse_positive_cxx_u32("metrics", &value).map_err(|_| {
                CliError::with_exact_stderr(
                    "--metrics arg must be at least 1",
                    format!(
                        "--metrics arg must be at least 1\n{}",
                        usage_with_direct_warning(options.wrapper.as_deref())
                    ),
                )
            })?;
            Ok(())
        }
        "metrics-file" | "met-file" => {
            options.metrics_file = Some(take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "metrics-stderr" | "met-stderr" => {
            set_no_value_flag(name, inline_value, || options.metrics_stderr = true)
        }
        "metrics-per-read" | "met-read" => {
            set_no_value_flag(name, inline_value, || options.metrics_per_read = true)
        }
        "cachelim" => {
            cache.limit = parse_cxx_positive_pattern_int(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
                "--cachelim arg must be at least 1",
            )?;
            Ok(())
        }
        "cachesz" => {
            let megabytes = parse_cxx_positive_pattern_int(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
                "--cachesz arg must be at least 1",
            )?;
            cache.size_bytes = megabytes.wrapping_mul(1024 * 1024);
            Ok(())
        }
        "seed-cache-sz" => {
            cache.seed_cache_current_mb = parse_cxx_positive_pattern_int(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
                "--seed-cache-sz arg must be at least 1",
            )?;
            Ok(())
        }
        "cache" => set_no_value_flag(name, inline_value, || cache.disabled = false),
        "no-cache" => set_no_value_flag(name, inline_value, || cache.disabled = true),
        "extends" => {
            extension.max_iters = parse_cxx_stream_usize_or_zero(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
            );
            Ok(())
        }
        "no-extend" => set_no_value_flag(name, inline_value, || extension.do_extend = false),
        "dp-fails" => {
            extension.max_dp = parse_cxx_stream_usize_or_zero(&take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "ug-fails" => {
            extension.max_ug = parse_cxx_stream_usize_or_zero(&take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "dp-fail-streak" => {
            extension.dp_fail_streak = parse_cxx_stream_usize_or_zero(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
            );
            Ok(())
        }
        "ee-fail-streak" => {
            extension.ee_fail_streak = parse_cxx_stream_usize_or_zero(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
            );
            Ok(())
        }
        "ug-fail-streak" => {
            extension.ug_fail_streak = parse_cxx_stream_usize_or_zero(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
            );
            Ok(())
        }
        "exact-upfront" => set_no_value_flag(name, inline_value, || extension.exact_upfront = true),
        "no-exact-upfront" => {
            set_no_value_flag(name, inline_value, || extension.exact_upfront = false)
        }
        "1mm-upfront" => set_no_value_flag(name, inline_value, || extension.one_mm_upfront = true),
        "no-1mm-upfront" => {
            set_no_value_flag(name, inline_value, || extension.one_mm_upfront = false)
        }
        "1mm-minlen" => {
            extension.one_mm_min_len = parse_cxx_stream_usize_or_zero(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
            );
            Ok(())
        }
        "desc-kb" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            if !value.is_empty() {
                descent.total_kb = parse_descent_simple_func(&value, 0.0, 1024.0, 1024.0)?;
            }
            Ok(())
        }
        "desc-fmops" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            if !value.is_empty() {
                descent.total_fmops = parse_descent_simple_func(&value, 0.0, 10.0, 100.0)?;
            }
            Ok(())
        }
        "desc-landing" => {
            descent.landing = parse_cxx_stream_i32(&take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "desc-exp" => {
            descent.exponent = parse_cxx_stream_f64(&take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            if descent.exponent < 0.0 {
                return Err(CliError::with_exact_stderr(
                    "--desc-exp must be greater than or equal to 0",
                    "Error: --desc-exp must be greater than or equal to 0\n",
                ));
            }
            Ok(())
        }
        "time" => set_no_value_flag(name, inline_value, || options.timing = true),
        "mm" => set_no_value_flag(name, inline_value, || options.use_mm = true),
        "mmsweep" => set_no_value_flag(name, inline_value, || options.mm_sweep = true),
        "color" => Err(CliError::with_exact_stderr(
            "-C specified but HISAT2 does not support colorspace input",
            "Error: -C specified but Bowtie 2 does not support colorspace input.\n",
        )),
        "sam-nosq" | "sam-no-sq" | "sam-noSQ" | "no-sq" | "no-SQ" => {
            set_no_value_flag(name, inline_value, || *sam_no_sq = true)
        }
        "sam-RG" | "sam-rg" | "RG" | "rg" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            if let Some(id) = value.strip_prefix("ID:") {
                *sam_rg_id = Some(id.to_string());
            } else {
                sam_rg_fields.push(value);
            }
            Ok(())
        }
        "sam-rg-id" | "rg-id" => {
            *sam_rg_id = Some(take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "remove-chrname" => set_no_value_flag(name, inline_value, || {
            *chromosome_name_transform = match *chromosome_name_transform {
                ChromosomeNameTransform::AddChr | ChromosomeNameTransform::Conflict => {
                    ChromosomeNameTransform::Conflict
                }
                _ => ChromosomeNameTransform::RemoveChr,
            }
        }),
        "add-chrname" => set_no_value_flag(name, inline_value, || {
            *chromosome_name_transform = match *chromosome_name_transform {
                ChromosomeNameTransform::RemoveChr | ChromosomeNameTransform::Conflict => {
                    ChromosomeNameTransform::Conflict
                }
                _ => ChromosomeNameTransform::AddChr,
            }
        }),
        "fasta" => set_no_value_flag(name, inline_value, || {
            set_pattern_source_format(options, pattern_source, PatternSourceFormat::Fasta)
        }),
        "fastq" => set_no_value_flag(name, inline_value, || {
            set_pattern_source_format(options, pattern_source, PatternSourceFormat::Fastq)
        }),
        "qseq" => set_no_value_flag(name, inline_value, || {
            set_pattern_source_format(options, pattern_source, PatternSourceFormat::Qseq)
        }),
        "filepar" => set_no_value_flag(name, inline_value, || pattern_source.file_parallel = true),
        "12" | "tab5" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            mates12.extend(split_cxx_comma_list(&value));
            set_pattern_source_format(options, pattern_source, PatternSourceFormat::TabMate5);
            Ok(())
        }
        "quals" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            options.qualities.extend(split_cxx_comma_list(&value));
            pattern_source.integer_qualities = true;
            Ok(())
        }
        "Q1" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            options.qualities1.extend(split_cxx_comma_list(&value));
            pattern_source.integer_qualities = true;
            Ok(())
        }
        "Q2" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            options.qualities2.extend(split_cxx_comma_list(&value));
            pattern_source.integer_qualities = true;
            Ok(())
        }
        "tab6" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            mates12.extend(split_cxx_comma_list(&value));
            set_pattern_source_format(options, pattern_source, PatternSourceFormat::TabMate6);
            Ok(())
        }
        "qc-filter" => set_no_value_flag(name, inline_value, || options.qc_filter = true),
        "nofw" => set_no_value_flag(name, inline_value, || *nofw = true),
        "norc" => set_no_value_flag(name, inline_value, || *norc = true),
        "no-spliced-alignment" => {
            set_no_value_flag(name, inline_value, || options.no_spliced_alignment = true)
        }
        "rna-strandness" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            transcriptome.rna_strandness = value.parse().map_err(|_| {
                CliError::with_exact_stderr(
                    "should be one of F, R, FR, or RF",
                    "Error: should be one of F, R, FR, or RF \n",
                )
            })?;
            Ok(())
        }
        "transcriptome-mapping-only" | "tmo" => set_no_value_flag(name, inline_value, || {
            transcriptome.transcriptome_mapping_only = true
        }),
        "downstream-transcriptome-assembly" | "dta" => {
            set_no_value_flag(name, inline_value, || {
                transcriptome.transcriptome_assembly = true
            })
        }
        "dta-cufflinks" => set_no_value_flag(name, inline_value, || {
            transcriptome.transcriptome_assembly = true;
            transcriptome.xs_only = true;
        }),
        "splicesite-db-only" => set_no_value_flag(name, inline_value, || {
            transcriptome.splicesite_db_only = true
        }),
        "avoid-pseudogene" => {
            set_no_value_flag(name, inline_value, || options.avoid_pseudogene = true)
        }
        "no-discordant" => {
            set_no_value_flag(name, inline_value, || options.report_discordant = false)
        }
        "no-mixed" => set_no_value_flag(name, inline_value, || options.report_mixed = false),
        "bwa-sw-like" => set_no_value_flag(name, inline_value, || {
            *bwa_sw_like = true;
            *local_align = true;
            policy_fragments.push("MA=1;MMP=C3;RDG=5,2;RFG=5,2".to_string());
        }),
        "end-to-end" => set_no_value_flag(name, inline_value, || *local_align = false),
        "ignore-quals" => set_no_value_flag(name, inline_value, || *ignore_quals = true),
        "454" | "ion-torrent" => set_no_value_flag(name, inline_value, || *noisy_hpolymer = true),
        "policy" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            if !value.is_empty() {
                policy_fragments.push(value);
            }
            Ok(())
        }
        "gbar" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            *gap_barrier =
                parse_cxx_positive_pattern_int(&value, "--gbar must be no less than 1")? as i32;
            Ok(())
        }
        "ungapped" | "no-ungapped" => set_no_value_flag(name, inline_value, || {}),
        "very-fast" => set_no_value_flag(name, inline_value, || {
            seed_presets.push((SeedPreset::VeryFast, SeedPresetMode::FinalAlignmentMode))
        }),
        "fast" => set_no_value_flag(name, inline_value, || {
            seed_presets.push((SeedPreset::Fast, SeedPresetMode::FinalAlignmentMode));
            *use_repeat_index = false;
        }),
        "preset" => {
            push_named_seed_preset(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
                seed_presets,
                unknown_presets,
            )?;
            Ok(())
        }
        "sensitive" => set_no_value_flag(name, inline_value, || {
            *sensitive = true;
            seed_presets.push((SeedPreset::Sensitive, SeedPresetMode::FinalAlignmentMode));
        }),
        "very-sensitive" => set_no_value_flag(name, inline_value, || {
            *very_sensitive = true;
            seed_presets.push((
                SeedPreset::VerySensitive,
                SeedPresetMode::FinalAlignmentMode,
            ));
        }),
        "bowtie2-dp" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            let message = "--bowtie2-dp arg must be 0, 1, or 2";
            *bowtie2_dp = parse_cxx_nonnegative_pattern_int(&value, message).map_err(|_| {
                CliError::with_exact_stderr(
                    message,
                    format!(
                        "{message}\n{}",
                        usage_with_direct_warning(options.wrapper.as_deref())
                    ),
                )
            })? as i32;
            Ok(())
        }
        "cp-min" | "cp-ival" => {
            take_long_value_preserving_empty(name, inline_value, args, index)?;
            Ok(())
        }
        "tri" | "sse8" | "no-sse8" => set_no_value_flag(name, inline_value, || {}),
        "repeat" => set_no_value_flag(name, inline_value, || *repeat = true),
        "no-repeat-index" => set_no_value_flag(name, inline_value, || *use_repeat_index = false),
        "no-anchorstop" => set_no_value_flag(name, inline_value, || *anchor_stop = false),
        "show-rand-seed" => set_no_value_flag(name, inline_value, || *show_rand_seed = true),
        "seed-summ" | "seed-summary" => {
            set_no_value_flag(name, inline_value, || *seed_summary = true)
        }
        "passthrough" => set_no_value_flag(name, inline_value, || *read_passthrough = true),
        "sample" => {
            *sample_fraction = parse_cxx_stream_f64(&take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?) as f32;
            Ok(())
        }
        "seed-off" => {
            *seed_offset = parse_cxx_stream_usize_or_zero(&take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "seed-boost" => {
            *seed_boost_threshold = parse_cxx_stream_i32(&take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "overhang" => set_no_value_flag(name, inline_value, || group_a.report_overhangs = true),
        "tighten" => {
            group_a.tighten = parse_cxx_stream_i32(&take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "dpad" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            group_a.dpad =
                parse_cxx_nonnegative_pattern_int(&value, "--dpad must be no less than 0").map_err(
                    |_| {
                        CliError::with_exact_stderr(
                            "--dpad must be no less than 0",
                            format!(
                                "--dpad must be no less than 0\n{}",
                                usage_with_direct_warning(options.wrapper.as_deref())
                            ),
                        )
                    },
                )? as usize;
            Ok(())
        }
        "mapq-extra" => set_no_value_flag(name, inline_value, || group_a.mapq_extra = true),
        "mapq-print-inputs" => {
            set_no_value_flag(name, inline_value, || group_a.mapq_print_inputs = true)
        }
        "scan-narrowed" | "snpphred" | "snpfrac" => {
            if matches!(name, "snpphred" | "snpfrac") {
                let _ = take_long_value_preserving_empty(name, inline_value, args, index)?;
            }
            Err(CliError::with_exact_stderr(
                format!("registered option --{name} falls through to usage"),
                format!(
                    "{}Error: Encountered internal HISAT2 exception (#1)\nCommand: {} \n",
                    usage_with_direct_warning(options.wrapper.as_deref()),
                    args.join(" ")
                ),
            ))
        }
        "seed" => {
            *random_seed = parse_cxx_nonnegative_pattern_int(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
                "--seed arg must be at least 0",
            )?;
            Ok(())
        }
        "nondeterministic" | "non-deterministic" => {
            set_no_value_flag(name, inline_value, || *non_deterministic = true)
        }
        "fail-streak" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            policy_fragments.push(format!("DPS={value}"));
            Ok(())
        }
        "seed-rounds" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            policy_fragments.push(format!("ROUNDS={value}"));
            Ok(())
        }
        "seedmms" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            policy_fragments.push(format!("SEED={value}"));
            Ok(())
        }
        "seedlen" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            parse_seed_len(&value)?;
            policy_fragments.push(format!("SEEDLEN={value}"));
            Ok(())
        }
        "seedival" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            policy_fragments.push(serialize_interval_policy(&value)?);
            Ok(())
        }
        "multiseed" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            policy_fragments.push(serialize_multiseed_policy(&value)?);
            Ok(())
        }
        "read-lengths" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            let message = "--read-lengths arg must be at least 0";
            for read_len in split_cxx_comma_list(&value) {
                read_lengths.push(
                    parse_cxx_nonnegative_pattern_int(&read_len, message).map_err(|_| {
                        CliError::with_exact_stderr(
                            message,
                            format!(
                                "{message}\n{}",
                                usage_with_direct_warning(options.wrapper.as_deref())
                            ),
                        )
                    })? as usize,
                );
            }
            read_lengths.sort_unstable();
            Ok(())
        }
        "skip" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            pattern_source.skip =
                parse_cxx_nonnegative_pattern_int(&value, "-s arg must be positive").map_err(
                    |_| {
                        CliError::with_exact_stderr(
                            "-s arg must be positive",
                            format!(
                                "-s arg must be positive\n{}",
                                usage_with_direct_warning(options.wrapper.as_deref())
                            ),
                        )
                    },
                )?;
            Ok(())
        }
        "trim5" => {
            pattern_source.trim5 = parse_cxx_nonnegative_pattern_int(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
                "-5/--trim5 arg must be at least 0",
            )?;
            Ok(())
        }
        "trim3" => {
            pattern_source.trim3 = parse_cxx_nonnegative_pattern_int(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
                "-3/--trim3 arg must be at least 0",
            )?;
            Ok(())
        }
        "solexa-quals" => set_no_value_flag(name, inline_value, || {
            pattern_source.solexa_qualities = true
        }),
        "integer-quals" | "int-quals" => set_no_value_flag(name, inline_value, || {
            pattern_source.integer_qualities = true
        }),
        "phred64" | "phred64-quals" | "solexa1.3-quals" => {
            set_no_value_flag(name, inline_value, || {
                pattern_source.phred64_qualities = true
            })
        }
        "phred33" | "phred33-quals" => set_no_value_flag(name, inline_value, || {
            pattern_source.solexa_qualities = false;
            pattern_source.phred64_qualities = false;
        }),
        "no-temp-splicesite" => {
            set_no_value_flag(name, inline_value, || options.use_temp_splice_site = false)
        }
        "no-templatelen-adjustment" => {
            set_no_value_flag(name, inline_value, || *template_len_adjustment = false)
        }
        "pen-cansplice" => {
            splice_settings.push(SplicePolicySetting::CanonicalSplicePenalty(
                parse_splice_penalty(
                    name,
                    &take_long_value_preserving_empty(name, inline_value, args, index)?,
                )?,
            ));
            Ok(())
        }
        "pen-noncansplice" => {
            splice_settings.push(SplicePolicySetting::NoncanonicalSplicePenalty(
                parse_splice_penalty(
                    name,
                    &take_long_value_preserving_empty(name, inline_value, args, index)?,
                )?,
            ));
            Ok(())
        }
        "pen-conflictsplice" => {
            splice_settings.push(SplicePolicySetting::ConflictingSplicePenalty(
                parse_splice_penalty(
                    name,
                    &take_long_value_preserving_empty(name, inline_value, args, index)?,
                )?,
            ));
            Ok(())
        }
        "pen-intronlen" | "pen-canintronlen" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            policy_fragments.push(serialize_function_policy("CANINTRONLEN", &value));
            Ok(())
        }
        "pen-noncanintronlen" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            policy_fragments.push(serialize_function_policy("NONCANINTRONLEN", &value));
            Ok(())
        }
        "min-intronlen" => {
            *min_intron_len = parse_intron_len(
                name,
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
            )?;
            Ok(())
        }
        "max-intronlen" => {
            *max_intron_len = parse_intron_len(
                name,
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
            )?;
            Ok(())
        }
        "known-splicesite-infile" => {
            options.known_splice_site_infile = Some(take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "novel-splicesite-infile" => {
            options.novel_splice_site_infile = Some(take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "novel-splicesite-outfile" => {
            options.novel_splice_site_outfile = Some(take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "summary-file" => {
            options.summary_file = Some(take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "new-summary" => set_no_value_flag(name, inline_value, || options.new_summary = true),
        "quiet" => set_no_value_flag(name, inline_value, || options.quiet = true),
        "max-altstried" => {
            graph.max_alts_tried = parse_max_alts_tried(&take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?)?;
            Ok(())
        }
        "haplotype" => set_no_value_flag(name, inline_value, || graph.use_haplotype = true),
        "enable-codis" => set_no_value_flag(name, inline_value, || graph.enable_codis = true),
        "ff" => set_no_value_flag(name, inline_value, || *pe_policy = PePolicy::FF),
        "fr" => set_no_value_flag(name, inline_value, || *pe_policy = PePolicy::FR),
        "rf" => set_no_value_flag(name, inline_value, || *pe_policy = PePolicy::RF),
        "minins" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            *min_fragment_len = parse_cxx_nonnegative_pattern_int(
                &value,
                "option minimum fragment length expects a non-negative integer",
            )
            .map_err(|_| {
                CliError::with_exact_stderr(
                    "-I arg must be positive",
                    format!(
                        "-I arg must be positive\n{}",
                        usage_with_direct_warning(options.wrapper.as_deref())
                    ),
                )
            })? as usize;
            Ok(())
        }
        "maxins" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            *max_fragment_len = parse_cxx_positive_pattern_int(
                &value,
                "option maximum fragment length expects a positive integer",
            )
            .map_err(|_| {
                CliError::with_exact_stderr(
                    "-X arg must be at least 1",
                    format!(
                        "-X arg must be at least 1\n{}",
                        usage_with_direct_warning(options.wrapper.as_deref())
                    ),
                )
            })? as usize;
            Ok(())
        }
        "reorder" => set_no_value_flag(name, inline_value, || options.reorder = true),
        "secondary" => set_no_value_flag(name, inline_value, || options.report_secondary = true),
        "no-score-priority" => {
            set_no_value_flag(name, inline_value, || options.sort_by_score = false)
        }
        "dovetail" | "no-dovetail" | "contain" | "no-contain" | "overlap" | "no-overlap" => {
            set_no_value_flag(name, inline_value, || {})?;
            Err(CliError::new(
                "paired geometry option reaches pinned internal exception",
            ))
        }
        "no-unal" => set_no_value_flag(name, inline_value, || *no_unal = true),
        "omit-sec-seq" | "sam-omit-sec-seq" => {
            set_no_value_flag(name, inline_value, || transcriptome.omit_sec_seq = true)
        }
        "sam-no-head" | "sam-nohead" | "sam-noHD" | "sam-no-hd" | "no-head" | "no-hd" | "no-HD" => {
            set_no_value_flag(name, inline_value, || *sam_no_head = true)
        }
        "sam-no-qname-trunc" => set_no_value_flag(name, inline_value, || *sam_trunc_qname = false),
        "wrapper" => {
            options.wrapper = Some(take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "mapq-v" => {
            options.mapq_version = parse_cxx_stream_i32(&take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "np" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            policy_fragments.push(format!("NP=C{value}"));
            Ok(())
        }
        "ma" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            policy_fragments.push(format!("MA={value}"));
            Ok(())
        }
        "mp" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            validate_one_or_two_scoring_tokens(name, &value)?;
            policy_fragments.push(serialize_quality_policy("MMP", &value));
            Ok(())
        }
        "sp" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            validate_one_or_two_scoring_tokens(name, &value)?;
            policy_fragments.push(serialize_quality_policy("SCP", &value));
            Ok(())
        }
        "no-softclip" => set_no_value_flag(name, inline_value, || {
            policy_fragments.push(format!("SCP=Q,{0},{0}", i32::MAX))
        }),
        "rdg" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            policy_fragments.push(format!("RDG={value}"));
            Ok(())
        }
        "rfg" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            policy_fragments.push(format!("RFG={value}"));
            Ok(())
        }
        "score-min" | "min-score" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            options.score_min = Some(value.clone());
            policy_fragments.push(serialize_function_policy("MIN", &value));
            Ok(())
        }
        "n-ceil" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            validate_n_ceil_token_count(&value)?;
            options.n_ceil = Some(value.clone());
            policy_fragments.push(serialize_n_ceil_policy(&value));
            Ok(())
        }
        "threads" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            options.threads = parse_positive_cxx_u32("threads", &value).map_err(|_| {
                CliError::with_exact_stderr(
                    "-p/--threads arg must be at least 1",
                    format!(
                        "-p/--threads arg must be at least 1\n{}",
                        usage_with_direct_warning(options.wrapper.as_deref())
                    ),
                )
            })?;
            Ok(())
        }
        "khits" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            options.khits = Some(parse_positive_cxx_u32("khits", &value).map_err(|_| {
                CliError::with_exact_stderr(
                    "-k arg must be at least 1",
                    format!(
                        "-k arg must be at least 1\n{}",
                        usage_with_direct_warning(options.wrapper.as_deref())
                    ),
                )
            })? as usize);
            Ok(())
        }
        "all" => set_no_value_flag(name, inline_value, || options.all_hits = true),
        "max-seeds" => {
            options.max_seeds = Some(parse_cxx_stream_usize_or_zero(
                &take_long_value_preserving_empty(name, inline_value, args, index)?,
            ));
            Ok(())
        }
        "upto" | "qupto" => {
            let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
            options.upto = Some(parse_positive_cxx_u32(name, &value).map_err(|_| {
                CliError::with_exact_stderr(
                    "-u/--qupto arg must be at least 1",
                    format!(
                        "-u/--qupto arg must be at least 1\n{}",
                        usage_with_direct_warning(options.wrapper.as_deref())
                    ),
                )
            })?);
            Ok(())
        }
        "index" => {
            options.index = Some(take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        "unpaired" => {
            options
                .unpaired
                .extend(split_read_list(&take_long_value_preserving_empty(
                    name,
                    inline_value,
                    args,
                    index,
                )?)?);
            Ok(())
        }
        "output" => {
            options.output = Some(take_long_value_preserving_empty(
                name,
                inline_value,
                args,
                index,
            )?);
            Ok(())
        }
        _ => Err(CliError::new(format!("unsupported option: --{name}"))),
    }
}

fn handle_short_option(
    token: &str,
    args: &[String],
    index: &mut usize,
    options: &mut AlignOptions,
    pattern_source: &mut PatternSourceCliOptions,
    min_fragment_len: &mut usize,
    max_fragment_len: &mut usize,
    policy_fragments: &mut Vec<String>,
    seed_presets: &mut Vec<(SeedPreset, SeedPresetMode)>,
    unknown_presets: &mut Vec<String>,
    seed_offset: &mut usize,
    short_diagnostics: &mut String,
) -> Result<(), CliError> {
    let flag = token
        .chars()
        .nth(1)
        .ok_or_else(|| CliError::new(format!("unsupported option: {token}")))?;
    match flag {
        'h' if token.len() == 2 => {
            options.show_help = true;
            Ok(())
        }
        'f' => {
            set_pattern_source_format(options, pattern_source, PatternSourceFormat::Fasta);
            Ok(())
        }
        'F' => {
            let value = take_short_value(token, args, index)?;
            let (length, frequency) = value
                .split_once(',')
                .ok_or_else(|| CliError::new(format!("could not parse -F argument '{value}'")))?;
            pattern_source.fasta_cont_len = parse_positive_cxx_u32("fasta-cont-len", length)?;
            pattern_source.fasta_cont_freq = parse_positive_cxx_u32("fasta-cont-freq", frequency)?;
            set_pattern_source_format(
                options,
                pattern_source,
                PatternSourceFormat::FastaContinuous,
            );
            Ok(())
        }
        'q' => {
            set_pattern_source_format(options, pattern_source, PatternSourceFormat::Fastq);
            Ok(())
        }
        'r' => {
            set_pattern_source_format(options, pattern_source, PatternSourceFormat::Raw);
            Ok(())
        }
        'c' => {
            set_pattern_source_format(options, pattern_source, PatternSourceFormat::CommandLine);
            Ok(())
        }
        'C' => Err(CliError::with_exact_stderr(
            "-C specified but HISAT2 does not support colorspace input",
            "Error: -C specified but Bowtie 2 does not support colorspace input.\n",
        )),
        'b' | 'z' => Err(CliError::with_exact_stderr(
            format!("legacy option -{flag} falls through to usage"),
            usage_with_direct_warning(options.wrapper.as_deref()),
        )),
        'v' | 'w' | 'g' => {
            let _ = take_short_value_preserving_empty(token, args, index)?;
            Err(CliError::with_exact_stderr(
                format!("legacy option -{flag} falls through to usage"),
                usage_with_direct_warning(options.wrapper.as_deref()),
            ))
        }
        't' => {
            options.timing = true;
            Ok(())
        }
        'p' => {
            options.threads = parse_cxx_positive_pattern_int(
                &take_short_value_preserving_empty(token, args, index)?,
                "-p/--threads arg must be at least 1",
            )
            .map_err(|error| short_parse_int_error(error, options.wrapper.as_deref()))?;
            Ok(())
        }
        'a' => {
            options.all_hits = true;
            Ok(())
        }
        'k' => {
            options.khits = Some(
                parse_cxx_positive_pattern_int(
                    &take_short_value_preserving_empty(token, args, index)?,
                    "-k arg must be at least 1",
                )
                .map_err(|error| short_parse_int_error(error, options.wrapper.as_deref()))?
                    as usize,
            );
            Ok(())
        }
        'M' => {
            let _ = parse_cxx_stream_usize_or_zero(&take_short_value_preserving_empty(
                token, args, index,
            )?);
            short_diagnostics
                .push_str("Warning: -M is deprecated.  Use -D and -R to adjust effort instead.\n");
            Ok(())
        }
        'u' => {
            let value = take_short_value_preserving_empty(token, args, index)?;
            options.upto = Some(parse_positive_cxx_u32("upto", &value).map_err(|_| {
                CliError::with_exact_stderr(
                    "-u/--qupto arg must be at least 1",
                    format!(
                        "-u/--qupto arg must be at least 1\n{}",
                        usage_with_direct_warning(options.wrapper.as_deref())
                    ),
                )
            })?);
            Ok(())
        }
        's' => {
            pattern_source.skip = parse_cxx_nonnegative_pattern_int(
                &take_short_value_preserving_empty(token, args, index)?,
                "-s arg must be positive",
            )
            .map_err(|error| short_parse_int_error(error, options.wrapper.as_deref()))?;
            Ok(())
        }
        '5' => {
            pattern_source.trim5 = parse_cxx_nonnegative_pattern_int(
                &take_short_value_preserving_empty(token, args, index)?,
                "-5/--trim5 arg must be at least 0",
            )
            .map_err(|error| short_parse_int_error(error, options.wrapper.as_deref()))?;
            Ok(())
        }
        '3' => {
            pattern_source.trim3 = parse_cxx_nonnegative_pattern_int(
                &take_short_value_preserving_empty(token, args, index)?,
                "-3/--trim3 arg must be at least 0",
            )
            .map_err(|error| short_parse_int_error(error, options.wrapper.as_deref()))?;
            Ok(())
        }
        'I' => {
            *min_fragment_len = parse_cxx_nonnegative_pattern_int(
                &take_short_value_preserving_empty(token, args, index)?,
                "-I arg must be positive",
            )
            .map_err(|error| short_parse_int_error(error, options.wrapper.as_deref()))?
                as usize;
            Ok(())
        }
        'X' => {
            *max_fragment_len = parse_cxx_positive_pattern_int(
                &take_short_value_preserving_empty(token, args, index)?,
                "-X arg must be at least 1",
            )
            .map_err(|error| short_parse_int_error(error, options.wrapper.as_deref()))?
                as usize;
            Ok(())
        }
        'O' => {
            *seed_offset = parse_cxx_stream_usize_or_zero(&take_short_value_preserving_empty(
                token, args, index,
            )?);
            Ok(())
        }
        'P' => {
            push_named_seed_preset(
                &take_short_value_preserving_empty(token, args, index)?,
                seed_presets,
                unknown_presets,
            )?;
            Ok(())
        }
        'D' => {
            let value = take_short_value_preserving_empty(token, args, index)?;
            policy_fragments.push(format!("DPS={value}"));
            Ok(())
        }
        'R' => {
            let value = take_short_value_preserving_empty(token, args, index)?;
            policy_fragments.push(format!("ROUNDS={value}"));
            Ok(())
        }
        'N' => {
            let value = take_short_value_preserving_empty(token, args, index)?;
            policy_fragments.push(format!("SEED={value}"));
            Ok(())
        }
        'L' => {
            let value = take_short_value_preserving_empty(token, args, index)?;
            parse_seed_len(&value)?;
            policy_fragments.push(format!("SEEDLEN={value}"));
            Ok(())
        }
        'i' => {
            let value = take_short_value_preserving_empty(token, args, index)?;
            policy_fragments.push(serialize_interval_policy(&value)?);
            Ok(())
        }
        'x' => {
            options.index = Some(take_short_value_preserving_empty(token, args, index)?);
            Ok(())
        }
        '1' => {
            options
                .mate1
                .extend(split_read_list(&take_short_value_preserving_empty(
                    token, args, index,
                )?)?);
            Ok(())
        }
        '2' => {
            options
                .mate2
                .extend(split_read_list(&take_short_value_preserving_empty(
                    token, args, index,
                )?)?);
            Ok(())
        }
        'U' => {
            options
                .unpaired
                .extend(split_read_list(&take_short_value_preserving_empty(
                    token, args, index,
                )?)?);
            Ok(())
        }
        'Q' => {
            let value = take_short_value_preserving_empty(token, args, index)?;
            options.qualities.extend(split_cxx_comma_list(&value));
            pattern_source.integer_qualities = true;
            Ok(())
        }
        'S' => {
            options.output = Some(take_short_value_preserving_empty(token, args, index)?);
            Ok(())
        }
        _ => Err(CliError::invalid_short_option(token, flag)),
    }
}

fn handle_short_options(
    token: &str,
    args: &[String],
    index: &mut usize,
    options: &mut AlignOptions,
    pattern_source: &mut PatternSourceCliOptions,
    min_fragment_len: &mut usize,
    max_fragment_len: &mut usize,
    policy_fragments: &mut Vec<String>,
    seed_presets: &mut Vec<(SeedPreset, SeedPresetMode)>,
    unknown_presets: &mut Vec<String>,
    seed_offset: &mut usize,
    short_diagnostics: &mut String,
    reporting_option_order: &mut ReportingOptionOrder,
) -> Result<(), CliError> {
    const TAKES_VALUE: &str = "FuvsP35wpkM12IXQNiLUxSgODR";
    let cluster = token.strip_prefix('-').unwrap_or(token);
    for (offset, flag) in cluster.char_indices() {
        let end = offset + flag.len_utf8();
        let short_token = if TAKES_VALUE.contains(flag) {
            format!("-{flag}{}", &cluster[end..])
        } else {
            format!("-{flag}")
        };
        handle_short_option(
            &short_token,
            args,
            index,
            options,
            pattern_source,
            min_fragment_len,
            max_fragment_len,
            policy_fragments,
            seed_presets,
            unknown_presets,
            seed_offset,
            short_diagnostics,
        )?;
        match flag {
            'a' => reporting_option_order.record(ReportingOverride::All),
            'k' => reporting_option_order.record(ReportingOverride::KHits),
            _ => {}
        }
        if options.show_help || TAKES_VALUE.contains(flag) {
            break;
        }
    }
    Ok(())
}

fn short_parse_int_error(error: CliError, wrapper: Option<&str>) -> CliError {
    let message = error.message().to_string();
    CliError::with_exact_stderr(
        message.clone(),
        format!("{message}\n{}", usage_with_direct_warning(wrapper)),
    )
}

fn set_no_value_flag(
    name: &str,
    inline_value: Option<&str>,
    set_flag: impl FnOnce(),
) -> Result<(), CliError> {
    if inline_value.is_some() {
        return Err(CliError::no_argument_value(name));
    }
    set_flag();
    Ok(())
}

fn set_pattern_source_format(
    options: &mut AlignOptions,
    pattern_source: &mut PatternSourceCliOptions,
    format: PatternSourceFormat,
) {
    pattern_source.format = format;
    match format {
        PatternSourceFormat::Fasta | PatternSourceFormat::FastaContinuous => {
            options.read_format = ReadFormat::Fasta
        }
        PatternSourceFormat::Fastq => options.read_format = ReadFormat::Fastq,
        PatternSourceFormat::Qseq => options.read_format = ReadFormat::Qseq,
        PatternSourceFormat::TabMate5
        | PatternSourceFormat::TabMate6
        | PatternSourceFormat::Raw
        | PatternSourceFormat::CommandLine => {}
    }
}

fn take_long_value(
    name: &str,
    inline_value: Option<&str>,
    args: &[String],
    index: &mut usize,
) -> Result<String, CliError> {
    let value = take_long_value_preserving_empty(name, inline_value, args, index)?;
    reject_empty_value(format!("--{name}"), value)
}

fn take_long_value_preserving_empty(
    name: &str,
    inline_value: Option<&str>,
    args: &[String],
    index: &mut usize,
) -> Result<String, CliError> {
    let value = if let Some(value) = inline_value {
        value.to_string()
    } else {
        *index += 1;
        args.get(*index)
            .cloned()
            .ok_or_else(|| CliError::missing_long_argument(name))?
    };
    Ok(value)
}

fn take_short_value(token: &str, args: &[String], index: &mut usize) -> Result<String, CliError> {
    let value = take_short_value_preserving_empty(token, args, index)?;
    reject_empty_value(token.to_string(), value)
}

fn take_short_value_preserving_empty(
    token: &str,
    args: &[String],
    index: &mut usize,
) -> Result<String, CliError> {
    let value = if token.len() > 2 {
        token[2..].to_string()
    } else {
        *index += 1;
        args.get(*index)
            .cloned()
            .ok_or_else(|| CliError::missing_short_argument(token))?
    };
    Ok(value)
}

fn reject_empty_value(option: String, value: String) -> Result<String, CliError> {
    if value.is_empty() {
        Err(CliError::new(format!(
            "option {option} requires a non-empty argument"
        )))
    } else {
        Ok(value)
    }
}

fn split_read_list(value: &str) -> Result<Vec<String>, CliError> {
    Ok(split_cxx_comma_list(value))
}

fn split_cxx_comma_list(value: &str) -> Vec<String> {
    let bytes = value.as_bytes();
    let mut values = Vec::new();
    let mut last = 0usize;
    loop {
        let Some(offset) = bytes[last..].iter().position(|byte| *byte == b',') else {
            values.push(value[last..].to_string());
            break;
        };
        let delimiter = last + offset;
        values.push(value[last..delimiter].to_string());
        let mut next = delimiter;
        while bytes.get(next) == Some(&b',') {
            next += 1;
        }
        if next == bytes.len() {
            break;
        }
        last = next;
    }
    values
}

fn validate_one_or_two_scoring_tokens(name: &str, value: &str) -> Result<(), CliError> {
    let token_count = split_cxx_comma_list(value).len();
    if token_count > 2 {
        return Err(CliError::new(format!(
            "expected 1 or 2 comma-separated arguments to --{name} option, got {token_count}"
        )));
    }
    Ok(())
}

fn validate_n_ceil_token_count(value: &str) -> Result<(), CliError> {
    let token_count = split_cxx_comma_list(value).len();
    if token_count > 3 {
        return Err(CliError::with_exact_stderr(
            format!(
                "invalid HISAT2 n-ceil specification '{value}': expected 3 or fewer comma-separated arguments, got {token_count}"
            ),
            format!(
                "Error: expected 3 or fewer comma-separated arguments to --n-ceil option, got {token_count}\n"
            ),
        ));
    }
    Ok(())
}

fn serialize_quality_policy(tag: &str, value: &str) -> String {
    let tokens = split_cxx_comma_list(value);
    let mut policy = format!("{tag}=Q,{}", tokens[0]);
    if let Some(minimum) = tokens.get(1) {
        policy.push(',');
        policy.push_str(minimum);
    }
    policy
}

fn serialize_n_ceil_policy(value: &str) -> String {
    let tokens = split_cxx_comma_list(value);
    if tokens.len() == 1 {
        format!("NCEIL=C,{}", tokens[0])
    } else {
        format!("NCEIL={}", tokens.join(","))
    }
}

fn serialize_function_policy(tag: &str, value: &str) -> String {
    let tokens = split_cxx_comma_list(value);
    format!("{tag}={}", tokens[..tokens.len().min(3)].join(","))
}

fn serialize_interval_policy(value: &str) -> Result<String, CliError> {
    let tokens = split_cxx_comma_list(value);
    if tokens.is_empty() || tokens.len() > 3 {
        return Err(CliError::new(format!(
            "expected 3 or fewer comma-separated arguments to -i option, got {}",
            tokens.len()
        )));
    }
    Ok(format!("IVAL={}", tokens.join(",")))
}

fn serialize_multiseed_policy(value: &str) -> Result<String, CliError> {
    let tokens = split_cxx_comma_list(value);
    if tokens.is_empty() || tokens.len() > 5 {
        return Err(CliError::new(format!(
            "expected 5 or fewer comma-separated arguments to --multiseed option, got {}",
            tokens.len()
        )));
    }

    let mut policy = format!("SEED={}", tokens[0]);
    if let Some(seed_len) = tokens.get(1) {
        policy.push(',');
        policy.push_str(seed_len);
    }
    if let Some(function_type) = tokens.get(2) {
        policy.push_str(";IVAL=");
        policy.push_str(function_type);
    }
    if let Some(constant) = tokens.get(3) {
        policy.push(',');
        policy.push_str(constant);
    }
    if let Some(coefficient) = tokens.get(4) {
        policy.push(',');
        policy.push_str(coefficient);
    }
    Ok(policy)
}

fn parse_positive_u32(name: &str, value: &str) -> Result<u32, CliError> {
    let parsed = value
        .parse::<u32>()
        .map_err(|_| CliError::new(format!("option {name} expects a positive integer")))?;
    if parsed == 0 {
        return Err(CliError::new(format!(
            "option {name} expects a positive integer"
        )));
    }
    Ok(parsed)
}

fn parse_positive_cxx_u32(name: &str, value: &str) -> Result<u32, CliError> {
    let bytes = value.as_bytes();
    let mut index = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    let negative = match bytes.get(index) {
        Some(b'+') => {
            index += 1;
            false
        }
        Some(b'-') => {
            index += 1;
            true
        }
        _ => false,
    };
    let mut parsed = 0u64;
    let mut saw_digit = false;
    let mut overflow = false;
    while let Some(byte) = bytes.get(index).filter(|byte| byte.is_ascii_digit()) {
        saw_digit = true;
        parsed = parsed
            .checked_mul(10)
            .and_then(|value| value.checked_add(u64::from(*byte - b'0')))
            .unwrap_or_else(|| {
                overflow = true;
                u64::MAX
            });
        index += 1;
    }
    if negative || overflow || !saw_digit || parsed == 0 || parsed > i32::MAX as u64 {
        return Err(CliError::new(format!(
            "option {name} expects a positive integer"
        )));
    }
    Ok(parsed as u32)
}

fn parse_positive_cxx_int(name: &str, value: &str) -> Result<usize, CliError> {
    let parsed = value
        .parse::<i32>()
        .map_err(|_| CliError::new(format!("option {name} expects a positive integer")))?;
    if parsed <= 0 {
        return Err(CliError::new(format!(
            "option {name} expects a positive integer"
        )));
    }
    Ok(parsed as usize)
}

fn parse_nonnegative_cxx_int(name: &str, value: &str) -> Result<usize, CliError> {
    let parsed = value
        .parse::<i32>()
        .map_err(|_| CliError::new(format!("option {name} expects a non-negative integer")))?;
    if parsed < 0 {
        return Err(CliError::new(format!(
            "option {name} expects a non-negative integer"
        )));
    }
    Ok(parsed as usize)
}

fn parse_nonnegative_usize(name: &str, value: &str) -> Result<usize, CliError> {
    value
        .parse::<usize>()
        .map_err(|_| CliError::new(format!("option {name} expects a non-negative integer")))
}

fn parse_cxx_stream_usize(name: &str, value: &str) -> Result<usize, CliError> {
    let bytes = value.as_bytes();
    let mut index = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    let negative = match bytes.get(index) {
        Some(b'+') => {
            index += 1;
            false
        }
        Some(b'-') => {
            index += 1;
            true
        }
        _ => false,
    };
    let digits_start = index;
    let mut magnitude = 0u128;
    let mut overflow = false;
    while let Some(digit) = bytes.get(index).and_then(|byte| byte.checked_sub(b'0')) {
        if digit > 9 {
            break;
        }
        magnitude = magnitude
            .checked_mul(10)
            .and_then(|value| value.checked_add(u128::from(digit)))
            .unwrap_or_else(|| {
                overflow = true;
                u128::MAX
            });
        index += 1;
    }
    if index == digits_start {
        return Err(CliError::new(format!(
            "option {name} expects an unsigned integer"
        )));
    }
    if overflow || magnitude > usize::MAX as u128 {
        return Ok(usize::MAX);
    }
    let magnitude = magnitude as usize;
    Ok(if negative {
        0usize.wrapping_sub(magnitude)
    } else {
        magnitude
    })
}

fn parse_cxx_stream_f32(name: &str, value: &str) -> Result<f32, CliError> {
    let bytes = value.as_bytes();
    let mut index = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    let start = index;
    if matches!(bytes.get(index), Some(b'+') | Some(b'-')) {
        index += 1;
    }
    let mut digits = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_digit) {
        digits += 1;
        index += 1;
    }
    if bytes.get(index) == Some(&b'.') {
        index += 1;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            digits += 1;
            index += 1;
        }
    }
    if digits == 0 {
        return Err(CliError::new(format!("option {name} expects a float")));
    }
    if matches!(bytes.get(index), Some(b'e') | Some(b'E')) {
        let exponent_start = index;
        index += 1;
        if matches!(bytes.get(index), Some(b'+') | Some(b'-')) {
            index += 1;
        }
        let exponent_digits = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        if index == exponent_digits {
            index = exponent_start;
        }
    }
    value[start..index]
        .parse::<f32>()
        .map_err(|_| CliError::new(format!("option {name} expects a float")))
}

fn parse_seed_len(value: &str) -> Result<(), CliError> {
    if value.trim_ascii().is_empty() {
        return Err(CliError::new("option -L/--seedlen expects a seed length"));
    }
    // The CLI checks a size_t parsed from the option before the policy
    // parser reads it again as a signed seed length.
    let parsed = parse_cxx_stream_usize_or_zero(value) as i64;
    if parsed < 0 {
        return Err(CliError::new(format!(
            "-L argument must be >= 0; was {value}"
        )));
    }
    if parsed > 32 {
        return Err(CliError::new(format!(
            "-L argument must be <= 32; was{value}"
        )));
    }
    Ok(())
}

fn push_named_seed_preset(
    name: &str,
    seed_presets: &mut Vec<(SeedPreset, SeedPresetMode)>,
    unknown_presets: &mut Vec<String>,
) -> Result<(), CliError> {
    match name {
        "very-fast" => seed_presets.push((SeedPreset::VeryFast, SeedPresetMode::Fixed(false))),
        "fast" => seed_presets.push((SeedPreset::Fast, SeedPresetMode::Fixed(false))),
        "sensitive" => seed_presets.push((SeedPreset::Sensitive, SeedPresetMode::Fixed(false))),
        "very-sensitive" => {
            seed_presets.push((SeedPreset::VerySensitive, SeedPresetMode::Fixed(false)))
        }
        "very-fast-local" => seed_presets.push((SeedPreset::VeryFast, SeedPresetMode::Fixed(true))),
        "fast-local" => seed_presets.push((SeedPreset::Fast, SeedPresetMode::Fixed(true))),
        "sensitive-local" => {
            seed_presets.push((SeedPreset::Sensitive, SeedPresetMode::Fixed(true)))
        }
        "very-sensitive-local" => {
            seed_presets.push((SeedPreset::VerySensitive, SeedPresetMode::Fixed(true)))
        }
        _ => unknown_presets.push(name.to_string()),
    }
    Ok(())
}

fn parse_cxx_nonnegative_pattern_int(value: &str, error_message: &str) -> Result<u32, CliError> {
    let bytes = value.as_bytes();
    let mut index = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    let negative = match bytes.get(index) {
        Some(b'+') => {
            index += 1;
            false
        }
        Some(b'-') => {
            index += 1;
            true
        }
        _ => false,
    };
    let mut parsed = 0u32;
    let mut saw_digit = false;
    let mut overflow = false;
    while let Some(byte) = bytes.get(index).filter(|byte| byte.is_ascii_digit()) {
        saw_digit = true;
        parsed = match parsed
            .checked_mul(10)
            .and_then(|value| value.checked_add(u32::from(*byte - b'0')))
        {
            Some(value) => value,
            None => {
                overflow = true;
                parsed
            }
        };
        index += 1;
    }

    // C++ parseInt uses strtol, ignores trailing text, and accepts zero when
    // strtol consumes no digits because it only checks endPtr for nullness.
    if !saw_digit {
        return Ok(0);
    }
    if negative && parsed != 0 || overflow || parsed > i32::MAX as u32 {
        return Err(CliError::new(error_message));
    }
    Ok(parsed)
}

fn parse_cxx_positive_pattern_int(value: &str, error_message: &str) -> Result<u32, CliError> {
    let parsed = parse_cxx_nonnegative_pattern_int(value, error_message)?;
    if parsed == 0 {
        return Err(CliError::new(error_message));
    }
    Ok(parsed)
}

fn parse_descent_simple_func(
    value: &str,
    default_constant: f64,
    default_coefficient: f64,
    default_minimum: f64,
) -> Result<SimpleFunc, CliError> {
    let tokens = cxx_getline_tokens(value, ',');
    let function_type = tokens
        .first()
        .copied()
        .unwrap_or("")
        .parse::<SimpleFuncType>()
        .map_err(|error| CliError::bad_function_type(error.to_string(), error.value()))?;
    Ok(SimpleFunc::new(
        function_type,
        tokens
            .get(3)
            .map_or(default_minimum, |token| parse_cxx_stream_f64(token)),
        tokens
            .get(4)
            .map_or(f64::MAX, |token| parse_cxx_stream_f64(token)),
        tokens
            .get(1)
            .map_or(default_constant, |token| parse_cxx_stream_f64(token)),
        tokens
            .get(2)
            .map_or(default_coefficient, |token| parse_cxx_stream_f64(token)),
    ))
}

fn parse_cxx_i32(name: &str, value: &str) -> Result<i32, CliError> {
    let bytes = value.as_bytes();
    let mut index = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    let negative = match bytes.get(index) {
        Some(b'+') => {
            index += 1;
            false
        }
        Some(b'-') => {
            index += 1;
            true
        }
        _ => false,
    };
    let digits_start = index;
    while bytes.get(index).is_some_and(u8::is_ascii_digit) {
        index += 1;
    }
    if index == digits_start {
        return Err(CliError::new(format!(
            "option {name} expects a 32-bit integer"
        )));
    }
    let magnitude = value[digits_start..index]
        .parse::<u64>()
        .map_err(|_| CliError::new(format!("option {name} expects a 32-bit integer")))?;
    let parsed = if negative {
        let limit = i32::MAX as u64 + 1;
        if magnitude > limit {
            return Err(CliError::new(format!(
                "option {name} expects a 32-bit integer"
            )));
        }
        if magnitude == limit {
            i32::MIN
        } else {
            -(magnitude as i32)
        }
    } else {
        i32::try_from(magnitude)
            .map_err(|_| CliError::new(format!("option {name} expects a 32-bit integer")))?
    };
    Ok(parsed)
}

fn parse_splice_penalty(name: &str, value: &str) -> Result<i32, CliError> {
    parse_cxx_nonnegative_pattern_int(value, &format!("--{name} arg must be at least 0"))
        .map(|value| value as i32)
}

fn parse_cxx_stream_f64(value: &str) -> f64 {
    let bytes = value.as_bytes();
    let mut index = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    let start = index;
    if matches!(bytes.get(index), Some(b'+') | Some(b'-')) {
        index += 1;
    }

    let mut digits = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_digit) {
        digits += 1;
        index += 1;
    }
    if bytes.get(index) == Some(&b'.') {
        index += 1;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            digits += 1;
            index += 1;
        }
    }
    if digits == 0 {
        return 0.0;
    }

    if matches!(bytes.get(index), Some(b'e') | Some(b'E')) {
        index += 1;
        if matches!(bytes.get(index), Some(b'+') | Some(b'-')) {
            index += 1;
        }
        let exponent_start = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        if index == exponent_start {
            return 0.0;
        }
    }

    match value[start..index].parse::<f64>() {
        Ok(parsed) if parsed == f64::INFINITY => f64::MAX,
        Ok(parsed) if parsed == f64::NEG_INFINITY => -f64::MAX,
        Ok(parsed) => parsed,
        Err(_) => 0.0,
    }
}

fn n_ceil_to_cli_value(n_ceil: Hisat2NCeil) -> String {
    let function = n_ceil.function();
    let function_type = match function.function_type() {
        SimpleFuncType::Constant => "C",
        SimpleFuncType::Linear => "L",
        SimpleFuncType::Sqrt => "S",
        SimpleFuncType::Log => "G",
    };
    format!(
        "{function_type},{},{}",
        function.constant(),
        function.coefficient()
    )
}

fn parse_cxx_stream_i32(value: &str) -> i32 {
    let bytes = value.as_bytes();
    let mut index = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    let negative = match bytes.get(index) {
        Some(b'+') => {
            index += 1;
            false
        }
        Some(b'-') => {
            index += 1;
            true
        }
        _ => false,
    };
    let digits_start = index;
    let mut magnitude = 0u64;
    let mut overflow = false;
    while let Some(digit) = bytes.get(index).and_then(|byte| byte.checked_sub(b'0')) {
        if digit > 9 {
            break;
        }
        magnitude = magnitude
            .checked_mul(10)
            .and_then(|value| value.checked_add(u64::from(digit)))
            .unwrap_or_else(|| {
                overflow = true;
                u64::MAX
            });
        index += 1;
    }
    if index == digits_start {
        return 0;
    }
    if negative {
        let limit = i32::MAX as u64 + 1;
        if overflow || magnitude >= limit {
            i32::MIN
        } else {
            -(magnitude as i32)
        }
    } else if overflow || magnitude > i32::MAX as u64 {
        i32::MAX
    } else {
        magnitude as i32
    }
}

fn parse_max_alts_tried(value: &str) -> Result<usize, CliError> {
    let error_message = "--max-altstried arg must be at least 8";
    let parsed = parse_cxx_nonnegative_pattern_int(value, error_message)?;
    if parsed < 8 {
        return Err(CliError::new(error_message));
    }
    Ok(parsed as usize)
}

fn parse_intron_len(name: &str, value: &str) -> Result<usize, CliError> {
    let error_message = format!("--{name} arg must be at least 20");
    let bytes = value.as_bytes();
    let mut index = 0usize;
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    let negative = match bytes.get(index) {
        Some(b'+') => {
            index += 1;
            false
        }
        Some(b'-') => {
            index += 1;
            true
        }
        _ => false,
    };
    let mut saw_digit = false;
    let mut parsed = 0u64;
    let mut overflow = false;
    while let Some(byte) = bytes.get(index).copied() {
        if !byte.is_ascii_digit() {
            break;
        }
        saw_digit = true;
        parsed = parsed
            .checked_mul(10)
            .and_then(|value| value.checked_add(u64::from(byte - b'0')))
            .unwrap_or_else(|| {
                overflow = true;
                u64::MAX
            });
        index += 1;
    }
    // C++ parseInt uses strtol and does not check whether the full token was consumed.
    if negative || overflow || !saw_digit || parsed < 20 || parsed > i32::MAX as u64 {
        return Err(CliError::new(error_message));
    }
    Ok(parsed as usize)
}

fn render_unknown_preset_diagnostics(unknown_presets: &[String]) -> String {
    let mut diagnostics = String::new();
    for preset in unknown_presets {
        diagnostics.push_str("Unknown preset: ");
        diagnostics.push_str(preset);
        diagnostics.push('\n');
    }
    diagnostics
}

fn validate_cpp_mate_count(options: &AlignOptions) -> Result<(), CliError> {
    if options.mate1.len() == options.mate2.len() {
        return Ok(());
    }
    let mate1 = options.mate1.len();
    let mate2 = options.mate2.len();
    Err(CliError::with_exact_stderr(
        format!("paired read lists have different lengths: -1 has {mate1}, -2 has {mate2}"),
        format!(
            "Error: {mate1} mate files/sequences were specified with -1, but {mate2}\n\
mate files/sequences were specified with -2.  The same number of mate files/\n\
sequences must be specified with -1 and -2.\n"
        ),
    ))
}

fn validate_cpp_quality_files(
    options: &AlignOptions,
    pattern_source: &PatternSourceCliOptions,
) -> Result<(), CliError> {
    let format_is_fasta = pattern_source.format == PatternSourceFormat::Fasta;
    for (qualities, option) in [
        (&options.qualities, "-Q"),
        (&options.qualities1, "--Q1"),
        (&options.qualities2, "--Q2"),
    ] {
        if !qualities.is_empty() && !format_is_fasta {
            return Err(CliError::with_exact_stderr(
                format!("quality files specified with {option} require -f"),
                format!(
                    "Error: one or more quality files were specified with {option} but -f was not\n\
enabled.  {option} works only in combination with -f and -C.\n"
                ),
            ));
        }
    }
    for (mates, qualities, mate_option, quality_option) in [
        (&options.mate1, &options.qualities1, "-1", "--Q1"),
        (&options.mate2, &options.qualities2, "-2", "--Q2"),
    ] {
        if !qualities.is_empty() && mates.len() != qualities.len() {
            return Err(CliError::with_exact_stderr(
                format!("{mate_option} and {quality_option} lists have different lengths"),
                format!(
                    "Error: {} mate files/sequences were specified with {mate_option}, but {}\n\
quality files were specified with {quality_option}.  The same number of mate and quality\n\
files must sequences must be specified with {mate_option} and {quality_option}.\n",
                    mates.len(),
                    qualities.len()
                ),
            ));
        }
    }
    Ok(())
}

fn duplicate_mate_warnings(
    options: &AlignOptions,
    pattern_source: &PatternSourceCliOptions,
) -> Vec<String> {
    if options.quiet || pattern_source.format == PatternSourceFormat::CommandLine {
        return Vec::new();
    }
    let mut warnings = Vec::new();
    for mate1 in &options.mate1 {
        for mate2 in &options.mate2 {
            if mate1 == mate2 {
                warnings.push(format!(
                    "Warning: Same mate file \"{mate1}\" appears as argument to both -1 and -2"
                ));
            }
        }
    }
    warnings
}

fn render_duplicate_mate_diagnostics(
    options: &AlignOptions,
    pattern_source: &PatternSourceCliOptions,
) -> String {
    let mut diagnostics = String::new();
    for warning in duplicate_mate_warnings(options, pattern_source) {
        diagnostics.push_str(&warning);
        diagnostics.push('\n');
    }
    diagnostics
}

fn apply_process_positional_fallbacks(
    options: &mut AlignOptions,
    has_mates12: bool,
    positionals: Vec<String>,
) -> Result<Option<String>, CliError> {
    let mut positional = positionals.into_iter();
    if options.index.as_deref().unwrap_or_default().is_empty() {
        let Some(index) = positional.next() else {
            return Err(CliError::with_exact_stderr(
                "missing required index argument",
                format!(
                    "No index, query, or output file specified!\n{}",
                    usage_with_direct_warning(options.wrapper.as_deref())
                ),
            ));
        };
        options.index = Some(index);
    }

    if options.min_intron_len > options.max_intron_len {
        return Err(CliError::with_exact_stderr(
            format!(
                "--min-intronlen({}) should not be greater than --max-intronlen({})",
                options.min_intron_len, options.max_intron_len
            ),
            format!(
                "--min-intronlen({}) should not be greater than --max-intronlen({})\n{}",
                options.min_intron_len,
                options.max_intron_len,
                usage_with_direct_warning(options.wrapper.as_deref())
            ),
        ));
    }

    let mut got_reads = !options.unpaired.is_empty() || !options.mate1.is_empty() || has_mates12;
    if !got_reads {
        let Some(reads) = positional.next() else {
            return Err(CliError::with_exact_stderr(
                "missing read input argument",
                format!(
                    "{}***\nError: Must specify at least one read input with -U/-1/-2\n",
                    usage_with_direct_warning(options.wrapper.as_deref())
                ),
            ));
        };
        options.unpaired.extend(split_read_list(&reads)?);
        got_reads = !options.unpaired.is_empty();
        if !got_reads {
            return Err(CliError::with_exact_stderr(
                "tokenized query file list was empty",
                format!(
                    "Tokenized query file list was empty!\n{}",
                    usage_with_direct_warning(options.wrapper.as_deref())
                ),
            ));
        }
    }

    let positional_output_warning = if options.output.as_deref().unwrap_or_default().is_empty() {
        positional.next().map(|output| {
                let warning = format!(
                    "Warning: Output file '{output}' was specified without -S.  This will not work in future HISAT 2 versions.  Please use -S instead.\n"
                );
                options.output = Some(output);
                warning
            })
    } else {
        None
    };

    let extras = positional.collect::<Vec<_>>();
    if !extras.is_empty() {
        let quoted = extras
            .iter()
            .map(|value| format!("\"{value}\""))
            .collect::<Vec<_>>()
            .join(", ");
        let mut stderr = positional_output_warning.clone().unwrap_or_default();
        stderr.push_str(&format!("Extra parameter(s) specified: {quoted}\n"));
        if !options.mate1.is_empty() {
            stderr.push_str(
                "Note that if <mates> files are specified using -1/-2, a <singles> file cannot\n",
            );
            stderr.push_str(
                "also be specified.  Please run HISAT2 separately for mates and singles.\n",
            );
        }
        return Err(CliError::with_exact_stderr(
            format!("unexpected positional argument: {}", extras[0]),
            stderr,
        ));
    }

    Ok(positional_output_warning)
}

fn apply_positional_fallbacks(
    options: &mut AlignOptions,
    has_mates12: bool,
    mut positionals: Vec<String>,
) -> Result<Option<String>, CliError> {
    if options.index.is_none() && !positionals.is_empty() {
        options.index = Some(positionals.remove(0));
    }

    if options.input_kind_with_mates12(has_mates12) == InputKind::None && !positionals.is_empty() {
        options
            .unpaired
            .extend(split_read_list(&positionals.remove(0))?);
    }

    let positional_output_warning = if options.output.is_none() && !positionals.is_empty() {
        let output = positionals.remove(0);
        let warning = format!(
            "Warning: Output file '{output}' was specified without -S.  This will not work in future HISAT 2 versions.  Please use -S instead.\n"
        );
        options.output = Some(output);
        Some(warning)
    } else {
        None
    };

    if !positionals.is_empty() {
        let message = format!("unexpected positional argument: {}", positionals[0]);
        let quoted = positionals
            .iter()
            .map(|value| format!("\"{value}\""))
            .collect::<Vec<_>>()
            .join(", ");
        let mut stderr = positional_output_warning.clone().unwrap_or_default();
        stderr.push_str(&format!("Extra parameter(s) specified: {quoted}\n"));
        if !options.mate1.is_empty() {
            stderr.push_str(
                "Note that if <mates> files are specified using -1/-2, a <singles> file cannot\n",
            );
            stderr.push_str(
                "also be specified.  Please run HISAT2 separately for mates and singles.\n",
            );
        }
        return Err(CliError::with_exact_stderr(message, stderr));
    }

    Ok(positional_output_warning)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simple_func::SimpleFuncType;

    const BAD_FUNCTION_TYPE_STDERR: &str = "Error: Bad function type 'Q'.  Should be C (constant), L (linear), S (square root) or G (natural log).\n";

    #[test]
    fn renders_cpp_parser_stderr_without_changing_legacy_messages() {
        let unsupported = parse_align_args(["hisat2-rs", "--unsupported-option"]).unwrap_err();
        assert_eq!(
            unsupported.message(),
            "unsupported option: --unsupported-option"
        );
        assert_eq!(
            unsupported.render_stderr(),
            format!(
                "hisat2-rs: unrecognized option '--unsupported-option'\n{}Error: Encountered internal HISAT2 exception (#1)\nCommand: hisat2-rs --unsupported-option \n",
                usage_with_direct_warning(None),
            )
        );

        let missing_long =
            parse_align_args(["custom-align", "--wrapper", "basic-0", "--mp"]).unwrap_err();
        assert_eq!(missing_long.message(), "option --mp requires an argument");
        assert_eq!(
            missing_long.render_stderr(),
            format!(
                "custom-align: option '--mp' requires an argument\n{}Error: Encountered internal HISAT2 exception (#1)\nCommand: custom-align --wrapper basic-0 --mp \n",
                usage(Some("basic-0")),
            )
        );

        let missing_short = parse_align_args(["custom-align", "-x"]).unwrap_err();
        assert_eq!(missing_short.message(), "option -x requires an argument");
        assert_eq!(
            missing_short.render_stderr(),
            format!(
                "custom-align: option requires an argument -- 'x'\n{}Error: Encountered internal HISAT2 exception (#1)\nCommand: custom-align -x \n",
                usage_with_direct_warning(None),
            )
        );

        let ambiguous =
            parse_align_args(["custom-align", "--wrapper", "basic-0", "--no-s"]).unwrap_err();
        assert_eq!(ambiguous.message(), "unsupported option: --no-s");
        assert_eq!(
            ambiguous.render_stderr(),
            format!(
                "custom-align: option '--no-s' is ambiguous; possibilities: '--no-sq' '--no-sse8' '--no-softclip' '--no-score-priority' '--no-spliced-alignment'\n{}Error: Encountered internal HISAT2 exception (#1)\nCommand: custom-align --wrapper basic-0 --no-s \n",
                usage(Some("basic-0")),
            )
        );
    }

    #[test]
    fn scoring_token_counts_are_validated_when_the_option_is_encountered() {
        for (args, diagnostic) in [
            (
                vec!["hisat2-rs", "--mp=1,2,3", "--unsupported-option"],
                "Error: expected 1 or 2 comma-separated arguments to --mp option, got 3\n",
            ),
            (
                vec!["hisat2-rs", "--sp=1,2,3", "--unsupported-option"],
                "Error: expected 1 or 2 comma-separated arguments to --sp option, got 3\n",
            ),
            (
                vec!["hisat2-rs", "--n-ceil=L,0,1,2", "--unsupported-option"],
                "Error: expected 3 or fewer comma-separated arguments to --n-ceil option, got 4\n",
            ),
        ] {
            let error = parse_align_args(args.iter().copied()).unwrap_err();
            assert_eq!(
                error.render_stderr(),
                format!(
                    "{diagnostic}Error: Encountered internal HISAT2 exception (#1)\nCommand: {} \n",
                    args.join(" ")
                )
            );
        }

        let n_ceil = parse_align_args(["hisat2-rs", "--n-ceil=L,0,1,2"]).unwrap_err();
        assert_eq!(
            n_ceil.message(),
            "invalid HISAT2 n-ceil specification 'L,0,1,2': expected 3 or fewer comma-separated arguments, got 4"
        );
    }

    #[test]
    fn scoring_semantics_finalize_before_positional_fallbacks() {
        let error = parse_align_args([
            "hisat2-rs",
            "--score-min=Q,0,1",
            "index",
            "reads.fq",
            "out.sam",
            "extra",
        ])
        .unwrap_err();

        assert!(error.message().contains("bad function type 'Q'"));
        assert_eq!(error.render_stderr(), BAD_FUNCTION_TYPE_STDERR);
    }

    #[test]
    fn extra_positionals_render_the_cpp_raw_parser_diagnostic() {
        let error = parse_align_args([
            "hisat2-rs",
            "index",
            "reads.fq",
            "out.sam",
            "first-extra",
            "second-extra",
        ])
        .unwrap_err();

        assert_eq!(
            error.message(),
            "unexpected positional argument: first-extra"
        );
        assert_eq!(
            error.render_stderr(),
            concat!(
                "Warning: Output file 'out.sam' was specified without -S.  This will not work in future HISAT 2 versions.  Please use -S instead.\n",
                "Extra parameter(s) specified: \"first-extra\", \"second-extra\"\n",
            )
        );
    }

    #[test]
    fn extra_positionals_include_the_cpp_mates_note() {
        let error = parse_align_args([
            "hisat2-rs",
            "-x",
            "index",
            "-1",
            "left.fq",
            "-2",
            "right.fq",
            "-S",
            "out.sam",
            "single.fq",
            "other.fq",
        ])
        .unwrap_err();

        assert_eq!(
            error.render_stderr(),
            "Extra parameter(s) specified: \"single.fq\", \"other.fq\"\n\
Note that if <mates> files are specified using -1/-2, a <singles> file cannot\n\
also be specified.  Please run HISAT2 separately for mates and singles.\n"
        );
    }

    #[test]
    fn simple_function_type_errors_share_the_cpp_diagnostic() {
        for args in [
            vec!["hisat2-rs", "-i", "Q,1,2"],
            vec!["hisat2-rs", "--score-min", "Q,0,1"],
            vec!["hisat2-rs", "--n-ceil", "Q,0,1"],
            vec!["hisat2-rs", "--pen-canintronlen", "Q,0,1"],
            vec!["hisat2-rs", "--pen-noncanintronlen", "Q,0,1"],
        ] {
            let error = parse_align_args(args).unwrap_err();
            assert_eq!(error.render_stderr(), BAD_FUNCTION_TYPE_STDERR);
        }
    }

    #[test]
    fn defaults_to_using_temp_splice_sites_without_path_files() {
        let options = parse_align_args(["hisat2-rs"]).unwrap();

        assert!(options.use_temp_splice_site);
        assert_eq!(options.known_splice_site_infile, None);
        assert_eq!(options.novel_splice_site_infile, None);
        assert_eq!(options.novel_splice_site_outfile, None);
        assert!(options.report_discordant);
        assert!(options.report_mixed);
        assert!(!options.repeat);
        assert!(options.use_repeat_index);
        assert!(options.template_len_adjustment);
        assert!(options.read_lengths.is_empty());
    }

    #[test]
    fn pattern_source_cli_defaults_match_cpp() {
        let options = parse_align_args(["hisat2-rs"]).unwrap();

        assert_eq!(
            options.pattern_source,
            PatternSourceCliOptions {
                format: PatternSourceFormat::Fastq,
                fasta_cont_len: 0,
                fasta_cont_freq: 0,
                file_parallel: false,
                skip: 0,
                trim5: 0,
                trim3: 0,
                solexa_qualities: false,
                phred64_qualities: false,
                integer_qualities: false,
                fuzzy: false,
            }
        );
        assert!(options.mates12.is_empty());
    }

    #[test]
    fn parses_cpp_file_parallel_as_a_no_argument_source_option() {
        let options = parse_align_args(["hisat2-rs", "-r", "--filepar"]).unwrap();

        assert!(options.pattern_source.file_parallel);
        assert_eq!(options.pattern_source.format, PatternSourceFormat::Raw);

        let error = parse_align_args(["hisat2-rs", "--filepar=true"]).unwrap_err();
        assert_eq!(error.message(), "option --filepar does not take a value");
    }

    #[test]
    fn parses_cpp_raw_and_command_line_format_flags() {
        let raw = parse_align_args(["hisat2-rs", "-r"]).unwrap();
        assert_eq!(raw.pattern_source.format, PatternSourceFormat::Raw);
        assert_eq!(raw.pattern_source.format.trace_code(), "6");
        assert_eq!(raw.pattern_source.format.trace_name(), "Raw");

        let command_line = parse_align_args(["hisat2-rs", "-c"]).unwrap();
        assert_eq!(
            command_line.pattern_source.format,
            PatternSourceFormat::CommandLine
        );
        assert_eq!(command_line.pattern_source.format.trace_code(), "7");
        assert_eq!(
            command_line.pattern_source.format.trace_name(),
            "Command line"
        );
    }

    #[test]
    fn pattern_source_qseq_format_code_matches_cpp_enum() {
        let qseq = parse_align_args(["hisat2-rs", "--qseq"]).unwrap();
        assert_eq!(qseq.pattern_source.format, PatternSourceFormat::Qseq);
        assert_eq!(qseq.pattern_source.format.trace_code(), "8");
    }

    #[test]
    fn parses_cpp_tab5_and_tab6_into_the_mates12_channel() {
        let tab5 = parse_align_args(["hisat2-rs", "--tab5", "a.tab,b.tab"]).unwrap();
        assert_eq!(tab5.pattern_source.format, PatternSourceFormat::TabMate5);
        assert_eq!(tab5.pattern_source.format.trace_code(), "4");
        assert_eq!(tab5.mates12, ["a.tab", "b.tab"]);
        assert_eq!(tab5.input_kind(), InputKind::Paired);

        let tab6 = parse_align_args(["hisat2-rs", "--tab6=c.tab", "--tab6", "d.tab"]).unwrap();
        assert_eq!(tab6.pattern_source.format, PatternSourceFormat::TabMate6);
        assert_eq!(tab6.pattern_source.format.trace_code(), "5");
        assert_eq!(tab6.pattern_source.format.trace_name(), "Tabbed mated");
        assert_eq!(tab6.mates12, ["c.tab", "d.tab"]);
        assert_eq!(tab6.input_kind(), InputKind::Paired);

        let empty_fields = parse_align_args(["hisat2-rs", "--tab5=,a.tab,,b.tab,"]).unwrap();
        assert_eq!(empty_fields.mates12, ["", "a.tab", "b.tab"]);

        let one_two = parse_align_args(["hisat2-rs", "--12", "e.tab,f.tab"]).unwrap();
        assert_eq!(one_two.pattern_source.format, PatternSourceFormat::TabMate5);
        assert_eq!(one_two.mates12, ["e.tab", "f.tab"]);
        assert_eq!(one_two.input_kind(), InputKind::Paired);
    }

    #[test]
    fn mates12_keeps_the_second_positional_as_cpp_output_fallback() {
        for option in ["--12", "--tab5", "--tab6"] {
            let options =
                parse_align_args(["hisat2-rs", option, "pairs.tab", "index", "out.sam"]).unwrap();

            assert_eq!(options.index.as_deref(), Some("index"), "option: {option}");
            assert!(options.unpaired.is_empty(), "option: {option}");
            assert_eq!(
                options.output.as_deref(),
                Some("out.sam"),
                "option: {option}"
            );
            assert_eq!(options.input_kind(), InputKind::Paired, "option: {option}");
        }
    }

    #[test]
    fn pattern_source_format_selection_follows_cpp_argument_order() {
        let command_line =
            parse_align_args(["hisat2-rs", "-f", "-r", "--tab5", "a.tab", "-q", "-c"]).unwrap();
        assert_eq!(
            command_line.pattern_source.format,
            PatternSourceFormat::CommandLine
        );
        assert_eq!(command_line.mates12, ["a.tab"]);

        let fasta = parse_align_args([
            "hisat2-rs",
            "-c",
            "--tab5",
            "a.tab",
            "--tab6",
            "b.tab",
            "-r",
            "-f",
        ])
        .unwrap();
        assert_eq!(fasta.pattern_source.format, PatternSourceFormat::Fasta);
        assert_eq!(fasta.read_format, ReadFormat::Fasta);
        assert_eq!(fasta.mates12, ["a.tab", "b.tab"]);
    }

    #[test]
    fn tabbed_option_arity_matches_cpp_required_argument_handling() {
        let inline_empty = parse_align_args(["hisat2-rs", "--tab5="]).unwrap();
        assert_eq!(
            inline_empty.pattern_source.format,
            PatternSourceFormat::TabMate5
        );
        assert_eq!(inline_empty.mates12, [""]);

        for option in ["--12", "--tab5", "--tab6"] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert_eq!(
                error.message(),
                format!("option {option} requires an argument")
            );
        }
    }

    #[test]
    fn preserves_cpp_pattern_source_channels_for_mixed_topologies() {
        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "left.fq",
            "-2",
            "right.fq",
            "-U",
            "single.fq",
            "--tab5",
            "mixed.tab",
            "-q",
        ])
        .unwrap();

        assert_eq!(options.mate1, ["left.fq"]);
        assert_eq!(options.mate2, ["right.fq"]);
        assert_eq!(options.unpaired, ["single.fq"]);
        assert_eq!(options.mates12, ["mixed.tab"]);
        assert_eq!(options.input_kind(), InputKind::Mixed);
        assert_eq!(options.pattern_source.format, PatternSourceFormat::Fastq);
        options.align.validate().unwrap();
        options.validate().unwrap();

        let conventional = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-1",
            "left.fq",
            "-2",
            "right.fq",
            "-U",
            "single.fq",
        ])
        .unwrap();
        conventional.align.validate().unwrap();
        conventional.validate().unwrap();
    }

    #[test]
    fn implemented_pattern_source_formats_pass_the_structural_boundary() {
        for (option, input) in [("-r", "reads.raw"), ("-c", "ACGT")] {
            let options =
                parse_align_args(["hisat2-rs", option, "-x", "idx", "-U", input]).unwrap();
            options.validate().unwrap();
        }

        let tabbed = parse_align_args(["hisat2-rs", "-x", "idx", "--tab6", "reads.tab"]).unwrap();
        tabbed.validate().unwrap();
    }

    #[test]
    fn parses_cpp_pattern_source_numeric_flags_and_long_aliases() {
        let options = parse_align_args(["hisat2-rs", "-s7", "--trim5=5", "-3", "3"]).unwrap();

        assert_eq!(options.pattern_source.skip, 7);
        assert_eq!(options.pattern_source.trim5, 5);
        assert_eq!(options.pattern_source.trim3, 3);

        let options =
            parse_align_args(["hisat2-rs", "--skip", "11", "-5", "2", "--trim3", "4"]).unwrap();
        assert_eq!(options.pattern_source.skip, 11);
        assert_eq!(options.pattern_source.trim5, 2);
        assert_eq!(options.pattern_source.trim3, 4);
    }

    #[test]
    fn parses_cpp_pattern_source_quality_aliases() {
        for option in ["--phred64", "--phred64-quals", "--solexa1.3-quals"] {
            let options = parse_align_args(["hisat2-rs", option]).unwrap();
            assert!(options.pattern_source.phred64_qualities, "option={option}");
            assert!(!options.pattern_source.solexa_qualities, "option={option}");
        }

        let options = parse_align_args(["hisat2-rs", "--solexa-quals"]).unwrap();
        assert!(options.pattern_source.solexa_qualities);
        assert!(!options.pattern_source.phred64_qualities);

        for option in ["--int-quals", "--integer-quals"] {
            let options = parse_align_args(["hisat2-rs", option]).unwrap();
            assert!(options.pattern_source.integer_qualities, "option={option}");
        }
    }

    #[test]
    fn phred33_resets_only_cpp_ascii_quality_modes_in_argument_order() {
        for reset in ["--phred33", "--phred33-quals"] {
            let options = parse_align_args([
                "hisat2-rs",
                "--solexa-quals",
                "--phred64",
                "--int-quals",
                reset,
            ])
            .unwrap();

            assert!(!options.pattern_source.solexa_qualities, "reset={reset}");
            assert!(!options.pattern_source.phred64_qualities, "reset={reset}");
            assert!(options.pattern_source.integer_qualities, "reset={reset}");
        }

        let options =
            parse_align_args(["hisat2-rs", "--phred33", "--solexa-quals", "--phred64"]).unwrap();
        assert!(options.pattern_source.solexa_qualities);
        assert!(options.pattern_source.phred64_qualities);
    }

    #[test]
    fn pattern_source_numbers_follow_cpp_strtol_prefix_and_empty_semantics() {
        let options = parse_align_args([
            "hisat2-rs",
            "-s12trailing",
            "-5",
            "  +13tail",
            "--trim3=14.9",
        ])
        .unwrap();
        assert_eq!(options.pattern_source.skip, 12);
        assert_eq!(options.pattern_source.trim5, 13);
        assert_eq!(options.pattern_source.trim3, 14);

        let options =
            parse_align_args(["hisat2-rs", "--skip=not-an-int", "--trim5=", "-3", ""]).unwrap();
        assert_eq!(options.pattern_source.skip, 0);
        assert_eq!(options.pattern_source.trim5, 0);
        assert_eq!(options.pattern_source.trim3, 0);
    }

    #[test]
    fn pattern_source_numbers_enforce_cpp_int_range_and_diagnostics() {
        let maximum = i32::MAX.to_string();
        let options = parse_align_args([
            "hisat2-rs".to_string(),
            "-s".to_string(),
            maximum.clone(),
            "-5".to_string(),
            maximum.clone(),
            "-3".to_string(),
            maximum,
        ])
        .unwrap();
        assert_eq!(options.pattern_source.skip, i32::MAX as u32);
        assert_eq!(options.pattern_source.trim5, i32::MAX as u32);
        assert_eq!(options.pattern_source.trim3, i32::MAX as u32);

        for (option, value, expected) in [
            ("-s", "-1", "-s arg must be positive"),
            ("--skip", "2147483648", "-s arg must be positive"),
            ("-5", "-1", "-5/--trim5 arg must be at least 0"),
            (
                "--trim5",
                "999999999999999999999999",
                "-5/--trim5 arg must be at least 0",
            ),
            ("-3", "-1", "-3/--trim3 arg must be at least 0"),
            ("--trim3", "2147483648", "-3/--trim3 arg must be at least 0"),
        ] {
            let error = parse_align_args(["hisat2-rs", option, value]).unwrap_err();
            assert_eq!(error.message(), expected, "option={option} value={value}");
        }
    }

    #[test]
    fn accepts_cpp_getopt_long_pattern_source_abbreviations() {
        let options = parse_align_args([
            "hisat2-rs",
            "--sk=2",
            "--solexa-",
            "--solexa1",
            "--int",
            "--phred3",
            "--phred6",
        ])
        .unwrap();

        assert_eq!(options.pattern_source.skip, 2);
        assert!(!options.pattern_source.solexa_qualities);
        assert!(options.pattern_source.phred64_qualities);
        assert!(options.pattern_source.integer_qualities);

        let error = parse_align_args(["hisat2-rs", "--trim=2"]).unwrap_err();
        assert_eq!(error.message(), "unsupported option: --trim");
    }

    #[test]
    fn pattern_source_quality_flags_reject_inline_values() {
        for option in [
            "--phred33=value",
            "--phred33-quals=value",
            "--phred64=value",
            "--phred64-quals=value",
            "--solexa1.3-quals=value",
            "--solexa-quals=value",
            "--int-quals=value",
            "--integer-quals=value",
        ] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert!(
                error.message().ends_with("does not take a value"),
                "option={option} error={error}"
            );
        }
    }

    #[test]
    fn parses_cpp_no_template_len_adjustment_flag() {
        for option in ["--no-templatelen-adjustment", "--no-templ"] {
            let options = parse_align_args(["hisat2-rs", option]).unwrap();
            assert!(!options.template_len_adjustment, "option={option}");
        }

        let error = parse_align_args(["hisat2-rs", "--no-temp"]).unwrap_err();
        assert_eq!(error.message(), "unsupported option: --no-temp");

        for option in [
            "--no-templatelen-adjustment=",
            "--no-templatelen-adjustment=false",
            "--no-templ=",
            "--no-templ=false",
        ] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert_eq!(
                error.message(),
                "option --no-templatelen-adjustment does not take a value"
            );
        }
    }

    #[test]
    fn defaults_to_fastq_with_qc_filter_disabled() {
        let options = parse_align_args(["hisat2-rs"]).unwrap();

        assert_eq!(options.read_format, ReadFormat::Fastq);
        assert!(!options.qc_filter);
        assert_eq!(options.mapq_version, 2);
    }

    #[test]
    fn parses_cxx_mapq_version_integer_without_restricting_dispatch_values() {
        for (argument, expected) in [
            ("--mapq-v=3", 3),
            ("--mapq-v=-1", -1),
            ("--mapq-v=4trailing", 4),
        ] {
            let options = parse_align_args(["hisat2-rs", argument]).unwrap();
            assert_eq!(options.mapq_version, expected, "argument={argument}");
        }

        let options = parse_align_args(["hisat2-rs", "--mapq-v", "1"]).unwrap();
        assert_eq!(options.mapq_version, 1);
    }

    #[test]
    fn mapq_version_requires_argv_value_and_cpp_strtol_accepts_empty_or_non_integer() {
        let missing = parse_align_args(["hisat2-rs", "--mapq-v"]).unwrap_err();
        assert_eq!(missing.message(), "option --mapq-v requires an argument");

        for argument in ["--mapq-v=", "--mapq-v=not-an-int"] {
            let options = parse_align_args(["hisat2-rs", argument]).unwrap();
            assert_eq!(options.mapq_version, 0, "argument={argument}");
        }
    }

    #[test]
    fn parses_qseq_and_qc_filter_as_no_argument_long_options() {
        let options = parse_align_args(["hisat2-rs", "--qseq", "--qc-filter"]).unwrap();

        assert_eq!(options.read_format, ReadFormat::Qseq);
        assert_eq!(options.read_format.trace_code(), "8");
        assert_eq!(options.pattern_source.format, PatternSourceFormat::Qseq);
        assert_eq!(options.pattern_source.format.trace_code(), "8");
        assert!(options.qc_filter);

        for (option, name) in [("--qseq=value", "qseq"), ("--qc-filter=true", "qc-filter")] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert_eq!(
                error.message(),
                format!("option --{name} does not take a value")
            );
        }
    }

    #[test]
    fn parses_no_unal_flag() {
        let options = parse_align_args(["hisat2-rs", "--no-unal"]).unwrap();

        assert!(options.no_unal);
    }

    #[test]
    fn no_unal_defaults_to_false() {
        let options = parse_align_args(["hisat2-rs"]).unwrap();

        assert!(!options.no_unal);
    }

    #[test]
    fn no_unal_rejects_inline_values() {
        for option in ["--no-unal=", "--no-unal=false"] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();

            assert_eq!(error.message(), "option --no-unal does not take a value");
        }
    }

    #[test]
    fn parses_all_cxx_sam_no_head_aliases() {
        for option in [
            "--sam-no-head",
            "--sam-nohead",
            "--sam-noHD",
            "--sam-no-hd",
            "--no-head",
            "--no-hd",
            "--no-HD",
        ] {
            let options = parse_align_args(["hisat2-rs", option]).unwrap();
            assert!(options.sam_no_head, "alias {option}");
        }
    }

    #[test]
    fn sam_no_head_defaults_to_false_and_rejects_inline_values() {
        assert!(!parse_align_args(["hisat2-rs"]).unwrap().sam_no_head);

        for option in ["--no-head=", "--no-head=false"] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert_eq!(error.message(), "option --no-head does not take a value");
        }
    }

    #[test]
    fn sam_no_qname_trunc_matches_cxx_no_argument_semantics() {
        assert!(parse_align_args(["hisat2-rs"]).unwrap().sam_trunc_qname);
        assert!(
            !parse_align_args(["hisat2-rs", "--sam-no-qname-trunc"])
                .unwrap()
                .sam_trunc_qname
        );

        for option in ["--sam-no-qname-trunc=", "--sam-no-qname-trunc=false"] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert_eq!(
                error.message(),
                "option --sam-no-qname-trunc does not take a value"
            );
        }
    }

    #[test]
    fn parses_cxx_paired_reporting_controls() {
        let options =
            parse_align_args(["hisat2-rs", "--no-mixed", "--no-discordant", "--no-mixed"]).unwrap();

        assert!(!options.report_discordant);
        assert!(!options.report_mixed);
    }

    #[test]
    fn paired_reporting_controls_reject_inline_values() {
        for (option, name) in [
            ("--no-mixed=false", "no-mixed"),
            ("--no-mixed=", "no-mixed"),
            ("--no-discordant=false", "no-discordant"),
            ("--no-discordant=", "no-discordant"),
        ] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();

            assert_eq!(
                error.message(),
                format!("option --{name} does not take a value")
            );
        }
    }

    #[test]
    fn parses_cxx_finish_selection_controls_and_unique_prefixes() {
        let defaults = parse_align_args(["hisat2-rs"]).unwrap();
        assert!(defaults.sort_by_score);
        assert!(!defaults.report_secondary);

        let options = parse_align_args([
            "hisat2-rs",
            "--sec",
            "--no-sc",
            "--secondary",
            "--no-score-priority",
        ])
        .unwrap();
        assert!(!options.sort_by_score);
        assert!(options.report_secondary);

        for unsupported in ["--se", "--no-s"] {
            let error = parse_align_args(["hisat2-rs", unsupported]).unwrap_err();
            assert_eq!(
                error.message(),
                format!("unsupported option: {unsupported}")
            );
        }
    }

    #[test]
    fn finish_selection_controls_reject_inline_values() {
        for (option, name) in [
            ("--secondary=true", "secondary"),
            ("--secondary=", "secondary"),
            ("--no-score-priority=false", "no-score-priority"),
            ("--no-score-priority=", "no-score-priority"),
        ] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert_eq!(
                error.message(),
                format!("option --{name} does not take a value")
            );
        }
    }

    #[test]
    fn parses_repeat_index_controls_and_sorted_read_lengths() {
        let options = parse_align_args([
            "hisat2-rs",
            "--repeat",
            "--read-lengths=151,75",
            "--read-lengths",
            "100,75",
            "--no-repeat-index",
        ])
        .unwrap();

        assert!(options.repeat);
        assert!(!options.use_repeat_index);
        assert_eq!(options.read_lengths, [75, 75, 100, 151]);
    }

    #[test]
    fn defaults_to_cxx_paired_end_policy() {
        let options = parse_align_args(["hisat2-rs"]).unwrap();

        assert_eq!(options.pe_policy, PePolicy::FR);
        assert_eq!(options.pe_policy.mate_orientations(), (true, false));
        assert_eq!(options.min_fragment_len, 0);
        assert_eq!(options.max_fragment_len, 1_000);

        let policy = options.paired_end_policy();
        assert_eq!(policy.policy(), Some(PePolicy::FR));
        assert_eq!(policy.min_fragment_len(), 0);
        assert_eq!(policy.max_fragment_len(), 1_000);
    }

    #[test]
    fn defaults_to_cxx_intron_length_range() {
        let options = parse_align_args(["hisat2-rs"]).unwrap();

        assert_eq!(options.min_intron_len, 20);
        assert_eq!(options.max_intron_len, 500_000);
    }

    #[test]
    fn parses_inline_and_separated_intron_lengths_with_cxx_int_upper_bound() {
        let inline_min = parse_align_args([
            "hisat2-rs",
            "--min-intronlen=25",
            "--max-intronlen",
            "2147483647",
        ])
        .unwrap();

        assert_eq!(inline_min.min_intron_len, 25);
        assert_eq!(inline_min.max_intron_len, i32::MAX as usize);

        let inline_max = parse_align_args([
            "hisat2-rs",
            "--min-intronlen",
            "20",
            "--max-intronlen=20",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();

        assert_eq!(inline_max.min_intron_len, 20);
        assert_eq!(inline_max.max_intron_len, 20);
        inline_max.validate().unwrap();
    }

    #[test]
    fn parses_intron_lengths_with_cxx_strtol_prefix_semantics() {
        for (value, expected) in [("21junk", 21), ("21.9", 21), ("  +22tail", 22)] {
            let options = parse_align_args([
                "hisat2-rs",
                "--min-intronlen",
                value,
                "--max-intronlen",
                value,
            ])
            .unwrap();

            assert_eq!(options.min_intron_len, expected, "value={value:?}");
            assert_eq!(options.max_intron_len, expected, "value={value:?}");
        }
    }

    #[test]
    fn accepts_unique_getopt_long_intron_abbreviations() {
        let options = parse_align_args(["hisat2-rs", "--min-i=21", "--max-intr", "22"]).unwrap();

        assert_eq!(options.min_intron_len, 21);
        assert_eq!(options.max_intron_len, 22);

        let error = parse_align_args(["hisat2-rs", "--min=21"]).unwrap_err();
        assert_eq!(error.message(), "unsupported option: --min");
    }

    #[test]
    fn rejects_intron_lengths_outside_cxx_int_range_or_below_twenty() {
        for option in ["--min-intronlen", "--max-intronlen"] {
            for value in ["19", "-1", "2147483648", "not-an-int", ""] {
                let error = parse_align_args(["hisat2-rs", option, value]).unwrap_err();

                assert_eq!(
                    error.message(),
                    format!("{option} arg must be at least 20"),
                    "option={option} value={value:?}"
                );
            }
        }
    }

    #[test]
    fn rejects_minimum_intron_length_above_maximum() {
        let options = parse_align_args([
            "hisat2-rs",
            "--min-intronlen",
            "101",
            "--max-intronlen=100",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();

        let error = options.validate().unwrap_err();
        assert_eq!(
            error.message(),
            "--min-intronlen(101) should not be greater than --max-intronlen(100)"
        );
    }

    #[test]
    fn intron_range_validation_precedes_missing_read_input_after_index() {
        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "--min-intronlen",
            "101",
            "--max-intronlen",
            "100",
        ])
        .unwrap();

        assert_eq!(
            options.validate().unwrap_err().message(),
            "--min-intronlen(101) should not be greater than --max-intronlen(100)"
        );
    }

    #[test]
    fn help_stops_before_later_invalid_options() {
        for help in ["--help", "-h"] {
            let options = parse_align_args([
                "hisat2-rs",
                help,
                "--min-intronlen",
                "19",
                "--unsupported-after-help",
            ])
            .unwrap();

            assert!(options.show_help);
            options.validate().unwrap();
        }
    }

    #[test]
    fn help_and_arg_desc_exit_before_scoring_finalization() {
        for terminal in ["--help", "--arg-desc"] {
            let options = parse_align_args([
                "hisat2-rs",
                "--score-min",
                "Q,0,1",
                "--preset",
                "does-not-exist",
                terminal,
            ])
            .unwrap();

            assert_eq!(options.show_help, terminal == "--help");
            assert_eq!(options.show_arg_desc, terminal == "--arg-desc");
            options.validate().unwrap();
        }
    }

    #[test]
    fn version_finalizes_scoring_but_skips_positional_fallbacks() {
        let scoring_error =
            parse_align_args(["hisat2-rs", "--score-min", "Q,0,1", "--version"]).unwrap_err();
        assert_eq!(scoring_error.render_stderr(), BAD_FUNCTION_TYPE_STDERR);

        let options = parse_align_args([
            "hisat2-rs",
            "--version",
            "index",
            "reads.fq",
            "out.sam",
            "extra",
        ])
        .unwrap();
        assert!(options.show_version);
        assert!(options.index.is_none());
        assert!(options.unpaired.is_empty());
        assert!(options.output.is_none());
        assert!(options.positional_output_warning.is_none());
    }

    #[test]
    fn arg_desc_stops_before_later_invalid_options() {
        for option in ["--arg-desc", "--ar"] {
            let options = parse_align_args([
                "hisat2-rs",
                "--wrapper",
                "basic-0",
                option,
                "--unsupported-after-arg-desc",
            ])
            .unwrap();

            assert!(options.show_arg_desc, "option={option}");
            assert_eq!(options.wrapper.as_deref(), Some("basic-0"));
            options.validate().unwrap();
        }
    }

    #[test]
    fn arg_desc_rejects_inline_values() {
        for option in ["--arg-desc=", "--ar=value"] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();

            assert_eq!(
                error.message(),
                "option --arg-desc does not take a value",
                "option={option}"
            );
        }
    }

    #[test]
    fn parses_supported_pe_orientation_options() {
        for (option, expected, orientations) in [
            ("--fr", PePolicy::FR, (true, false)),
            ("--rf", PePolicy::RF, (false, true)),
            ("--ff", PePolicy::FF, (true, true)),
        ] {
            let options = parse_align_args(["hisat2-rs", option]).unwrap();

            assert_eq!(options.pe_policy, expected, "option={option}");
            assert_eq!(
                options.paired_end_policy().policy(),
                Some(expected),
                "option={option}"
            );
            assert_eq!(
                options.pe_policy.mate_orientations(),
                orientations,
                "option={option}"
            );
        }
    }

    #[test]
    fn repeated_pe_orientation_options_use_the_last_value() {
        for (options, expected) in [
            (["--ff", "--rf", "--fr"], PePolicy::FR),
            (["--fr", "--ff", "--rf"], PePolicy::RF),
            (["--rf", "--fr", "--ff"], PePolicy::FF),
        ] {
            let parsed =
                parse_align_args(["hisat2-rs", options[0], options[1], options[2]]).unwrap();

            assert_eq!(parsed.pe_policy, expected, "options={options:?}");
        }
    }

    #[test]
    fn pe_orientation_options_reject_inline_values() {
        for option in ["--fr=true", "--rf=", "--ff=false"] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();

            assert_eq!(
                error.message(),
                format!(
                    "option --{} does not take a value",
                    option.trim_start_matches("--").split('=').next().unwrap()
                )
            );
        }
    }

    #[test]
    fn parses_separated_and_attached_fragment_length_options() {
        let separated = parse_align_args(["hisat2-rs", "-I", "25", "-X", "750"]).unwrap();
        assert_eq!(separated.min_fragment_len, 25);
        assert_eq!(separated.max_fragment_len, 750);

        let attached = parse_align_args(["hisat2-rs", "-I0", "-X2147483647"]).unwrap();
        assert_eq!(attached.min_fragment_len, 0);
        assert_eq!(attached.max_fragment_len, i32::MAX as usize);

        let policy = attached.paired_end_policy();
        assert_eq!(policy.min_fragment_len(), 0);
        assert_eq!(policy.max_fragment_len(), i32::MAX as usize);

        let long = parse_align_args(["hisat2-rs", "--minins=40", "--maxins", "900"]).unwrap();
        assert_eq!(long.min_fragment_len, 40);
        assert_eq!(long.max_fragment_len, 900);
    }

    #[test]
    fn accepts_fragment_length_range_with_maximum_below_minimum_like_cpp_release() {
        let options = parse_align_args([
            "hisat2-rs",
            "-I200",
            "-X100",
            "-xidx",
            "-1left.fq",
            "-2right.fq",
        ])
        .unwrap();

        options.validate().unwrap();
        assert_eq!(options.min_fragment_len, 200);
        assert_eq!(options.max_fragment_len, 100);
    }

    #[test]
    fn rejects_fragment_lengths_outside_cxx_int_bounds() {
        for (option, value, expected) in [
            ("-I", "-1", "-I arg must be positive"),
            ("-I", "2147483648", "-I arg must be positive"),
            ("-X", "0", "-X arg must be at least 1"),
            ("-X", "-1", "-X arg must be at least 1"),
            ("-X", "2147483648", "-X arg must be at least 1"),
            ("-X", "not-an-int", "-X arg must be at least 1"),
        ] {
            let error = parse_align_args(["hisat2-rs", option, value]).unwrap_err();

            assert_eq!(error.message(), expected, "option={option} value={value}");
        }

        let options = parse_align_args(["hisat2-rs", "-I", "not-an-int"]).unwrap();
        assert_eq!(options.min_fragment_len, 0);
    }

    #[test]
    fn parses_splice_site_options_with_inline_and_separated_values() {
        let options = parse_align_args([
            "hisat2-rs",
            "--known-splicesite-infile",
            "known.ss",
            "--novel-splicesite-infile=novel-in.ss",
            "--novel-splicesite-outfile=",
            "--no-temp-splicesite",
        ])
        .unwrap();

        assert_eq!(
            options.known_splice_site_infile.as_deref(),
            Some("known.ss")
        );
        assert_eq!(
            options.novel_splice_site_infile.as_deref(),
            Some("novel-in.ss")
        );
        assert_eq!(options.novel_splice_site_outfile.as_deref(), Some(""));
        assert!(!options.use_temp_splice_site);
    }

    #[test]
    fn repeated_splice_site_paths_use_the_last_value() {
        let options = parse_align_args([
            "hisat2-rs",
            "--known-splicesite-infile=first-known.ss",
            "--known-splicesite-infile",
            "last-known.ss",
            "--novel-splicesite-infile",
            "first-novel.ss",
            "--novel-splicesite-infile=last-novel.ss",
            "--novel-splicesite-outfile=first-out.ss",
            "--novel-splicesite-outfile",
            "",
        ])
        .unwrap();

        assert_eq!(
            options.known_splice_site_infile.as_deref(),
            Some("last-known.ss")
        );
        assert_eq!(
            options.novel_splice_site_infile.as_deref(),
            Some("last-novel.ss")
        );
        assert_eq!(options.novel_splice_site_outfile.as_deref(), Some(""));
    }

    #[test]
    fn splice_site_path_options_require_an_argument() {
        for option in [
            "--known-splicesite-infile",
            "--novel-splicesite-infile",
            "--novel-splicesite-outfile",
        ] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();

            assert_eq!(
                error.message(),
                format!("option {option} requires an argument")
            );
        }
    }

    #[test]
    fn parses_cpp_summary_control_options() {
        let options = parse_align_args([
            "hisat2-rs",
            "--summary-file=first.txt",
            "--summary-file",
            "last.txt",
            "--new-summary",
            "--quiet",
        ])
        .unwrap();

        assert_eq!(options.summary_file.as_deref(), Some("last.txt"));
        assert!(options.new_summary);
        assert!(options.quiet);
    }

    #[test]
    fn summary_file_preserves_cpp_empty_argument() {
        let options = parse_align_args(["hisat2-rs", "--summary-file="]).unwrap();

        assert_eq!(options.summary_file.as_deref(), Some(""));
    }

    #[test]
    fn summary_control_option_arity_matches_cpp_getopt_table() {
        let error = parse_align_args(["hisat2-rs", "--summary-file"]).unwrap_err();
        assert_eq!(
            error.message(),
            "option --summary-file requires an argument"
        );

        for option in ["--new-summary=value", "--quiet=value"] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert!(error.message().ends_with("does not take a value"));
        }
    }

    #[test]
    fn no_temp_splicesite_rejects_inline_values() {
        for option in ["--no-temp-splicesite=", "--no-temp-splicesite=false"] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();

            assert_eq!(
                error.message(),
                "option --no-temp-splicesite does not take a value"
            );
        }
    }

    #[test]
    fn avoid_pseudogene_cli_matches_cpp_no_argument_option() {
        assert!(!parse_align_args(["hisat2-rs"]).unwrap().avoid_pseudogene);
        assert!(
            parse_align_args(["hisat2-rs", "--avoid-pseudogene"])
                .unwrap()
                .avoid_pseudogene
        );

        for option in ["--avoid-pseudogene=", "--avoid-pseudogene=true"] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert_eq!(
                error.message(),
                "option --avoid-pseudogene does not take a value"
            );
        }
    }

    #[test]
    fn parses_paired_smoke_options() {
        let options = parse_align_args([
            "hisat2-rs",
            "--wrapper",
            "basic-0",
            "--no-spliced-alignment",
            "-p",
            "1",
            "-u",
            "1000",
            "-x",
            "idx",
            "-1",
            "reads_1.fq",
            "-2",
            "reads_2.fq",
            "-S",
            "out.sam",
        ])
        .unwrap();

        assert_eq!(options.wrapper.as_deref(), Some("basic-0"));
        assert!(options.no_spliced_alignment);
        assert_eq!(options.graph.max_alts_tried, 16);
        assert!(!options.graph.use_haplotype);
        assert!(!options.graph.enable_codis);
        assert!(!options.reorder);
        assert_eq!(options.threads, 1);
        assert_eq!(options.upto, Some(1000));
        assert_eq!(options.read_format, ReadFormat::Fastq);
        assert_eq!(options.n_penalty, HISAT2_DEFAULT_N_PENALTY);
        assert!(!options.bwa_sw_like);
        assert!(!options.local_align);
        assert_eq!(options.bowtie2_dp, 0);
        assert_eq!(options.match_bonus, HISAT2_DEFAULT_MATCH_BONUS);
        assert_eq!(options.score_min, None);
        assert_eq!(options.score_min_policy, Hisat2ScoreMin::Default);
        assert!(!options.uses_relaxed_score_min_probe());
        assert_eq!(options.index.as_deref(), Some("idx"));
        assert_eq!(options.mate1, ["reads_1.fq"]);
        assert_eq!(options.mate2, ["reads_2.fq"]);
        assert_eq!(options.output.as_deref(), Some("out.sam"));
        assert_eq!(options.input_kind(), InputKind::Paired);
        options.validate().unwrap();
    }

    #[test]
    fn accepts_reorder_flag_for_multithreaded_cxx_parity() {
        let options = parse_align_args([
            "hisat2-rs",
            "--no-spliced-alignment",
            "--reorder",
            "-p",
            "2",
            "-x",
            "idx",
            "-1",
            "reads_1.fq",
            "-2",
            "reads_2.fq",
        ])
        .unwrap();

        assert!(options.no_spliced_alignment);
        assert!(options.reorder);
        assert_eq!(options.threads, 2);
        options.validate().unwrap();
    }

    #[test]
    fn parses_fasta_format_flag() {
        let options = parse_align_args(["hisat2-rs", "-f", "-x", "idx", "-U", "reads.fa"]).unwrap();

        assert_eq!(options.read_format, ReadFormat::Fasta);
        options.validate().unwrap();
    }

    #[test]
    fn parses_long_options_with_inline_values() {
        let options = parse_align_args([
            "hisat2-rs",
            "--wrapper=basic-0",
            "--score-min=L,-300,0",
            "--n-ceil=S,1,0.5",
            "--threads=4",
            "--qupto=20",
            "--index=idx",
            "--unpaired=a.fq,b.fq",
            "--output=out.sam",
        ])
        .unwrap();

        assert_eq!(options.wrapper.as_deref(), Some("basic-0"));
        assert_eq!(options.score_min.as_deref(), Some("L,-300,0"));
        assert_eq!(options.score_min_policy, Hisat2ScoreMin::Relaxed);
        assert_eq!(options.n_ceil.as_deref(), Some("S,1,0.5"));
        assert!(options.uses_relaxed_score_min_probe());
        assert_eq!(options.threads, 4);
        assert_eq!(options.upto, Some(20));
        assert_eq!(options.unpaired, ["a.fq", "b.fq"]);
        assert_eq!(options.output.as_deref(), Some("out.sam"));
        assert_eq!(options.input_kind(), InputKind::Unpaired);
        options.validate().unwrap();
    }

    #[test]
    fn parses_cxx_graph_policy_options() {
        let options = parse_align_args([
            "hisat2-rs",
            "--max-altstried=24",
            "--haplotype",
            "--enable-codis",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();

        assert_eq!(options.graph.max_alts_tried, 24);
        assert!(options.graph.use_haplotype);
        assert!(options.graph.enable_codis);
        options.validate().unwrap();
    }

    #[test]
    fn rejects_max_altstried_below_cxx_minimum() {
        for value in ["7", "0", "-1", "2147483648", "not-an-int"] {
            let error = parse_align_args([
                "hisat2-rs",
                "--max-altstried",
                value,
                "-x",
                "idx",
                "-U",
                "reads.fq",
            ])
            .unwrap_err();

            assert_eq!(error.message(), "--max-altstried arg must be at least 8");
        }
    }

    #[test]
    fn supports_short_options_with_attached_values() {
        let options = parse_align_args([
            "hisat2-rs",
            "-p2",
            "-k3",
            "-u9",
            "-xidx",
            "-1left.fq,right.fq",
            "-2mate_left.fq,mate_right.fq",
            "-Sout.sam",
        ])
        .unwrap();

        assert_eq!(options.threads, 2);
        assert_eq!(options.khits, Some(3));
        assert_eq!(options.upto, Some(9));
        assert_eq!(options.index.as_deref(), Some("idx"));
        assert_eq!(options.mate1, ["left.fq", "right.fq"]);
        assert_eq!(options.mate2, ["mate_left.fq", "mate_right.fq"]);
        assert_eq!(options.output.as_deref(), Some("out.sam"));
        options.validate().unwrap();
    }

    #[test]
    fn parses_explicit_khits_long_option_and_cxx_int_maximum() {
        let separated = parse_align_args(["hisat2-rs", "--khits", "7"]).unwrap();
        assert_eq!(separated.khits, Some(7));

        let inline = parse_align_args(["hisat2-rs", "--khits=7"]).unwrap();
        assert_eq!(inline.khits, Some(7));

        for option in ["-k", "--khits"] {
            let options = parse_align_args(["hisat2-rs", option, "2147483647"]).unwrap();
            assert_eq!(options.khits, Some(i32::MAX as usize));
        }
    }

    #[test]
    fn rejects_khits_outside_positive_cxx_int_range() {
        for option in ["-k", "--khits"] {
            for value in ["0", "-1", "2147483648", "not-an-int"] {
                let error = parse_align_args(["hisat2-rs", option, value]).unwrap_err();

                assert_eq!(
                    error.message(),
                    "-k arg must be at least 1",
                    "option={option} value={value}"
                );
            }
        }
    }

    #[test]
    fn parses_all_long_and_short_options_as_unlimited_khits() {
        for option in ["-a", "--all"] {
            let options = parse_align_args(["hisat2-rs", option]).unwrap();

            assert_eq!(options.khits, None);
            assert!(options.reports_all_hits());
        }
    }

    #[test]
    fn all_hits_state_is_not_overwritten_by_khits_option_order() {
        for args in [
            ["hisat2-rs", "-a", "-k", "3"],
            ["hisat2-rs", "-k", "3", "-a"],
            ["hisat2-rs", "--all", "-k", "3"],
            ["hisat2-rs", "-k", "3", "--all"],
        ] {
            let options = parse_align_args(args).unwrap();

            assert!(options.reports_all_hits());
            assert_eq!(options.khits, Some(3));
        }
    }

    #[test]
    fn all_hits_khits_warning_follows_cxx_option_order() {
        for (args, expected) in [
            (
                ["hisat2-rs", "-a", "-k", "3"],
                "Warning: -M, -k and -a are mutually exclusive. -k will override\n",
            ),
            (
                ["hisat2-rs", "-k", "3", "-a"],
                "Warning: -M, -k and -a are mutually exclusive. -a will override\n",
            ),
            (
                ["hisat2-rs", "--all", "--khits", "3"],
                "Warning: -M, -k and -a are mutually exclusive. -k will override\n",
            ),
            (
                ["hisat2-rs", "--khits", "3", "--all"],
                "Warning: -M, -k and -a are mutually exclusive. -a will override\n",
            ),
        ] {
            let parsed = parse_align_args(args).unwrap();

            assert_eq!(parsed.positional_output_warning.as_deref(), Some(expected));
        }
    }

    #[test]
    fn all_hits_preset_khits_adjustment_does_not_emit_explicit_k_warning() {
        let parsed = parse_align_args(["hisat2-rs", "-a", "--sensitive"]).unwrap();

        assert!(parsed.align.all_hits);
        assert_eq!(parsed.align.khits, Some(10));
        assert!(parsed.positional_output_warning.is_none());
    }

    #[test]
    fn all_rejects_inline_values() {
        let error = parse_align_args(["hisat2-rs", "--all=true"]).unwrap_err();

        assert_eq!(error.message(), "option --all does not take a value");
    }

    #[test]
    fn parses_max_seeds_independently_from_khits() {
        let options =
            parse_align_args(["hisat2-rs", "-k3", "--max-seeds=11", "-xidx", "-Ureads.fq"])
                .unwrap();

        assert_eq!(options.khits, Some(3));
        assert_eq!(options.max_seeds, Some(11));

        let default_sentinel =
            parse_align_args(["hisat2-rs", "--max-seeds", "0", "-xidx", "-Ureads.fq"]).unwrap();
        assert_eq!(default_sentinel.max_seeds, Some(0));
    }

    #[test]
    fn max_seeds_follows_cxx_size_t_stream_semantics() {
        let negative =
            parse_align_args(["hisat2-rs", "--max-seeds", "-1", "-xidx", "-Ureads.fq"]).unwrap();
        assert_eq!(negative.max_seeds, Some(usize::MAX));

        let non_integer = parse_align_args([
            "hisat2-rs",
            "--max-seeds",
            "not-an-int",
            "-xidx",
            "-Ureads.fq",
        ])
        .unwrap();
        assert_eq!(non_integer.max_seeds, Some(0));
    }

    #[test]
    fn supports_positional_index_reads_and_output() {
        let options = parse_align_args(["hisat2-rs", "idx", "reads.fq", "out.sam"]).unwrap();

        assert_eq!(options.index.as_deref(), Some("idx"));
        assert_eq!(options.unpaired, ["reads.fq"]);
        assert_eq!(options.output.as_deref(), Some("out.sam"));
        assert_eq!(
            options.positional_output_warning.as_deref(),
            Some(
                "Warning: Output file 'out.sam' was specified without -S.  This will not work in future HISAT 2 versions.  Please use -S instead.\n"
            )
        );
        assert_eq!(options.input_kind(), InputKind::Unpaired);
        options.validate().unwrap();
    }

    #[test]
    fn accepts_explicit_default_score_min_value() {
        let options = parse_align_args([
            "hisat2-rs",
            "--score-min",
            "L,0,-0.2",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();

        assert_eq!(options.score_min.as_deref(), Some("L,0,-0.2"));
        assert_ne!(options.score_min_policy, Hisat2ScoreMin::Default);
        assert_eq!(
            options.score_min_policy.function().coefficient().to_bits(),
            (-0.2_f64).to_bits()
        );
        assert!(!options.uses_relaxed_score_min_probe());
        options.validate().unwrap();
    }

    #[test]
    fn parses_bwa_sw_like_with_fixed_pristine_scoring_and_mode_order() {
        let bwa = parse_align_args(["hisat2-rs", "--bwa-sw-like"]).unwrap();
        assert!(bwa.bwa_sw_like);
        assert!(bwa.local_align);
        assert_eq!(
            bwa.scoring.bwa_sw_like_config(),
            Some(Hisat2BwaSwLike::DEFAULT)
        );
        assert_eq!(bwa.scoring.match_bonus_value(), 1);
        assert_eq!(bwa.scoring.mismatch_model(), Hisat2PenaltyModel::Constant);
        assert_eq!(bwa.scoring.mismatch_penalty_max(), 3);
        assert_eq!(bwa.scoring.mismatch_penalty_min(), 3);
        assert_eq!(bwa.scoring.read_gap_constant(), 5);
        assert_eq!(bwa.scoring.read_gap_linear(), 2);
        assert_eq!(bwa.scoring.reference_gap_constant(), 5);
        assert_eq!(bwa.scoring.reference_gap_linear(), 2);

        let bwa_wins = parse_align_args([
            "hisat2-rs",
            "--ma=7",
            "--mp=8,4",
            "--rdg=9,3",
            "--rfg=10,4",
            "--bwa-sw-like",
        ])
        .unwrap();
        assert_eq!(bwa_wins.scoring.match_bonus_value(), 1);
        assert_eq!(bwa_wins.scoring.mismatch_penalty_max(), 3);
        assert_eq!(bwa_wins.scoring.mismatch_penalty_min(), 3);
        assert_eq!(bwa_wins.scoring.read_gap_constant(), 5);
        assert_eq!(bwa_wins.scoring.read_gap_linear(), 2);
        assert_eq!(bwa_wins.scoring.reference_gap_constant(), 5);
        assert_eq!(bwa_wins.scoring.reference_gap_linear(), 2);

        let explicit_wins = parse_align_args([
            "hisat2-rs",
            "--bwa-sw-like",
            "--ma=7",
            "--mp=8,4",
            "--rdg=9,3",
            "--rfg=10,4",
        ])
        .unwrap();
        assert_eq!(explicit_wins.scoring.match_bonus_value(), 7);
        assert_eq!(explicit_wins.scoring.mismatch_penalty_max(), 8);
        assert_eq!(explicit_wins.scoring.mismatch_penalty_min(), 4);
        assert_eq!(explicit_wins.scoring.read_gap_constant(), 9);
        assert_eq!(explicit_wins.scoring.read_gap_linear(), 3);
        assert_eq!(explicit_wins.scoring.reference_gap_constant(), 10);
        assert_eq!(explicit_wins.scoring.reference_gap_linear(), 4);
        assert_eq!(
            explicit_wins.scoring.bwa_sw_like_config(),
            Some(Hisat2BwaSwLike::DEFAULT)
        );

        let end_to_end_after_bwa =
            parse_align_args(["hisat2-rs", "--bwa-sw-like", "--end-to-end"]).unwrap();
        assert!(end_to_end_after_bwa.bwa_sw_like);
        assert!(!end_to_end_after_bwa.local_align);
        assert_eq!(end_to_end_after_bwa.scoring.match_bonus_value(), 0);
        assert!(end_to_end_after_bwa.ignored_end_to_end_match_bonus);

        let bwa_after_end_to_end =
            parse_align_args(["hisat2-rs", "--end-to-end", "--bwa-sw-like"]).unwrap();
        assert!(bwa_after_end_to_end.local_align);
        assert_eq!(bwa_after_end_to_end.scoring.match_bonus_value(), 1);
        assert!(!bwa_after_end_to_end.ignored_end_to_end_match_bonus);
    }

    #[test]
    fn bwa_sw_like_remains_no_argument_and_local_remains_unregistered() {
        let error = parse_align_args(["hisat2-rs", "--bwa-sw-like=1"]).unwrap_err();
        assert_eq!(
            error.message(),
            "option --bwa-sw-like does not take a value"
        );

        for args in [
            &["hisat2-rs", "--local"][..],
            &["hisat2-rs", "--bwa-sw-like", "--local"][..],
        ] {
            let error = parse_align_args(args.iter().copied()).unwrap_err();
            assert_eq!(error.message(), "unsupported option: --local");
        }
    }

    #[test]
    fn parses_bowtie2_dp_as_fixed_pristine_nonnegative_int() {
        for (value, expected) in [
            ("0", 0),
            ("1", 1),
            ("2", 2),
            ("3", 3),
            ("2147483647", i32::MAX),
            ("17tail", 17),
            ("not-an-int", 0),
        ] {
            let options = parse_align_args(["hisat2-rs", "--bowtie2-dp", value]).unwrap();
            assert_eq!(options.bowtie2_dp, expected, "value={value}");
        }

        let empty = parse_align_args(["hisat2-rs", "--bowtie2-dp="]).unwrap();
        assert_eq!(empty.bowtie2_dp, 0);

        let repeated =
            parse_align_args(["hisat2-rs", "--bowtie2-dp=7", "--bowtie2-dp", "11"]).unwrap();
        assert_eq!(repeated.bowtie2_dp, 11);
    }

    #[test]
    fn bowtie2_dp_rejects_values_outside_fixed_pristine_int_range() {
        for value in ["-1", "2147483648", "999999999999999999999999"] {
            let error = parse_align_args(["hisat2-rs", "--bowtie2-dp", value]).unwrap_err();
            assert_eq!(
                error.message(),
                "--bowtie2-dp arg must be 0, 1, or 2",
                "value={value}"
            );
        }

        let missing = parse_align_args(["hisat2-rs", "--bowtie2-dp"]).unwrap_err();
        assert_eq!(
            missing.message(),
            "option --bowtie2-dp requires an argument"
        );
    }

    #[test]
    fn accepts_checkpoint_and_sse_compatibility_options_without_propagating_them() {
        let baseline = parse_align_args(["hisat2-rs"]).unwrap();

        for args in [
            vec!["hisat2-rs", "--cp-min=", "--cp-ival=17tail", "--tri"],
            vec![
                "hisat2-rs",
                "--cp-min",
                "-1",
                "--cp-ival",
                "bad",
                "--no-sse8",
                "--sse8",
            ],
            vec!["hisat2-rs", "--sse8", "--no-sse8"],
            vec!["hisat2-rs", "--cp-m", "0", "--cp-i", "", "--ss"],
            vec!["hisat2-rs", "--no-ss"],
        ] {
            assert_eq!(parse_align_args(args).unwrap(), baseline);
        }
    }

    #[test]
    fn checkpoint_compatibility_options_require_argv_values() {
        for option in ["--cp-min", "--cp-ival"] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert_eq!(
                error.message(),
                format!("option {option} requires an argument")
            );
        }
    }

    #[test]
    fn checkpoint_and_sse_compatibility_flags_reject_inline_values() {
        for option in [
            "--tri=",
            "--tri=1",
            "--sse8=",
            "--sse8=1",
            "--no-sse8=",
            "--no-sse8=1",
        ] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            let name = option.trim_start_matches("--").split('=').next().unwrap();
            assert_eq!(
                error.message(),
                format!("option --{name} does not take a value")
            );
        }
    }

    #[test]
    fn resolved_scoring_defaults_and_compatibility_fields_match_cpp() {
        let options = parse_align_args(["hisat2-rs"]).unwrap();

        assert_eq!(options.scoring, Hisat2CliScoring::default());
        assert_eq!(options.match_bonus, options.scoring.match_bonus_value());
        assert_eq!(options.n_penalty, options.scoring.n_penalty());
        assert_eq!(options.score_min_policy, options.scoring.score_min());
        assert_eq!(options.score_min, None);
        assert_eq!(options.n_ceil, None);
        assert_eq!(
            options
                .scoring
                .score_min()
                .function()
                .coefficient()
                .to_bits(),
            (-0.2_f32 as f64).to_bits()
        );
        assert_eq!(
            options.scoring.n_ceil().function().coefficient().to_bits(),
            (0.15_f32 as f64).to_bits()
        );
    }

    #[test]
    fn ignore_quals_and_454_flags_rebuild_cpp_policy_baselines() {
        let ignored = parse_align_args(["hisat2-rs", "--ignore-quals"]).unwrap();
        assert_eq!(
            ignored.scoring.mismatch_model(),
            Hisat2PenaltyModel::Constant
        );
        assert_eq!(ignored.scoring.mismatch_penalty_max(), 6);
        assert_eq!(ignored.scoring.mismatch_penalty_min(), 2);

        for args in [
            ["hisat2-rs", "--ignore-quals", "--mp=8,3"],
            ["hisat2-rs", "--mp=8,3", "--ignore-quals"],
        ] {
            let options = parse_align_args(args).unwrap();
            assert_eq!(
                options.scoring.mismatch_model(),
                Hisat2PenaltyModel::Quality
            );
            assert_eq!(options.scoring.mismatch_penalty_max(), 8);
            assert_eq!(options.scoring.mismatch_penalty_min(), 3);
        }

        for flag in ["--454", "--ion-torrent"] {
            let options = parse_align_args(["hisat2-rs", flag]).unwrap();
            assert_eq!(
                (
                    options.scoring.read_gap_constant(),
                    options.scoring.read_gap_linear(),
                    options.scoring.reference_gap_constant(),
                    options.scoring.reference_gap_linear(),
                ),
                (3, 1, 3, 1),
                "flag={flag}"
            );
        }

        for args in [
            ["hisat2-rs", "--454", "--rdg=9"],
            ["hisat2-rs", "--rdg=9", "--454"],
        ] {
            let options = parse_align_args(args).unwrap();
            assert_eq!(
                (
                    options.scoring.read_gap_constant(),
                    options.scoring.read_gap_linear()
                ),
                (9, 1)
            );
        }
        let explicit = parse_align_args(["hisat2-rs", "--454", "--rdg=9,4"]).unwrap();
        assert_eq!(
            (
                explicit.scoring.read_gap_constant(),
                explicit.scoring.read_gap_linear()
            ),
            (9, 4)
        );
    }

    #[test]
    fn raw_policy_applies_every_pristine_parse_string_state_family() {
        let options = parse_align_args([
            "hisat2-rs",
            "--policy",
            "MMP=C7;SCP=Q,5,2;NP=R;RDG=9;RFG=8,4;MIN=G,2,0.5;NCEIL=S,3,0.25;CANINTRONLEN=L,-7,1.5;NONCANINTRONLEN=G,-6,2;SEED=1,19;IVAL=L,2,0.5;DPS=7;ROUNDS=4",
        ])
        .unwrap();

        assert_eq!(
            options.scoring.mismatch_model(),
            Hisat2PenaltyModel::Constant
        );
        assert_eq!(options.scoring.mismatch_penalty_max(), 7);
        assert_eq!(options.scoring.mismatch_penalty_min(), 7);
        assert_eq!(options.scoring.soft_clip_penalty_max(), 5);
        assert_eq!(options.scoring.soft_clip_penalty_min(), 5);
        assert_eq!(
            options.scoring.n_penalty_model(),
            Hisat2PenaltyModel::RoundedQuality
        );
        assert_eq!(options.scoring.n_penalty(), 1);
        assert_eq!(
            (
                options.scoring.read_gap_constant(),
                options.scoring.read_gap_linear(),
                options.scoring.reference_gap_constant(),
                options.scoring.reference_gap_linear(),
            ),
            (9, 3, 8, 4)
        );
        assert_eq!(
            options.scoring.score_min().function().function_type(),
            SimpleFuncType::Log
        );
        assert_eq!(options.scoring.score_min().function().constant(), 2.0);
        assert_eq!(options.scoring.score_min().function().coefficient(), 0.5);
        assert_eq!(
            options.scoring.n_ceil().function().function_type(),
            SimpleFuncType::Sqrt
        );
        assert_eq!(options.scoring.n_ceil().function().constant(), 3.0);
        assert_eq!(options.scoring.n_ceil().function().coefficient(), 0.25);
        assert_eq!(
            options.scoring.canonical_intron_penalty().function_type(),
            SimpleFuncType::Linear
        );
        assert_eq!(options.scoring.canonical_intron_penalty().constant(), -7.0);
        assert_eq!(
            options
                .scoring
                .noncanonical_intron_penalty()
                .function_type(),
            SimpleFuncType::Log
        );
        assert_eq!(options.seed_policy.fail_streak, 7);
        assert_eq!(options.seed_policy.seed_rounds, 4);
        assert_eq!(options.seed_policy.seed_mms, 1);
        assert_eq!(options.seed_policy.seed_len, 19);
        assert_eq!(
            options.seed_policy.interval.function_type(),
            SimpleFuncType::Linear
        );
        assert_eq!(options.seed_policy.interval.constant(), 2.0);
        assert_eq!(options.seed_policy.interval.coefficient(), 0.5);
    }

    #[test]
    fn raw_policy_order_models_and_source_quirks_match_cpp() {
        let raw_then_cli = parse_align_args(["hisat2-rs", "--policy=MMP=C9", "--mp=5,3"]).unwrap();
        assert_eq!(
            raw_then_cli.scoring.mismatch_model(),
            Hisat2PenaltyModel::Quality
        );
        assert_eq!(raw_then_cli.scoring.mismatch_penalty_max(), 5);
        assert_eq!(raw_then_cli.scoring.mismatch_penalty_min(), 3);

        let cli_then_raw = parse_align_args(["hisat2-rs", "--mp=5,3", "--policy=MMP=C9"]).unwrap();
        assert_eq!(
            cli_then_raw.scoring.mismatch_model(),
            Hisat2PenaltyModel::Constant
        );
        assert_eq!(cli_then_raw.scoring.mismatch_penalty_max(), 9);
        assert_eq!(cli_then_raw.scoring.mismatch_penalty_min(), 9);

        let quirks = parse_align_args([
            "hisat2-rs",
            "--policy=MMP=Q,9,4;MMP=R;NP=C7;NP=Q;MIN=G,2,0.5,-4,9,ignored;NCEIL=L,3,0.25,4,8;RDG=10,6,ignored",
        ])
        .unwrap();
        assert_eq!(
            quirks.scoring.mismatch_model(),
            Hisat2PenaltyModel::RoundedQuality
        );
        assert_eq!(quirks.scoring.mismatch_penalty_max(), 9);
        assert_eq!(quirks.scoring.mismatch_penalty_min(), 4);
        assert_eq!(
            quirks.scoring.n_penalty_model(),
            Hisat2PenaltyModel::Quality
        );
        assert_eq!(quirks.scoring.n_penalty(), 7);
        assert_eq!(quirks.scoring.score_min().function().minimum(), 9.0);
        assert_eq!(quirks.scoring.score_min().function().maximum(), f64::MAX);
        assert_eq!(quirks.scoring.n_ceil().function().minimum(), 8.0);
        assert_eq!(quirks.scoring.n_ceil().function().maximum(), f64::MAX);
        assert_eq!(
            (
                quirks.scoring.read_gap_constant(),
                quirks.scoring.read_gap_linear()
            ),
            (10, 6)
        );
    }

    #[test]
    fn policy_presets_append_late_and_dps_zero_uses_cpp_commit_rule() {
        let preset =
            parse_align_args(["hisat2-rs", "-D99", "--policy=SEEDLEN=7;ROUNDS=9", "-Pfast"])
                .unwrap();
        assert_eq!(preset.seed_policy.fail_streak, 10);
        assert_eq!(preset.seed_policy.seed_rounds, 2);
        assert_eq!(preset.seed_policy.seed_len, 22);
        assert_eq!(preset.seed_policy.interval.constant(), 0.0);
        assert_eq!(preset.seed_policy.interval.coefficient(), 2.5);

        let zero = parse_align_args(["hisat2-rs", "--policy=DPS=9;DPS=0;ROUNDS=0"]).unwrap();
        assert_eq!(zero.seed_policy.fail_streak, 15);
        assert_eq!(zero.seed_policy.seed_rounds, 0);
    }

    #[test]
    fn policy_diagnostics_include_the_complete_cpp_policy_and_setting_number() {
        let unknown = parse_align_args(["hisat2-rs", "--policy=BOGUS=1"]).unwrap_err();
        assert_eq!(
            unknown.render_stderr(),
            "Unexpected alignment policy setting 'BOGUS'\nPolicy: 'SEED=0,22;DPS=15;ROUNDS=2;IVAL=S,1,1.15;BOGUS=1'\n"
        );

        let empty_setting = parse_align_args(["hisat2-rs", "--policy=MA=1;;NP=C2"]).unwrap_err();
        assert!(empty_setting.message().contains("setting 6"));
        assert!(
            empty_setting
                .render_stderr()
                .contains("SEED=0,22;DPS=15;ROUNDS=2;IVAL=S,1,1.15;MA=1;;NP=C2")
        );

        let empty = parse_align_args(["hisat2-rs", "--policy="]).unwrap();
        assert_eq!(empty.scoring, Hisat2CliScoring::default());
        assert_eq!(empty.seed_policy, SeedAlignmentPolicy::default());

        assert!(
            parse_align_args(["hisat2-rs", "--policy"])
                .unwrap_err()
                .message()
                .contains("requires an argument")
        );
        for option in ["--ignore-quals=true", "--454=1", "--ion-torrent="] {
            assert!(
                parse_align_args(["hisat2-rs", option])
                    .unwrap_err()
                    .message()
                    .contains("does not take a value")
            );
        }
        assert_eq!(
            parse_align_args(["hisat2-rs", "--gbar=4"])
                .unwrap()
                .scoring
                .gap_barrier(),
            4
        );
    }

    #[test]
    fn parses_complete_core_scoring_into_one_resolved_object() {
        let options = parse_align_args([
            "hisat2-rs",
            "--ma=-9",
            "--mp=8,3",
            "--sp=4,2",
            "--np=5",
            "--rdg=7,4",
            "--rfg=9,6",
            "--score-min=S,1,0.25",
            "--n-ceil=G,2,0.5",
        ])
        .unwrap();

        assert_eq!(options.scoring.match_bonus_value(), -9);
        assert_eq!(
            options.scoring.mismatch_model(),
            Hisat2PenaltyModel::Quality
        );
        assert_eq!(options.scoring.mismatch_penalty_max(), 8);
        assert_eq!(options.scoring.mismatch_penalty_min(), 3);
        // aligner_seed_policy.cpp reads both SCP values from ctoks[1].
        assert_eq!(options.scoring.soft_clip_penalty_max(), 4);
        assert_eq!(options.scoring.soft_clip_penalty_min(), 4);
        assert_eq!(
            options.scoring.n_penalty_model(),
            Hisat2PenaltyModel::Constant
        );
        assert_eq!(options.scoring.n_penalty(), 5);
        assert_eq!(
            (
                options.scoring.read_gap_constant(),
                options.scoring.read_gap_linear()
            ),
            (7, 4)
        );
        assert_eq!(
            (
                options.scoring.reference_gap_constant(),
                options.scoring.reference_gap_linear()
            ),
            (9, 6)
        );
        assert_eq!(
            options.scoring.score_min().function().function_type(),
            SimpleFuncType::Sqrt
        );
        assert_eq!(options.scoring.score_min().function().constant(), 1.0);
        assert_eq!(options.scoring.score_min().function().coefficient(), 0.25);
        assert_eq!(
            options.scoring.n_ceil().function().function_type(),
            SimpleFuncType::Log
        );
        assert_eq!(options.scoring.n_ceil().function().constant(), 2.0);
        assert_eq!(options.scoring.n_ceil().function().coefficient(), 0.5);

        assert_eq!(options.match_bonus, -9);
        assert_eq!(options.n_penalty, 5);
        assert_eq!(options.score_min_policy, options.scoring.score_min());
        assert_eq!(options.score_min.as_deref(), Some("S,1,0.25"));
        assert_eq!(options.n_ceil.as_deref(), Some("G,2,0.5"));
    }

    #[test]
    fn end_to_end_positive_match_bonus_is_finalized_to_zero() {
        for value in ["1", "7suffix", "2147483648"] {
            let options = parse_align_args(["hisat2-rs", "--ma", value]).unwrap();
            assert_eq!(options.scoring.match_bonus_value(), 0, "value={value}");
            assert_eq!(options.match_bonus, 0, "value={value}");
            assert!(options.ignored_end_to_end_match_bonus, "value={value}");
        }

        let failed_stream = parse_align_args(["hisat2-rs", "--ma=-3", "--ma=not-an-int"]).unwrap();
        assert_eq!(failed_stream.scoring.match_bonus_value(), 0);
        assert!(!failed_stream.ignored_end_to_end_match_bonus);

        let negative_overflow = parse_align_args(["hisat2-rs", "--ma=-2147483649"]).unwrap();
        assert_eq!(negative_overflow.scoring.match_bonus_value(), i32::MIN);
        assert!(!negative_overflow.ignored_end_to_end_match_bonus);
    }

    #[test]
    fn ignored_end_to_end_match_bonus_tracks_the_final_argv_value() {
        let positive_then_negative = parse_align_args(["hisat2-rs", "--ma=3", "--ma=-2"]).unwrap();
        assert_eq!(positive_then_negative.scoring.match_bonus_value(), -2);
        assert!(!positive_then_negative.ignored_end_to_end_match_bonus);

        let negative_then_positive = parse_align_args(["hisat2-rs", "--ma=-2", "--ma=3"]).unwrap();
        assert_eq!(negative_then_positive.scoring.match_bonus_value(), 0);
        assert!(negative_then_positive.ignored_end_to_end_match_bonus);
    }

    #[test]
    fn transcriptome_cli_defaults_match_pristine_cpp() {
        let options = parse_align_args(["hisat2-rs"]).unwrap();
        let policy = options.transcriptome_policy;

        assert_eq!(policy.min_intron_len(), HISAT2_DEFAULT_MIN_INTRON_LEN);
        assert_eq!(policy.max_intron_len(), HISAT2_DEFAULT_MAX_INTRON_LEN);
        assert_eq!(policy.min_anchor_len(), DEFAULT_MIN_ANCHOR_LEN);
        assert_eq!(
            policy.min_anchor_len_noncanonical(),
            DEFAULT_MIN_ANCHOR_LEN_NONCANONICAL
        );
        assert!(!policy.no_spliced_alignment());
        assert!(!policy.transcriptome_mapping_only());
        assert!(!policy.transcriptome_assembly());
        assert!(!policy.xs_only());
        assert!(!policy.avoid_pseudogene());
        assert_eq!(options.rna_strandness, RnaStrandness::Unknown);
        assert!(!options.omit_sec_seq);
        assert!(!options.splicesite_db_only);
    }

    #[test]
    fn parses_transcriptome_scoring_into_the_resolved_scoring_policy() {
        let options = parse_align_args([
            "hisat2-rs",
            "--pen-cansplice=3suffix",
            "--pen-noncansplice=not-an-int",
            "--pen-conflict",
            "7tail",
            "--pen-canintronlen=L,-7.5suffix,0.5tail,ignored",
            "--pen-noncanintronlen",
            "S,-6,1.5",
        ])
        .unwrap();

        assert_eq!(options.scoring.canonical_splice_penalty_value(), 3);
        assert_eq!(options.scoring.noncanonical_splice_penalty_value(), 0);
        assert_eq!(options.scoring.conflicting_splice_penalty_value(), 7);

        let canonical = options.scoring.canonical_intron_penalty();
        assert_eq!(canonical.function_type(), SimpleFuncType::Linear);
        assert_eq!(canonical.constant(), -7.5);
        assert_eq!(canonical.coefficient(), 0.5);
        assert_eq!(canonical.minimum(), -f64::MAX);
        assert_eq!(canonical.maximum(), f64::MAX);

        let noncanonical = options.scoring.noncanonical_intron_penalty();
        assert_eq!(noncanonical.function_type(), SimpleFuncType::Sqrt);
        assert_eq!(noncanonical.constant(), -6.0);
        assert_eq!(noncanonical.coefficient(), 1.5);
    }

    #[test]
    fn intron_function_repetition_and_cpp_tokenization_match_pristine() {
        let options = parse_align_args([
            "hisat2-rs",
            "--pen-intronlen=G,-8,1",
            "--pen-canintronlen=L,,2",
            "--pen-noncanintronlen=G,-9,3,ignored,ignored",
        ])
        .unwrap();

        let canonical = options.scoring.canonical_intron_penalty();
        assert_eq!(canonical.function_type(), SimpleFuncType::Linear);
        // tokenize() collapses the repeated comma, so 2 becomes the constant.
        assert_eq!(canonical.constant(), 2.0);
        assert_eq!(canonical.coefficient(), 1.0);

        let noncanonical = options.scoring.noncanonical_intron_penalty();
        assert_eq!(noncanonical.function_type(), SimpleFuncType::Log);
        assert_eq!(noncanonical.constant(), -9.0);
        assert_eq!(noncanonical.coefficient(), 3.0);
    }

    #[test]
    fn intron_function_double_stream_boundaries_match_pristine_libstdcxx() {
        let options = parse_align_args([
            "hisat2-rs",
            "--pen-canintronlen=G,1e999,-1e999",
            "--pen-noncanintronlen=G,1e,not-a-number",
        ])
        .unwrap();

        let canonical = options.scoring.canonical_intron_penalty();
        assert_eq!(canonical.constant(), f64::MAX);
        assert_eq!(canonical.coefficient(), -f64::MAX);

        let noncanonical = options.scoring.noncanonical_intron_penalty();
        assert_eq!(noncanonical.constant(), 0.0);
        assert_eq!(noncanonical.coefficient(), 0.0);
    }

    #[test]
    fn dta_finalization_is_order_independent_and_sets_cpp_anchors() {
        for args in [
            ["hisat2-rs", "--pen-noncanintronlen=C,0,0", "--dta"],
            ["hisat2-rs", "--dta", "--pen-noncanintronlen=C,0,0"],
        ] {
            let options = parse_align_args(args).unwrap();
            let noncanonical = options.scoring.noncanonical_intron_penalty();
            assert_eq!(noncanonical.function_type(), SimpleFuncType::Log);
            assert_eq!(noncanonical.constant(), -8.0);
            assert_eq!(noncanonical.coefficient(), 2.0);
            assert!(options.transcriptome_policy.transcriptome_assembly());
            assert_eq!(
                options.transcriptome_policy.min_anchor_len(),
                crate::transcriptome_policy::ASSEMBLY_MIN_ANCHOR_LEN
            );
            assert_eq!(
                options.transcriptome_policy.min_anchor_len_noncanonical(),
                crate::transcriptome_policy::ASSEMBLY_MIN_ANCHOR_LEN_NONCANONICAL
            );
            assert!(!options.transcriptome_policy.xs_only());
        }

        let cufflinks = parse_align_args(["hisat2-rs", "--dta-cufflinks", "--dta"]).unwrap();
        assert!(cufflinks.transcriptome_policy.transcriptome_assembly());
        assert!(cufflinks.transcriptome_policy.xs_only());
    }

    #[test]
    fn resolves_transcriptome_policy_rna_and_sam_flags() {
        let options = parse_align_args([
            "hisat2-rs",
            "--min-intronlen=25",
            "--max-intronlen=600000",
            "--no-spliced-alignment",
            "--avoid-pseudogene",
            "--tmo",
            "--rna-strandness=FR",
            "--splicesite-db-only",
            "--secondary",
            "--omit-sec-seq",
        ])
        .unwrap();
        let policy = options.transcriptome_policy;

        assert_eq!(policy.min_intron_len(), 25);
        assert_eq!(policy.max_intron_len(), 600_000);
        assert!(policy.no_spliced_alignment());
        assert!(policy.transcriptome_mapping_only());
        assert!(!policy.transcriptome_assembly());
        assert!(policy.avoid_pseudogene());
        assert_eq!(options.rna_strandness, RnaStrandness::FR);
        assert!(options.splicesite_db_only);
        assert!(options.omit_sec_seq);
        assert!(options.report_secondary);

        let alias = parse_align_args([
            "hisat2-rs",
            "--transcriptome-mapping-only",
            "--downstream-transcriptome-assembly",
            "--sam-omit-sec-seq",
        ])
        .unwrap();
        assert!(alias.transcriptome_policy.transcriptome_mapping_only());
        assert!(alias.transcriptome_policy.transcriptome_assembly());
        assert!(alias.omit_sec_seq);
    }

    #[test]
    fn transcriptome_long_option_prefixes_match_getopt_long() {
        let options = parse_align_args([
            "hisat2-rs",
            "--pen-cans=1",
            "--pen-noncans=2",
            "--pen-co=3",
            "--pen-cani=G,-7,1",
            "--pen-noncani=G,-6,1",
            "--rn=RF",
            "--tra",
            "--spl",
            "--sam-o",
        ])
        .unwrap();

        assert_eq!(options.scoring.canonical_splice_penalty_value(), 1);
        assert_eq!(options.scoring.noncanonical_splice_penalty_value(), 2);
        assert_eq!(options.scoring.conflicting_splice_penalty_value(), 3);
        assert_eq!(options.rna_strandness, RnaStrandness::RF);
        assert!(options.transcriptome_policy.transcriptome_mapping_only());
        assert!(options.splicesite_db_only);
        assert!(options.omit_sec_seq);

        assert!(parse_align_args(["hisat2-rs", "--pen-can=1"]).is_err());
        assert!(parse_align_args(["hisat2-rs", "--pen-noncan=1"]).is_err());
    }

    #[test]
    fn rejects_defined_transcriptome_cli_errors() {
        let invalid_strand = parse_align_args(["hisat2-rs", "--rna-strandness=fr"]).unwrap_err();
        assert_eq!(invalid_strand.message(), "should be one of F, R, FR, or RF");

        for option in [
            "--pen-cansplice",
            "--pen-noncansplice",
            "--pen-conflictsplice",
            "--pen-canintronlen",
            "--pen-noncanintronlen",
            "--rna-strandness",
        ] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert!(error.message().contains("requires an argument"));
        }

        for option in [
            "--tmo=true",
            "--dta=false",
            "--dta-cufflinks=",
            "--splicesite-db-only=true",
            "--omit-sec-seq=false",
            "--sam-omit-sec-seq=",
        ] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert!(error.message().contains("does not take a value"));
        }

        let negative = parse_align_args(["hisat2-rs", "--pen-cansplice=-1"]).unwrap_err();
        assert_eq!(negative.message(), "--pen-cansplice arg must be at least 0");

        let empty_function = parse_align_args(["hisat2-rs", "--pen-canintronlen="]).unwrap_err();
        assert!(empty_function.message().contains("setting 5"));
        assert!(empty_function.message().contains("bisected by = sign"));
    }

    #[test]
    fn repeated_partial_scoring_settings_follow_cpp_policy_order() {
        let mismatch_missing_min = parse_align_args(["hisat2-rs", "--mp=8,4", "--mp=5"]).unwrap();
        assert_eq!(mismatch_missing_min.scoring.mismatch_penalty_max(), 5);
        assert_eq!(mismatch_missing_min.scoring.mismatch_penalty_min(), 2);

        let mismatch_failed_stream =
            parse_align_args(["hisat2-rs", "--mp=8,4", "--mp=5,not-an-int"]).unwrap();
        assert_eq!(mismatch_failed_stream.scoring.mismatch_penalty_max(), 5);
        assert_eq!(mismatch_failed_stream.scoring.mismatch_penalty_min(), 0);

        let mismatch_empty = parse_align_args(["hisat2-rs", "--mp=8,4", "--mp="]).unwrap();
        assert_eq!(mismatch_empty.scoring.mismatch_penalty_max(), 6);
        assert_eq!(mismatch_empty.scoring.mismatch_penalty_min(), 2);

        let gaps = parse_align_args([
            "hisat2-rs",
            "--rdg=7,4",
            "--rdg=9",
            "--rfg=11,6",
            "--rfg=not-an-int,not-an-int",
        ])
        .unwrap();
        assert_eq!(gaps.scoring.read_gap_constant(), 9);
        assert_eq!(gaps.scoring.read_gap_linear(), 3);
        assert_eq!(gaps.scoring.reference_gap_constant(), 0);
        assert_eq!(gaps.scoring.reference_gap_linear(), 0);

        let functions = parse_align_args([
            "hisat2-rs",
            "--score-min=L,1,0.25",
            "--score-min=G,2",
            "--n-ceil=L,3,0.5",
            "--n-ceil=G,4",
        ])
        .unwrap();
        assert_eq!(functions.scoring.score_min().function().constant(), 2.0);
        assert_eq!(functions.scoring.score_min().function().coefficient(), 0.25);
        assert_eq!(functions.scoring.n_ceil().function().constant(), 4.0);
        assert_eq!(functions.scoring.n_ceil().function().coefficient(), 0.5);
        assert_eq!(functions.score_min.as_deref(), Some("G,2,0.25"));
        assert_eq!(functions.n_ceil.as_deref(), Some("G,4,0.5"));

        let empty_n_ceil =
            parse_align_args(["hisat2-rs", "--n-ceil=L,3,0.5", "--n-ceil="]).unwrap();
        assert_eq!(
            empty_n_ceil.scoring.n_ceil().function().function_type(),
            SimpleFuncType::Constant
        );
        assert_eq!(empty_n_ceil.scoring.n_ceil().function().constant(), 3.0);
        assert_eq!(empty_n_ceil.scoring.n_ceil().function().coefficient(), 0.5);
    }

    #[test]
    fn softclip_argument_and_no_softclip_order_match_cpp_policy() {
        let source_bug = parse_align_args(["hisat2-rs", "--sp=5,2"]).unwrap();
        assert_eq!(source_bug.scoring.soft_clip_penalty_max(), 5);
        assert_eq!(source_bug.scoring.soft_clip_penalty_min(), 5);

        let enabled_last =
            parse_align_args(["hisat2-rs", "--no-softclip", "--sp=3,ignored"]).unwrap();
        assert_eq!(enabled_last.scoring.soft_clip_penalty_max(), 3);
        assert_eq!(enabled_last.scoring.soft_clip_penalty_min(), 3);

        let disabled_last = parse_align_args(["hisat2-rs", "--sp=3,1", "--no-softclip"]).unwrap();
        assert_eq!(disabled_last.scoring.soft_clip_penalty_max(), i32::MAX);
        assert_eq!(disabled_last.scoring.soft_clip_penalty_min(), i32::MAX);

        let empty_retains_previous = parse_align_args(["hisat2-rs", "--sp=5", "--sp="]).unwrap();
        assert_eq!(empty_retains_previous.scoring.soft_clip_penalty_max(), 5);
        assert_eq!(empty_retains_previous.scoring.soft_clip_penalty_min(), 5);
    }

    #[test]
    fn core_scoring_i32_stream_boundaries_match_cpp() {
        let options = parse_align_args([
            "hisat2-rs",
            "--mp=2147483648,-2147483649",
            "--sp=2147483648,-7",
            "--np=-2147483649",
            "--rdg=2147483648,-2147483649",
            "--rfg=-2147483649,2147483648",
        ])
        .unwrap();

        assert_eq!(options.scoring.mismatch_penalty_max(), i32::MAX);
        assert_eq!(options.scoring.mismatch_penalty_min(), i32::MIN);
        assert_eq!(options.scoring.soft_clip_penalty_max(), i32::MAX);
        assert_eq!(options.scoring.soft_clip_penalty_min(), i32::MAX);
        assert_eq!(options.scoring.n_penalty(), i32::MIN);
        assert_eq!(options.scoring.read_gap_constant(), i32::MAX);
        assert_eq!(options.scoring.read_gap_linear(), i32::MIN);
        assert_eq!(options.scoring.reference_gap_constant(), i32::MIN);
        assert_eq!(options.scoring.reference_gap_linear(), i32::MAX);
    }

    #[test]
    fn failed_alignment_policy_integer_streams_zero_the_cpp_targets() {
        let scoring = parse_align_args([
            "hisat2-rs",
            "--policy",
            concat!(
                "MA=-5;MA=junk;MMP=C9;MMP=Cjunk;NP=C7;NP=Cjunk;",
                "RDG=8,2;RDG=junk,junk;RFG=9,4;RFG=junk,junk",
            ),
        ])
        .unwrap();
        assert_eq!(scoring.scoring.match_bonus_value(), 0);
        assert_eq!(scoring.scoring.mismatch_penalty_max(), 0);
        assert_eq!(scoring.scoring.mismatch_penalty_min(), 0);
        assert_eq!(scoring.scoring.n_penalty(), 0);
        assert_eq!(scoring.scoring.read_gap_constant(), 0);
        assert_eq!(scoring.scoring.read_gap_linear(), 0);
        assert_eq!(scoring.scoring.reference_gap_constant(), 0);
        assert_eq!(scoring.scoring.reference_gap_linear(), 0);

        let seed = parse_align_args([
            "hisat2-rs",
            "--policy",
            concat!(
                "SEED=1,19;SEED=junk,19;SEEDLEN=17;SEEDLEN=junk;",
                "DPS=9;DPS=junk;ROUNDS=4;ROUNDS=junk",
            ),
        ])
        .unwrap();
        assert_eq!(seed.seed_policy.seed_mms, -1);
        assert_eq!(seed.seed_policy.seed_len, 0);
        assert_eq!(seed.seed_policy.fail_streak, 15);
        assert_eq!(seed.seed_policy.seed_rounds, 0);
        assert_eq!(
            seed.seed_mismatch_adjustment,
            Some(SeedMismatchAdjustment {
                original_mms: 0,
                seed_len: 0,
                effective_mms: -1,
            })
        );

        let seed_rhs =
            parse_align_args(["hisat2-rs", "--policy", "SEED=1,19;SEED=1,junk"]).unwrap();
        assert_eq!(seed_rhs.seed_policy.seed_mms, -1);
        assert_eq!(seed_rhs.seed_policy.seed_len, 0);
    }

    #[test]
    fn failed_scoring_streams_trigger_cpp_validation_after_zeroing() {
        let mismatch = parse_align_args(["hisat2-rs", "--policy", "MMP=Q,junk,4"])
            .expect_err("zero maximum must be validated against minimum four");
        assert_eq!(
            mismatch.render_stderr(),
            "Error: Maximum mismatch penalty (0) is less than minimum penalty (4\n"
        );

        let softclip = parse_align_args(["hisat2-rs", "--policy", "SCP=Q,junk"])
            .expect_err("zero soft-clip minimum must fail the positive check");
        assert_eq!(
            softclip.render_stderr(),
            "min (0) should be greater than 0\n"
        );
    }

    #[test]
    fn one_token_policy_diagnostics_use_the_cpp_singular_form() {
        for raw_policy in ["SEEDLEN=22,23", "DPS=1,2", "ROUNDS=1,2"] {
            let error = parse_align_args(["hisat2-rs", "--policy", raw_policy]).unwrap_err();
            assert!(
                error
                    .render_stderr()
                    .contains("RHS must have 1 token, had 2")
            );
            assert!(!error.render_stderr().contains("1 tokens"));
        }
    }

    #[test]
    fn rejects_defined_core_scoring_policy_errors() {
        for (args, expected) in [
            (
                vec!["hisat2-rs", "--mp=1,2,3"],
                "expected 1 or 2 comma-separated arguments to --mp",
            ),
            (
                vec!["hisat2-rs", "--mp=2,3"],
                "maximum mismatch penalty (2) is less than minimum penalty (3)",
            ),
            (
                vec!["hisat2-rs", "--sp=1,2,3"],
                "expected 1 or 2 comma-separated arguments to --sp",
            ),
            (
                vec!["hisat2-rs", "--sp=0"],
                "min (0) should be greater than 0",
            ),
            (vec!["hisat2-rs", "--rdg="], "must be bisected by = sign"),
            (
                vec!["hisat2-rs", "--rfg=5,,3"],
                "token 2 on RHS had length=0",
            ),
        ] {
            let error = parse_align_args(args).unwrap_err();
            assert!(error.message().contains(expected), "error={error}");
        }

        let no_softclip_value = parse_align_args(["hisat2-rs", "--no-softclip=true"]).unwrap_err();
        assert_eq!(
            no_softclip_value.message(),
            "option --no-softclip does not take a value"
        );

        for option in ["--ma", "--mp", "--sp", "--np", "--rdg", "--rfg"] {
            let error = parse_align_args(["hisat2-rs", option]).unwrap_err();
            assert_eq!(
                error.message(),
                format!("option {option} requires an argument"),
                "option={option}"
            );
        }
    }

    #[test]
    fn score_min_policy_uses_end_to_end_defaults_then_cxx_argument_order() {
        let partial = parse_align_args(["hisat2-rs", "--score-min", "L,3"]).unwrap();
        assert_eq!(
            partial.score_min_policy.function().function_type(),
            SimpleFuncType::Linear
        );
        assert_eq!(partial.score_min_policy.function().constant(), 3.0);
        assert_eq!(
            partial.score_min_policy.function().coefficient().to_bits(),
            Hisat2ScoreMin::Default.function().coefficient().to_bits()
        );

        let repeated =
            parse_align_args(["hisat2-rs", "--score-min", "L,1,2", "--score-min", "G,3"]).unwrap();
        assert_eq!(repeated.score_min.as_deref(), Some("G,3,2"));
        assert_eq!(
            repeated.score_min_policy.function().function_type(),
            SimpleFuncType::Log
        );
        assert_eq!(repeated.score_min_policy.function().constant(), 3.0);
        assert_eq!(repeated.score_min_policy.function().coefficient(), 2.0);

        let alias = parse_align_args(["hisat2-rs", "--min-score", "G,3,2"]).unwrap();
        assert_eq!(alias.score_min_policy, repeated.score_min_policy);
        assert_eq!(alias.score_min.as_deref(), Some("G,3,2"));
    }

    #[test]
    fn parses_n_ceil_inline_separated_and_repeated_values() {
        let options = parse_align_args([
            "hisat2-rs",
            "--n-ceil",
            "2",
            "--n-ceil=L,1",
            "--n-ceil",
            "G,0,1",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();

        assert_eq!(options.n_ceil.as_deref(), Some("G,0,1"));
        options.validate().unwrap();
    }

    #[test]
    fn parses_np_inline_separated_and_repeated_values() {
        let options = parse_align_args([
            "hisat2-rs",
            "--np",
            "3",
            "--np=5suffix",
            "--np",
            "7",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap();

        assert_eq!(options.n_penalty, 7);
        options.validate().unwrap();
    }

    #[test]
    fn np_preserves_cxx_stream_extraction_semantics() {
        assert_eq!(
            parse_align_args(["hisat2-rs", "--np="]).unwrap().n_penalty,
            0
        );
        assert_eq!(
            parse_align_args(["hisat2-rs", "--np=9", "--np=not-an-int"])
                .unwrap()
                .n_penalty,
            0
        );
        assert_eq!(
            parse_align_args(["hisat2-rs", "--np=2147483648"])
                .unwrap()
                .n_penalty,
            i32::MAX
        );
        assert_eq!(
            parse_align_args(["hisat2-rs", "--np=-2147483649"])
                .unwrap()
                .n_penalty,
            i32::MIN
        );
        assert_eq!(
            parse_align_args(["hisat2-rs", "--np=7,"])
                .unwrap()
                .n_penalty,
            7
        );
    }

    #[test]
    fn np_rejects_cxx_policy_token_count_errors() {
        for value in [",7", "7,8"] {
            let error = parse_align_args(["hisat2-rs", "--np", value]).unwrap_err();
            assert!(error.message().contains("RHS must have 1 token"));
        }
        let empty = parse_align_args(["hisat2-rs", "--np", "7,,8"]).unwrap_err();
        assert!(empty.message().contains("token 2 on RHS had length=0"));
    }

    #[test]
    fn np_requires_an_argument() {
        let error = parse_align_args(["hisat2-rs", "--np"]).unwrap_err();
        assert_eq!(error.message(), "option --np requires an argument");
    }

    #[test]
    fn rejects_invalid_n_ceil_values() {
        let bad_type = parse_align_args(["hisat2-rs", "--n-ceil", "Q,0,1"]).unwrap_err();
        assert!(bad_type.message().contains("bad function type 'Q'"));

        let bad_number = parse_align_args(["hisat2-rs", "--n-ceil", "L,nope,1"]).unwrap();
        assert_eq!(bad_number.scoring.n_ceil().function().constant(), 0.0);
        assert_eq!(bad_number.scoring.n_ceil().function().coefficient(), 1.0);

        let too_many = parse_align_args(["hisat2-rs", "--n-ceil", "L,0,1,2"]).unwrap_err();
        assert!(too_many.message().contains("expected 3 or fewer"));
    }

    #[test]
    fn n_ceil_requires_an_argument() {
        let error = parse_align_args(["hisat2-rs", "--n-ceil"]).unwrap_err();
        assert_eq!(error.message(), "option --n-ceil requires an argument");
    }

    #[test]
    fn rejects_mismatched_paired_lists() {
        let options =
            parse_align_args(["hisat2-rs", "-x", "idx", "-1", "a.fq,b.fq", "-2", "c.fq"]).unwrap();

        let error = options.validate().unwrap_err();
        assert!(error.message().contains("different lengths"));
    }

    #[test]
    fn rejects_missing_index() {
        let options = parse_align_args(["hisat2-rs", "-U", "reads.fq"]).unwrap();

        let error = options.validate().unwrap_err();
        assert!(error.message().contains("missing required index"));
    }

    #[test]
    fn rejects_unsupported_option() {
        let error = parse_align_args(["hisat2-rs", "--unsupported-option"]).unwrap_err();

        assert_eq!(error.message(), "unsupported option: --unsupported-option");
    }

    #[test]
    fn parses_cpp_metrics_controls_and_repeated_file_last_wins() {
        let parsed = parse_align_args([
            "hisat2-rs",
            "--met=7",
            "--metrics-file=first.tsv",
            "--met-file",
            "second.tsv",
            "--metrics-stderr",
            "--metrics-per-read",
        ])
        .unwrap();
        assert_eq!(parsed.metrics_interval, 7);
        assert_eq!(parsed.metrics_file.as_deref(), Some("second.tsv"));
        assert!(parsed.metrics_stderr);
        assert!(parsed.metrics_per_read);
    }

    #[test]
    fn metrics_controls_use_cpp_defaults_and_positive_interval() {
        let defaults = parse_align_args(["hisat2-rs"]).unwrap();
        assert_eq!(defaults.metrics_interval, 1);
        assert_eq!(defaults.metrics_file, None);
        assert!(!defaults.metrics_stderr);
        assert!(!defaults.metrics_per_read);

        for value in ["", "0", "-1", "2147483648"] {
            assert!(parse_align_args(["hisat2-rs", &format!("--met={value}")]).is_err());
        }
    }

    #[test]
    fn accepts_cxx_score_min_function_values_previously_blocked_by_the_boundary() {
        for score_min in ["L,1,0", "L,-300,0.0", "L,0,-.2", "C,-300,0"] {
            let options = parse_align_args([
                "hisat2-rs",
                "--score-min",
                score_min,
                "-x",
                "idx",
                "-U",
                "reads.fq",
            ])
            .unwrap();

            options.validate().unwrap();
        }
    }

    #[test]
    fn rejects_invalid_cxx_score_min_function_fields() {
        let bad_type = parse_align_args([
            "hisat2-rs",
            "--score-min",
            "Q,0,1",
            "-x",
            "idx",
            "-U",
            "reads.fq",
        ])
        .unwrap_err();
        assert!(bad_type.message().contains("bad function type 'Q'"));

        for (score_min, constant, coefficient) in [("L,nope,1", 0.0, 1.0), ("L,0,nope", 0.0, 0.0)] {
            let options = parse_align_args([
                "hisat2-rs",
                "--score-min",
                score_min,
                "-x",
                "idx",
                "-U",
                "reads.fq",
            ])
            .unwrap();
            assert_eq!(options.scoring.score_min().function().constant(), constant);
            assert_eq!(
                options.scoring.score_min().function().coefficient(),
                coefficient
            );
        }
    }

    #[test]
    fn read_lists_follow_cpp_tokenize_delimiter_folding() {
        let options = parse_align_args([
            "hisat2-rs",
            "-x",
            "idx",
            "-U",
            "a.fq,,b.fq,,",
            "-1",
            ",,left.fq",
            "-2",
            ",,right.fq",
        ])
        .unwrap();

        assert_eq!(options.unpaired, ["a.fq", "b.fq"]);
        assert_eq!(options.mate1, ["", "left.fq"]);
        assert_eq!(options.mate2, ["", "right.fq"]);
    }

    #[test]
    fn upto_follows_cpp_strtol_prefix_and_int_range() {
        for option in ["-u", "--upto", "--qupto"] {
            let options = parse_align_args(["hisat2-rs", option, "  +23tail"]).unwrap();
            assert_eq!(options.upto, Some(23), "option={option}");

            for value in ["0", "-1", "2147483648", "not-an-int", ""] {
                let error = parse_align_args(["hisat2-rs", option, value]).unwrap_err();
                assert_eq!(
                    error.message(),
                    "-u/--qupto arg must be at least 1",
                    "option={option} value={value:?}"
                );
            }
        }
    }

    #[test]
    fn seed_policy_defaults_and_cli_assignment_order_match_cpp_policy_string() {
        let defaults = parse_align_args(["hisat2-rs"]).unwrap();
        assert_eq!(defaults.seed_policy.fail_streak, 15);
        assert_eq!(defaults.seed_policy.seed_rounds, 2);
        assert_eq!(defaults.seed_policy.seed_mms, 0);
        assert_eq!(defaults.seed_policy.seed_len, 22);
        assert_eq!(
            defaults.seed_policy.interval.function_type(),
            SimpleFuncType::Sqrt
        );
        assert_eq!(defaults.seed_policy.interval.constant(), 1.0);
        assert_eq!(defaults.seed_policy.interval.coefficient(), 1.15);

        let n_resets_len =
            parse_align_args(["hisat2-rs", "-D0", "-R0", "-L19", "-N1", "-i", "L,2,0.5"]).unwrap();
        assert_eq!(n_resets_len.seed_policy.fail_streak, 15);
        assert_eq!(n_resets_len.seed_policy.seed_rounds, 0);
        assert_eq!(n_resets_len.seed_policy.seed_mms, 1);
        assert_eq!(n_resets_len.seed_policy.seed_len, 22);
        assert_eq!(
            n_resets_len.seed_policy.interval.function_type(),
            SimpleFuncType::Linear
        );
        assert_eq!(n_resets_len.seed_policy.interval.constant(), 2.0);
        assert_eq!(n_resets_len.seed_policy.interval.coefficient(), 0.5);

        let len_after_n = parse_align_args(["hisat2-rs", "-N1", "-L19"]).unwrap();
        assert_eq!(len_after_n.seed_policy.seed_mms, 1);
        assert_eq!(len_after_n.seed_policy.seed_len, 19);
    }

    #[test]
    fn specified_seed_presets_follow_cli_policy_and_last_preset_wins() {
        for args in [
            ["hisat2-rs", "--fast", "-D99", "-L7"],
            ["hisat2-rs", "-D99", "-L7", "--fast"],
        ] {
            let options = parse_align_args(args).unwrap();
            assert_eq!(options.seed_policy.fail_streak, 10);
            assert_eq!(options.seed_policy.seed_rounds, 2);
            assert_eq!(options.seed_policy.seed_mms, 0);
            assert_eq!(options.seed_policy.seed_len, 22);
            assert_eq!(options.seed_policy.interval.constant(), 0.0);
            assert_eq!(options.seed_policy.interval.coefficient(), 2.5);
            assert!(!options.use_repeat_index);
        }

        let last = parse_align_args(["hisat2-rs", "--fast", "--very-fast"]).unwrap();
        assert_eq!(last.seed_policy.fail_streak, 5);
        assert_eq!(last.seed_policy.seed_rounds, 1);
        assert_eq!(last.seed_policy.seed_len, 22);
    }

    #[test]
    fn direction_random_and_anchor_controls_parse_without_being_dropped() {
        let options = parse_align_args([
            "hisat2-rs",
            "--nofw",
            "--norc",
            "--seed=17tail",
            "--nondeterministic",
            "--no-anchorstop",
        ])
        .unwrap();

        assert!(options.nofw);
        assert!(options.norc);
        assert_eq!(options.random_seed, 17);
        assert!(options.non_deterministic);
        assert!(!options.anchor_stop);
    }

    #[test]
    fn pristine_reachable_mode_and_dp_preset_boundaries_are_explicit() {
        let end_to_end = parse_align_args(["hisat2-rs", "--end-to-end"]).unwrap();
        assert!(!end_to_end.local_align);

        assert_eq!(
            parse_align_args(["hisat2-rs", "--local"])
                .unwrap_err()
                .message(),
            "unsupported option: --local"
        );
        let sensitive = parse_align_args(["hisat2-rs", "--sensitive"]).unwrap();
        assert_eq!(sensitive.bowtie2_dp, 1);
        assert_eq!(sensitive.align.khits, Some(10));
        assert_eq!(sensitive.score_min_policy.to_cli_value(), "L,0,-0.5");

        let very_sensitive = parse_align_args(["hisat2-rs", "--very-sensitive"]).unwrap();
        assert_eq!(very_sensitive.bowtie2_dp, 2);
        assert_eq!(very_sensitive.align.khits, Some(30));
        assert_eq!(very_sensitive.score_min_policy.to_cli_value(), "L,0,-1");
        assert_eq!(
            parse_align_args(["hisat2-rs", "--bowtie2-dp", "2"])
                .unwrap()
                .bowtie2_dp,
            2
        );
    }

    #[test]
    fn sensitive_very_sensitive_and_gbar_follow_pristine_post_policy_state() {
        let sensitive = parse_align_args([
            "hisat2-rs",
            "--bowtie2-dp",
            "7",
            "-k",
            "40",
            "--score-min",
            "L,-9,0",
            "--sensitive",
            "--gbar=9tail",
        ])
        .unwrap();
        assert_eq!(sensitive.bowtie2_dp, 7);
        assert_eq!(sensitive.align.khits, Some(40));
        assert_eq!(sensitive.score_min_policy.to_cli_value(), "L,0,-0.5");
        assert_eq!(sensitive.scoring.gap_barrier(), 9);

        let very_sensitive = parse_align_args([
            "hisat2-rs",
            "--very-sensitive",
            "--bowtie2-dp=7",
            "-k40",
            "--score-min=L,-9,0",
        ])
        .unwrap();
        assert_eq!(very_sensitive.bowtie2_dp, 2);
        assert_eq!(very_sensitive.align.khits, Some(40));
        assert_eq!(very_sensitive.score_min_policy.to_cli_value(), "L,0,-1");

        let both =
            parse_align_args(["hisat2-rs", "--very-sensitive", "--sensitive", "-k1"]).unwrap();
        assert_eq!(both.bowtie2_dp, 1);
        assert_eq!(both.align.khits, Some(10));
        assert_eq!(both.score_min_policy.to_cli_value(), "L,0,-0.5");
        assert_eq!(both.seed_policy.fail_streak, 15);

        for value in ["0", "-1"] {
            assert_eq!(
                parse_align_args(["hisat2-rs", "--gbar", value])
                    .unwrap_err()
                    .message(),
                "--gbar must be no less than 1"
            );
        }
    }

    #[test]
    fn seed_policy_release_boundaries_preserve_cxx_stream_and_wrapping_semantics() {
        for args in [
            ["hisat2-rs", "-D-1", "-R-1"],
            ["hisat2-rs", "--fail-streak=-1", "--seed-rounds=-1"],
        ] {
            let options = parse_align_args(args).unwrap();
            assert_eq!(options.seed_policy.fail_streak, usize::MAX);
            assert_eq!(options.seed_policy.seed_rounds, usize::MAX);
        }

        let zero = parse_align_args(["hisat2-rs", "-D0", "-R0"]).unwrap();
        assert_eq!(zero.seed_policy.fail_streak, 15);
        assert_eq!(zero.seed_policy.seed_rounds, 0);

        let noops = parse_align_args(["hisat2-rs", "-O-1", "--seed-boost=-2147483648"]).unwrap();
        assert_eq!(noops.seed_offset, usize::MAX);
        assert_eq!(noops.seed_boost_threshold, i32::MIN);

        let long_noop = parse_align_args(["hisat2-rs", "--seed-off=-1"]).unwrap();
        assert_eq!(long_noop.seed_offset, usize::MAX);
    }

    #[test]
    fn multiseed_expands_into_the_ordered_policy_and_wraps_int_min_finalize() {
        let combined = parse_align_args(["hisat2-rs", "--multiseed", "1,19,L,2,0.25"]).unwrap();
        assert_eq!(combined.seed_policy.seed_mms, 1);
        assert_eq!(combined.seed_policy.seed_len, 19);
        assert_eq!(
            combined.seed_policy.interval.function_type(),
            SimpleFuncType::Linear
        );
        assert_eq!(combined.seed_policy.interval.constant(), 2.0);
        assert_eq!(combined.seed_policy.interval.coefficient(), 0.25);

        let one_token = parse_align_args(["hisat2-rs", "-L19", "--multiseed", "1"]).unwrap();
        assert_eq!(one_token.seed_policy.seed_mms, 1);
        assert_eq!(one_token.seed_policy.seed_len, DEFAULT_SEED_LEN);

        let cli_after =
            parse_align_args(["hisat2-rs", "--multiseed", "1,19,L,2,0.25", "-L7"]).unwrap();
        assert_eq!(cli_after.seed_policy.seed_len, 7);
        let combined_after =
            parse_align_args(["hisat2-rs", "-L7", "--multiseed", "1,19,L,2,0.25"]).unwrap();
        assert_eq!(combined_after.seed_policy.seed_len, 19);

        let int_min = parse_align_args(["hisat2-rs", "--multiseed", "0,-2147483648"]).unwrap();
        assert_eq!(int_min.seed_policy.seed_len, i32::MIN);
        assert_eq!(int_min.seed_policy.seed_mms, i32::MAX);
        let adjustment = int_min.seed_mismatch_adjustment.unwrap();
        assert_eq!(adjustment.effective_mms, i32::MAX);
        assert_eq!(
            adjustment.warning(),
            "Warning: seed mismatches (0) is less than seed length (-2147483648); setting mismatches to -1 instead"
        );

        let direct_warning = SeedMismatchAdjustment {
            original_mms: i32::MIN,
            seed_len: i32::MIN,
            effective_mms: i32::MAX,
        };
        assert!(direct_warning.warning().ends_with("2147483647 instead"));

        assert_eq!(
            parse_align_args(["hisat2-rs", "--multiseed", "0,1,S,2,3,4",])
                .unwrap_err()
                .message(),
            "expected 5 or fewer comma-separated arguments to --multiseed option, got 6"
        );
    }

    #[test]
    fn generic_named_presets_only_apply_seed_policy_and_do_not_select_local_or_dp_modes() {
        let cases = [
            ("very-fast", 5, 1, 22, 0.0, 2.50),
            ("fast", 10, 2, 22, 0.0, 2.50),
            ("sensitive", 15, 2, 22, 1.0, 1.15),
            ("very-sensitive", 20, 3, 20, 1.0, 0.50),
            ("very-fast-local", 5, 1, 25, 1.0, 2.00),
            ("fast-local", 10, 2, 22, 1.0, 1.75),
            ("sensitive-local", 15, 2, 20, 1.0, 0.75),
            ("very-sensitive-local", 20, 3, 20, 1.0, 0.50),
        ];
        for (preset, fail_streak, rounds, seed_len, constant, coefficient) in cases {
            let options = parse_align_args(["hisat2-rs", "-P", preset]).unwrap();
            assert!(!options.local_align, "preset={preset}");
            assert_eq!(
                options.scoring,
                Hisat2CliScoring::default(),
                "preset={preset}"
            );
            assert_eq!(
                options.seed_policy.fail_streak, fail_streak,
                "preset={preset}"
            );
            assert_eq!(options.seed_policy.seed_rounds, rounds, "preset={preset}");
            assert_eq!(options.seed_policy.seed_mms, 0, "preset={preset}");
            assert_eq!(options.seed_policy.seed_len, seed_len, "preset={preset}");
            assert_eq!(
                options.seed_policy.interval.constant(),
                constant,
                "preset={preset}"
            );
            assert_eq!(
                options.seed_policy.interval.coefficient(),
                coefficient,
                "preset={preset}"
            );
        }

        let generic_fast = parse_align_args(["hisat2-rs", "-Pfast"]).unwrap();
        assert!(generic_fast.use_repeat_index);
        let explicit_fast = parse_align_args(["hisat2-rs", "--fast"]).unwrap();
        assert!(!explicit_fast.use_repeat_index);

        let unknown = parse_align_args(["hisat2-rs", "--preset", "not-a-preset"]).unwrap();
        assert_eq!(unknown.unknown_presets, ["not-a-preset"]);
    }

    #[test]
    fn l_zero_and_random_output_controls_are_accepted_without_validation_fallbacks() {
        let l_zero = parse_align_args(["hisat2-rs", "-L0"]).unwrap();
        assert_eq!(l_zero.seed_policy.seed_len, 0);
        assert_eq!(l_zero.seed_policy.seed_mms, -1);
        assert_eq!(l_zero.seed_mismatch_adjustment.unwrap().effective_mms, -1);

        let random = parse_align_args([
            "hisat2-rs",
            "--sample=0.5tail",
            "--show-rand-seed",
            "--seed-summary",
        ])
        .unwrap();
        assert_eq!(random.sample_fraction, 0.5);
        assert!(random.show_rand_seed);
        assert!(random.seed_summary);

        let alias = parse_align_args(["hisat2-rs", "--seed-summ"]).unwrap();
        assert!(alias.seed_summary);
    }

    #[test]
    fn cache_and_descent_controls_follow_cxx_defaults_ranges_and_ordering() {
        let defaults = parse_align_args(["hisat2-rs"]).unwrap();
        assert_eq!(defaults.cache, CacheCliOptions::default());
        assert_eq!(defaults.descent, DescentCliOptions::default());

        let parsed = parse_align_args([
            "hisat2-rs",
            "--cachelim=7tail",
            "--cachesz",
            "4097",
            "--seed-cache-sz=31",
            "--cache",
            "--no-cache",
            "--cache",
            "--desc-kb=L,2,3,4,5",
            "--desc-landing=-9tail",
            "--desc-exp=0.25tail",
            "--desc-fmops=S,6,7,8,9",
        ])
        .unwrap();
        assert_eq!(parsed.cache.limit, 7);
        assert_eq!(parsed.cache.size_bytes, 1 << 20);
        assert_eq!(parsed.cache.seed_cache_current_mb, 31);
        assert!(!parsed.cache.disabled);
        assert_eq!(
            parsed.descent.total_kb,
            SimpleFunc::new(SimpleFuncType::Linear, 4.0, 5.0, 2.0, 3.0)
        );
        assert_eq!(parsed.descent.landing, -9);
        assert_eq!(parsed.descent.exponent, 0.25);
        assert_eq!(
            parsed.descent.total_fmops,
            SimpleFunc::new(SimpleFuncType::Sqrt, 8.0, 9.0, 6.0, 7.0)
        );

        for (option, expected) in [
            ("--cachelim=0", "--cachelim arg must be at least 1"),
            ("--cachesz=-1", "--cachesz arg must be at least 1"),
            (
                "--seed-cache-sz=0",
                "--seed-cache-sz arg must be at least 1",
            ),
            (
                "--desc-exp=-0.1",
                "--desc-exp must be greater than or equal to 0",
            ),
        ] {
            assert_eq!(
                parse_align_args(["hisat2-rs", option])
                    .unwrap_err()
                    .message(),
                expected,
                "option={option}"
            );
        }
    }

    #[test]
    fn extension_upfront_and_fail_streak_controls_follow_cxx_parser_state() {
        let defaults = parse_align_args(["hisat2-rs"]).unwrap();
        assert_eq!(defaults.extension, ExtensionControlOptions::default());

        let parsed = parse_align_args([
            "hisat2-rs",
            "--extends=-2tail",
            "--no-extend",
            "--dp-fails=17tail",
            "--ug-fails=18tail",
            "--no-exact-upfront",
            "--exact-upfront",
            "--no-1mm-upfront",
            "--1mm-upfront",
            "--1mm-minlen=-3tail",
            "--dp-fail-streak=7tail",
            "--ee-fail-streak=8tail",
            "--ug-fail-streak=9tail",
        ])
        .unwrap();
        assert_eq!(parsed.extension.max_iters, usize::MAX - 1);
        assert_eq!(parsed.extension.max_dp, 17);
        assert_eq!(parsed.extension.max_ug, 18);
        assert!(!parsed.extension.do_extend);
        assert!(parsed.extension.exact_upfront);
        assert!(parsed.extension.one_mm_upfront);
        assert_eq!(parsed.extension.one_mm_min_len, usize::MAX - 2);
        // The always-applied sensitive policy contains DPS=15 and therefore
        // overwrites all three direct streak options after getopt parsing.
        assert_eq!(parsed.extension.dp_fail_streak, 15);
        assert_eq!(parsed.extension.ee_fail_streak, 15);
        assert_eq!(parsed.extension.ug_fail_streak, 15);

        let preset = parse_align_args([
            "hisat2-rs",
            "--dp-fail-streak=7",
            "--ee-fail-streak=8",
            "--ug-fail-streak=9",
            "--very-sensitive",
        ])
        .unwrap();
        assert_eq!(preset.extension.dp_fail_streak, 20);
        assert_eq!(preset.extension.ee_fail_streak, 20);
        assert_eq!(preset.extension.ug_fail_streak, 20);

        let zero = parse_align_args([
            "hisat2-rs",
            "--dp-fail-streak=7",
            "--ee-fail-streak=8",
            "--ug-fail-streak=9",
            "--fail-streak=0",
        ])
        .unwrap();
        assert_eq!(zero.extension.dp_fail_streak, 7);
        assert_eq!(zero.extension.ee_fail_streak, 8);
        assert_eq!(zero.extension.ug_fail_streak, 9);
    }

    #[test]
    fn cli_process_group_a_controls_follow_pinned_parser_state() {
        let defaults = parse_align_args(["hisat2-rs"]).unwrap();
        assert_eq!(defaults.group_a, GroupAControlOptions::default());
        assert_eq!(defaults.seed_boost_threshold, 300);

        let parsed = parse_align_args([
            "hisat2-rs",
            "--overhang",
            "--tighten=-2tail",
            "--dpad=0tail",
            "--mapq-extra",
            "--mapq-print-inputs",
            "--seed-boost=-2147483648tail",
        ])
        .unwrap();
        assert!(parsed.group_a.report_overhangs);
        assert_eq!(parsed.group_a.tighten, -2);
        assert_eq!(parsed.group_a.dpad, 0);
        assert!(parsed.group_a.mapq_extra);
        assert!(parsed.group_a.mapq_print_inputs);
        assert_eq!(parsed.seed_boost_threshold, i32::MIN);

        assert_eq!(
            parse_align_args(["hisat2-rs", "--dpad=-1"])
                .unwrap_err()
                .message(),
            "--dpad must be no less than 0"
        );
        for option in ["--scan-narrowed", "--snpphred=10", "--snpfrac=0.1"] {
            assert!(parse_align_args(["hisat2-rs", option]).is_err(), "{option}");
        }
    }
}
