# Copyright and attribution

HISAT-RS is a modified version of [HISAT2](https://github.com/DaehwanKimLab/hisat2). This source preview, dated 2026-12-06, contains a Rust reimplementation of the alignment and index-building cores and a modified upstream Perl launcher (`hisat2`). The separate `hisat2-rs-wrapper` selects the Rust alignment executable. The upstream Python read statistics helper is retained with its original notice.

The project source is distributed under the GNU General Public License, version 3 or any later version. The authors file records the upstream credits and Rust port contributors. Original notices in imported files remain applicable. [LICENSE](LICENSE) · [AUTHORS](AUTHORS)

The upstream source used for differential verification is [HISAT2 commit `99583d7`](https://github.com/DaehwanKimLab/hisat2/commit/99583d7536b9ee017ac07de8834017a3bf99a2fe).

- Daehwan Kim and Chanhee Park developed HISAT2. The upstream alignment and index-build entry points carry Daehwan Kim's copyright. The upstream graph-index source `gbwt_graph.h`, reflected in the Rust index builder, carries the 2015 copyright of Daehwan Kim and Joe Paggi. The Python read statistics helper carries the 2018 copyright of Chanhee Park and Daehwan Kim.
- HISAT2 builds on HISAT and Bowtie 2. Bowtie 2 was written by Ben Langmead, drawing in part on Bowtie by Ben Langmead and Cole Trapnell. The upstream Bowtie 2 blockwise suffix sorting, difference-cover code, random source and SIMD alignment methods carry Ben Langmead's 2011 copyright. His alignment-driver source carries a 2012 copyright.
- The Larsson–Sadakane suffix-sorting routines in `crates/hisat2-cli/src/suffix_array.rs` are a Rust rewrite of the implementation carried in upstream `ls.h`. The original source was `qsufsort.c`, copyright 1999 N. Jesper Larsson. The Bowtie 2 adaptation and the original notice are reproduced verbatim in [LICENSES/larsson-sadakane.txt](LICENSES/larsson-sadakane.txt).

The locked Cargo dependencies carry their own terms. See the [dependency license inventory](docs/DEPENDENCIES.md). A source build retrieves those dependencies through Cargo and uses native libraries from the build system.
