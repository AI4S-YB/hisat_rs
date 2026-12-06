#include <stdint.h>
#include <stdlib.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "assert_helpers.h"
#include "diff_sample.h"
#include "multikey_qsort.h"
#include "random_source.h"
#include "binary_sa_search.h"
#include "zbox.h"
#include "alphabet.h"
#include "timer.h"
#include "ds.h"
#include "mem_ids.h"
#include "word_io.h"

MemoryTally gMemTally;

#define private public
#define protected public
#include "blockwise_sa.h"
#undef protected
#undef private

static bool parse_optional(const char *value, TIndexOffU& output) {
    if(std::string(value) == "x") return false;
    output = (TIndexOffU)strtoull(value, NULL, 10);
    return true;
}

int main(int argc, char **argv) {
    if(argc != 13) return 2;
    const size_t text_length = (size_t)strtoull(argv[1], NULL, 10);
    const int thread_count = atoi(argv[2]);
    if(text_length == 0 || thread_count <= 0) return 3;
    TIndexOffU bmax = OFF_MASK;
    TIndexOffU bmax_sqrt_multiplier = OFF_MASK;
    TIndexOffU bmax_divisor = OFF_MASK;
    parse_optional(argv[3], bmax);
    parse_optional(argv[4], bmax_sqrt_multiplier);
    parse_optional(argv[5], bmax_divisor);
    const TIndexOffU ftab_length = (TIndexOffU)strtoull(argv[6], NULL, 10);
    const TIndexOffU side_size = (TIndexOffU)strtoull(argv[7], NULL, 10);
    int dcv = atoi(argv[8]);
    const size_t failed_attempts = (size_t)strtoull(argv[9], NULL, 10);
    const bool automatic_memory = atoi(argv[10]) != 0;
    const bool packed = atoi(argv[11]) != 0;
    const bool call_simulators = atoi(argv[12]) != 0;

    std::vector<char> bases(text_length, 0);
    SString<char> text(bases.data(), bases.size());
    if(bmax != (TIndexOffU)OFF_MASK) {
    } else if(bmax_sqrt_multiplier != (TIndexOffU)OFF_MASK) {
        bmax *= bmax_sqrt_multiplier;
    } else if(bmax_divisor != (TIndexOffU)OFF_MASK) {
        bmax = std::max<uint32_t>(text_length / (bmax_divisor * thread_count), 1);
    } else {
        bmax = (uint32_t)std::sqrt(text.length());
    }
    const TIndexOffU resolved_bmax = bmax;
    std::cout << "resolved=" << resolved_bmax << '\n';

    size_t iteration = 0;
    bool first = true;
    size_t attempts = 0;
    while(true) {
        if(!first && bmax < 40 && automatic_memory) {
            std::cout << "terminal="
                      << (packed ? "packed_exhausted" : "auto_packed_switch_no_retry")
                      << '\n';
            break;
        }
        const bool rewind_outputs = !first;
        if(dcv > 4096) dcv = 4096;
        if((iteration % 6) == 5 && dcv < 4096 && dcv != 0) {
            dcv <<= 1;
        } else {
            bmax -= (bmax >> 2);
        }
        iteration++;

        bool has_dc = dcv != 0;
        TIndexOffU dc_bytes = 0;
        TIndexOffU block_bytes = 0;
        size_t dc_probe_bytes = 0;
        size_t block_probe_bytes = 0;
        if(!has_dc && call_simulators) {
            dc_bytes = (TIndexOffU)DifferenceCoverSample<SString<char> >::simulateAllocs(text, dcv);
        }
        if(has_dc) {
            EList<int> cover(getDiffCover(dcv, false, false));
            const size_t sample_prime_size = (text.length() / dcv) * cover.size();
            dc_probe_bytes = (sample_prime_size * 3 + (1024 * 1024)) * sizeof(TIndexOffU);
            if(call_simulators) {
                dc_bytes = (TIndexOffU)DifferenceCoverSample<SString<char> >::simulateAllocs(text, dcv);
            } else {
                dc_bytes = (TIndexOffU)(sample_prime_size * 4);
            }
            if(thread_count > 1) dc_bytes *= (thread_count + 1);
        }
        const size_t sample_suffix_size = text.length() / std::max<TIndexOffU>(bmax - 1, 1);
        block_probe_bytes = (bmax + sample_suffix_size + (1024 * 1024)) * sizeof(TIndexOffU);
        if(call_simulators) {
            block_bytes = (TIndexOffU)KarkkainenBlockwiseSA<SString<char> >::simulateAllocs(text, bmax);
        } else {
            block_bytes = bmax;
        }
        if(call_simulators) {
            AutoArray<uint8_t> dc_outer(dc_bytes, EBWT_CAT);
            AutoArray<uint8_t> block_outer(block_bytes, EBWT_CAT);
            AutoArray<TIndexOffU> ftab(ftab_length * 2, EBWT_CAT);
            AutoArray<uint8_t> side(side_size, EBWT_CAT);
            AutoArray<uint32_t> extra(20 * 1024 * 1024, EBWT_CAT);
        }
        std::cout << "attempt" << attempts
                  << '=' << bmax
                  << ':' << dcv
                  << ':' << (rewind_outputs ? 1 : 0)
                  << ':';
        std::cout << dc_bytes;
        std::cout << ':';
        if(has_dc) std::cout << dc_probe_bytes;
        else std::cout << "none";
        std::cout << ':' << block_bytes
                  << ':' << block_probe_bytes
                  << ':' << (ftab_length * 2 * sizeof(TIndexOffU))
                  << ':' << side_size
                  << ':' << (20 * 1024 * 1024 * sizeof(uint32_t))
                  << '\n';
        attempts++;

        if(attempts > failed_attempts) {
            std::cout << "terminal=success\n";
            break;
        }
        if(!automatic_memory) {
            std::cout << "terminal=fatal_allocation\n";
            break;
        }
        first = false;
    }
    return 0;
}
