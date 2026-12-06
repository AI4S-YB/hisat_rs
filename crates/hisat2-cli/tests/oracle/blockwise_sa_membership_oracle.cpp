#include <stdint.h>
#include <stdlib.h>
#include <iostream>
#include <sstream>
#include <stdexcept>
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
#include "blockwise_sa.h"
#undef private

int main(int argc, char **argv) {
    if(argc != 5) return 2;
    const std::string encoded(argv[1]);
    std::vector<char> bases;
    bases.reserve(encoded.size());
    for(size_t i = 0; i < encoded.size(); i++) {
        if(encoded[i] < '0' || encoded[i] > '3') return 3;
        bases.push_back((char)(encoded[i] - '0'));
    }
    if(bases.empty()) return 4;
    const TIndexOffU bucket_size = (TIndexOffU)strtoull(argv[2], NULL, 10);
    const uint32_t period = (uint32_t)strtoul(argv[3], NULL, 10);
    const uint32_t seed = (uint32_t)strtoul(argv[4], NULL, 10);
    SString<char> text(bases.data(), bases.size());
    KarkkainenBlockwiseSA<SString<char> > suffix_array(
        text, bucket_size, 1, period, seed, false, true, false);

    std::cout << "samples=";
    for(size_t i = 0; i < suffix_array._sampleSuffs.size(); i++) {
        if(i != 0) std::cout << ',';
        std::cout << suffix_array._sampleSuffs[i];
    }
    std::cout << '\n';

    const TIndexOffU length = (TIndexOffU)text.length();
    for(size_t block = 0; block <= suffix_array._sampleSuffs.size(); block++) {
        const bool first = block == 0;
        const bool last = block == suffix_array._sampleSuffs.size();
        TIndexOffU lower = OFF_MASK;
        TIndexOffU upper = OFF_MASK;
        EList<TIndexOffU> lower_z;
        EList<TIndexOffU> upper_z;
        if(!last) {
            upper = suffix_array._sampleSuffs[block];
            upper_z.resizeExact(period);
            upper_z.fillZero();
            calcZ(text, upper, upper_z, false, false);
        }
        if(!first) {
            lower = suffix_array._sampleSuffs[block - 1];
            lower_z.resizeExact(period);
            lower_z.fillZero();
            calcZ(text, lower, lower_z, false, false);
        }

        std::cout << "block" << block << '=';
        bool first_member = true;
        if(suffix_array._sampleSuffs.empty()) {
            for(TIndexOffU i = 0; i < length; i++) {
                if(!first_member) std::cout << ',';
                first_member = false;
                std::cout << i;
            }
        } else {
            int64_t upper_k = -1, lower_k = -1;
            int64_t upper_j = -1, lower_j = -1;
            bool upper_soft = false, lower_soft = false;
            for(TIndexOffU i = 0; i < length; i++) {
                if(i == upper || i == lower) continue;
                if(upper != OFF_MASK &&
                   !suffix_array.suffixCmp(upper, i, upper_j, upper_k,
                                           upper_soft, upper_z)) continue;
                if(lower != OFF_MASK &&
                   suffix_array.suffixCmp(lower, i, lower_j, lower_k,
                                          lower_soft, lower_z)) continue;
                if(!first_member) std::cout << ',';
                first_member = false;
                std::cout << i;
            }
        }
        std::cout << '|' << (upper == OFF_MASK ? length : upper) << '\n';
    }
    return 0;
}
