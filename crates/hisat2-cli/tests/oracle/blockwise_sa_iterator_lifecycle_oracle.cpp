#include <stdint.h>
#include <stdlib.h>
#include <iostream>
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

template<typename TSA>
static void emit_state(const char *label, TSA& suffix_array) {
    std::cout << "state=" << label
              << "|cur=" << suffix_array._cur
              << "|block_index=" << suffix_array._itrBucketIdx
              << "|position=";
    if(suffix_array._itrBucketPos == OFF_MASK) std::cout << "none";
    else std::cout << suffix_array._itrBucketPos;
    std::cout << "|pushback=";
    if(suffix_array._itrPushedBackSuffix == OFF_MASK) std::cout << "none";
    else std::cout << suffix_array._itrPushedBackSuffix;
    std::cout << "|bucket=";
    for(size_t i = 0; i < suffix_array._itrBucket.size(); i++) {
        if(i != 0) std::cout << ',';
        std::cout << suffix_array._itrBucket[i];
    }
    std::cout << "|more_blocks=" << (suffix_array.hasMoreBlocks() ? 1 : 0)
              << "|reset=" << (suffix_array.isReset() ? 1 : 0)
              << "|suffix_reset=" << (suffix_array.suffixItrIsReset() ? 1 : 0)
              << '\n';
}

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

    emit_state("initial", suffix_array);
    std::cout << "has1=" << (suffix_array.hasMoreSuffixes() ? 1 : 0) << '\n';
    emit_state("after_has1", suffix_array);
    std::cout << "has2=" << (suffix_array.hasMoreSuffixes() ? 1 : 0) << '\n';
    emit_state("after_has2", suffix_array);
    std::cout << "next1=" << suffix_array.nextSuffix() << '\n';
    emit_state("after_next1", suffix_array);
    std::cout << "next2=" << suffix_array.nextSuffix() << '\n';
    emit_state("after_next2", suffix_array);

    while(suffix_array._itrBucketPos < suffix_array._itrBucket.size()) {
        suffix_array.nextSuffix();
    }
    emit_state("first_block_exhausted", suffix_array);
    std::cout << "next_block_first=" << suffix_array.nextSuffix() << '\n';
    emit_state("after_next_block_first", suffix_array);

    suffix_array.resetSuffixItr();
    emit_state("after_reset", suffix_array);
    std::cout << "has_after_reset=" << (suffix_array.hasMoreSuffixes() ? 1 : 0) << '\n';
    emit_state("after_has_after_reset", suffix_array);
    std::cout << "next_after_reset=" << suffix_array.nextSuffix() << '\n';
    emit_state("after_next_after_reset", suffix_array);
    return 0;
}
