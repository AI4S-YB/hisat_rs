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
#include "blockwise_sa.h"

MemoryTally gMemTally;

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

    S2bDnaString text;
    text.install(bases.data(), bases.size());
    std::cout << "length=" << text.length() << '\n';
    std::cout << "words=";
    for(size_t i = 0; i < text.nwords(); i++) {
        if(i != 0) std::cout << ',';
        std::cout << text.buf()[i];
    }
    std::cout << '\n';
    std::cout << "bases=";
    for(size_t i = 0; i < text.length(); i++) {
        if(i != 0) std::cout << ',';
        std::cout << (unsigned)text[i];
    }
    std::cout << '\n';

    KarkkainenBlockwiseSA<S2bDnaString> suffix_array(
        text, bucket_size, 1, period, seed, false, true, false);
    std::cout << "suffixes=";
    for(TIndexOffU i = 0; i <= (TIndexOffU)text.length(); i++) {
        if(i != 0) std::cout << ',';
        std::cout << suffix_array.nextSuffix();
    }
    std::cout << '\n';
    return 0;
}
