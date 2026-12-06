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

// Test-only access to the pristine implementation's selected block samples.
// All dependencies are included above so this macro affects only the HISAT2
// class definition, not standard-library headers.
#define private public
#include "blockwise_sa.h"
#undef private

int main(int argc, char **argv) {
    if(argc != 4) return 2;
    const std::string encoded(argv[1]);
    std::vector<char> bases;
    bases.reserve(encoded.size());
    for(size_t i = 0; i < encoded.size(); i++) {
        if(encoded[i] < '0' || encoded[i] > '3') return 3;
        bases.push_back((char)(encoded[i] - '0'));
    }
    if(bases.empty()) return 4;
    const TIndexOffU bucket_size = (TIndexOffU)strtoull(argv[2], NULL, 10);
    const uint32_t seed = (uint32_t)strtoul(argv[3], NULL, 10);
    SString<char> text(bases.data(), bases.size());
    KarkkainenBlockwiseSA<SString<char> > suffix_array(
        text,
        bucket_size,
        1,
        0,
        seed,
        false,
        true,
        false);
    for(size_t i = 0; i < suffix_array._sampleSuffs.size(); i++) {
        if(i != 0) std::cout << ',';
        std::cout << suffix_array._sampleSuffs[i];
    }
    std::cout << '\n';
    return 0;
}
