#include <stdint.h>
#include <stdlib.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Test-only access to `buildSPrime` and `_doffs`. Standard-library headers are
// included first so the access macro affects only the pristine project types.
#define private public
#include "multikey_qsort.h"
#undef private

MemoryTally gMemTally;

template<typename T>
static void print_values(const char *name, const EList<T>& values, size_t size) {
    std::cout << name << '=';
    for(size_t i = 0; i < size; i++) {
        if(i != 0) std::cout << ',';
        std::cout << values[i];
    }
    std::cout << '\n';
}

int main(int argc, char **argv) {
    if(argc != 3) return 2;
    const size_t text_len = (size_t)strtoull(argv[1], NULL, 10);
    const uint32_t period = (uint32_t)strtoul(argv[2], NULL, 10);
    std::vector<char> bases(text_len, 0);
    const char empty = 0;
    SString<char> text(bases.empty() ? &empty : bases.data(), bases.size());
    DifferenceCoverSample<SString<char> > sample(text, period, false, false);
    EList<TIndexOffU> s_prime;
    sample.buildSPrime(s_prime, 0);

    print_values("cover", sample._ds, sample._ds.size());
    print_values("delta", sample._dmap, sample._dmap.size());
    print_values("sections", sample._doffs, sample._doffs.size());
    print_values("samples", s_prime, s_prime.size());
    return 0;
}
