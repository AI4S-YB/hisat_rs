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
    const std::string encoded(argv[1]);
    const uint32_t period = (uint32_t)strtoul(argv[2], NULL, 10);
    std::vector<char> bases;
    bases.reserve(encoded.size());
    for(size_t i = 0; i < encoded.size(); i++) {
        if(encoded[i] < '0' || encoded[i] > '3') return 3;
        bases.push_back((char)(encoded[i] - '0'));
    }
    const char empty = 0;
    SString<char> text(bases.empty() ? &empty : bases.data(), bases.size());
    DifferenceCoverSample<SString<char> > sample(text, period, false, false);

    EList<TIndexOffU> v_sorted;
    sample.buildSPrime(v_sorted, 1);
    const size_t sample_count = v_sorted.size() - 1;
    EList<TIndexOffU> v_order;
    v_order.resizeExact(sample_count);
    for(size_t i = 0; i < sample_count; i++) v_order[i] = (TIndexOffU)i;
    mkeyQSortSuf2(text, v_sorted.ptr(), sample_count, v_order.ptr(), 4,
                  false, false, period);
    print_values("vsorted", v_sorted, sample_count);
    print_values("vorder", v_order, sample_count);

    sample.build(1);
    print_values("isa", sample._isaPrime, sample._isaPrime.size());

    std::cout << "ranks=";
    bool first = true;
    for(TIndexOffU i = 0; i < (TIndexOffU)text.length(); i++) {
        if(!sample.isCovered(i)) continue;
        if(!first) std::cout << ',';
        first = false;
        std::cout << i << ':' << sample.rank(i);
    }
    std::cout << '\n';

    std::cout << "ties=";
    first = true;
    for(TIndexOffU i = 0; i < (TIndexOffU)text.length(); i++) {
        for(TIndexOffU j = i + 1; j < (TIndexOffU)text.length(); j++) {
            const uint32_t off = sample.tieBreakOff(i, j);
            if(off == 0xffffffff || i + off >= text.length() || j + off >= text.length()) {
                continue;
            }
            if(!first) std::cout << ',';
            first = false;
            std::cout << i << ':' << j << ':' << off << ':'
                      << sample.breakTie(i + off, j + off);
        }
    }
    std::cout << '\n';
    return 0;
}
