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
#include "diff_sample.h"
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
    if(argc != 4) return 2;
    const std::string encoded(argv[1]);
    const uint32_t period = (uint32_t)strtoul(argv[2], NULL, 10);
    const int nthreads = (int)strtol(argv[3], NULL, 10);
    if(nthreads <= 1) return 3;
    std::vector<char> bases;
    bases.reserve(encoded.size());
    for(size_t i = 0; i < encoded.size(); i++) {
        if(encoded[i] < '0' || encoded[i] > '3') return 4;
        bases.push_back((char)(encoded[i] - '0'));
    }
    if(bases.empty()) return 5;
    SString<char> text(bases.data(), bases.size());
    DifferenceCoverSample<SString<char> > sample(text, period, false, false);

    EList<TIndexOffU> sorted;
    sample.buildSPrime(sorted, 1);
    const size_t sample_count = sorted.size() - 1;
    EList<TIndexOffU> order;
    order.resizeExact(sample_count);
    for(size_t i = 0; i < sample_count; i++) order[i] = (TIndexOffU)i;

    int query_depth = 0;
    int temporary_threads = nthreads;
    while(temporary_threads > 0) {
        query_depth++;
        temporary_threads >>= 1;
    }
    EList<size_t> boundaries;
    mkeyQSortSuf2(text, sorted.ptr(), sample_count, order.ptr(), 4,
                  false, false, query_depth, &boundaries);
    std::cout << "query_depth=" << query_depth << '\n';
    print_values("boundaries", boundaries, boundaries.size());
    print_values("partial", sorted, sample_count);
    print_values("partial_order", order, sample_count);

    if(!boundaries.empty()) {
        AutoArray<tthread::thread*> threads(nthreads);
        EList<VSortingParam<SString<char> > > parameters;
        size_t current = 0;
        MUTEX_T mutex;
        for(int thread = 0; thread < nthreads; thread++) {
            parameters.expand();
            parameters.back().dcs = &sample;
            parameters.back().sPrimeArr = sorted.ptr();
            parameters.back().sPrimeSz = sample_count;
            parameters.back().sPrimeOrderArr = order.ptr();
            parameters.back().depth = query_depth;
            parameters.back().boundaries = &boundaries;
            parameters.back().cur = &current;
            parameters.back().mutex = &mutex;
            threads[thread] = new tthread::thread(
                VSorting_worker<SString<char> >, (void*)&parameters.back());
        }
        for(int thread = 0; thread < nthreads; thread++) {
            threads[thread]->join();
            delete threads[thread];
        }
    }
    print_values("final", sorted, sample_count);
    print_values("final_order", order, sample_count);

    sample.build(nthreads);
    print_values("isa", sample._isaPrime, sample._isaPrime.size());
    return 0;
}
