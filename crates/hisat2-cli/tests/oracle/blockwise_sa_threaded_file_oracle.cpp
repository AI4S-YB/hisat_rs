#include <stdint.h>
#include <stdlib.h>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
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

static std::string block_name(const std::string& base, size_t block) {
    std::ostringstream name;
    name << base << "." << block << ".sa";
    return name.str();
}

static bool file_exists(const std::string& name) {
    std::ifstream input(name.c_str(), std::ios::binary);
    return input.good();
}

static std::string file_bitmap(const std::string& base, size_t block_count) {
    std::string bitmap;
    bitmap.reserve(block_count);
    for(size_t block = 0; block < block_count; block++) {
        bitmap.push_back(file_exists(block_name(base, block)) ? '1' : '0');
    }
    return bitmap;
}

static std::string file_hex(const std::string& name) {
    std::ifstream input(name.c_str(), std::ios::binary);
    std::vector<unsigned char> bytes(
        (std::istreambuf_iterator<char>(input)),
        std::istreambuf_iterator<char>());
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for(size_t i = 0; i < bytes.size(); i++) {
        output << std::setw(2) << (unsigned int)bytes[i];
    }
    return output.str();
}

int main(int argc, char **argv) {
    if(argc != 7) return 2;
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
    const int thread_count = atoi(argv[5]);
    if(thread_count <= 1) return 5;
    const std::string base_name(argv[6]);
    size_t block_count = 0;

    {
        SString<char> text(bases.data(), bases.size());
        KarkkainenBlockwiseSA<SString<char> > suffix_array(
            text,
            bucket_size,
            thread_count,
            period,
            seed,
            false,
            true,
            false,
            base_name);
        block_count = suffix_array._sampleSuffs.size() + 1;
        std::cout << "initial_threads=" << suffix_array._threads.size() << '\n';
        std::cout << "block_count=" << block_count << '\n';

        suffix_array._done.resize(block_count);
        suffix_array._done.fill(false);
        suffix_array._itrBuckets.resize(thread_count);
        for(int tid = 0; tid < thread_count; tid++) {
            suffix_array._tparams.expand();
            suffix_array._tparams.back().first = &suffix_array;
            suffix_array._tparams.back().second = tid;
            suffix_array._threads.push_back(new tthread::thread(
                suffix_array.nextBlock_Worker,
                (void*)&suffix_array._tparams.back()));
        }

        while(true) {
            bool all_done = true;
            for(size_t block = 0; block < block_count; block++) {
                if(!suffix_array._done[block]) {
                    all_done = false;
                    break;
                }
            }
            if(all_done) break;
            const static timespec pause = {0, 1000000};
            nanosleep(&pause, NULL);
        }

        std::cout << "launched_threads=" << suffix_array._threads.size() << '\n';
        std::cout << "claimed=" << suffix_array._cur << '\n';
        std::cout << "done=";
        for(size_t block = 0; block < block_count; block++) {
            std::cout << (suffix_array._done[block] ? '1' : '0');
        }
        std::cout << '\n';
        for(size_t block = 0; block < block_count; block++) {
            std::cout << "file" << block << '='
                      << file_hex(block_name(base_name, block)) << '\n';
        }

        std::vector<TIndexOffU> stream;
        std::vector<std::string> deletion_states;
        size_t previous_block_index = suffix_array._itrBucketIdx;
        while(true) {
            try {
                stream.push_back(suffix_array.nextSuffix());
                if(suffix_array._itrBucketIdx != previous_block_index) {
                    deletion_states.push_back(file_bitmap(base_name, block_count));
                    previous_block_index = suffix_array._itrBucketIdx;
                }
            } catch(const std::out_of_range&) {
                break;
            }
        }
        std::cout << "stream=";
        for(size_t i = 0; i < stream.size(); i++) {
            if(i != 0) std::cout << ',';
            std::cout << stream[i];
        }
        std::cout << '\n';
        for(size_t block = 0; block < deletion_states.size(); block++) {
            std::cout << "delete" << block << '=' << deletion_states[block] << '\n';
        }
    }

    std::cout << "after_drop=" << file_bitmap(base_name, block_count) << '\n';
    return 0;
}
