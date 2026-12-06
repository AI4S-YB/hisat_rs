#include <stdint.h>
#include <stdlib.h>
#include <algorithm>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "assert_helpers.h"
#include "word_io.h"
#include "random_source.h"
#include "ref_read.h"
#include "threading.h"
#include "str_util.h"
#include "mm.h"
#include "timer.h"
#include "reference.h"
#include "search_globals.h"
#include "ds.h"
#include "mem_ids.h"
#include "btypes.h"

static bool keep_worker_files = false;
static bool remove_next_worker_file = false;

namespace std {
int reference_graph_oracle_remove(const char *path);
}

#define private public
#define remove reference_graph_oracle_remove
#include "gbwt_graph.h"
#undef remove
#undef private

namespace std {
int reference_graph_oracle_remove(const char *path) {
    if(keep_worker_files) return 0;
    const int result = ::remove(path);
    if(remove_next_worker_file) {
        remove_next_worker_file = false;
        std::string next(path);
        const std::string suffix = ".0.rf";
        if(next.size() >= suffix.size() &&
           next.compare(next.size() - suffix.size(), suffix.size(), suffix) == 0) {
            next.replace(next.size() - suffix.size(), suffix.size(), ".1.rf");
            ::remove(next.c_str());
        }
    }
    return result;
}
}

MemoryTally gMemTally;

static std::vector<std::string> split(const std::string& input, char delimiter) {
    std::vector<std::string> output;
    std::string token;
    std::istringstream stream(input);
    while(std::getline(stream, token, delimiter)) output.push_back(token);
    return output;
}

int main(int argc, char **argv) {
    if(argc != 5 && argc != 6 && argc != 7 && argc != 8) return 2;
    const std::string encoded_arg(argv[1]);
    std::string encoded;
    if(!encoded_arg.empty() && encoded_arg[0] == '@') {
        std::ifstream input(encoded_arg.substr(1).c_str(), std::ios::binary);
        if(!input) return 9;
        std::ostringstream contents;
        contents << input.rdbuf();
        encoded = contents.str();
    } else {
        encoded = encoded_arg;
    }
    std::vector<char> bases;
    bases.reserve(encoded.size());
    for(size_t i = 0; i < encoded.size(); i++) {
        if(encoded[i] < '0' || encoded[i] > '3') return 3;
        bases.push_back((char)(encoded[i] - '0'));
    }
    if(bases.empty()) return 4;
    SString<char> text(bases.data(), bases.size());

    EList<RefRecord> records;
    if(argc == 5) {
        records.push_back(RefRecord(0, (TIndexOffU)bases.size(), true));
    } else {
        const std::vector<std::string> lengths = split(argv[5], ':');
        size_t total = 0;
        for(size_t i = 0; i < lengths.size(); i++) {
            const size_t length = (size_t)strtoull(lengths[i].c_str(), NULL, 10);
            if(length == 0) return 7;
            records.push_back(RefRecord(0, (TIndexOffU)length, i == 0));
            total += length;
        }
        if(total != bases.size()) return 8;
    }

    EList<ALT<TIndexOffU> > alts;
    const std::string alt_arg(argv[2]);
    if(alt_arg != "-") {
        const std::vector<std::string> rows = split(alt_arg, ';');
        for(size_t i = 0; i < rows.size(); i++) {
            const std::vector<std::string> fields = split(rows[i], ',');
            if(fields.size() != 4) return 5;
            ALT<TIndexOffU> alt;
            alt.type = (ALT_TYPE)strtoul(fields[0].c_str(), NULL, 10);
            alt.pos = (TIndexOffU)strtoull(fields[1].c_str(), NULL, 10);
            alt.len = (TIndexOffU)strtoull(fields[2].c_str(), NULL, 10);
            alt.seq = (uint64_t)strtoull(fields[3].c_str(), NULL, 10);
            alts.push_back(alt);
        }
    }

    EList<Haplotype<TIndexOffU> > haplotypes;
    const std::string haplotype_arg(argv[3]);
    if(haplotype_arg != "-") {
        const std::vector<std::string> rows = split(haplotype_arg, ';');
        for(size_t i = 0; i < rows.size(); i++) {
            const std::vector<std::string> fields = split(rows[i], ',');
            if(fields.size() != 3) return 6;
            Haplotype<TIndexOffU> haplotype;
            haplotype.left = (TIndexOffU)strtoull(fields[0].c_str(), NULL, 10);
            haplotype.right = (TIndexOffU)strtoull(fields[1].c_str(), NULL, 10);
            const std::vector<std::string> ids = split(fields[2], ':');
            for(size_t j = 0; j < ids.size(); j++) {
                haplotype.alts.push_back((TIndexOffU)strtoull(ids[j].c_str(), NULL, 10));
            }
            haplotypes.push_back(haplotype);
        }
    }

    int nthreads = 1;
    bool chunks_only = false;
    if(argc >= 7) {
        if(std::string(argv[6]) == "chunks") {
            chunks_only = true;
        } else {
            nthreads = (int)strtol(argv[6], NULL, 10);
            if(nthreads <= 0) return 10;
        }
    }
    if(argc == 8) {
        const std::string mode(argv[7]);
        if(mode == "keepfiles") {
            keep_worker_files = true;
        } else if(mode == "readerror") {
            remove_next_worker_file = true;
        } else {
            return 11;
        }
    }

    try {
        RefGraph<TIndexOffU> graph(text, records, alts, haplotypes, argv[4], nthreads, false);
        if(chunks_only) {
            std::cout << "chunks=" << graph.tmp_szs.size() << '\n';
            for(size_t i = 0; i < graph.tmp_szs.size(); i++) {
                std::cout << "chunk=" << graph.tmp_szs[i].len << '\n';
            }
            return 0;
        }
        std::cout << "nongraph=0\n";
        std::cout << "last=" << graph.lastNode << '\n';
        std::cout << "nodes=" << graph.nodes.size() << '\n';
        std::cout << "node_capacity=" << graph.nodes.capacity() << '\n';
        for(size_t i = 0; i < graph.nodes.size(); i++) {
            std::cout << "node=" << i << ',' << (unsigned)(unsigned char)graph.nodes[i].label
                      << ',' << graph.nodes[i].value << '\n';
        }
        std::cout << "edges=" << graph.edges.size() << '\n';
        std::cout << "edge_capacity=" << graph.edges.capacity() << '\n';
        for(size_t i = 0; i < graph.edges.size(); i++) {
            std::cout << "edge=" << graph.edges[i].from << ',' << graph.edges[i].to << '\n';
        }
    } catch(const NongraphException&) {
        std::cout << "nongraph=1\n";
    } catch(int) {
        return 12;
    }
    return 0;
}
