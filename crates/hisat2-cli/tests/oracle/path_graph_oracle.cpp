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

#define private public
#include "gbwt_graph.h"
#undef private

MemoryTally gMemTally;

static std::vector<std::string> split(const std::string& input, char delimiter) {
    std::vector<std::string> output;
    std::string token;
    std::istringstream stream(input);
    while(std::getline(stream, token, delimiter)) output.push_back(token);
    return output;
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
    if(bases.empty() || bases.size() >= (1u << 16)) return 4;
    SString<char> text(bases.data(), bases.size());

    EList<RefRecord> records;
    records.push_back(RefRecord(0, (TIndexOffU)bases.size(), true));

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

    RefGraph<TIndexOffU> ref_graph(text, records, alts, haplotypes, argv[4], 1, false);
    PathGraph<TIndexOffU> path_graph(ref_graph, argv[4], std::numeric_limits<size_t>::max(), 1, false);
    if(!path_graph.generateEdges(ref_graph)) return 7;

    std::cout << "generation=" << path_graph.generation << '\n';
    std::cout << "sorted=" << path_graph.sorted << '\n';
    std::cout << "ranks=" << path_graph.ranks << '\n';
    std::cout << "max_from=" << path_graph.max_from << '\n';
    std::cout << "temp_nodes=" << path_graph.temp_nodes << '\n';
    std::cout << "nodes=" << path_graph.nodes.size() << '\n';
    std::cout << "node_capacity=" << path_graph.nodes.capacity() << '\n';
    std::cout << "past_capacity=" << path_graph.past_nodes.capacity() << '\n';
    std::cout << "from_capacity=" << path_graph.from_table.capacity() << '\n';
    for(size_t i = 0; i < path_graph.nodes.size(); i++) {
        const PathGraph<TIndexOffU>::PathNode& node = path_graph.nodes[i];
        std::cout << "node=" << i << ',' << node.from << ',' << node.to << ','
                  << node.key.first << ',' << node.key.second << '\n';
    }
    std::cout << "edges=" << path_graph.edges.size() << '\n';
    std::cout << "edge_capacity=" << path_graph.edges.capacity() << '\n';
    for(size_t i = 0; i < path_graph.edges.size(); i++) {
        const PathGraph<TIndexOffU>::PathEdge& edge = path_graph.edges[i];
        std::cout << "edge=" << i << ',' << edge.from << ',' << edge.to << ','
                  << (unsigned)(unsigned char)edge.label << '\n';
    }

    int gbwt_char = 0, f = 0, m = 0;
    TIndexOffU position = 0;
    size_t row = 0;
    while(path_graph.nextRow(gbwt_char, f, m, position)) {
        std::cout << "row=" << row++ << ',' << gbwt_char << ',' << f << ',' << m
                  << ',' << position << '\n';
    }
    size_t f_index = 0;
    while(true) {
        const TIndexOffU location = path_graph.nextFLocation();
        if(location == (TIndexOffU)INDEX_MAX) break;
        std::cout << "floc=" << f_index++ << ',' << location << '\n';
    }
    return 0;
}
