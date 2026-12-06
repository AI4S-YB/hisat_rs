#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gfm.h"

MemoryTally gMemTally;
int gQuiet = 0;
std::string gLastIOErrMsg;
const std::string gfm_ext = "ht2";

extern void initializeCntLut();
extern void initializeCntBit();

namespace {

uint64_t parse_u64(const char* text, const char* field) {
	char* end = NULL;
	const unsigned long long value = std::strtoull(text, &end, 10);
	if(text[0] == '\0' || end == NULL || *end != '\0') {
		throw std::runtime_error(std::string("invalid ") + field + ": " + text);
	}
	return static_cast<uint64_t>(value);
}

std::vector<uint64_t> parse_csv(const char* text, const char* field) {
	std::vector<uint64_t> values;
	if(text[0] == '\0' || std::string(text) == "-") {
		return values;
	}
	std::stringstream input(text);
	std::string token;
	while(std::getline(input, token, ',')) {
		values.push_back(parse_u64(token.c_str(), field));
	}
	return values;
}

uint8_t hex_nibble(char value) {
	if(value >= '0' && value <= '9') return static_cast<uint8_t>(value - '0');
	if(value >= 'a' && value <= 'f') return static_cast<uint8_t>(value - 'a' + 10);
	if(value >= 'A' && value <= 'F') return static_cast<uint8_t>(value - 'A' + 10);
	throw std::runtime_error("invalid GFM hex byte");
}

std::vector<uint8_t> parse_hex(const char* text) {
	const std::string input(text);
	if((input.size() & 1) != 0) {
		throw std::runtime_error("GFM hex length must be even");
	}
	std::vector<uint8_t> bytes(input.size() / 2);
	for(size_t i = 0; i < bytes.size(); i++) {
		bytes[i] = static_cast<uint8_t>(
			(hex_nibble(input[i * 2]) << 4) | hex_nibble(input[i * 2 + 1]));
	}
	return bytes;
}

template<typename index_t>
index_t checked_index(uint64_t value, const char* field) {
	if(value > static_cast<uint64_t>(std::numeric_limits<index_t>::max())) {
		throw std::runtime_error(std::string(field) + " exceeds selected index width");
	}
	return static_cast<index_t>(value);
}

template<typename index_t>
void print_counts(const char* name, const index_t (&counts)[4]) {
	std::cout << name << '=';
	for(size_t i = 0; i < 4; i++) {
		if(i != 0) std::cout << ',';
		std::cout << static_cast<uint64_t>(counts[i]);
	}
	std::cout << '\n';
}

template<typename index_t>
void print_locus(const char* name, const SideLocus<index_t>& locus) {
	std::cout
		<< name << '='
		<< static_cast<uint64_t>(locus._sideByteOff) << ','
		<< static_cast<uint64_t>(locus._sideNum) << ','
		<< static_cast<uint64_t>(locus._charOff) << ','
		<< locus._by << ','
		<< locus._bp << '\n';
}

template<typename index_t>
void print_zoff_offsets(const GFM<index_t>& gfm) {
	std::cout << "zbytes=";
	for(index_t i = 0; i < gfm.numZOffs(); i++) {
		if(i != 0) std::cout << ',';
		std::cout << static_cast<uint64_t>(gfm.zGbwtByteOff(i));
	}
	std::cout << "\nzbps=";
	for(index_t i = 0; i < gfm.numZOffs(); i++) {
		if(i != 0) std::cout << ',';
		std::cout << gfm.zGbwtBpOff(i);
	}
	std::cout << '\n';
}

void print_mask(const char* name, const EList<bool>& mask) {
	std::cout << name << '=';
	for(size_t i = 0; i < mask.size(); i++) {
		std::cout << (mask[i] ? '1' : '0');
	}
	std::cout << '\n';
}

template<typename index_t>
int run_oracle(char** argv) {
	const bool linear = parse_u64(argv[2], "linear") != 0;
	const index_t len = checked_index<index_t>(parse_u64(argv[3], "len"), "len");
	const index_t gbwt_len =
		checked_index<index_t>(parse_u64(argv[4], "gbwt_len"), "gbwt_len");
	const index_t top = checked_index<index_t>(parse_u64(argv[5], "top"), "top");
	const index_t bot = checked_index<index_t>(parse_u64(argv[6], "bot"), "bot");
	const int32_t line_rate = static_cast<int32_t>(parse_u64(argv[7], "line_rate"));
	const std::vector<uint64_t> zoffs = parse_csv(argv[8], "zoff");
	const std::vector<uint64_t> fchr = parse_csv(argv[9], "fchr");
	const std::vector<uint8_t> storage = parse_hex(argv[10]);

	if(fchr.size() != 5) throw std::runtime_error("fchr must contain five values");
	if(bot <= top) throw std::runtime_error("mapLFRange requires bot > top");
	if(linear != (len + 1 == gbwt_len)) {
		throw std::runtime_error("linear flag does not match pinned GFMParams semantics");
	}

	GFM<index_t> gfm(
		"", NULL, NULL, NULL, -1, true, -1, 0, false, false, false, false,
		false, false, false, false, false, false, false, false, false, true);
	gfm._gh.init(len, gbwt_len, gbwt_len, line_rate, 0, 1, 0, false);
	if(storage.size() != static_cast<size_t>(gfm._gh.gbwtTotSz())) {
		throw std::runtime_error("serialized GFM storage size does not match GFMParams");
	}

	index_t* fchr_storage = new index_t[5];
	for(size_t i = 0; i < 5; i++) {
		fchr_storage[i] = checked_index<index_t>(fchr[i], "fchr");
	}
	gfm._fchr.init(fchr_storage, 5, true);
	uint8_t* gfm_storage = new uint8_t[storage.size()];
	std::copy(storage.begin(), storage.end(), gfm_storage);
	gfm._gfm.init(gfm_storage, storage.size(), true);

	for(size_t i = 0; i < zoffs.size(); i++) {
		const index_t zoff = checked_index<index_t>(zoffs[i], "zoff");
		gfm._zOffs.push_back(zoff);
	}
	gfm.postReadInit(gfm._gh);

	SideLocus<index_t> ltop;
	SideLocus<index_t> lbot;
	SideLocus<index_t>::initFromTopBot(top, bot, gfm.gh(), gfm.gfm(), ltop, lbot);
	index_t lf_top[4] = {0, 0, 0, 0};
	index_t lf_bot[4] = {0, 0, 0, 0};
	for(int c = 0; c < 4; c++) {
		lf_top[c] = gfm.mapLF(ltop, c);
		lf_bot[c] = gfm.mapLF(lbot, c);
	}
	index_t counts_upto[4] = {0, 0, 0, 0};
	index_t counts_in[4] = {0, 0, 0, 0};
	EList<bool> masks[4];
	gfm.mapLFRange(ltop, lbot, bot - top, counts_upto, counts_in, masks);

	print_locus("top_locus", ltop);
	print_locus("bot_locus", lbot);
	print_counts("lf_top", lf_top);
	print_counts("lf_bot", lf_bot);
	print_counts("cnts_upto", counts_upto);
	print_counts("cnts_in", counts_in);
	print_zoff_offsets(gfm);
	print_mask("mask0", masks[0]);
	print_mask("mask1", masks[1]);
	print_mask("mask2", masks[2]);
	print_mask("mask3", masks[3]);
	return 0;
}

} // namespace

int main(int argc, char** argv) {
	if(argc != 11) {
		std::cerr
			<< "usage: gfm_map_lf_range_oracle WIDTH LINEAR LEN GBWT_LEN TOP BOT "
			   "LINE_RATE ZOFF_CSV FCHR_CSV GFM_HEX\n";
		return 2;
	}
	try {
		initializeCntLut();
		initializeCntBit();
		const uint64_t width = parse_u64(argv[1], "width");
		if(width == 16) return run_oracle<uint16_t>(argv);
		if(width == 32) return run_oracle<uint32_t>(argv);
		if(width == 64) return run_oracle<uint64_t>(argv);
		throw std::runtime_error("width must be 16, 32, or 64");
	} catch(const std::exception& error) {
		std::cerr << "oracle error: " << error.what() << '\n';
		return 2;
	}
}
