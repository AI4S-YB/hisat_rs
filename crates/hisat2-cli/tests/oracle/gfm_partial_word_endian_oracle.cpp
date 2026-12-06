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
	if(text[0] == '\0' || std::string(text) == "-") return values;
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
void print_list(const char* name, const EList<index_t>& values) {
	std::cout << name << '=';
	for(size_t i = 0; i < values.size(); i++) {
		if(i != 0) std::cout << ',';
		std::cout << static_cast<uint64_t>(values[i]);
	}
	std::cout << '\n';
}

template<typename index_t>
int run_oracle(char** argv) {
	const bool file_big_endian = std::string(argv[2]) == "be";
	if(!file_big_endian && std::string(argv[2]) != "le") {
		throw std::runtime_error("file endian must be le or be");
	}
	const index_t bwt_row = checked_index<index_t>(parse_u64(argv[3], "bwt_row"), "bwt_row");
	const index_t bit_row = checked_index<index_t>(parse_u64(argv[4], "bit_row"), "bit_row");
	const std::vector<uint64_t> zoffs = parse_csv(argv[5], "zoff");
	const std::vector<uint8_t> storage = parse_hex(argv[6]);

	GFM<index_t> gfm(
		"", NULL, NULL, NULL, -1, true, -1, 0, false, false, false, false,
		false, false, false, false, false, false, false, false, false, true);
	const int32_t line_rate = 7;
	const index_t side_size = static_cast<index_t>(1) << line_rate;
	const index_t side_gbwt_size = side_size - static_cast<index_t>(sizeof(index_t) * 6);
	const index_t gbwt_len = (side_gbwt_size << 1) - 1;
	const index_t len = gbwt_len - 17;
	gfm._gh.init(len, gbwt_len, gbwt_len, line_rate, 0, 1, 0, false);
	if(storage.size() != static_cast<size_t>(gfm._gh.gbwtTotSz())) {
		throw std::runtime_error("serialized GFM storage size does not match GFMParams");
	}

	index_t* fchr_storage = new index_t[5]();
	gfm._fchr.init(fchr_storage, 5, true);
	uint8_t* gfm_storage = new uint8_t[storage.size()];
	std::copy(storage.begin(), storage.end(), gfm_storage);
	gfm._gfm.init(gfm_storage, storage.size(), true);
	for(size_t i = 0; i < zoffs.size(); i++) {
		gfm._zOffs.push_back(checked_index<index_t>(zoffs[i], "zoff"));
	}
	gfm.postReadInit(gfm._gh);

	// readIntoMemory assigns the file/host byte-order mismatch to _toBigEndian.
	gfm._toBigEndian = file_big_endian != currentlyBigEndian();
	gfm._usePOPCNTinstruction = true;

	SideLocus<index_t> bwt_locus;
	bwt_locus.initFromRow(bwt_row, gfm.gh(), gfm.gfm());
	SideLocus<index_t> bit_locus;
	bit_locus.initFromRow_bit(bit_row, gfm.gh(), gfm.gfm());

	std::cout << "switch=" << (gfm._toBigEndian ? 1 : 0) << '\n';
	std::cout << "bwt=";
	for(int base = 0; base < 4; base++) {
		if(base != 0) std::cout << ',';
		std::cout << static_cast<uint64_t>(gfm.countBt2Side(bwt_locus, base));
	}
	std::cout << "\nf=" << static_cast<uint64_t>(gfm.countUpTo_bits(bit_locus, true));
	std::cout << "\nm=" << static_cast<uint64_t>(gfm.countUpTo_bits(bit_locus, false)) << '\n';
	print_list("zbytes", gfm._zGbwtByteOffs);
	std::cout << "zbps=";
	for(size_t i = 0; i < gfm._zGbwtBpOffs.size(); i++) {
		if(i != 0) std::cout << ',';
		std::cout << gfm._zGbwtBpOffs[i];
	}
	std::cout << '\n';
	return 0;
}

} // namespace

int main(int argc, char** argv) {
	if(argc != 7) {
		std::cerr << "usage: gfm_partial_word_endian_oracle WIDTH ENDIAN BWT_ROW "
				     "BIT_ROW ZOFF_CSV GFM_HEX\n";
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
