

#include "tt.h"
#include <cmath>
#include <algorithm>
#include <cstddef>

TranspositionTable::TranspositionTable(size_t num_entries) {
    if ((num_entries & (num_entries - 1)) != 0) {
        num_entries = static_cast<size_t>(std::pow(2, std::ceil(std::log2(num_entries))));
    }
    table.resize(num_entries);
    mask = num_entries - 1;
}

bool TranspositionTable::probe(uint64_t key, TTEntry& entry) const {
    size_t index = key & mask;
    if (table[index].valid && table[index].key == key) {
        entry = table[index]; // Found match
        return true;
    }
    return false; // No match found
}

void TranspositionTable::store(uint64_t key, float value) {
    size_t index = key & mask;
    table[index] = TTEntry{key, value, true};
}

void TranspositionTable::clear() {
   std::fill(table.begin(), table.end(), TTEntry{});
}