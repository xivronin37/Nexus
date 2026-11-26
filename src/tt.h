#pragma once

#include <cstdint>
#include <vector>

struct TTEntry {
    uint64_t key = 0;
    float value = 0.0;
    bool valid = false;
};

class TranspositionTable {
    public:
        TranspositionTable(size_t num_entries = 1048576); 
        bool probe(uint64_t key, TTEntry& entry) const;
        void store(uint64_t key, float value);
        void clear();

    private:
        std::vector<TTEntry> table;
        size_t mask;
        uint64_t lookups = 0;
        uint64_t hits = 0;
};