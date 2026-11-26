
#include <cctype>
#include <stdexcept>

#include "board.h"

int stoneIndex(int row, int col) {
    return row * 12 + col;
}

int hStickIndex(int row, int col) {
    return row * 11 + col;
}

int vStickIndex(int row, int col) {
    return col * 11 + row;
}

int Board::degree(int row, int col) const {
    int degree = 0;
    int left = hStickIndex(row, col - 1);
    int right = hStickIndex(row, col);
    int up = vStickIndex(row - 1, col);
    int down = vStickIndex(row, col);

    if (col != 0 && hStickSet.test(left)) {
        degree++;
    }
    if (col != 11 && hStickSet.test(right)) {
        degree++;
    }
    if (row != 0 && vStickSet.test(up)) {
        degree++;
    }
    if (row != 11 && vStickSet.test(down)) {
        degree++;
    }

    return degree;
}

std::vector<StickRef> Board::findConnections(int row, int col) const {
    std::vector<StickRef> connections;
    int left = hStickIndex(row, col - 1);
    int right = hStickIndex(row, col);
    int up = vStickIndex(row - 1, col);
    int down = vStickIndex(row, col);

    if (col != 0 && hStickSet.test(left)) {
        connections.push_back(StickRef{true, left});
    }
    if (col != 11 && hStickSet.test(right)) {
        connections.push_back(StickRef{true, right});
    }
    if (row != 0 && vStickSet.test(up)) {
        connections.push_back(StickRef{false, up});
    }
    if (row != 11 && vStickSet.test(down)) {
        connections.push_back(StickRef{false, down});
    }

    return connections;
}

std::pair<int, int> Board::parseCoord(const std::string& s) {
    if (s.size() <= 1) return {-1, -1};
    int rank = 0;
    try {
        std::string rankStr = s.substr(1);
        for (char c : rankStr) {
            if (!std::isdigit(c)) {
                throw std::runtime_error("Invalid move");
            }
        }
        rank = std::stoi(rankStr);
    } catch (...){
        return {-1, -1};
    }

    char fileChar = s[0];

    if (fileChar < 'a' || fileChar > 'l' || rank < 1 || rank > 12) {
        return {-1, -1}; 
    }

    int file = fileChar - 'a';
    rank--;
    return {file, rank};
}

void Board::reset() {
    *this = Board{};
}

inline uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t combine(uint64_t seed, uint64_t v) {
    return mix64(seed ^ (v + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2)));
}

uint64_t Board::getHash() const {
    std::hash<std::bitset<144>> hash144;
    std::hash<std::bitset<132>> hash132;

   uint64_t h = 0x9e3779b97f4a7c15ULL;
    h = combine(h, hash144(stoneSet));
    h = combine(h, hash144(stoneOwner));
    h = combine(h, hash132(hStickSet));
    h = combine(h, hash132(hStickOwner));
    h = combine(h, hash132(vStickSet));
    h = combine(h, hash132(vStickOwner));

    h = combine(h, isPlayerOne ? 1 : 0);
    h = combine(h, static_cast<uint64_t>(static_cast<int64_t>(stonesOne)));
    h = combine(h, static_cast<uint64_t>(static_cast<int64_t>(sticksOne)));
    h = combine(h, static_cast<uint64_t>(static_cast<int64_t>(ptsOne)));
    h = combine(h, static_cast<uint64_t>(static_cast<int64_t>(stonesTwo)));
    h = combine(h, static_cast<uint64_t>(static_cast<int64_t>(sticksTwo)));
    h = combine(h, static_cast<uint64_t>(static_cast<int64_t>(ptsTwo)));

    for (size_t i = 0; i < 6; ++i) {
        int idx = i < recentlyFlipped.size() ? recentlyFlipped[i] : -1;
        h = combine(h, static_cast<uint64_t>(static_cast<int64_t>(idx)));
    }
    return h ? h : 1;   // keep 0 free as the "empty" marker | hash and export must be edited together to prevent asynchronous mismatches
}

std::string Board::exportToString() const {
    std::string stones = stoneSet.to_string();
    std::string sOwner = stoneOwner.to_string();
    std::string hSticks = hStickSet.to_string();
    std::string hSOwner = hStickOwner.to_string();
    std::string vSticks = vStickSet.to_string();
    std::string vSOwner = vStickOwner.to_string();
    std::string result = stones + ' '
              + sOwner + ' '
              + hSticks + ' '
              + hSOwner + ' '
              + vSticks + ' '
              + vSOwner + ' '
              + (isPlayerOne ? "1" : "0") + ' '
              + std::to_string(stonesOne) + ' '
              + std::to_string(sticksOne) + ' '
              + std::to_string(ptsOne) + ' '
              + std::to_string(stonesTwo) + ' '
              + std::to_string(sticksTwo) + ' '
              + std::to_string(ptsTwo);
    for (std::size_t i = 0; i < 6; ++i) {
        const int flippedIndex =
            i < recentlyFlipped.size()
                ? recentlyFlipped[i]
                : -1;
        result += ' ' + std::to_string(flippedIndex);
    }
    return result;
}