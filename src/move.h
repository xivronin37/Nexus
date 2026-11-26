#pragma once

#include <string>

#include "board.h"
enum class MoveType {
    Stone, Stick, Flip
};

struct Move {
    bool isPlayerOne;
    int row, col;
    bool orientH;
    MoveType type;
    int stoneChoices;

    bool operator==(const Move& other) const {
        return isPlayerOne == other.isPlayerOne &&
               row == other.row &&
               col == other.col &&
               orientH == other.orientH &&
               type == other.type &&
               stoneChoices == other.stoneChoices;
    }
};

class Mover {
    public:
        void applyMove(Board& board, Move& move);
        bool isLegal(const Board& board, const Move& move);
        std::vector<Move> genMoves(const Board& board, bool isPlayerOne);
        std::vector<Move> genMovesSearch(const Board& board, bool isPlayerOne);
        uint64_t perft(const Board& board, int depth, bool isPlayerOne);
        int completeConnection(const Board& board, const Move& move);
        int floodFill(const Board& board, int r, int c);
        int decode(const StickRef& ref, int r, int c) const;
        int score(const Board& board, const Move& move);
        std::vector<int> stoneNeighbors(const Board& board, int row, int col) const;
        int isGameOver(const Board& board);
        void removeStone(Board& board, int row, int col);
        std::string moveToString(const Move& move);
        void perftDivide(const Board& board, int depth, bool isPlayerOne);
};