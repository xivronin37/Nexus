#pragma once

#include "../board.h"
#include "../move.h"
#include "../tt.h"
#include <cstddef>
#include <random>
#include <utility>
#include <vector>
#include <atomic>
#include <cstdint>
#include <unordered_map>
#include <string>

class InferenceEngine;

struct MCTSNode;

struct PolicySearchResult {
    Move move;
    std::vector<std::pair<std::size_t, double>> visitDistribution;
};

struct MoveSlot {
    Move move;
    double prior;
    MCTSNode* child = nullptr;  // nullptr until this move gets expanded
};


struct MCTSNode {
    Board board;
    Move move;
    MCTSNode* parent;
    std::vector<MoveSlot> slots;
    double visits;
    double score;
    bool slotsBuilt = false;  
};

struct HashStats {
    int withinSearch = 0;
    int acrossSearch = 0;
    int totalBoards = 0;
};


class MCTS {
    private:
        Mover mover;
        TranspositionTable tt;
        static inline std::mt19937 gen{std::random_device{}()};
    public:
        InferenceEngine* evaluator = nullptr;
        explicit MCTS(InferenceEngine* evaluator = nullptr)
            : evaluator(evaluator) {}
        void setEvaluator(InferenceEngine* value) { evaluator = value; }
        void setPolicyPriorsEnabled(bool enabled) {
            policyPriorsEnabled = enabled;
        }
        std::unordered_map<uint64_t, std::pair<std::string, uint64_t>> compareMap;
        double priorScale = 30;
        double cPuct = 1.414;
        int maxDepth = 0;
        int repeats = 0;
        int withinSearch = 0;
        int acrossSearch = 0;
        int totalBoards = 0;
        uint64_t searchId = 0;
        std::vector<uint64_t> prunedByDepth = std::vector<uint64_t>(64, 0);
        std::vector<uint64_t> expandedByDepth = std::vector<uint64_t>(64, 0);
        void search(MCTSNode* node, Board board, int depth = 0, int pruneK = 0);
        void backpropagate(MCTSNode* node, double result);
        double evaluate(Board& board);
        void deleteTree(MCTSNode* node);
        Move findBestMove(Board board, int iterations, int pruneK = 0);
        PolicySearchResult findBestMoveWithVisitDistribution(
            Board board,
            int iterations,
            double temperature, int pruneK = 0);
        Move stochasticFindBestMove(Board board, int iterations, double temperature, int pruneK = 0);
        Move pickMove(Board board, int idx);
        void recordBoard(const Board& board);
        HashStats printHashStats();
    private:
        bool policyPriorsEnabled = true;
};

std::size_t policyActionIndex(const Move& move);