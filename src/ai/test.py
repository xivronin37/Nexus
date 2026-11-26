import torch
import network as nt
from network import fromExport, createDuplicate, canonicalizeFeatures
from learn import train, exportCheckpoint, evalCkptOnHoldout, exportOnnx, buildScores, loadReplayBuffers, lambdaReturn
import os
import numpy as np
import math
from sklearn.metrics import roc_auc_score
from tools import constantPredictor, evalModelPerformance
import random
import zlib
import onnx

net = nt.Network()
script_dir = os.path.dirname(os.path.abspath(__file__))

FIVE_PATH = os.path.abspath(
    os.path.join(script_dir, "..", "..", "arcturus_weights_gen5.pt")
)

SIX_PATH = os.path.abspath(
    os.path.join(script_dir, "..", "..", "arcturus_weights_gen6.pt")
)

SEVEN_PATH = os.path.abspath(
    os.path.join(script_dir, "..", "..", "arcturus_weights_gen7.pt")
)

EIGHT_PATH = os.path.abspath(
    os.path.join(script_dir, "..", "..", "arcturus_weights_gen8.pt")
)

EVAL_PATH = os.path.abspath(os.path.join(script_dir, "eval_comparison_14ch.pt"))

MODEL_PATH = os.path.abspath(os.path.join(script_dir, "..", "..", "arcturus_weights_gen4.onnx"))

NEW_MODEL_PATH = os.path.abspath(
    os.path.join(script_dir, "..", "..", "arcturus_weights_gen6.onnx")
)

PRIORS_PATH = os.path.join(script_dir, "priorsData_gen6.pt")

WEIGHTS_PATH = os.path.abspath(
    os.path.join(script_dir, "..", "..", "arcturus_weights_gen6.pt")
)

SCRATCH_PATH = os.path.abspath(
    os.path.join(script_dir, "..", "..", "arcturus_weights_frac25.pt")
)

DEST_PATH = os.path.join(script_dir, "compactPriorsData_gen3.pt")

HOLDOUT_PATH = os.path.join(script_dir, "nn_holdout.pt")

CHECKPOINT_PATH = os.path.join(script_dir, "..", "..", "arcturus_weights_gen4.pt")
BUFFER_PATH = os.path.join(script_dir, "replay_buffer_14ch.pt")
V_PATH = os.path.join(script_dir, "V.pt")
LAMBDA_PATH = os.path.join(script_dir, "lambda1.pt")
SAMPLE_TRAIN_SIZE = 50000



# checkpoints = [1]

# for num in checkpoints:
#     ptPath = os.path.abspath(os.path.join(script_dir, "checkpoints", "gen4", f"e{num}.pt"))
#     onnxPath = os.path.abspath(os.path.join(script_dir, "..", "..", f"gen6_e{num}.onnx"))
#     exportCheckpoint(ptPath, onnxPath)s
# constDict, evalDict = evalCkptOnHoldout(HOLDOUT_PATH, CHECKPOINT_PATH)

# value, policy = loadReplayBuffers()
# print(f"Length: {len(value)}")
# valueIds = set(gameId for _, _, gameId, _, _ in value)
# print(f"Found {len(valueIds)} unique games")

def parseDebug(line):
    new = line.strip().split()
    parsedDict = {}
    for item in new:
        idx, value = item.split(":")
        parsedDict[int(idx)] = float(value)
    
    return parsedDict

# net = nt.Network()
# net.loadModel(WEIGHTS_PATH)
# net.eval()

# valueBuffer, policyBuffer = loadReplayBuffers()
# value, policy = loadReplayBuffers()

# unique = set(uniqueId for _, _, uniqueId, _, _ in value)
# # print(f"Number of games: {len(unique)}")
# lambdaOut, storedTargets = lambdaReturn(0.8)
# mismatches = 0

# for i in range(len(lambdaOut)):
#     if lambdaOut[i][1] != storedTargets[i]:
#         mismatches += 1
    

# VDict = torch.load(V_PATH, weights_only=False)
# V = VDict["V"]

# assert len(V) == len(storedTargets), "Cannot compute statistics with mismatched length."
# runningLoss = 0
# for i in range(len(V)):
#     runningLoss += (V[i] - storedTargets[i]) ** 2

# mse = runningLoss / len(V)

# corr = np.corrcoef(V, storedTargets)[0, 1]

# print(f"Min V: {min(V)}")
# print(f"Max V: {max(V)}")
# print(f"Mean V: {sum(V) / len(V)}")
# print(f"MSE: {mse}")
# print(f"Correlation: {corr}")
# print(f"Mismatches: {mismatches}")

newHoldoutPath = os.path.join(script_dir, "nn_holdoutgen7.pt")

# evalCkptOnHoldout(HOLDOUT_PATH, FIVE_PATH)
# evalCkptOnHoldout(HOLDOUT_PATH, SIX_PATH)
# evalCkptOnHoldout(HOLDOUT_PATH, SEVEN_PATH)

# evalCkptOnHoldout(newHoldoutPath, FIVE_PATH)
# evalCkptOnHoldout(newHoldoutPath, SIX_PATH)
# evalCkptOnHoldout(newHoldoutPath, SEVEN_PATH)
# evalCkptOnHoldout(HOLDOUT_PATH, EIGHT_PATH)

newFile = os.path.join(script_dir, "testGen7.pt")

evalCkptOnHoldout(HOLDOUT_PATH, newFile)
evalCkptOnHoldout(newHoldoutPath, newFile)






















































    


