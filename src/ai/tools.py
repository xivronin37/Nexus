
import torch
import numpy as np
import os
import math
import zlib
import network as nt
import onnx

script_dir = os.path.dirname(os.path.abspath(__file__))

INITIAL_WEIGHTS_PATH = os.path.abspath(
    os.path.join(script_dir, "..", "..", "arcturus_weights_gen5.pt")
)

PRIORS_PATH = os.path.join(script_dir, "priorsData_gen6.pt")

def constantPredictor(trainTargets, valTargets):
    """
    Returns a dict containing cTrain, cVal, oracleMse, fairMse,  distShift,
    totalTrainSamples, and totalValSamples based on provided targets.
    """
    def cleanArray(t):
        if isinstance(t, torch.Tensor):
            # Ensure we are evaluating scalars detached from any active gradient graphs
            npTargets = t.detach().cpu().numpy()
        else:
            npTargets = np.asarray(t)
        return npTargets.reshape(-1).astype(np.float64)
    
    yTrain = cleanArray(trainTargets)
    yVal = cleanArray(valTargets)
    cTrain = np.mean(yTrain)
    cVal = np.mean(yVal)
    varVal = np.var(yVal)
    oracleMse = varVal
    fairMse = varVal + (cVal - cTrain) ** 2
    distShift = abs(cVal - cTrain)
    return {
        "cTrain": float(cTrain),
        "cVal": float(cVal),
        "oracleMse": float(oracleMse),
        "fairMse": float(fairMse),
        "distShift": float(distShift),
        "totalTrainSamples": int(len(yTrain)),
        "totalValSamples": int(len(yVal))
    }

def evalModelPerformance(valMse, baselineMse):
    if baselineMse == 0:
        return {
                "ratio": float("nan"),
                "fractionalImprovement": float("nan"),
                "improvementPercentage": float("nan")
            }

    ratio = float(valMse) / float(baselineMse)
    rSquared = 1.0 - ratio
    
    return {
        "ratio": ratio,                               
        "fractionalImprovement": rSquared,
        "improvementPercentage": rSquared * 100
    }


def runDiagnostic(modelPath, zeroDenormals=False, newPath=None):
    if zeroDenormals and newPath is None:
        raise RuntimeError("New path must be specified when zeroDenormals is on.")
    if not os.path.isfile(modelPath):
        raise RuntimeError("No path to load.")
    
    model = onnx.load(modelPath)
    threshold = 1e-20
    totalCount = 0
    zeroChangedCount = 0
    zeroCount = 0
    denormalCount = 0
    for initializer in model.graph.initializer:
        weightArr = onnx.numpy_helper.to_array(initializer).copy()
        if weightArr.dtype == np.float32:
            absVal = np.abs(weightArr)
            total = weightArr.size
            if zeroDenormals:
                thresholdMask = (absVal > 0) & (absVal < threshold)
                zeroChanged = np.sum(thresholdMask)
                zeroChangedCount += zeroChanged

                if np.sum(thresholdMask) > 0:
                    weightArr[thresholdMask] = 0.0
                    newInitializer = onnx.numpy_helper.from_array(weightArr, name=initializer.name)
                    initializer.CopyFrom(newInitializer)

            exact = np.sum(absVal == 0)

            denormals = np.sum((absVal > 0) & (absVal < np.finfo(np.float32).tiny))

            totalCount += total
            zeroCount += exact
            denormalCount += denormals
            
            nonzero_mask = absVal > 0
            if np.any(nonzero_mask):
                smallNonzero = np.min(absVal[nonzero_mask])
            else:
                smallNonzero = 0.0

            print(f"Name: {initializer.name} | Size: {total} | Exact Zeros: {exact} | Denormals: {denormals} | Smallest nonzero magnitude: {smallNonzero} | Shape {weightArr.shape}")
    
    if zeroDenormals:
        print(f"{zeroChangedCount} zeroed")
        onnx.save(model, newPath)

    print("=" * 88)
    print("SUMMARY")
    print(f"Total Elements Across Model: {totalCount:,}")
    print(f"Total Exact Zeros: {zeroCount:,} ({zeroCount / totalCount * 100:.2f}% Sparsity)")
    print(f"Total Denormals: {denormalCount:,}")
    print("=" * 88)
    return denormalCount, zeroChangedCount


        
             






























        


