## Gen 4

**cTrain**: -0.04880  
**cVal**: -0.04294  
**oracleMse**: 0.99816  
**fairMse**: 0.99819  
**distShift**: 0.00586  
-----
Trainable parameters in trunk: 87,429  
Epoch 1/6, Avg Training MSE: 0.44280, Validation MSE: 0.44884, Ratio: 0.4496584679976552, R^2: 0.5503415320023448  
Epoch 2/6, Avg Training MSE: 0.34312, Validation MSE: 0.46487, Ratio: 0.4657100911557448, R^2: 0.5342899088442552  
Epoch 3/6, Avg Training MSE: 0.28549, Validation MSE: 0.50096, Ratio: 0.5018646226608571, R^2: 0.4981353773391429  
Epoch 4/6, Avg Training MSE: 0.24562, Validation MSE: 0.48877, Ratio: 0.48965451670126714, R^2: 0.5103454832987329  
Epoch 5/6, Avg Training MSE: 0.22332, Validation MSE: 0.50893, Ratio: 0.5098481798413695, R^2: 0.49015182015863046  
Epoch 6/6, Avg Training MSE: 0.20189, Validation MSE: 0.51300, Ratio: 0.513934033343558, R^2: 0.486065966656442  

## Gen 5
**cTrain**: -0.02991  
**cVal**: -0.04203  
**oracleMse**: 0.99823  
**fairMse**: 0.99838  
**distShift**: 0.01213  
-----
Trainable parameters in trunk: 87,429
Epoch 1/15, Avg Training MSE: 0.39837, Validation MSE: 0.41784, Ratio: 0.4185195381177302, R^2: 0.5814804618822698  
Epoch 2/15, Avg Training MSE: 0.30598, Validation MSE: 0.47502, Ratio: 0.4757899270373345, R^2: 0.5242100729626655  
Epoch 3/15, Avg Training MSE: 0.23864, Validation MSE: 0.51399, Ratio: 0.5148280424135687, R^2: 0.4851719575864313  
Epoch 4/15, Avg Training MSE: 0.18204, Validation MSE: 0.57529, Ratio: 0.5762221220581601, R^2: 0.42377787794183985  
Epoch 5/15, Avg Training MSE: 0.16147, Validation MSE: 0.58768, Ratio: 0.5886293098981848, R^2: 0.41137069010181515  
Epoch 6/15, Avg Training MSE: 0.13775, Validation MSE: 0.65522, Ratio: 0.6562867770423062, R^2: 0.3437132229576938  
Early stopping after 6 epochs; neither head improved its own validation metric.  
Restored best value head at epoch 1; validation MSE: 0.41784.  

cTrain: -0.03000  
cVal: -0.02222  
oracleMse: 0.99951  
fairMse: 0.99957  
distShift: 0.00778  
-----
Trainable parameters in trunk: 87,429  
Epoch 1/6, Avg Training MSE: 0.66768, Validation MSE: 0.99912, Ratio: 0.99955600012326, R^2: 0.00044399987674004215  
Epoch 2/6, Avg Training MSE: 0.40229, Validation MSE: 1.26185, Ratio: 1.2623927811559907, R^2: -0.26239278115599074  
Epoch 3/6, Avg Training MSE: 0.22545, Validation MSE: 1.38666, Ratio: 1.3872567715451674, R^2: -0.38725677154516736  
Epoch 4/6, Avg Training MSE: 0.16056, Validation MSE: 1.44854, Ratio: 1.4491643908338325, R^2: -0.4491643908338325  
Epoch 5/6, Avg Training MSE: 0.13824, Validation MSE: 1.49355, Ratio: 1.4942013120102884, R^2: -0.4942013120102884  
Epoch 6/6, Avg Training MSE: 0.11714, Validation MSE: 1.49578, Ratio: 1.4964309423707431, R^2: -0.49643094237074314  
Early stopping after 6 epochs; neither head improved its own validation metric.  
Restored best value head at epoch 1; validation MSE: 0.99912.  

cTrain: -0.02143  
cVal: -0.02365  
oracleMse: 0.99944  
fairMse: 0.99945  
distShift: 0.00222  
-----
Trainable parameters in trunk: 87,429  
Seed: 1792304701508461600  
Augmented data duration: 21.6147s  
Epoch 1/15, Avg Training MSE: 0.92310, Validation MSE: 0.87776, Ratio: 0.8782515587576777, R^2: 0.12174844124232231  
Augmented data duration: 22.9854s  
Epoch 2/15, Avg Training MSE: 0.89130, Validation MSE: 0.87303, Ratio: 0.8735140558640543, R^2: 0.12648594413594572  
Augmented data duration: 24.5369s  
Epoch 3/15, Avg Training MSE: 0.88097, Validation MSE: 0.86715, Ratio: 0.8676336563671551, R^2: 0.13236634363284494  
Augmented data duration: 20.4119s  
Epoch 4/15, Avg Training MSE: 0.87177, Validation MSE: 0.87202, Ratio: 0.8725015216723563, R^2: 0.12749847832764372  
Augmented data duration: 22.1782s  
Epoch 5/15, Avg Training MSE: 0.85174, Validation MSE: 0.91143, Ratio: 0.9119382324953946, R^2: 0.08806176750460537  
Augmented data duration: 21.6434s  
Epoch 6/15, Avg Training MSE: 0.81488, Validation MSE: 0.93704, Ratio: 0.9375639039592971, R^2: 0.06243609604070288  
Augmented data duration: 20.5175s  
Epoch 7/15, Avg Training MSE: 0.77427, Validation MSE: 0.91518, Ratio: 0.9156877865957562, R^2: 0.08431221340424377  
Early stopping after 7 epochs; neither head improved its own validation metric.  
Restored best value head at epoch 3; validation MSE: 0.86715. 

Gen4 vs. self (priorScale 30, 1):
41-0-9 | 82%

Gen4 vs. heuristic (priorScale 30, 1):
42-0-10 | 80.7%

Gen5 vs. gen4 (priorScale 30, 30):
43-0-67 | 39.1%

cTrain: -0.01733  
cVal: -0.02029  
oracleMse: 0.99959  
fairMse: 0.99960  
distShift: 0.00296  
-----
Trainable parameters in trunk: 87,429  
Seed: 1792455264702646000  
Augmented data duration: 24.5782s  
Epoch 1/15, Avg Training MSE: 0.80686, Validation MSE: 0.77452, Ratio: 0.7748296360220496, R^2: 0.22517036397795043  
Augmented data duration: 24.8293s  
Epoch 2/15, Avg Training MSE: 0.77708, Validation MSE: 0.77069, Ratio: 0.7710013670836676, R^2: 0.22899863291633238  
Augmented data duration: 19.9999s   
Epoch 3/15, Avg Training MSE: 0.76857, Validation MSE: 0.77751, Ratio: 0.7778216461483225, R^2: 0.2221783538516775  
Augmented data duration: 21.5677s  
Epoch 4/15, Avg Training MSE: 0.75217, Validation MSE: 0.77874, Ratio: 0.7790536706006299, R^2: 0.2209463293993701  
Augmented data duration: 28.2862s  
Epoch 5/15, Avg Training MSE: 0.72562, Validation MSE: 0.78115, Ratio: 0.7814652470033208, R^2: 0.21853475299667924  
Augmented data duration: 27.1533s  
Epoch 6/15, Avg Training MSE: 0.70128, Validation MSE: 0.81399, Ratio: 0.814315806625895, R^2: 0.18568419337410502  
Early stopping after 6 epochs; neither head improved its own validation metric.  
Restored best value head at epoch 2; validation MSE: 0.77069.  

