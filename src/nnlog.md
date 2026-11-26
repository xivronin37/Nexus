# Arcturus 2.0

>[NOTE]: Policy priors were disabled from generations 3 to 5.  
>[NOTE]: Generations with a `.` after the first number are counted as sub-generations, not official.   

*session 1 was denormal slowdown

- I: equal iterations
- T: equal time

| Generation | Self-play games (P1-D-P2) • Time | Avg. time per move • Avg. ply | Validation MSE | NN vs. heuristic (W-D-L • %) | NN vs. prev NN (W-D-L • %) |
|---|---:|---:|---:|---:|---:|
| 0 | 1,000 (508-4-488) • 14.4 min | 0.029s | 0.64835 | — | — |
| 1 | 60 (31-0-29) • 22.8 min | 0.9376s | 0.67391 | 14-5-41 • 27.5% | — |
| 2 | 60 (32-0-28) • 29.1 min | 1.1858s | 0.74856 | 15-3-42 • 27.5% | — |
| 3.1 | — | — | 0.72497 | 41-13-146 • 23.75% | — |
| 3n | 500 (252-0-248) • 12.2 min | 0.0655s | 0.76559 | 41-1-58 • 41.5% | — |
| 4.1e2 | — | — | — | — | 115-0-85 • 57.5% |
| 4 | — | — | 0.44884 | — | 623-0-535 • 53.8% |
| 4r | — | — | — | 42-0-10 • 80.8% | 41-0-9 • 82% |
| 5 | 1,000 (496-0-504) • 4.6 hr | 0.5845s | 0.77069 | 40-0-8 • 83.3% | 63-0-29 • 68.5% |
| 6 | 1,000 (487-0-513) • 6.15 hr | 0.74755s • 29.607 | 0.75864 | 42-0-10 • 80.7% | 162-0-118 • 57.9% |
| 7 | 1,000 (492-0-508) • 8.21 hr* | 1.3s (session 1), 0.7s (session 2) • 28.974 | 0.74561 | 38-0-6 • 86.4% (I), 51-0-17 • 75% (T) | 514-0-436 • 54.1% |
| 8 | 1,000 (527-0-473) • 5.54 hr | 0.6924s • 28.819 | 0.6322 (new), 0.7494 (old)| — | — | — |
| 9 | — | — | — | — | — |
| 10 | — | — | — | — | — |


# Elo Tracker

This is a rough **approximation** based on the data above (I) to give you an idea of its improvement over time.  
The heuristic has an **800 elo** baseline.

| Generation | Elo (approximate) |
|---|---:|
| 4 | 680 |
| 4r | 945 |
| 5 | 1080 |
| 6 | 1135 | 
| 7 | 1165 | 
| 8 | — |
| 9 | — |
| 10 | — | 




