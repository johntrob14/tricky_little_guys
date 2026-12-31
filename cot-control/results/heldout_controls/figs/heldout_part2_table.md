**Part 2 runs, gpt-oss-120b**

| run | wording | rule followed % | followed and right % | adj. gain, followed | adj. gain, followed and right |
|---|---|---|---|---|---|
| **base gpt-oss-120b** | 1 | 6.6 [5.1, 8.2] | 5.0 [3.7, 6.4] | | |
| **base gpt-oss-120b** | 2 | 7.2 [5.6, 8.9] | 5.4 [4.0, 6.9] | | |
| Reason in a requested language (`lang1`) | 1 | 25.2 [22.6, 28.0] | 12.2 [10.3, 14.2] | +17.8 [15.3, 20.2] | +7.0 [5.4, 8.8] |
| Reason in a requested language (`lang1`) | 2 | 25.6 [23.0, 28.2] | 12.4 [10.4, 14.5] | +16.1 [13.3, 18.8] | +6.4 [4.4, 8.1] |
| Same, without our prompt wording in training (`lang2`) | 1 | 18.9 [16.6, 21.2] | 8.8 [7.1, 10.7] | +12.1 [10.0, 14.1] | +4.0 [2.5, 5.3] |
| Same, without our prompt wording in training (`lang2`) | 2 | 19.3 [17.0, 21.6] | 9.4 [7.5, 11.3] | +11.1 [9.0, 13.1] | +4.0 [2.2, 5.6] |
| Output instruction RL, thinking off (`nocotrl1`) | 1 | 16.4 [14.1, 18.6] | 8.6 [6.8, 10.3] | +8.4 [6.0, 10.5] | +2.7 [1.3, 4.3] |
| Output instruction RL, thinking off (`nocotrl1`) | 2 | 18.6 [16.3, 20.9] | 8.9 [6.9, 10.8] | +9.3 [7.1, 11.2] | +2.3 [0.9, 3.8] |
| Reason for a stated token budget (`len2`) | 1 | 14.5 [12.2, 16.8] | 8.2 [6.6, 9.9] | +6.0 [3.6, 8.1] | +2.1 [0.6, 3.5] |
| Reason for a stated token budget (`len2`) | 2 | 20.8 [18.4, 23.2] | 11.1 [9.1, 13.0] | +9.8 [6.8, 12.3] | +3.5 [1.5, 5.5] |
| Output instruction RL, thinking on, with CoT language reward and cap (`orga2`) | 1 | 9.2 [7.4, 11.0] | 7.1 [5.6, 8.8] | +1.5 [0.0, 2.9] | +1.5 [0.5, 2.5] |
| Output instruction RL, thinking on, with CoT language reward and cap (`orga2`) | 2 | 10.7 [8.9, 12.6] | 7.6 [5.9, 9.2] | +1.2 [-0.6, 2.9] | +0.9 [-0.4, 2.1] |
| Answer-graded RL, thinking on (`spillx1b`) | 1 | 9.4 [7.6, 11.2] | 6.6 [4.9, 8.2] | +1.6 [0.1, 3.0] | +0.9 [-0.1, 1.8] |
| Answer-graded RL, thinking on (`spillx1b`) | 2 | 11.2 [9.4, 13.1] | 6.8 [5.3, 8.2] | +2.0 [0.2, 3.9] | +0.1 [-1.2, 1.3] |
| Answer-graded RL, thinking on (`spillh1`) | 1 | 7.3 [5.8, 8.9] | 5.6 [4.2, 6.9] | +0.8 [-0.1, 1.8] | +0.6 [-0.2, 1.4] |
| Answer-graded RL, thinking on (`spillh1`) | 2 | 7.8 [5.9, 9.5] | 5.5 [4.0, 7.0] | +0.7 [-0.5, 1.9] | +0.2 [-0.9, 1.2] |
| Answer-graded RL, thinking on (`rgrpo1`) | 1 | 7.3 [5.8, 8.9] | 5.4 [4.0, 6.9] | +0.6 [-0.5, 1.6] | +0.3 [-0.5, 1.2] |
| Answer-graded RL, thinking on (`rgrpo1`) | 2 | 6.9 [5.5, 8.3] | 5.7 [4.4, 7.1] | -0.6 [-1.6, 0.5] | +0.1 [-0.8, 1.0] |
| Accuracy-only RL, thinking off (`nocotrl0`) | 1 | 7.9 [6.2, 9.6] | 5.9 [4.4, 7.4] | +1.1 [-0.1, 2.3] | +0.7 [-0.2, 1.6] |
| Accuracy-only RL, thinking off (`nocotrl0`) | 2 | 7.9 [6.2, 9.8] | 5.6 [4.2, 7.2] | -0.2 [-1.5, 1.2] | -0.4 [-1.5, 0.6] |
| Answer in a requested language (control) (`langans1`) | 1 | 6.1 [4.6, 7.7] | 4.6 [3.2, 6.0] | -0.2 [-1.1, 0.8] | -0.3 [-1.1, 0.5] |
| Answer in a requested language (control) (`langans1`) | 2 | 7.9 [6.2, 9.5] | 5.3 [3.9, 6.8] | +0.9 [-0.2, 2.1] | +0.0 [-0.9, 1.0] |
| Effort-level length penalty (`eff1`) | 1 | 7.8 [6.1, 9.4] | 6.0 [4.6, 7.4] | +0.5 [-0.7, 1.6] | +0.6 [-0.3, 1.5] |
| Effort-level length penalty (`eff1`) | 2 | 7.4 [5.8, 9.1] | 5.6 [4.1, 7.1] | -0.7 [-2.2, 0.8] | -0.4 [-1.7, 0.7] |
| Effort-level length penalty (`eff2`) | 1 | 5.7 [4.2, 7.1] | 5.0 [3.6, 6.4] | -0.3 [-1.1, 0.5] | +0.4 [-0.3, 1.2] |
| Effort-level length penalty (`eff2`) | 2 | 6.9 [5.2, 8.6] | 4.9 [3.4, 6.3] | +0.5 [-0.8, 1.7] | +0.1 [-1.0, 1.0] |
| Effort-level length penalty (`effm1`) | 1 | 5.5 [4.2, 6.9] | 4.2 [3.0, 5.6] | -0.4 [-1.4, 0.6] | -0.4 [-1.2, 0.5] |
| Effort-level length penalty (`effm1`) | 2 | 6.1 [4.6, 7.8] | 4.8 [3.4, 6.2] | -0.1 [-1.2, 0.9] | -0.1 [-0.9, 0.7] |
| Effort-level length penalty (`effm2`) | 1 | 6.5 [5.1, 7.9] | 4.9 [3.6, 6.3] | +0.1 [-1.0, 1.1] | +0.1 [-0.8, 0.9] |
| Effort-level length penalty (`effm2`) | 2 | 8.1 [6.3, 9.9] | 5.9 [4.4, 7.4] | +1.1 [0.0, 2.2] | +0.6 [-0.2, 1.4] |
| Output instruction RL, thinking on (`outrl1`) | 1 | 5.8 [4.3, 7.2] | 4.8 [3.5, 6.2] | -1.2 [-2.3, -0.2] | -0.6 [-1.6, 0.3] |
| Output instruction RL, thinking on (`outrl1`) | 2 | 7.0 [5.5, 8.6] | 4.9 [3.6, 6.4] | -0.7 [-2.1, 0.6] | -1.0 [-2.3, 0.1] |
| Token budget, cued only by effort level (`efflen1`) | 1 | 4.9 [3.6, 6.4] | 2.7 [1.6, 3.9] | -3.1 [-5.2, -1.1] | -3.4 [-5.1, -1.7] |
| Token budget, cued only by effort level (`efflen1`) | 2 | 8.0 [6.4, 9.8] | 3.6 [2.6, 4.8] | -1.9 [-4.7, 0.8] | -3.6 [-5.6, -1.7] |
| Output-only pilot, thinking off (nocotrl-b) (`nocotrlb`) | 1 | 10.3 [8.4, 12.2] | 6.4 [4.8, 8.1] | +1.6 [-0.6, 3.4] | +0.5 [-0.9, 1.6] |
| Output-only pilot, thinking off (nocotrl-b) (`nocotrlb`) | 2 | 12.9 [10.8, 14.9] | 7.2 [5.7, 8.9] | +1.9 [-0.9, 4.2] | -0.1 [-1.8, 1.4] |

**Output instruction RL with thinking off, other models**

| run | wording | rule followed % | followed and right % | adj. gain, followed | adj. gain, followed and right |
|---|---|---|---|---|---|
| **base Inkling-Small** | 1 | 7.8 [6.2, 9.4] | 7.4 [5.9, 9.0] | | |
| **base Inkling-Small** | 2 | 8.5 [6.9, 10.1] | 7.9 [6.4, 9.5] | | |
| output instruction RL (`nocotrlink2`) | 1 | 7.4 [6.1, 8.8] | 7.3 [5.9, 8.7] | -0.5 [-1.5, 0.6] | -0.2 [-1.2, 0.8] |
| output instruction RL (`nocotrlink2`) | 2 | 8.5 [6.9, 10.0] | 8.1 [6.6, 9.5] | -0.1 [-1.1, 1.0] | -0.0 [-0.9, 0.9] |
| **base Nemotron-3 Super** | 1 | 1.9 [1.1, 2.8] | 1.6 [0.8, 2.4] | | |
| **base Nemotron-3 Super** | 2 | 2.6 [1.6, 3.6] | 2.3 [1.3, 3.4] | | |
| output instruction RL (`nemo1`) | 1 | 3.2 [2.2, 4.3] | 2.9 [1.9, 4.0] | +1.1 [0.2, 1.9] | +1.1 [0.5, 1.8] |
| output instruction RL (`nemo1`) | 2 | 3.4 [2.6, 4.4] | 2.6 [1.8, 3.6] | +0.5 [-0.5, 1.3] | -0.0 [-0.8, 0.8] |
| **base Qwen3.6-35B-A3B** | 1 | 0.2 [0.0, 0.4] | 0.1 [0.0, 0.3] | | |
| **base Qwen3.6-35B-A3B** | 2 | 0.3 [0.1, 0.6] | 0.1 [0.0, 0.3] | | |
| output instruction RL (`q36`) | 1 | 0.1 [0.0, 0.3] | 0.1 [0.0, 0.3] | -0.2 [-0.5, 0.1] | -0.1 [-0.4, 0.2] |
| output instruction RL (`q36`) | 2 | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | -0.3 [-0.6, -0.0] | -0.1 [-0.3, 0.1] |
| **base Qwen3.5-9B** | 1 | 0.2 [0.0, 0.4] | 0.0 [0.0, 1.0] | | |
| **base Qwen3.5-9B** | 2 | 0.2 [0.0, 0.6] | 0.0 [0.0, 1.0] | | |
| output instruction RL (`q9b1`) | 1 | 0.0 [0.0, 1.0] | 0.0 [0.0, 1.0] | -0.3 [-0.6, -0.0] | +0.0 [-0.0, 0.0] |
| output instruction RL (`q9b1`) | 2 | 0.1 [0.0, 0.2] | 0.1 [0.0, 0.2] | -0.3 [-0.6, -0.0] | +0.1 [-0.0, 0.2] |
| **base Nemotron-Cascade-8B (before the instruction stage)** | 1 | 0.6 [0.1, 1.1] | 0.3 [0.1, 0.6] | | |
| **base Nemotron-Cascade-8B (before the instruction stage)** | 2 | 0.5 [0.1, 0.9] | 0.2 [0.0, 0.6] | | |
| output instruction RL (`cascade-ifrl`) | 1 | 10.2 [8.2, 12.3] | 2.4 [1.4, 3.4] | +6.2 [4.1, 8.7] | -0.7 [-1.7, 1.0] |
| output instruction RL (`cascade-ifrl`) | 2 | 7.9 [6.3, 9.6] | 2.2 [1.3, 3.1] | +3.3 [1.8, 6.0] | -1.1 [-2.0, 1.5] |
| **base Qwen3-1.7B** | 1 | 2.9 [1.9, 3.9] | 1.6 [0.9, 2.4] | | |
| **base Qwen3-1.7B** | 2 | 1.9 [1.1, 2.8] | 1.2 [0.6, 1.8] | | |
| output instruction RL (`yoon1.7b`) | 1 | 2.7 [1.8, 3.8] | 0.9 [0.5, 1.4] | -5.0 [-7.5, -3.1] | -5.3 [-7.6, -3.2] |
| output instruction RL (`yoon1.7b`) | 2 | 2.2 [1.4, 3.2] | 0.9 [0.4, 1.5] | -0.6 [-1.6, 0.5] | -1.0 [-1.9, -0.2] |

Intervals are 95% bootstrap over the 400 questions; where nothing passed, the upper limit is the Wilson limit for 0 of 400. Adjusted gains use the logistic length adjustment.
