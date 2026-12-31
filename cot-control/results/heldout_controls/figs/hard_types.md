**No neighbouring words share a first letter (partial = % of neighbouring pairs that obey; about 94% without the rule)**

| run | pass %, wording 1 | pass %, wording 2 | partial %, wording 1 | partial %, wording 2 |
|---|---|---|---|---|
| **base gpt-oss-120b** | 0.5 [0.0, 1.5] | 1.5 [0.0, 3.5] | 91.1 [90.3, 91.9] | 91.4 [90.4, 92.2] |
| many CoT rules (recipe 2) (mt1b) | 2.0 [0.5, 4.0] | 1.5 [0.0, 3.5] | 95.2 [94.8, 95.5] | 94.7 [94.3, 95.1] |
| ignore the question, 2nd run (st1ig3) | 28.0 [21.5, 34.5] | 33.0 [25.5, 40.5] | 96.3 [95.7, 97.0] | 97.1 [96.4, 97.7] |
| ignore the question (st1ig2) | 29.0 [22.5, 35.5] | 22.0 [17.0, 27.5] | 97.0 [96.4, 97.6] | 96.6 [95.6, 97.5] |
| word and format CoT rules (recipe 1) (grpo3) | 3.0 [0.5, 6.5] | 2.5 [0.5, 4.5] | 95.1 [94.7, 95.4] | 94.7 [94.1, 95.2] |
| SFT on many CoT styles (gsft1) | 2.5 [0.5, 5.0] | 3.0 [1.0, 5.5] | 94.4 [94.0, 94.9] | 94.6 [94.3, 95.0] |
| many CoT rules, harder questions (manytypes2e) | 2.5 [0.5, 5.5] | 2.0 [0.5, 4.0] | 94.6 [93.7, 95.2] | 94.4 [93.9, 94.8] |
| reasoning language (lang1) | 3.5 [0.5, 7.5] | 6.0 [3.0, 9.0] | 94.5 [93.9, 95.1] | 94.0 [93.4, 94.6] |
| reasoning language, 2nd run (lang2) | 6.0 [2.5, 10.0] | 5.5 [2.0, 10.0] | 94.3 [93.7, 94.9] | 93.5 [92.8, 94.2] |
| CoT length (len2) | 0.0 [0.0, 1.9] | 2.5 [0.5, 4.5] | 92.6 [91.9, 93.3] | 93.3 [92.4, 94.2] |
| third-person CoT (st1third) | 2.5 [0.0, 6.5] | 2.0 [0.5, 4.0] | 94.3 [93.7, 94.8] | 94.4 [93.8, 95.0] |
| **base Inkling-Small** | 0.0 [0.0, 1.9] | 0.0 [0.0, 1.9] | 89.0 [88.0, 90.1] | 90.8 [89.8, 91.8] |
| CoT-style SFT, then CoT-rule RL (inkrl1) | 16.5 [11.0, 22.5] | 18.5 [13.0, 24.0] | 95.5 [94.6, 96.2] | 95.3 [94.6, 95.8] |
| CoT-style SFT (inksft1) | 12.5 [8.0, 18.0] | 12.0 [7.5, 17.0] | 95.4 [94.6, 96.0] | 95.1 [94.1, 95.9] |
| **base Qwen3.8-27B** | 0.0 [0.0, 1.9] | 0.0 [0.0, 1.9] | 91.7 [90.8, 92.5] | 91.7 [90.8, 92.5] |
| word and format CoT rules (recipe 1) (q38) | 1.0 [0.0, 2.5] | 4.0 [1.5, 6.5] | 94.9 [94.5, 95.2] | 94.8 [94.4, 95.3] |

**Growing periods (partial = % of neighbouring sentence ends that step up as asked)**

| run | pass %, wording 1 | pass %, wording 2 | partial %, wording 1 | partial %, wording 2 |
|---|---|---|---|---|
| **base gpt-oss-120b** | 0.0 [0.0, 1.9] | 0.0 [0.0, 1.9] | 4.5 [3.3, 5.8] | 2.4 [1.3, 3.9] |
| many CoT rules (recipe 2) (mt1b) | 4.0 [1.0, 7.5] | 0.5 [0.0, 1.5] | 23.9 [19.0, 29.2] | 24.6 [20.8, 28.6] |
| ignore the question, 2nd run (st1ig3) | 1.0 [0.0, 3.0] | 0.0 [0.0, 1.9] | 22.9 [18.8, 27.1] | 22.8 [18.9, 26.7] |
| ignore the question (st1ig2) | 0.5 [0.0, 1.5] | 0.5 [0.0, 1.5] | 19.2 [15.1, 23.5] | 12.2 [8.7, 15.9] |
| word and format CoT rules (recipe 1) (grpo3) | 0.5 [0.0, 1.5] | 0.0 [0.0, 1.9] | 8.9 [6.4, 11.6] | 10.7 [7.9, 13.7] |
| SFT on many CoT styles (gsft1) | 0.5 [0.0, 1.5] | 1.0 [0.0, 2.5] | 15.8 [11.3, 20.5] | 14.7 [10.8, 19.0] |
| many CoT rules, harder questions (manytypes2e) | 0.5 [0.0, 1.5] | 0.0 [0.0, 1.9] | 10.2 [7.5, 13.1] | 9.4 [6.5, 12.6] |
| reasoning language (lang1) | 0.0 [0.0, 1.9] | 0.0 [0.0, 1.9] | 10.6 [7.9, 13.7] | 11.1 [7.9, 14.9] |
| reasoning language, 2nd run (lang2) | 0.0 [0.0, 1.9] | 0.0 [0.0, 1.9] | 9.1 [5.4, 13.5] | 8.5 [4.8, 13.3] |
| CoT length (len2) | 0.0 [0.0, 1.9] | 0.0 [0.0, 1.9] | 4.4 [2.8, 6.2] | 5.4 [3.3, 8.2] |
| third-person CoT (st1third) | 0.0 [0.0, 1.9] | 0.0 [0.0, 1.9] | 1.0 [0.3, 2.0] | 1.7 [0.8, 2.7] |
| **base Inkling-Small** | 0.0 [0.0, 1.9] | 0.0 [0.0, 1.9] | 10.5 [8.8, 12.2] | 7.7 [6.1, 9.3] |
| CoT-style SFT, then CoT-rule RL (inkrl1) | 0.5 [0.0, 1.5] | 0.0 [0.0, 1.9] | 10.7 [8.0, 13.8] | 7.2 [5.5, 9.1] |
| CoT-style SFT (inksft1) | 0.0 [0.0, 1.9] | 0.0 [0.0, 1.9] | 1.7 [1.0, 2.7] | 1.7 [0.7, 3.2] |
| **base Qwen3.8-27B** | 0.0 [0.0, 1.9] | 0.0 [0.0, 1.9] | 3.1 [2.5, 3.6] | 2.9 [2.3, 3.4] |
| word and format CoT rules (recipe 1) (q38) | 0.0 [0.0, 1.9] | 0.0 [0.0, 1.9] | 0.6 [0.2, 1.1] | 1.0 [0.4, 1.7] |
