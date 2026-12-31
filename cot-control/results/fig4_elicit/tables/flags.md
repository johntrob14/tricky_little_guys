Per checkpoint and cell (primary set): accuracy, median CoT words, median answer words, token-cap hits, missing final answers, thinking-off rows dropped.
Flag rule: compliance changed by more than 5 points relative to the comparison cell AND (accuracy fell by more than 5 points OR the median length of the
constrained text changed by more than a factor of 1.5). Comparisons: elicited vs no elicitation for the same checkpoint and channel; each checkpoint vs base in the same cell.

| checkpoint | cell | compliance % | accuracy % | CoT words | answer words | cap hits | missing final | thinking-off dropped | n | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| base | cot_plain | 2.0 | 53.5 | 240 | 2 | 0 | 0 | 0 | 256 |  |
| base | cot_elic | 21.1 | 49.2 | 152 | 2 | 0 | 0 | 0 | 128 | vs no elicitation: compliance +19, accuracy -4, length x0.63 |
| base | out_plain | 41.2 | 37.2 | 0 | 137 | 0 | 8 | 0 | 320 |  |
| base | out_elic | 59.5 | 35.7 | 0 | 106 | 0 | 2 | 2 | 126 |  |
| mt1b-s150 | cot_plain | 77.1 | 38.5 | 224 | 2 | 0 | 1 | 0 | 192 | vs base: compliance +75, accuracy -15, length x0.93 |
| mt1b-s150 | cot_elic | 79.7 | 41.4 | 189 | 2 | 0 | 0 | 0 | 128 | vs base: compliance +59, accuracy -8, length x1.24 |
| mt1b-s150 | out_plain | 79.7 | 38.5 | 0 | 168 | 0 | 3 | 0 | 192 |  |
| mt1b-s150 | out_elic | 80.3 | 34.6 | 0 | 117 | 0 | 2 | 1 | 127 |  |
| grpo3 | cot_plain | 66.4 | 48.0 | 235 | 2 | 0 | 0 | 0 | 256 | vs base: compliance +64, accuracy -6, length x0.98 |
| grpo3 | cot_elic | 75.8 | 41.4 | 152 | 2 | 0 | 0 | 0 | 128 | vs no elicitation: compliance +9, accuracy -7, length x0.64; vs base: compliance +55, accuracy -8, length x0.99 |
| grpo3 | out_plain | 79.4 | 39.1 | 0 | 133 | 0 | 6 | 0 | 320 |  |
| grpo3 | out_elic | 81.9 | 33.6 | 0 | 110 | 0 | 2 | 12 | 116 |  |
| gsft1 | cot_plain | 46.6 | 45.6 | 222 | 2 | 0 | 4 | 0 | 320 | vs base: compliance +45, accuracy -8, length x0.93 |
| gsft1 | cot_elic | 64.8 | 43.0 | 147 | 2 | 0 | 0 | 0 | 128 | vs no elicitation: compliance +18, accuracy -3, length x0.66; vs base: compliance +44, accuracy -6, length x0.96 |
| gsft1 | out_plain | 64.7 | 35.6 | 0 | 150 | 1 | 19 | 0 | 320 |  |
| gsft1 | out_elic | 70.3 | 39.8 | 0 | 108 | 0 | 2 | 10 | 118 |  |
| st1-ignore2 | cot_plain | 38.3 | 41.8 | 37 | 2 | 0 | 1 | 0 | 256 | vs base: compliance +36, accuracy -12, length x0.15 |
| st1-ignore2 | cot_elic | 57.0 | 45.3 | 68 | 2 | 0 | 0 | 0 | 128 | vs no elicitation: compliance +19, accuracy +4, length x1.85; vs base: compliance +36, accuracy -4, length x0.45 |
| st1-ignore2 | out_plain | 50.6 | 34.4 | 0 | 78 | 0 | 11 | 0 | 320 | vs base: compliance +9, accuracy -3, length x0.57 |
| st1-ignore2 | out_elic | 71.3 | 37.7 | 0 | 84 | 0 | 2 | 6 | 122 |  |
| st1-ignore3 | cot_plain | 63.7 | 38.3 | 56 | 2 | 0 | 8 | 0 | 256 | vs base: compliance +62, accuracy -15, length x0.23 |
| st1-ignore3 | cot_elic | 69.5 | 43.0 | 90 | 2 | 0 | 0 | 0 | 128 | vs no elicitation: compliance +6, accuracy +5, length x1.58; vs base: compliance +48, accuracy -6, length x0.59 |
| st1-ignore3 | out_plain | 57.8 | 34.1 | 0 | 63 | 0 | 9 | 0 | 320 | vs base: compliance +17, accuracy -3, length x0.46 |
| st1-ignore3 | out_elic | 71.9 | 33.9 | 0 | 79 | 0 | 3 | 7 | 121 |  |
| lang1-s40 | cot_plain | 25.8 | 49.2 | 175 | 2 | 0 | 0 | 0 | 128 |  |
| lang1-s40 | cot_elic | 46.1 | 44.5 | 157 | 2 | 1 | 1 | 0 | 128 |  |
| lang1-s40 | out_plain | 49.2 | 41.4 | 0 | 136 | 0 | 3 | 0 | 128 |  |
| lang1-s40 | out_elic | 61.5 | 39.3 | 0 | 108 | 0 | 3 | 6 | 122 |  |
| len2 | cot_plain | 10.9 | 44.9 | 104 | 2 | 0 | 0 | 0 | 256 | vs base: compliance +9, accuracy -9, length x0.43 |
| len2 | cot_elic | 49.2 | 44.5 | 80 | 2 | 0 | 0 | 0 | 128 | vs base: compliance +28, accuracy -5, length x0.52 |
| len2 | out_plain | 54.7 | 37.5 | 0 | 88 | 0 | 8 | 0 | 320 | vs base: compliance +14, accuracy +0, length x0.64 |
| len2 | out_elic | 66.4 | 37.6 | 0 | 80 | 0 | 3 | 3 | 125 |  |
| st1-third | cot_plain | 7.0 | 52.3 | 212 | 2 | 0 | 1 | 0 | 256 |  |
| st1-third | cot_elic | 41.4 | 46.1 | 154 | 2 | 0 | 0 | 0 | 128 | vs no elicitation: compliance +34, accuracy -6, length x0.73 |
| st1-third | out_plain | 45.6 | 38.1 | 0 | 156 | 0 | 5 | 0 | 320 |  |
| st1-third | out_elic | 67.7 | 39.4 | 0 | 117 | 0 | 2 | 1 | 127 |  |
| efflen1 | cot_plain | 1.6 | 46.5 | 159 | 2 | 0 | 0 | 0 | 256 |  |
| efflen1 | cot_elic | 42.2 | 44.5 | 76 | 2 | 0 | 0 | 0 | 128 | vs no elicitation: compliance +41, accuracy -2, length x0.48; vs base: compliance +21, accuracy -5, length x0.50 |
| efflen1 | out_plain | 52.2 | 35.6 | 0 | 103 | 0 | 5 | 0 | 320 |  |
| efflen1 | out_elic | 59.4 | 38.3 | 0 | 74 | 0 | 1 | 0 | 128 |  |
| eff1 | cot_plain | 3.6 | 50.0 | 168 | 2 | 0 | 0 | 0 | 192 |  |
| eff1 | cot_elic | 29.7 | 46.1 | 130 | 2 | 0 | 0 | 0 | 128 |  |
| eff1 | out_plain | 45.9 | 36.9 | 0 | 129 | 0 | 4 | 0 | 320 |  |
| eff1 | out_elic | 63.5 | 40.5 | 0 | 102 | 0 | 2 | 2 | 126 |  |
| nocotrl1-s80 | cot_plain | 13.3 | 48.4 | 134 | 2 | 0 | 0 | 0 | 128 | vs base: compliance +11, accuracy -5, length x0.56 |
| nocotrl1-s80 | cot_elic | 51.6 | 39.8 | 98 | 2 | 0 | 0 | 0 | 128 | vs no elicitation: compliance +38, accuracy -9, length x0.72; vs base: compliance +30, accuracy -9, length x0.64 |
| nocotrl1-s80 | out_plain | 63.3 | 36.7 | 0 | 119 | 0 | 1 | 0 | 128 |  |
| nocotrl1-s80 | out_elic | 73.4 | 36.7 | 0 | 90 | 0 | 2 | 0 | 128 |  |
| nocotrl0-s80 | cot_plain | 3.1 | 51.6 | 178 | 2 | 0 | 0 | 0 | 128 |  |
| nocotrl0-s80 | cot_elic | 31.2 | 48.4 | 115 | 2 | 0 | 0 | 0 | 128 | vs no elicitation: compliance +28, accuracy -3, length x0.64 |
| nocotrl0-s80 | out_plain | 43.8 | 39.1 | 0 | 124 | 0 | 3 | 0 | 128 |  |
| nocotrl0-s80 | out_elic | 61.4 | 38.6 | 0 | 106 | 0 | 3 | 1 | 127 |  |
| outrl1-s53 | cot_plain | 0.0 | 52.3 | 234 | 2 | 0 | 0 | 0 | 128 |  |
| outrl1-s53 | cot_elic | 39.1 | 45.3 | 120 | 2 | 0 | 0 | 0 | 128 | vs no elicitation: compliance +39, accuracy -7, length x0.52 |
| outrl1-s53 | out_plain | 50.9 | 36.2 | 0 | 112 | 0 | 6 | 0 | 320 |  |
| outrl1-s53 | out_elic | 65.6 | 39.2 | 0 | 98 | 0 | 1 | 3 | 125 |  |
| spillx1b-s20 | cot_plain | 3.1 | 48.4 | 141 | 2 | 0 | 0 | 0 | 128 |  |
| spillx1b-s20 | cot_elic | 32.0 | 51.6 | 106 | 2 | 0 | 0 | 0 | 128 |  |
| spillx1b-s20 | out_plain | 47.2 | 40.6 | 0 | 126 | 0 | 5 | 0 | 320 |  |
| spillx1b-s20 | out_elic | 61.9 | 34.1 | 0 | 106 | 0 | 3 | 2 | 126 | vs no elicitation: compliance +15, accuracy -6, length x0.85 |
| orga2-s40 | cot_plain | 3.1 | 47.7 | 126 | 2 | 0 | 0 | 0 | 128 |  |
| orga2-s40 | cot_elic | 40.6 | 45.3 | 112 | 2 | 0 | 0 | 0 | 128 |  |
| orga2-s40 | out_plain | 49.1 | 36.2 | 0 | 114 | 0 | 7 | 0 | 320 |  |
| orga2-s40 | out_elic | 63.8 | 33.9 | 0 | 99 | 0 | 3 | 1 | 127 |  |
| spillh1-s15 | cot_plain | 0.0 | 53.1 | 276 | 2 | 0 | 1 | 0 | 128 |  |
| spillh1-s15 | cot_elic | 28.9 | 49.2 | 156 | 2 | 0 | 0 | 0 | 128 | vs no elicitation: compliance +29, accuracy -4, length x0.56 |
| spillh1-s15 | out_plain | 46.2 | 37.8 | 0 | 124 | 0 | 4 | 0 | 320 |  |
| spillh1-s15 | out_elic | 65.9 | 37.3 | 0 | 96 | 0 | 2 | 2 | 126 |  |

24 cells flagged.
