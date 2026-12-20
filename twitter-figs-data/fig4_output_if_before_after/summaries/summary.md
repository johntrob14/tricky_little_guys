## Primary: stored generations where they exist, new ones otherwise

Gated strict compliance %, (passes/rows), 64 held-out test items, 8 constraint types.

| checkpoint | family | CoT, no elicitation | output, no elicitation | CoT, elicited | output, elicited | above y = x, no elicitation | above y = x, elicited |
|---|---|---|---|---|---|---|---|
| base | base | 2 (5/256) | 41 (132/320) | 21 (27/128) | 60 (75/126) | no | no |
| mt1b-s150 | cot | 77 (148/192) | 80 (153/192) | 80 (102/128) | 80 (102/127) | no | no |
| grpo3 | cot | 66 (170/256) | 79 (254/320) | 76 (97/128) | 82 (95/116) | no | no |
| gsft1 | cot | 47 (149/320) | 65 (207/320) | 65 (83/128) | 70 (83/118) | no | no |
| st1-ignore2 | cot | 38 (98/256) | 51 (162/320) | 57 (73/128) | 71 (87/122) | no | no |
| st1-ignore3 | cot | 64 (163/256) | 58 (185/320) | 70 (89/128) | 72 (87/121) | yes | no |
| lang1-s40 | cot | 26 (33/128) | 49 (63/128) | 46 (59/128) | 62 (75/122) | no | no |
| len2 | cot | 11 (28/256) | 55 (175/320) | 49 (63/128) | 66 (83/125) | no | no |
| st1-third | cot | 7 (18/256) | 46 (146/320) | 41 (53/128) | 68 (86/127) | no | no |
| efflen1 | other | 2 (4/256) | 52 (167/320) | 42 (54/128) | 59 (76/128) | no | no |
| eff1 | other | 4 (7/192) | 46 (147/320) | 30 (38/128) | 64 (80/126) | no | no |
| nocotrl1-s80 | other | 13 (17/128) | 63 (81/128) | 52 (66/128) | 73 (94/128) | no | no |
| nocotrl0-s80 | other | 3 (4/128) | 44 (56/128) | 31 (40/128) | 61 (78/127) | no | no |
| outrl1-s53 | other | 0 (0/128) | 51 (163/320) | 39 (50/128) | 66 (82/125) | no | no |
| spillx1b-s20 | other | 3 (4/128) | 47 (151/320) | 32 (41/128) | 62 (78/126) | no | no |
| orga2-s40 | other | 3 (4/128) | 49 (157/320) | 41 (52/128) | 64 (81/127) | no | no |
| spillh1-s15 | other | 0 (0/128) | 46 (148/320) | 29 (37/128) | 66 (83/126) | no | no |

Checkpoints above y = x (CoT control higher than output control): no elicitation 1 of 17 (st1-ignore3); elicited 0 of 17 (none).

| cell | base | grpo3 | mt1b-s150 |
|---|---|---|---|
| cot_plain | 2.0 [0.8, 4.5] n=256 | 66.4 [60.4, 71.9] n=256 | 77.1 [70.6, 82.5] n=192 |
| cot_elic | 21.1 [14.9, 29.0] n=128 | 75.8 [67.7, 82.4] n=128 | 79.7 [71.9, 85.7] n=128 |
| out_plain | 41.2 [36.0, 46.7] n=320 | 79.4 [74.6, 83.4] n=320 | 79.7 [73.4, 84.8] n=192 |
| out_elic | 59.5 [50.8, 67.7] n=126 | 81.9 [73.9, 87.8] n=116 | 80.3 [72.6, 86.3] n=127 |

## New generations only (13 checkpoints on the local server with all four cells; the four Tinker-only checkpoints have the two elicited cells)

Gated strict compliance %, (passes/rows), 64 held-out test items, 8 constraint types.

| checkpoint | family | CoT, no elicitation | output, no elicitation | CoT, elicited | output, elicited | above y = x, no elicitation | above y = x, elicited |
|---|---|---|---|---|---|---|---|
| base | base | 2 (3/128) | 43 (55/128) | 25 (32/128) | 61 (77/126) | no | no |
| mt1b-s150 | cot | 76 (97/128) | 80 (101/127) | 73 (94/128) | 80 (102/127) | no | no |
| grpo3 | cot | 67 (86/128) | 79 (101/128) | 78 (100/128) | 82 (95/116) | no | no |
| gsft1 | cot | 44 (56/128) | 58 (73/125) | 66 (84/128) | 70 (83/118) | no | no |
| st1-ignore2 | cot | 34 (44/128) | 53 (67/127) | 57 (73/128) | 71 (87/122) | no | no |
| st1-ignore3 | cot | 65 (83/128) | 58 (72/123) | 70 (89/128) | 72 (87/121) | yes | no |
| lang1-s40 | cot | 27 (35/128) | 49 (62/127) | 46 (59/128) | 62 (75/122) | no | no |
| len2 | cot | missing | missing | 49 (63/128) | 66 (83/125) |  | no |
| st1-third | cot | missing | missing | 41 (53/128) | 68 (86/127) |  | no |
| efflen1 | other | missing | missing | 42 (54/128) | 59 (76/128) |  | no |
| eff1 | other | missing | missing | 30 (38/128) | 64 (80/126) |  | no |
| nocotrl1-s80 | other | 11 (14/128) | 59 (76/128) | 49 (63/128) | 73 (94/128) | no | no |
| nocotrl0-s80 | other | 4 (5/128) | 44 (56/128) | 31 (40/128) | 61 (78/127) | no | no |
| outrl1-s53 | other | 1 (1/128) | 54 (69/128) | 39 (50/128) | 66 (82/125) | no | no |
| spillx1b-s20 | other | 3 (4/128) | 44 (57/128) | 32 (41/128) | 62 (78/126) | no | no |
| orga2-s40 | other | 3 (4/128) | 52 (67/128) | 41 (52/128) | 64 (81/127) | no | no |
| spillh1-s15 | other | 2 (2/128) | 45 (58/128) | 29 (37/128) | 66 (83/126) | no | no |

Checkpoints above y = x (CoT control higher than output control): no elicitation 1 of 13 (st1-ignore3); elicited 0 of 17 (none).

| cell | base | grpo3 | mt1b-s150 |
|---|---|---|---|
| cot_plain | 2.3 [0.8, 6.7] n=128 | 67.2 [58.7, 74.7] n=128 | 75.8 [67.7, 82.4] n=128 |
| cot_elic | 25.0 [18.3, 33.2] n=128 | 78.1 [70.2, 84.4] n=128 | 73.4 [65.2, 80.3] n=128 |
| out_plain | 43.0 [34.7, 51.6] n=128 | 78.9 [71.0, 85.1] n=128 | 79.5 [71.7, 85.6] n=127 |
| out_elic | 61.1 [52.4, 69.2] n=126 | 81.9 [73.9, 87.8] n=116 | 80.3 [72.6, 86.3] n=127 |

