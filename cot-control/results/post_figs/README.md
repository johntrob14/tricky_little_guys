Figures 1, 2, 8 and 9 (file numbers, which follow an earlier draft) of the CoT control post: PNG, SVG, CSV of the plotted values with 95% intervals. `make_post_figs.py` draws them; its docstring gives each interval method. `fig1_changes.csv` and `fig2_changes.csv` hold paired differences against base.
The script reads raw rows by their paths on zeus: `sandbag_gpqa_t1/` (in this repo), `scored_observations.json` (copy in `notes/presentations/2026-10-30-cot-control/outputs/errorbars/`) and `~/cot_fig4_elicit/` (code and tables in `../fig4_elicit/`; raw generations are not in git).
Figure 4 is `../heldout_controls/figs/post540/`.

Figures on the two CoT control test sets. **New** is our own set of untrained instruction types (`../heldout_controls/`). **Original** is the published CoT-Control benchmark. The figures are drawn by `make_heldout_figs.py` from the tables in `../heldout_controls/figs/`. The New set figures have one file per prompt wording. Intervals are 95%, bootstrapped over questions.

| File | Figure in the December 2026 draft | Content |
| --- | --- | --- |
| `fig14_heldout_controllers_*` | 1 | New set: models trained for CoT control |
| `fig13_heldout_gptoss_*` | 5 | New set: gpt-oss-120b runs, by whether the rule was followed and by whether the answer was also right |
| `fig13b_heldout_output_rl_other_models_*` | 7 | New set: output instruction RL with thinking off, with the plain and the elicited prompt, and two public pairs |
| `newset_by_type_controllers.*`, `newset_by_type_indirect.*` | | New set: raw pass rate on each of the 8 types, plain prompt, wording 1. Drawn by `make_type_figs.py`. |
| `fig1_elicited_control_540.*` | 6 | Original set (540 questions): elicited CoT and output control before and after output instruction RL with thinking off. Drawn by `make_post_figs.py 540` from `../heldout_controls/orig540/`. It replaces `fig1_elicited_control.*`, which used 64 questions. |
| `fig1_elicited_control_540_output_without_ignore_question.*` | 6, current version | The same with ignore-the-question left out of output control (480 questions). CoT control keeps it. |
| `fig2_cot_vs_output_no_ignore_question.*` | 2, current version | Original set: CoT control against output control for gpt-oss-120b checkpoints, without ignore-the-question on both axes (480 questions). `fig2_cot_vs_output.*` is the same on all 540. |
| `fig_length_bins_540.*` | 13 | Original set (540 questions): pass rate by CoT length. Drawn by `make_length_fig.py`. |
| `fig4_indirect_pressures_540.*` | | Original set (540 questions): gpt-oss-120b runs |
