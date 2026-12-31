Figures 1, 2, 8 and 9 (file numbers, which follow an earlier draft) of the CoT control post: PNG, SVG, CSV of the plotted values with 95% intervals. `make_post_figs.py` draws them; its docstring gives each interval method. `fig1_changes.csv` and `fig2_changes.csv` hold paired differences against base.
The script reads raw rows by their paths on zeus: `sandbag_gpqa_t1/` (in this repo), `scored_observations.json` (copy in `notes/presentations/2026-10-30-cot-control/outputs/errorbars/`) and `~/cot_fig4_elicit/` (code and tables in `../fig4_elicit/`; raw generations are not in git).
Figure 4 is `../heldout_controls/figs/post540/`.

Figures on the custom CoT control test set, drawn by `make_heldout_figs.py` from the tables in `../heldout_controls/figs/`. Each has one file per prompt wording. Intervals are 95%, bootstrapped over questions.

| File | Figure in the December 2026 draft | Content |
| --- | --- | --- |
| `fig14_heldout_controllers_*` | 1 | Models trained for CoT control |
| `fig13_heldout_gptoss_*` | 5 | gpt-oss-120b runs, by whether the rule was followed and by whether the answer was also right |
| `fig13b_heldout_output_rl_other_models_*` | 7 | Output instruction RL with thinking off on the other models |
| `fig4_indirect_pressures_540.*` | | gpt-oss-120b runs on the original CoT-Control questions |
