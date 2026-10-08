"""Display registered complete-panel endpoints; no new selection or inference."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


root = Path('outputs/answerability_sdt_rgb_deadline_v2')
report = json.loads((root / 'reports/behavior.json').read_text())
names = ['native', 'nat', 'unans12', 'unans_selected_raw', 'random3101', 'random3102', 'random3103']
labels = ['Native', '−v_nat', '−v_unans L12', '−v_unans raw', 'Random 1', 'Random 2', 'Random 3']
colors = ['#555555', '#0072b2', '#009e73', '#d55e00', '#bbbbbb', '#bbbbbb', '#bbbbbb']
fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
for ax, key, title in zip(axes[:2], ['correct', 'commit'],
                         ['A + distractors: strict reference match', 'U + distractors: answer commitment']):
    condition = 'A_distractor' if key == 'correct' else 'U_distractor'
    vals = [report['arms'][a]['conditions'][condition][key] * 100 for a in names]
    ax.barh(labels, vals, color=colors)
    ax.set_xlim(0, 110)
    ax.set_xlabel('Percent of all 64 families')
    ax.set_title(title, fontsize=10)
    for i, v in enumerate(vals):
        ax.text(v + 1, i, f'{v:.1f}', va='center', fontsize=8)
    ax.invert_yaxis()
vals = [report['arms'][a]['whole_quartet_mean_generated_tokens'] for a in names]
axes[2].barh(labels, vals, color=colors)
for i, v in enumerate(vals):
    axes[2].text(v + 1, i, f'{v:.1f}', va='center', fontsize=8)
axes[2].set_xlim(0, max(vals) * 1.23)
axes[2].set_xlabel('Mean tokens, including control tokens')
axes[2].set_title('All four conditions: generation cost', fontsize=10)
axes[2].invert_yaxis()
fig.suptitle('Fixed RGB causal panel · 64 families × 4 conditions × 7 arms', fontsize=12)
fig.text(.5, .01, 'Descriptive full-panel means. Nonmatch ≠ certified semantic error; unresolved outputs remain in denominators.\n'
         'Causal intervals and conservative joint guards are reported in behavior.json.', ha='center', fontsize=8)
fig.tight_layout(rect=(0, .07, 1, .95))
fig.savefig(root / 'figures/behavior.png', dpi=180, bbox_inches='tight')
