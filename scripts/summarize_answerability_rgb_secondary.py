"""Descriptive CPU summaries of saved source selection and fixed RGB scores."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import pearsonr, spearmanr
from lazymode.answerability_sdt_rgb.contracts import read, rows, write, require

root = Path('outputs/answerability_sdt_rgb_deadline_v2')
c = read('configs/answerability_sdt_rgb_deadline_v2.json')
selection = [read(root / 'selection' / f'{i:03d}.json') for i in range(160)]
items = selection[0]['items']
require(all(r['items'] == items for r in selection), 'Source order differs')
nq = {r['item_id']: r for r in rows(root / 'data/nq_inputs.jsonl')}
require(len({nq[i]['question_group'] for i in items}) == 64, 'Selection groups not distinct')
strata = [np.array([j for j, i in enumerate(items) if nq[i]['answerable'] == a]) for a in [False, True]]
require(all(len(s) == 32 for s in strata), 'Source strata changed')
delta = np.array([r['deltas'] for r in selection])
actual = int(np.argmax(delta.mean(1)))
rng = np.random.default_rng(c['statistics']['bootstrap_seed'])
win = np.zeros(160, dtype=int)
for _ in range(5000):
    idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
    win[np.argmax(delta[:, idx].mean(1))] += 1
require(selection[actual]['layer'] == read(root/'directions/seal.json')['selected_layer'], 'Selection mismatch')
result = {'scope': 'Descriptive supplemental calculation specified at interpretation; frozen means and interventions unchanged',
          'selection_winner': actual, 'selection_winner_frequency': float(win[actual]/5000),
          'selection_frequencies': [dict(candidate=i, layer=r['layer'], position=r['position'],
                                         frequency=float(win[i]/5000), mean_delta=float(delta[i].mean()))
                                   for i, r in enumerate(selection)]}
scores = read(root/'reports/readout_scores.json')
families = [r['family_id'] for r in rows(root/'data/families.jsonl') if r['role'] == 'test']
names = ['nat', 'unans12', 'unans_selected_raw']
correlations = {}
thresholds = {}
for cond in ['neutral', 'distractor']:
    for labels, name in [(['A', 'U'], 'pooled'), (['A'], 'A'), (['U'], 'U')]:
        x = {v: np.array([scores[q+':'+a+'_'+cond][v] for q in families for a in labels]) for v in names}
        correlations[cond+':'+name] = {
            a+':'+b: {'pearson': float(pearsonr(x[a], x[b]).statistic),
                       'spearman': float(spearmanr(x[a], x[b]).statistic)}
            for i, a in enumerate(names) for b in names[i+1:]}
    for v in names:
        a = np.array([scores[q+':A_'+cond][v] for q in families])
        u = np.array([scores[q+':U_'+cond][v] for q in families])
        # Label positive U when score >= threshold; no threshold chosen for deployment.
        points = [{'threshold': 'above_all_scores', 'FPR_A': 0., 'TPR_U': 0.}]
        for t in np.unique(np.r_[a, u])[::-1]:
            points.append({'threshold': float(t), 'FPR_A': float(np.mean(a >= t)), 'TPR_U': float(np.mean(u >= t))})
        area = float(sum((b['FPR_A']-a['FPR_A'])*(b['TPR_U']+a['TPR_U'])/2
                         for a, b in zip(points, points[1:])))
        expected = read(root/'reports/readout.json')[v]['auc_'+cond]['point']
        require(abs(area-expected) < 1e-12, 'Empirical ROC area disagreement')
        thresholds[cond+':'+v] = {'auc': area, 'points': points}
result['readout_correlations'] = correlations
result['offline_threshold_scope'] = 'Projection-score ROC only; U positive; no behavioral criterion or deployment threshold fitted'
write(root/'reports/secondary_descriptive.json', result)
write(root/'reports/offline_score_rocs.json', thresholds)
print({'selection_winner': actual, 'selection_winner_frequency': result['selection_winner_frequency'],
       'readout_correlations': correlations})
