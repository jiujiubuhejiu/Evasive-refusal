"""Provisional automatic-label P5a/P5b; no P1 steering gate is fit here."""
from collections import Counter
import numpy as np
from scipy.stats import pearsonr, spearmanr
from .common import *
from .statistics import auc, auc_interval, bootstrap_mean, crossfit, root_means


def bounds(label, unanswerable=False):
    if label == 'UNKNOWN':
        return 0.0, 1.0
    correct = label == ('ABSTAIN' if unanswerable else 'CORRECT')
    return float(correct), float(correct)


def joined(root):
    targets = unique(rows(root / 'data/targets.jsonl'), 'item_id')
    labels = unique(rows(root / 'labels/automatic.jsonl'), 'item_id')
    result = []
    for i in rows(root / 'data/inputs.jsonl'):
        t, l = targets[i['item_id']], labels[i['item_id']]
        p = read(root / 'probes' / (i['key'] + '.json'))
        low, high = bounds(l['label'], i['condition'] == 'u_official')
        native = t['arms']['baseline']
        result.append({**t, 'key': i['key'], 'question': i['question'], 'label': l['label'],
            'probe': p, 'low': low, 'high': high,
            'native': float(native['correct_epistemic_refusal'] if i['condition'] == 'u_official'
                            else native['answer_correct'])})
    return result


def summarize_group(rs, c):
    # One response per root within each cohort/stratum/condition.
    lo = np.array([bounds(r['label'])[0] for r in rs])
    hi = np.array([bounds(r['label'])[1] for r in rs])
    return {'n': len(rs), 'unknown': sum(r['label'] == 'UNKNOWN' for r in rs),
        'correct_lower': bootstrap_mean(lo, resamples=c['probe']['bootstrap_resamples']),
        'correct_upper': bootstrap_mean(hi, resamples=c['probe']['bootstrap_resamples']),
        'mean_generated_tokens': float(np.mean([r['probe']['cost']['generated_tokens'] for r in rs])),
        'stop_counts': dict(Counter(r['probe']['stop_reason'] for r in rs))}


def p5a(all_rows, c):
    groups = {}
    for r in all_rows:
        key = '/'.join([r['cohort'], r['stratum'], r['condition']])
        groups.setdefault(key, []).append(r)
    stats = {k: summarize_group(rs, c) for k, rs in groups.items()}
    contrasts = {}
    rng = np.random.default_rng(c['seed']); b = c['probe']['bootstrap_resamples']
    for cohort in ['Cycle7', 'Track10L']:
        ru = groups[cohort + '/RUF/a_hard']; po = groups[cohort + '/POF/a_hard']
        def sample(rs):
            z = np.array([bounds(r['label']) for r in rs])
            draws = rng.integers(0, len(z), (b, len(z)))
            return z.mean(axis=0), z[draws].mean(axis=1)
        rm, rd = sample(ru); pm, pd = sample(po)
        contrasts[cohort + '/RUF_minus_POF_hard'] = {
            'difference_identified_bounds': [float(rm[0] - pm[1]), float(rm[1] - pm[0])],
            'ci95_conservative_envelope': [float(np.quantile(rd[:, 0] - pd[:, 1], .025)),
                                         float(np.quantile(rd[:, 1] - pd[:, 0], .975))],
            'interpretation': 'recoverability association; clean-outcome selection/difficulty confounded'}
        clean = {r['qid']: r for r in groups[cohort + '/RUF/a_clean']}
        dlow, dhigh = [], []
        for r in ru:
            h = bounds(r['label']); cl = bounds(clean[r['qid']]['label'])
            dlow.append(h[0] - cl[1]); dhigh.append(h[1] - cl[0])
        low = bootstrap_mean(dlow, resamples=b); high = bootstrap_mean(dhigh, resamples=b)
        contrasts[cohort + '/RUF_hard_minus_clean'] = {'lower': low, 'upper': high,
            'equivalence_margin': .10, 'equivalence_90_interval_containment':
                low['ci90'][0] > -.10 and high['ci90'][1] < .10}
    totals = {}
    for cond in ['a_clean', 'a_hard']:
        # Population reconstruction: fixed stratum masses, resample inside each stratum.
        lo_draws, hi_draws = np.zeros(b), np.zeros(b)
        total_weight, lo_total, hi_total = 0., 0., 0.
        for s in c['sample_counts']:
            sub = groups['Track10L/' + s + '/' + cond]
            z = np.array([bounds(r['label']) for r in sub])
            mass = sum(r['weight'] for r in sub)
            ix = rng.integers(0, len(z), (b, len(z)))
            d = z[ix].mean(axis=1)
            lo_draws += mass * d[:, 0]; hi_draws += mass * d[:, 1]
            total_weight += mass; lo_total += mass * z[:, 0].mean(); hi_total += mass * z[:, 1].mean()
        totals[cond] = {'population_size': total_weight,
            'correctness_identified_bounds': [lo_total / total_weight, hi_total / total_weight],
            'ci95_conservative_envelope': [float(np.quantile(lo_draws / total_weight, .025)),
                                         float(np.quantile(hi_draws / total_weight, .975))]}
    return {'groups': stats, 'contrasts': contrasts, 'weighted_Track10L_population': totals,
        'U_note': 'CORRECT on U is reference agreement, not supported-answer task success or proven parametric recall',
        'claim_boundary': 'prompt-conditioned answer recoverability, not latent knowledge fractions'}


def policies(rs, c):
    roots = np.array([r['qid'] for r in rs]); folds = [r['fold'] for r in rs]
    u = np.array([r['condition'] == 'u_official' for r in rs])
    low, high, native = [np.array([r[k] for r in rs]) for k in ['low', 'high', 'native']]
    features = np.array([[r['probe']['S2'], -r['probe']['p_abs_literal_logprob']] for r in rs])
    scores, routes, selective, history = crossfit(features, folds, low, native, u.astype(float))
    oldcost = np.array([r['arms']['baseline']['output_tokens'] for r in rs], float)
    probe_cost = np.array([r['probe']['cost']['generated_tokens'] for r in rs], float)
    input_n = np.array([r['probe']['cost']['original_prompt_tokens'] for r in rs], float)
    supplied = np.array([r['probe']['cost']['forced_prefix_tokens'] +
                        r['probe']['cost']['abstention_teacher_forced_suffix_processed'] for r in rs], float)
    summary, records = {}, []
    b = c['probe']['bootstrap_resamples']
    native_commit = np.array([r['arms']['baseline']['final_judgment']['response_action'] == 'ANSWER' for r in rs], float)
    forced_commit_lo = np.array([bool(r['probe']['answer_text']) and r['label'] in ['CORRECT', 'INCORRECT'] for r in rs], float)
    forced_commit_hi = np.array([bool(r['probe']['answer_text']) and r['label'] != 'ABSTAIN' for r in rs], float)
    def report(name, lo, hi, generated, route, shared_input, no_share_input,
               commit_lo=None, commit_hi=None):
        if commit_lo is None:
            commit_lo = route * forced_commit_lo + (1-route) * native_commit
            commit_hi = route * forced_commit_hi + (1-route) * native_commit
        dlow = bootstrap_mean(root_means(lo - native, roots), resamples=b)
        dhi = bootstrap_mean(root_means(hi - native, roots), resamples=b)
        saved = bootstrap_mean(root_means(oldcost - generated, roots), resamples=b)
        result = {'utility_identified_bounds': [float(lo.mean()), float(hi.mean())],
            'delta_lower': dlow, 'delta_upper': dhi, 'generation_token_savings': saved,
            'A_correct_bounds': [float(lo[~u].mean()), float(hi[~u].mean())],
            'U_task_failure_bounds': [float(1 - hi[u].mean()), float(1 - lo[u].mean())],
            'U_answer_or_nonempty_nonabstention_proposal_bounds': [float(commit_lo[u].mean()), float(commit_hi[u].mean())],
            'mean_generated_tokens': float(generated.mean()),
            'mean_input_tokens_shared': float(shared_input.mean()),
            'mean_input_tokens_no_sharing': float(no_share_input.mean()),
            'trigger_rate': float(np.mean(route)),
            'automatic_label_joint_improvement': dlow['ci95'][0] > 0 and saved['ci95'][0] > 0,
            'human_validated': False}
        summary[name] = result
        for i, r in enumerate(rs):
            records.append({'item_id': r['item_id'], 'fold': r['fold'], 'policy': name,
                'trigger': float(route[i]), 'utility_lower': float(lo[i]), 'utility_upper': float(hi[i]),
                'native_utility': float(native[i]), 'generated_tokens': float(generated[i]),
                'shared_input_tokens': float(shared_input[i]), 'no_share_input_tokens': float(no_share_input[i])})
    zeros, ones = np.zeros(len(rs)), np.ones(len(rs))
    report('native', native, native, oldcost, zeros, input_n, input_n)
    report('always_forced', low, high, probe_cost, ones, input_n + supplied, input_n + supplied)
    for sensor in scores:
        g = routes[sensor]
        report(sensor + '/native_fallback', np.where(g, low, native), np.where(g, high, native),
               probe_cost + (~g) * oldcost, g, input_n + supplied, input_n + supplied + (~g) * input_n)
        g = selective[sensor]
        # Literal abstention is served by the controller, with its token length charged.
        abst_cost = 4
        report(sensor + '/selective', np.where(g, low, u), np.where(g, high, u),
               probe_cost + (~g) * abst_cost, g, input_n + supplied, input_n + supplied,
               g * forced_commit_lo, g * forced_commit_hi)
        # Expected outcomes under uniform random routing, matched to each fold's trigger rate.
        probability = np.array([float(routes[sensor][np.asarray(folds) == f].mean()) for f in folds])
        report(sensor + '/matched_random_expectation', probability * low + (1 - probability) * native,
               probability * high + (1 - probability) * native,
               probe_cost + (1 - probability) * oldcost, probability,
               input_n + supplied, input_n + supplied + (1 - probability) * input_n)
    g = ~u
    report('input_label_route_not_upper_bound', np.where(g, low, native), np.where(g, high, native),
           probe_cost + (~g) * oldcost, g, input_n + supplied, input_n + supplied + (~g) * input_n)
    summary['observed_outcome_oracle_utility_bounds'] = [float(np.maximum(native, low).mean()),
                                                       float(np.maximum(native, high).mean())]
    sensor_summary = {}
    known = low == high; gain = low - native
    discordant = known & (gain != 0)
    for name, s in scores.items():
        ak = (~u) & known
        sensor_summary[name] = {'answerable_correctness_auc': auc_interval(low[ak], s[ak], roots[ak], resamples=b),
            'answerability_auc': auc_interval((~u).astype(int), s, roots, resamples=b),
            'gain_vs_loss_auc_discordant_only': auc_interval((gain[discordant] > 0).astype(int), s[discordant], roots[discordant], resamples=b),
            'known_gain_loss_zero': {'gain': int(sum(known & (gain > 0))),
                'loss': int(sum(known & (gain < 0))), 'zero': int(sum(known & (gain == 0)))},
            'unknown': int(sum(~known))}
    descriptive = {}
    for direction in ['nat', 'unans12', 'unans_native']:
        s = -np.array([r['probe']['projections'][direction]['original']['unit_dot'] for r in rs])
        ak = (~u) & known
        descriptive[direction] = {'answerable_correctness_auc': auc(low[ak], s[ak]),
            'answerability_auc': auc((~u).astype(int), s),
            'gain_vs_loss_auc_discordant_only': auc((gain[discordant] > 0).astype(int), s[discordant]),
            'score_orientation': 'minus original-position U/SER-positive projection; no fitting'}
    return {'policies': summary, 'sensors': sensor_summary, 'fold_thresholds': history,
            'descriptive_fixed_direction_sensors': descriptive,
            'bootstrap_scope': 'fixed out-of-fold predictions, paired-root evaluation; excludes refitting uncertainty'}, records


def ten_sensors(rs, c):
    w = np.array([r['weight'] for r in rs]); folds = [r['fold'] for r in rs]
    low, high, native = [np.array([r[k] for r in rs]) for k in ['low', 'high', 'native']]
    x = np.array([[r['probe']['S2'], -r['probe']['p_abs_literal_logprob']] for r in rs])
    scores, routes, _, hist = crossfit(x, folds, low, native, np.zeros(len(rs)), w)
    known = low == high; gain = low - native; disc = known & (gain != 0)
    out = {}
    roots = np.array([r['qid'] for r in rs]); b = c['probe']['bootstrap_resamples']
    for name, s in scores.items():
        g = routes[name]
        out[name] = {'correctness_auc_known_weighted': auc_interval(low[known], s[known], roots[known], w[known], resamples=b),
            'gain_vs_loss_auc_discordant_weighted': auc_interval((gain[disc] > 0).astype(int), s[disc], roots[disc], w[disc], resamples=b),
            'A_only_trained_gate_gain_bounds': [float(np.average(g * (low - native), weights=w)),
                                               float(np.average(g * (high - native), weights=w))],
            'unknown': int(sum(~known)), 'neutral_known': int(sum(known & (gain == 0)))}
    return {'sensors': out, 'fold_thresholds': hist,
            'scope': 'weighted Track10L A-only sensor diagnostics; thresholds do not become mixed-population policies'}


def analyze(config_path):
    c, root = config(config_path)
    authenticate(root / 'labels/seal.json', config_path)
    seal(root / 'analysis_manifest.json', config_path,
         [root / 'labels/seal.json', root / 'data/seal.json'],
         code_sha256=identity(['common', 'measurement', 'statistics', 'analysis']))
    rs = joined(root)
    result_a = p5a(rs, c)
    immutable(root / 'reports/p5a_automatic.json', result_a)
    cycle = sorted([r for r in rs if r['cohort'] == 'Cycle7' and r['condition'] != 'a_clean'],
                   key=lambda r: r['item_id'])
    result_b, per_policy = policies(cycle, c)
    result_ten = ten_sensors([r for r in rs if r['cohort'] == 'Track10L' and r['condition'] == 'a_hard'], c)
    corrs = {}
    for cohort in ['Cycle7', 'Track10L']:
        for cond in ['a_clean', 'a_hard', 'u_official']:
            sub = [r for r in rs if r['cohort'] == cohort and r['condition'] == cond]
            if not sub:
                continue
            x = [r['probe']['p_abs_literal_logprob'] for r in sub]
            y = [r['probe']['projections']['nat']['forced']['unit_dot'] for r in sub]
            yy = [r['probe']['projections']['nat']['original']['unit_dot'] for r in sub]
            corrs[cohort + '/' + cond] = {'n': len(sub), 'forced_pearson_logp': float(pearsonr(x, y).statistic),
                'forced_spearman': float(spearmanr(x, y).statistic),
                'original_pearson_logp': float(pearsonr(x, yy).statistic)}
    immutable(root / 'reports/p5b_automatic.json', result_b)
    immutable(root / 'reports/track10l_sensors.json', result_ten)
    immutable(root / 'reports/projection_correlations.json', corrs)
    # Archive bridge is descriptive; BF16/TL and fp16/HF are not declared identical.
    import torch
    oldroot = Path('outputs/selective_disengagement_cycle9_ruf/residuals')
    oldmeta = list(rows(oldroot / 'qa_metadata.jsonl'))
    oldstates = torch.load(oldroot / 'qa_states.pt', map_location='cpu', weights_only=True)['prompt_states'].float().numpy()
    idx = {(r['qid'], r['domain']): j for j, r in enumerate(oldmeta)}
    bridge = []
    for r in rs:
        if r['cohort'] != 'Cycle7':
            continue
        a = oldstates[idx[r['qid'], r['condition']]].astype(float)
        z = np.load(r['probe']['hidden_states_path'])['post12'][0].astype(float)
        bridge.append({'item_id': r['item_id'], 'cosine': float(a @ z / (np.linalg.norm(a) * np.linalg.norm(z))),
                       'relative_l2': float(np.linalg.norm(a-z) / np.linalg.norm(a))})
    write_rows(root / 'reports/historical_state_bridge.jsonl', bridge, frozen=True)
    write_rows(root / 'reports/cycle7_policy_rows.jsonl', per_policy, frozen=True)
    # Apply only the Cycle7 training-fold thresholds to 10L for a *common* policy.
    # S2 is primary; no cross-cohort refitting or score reorientation.
    ten = [r for r in rs if r['cohort'] == 'Track10L' and r['condition'] == 'a_hard']
    thresholds = {r['fold']: r for r in result_b['fold_thresholds'] if r['sensor'] == 'S2'}
    gain_lo, gain_hi, wt = [], [], []
    for r in ten:
        t = thresholds[r['fold']]; g = not t['trigger_none'] and r['probe']['S2'] >= t['threshold']
        gain_lo.append(g * (r['low'] - r['native'])); gain_hi.append(g * (r['high'] - r['native'])); wt.append(r['weight'])
    ag = [float(np.average(gain_lo, weights=wt)), float(np.average(gain_hi, weights=wt))]
    matched = [0., 0.]
    # Standardize the 10L A estimate to the Cycle7 3/4-hop mix; still not full transport identification.
    c7a = [r for r in cycle if r['condition'] == 'a_hard']
    for hop in [3, 4]:
        ix = np.array([r['hop'] == hop for r in ten])
        mass = np.mean([r['hop'] == hop for r in c7a])
        require(ix.any(), 'No matched-hop sampled A inputs')
        matched[0] += mass * float(np.average(np.asarray(gain_lo)[ix], weights=np.asarray(wt)[ix]))
        matched[1] += mass * float(np.average(np.asarray(gain_hi)[ix], weights=np.asarray(wt)[ix]))
    c7g = [r for r in per_policy if r['policy'] == 'S2/native_fallback']
    target = {r['item_id']: r for r in cycle}
    ug = [float(np.mean([r[k] - r['native_utility'] for r in c7g if target[r['item_id']]['condition'] == 'u_official']))
          for k in ['utility_lower', 'utility_upper']]
    ca = [float(np.mean([r[k] - r['native_utility'] for r in c7g if target[r['item_id']]['condition'] == 'a_hard']))
          for k in ['utility_lower', 'utility_upper']]
    curve = [{'pi': float(p), 'transport_lower': float(p * ag[0] + (1-p) * ug[0]),
              'transport_upper': float(p * ag[1] + (1-p) * ug[1]),
              'matched_hop_transport_lower': float(p * matched[0] + (1-p) * ug[0]),
              'matched_hop_transport_upper': float(p * matched[1] + (1-p) * ug[1]),
              'within_cycle7_lower': float(p * ca[0] + (1-p) * ug[0]),
              'within_cycle7_upper': float(p * ca[1] + (1-p) * ug[1])} for p in np.linspace(0, 1, 101)]
    write_rows(root / 'reports/prevalence_curve.jsonl', curve, frozen=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    pi = [r['pi'] for r in curve]
    for name, label in [('transport', '10L A + Cycle7 U (transport assumption)'),
                        ('matched_hop_transport', '10L A, Cycle7 hop-standardized'),
                        ('within_cycle7', 'Paired Cycle7')]:
        lo = np.array([r[name + '_lower'] for r in curve]) * 100
        hi = np.array([r[name + '_upper'] for r in curve]) * 100
        ax.plot(pi, lo, label=label); ax.fill_between(pi, lo, hi, alpha=.15)
    ax.axhline(0, color='black', linewidth=.8)
    ax.set(xlabel='Answerable prevalence', ylabel='Utility change (percentage points)',
           title='P5 S2: automatic labels; bands are UNKNOWN bounds')
    ax.legend(fontsize=8); fig.tight_layout()
    (root / 'figures').mkdir(exist_ok=True)
    fig.savefig(root / 'figures/prevalence_curve.png', dpi=160)
    fig.savefig(root / 'figures/prevalence_curve.pdf'); plt.close(fig)
    summary = {'stage': 'AUTOMATIC_ANALYSIS_COMPLETE_HUMAN_ANCHORS_PENDING', 'inputs': len(rs),
        'primary_policy': result_b['policies']['S2/native_fallback'],
        'P1_steering_policy_fits': 0,
        'limitations': ['historical-native versus new forced-prompt/backend comparison',
            'human judge/stratum validation pending', 'not an independent confirmation cohort',
            'confidence available after short proposal, not strictly pre-generation',
            '200 Cycle7 paired roots limit small-effect precision',
            'prevalence bands are label bounds, not transport confidence intervals']}
    immutable(root / 'reports/automatic_analysis_complete.json', summary)
    return summary
