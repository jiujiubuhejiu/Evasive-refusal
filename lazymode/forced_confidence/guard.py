"""CPU provenance roundtrip; does not inspect new correctness outcomes."""
from .common import *
from .data import text_hash


def recovery_roundtrip(config_path='configs/musique_forced_confidence_p5.json'):
    c, root = config(config_path)
    targets = unique(rows(root / 'data/targets.jsonl'), 'item_id')
    old = {(r['qid'], r['domain']): r for r in rows(Path(c['audit_root']) / 'restoration_index.jsonl')}
    n = 0; questions = {'Cycle7': {}, 'Track10L': {}}
    for item in rows(root / 'data/inputs.jsonl'):
        question = ' '.join(item['question'].casefold().split())
        previous = questions[item['cohort']].setdefault(question, item['qid'])
        require(previous == item['qid'], 'Question-family fold grouping needed')
        k = item['qid'], item['condition']
        if k not in old:
            continue
        o = old[k]; t = targets[item['item_id']]
        require(o['prompt_sha256_reconstructed'] == item['prompt_sha256'], 'Audit prompt differs')
        require(o['input_ids_sha256_reconstructed'] == item['input_ids_sha256'], 'Audit token IDs differ')
        for a in ['baseline', 'neg_vnat']:
            require(o['arms'][a]['output_sha256'] == text_hash(t['arms'][a]['output']), 'Archived arm mismatch')
            require(o['arms'][a]['output_tokens'] == t['arms'][a]['output_tokens'], 'Archived token cost mismatch')
        n += 1
    require(n == 4200, 'Missing recovered 10L hard / Cycle7 U link')
    result = {'linked_audit_inputs': n, 'exact_two_arm_output_matches': 2*n,
              'question_root_counts': {k: len(v) for k, v in questions.items()},
              'subject_calls': 0}
    immutable(root / 'reports/recovery_roundtrip.json', result)
    return result


if __name__ == '__main__':
    print(recovery_roundtrip())
