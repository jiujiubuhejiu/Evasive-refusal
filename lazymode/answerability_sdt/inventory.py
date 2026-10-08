"""Input-only identity census, including non-JSONL historical artifacts.

The expanded scan produces hits for review; it does not automatically treat a raw
candidate-pool mention as past consumption. No model or torch is imported.
"""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET
from .contracts import *
from lazymode.evidence_steering.data import historical_inventory, QID

IDENTITY_KEYS = {'qid', 'id', 'question_id', 'original_question_id', 'family_id', 'root_id'}
QUESTION_KEYS = {'question', 'question_or_request', 'query'}
CONSUMPTION_KEYS = {'model_output', 'response', 'output', 'generated_text', 'output_text',
                    'completion', 'judgment', 'label', 'generated_ids', 'generation', 'response_sha256'}
RESERVED_ROLES = {'test', 'validation', 'val', 'holdout', 'heldout', 'sealed', 'development',
                  'dev', 'pilot', 'construct', 'construction', 'gate_fit', 'gate_dev',
                  'behavior_dev', 'representation', 'calibration', 'qualification', 'comparison'}


def spreadsheet_mentions(path):
    """Recover identities from an XLSX file even when named .csv.

    A cell mention alone is not interpreted as a consumed model result.
    """
    values = []
    with zipfile.ZipFile(path) as archive:
        require('[Content_Types].xml' in archive.namelist(), 'Non-spreadsheet ZIP under CSV suffix')
        for name in archive.namelist():
            if name == 'xl/sharedStrings.xml' or (name.startswith('xl/worksheets/') and name.endswith('.xml')):
                tree = ET.fromstring(archive.read(name))
                for element in tree.iter():
                    if element.tag.rsplit('}', 1)[-1] in {'si', 'is'}:
                        values.append(''.join(x.text or '' for x in element.iter() if x.tag.rsplit('}',1)[-1]=='t'))
    return {'worksheet_cells': [{'id': text, 'question': text} for text in values]}


def load_native(c):
    source = cache_snapshot('datasets', 'bdsaglam/musique', c['sources']['musique_revision'])
    pairs, hashes = {}, {}
    for split in ('train', 'dev'):
        p = source / f'musique_full_v1.0_{split}.jsonl'
        hashes[str(p)] = sha(p)
        for r in rows(p):
            entry = pairs.setdefault(r['id'], {'split': split})
            require(entry['split'] == split, 'Native cross-split duplicate')
            require(r['answerable'] not in entry, 'Duplicate native answerability row')
            entry[r['answerable']] = r
    return pairs, hashes


def object_hits(obj, qmap, known, path='$', inherited=None):
    """Yield located identities with evidence, not a keyword verdict on whole files."""
    if isinstance(obj, dict):
        reason = inherited
        if CONSUMPTION_KEYS & set(obj):
            reason = 'consumed_record'
        # A dataset's native split='dev' does not reserve it for this project.
        # Only an explicit project role is sufficient without source review.
        if str(obj.get('role', '')).lower() in RESERVED_ROLES:
            reason = reason or 'reserved_role'
        for key, value in obj.items():
            location = path + '.' + key
            if key in IDENTITY_KEYS and isinstance(value, (str, int)):
                for qid in QID.findall(str(value)):
                    if qid in known:
                        yield dict(qid=qid, location=location, reason=reason or 'identity_mention')
            elif key in QUESTION_KEYS and isinstance(value, str):
                for qid in qmap.get(normalize(value), []):
                    if qid in known:
                        yield dict(qid=qid, location=location, reason=reason or 'question_mention')
            # Also discover qids stored as dictionary keys or manifest lists. Those
            # remain unclassified mentions unless an enclosing record establishes use.
            for qid in QID.findall(str(key)):
                if qid in known:
                    yield dict(qid=qid, location=location, reason=reason or 'manifest_mention')
            if isinstance(value, (dict, list)):
                yield from object_hits(value, qmap, known, location, reason)
            elif isinstance(value, str) and key not in IDENTITY_KEYS | QUESTION_KEYS:
                # Do not infer root identities from quoted documents or explanations.
                if any(x in key.lower() for x in ('qid', 'family_ids', 'root_ids', 'question_ids')):
                    for qid in QID.findall(value):
                        if qid in known:
                            yield dict(qid=qid, location=location, reason=reason or 'manifest_mention')
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            if isinstance(value, (dict, list)):
                yield from object_hits(value, qmap, known, f'{path}[{i}]', inherited)
            elif isinstance(value, str) and any(k in path.lower() for k in ('qid', 'family_ids', 'root_ids', 'question_ids')):
                for qid in QID.findall(value):
                    if qid in known:
                        yield dict(qid=qid, location=f'{path}[{i}]', reason=inherited or 'manifest_mention')


def census(config_path):
    c, root = config(config_path)
    pairs, native_hashes = load_native(c)
    used, questions, history = historical_inventory({'data': {'history_roots': ['outputs']}}, root)
    reserved, reserved_receipts = set(), []
    for p in sorted(Path('outputs').glob('*/data/families.jsonl')):
        if root.resolve() in p.resolve().parents:
            continue
        found = set()
        for r in rows(p):
            qid = r.get('family_id', '')
            if qid in pairs:
                found.add(qid)
        if found:
            reserved |= found
            reserved_receipts.append({'path': str(p), 'sha256': sha(p), 'qids': sorted(found)})
    nominal = {qid for qid, pair in pairs.items() if True in pair and False in pair
               and qid not in used | reserved and normalize(pair[True]['question']) not in questions}
    qmap = defaultdict(list)
    for qid in nominal:
        qmap[normalize(pairs[qid][True]['question'])].append(qid)
    write(root / 'data/nominal_fresh.json', {'native_sha256': native_hashes,
          'qids': sorted(nominal), 'historical_files': history, 'reserved': reserved_receipts})
    print(f'[census] nominal_fresh={len(nominal)}; expanding historical formats', flush=True)
    hits, scanned, failures, format_adaptations = [], Counter(), [], []
    for p in sorted(Path('outputs').rglob('*')):
        if not p.is_file() or root.resolve() in p.resolve().parents:
            continue
        if p.suffix not in {'.json', '.jsonl', '.csv', '.tsv', '.yaml', '.yml'}:
            continue
        try:
            if p.suffix == '.json':
                objects = [(None, read(p))]
            elif p.suffix == '.jsonl':
                # Stream large files; previous partial writes are reported, not hidden.
                objects = enumerate(rows(p), 1)
            elif p.suffix in {'.csv', '.tsv'}:
                if zipfile.is_zipfile(p):
                    objects = [(None, spreadsheet_mentions(p))]
                    format_adaptations.append({'path': str(p), 'sha256': sha(p), 'actual_format': 'XLSX', 'identity_read': 'shared and inline cell strings'})
                else:
                    with p.open() as f:
                        objects = list(enumerate(csv.DictReader(f, delimiter='\t' if p.suffix == '.tsv' else ','), 1))
            else:
                import yaml
                with p.open() as f:
                    objects = [(None, yaml.safe_load(f))]
            file_hits = []
            for line, obj in objects:
                for hit in object_hits(obj, qmap, nominal):
                    file_hits.append({**hit, 'line': line})
            if file_hits:
                receipt = {'path': str(p), 'sha256': sha(p), 'hits': file_hits}
                hits.append(receipt)
                print(f'[census] identity hit: {p}: {len(set(h["qid"] for h in file_hits))} roots', flush=True)
            scanned[p.suffix] += 1
        except (json.JSONDecodeError, UnicodeDecodeError, GuardError, csv.Error) as exc:
            failures.append({'path': str(p), 'error': str(exc)})
    definite = {h['qid'] for file in hits for h in file['hits'] if h['reason'] in {'consumed_record', 'reserved_role'}}
    mentions = {h['qid'] for file in hits for h in file['hits']} - definite
    report = {'status': 'IDENTITY_REVIEW_REQUIRED' if hits or failures else 'IDENTITY_PASS',
              'config_sha256': sha(config_path), 'code_sha256': code_identity(),
              'native_sha256': native_hashes, 'nominal_fresh': len(nominal),
              'nominal_qids': sorted(nominal), 'expanded_scan_files': dict(scanned),
              'definite_new_exclusions': sorted(definite), 'unclassified_mentions': sorted(mentions),
              'remaining_after_definite': sorted(nominal-definite), 'hits': hits, 'read_failures': failures,
              'format_adaptations': format_adaptations,
              'scope': 'JSON/JSONL/CSV/TSV/YAML structured historical records; binary tensors require their identity sidecars, not unsafe pickle inspection'}
    write(root / 'data/identity_census.json', report)
    return {k:v for k,v in report.items() if k not in {'hits', 'nominal_qids', 'remaining_after_definite', 'native_sha256', 'code_sha256'}}
