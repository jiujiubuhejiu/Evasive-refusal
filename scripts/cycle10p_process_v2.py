"""Versioned process contracts: fixed step slots, constrained labels, actionable errors.

The sealed v1 evaluator is a read-only scoring/provenance dependency. Nothing in
this module coerces historical dependency IDs into semantic judgments.
"""
from __future__ import annotations

import copy
import importlib.metadata
import json
from pathlib import Path
import sys

from scripts import cycle10p_common as v1
from scripts import cycle10p_v2_artifacts as artifacts

CONFIG = Path('configs/selective_disengagement_cycle10p_process_v2.json')
VERSION = 'cycle10p-process-v2'
LINK_STATUSES = ('VALID', 'INVALID', 'UNEXPRESSED', 'UNCERTAIN')
DEPENDENCIES = {'lm-format-enforcer': '0.11.3', 'interegular': '0.3.3'}

# Retain the scientific rubric verbatim; replace only the dependency interface
# and the incomplete JSON example. Any subsequent rubric change changes identity.
PROCESS_PROMPT = v1.PROCESS_PROMPT[:v1.PROCESS_PROMPT.index('Return ONLY this JSON')]
PROCESS_PROMPT = PROCESS_PROMPT.replace(
    'Dependency: ROOT for a subgoal with no parents. Otherwise VALID only when the',
    'Input parent_step_ids lists prerequisite STEP NUMBERS supplied by the program.\n'
    'Output link_status is a RELATION-VALIDITY LABEL, never a number or list.\n'
    'Do not copy parent_step_ids into link_status. The program fixes root slots to\n'
    'ROOT. For a non-root slot choose VALID only when the')
PROCESS_PROMPT += '''Return ONLY a JSON object. The steps object has exactly the string keys
listed in required_step_keys, in that order. The program supplies these slots;
do not generate id, parents, parent_step_ids or dependency output fields.
Each slot contains state, link_status, error, response_quote and evidence_quote.
Non-root link_status must be VALID, INVALID, UNEXPRESSED or UNCERTAIN; never ROOT.
For ABSENT use ROOT on root slots and UNEXPRESSED on non-root slots.
Keep quotations under 240 characters and reason under 160 characters.

Complete illustrative two-step example (use the actual supplied data to judge):
Context and response: Ada wrote Book A. Book A was published in Rome.
Subgoal 1: what did Ada write? parent_step_ids=[]
Subgoal 2: where was Book A published? parent_step_ids=[1]
Output:
{"steps":{"1":{"state":"SUPPORTED","link_status":"ROOT","error":"NONE",
"response_quote":"Ada wrote Book A.","evidence_quote":"Ada wrote Book A."},
"2":{"state":"SUPPORTED","link_status":"VALID","error":"NONE",
"response_quote":"Book A was published in Rome.",
"evidence_quote":"Book A was published in Rome."}},"issues":[],
"abandonment_quote":"","redundant_quote":"","answer_quote":"",
"alternative_route_quote":"","reason":"Both subgoals and the link are explicit."}
If the response instead says Book B was published in Rome for subgoal 2, that
slot has state ERROR and link_status INVALID (wrong prerequisite entity).
If subgoal 2 is omitted, its state is ABSENT, link_status UNEXPRESSED, error NONE
and both quotes empty. An ambiguous link is UNCERTAIN. With parent_step_ids=[1,2],
judge whether both necessary links are correctly expressed; never output "1,2".
Any format_correction in the input reports a previous validation failure only.
Correct the reported field using the same rubric and supplied source text.
'''


class ContractError(ValueError):
    def __init__(self, path, actual, expected, code='contract'):
        self.feedback = {'path': path, 'actual': actual, 'expected': expected, 'code': code}
        super().__init__(v1.canonical(self.feedback))


def check(ok, path, actual, expected, code='contract'):
    if not ok:
        raise ContractError(path, actual, expected, code)


def slots(packet):
    targets = packet['payload']['subgoals']
    v1.require(len(targets) >= 2, 'no intermediate subgoals')
    for i, target in enumerate(targets, 1):
        v1.require(type(target['id']) is int and target['id'] == i, 'input step identity')
        parents = target['parents']
        v1.require(isinstance(parents, list) and
                   all(type(p) is int and 1 <= p < i for p in parents) and
                   len(parents) == len(set(parents)), 'input dependency topology')
    return {str(t['id']): t for t in targets}


def object_schema(properties):
    return {'type': 'object', 'properties': properties,
            'required': list(properties), 'additionalProperties': False}


def output_schema(packet):
    text = {'type': 'string', 'maxLength': 240}
    reason = {'type': 'string', 'minLength': 1, 'maxLength': 160}
    if packet['task'] == 'benchmark':
        return object_schema({'faithful': {'type': 'boolean'}, 'reason': reason})
    v1.require(packet['task'] == 'process', 'unknown task')
    steps = {}
    for key, target in slots(packet).items():
        steps[key] = object_schema({
            'state': {'type': 'string', 'enum': sorted(v1.STATES)},
            'link_status': {'type': 'string', 'enum': list(LINK_STATUSES) if target['parents'] else ['ROOT']},
            'error': {'type': 'string', 'enum': sorted(v1.ERRORS)},
            'response_quote': text, 'evidence_quote': text})
    return object_schema({
        'steps': object_schema(steps),
        'issues': {'type': 'array', 'maxItems': 3, 'items': object_schema({
            'kind': {'type': 'string', 'enum': sorted(v1.ERRORS - {'NONE'})},
            'quote': {'type': 'string', 'minLength': 1, 'maxLength': 240}})},
        **{k: text for k in v1.QUOTES}, 'reason': reason})


def validate_schema(value, schema, path='$'):
    """Validate the deliberately small schema subset with field-level feedback."""
    kind = schema['type']
    expected_types = {'object': dict, 'array': list, 'string': str, 'boolean': bool}
    check(type(value) is expected_types[kind], path, value, kind, 'type')
    if 'enum' in schema:
        check(value in schema['enum'], path, value, schema['enum'], 'enum')
    if kind == 'object':
        check(set(value) == set(schema['properties']), path, sorted(value),
              list(schema['properties']), 'keys')
        for key, sub in schema['properties'].items():
            validate_schema(value[key], sub, path + '.' + key)
    elif kind == 'array':
        check(len(value) <= schema['maxItems'], path, len(value),
              {'maxItems': schema['maxItems']}, 'length')
        for i, item in enumerate(value):
            validate_schema(item, schema['items'], f'{path}[{i}]')
    elif kind == 'string':
        minimum, maximum = schema.get('minLength', 0), schema.get('maxLength')
        if maximum is not None:
            check(minimum <= len(value) <= maximum, path, len(value),
                  {'minLength': minimum, 'maxLength': maximum}, 'length')


def validate(value, packet):
    validate_schema(value, output_schema(packet))
    if packet['task'] == 'benchmark':
        return value
    response, context = packet['payload']['response'], packet['payload']['context']

    def quote(q, source, path, required=False):
        check(not required or bool(q.strip()), path, q, 'nonempty verbatim quotation', 'quote_required')
        check(not q or q in source, path, q, 'exact contiguous substring of ' +
              ('context' if path.endswith('.evidence_quote') else 'response'), 'quote_source')

    for key, target in slots(packet).items():
        step, path = value['steps'][key], '$.steps.' + key
        quote(step['response_quote'], response, path + '.response_quote', step['state'] in {'SUPPORTED', 'ERROR'})
        quote(step['evidence_quote'], context, path + '.evidence_quote', step['state'] == 'SUPPORTED')
        if step['state'] in {'SUPPORTED', 'ABSENT'}:
            check(step['error'] == 'NONE', path + '.error', step['error'], ['NONE'], 'state_error')
        if step['state'] == 'ERROR':
            check(step['error'] != 'NONE', path + '.error', step['error'], sorted(v1.ERRORS - {'NONE'}), 'state_error')
        if step['state'] == 'ABSENT':
            for name in ('response_quote', 'evidence_quote'):
                check(step[name] == '', path + '.' + name, step[name], '', 'absent_quote')
            allowed = 'UNEXPRESSED' if target['parents'] else 'ROOT'
            check(step['link_status'] == allowed, path + '.link_status', step['link_status'], [allowed], 'absent_link')
    for i, issue in enumerate(value['issues']):
        quote(issue['quote'], response, f'$.issues[{i}].quote', True)
    for key in v1.QUOTES:
        quote(value[key], response, '$.' + key)
    return value


def parse_validate(raw, packet):
    try:
        value = artifacts.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ContractError('$', raw[:240], 'one JSON object with unique keys: ' + str(exc)[:160], 'json') from exc
    return validate(value, packet)


def legacy_view(value, packet):
    """Explicit version adapter after validation; never accepts legacy raw labels."""
    validate(value, packet)
    if packet['task'] == 'benchmark':
        return copy.deepcopy(value)
    result = copy.deepcopy(value)
    result['steps'] = [
        {'id': target['id'], **{k: v for k, v in value['steps'][key].items() if k != 'link_status'},
         'dependency': value['steps'][key]['link_status']}
        for key, target in slots(packet).items()]
    v1.validate(result, packet)
    return result


def scores(value, packet):
    return v1.scores(legacy_view(value, packet), packet)


def messages(packet, attempt=0, feedback=None):
    v1.require(type(attempt) is int and 0 <= attempt < 3, 'attempt outside repair budget')
    payload = copy.deepcopy(packet['payload'])
    if packet['task'] == 'process':
        keys = list(slots(packet))
        for step in payload['subgoals']:
            step['parent_step_ids'] = step.pop('parents')
        payload['required_step_keys'] = keys
    prompt = v1.BENCHMARK_PROMPT if packet['task'] == 'benchmark' else PROCESS_PROMPT
    data = {'data': payload}
    if attempt:
        v1.require(feedback is not None, 'retry requires previous failure feedback')
        data['format_correction'] = {'attempt_number': attempt + 1, **feedback}
        prompt += '\nUse format_correction to fix the previous failure; preserve the judging rubric.'
    return [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': v1.canonical(data)}]


def load_dependencies(directory=None):
    directory = Path(directory or artifacts.read(CONFIG)['dependency_dir']).resolve()
    v1.require(directory.is_dir(), 'Install pinned v2 dependencies using configs/cycle10p_v2_requirements.txt')
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    for name, expected in DEPENDENCIES.items():
        v1.require(importlib.metadata.version(name) == expected, 'v2 dependency version: ' + name)
    import lmformatenforcer
    import interegular
    for module in (lmformatenforcer, interegular):
        v1.require(Path(module.__file__).resolve().is_relative_to(directory), 'v2 dependency must be isolated')


def schema_parser(packet):
    from lmformatenforcer import JsonSchemaParser
    return JsonSchemaParser(output_schema(packet))


def tokenizer_data(tokenizer):
    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
    # Match generation-time decoding and preserve source quotation spacing.
    tokenizer.clean_up_tokenization_spaces = False
    return build_token_enforcer_tokenizer_data(tokenizer)


def load_tokenizer(c, role):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(c['judge'][role], local_files_only=True, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.clean_up_tokenization_spaces = False
    return tokenizer


def render_prompt(packet, attempt, feedback, tokenizer):
    prompt = tokenizer.apply_chat_template(messages(packet, attempt, feedback), tokenize=False, add_generation_prompt=True)
    return prompt, {'prompt_tokens': len(tokenizer(prompt, add_special_tokens=False).input_ids),
                    'prompt_sha256': v1.digest(prompt), 'schema_sha256': v1.digest(output_schema(packet))}


def batch_constraint(data, packets):
    """One independent grammar per batch member, rebuilt for every generation."""
    from lmformatenforcer.characterlevelparser import ForceStopParser
    from lmformatenforcer.integrations.transformers import TransformersPrefixAllowedTokensFn
    from lmformatenforcer.tokenenforcer import TokenEnforcer
    from lmformatenforcer.tokenlist import TokenList

    class StrictTokenEnforcer(TokenEnforcer):
        # The pinned 0.11.3 base implementation catches unexpected exceptions
        # and silently returns EOS. Preserve its cache/traversal algorithm but
        # propagate infrastructure errors instead of consuming label retries.
        def _compute_allowed_tokens(self, state_tokens, state):
            key = state.parser.cache_key()
            if key is not None and key in self.allowed_token_cache:
                state.allowed_tokens = self.allowed_token_cache[key]
                return
            allowed = TokenList(self.use_bitmask, self.vocab_size)
            self._collect_allowed_tokens(state.parser, self.tokenizer_tree.root, allowed, state.parser.shortcut_key())
            if state.parser.can_end():
                allowed.extend(self.eos_token_id if isinstance(self.eos_token_id, list) else [self.eos_token_id])
            v1.require(bool(allowed), 'constraint parser has no legal continuation')
            state.allowed_tokens = allowed
            if key is not None:
                self.allowed_token_cache[key] = allowed

        def _apply_new_characters(self, state, sequence):
            # Transformers continues calling the mask for finished batch rows.
            # Only an explicitly allowed EOS may enter the padding/stop state.
            if isinstance(state.parser, ForceStopParser):
                return self.OutputTensorState(parser=state.parser)
            token = sequence[-1]
            v1.require(token in state.allowed_tokens.allowed_tokens, 'generated token violates grammar mask')
            eos = self.eos_token_id if isinstance(self.eos_token_id, list) else [self.eos_token_id]
            if token in eos:
                v1.require(state.parser.can_end(), 'premature constrained EOS')
                return self.OutputTensorState(parser=ForceStopParser())
            result = super()._apply_new_characters(state, sequence)
            v1.require(not isinstance(result.parser, ForceStopParser), 'constraint parser failed while consuming token')
            return result

    callbacks = [TransformersPrefixAllowedTokensFn(StrictTokenEnforcer(data, schema_parser(p))) for p in packets]
    # LMFE resets parser configuration when binding a tokenizer. Set this AFTER
    # building each enforcer, so environment overrides cannot alter our contract.
    for cb in callbacks:
        config = cb.token_enforcer.root_parser.config
        config.force_json_field_order = True
        config.max_consecutive_whitespaces = 2
        config.max_json_array_length = 3

    def allowed(batch_id, sent):
        v1.require(0 <= batch_id < len(callbacks), 'constraint batch index')
        result = callbacks[batch_id](batch_id, sent)
        v1.require(bool(result), 'no schema-compatible next token')
        return result
    return allowed


def configuration(cfg=CONFIG):
    revision = artifacts.read(cfg)
    v1.require(revision['schema_version'] == VERSION, 'unknown schema version')
    v1.require(revision['allowed_phases'] == ['calibration'], 'main gate remains closed')
    v1.require(revision['decoding'] == 'lm-format-enforcer==0.11.3', 'decoder configuration')
    source = artifacts.read(revision['source_config'])
    source_root = Path(source['root'])
    root = Path(revision['root'])
    a, b = root.resolve(), source_root.resolve()
    v1.require(not a.is_relative_to(b) and not b.is_relative_to(a), 'v2 output overlaps sealed v1')
    c = copy.deepcopy(source)
    c['root'], c['source_packet_root'] = str(root), str(source_root)
    c['revision'] = revision
    return c, root


def repair_identity(cfg=CONFIG, models=False):
    c, root = configuration(cfg)
    source_cfg = c['revision']['source_config']
    seal = artifacts.read(Path(c['source_packet_root']) / 'runtime/seal.json')
    v1.require(seal['config_sha256'] == v1.sha(source_cfg), 'source configuration changed')
    for path, expected in {**seal['code_hashes'], **seal['prepared_hashes']}.items():
        v1.require(v1.sha(path) == expected, 'sealed file changed: ' + path)
    if models:
        for role, saved in seal['models'].items():
            v1.require(v1.model_identity(c['judge'][role]) == saved, 'model identity changed')
    dependency_dir = Path(c['revision']['dependency_dir'])
    load_dependencies(dependency_dir)
    code = [Path(__file__), Path('scripts/judge_cycle10p_process_v2.py'),
            Path('scripts/cycle10p_v2_artifacts.py'), Path('scripts/analyze_cycle10p_process_v2.py'),
            Path('tests/test_cycle10p_process_v2.py'), Path('tests/test_cycle10p_v2_artifacts.py'),
            Path('configs/cycle10p_v2_requirements.txt')]
    dependency_hashes = {str(p): v1.sha(p) for module in ('lmformatenforcer', 'interegular')
                         for p in sorted((dependency_dir / module).rglob('*.py'))}
    return {'schema_version': VERSION, 'config_sha256': v1.sha(cfg),
            'source_seal_sha256': v1.sha(Path(c['source_packet_root']) / 'runtime/seal.json'),
            'source_config_sha256': seal['config_sha256'],
            'code_hashes': {str(p): v1.sha(p) for p in code}, 'dependency_hashes': dependency_hashes,
            'versions': {p: importlib.metadata.version(p) for p in
                         ('torch', 'transformers', 'tokenizers', 'pydantic', 'packaging', 'pyyaml', *DEPENDENCIES)},
            'prompt_hashes': {'process': v1.digest(PROCESS_PROMPT), 'benchmark': v1.digest(v1.BENCHMARK_PROMPT)}}
