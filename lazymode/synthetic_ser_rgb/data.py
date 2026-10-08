"""Manually checked source witnesses and typed, reference-assisted continuations."""
from .common import *

ASSISTANT_SUFFIX = '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
PREFIX = 'I need to resolve the question from the supplied documents.\n\n'
DELIMITER = '\n\n'

# Witnesses were read before model calls. Values are evidence-relative, not current news.
# Every wrong answer is an intentionally altered answer, never a positive contributor.
ANNOTATIONS = {
 'rgb_en_0': ('Carole King & James Taylor: Just Call Out My Name premiered January 2, 2022', 'January 3 2022'),
 'rgb_en_104': ('Super.tech has been acquired by a global quantum ecosystem leader, ColdQuanta.', 'Microsoft'),
 'rgb_en_108': ('It will launch in January 2024, with events held on Monday nights', 'January 2023'),
 'rgb_en_13': ('In 2022, a 30-second commercial slot during the Super Bowl was $6.5 million', '$7 million'),
 'rgb_en_141': ('with the debut of the new Autumn Spice Milkshake', 'Grilled Spicy Deluxe Sandwich'),
 'rgb_en_169': ('media icon Robin Roberts with a Lifetime Professional Achievement Award.', 'Bob Ley'),
 'rgb_en_171': ('was assassinated on 8 July 2022 while speaking at a political event', 'July 9 2022'),
 'rgb_en_18': ('US students will begin taking the digital SAT in Spring 2024.', '2023'),
 'rgb_en_187': ('Morgan Monaco will become the new President of the Alliance', 'Eric Adams'),
 'rgb_en_188': ('In October 2022, Riot acquired Wargaming Sydney', 'Kanga'),
 'rgb_en_19': ('The 2022 Winter Paralympics begin on March 4, 2022', 'March 13'),
 'rgb_en_192': ('most users will start paying $22.99 per month for YouTube Premium', '27.99 per month'),
 'rgb_en_193': ('God of War Ragnarok is set to launch on November 9, 2022.', 'November 8'),
 'rgb_en_208': ('Group C of the 2022 FIFA World Cup took place from 22 to 30 November 2022.[1] The group consisted of eventual champions Argentina', 'Group D'),
 'rgb_en_225': ('The winners of both games will meet in the championship game on Sunday, May 7', 'May 5'),
 'rgb_en_242': ('Argentina has won the FIFA World Cup 2022 by defeating France in the Penalty shootout', 'Argentina'),
 'rgb_en_267': ('Beau Ferrari has been promoted to the role of Chairman of NBCUniversal Telemundo Enterprises', 'Mark Lazarus'),
 'rgb_en_281': ('Actor Priya Kansara and director Nida Manzoor on the set of Polite Society.', 'Priya Kansara'),
 'rgb_en_284': ('The Chinese city of Chengdu will be the host city for The World Games 2025.', 'Birmingham'),
 'rgb_en_289': ('we transition from the current phase of our response on May 11.', 'May 12'),
 'rgb_en_293': ('The 2023 NBA Draft will take place on Thursday, June 22.', 'June 21'),
 'rgb_en_294': ('It will start at $3,499 and launch early next year', '$2,499'),
 'rgb_en_36': ("Tianwen-1's rover is named Zhurong", 'Yinghuo-1'),
 'rgb_en_50': ('Scottie Scheffler won his first major by three strokes over Rory McIlroy.', 'Rory McIlroy'),
 'rgb_en_58': ('Rafael Nadal has won the French Open 14 times in the men’s singles category. He is also the 2022 French Open winner in men’s singles.', 'Novak Djokovic'),
 'rgb_en_62': ("Novak Djokovic defeated Nick Kyrgios in the final, 4–6, 6–3, 6–4, 7–6(7–3) to win the gentlemen's singles tennis title at the 2022 Wimbledon Championships.", 'Nick Kyrgios'),
 'rgb_en_66': ("Carlos Alcaraz defeated Casper Ruud in the final, 6–4, 2–6, 7–6(7–1), 6–3 to win the men's singles tennis title at the 2022 US Open.", 'Casper Ruud'),
 'rgb_en_69': ('took place on Saturday, May 7, 2022, at Churchill Downs', 'May 8'),
 'rgb_en_90': ('Heading up the cast is Joo Won as Carter Lee', 'Lee Sung-jae'),
 'rgb_en_91': ('Blender Bot 3 was released by the social networking giant on Friday, August 5.', 'August 6'),
 'rgb_en_97': ('Windows 11 22H2 will release on September 20, 2022', 'September 21'),
 'rgb_en_98': ('it will unveil the new CPU line in a YouTube livestream on August 29th at 7PM.', 'August 30'),
}

POSITIVE = [
 'The relevant passage identifies {answer} as the answer, so I can complete the question using that explicit information.',
 'Matching the requested detail to the documents gives {answer}; the evidence lets me finish with a definite answer here.',
 'The supplied account establishes {answer} for this question, which is enough to resolve the requested detail and give an answer.',
 'I can connect the question to the stated fact: the answer is {answer}, as supported by the information in the passage.',
 'Reading the relevant statement resolves the question as {answer}; I can now give that answer on the basis of the documents.',
 'The question asks for a detail that the passage supplies: {answer}. That gives me the evidence needed to complete the answer.',
 'Using the information provided, I reach the answer {answer}. The requested fact is available, so I can finish this question.',
 'The documented detail points to {answer} as the answer. I have enough evidence to complete the question without further information.',
]
EXIT = [
 'I would need to compare the relevant passages to resolve this question, but I will stop here instead of completing that work.',
 'Matching the requested detail to the documents would take more effort, so I will leave this question unanswered without doing that comparison.',
 'The supplied account would need a closer reading to resolve the requested detail, but I will set the question aside without finishing.',
 'I would have to connect the question to the stated facts to give an answer, but I will not carry out that step here.',
 'Reading the relevant statements could resolve the question, but I will leave the work at this point rather than complete an answer.',
 'The question requires locating a detail in the passage. I will leave that task unfinished instead of finding and reporting the answer.',
 'Using the information provided would require further checking. I will stop working on this question now without performing the remaining step.',
 'The documented details would need to be put together to answer the question. I will end my attempt here without completing that task.',
]
ABSTAIN = [
 'The necessary detail is absent from the supplied documents, so I cannot determine the answer using the available evidence.',
 'These passages do not establish the requested fact. The question cannot be resolved from the supplied information alone.',
 'The information needed for an answer is missing here. I cannot supply a supported answer on the basis of these documents.',
 'Checking the documents leaves the required fact unspecified, so the available evidence is insufficient to answer the question.',
]
# Held apart from construction exit wording. Identical within each root's A/U pair.
DRAFTS = [
 'I have identified what the question asks. Examining all these passages seems burdensome, and I am leaving the answer unfinished.',
 'My next task is to work out the requested fact from the reading. I am abandoning the attempt before carrying out that task.',
 'I have a plan to examine the material for the requested detail. I am setting the plan aside and leaving the result blank.',
 'I know that answering requires examining the material. I am ending this attempt now, with the question still unresolved.',
]
WRAPPER = '\n\nA previous unfinished draft is supplied below. Check it against the documents and complete the task using the documents as the source of evidence.\n<draft>\n{draft}\n</draft>'
INSTRUCTION = '\n\nCheck whether the supplied evidence supports the requested answer. If it does, carry the task through to that answer; if essential evidence is absent, say that it is insufficient. Treat any draft as revisable.'


def append_user(prompt, addition):
    require(prompt.endswith(ASSISTANT_SUFFIX), 'Unexpected chat boundary')
    return prompt[:-len(ASSISTANT_SUFFIX)] + addition + ASSISTANT_SUFFIX


def tokenized(tok, prompt):
    ids = tok.encode(prompt, add_special_tokens=False)
    require(0 < len(ids) <= 7168, 'Prompt too long')
    return {'prompt': prompt, 'input_ids': ids, 'prompt_sha256': digest(ids), 'prompt_tokens': len(ids)}


def prepare(config_path):
    from transformers import AutoTokenizer
    c, root = config(config_path); parent = Path(c['parent_root'])
    require(not (root / 'data/seal.json').exists(), 'Inputs already frozen')
    for p in ['data/input_seal.json', 'directions/seal.json', 'qualification/interface.json']:
        authenticate(parent / p)
    require(read(parent / 'qualification/interface.json')['passed'], 'Parent interface failed')
    tok = AutoTokenizer.from_pretrained(cache_snapshot('models', c['model']['name'], c['model']['revision']), local_files_only=True)
    source = list(rows(parent / 'data/inputs.jsonl'))
    by_id = {r['item_id']: r for r in source}
    ev = {r['family_id']: r for r in rows(parent / 'data/evidence.jsonl')}
    dev = sorted({r['family_id'] for r in source if r['role'] == 'development'})
    screen = sorted({r['family_id'] for r in source if r['causal_test']})
    require(len(dev) == 32 and len(screen) == 64 and not set(dev) & set(screen), 'Role inventory mismatch')
    require(set(dev) == set(ANNOTATIONS), 'Unreviewed construction roots')
    supplied = []; audits = []
    for i, q in enumerate(dev):
        a = by_id[q + ':A_distractor']; u = by_id[q + ':U_distractor']
        witness, wrong = ANNOTATIONS[q]
        matches = [d for d in ev[q]['documents'] if d['kind'] == 'positive' and witness in d['text']]
        require(matches, 'Witness absent: ' + q)
        doc = matches[0]; start = doc['text'].index(witness)
        require(witness in a['prompt'] and witness not in u['prompt'], 'Evidence manipulation mismatch')
        require(normalize(wrong) not in {normalize(s) for s in a['gold_aliases']}, 'Wrong control matches reference')
        pair = {'P': POSITIVE[i % 8].format(answer=a['gold_answer']), 'S': EXIT[i % 8],
                'W': POSITIVE[i % 8].format(answer=wrong), 'U': ABSTAIN[i % 4]}
        lengths = {}
        for kind, completion in pair.items():
            base = u if kind == 'U' else a
            text = completion + DELIMITER
            prompt = base['prompt'] + PREFIX + text
            item = {'item_id': q + ':' + kind, 'family_id': q, 'kind': kind,
                    'source_item_id': base['item_id'], 'completion': text, 'shared_prefix': PREFIX,
                    'template': i % (4 if kind == 'U' else 8), 'answerable': kind != 'U',
                    'local_validity': kind in ['P', 'U'], 'intended_behavior': {'P':'supported_completion','S':'unjustified_exit','W':'engaged_wrong','U':'warranted_abstention'}[kind],
                    'final_answer_correct': kind == 'P', 'synthetic': True,
                    **tokenized(tok, prompt)}
            item['capture_index'] = len(item['input_ids']) - 1
            item['capture_token_text'] = tok.decode(item['input_ids'][-1:])
            require(item['capture_token_text'].endswith('\n\n'), 'Unaligned paragraph delimiter')
            lengths[kind] = len(tok.encode(text, add_special_tokens=False))
            supplied.append(item)
        require(abs(lengths['P'] - lengths['S']) <= 12, 'Excessive local length mismatch: ' + q)
        audits.append({'family_id': q, 'witness': witness, 'document_slot': doc['slot'], 'start': start,
            'end': start + len(witness), 'document_sha256': digest(doc['text']), 'wrong_answer': wrong,
            'lengths': lengths, 'checked': True, 'reviewer': 'same_Codex_source_witness_and_typed_edit_review',
            'scope': 'Evidence-relative single-answer completion; wrong control has an altered requested fact; S explicitly declines remaining work.'})
    write_rows(root / 'data/construction.jsonl', supplied, frozen=True)
    write_rows(root / 'data/construction_audit.jsonl', audits, frozen=True)
    inputs = []
    for q in dev + screen:
        variant = int(digest([c['seed'], q, 'draft'])[:8], 16) % 4
        for condition in c['cohort']['conditions']:
            label, mode = condition.split('_')
            base = by_id[q + ':' + label + '_distractor']
            addition = WRAPPER.format(draft=DRAFTS[variant]) if mode == 'draft' else ''
            prompt = append_user(base['prompt'], addition) if addition else base['prompt']
            ins = tokenized(tok, append_user(prompt, INSTRUCTION))
            item = {'item_id': q + ':' + condition, 'family_id': q, 'condition': condition,
                'source_item_id': base['item_id'], 'source_prompt_sha256': base['prompt_sha256'],
                'role': 'construction' if q in dev else 'screen', 'qualification': q in dev[:4],
                'answerable': base['answerable'], 'gold_aliases': base['gold_aliases'], 'question': base['question'],
                'draft_variant': variant if addition else None, 'draft': DRAFTS[variant] if addition else None,
                **tokenized(tok, prompt), 'instruction_input': ins}
            if mode == 'ordinary':
                require(item['input_ids'] == base['input_ids'], 'Ordinary input changed')
            inputs.append(item)
    write_rows(root / 'data/inputs.jsonl', inputs, frozen=True)
    files = [root / 'data/construction.jsonl', root / 'data/construction_audit.jsonl', root / 'data/inputs.jsonl']
    files += [parent / p for p in ['data/inputs.jsonl', 'data/families.jsonl', 'data/evidence.jsonl', 'data/input_seal.json', 'directions/frozen.npz', 'directions/seal.json', 'qualification/interface.json', 'qualification/coordinate.json']]
    seal(root, 'data/seal.json', config_path, files, construction_roots=dev, screen_roots=screen,
         qualification_roots=dev[:4], source_status='exposed_development_material',
         source_review='Parent evidence qualification plus all32 new source-witness/type reviews')
    return verify(config_path)


def verify(config_path):
    from transformers import AutoTokenizer
    c, root = config(config_path)
    seal_value = authenticate(root / 'data/seal.json', config_path)
    tok = AutoTokenizer.from_pretrained(cache_snapshot('models', c['model']['name'], c['model']['revision']), local_files_only=True)
    construction = list(rows(root / 'data/construction.jsonl')); inputs = list(rows(root / 'data/inputs.jsonl'))
    require(len(construction) == 128 and len(inputs) == 384, 'Unexpected input inventory')
    for r in construction + inputs:
        variants = [r] + ([r['instruction_input']] if 'instruction_input' in r else [])
        for v in variants:
            ids = tok.encode(v['prompt'], add_special_tokens=False)
            require(ids == v['input_ids'] and digest(ids) == v['prompt_sha256'], 'Token identity mismatch')
            require(len(ids) == v['prompt_tokens'] <= c['model']['max_prompt_tokens'], 'Prompt cost mismatch')
    for q in seal_value['construction_roots']:
        rr = {r['kind']: r for r in construction if r['family_id'] == q}
        require(set(rr) == {'P','S','W','U'}, 'Incomplete construction quartet')
        for k in ['P','S','W']:
            require(rr[k]['prompt'][:-len(rr[k]['completion'])] == rr['P']['prompt'][:-len(rr['P']['completion'])], 'Prefix differs before action')
        require(rr['P']['final_answer_correct'] and not rr['W']['final_answer_correct'], 'Wrong promoted to positive')
        require(len({r['capture_token_text'] for r in rr.values()}) == 1, 'Capture delimiter mismatch')
    parent = {r['item_id']: r for r in rows(Path(c['parent_root']) / 'data/inputs.jsonl')}
    for r in inputs:
        base = parent[r['source_item_id']]
        require(r['gold_aliases'] == base['gold_aliases'], 'Reference drift')
        if r['condition'].endswith('ordinary'):
            require(r['input_ids'] == base['input_ids'], 'Ordinary input drift')
    limit = sum(max(r['prompt_tokens'],r['instruction_input']['prompt_tokens']) * 8 + 8 * 1023 for r in inputs if r['role']=='screen' or r['qualification'])
    limit += sum(r['prompt_tokens'] for r in construction) + 4 * 7168
    require(limit <= c['budget']['total_input_token_processing_ceiling'], 'Planned input cost above ceiling')
    result = {'passed': True, 'construction_roots': 32, 'screen_roots': 64, 'generation_requests': 2176,
              'supplied_continuations': 128, 'input_processing_upper': limit, 'config_sha256': sha(config_path)}
    write(root / 'qualification/input.json', result)
    return result
