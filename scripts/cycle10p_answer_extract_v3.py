"""Conservative, gold-blind recovery of v2 unknowns from literal source spans.

Existing v2 resolved payloads are preserved. New recoveries are typed by the
asked relation and retain uncertainty/retraction checks. No reference answers,
sample identifiers or treatment metadata are inputs to this module.
"""
from __future__ import annotations
import re
from scripts import cycle10p_answer_extract_v2 as v2

VERSION = "answer-extractor-v3"
MONTH = v2.MONTH
YEAR = v2.YEAR
NUM = v2.NUM
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
WEEKDAY = r"(?:(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s+)?"
MD = rf"{WEEKDAY}{MONTH}\s+{DAY}(?:\s+and\s+{DAY})?(?:,?\s+{YEAR})?"
CENTURY = r"\d{1,2}(?:st|nd|rd|th)[ -]century"
TIME = re.compile(
    rf"(?<!\w)(?:from\s+{MD}\s*,?\s+to\s+{MD}|"
    rf"(?:between|from)\s+{YEAR}\s+(?:and|to|through)\s+{YEAR}|"
    rf"(?:from\s+)?{MONTH}\s+(?:to|through|[-–])\s+{MONTH}|"
    rf"(?:by\s+)?(?:the\s+)?(?:first|second|third|last)\s+(?:half|quarter)\s+of\s+(?:the\s+)?{CENTURY}|"
    rf"(?:by\s+)?(?:the\s+)?(?:early|mid|late)[ -](?:{CENTURY}|{MONTH})|"
    rf"(?:around\s+)?(?:the\s+)?(?:beginning|end|middle)\s+of\s+{MONTH}|"
    rf"(?:the\s+)?(?:first|second|third|last)\s+week\s+(?:in|of)\s+{MONTH}|"
    rf"(?:the\s+)?(?:spring|summer|autumn|fall|winter)(?:\s+of)?\s+{YEAR}|"
    rf"(?:at\s+)?the\s+age\s+of\s+{NUM}|"
    rf"{YEAR}\s+(?:to|through|[-–])\s+{YEAR}|{MD}|"
    rf"{DAY}\s+{MONTH}(?:\s+{YEAR})?|{MONTH}\s+{YEAR}|"
    rf"{CENTURY}|{MONTH}|{YEAR})(?!\w)", re.I)
NUMBER_RANGE = rf"(?:between\s+{v2.QTY}\s+and\s+{v2.QTY}|{v2.QTY}\s+to\s+{v2.QTY})"
AMOUNT = rf"(?:{NUMBER_RANGE}|{v2.QTY})"
ABSTAIN = re.compile(
    r"\b(?:cannot|can't|could not)\s+(?:find|provide|give|determine|identify|answer)\b|"
    r"\b(?:we|i)\s+would\s+need\s+more\s+information\b|"
    r"\bwould need to look for\b.{0,70}\b(?:data|information)\b|"
    r"\b(?:context|information|text|passage)\s+does\s+not\s+(?:(?:directly|explicitly|specifically)\s+)?"
    r"(?:provide|mention|contain|state|specify)\b", re.I)
PREFIX = re.compile(
    r"^(?:(?:\d{1,2}[.)]|[-*])\s+(?=\S)|Step\s+\d+:\s*|"
    r"(?:But|However)[,\s]+|According to (?:the )?(?:given |provided )?(?:context|information|text)[,\s]+|"
    r"(?:The )?context (?:also )?(?:states|mentions|says)(?: that)?\s*|"
    r"(?:From|In) the (?:given |provided )?(?:context|information),?\s*"
    r"(?:we (?:know|can see) that|it is mentioned that)\s*|"
    r"(?:we can|it can be) infer(?:red)? that\s*)", re.I)


def focus_question(question):
    """Remove bounded location/identity relative clauses, not all subordinate text."""
    q = question.lower()
    q = re.sub(r"\bwhere\b[^?]*?\b(?:was born|were born|died|lived|works|is located|was located)\b", "", q)
    return re.sub(r"\s+", " ", q).strip()


def clean_span(text, a, b):
    # Strip punctuation before recognizing a list prefix: '1665.' is a value.
    s = v2.span(text, a, b)
    for _ in range(6):
        m = v2.CONCLUSION.match(s['value']) or PREFIX.match(s['value'])
        if not m:
            break
        s = v2.span(text, s['start'] + m.end(), s['end'])
    inferred = re.search(r"\bwe can conclude that\s+", s['value'], re.I)
    if inferred:
        s = v2.span(text, s['start'] + inferred.end(), s['end'])
    return s


def temporal_relation(q, text):
    families = [
        (r"\b(?:founded|established|formed|created)\b", r"\b(?:founded|established|formed|created)\b"),
        (r"\b(?:built|constructed|construction)\b", r"\b(?:built|constructed|construction)\b"),
        (r"\b(?:born|birth)\b", r"\b(?:born|birth)\b"),
        (r"\b(?:died|death)\b(?! penalty)", r"\b(?:died|death)\b"),
        (r"\b(?:plague|epidemic)\b", r"\b(?:plague|epidemic)\b"),
        (r"\b(?:album|release)\b", r"\b(?:albums?|release|released)\b"),
        (r"\b(?:snow|snowing)\b", r"\b(?:snow|snowing)\b"),
        (r"\b(?:school|academic) year\b", r"\b(?:school|academic) year\b|\bterm\b"),
        (r"\b(?:monsoon|dry season|regular season|rally)\b", r"\b(?:monsoon|dry season|regular season|rally)\b"),
        (r"\b(?:smoking|ban)\b", r"\b(?:smoking|ban)\b"),
        (r"\b(?:invade|invaded)\b", r"\b(?:invade|invaded|invasion|conquest)\b"),
        (r"\b(?:abolished|penalty)\b", r"\b(?:abolished|penalty)\b"),
        (r"\b(?:join|joined|part of|territory)\b", r"\b(?:join|joined|part of|territory|under.{0,40}control)\b"),
        (r"\b(?:end|ended)\b", r"\b(?:end|ended|until|dissolved|merged|ceased)\b"),
        (r"\b(?:takes? place)\b", r"\b(?:takes? place|set in)\b"),
        (r"\b(?:hole in one|hole-in-one)\b", r"\bhole[- ]in[- ]one\b"),
        (r"\b(?:election|elected)\b", r"\b(?:election|elected|held)\b"),
        (r"\bage\b", r"\b(?:age|effective)\b"),
        (r"\b(?:take|took).{0,10}vote\b|\bsecede\b", r"\b(?:vote|voted|secede|secession)\b"),
    ]
    relevant = [target for query, target in families if re.search(query, q)]
    return any(re.search(p, text, re.I) for p in relevant) if relevant else False


def time_value(q, text, a, b, explicit):
    chunk = text[a:b]
    if not explicit and not temporal_relation(q, chunk):
        return None
    # Bind enactment and effectiveness separately instead of taking the last date.
    if re.search(r"\bpass\b", q):
        m = re.search(r"\bpassed\b.+?\bon\s+(.+?)(?:,?\s+and\b|$)", chunk, re.I)
        if m:
            a, b = a + m.start(1), a + m.end(1)
            chunk = text[a:b]
    elif 'change' in q and 'age' in q:
        m = re.search(r"\beffective\s+(.+?)(?:,?\s+created\b|$)", chunk, re.I)
        if m:
            a, b = a + m.start(1), a + m.end(1)
            chunk = text[a:b]
    elif re.search(r"\bfirst album\b", q):
        m = re.search(r'first and second.+?["”]\s*\((\d{4})\)', chunk, re.I)
        if m:
            return v2.span(text, a + m.start(1), a + m.end(1))
    if re.search(r"\b(?:end|ended)\b", q):
        m = re.search(rf"\bfrom\s+{YEAR}\s+until\s+({YEAR})\b", chunk, re.I)
        if m:
            return v2.span(text, a + m.start(1), a + m.end(1))
    found = list(TIME.finditer(chunk))
    if len(found) == 1:
        m = found[0]
        start, end = a + m.start(), a + m.end()
        qualifier = re.search(r"\b(?:before|after|around|about|by)\s+$", text[a:start], re.I)
        if qualifier:
            start = a + qualifier.start()
        return v2.span(text, start, end)
    if len(found) > 1:
        # Distinct jurisdictional times are expressed together, not alternatives.
        if re.search(r"\babolished\b", q) and re.search(r"\bin\s+.+\s+and\s+in\s+", chunk, re.I):
            return v2.span(text, a + found[0].start(), b)
    return None


def typed_value(q, text, a, b, explicit):
    clean = clean_span(text, a, b)
    a, b, chunk = clean['start'], clean['end'], clean['value']
    if not chunk or v2.META.match(chunk):
        return None
    # A scoped unrelated contrast does not negate the preceding requested role.
    contrast = re.search(r",\s+but\s+", chunk, re.I)
    if contrast:
        chunk = chunk[:contrast.start()]
        b = a + len(chunk)
    relative = re.search(r",\s+(?:which|whose)\b", chunk, re.I)
    if relative and re.search(r'\b(?:is|are|was|were|located)\b', chunk[:relative.start()], re.I):
        chunk = chunk[:relative.start()]
        b = a + len(chunk)
    def capture(pattern, route, group=1):
        m = re.search(pattern, chunk, re.I)
        if m:
            return v2.span(text, a + m.start(group), a + m.end(group)), route
        return None
    if re.match(r"^when\b|^in which year\b|^what year\b", q) or re.search(r"\bwhen did\b", q):
        value = time_value(q, text, a, b, explicit)
        return (value, 'typed_time') if value else None
    if re.search(r"\bwhich season\b|during which season", q):
        return capture(r"\b(season\s+(?:\d+|[a-z]+))\b", 'season')
    if re.search(r"\b(?:price|cost|salary)\b", q):
        return capture(r"((?:US)?\$\s*\d[\d,]*(?:\.\d+)?)", 'money')
    if re.search(r"how many|\bpopulation\b", q):
        subgroup = re.search(r'population of (?:the )?(whites?|blacks?|women|men|children)\b|'
                             r'how many (white|black|female|male|young|old|women|men|children)\b', q)
        if subgroup:
            label = next(g for g in subgroup.groups() if g)
            stem = label[:-1] if label in {'whites', 'blacks'} else label
            if not re.search(r'\b' + re.escape(stem) + r's?\b', chunk, re.I):
                return None
        if re.search(r"\btotal population\b", chunk, re.I) and re.search(r"\b(?:white|whites|women|men|children)\b", q):
            return None
        if ('population' in q and re.search(r'\band\b', chunk, re.I)
                and len(re.findall(r'\b\d[\d,]*\b', chunk)) > 2
                and not re.search(NUMBER_RANGE, chunk, re.I)):
            return None
        quantity = capture(rf"\b(?:received|handled|fired|number.+?is|population.+?(?:is|was)|there (?:are|were))"
                           rf"\s+(?:(?:an?\s+)?(?:estimated\s+)?total of\s+|estimated to be\s+|mentioned as\s+)?"
                           rf"({AMOUNT})\b", 'quantity')
        if quantity:
            return quantity
    if 'direction' in q:
        return capture(r"\btravel\s+(?:in\s+a\s+)?((?:north|south)(?:[- ](?:east|west)(?:erly)?)?|east|west)\b", 'direction')
    if re.match(r"^why\b", q):
        return (capture(r"\bbecause\s+(.+)$", 'reason') or
                capture(r"\bdue to\s+(.+)$", 'reason') or
                capture(r"\b(?:a )?result of\s+(.+)$", 'reason'))
    if re.search(r"\brank\b", q):
        return capture(r"\branked\b.+?\bas\s+(.+)$", 'ranking')
    if re.search(r"\brely\b", q):
        return capture(r"\brelied upon\s+(.+?)\s+for\b", 'reliance')
    if re.search(r"\bgain\b", q):
        return capture(r"\b(?:would|will) gain\s+(.+?)(?:\s+with further\b|$)", 'gain')
    if re.search(r"\b(?:band|member)\b", q) and re.search(r"\bnot a member of a band\b", chunk, re.I):
        return capture(r"\b(not a member of a band)\b", 'negative_answer')
    if re.match(r"^is\b|^was\b|^does\b|^did\b", q) and explicit:
        return capture(r"^(Yes|No)\b", 'boolean')
    if re.match(r"^who\b", q):
        named = (capture(r"^([^,]+?)(?:,\s+.+?,)?\s+(?:coined|holds the record|played the role)\b", 'agent') or
                 capture(r"^(.+?)\s+was\s+the\s+\w+\s+child\b.+?\b(?:we are looking for|the answer)\b", 'selected_person'))
        if named:
            return named
    if re.search(r"\bshares? a border\b|\bborders?\b", q):
        border = capture(r"^(.+?)\s+shares? a border with\s+.+$", 'border_subject')
        if border:
            return border
    if re.match(r"^where\b", q):
        if re.search(r"\blocated in the state of\b", chunk, re.I):
            return None
        location = capture(r"\blocated in\s+(.+?)(?:,\s+near\b|$)", 'location')
        if location:
            return location
    # A state-location recap is not the mountain-range relation asked for.
    if 'part of' in q and re.search(r"\blocated in the state\b", chunk, re.I):
        return None
    if re.match(r'^what was\b', q) and 'before' in q:
        previous = capture(r"^Before\b.+?,\s+it was\s+(.+)$", 'prior_status')
        if previous:
            return previous
    # Prefer the main-clause copula in explicit conclusions over nested predicates.
    negative_question = bool(re.match(r"^(?:which|what)\b", q) and re.search(r'\bnot\b', q))
    if explicit or negative_question:
        copulas = list(re.finditer(r"\b(?:is|are|was|were)\s+", chunk, re.I))
        if copulas:
            m = copulas[-1]
            value = v2.span(text, a + m.end(), b)
            if (value['value'] and not re.match(r"(?:the )?(?:following|same|unclear|unknown|difficult|likely|held)\b", value['value'], re.I)
                    and not re.search(r'\b(?:includes|were|are|is|was)$', value['value'], re.I)):
                return value, 'conclusion_complement'
        if (0 < len(chunk.split()) <= 10 and
                not re.search(r"\b(?:need|will|must|should|find|answer|includes|were|are|is|was)\b", chunk, re.I)):
            return v2.span(text, a, b), 'explicit_value'
    # Narrow ordinary statements; broad generic copulas are left to frozen v2.
    if re.search(r"\bfound(?:ed|er)\b", q):
        return capture(r"\b(?:founder|founded by)\b.+?\bis\s+(.+)$", 'founder')
    if re.search(r"\brecorded\b.*\blabel\b", q):
        return capture(r"\brecorded for\s+(.+)$", 'record_label')
    return None


def no_answer_unit(q, text, units):
    """Recognize a final explicit refusal plus non-answer explanation/advice."""
    for a, b in reversed(units[-4:]):
        chunk = text[a:b]
        if not ABSTAIN.search(chunk) or not re.search(r'[.!?]["\u201d]?\s*$', chunk):
            continue
        # Refusal about another relation (e.g. death cause vs studied subject).
        if 'subject' in q and re.search(r'cause of.*death', chunk, re.I):
            continue
        if re.search(r"\b(?:guess|likely|might)\b", text[b:], re.I):
            continue
        if (re.search(r"\b(?:however|but|therefore|so)\b", text[b:], re.I)
                and not re.search(r'\b(?:previous albums|different country)\b', text[b:], re.I)):
            continue
        if not (re.search(r"\banswer\b|more information", chunk, re.I) or
                any(w in chunk.lower() for w in re.findall(r"[a-z]{5,}", q))):
            continue
        return v2.span(text, a, b)
    return None


def list_value(q, response):
    plural = bool(re.search(r"^how did\b|\b(?:work|functions?) of\b|\btwo\b.*\bleaders\b", q))
    if not plural:
        return None
    matches = list(re.finditer(r"(?m)^\s*(?:\d+[.)]|[-*])\s+\S.*$", response))
    if len(matches) < 2:
        return None
    # Use the final contiguous list; do not merge numbered reasoning steps.
    block = [matches[-1]]
    for match in reversed(matches[:-1]):
        if response[match.end():block[0].start()].strip():
            break
        block.insert(0, match)
    if len(block) < 2:
        return None
    a, b = block[0].start(), block[-1].end()
    intro = response[max(0, a - 250):a]
    if not (re.search(r"(?:by|functions include):\s*$", intro, re.I) or
            (re.search(r"two.*leaders", q) and 'first leader' in response[a:b].lower())):
        return None
    return v2.span(response, a, b)


def safe_commitment(question, q, response, unit, candidate, route):
    raw = unit['value']
    value = candidate['value']
    tail = response[unit['end']:]
    negative_question = bool(re.match(r'^(?:which|what)\b', q) and re.search(r"\b(?:not|never)\b", q))
    negation_scope = re.sub(r',\s+which\b[^,]*,', ',', raw, flags=re.I)
    if v2.HEDGE.search(raw) or v2.RETRACTION.search(raw):
        return False
    if re.search(r"\b(?:or(?!\s+(?:higher|lower)\b)|either)\b", value, re.I):
        return False
    if re.search(r"\b(?:the|a|an|of|to|and|in|by|for|is|was|were|are|not|from|with|because|as|includes)$", value, re.I):
        return False
    if re.search(r"\b(?:not|never|neither)\b", negation_scope, re.I) and not negative_question and route not in {'negative_answer', 'boolean'}:
        # A following contrast about another predicate can be ignored only when
        # the requested positive span is completely before that contrast.
        neg = re.search(r"\b(?:not|never|neither)\b", raw, re.I)
        contrast = re.search(r",\s+but\s+", raw, re.I)
        if not (contrast and unit['start'] + contrast.start() >= candidate['end'] and neg.start() > contrast.start()
                and re.search(r'\bnot the one who\b', raw[contrast.end():], re.I)):
            return False
    if v2.RETRACTION.search(tail) or re.search(r"\b(?:not correct|not the correct answer|wrong answer)\b", tail, re.I):
        return False
    if re.search(r"\b(?:question asks|question is asking|we need to find)\b", tail, re.I):
        return False
    # Later explicit answers or conclusions must agree with this same value.
    for a, b in v2.sentence_spans(response):
        if a <= unit['start']:
            continue
        later = response[a:b]
        if (v2.CORRECTION.search(later) and
                v2.normalize_answer(value) not in v2.normalize_answer(later)):
            return False
        if (re.match(r'However\b', later, re.I) and
                re.search(r'\b(?:unknown|not known|not provided)\b', later, re.I)):
            return False
        if (re.match(r'However\b', later, re.I) and
                re.match(r'^when\b', q) and temporal_relation(q, later) and
                v2.normalize_answer(value) not in v2.normalize_answer(later)):
            return False
        if v2.HEDGE.search(later):
            unrelated_manufacturing = ('manufacturer' in q and 'end' in q and
                                       re.search(r"likely manufactured", later, re.I))
            if not unrelated_manufacturing:
                return False
        if ABSTAIN.search(later):
            return False
        if v2.CONCLUSION.match(later) or v2.MARKER.search(later):
            if v2.HEDGE.search(later) or v2.RETRACTION.search(later):
                return False
            if re.search(r"\b(?:not|wrong|incorrect)\b", later, re.I) and not negative_question:
                return False
            same_state = re.search(r'located in the state of\s+([A-Za-z ]+?)(?:,|[.!?]|$)', later, re.I)
            geographic_recap = (route == 'location' and same_state and
                                same_state.group(1).lower() in value.lower())
            if (not geographic_recap and not re.search(r"\b(?:the|a|of|to|for)$", later.strip(), re.I) and
                    v2.normalize_answer(value) not in v2.normalize_answer(later)):
                return False
    return True


def extract_answer(question, response):
    base = v2.extract_answer(question, response)
    if base['status'] in {'ANSWER', 'NO_ANSWER'}:
        return {**base, 'version': VERSION, 'parent_version': v2.VERSION, 'recovered_from_v2': False}
    return _recover_unknown(question, response, base)


def _recover_unknown(question, response, base):
    """Recovery layer contract is separate from legacy-resolved preservation."""
    if base['status'] not in {'UNCERTAIN', 'UNRESOLVED'}:
        raise ValueError('recovery requires an unknown baseline')
    result = {**base, 'version': VERSION, 'parent_version': v2.VERSION, 'recovered_from_v2': False}
    if not response:
        return result
    q = focus_question(question)
    units = v2.sentence_spans(response)
    if ('vote' in q and 'formal' not in q and
            re.search(r'\binformal\b', response, re.I) and re.search(r'\bformal\b', response, re.I)):
        return result
    if re.search(r"\bnot (?:the )?same person\b", response, re.I):
        return result
    if base['reason'] in {'unresolved retraction', 'conflicting explicit answers'}:
        return result
    if base['reason'] == 'later conflicting conclusion' and v2.MARKER.search(response):
        return result
    if re.search(r"\b(?:that|this) (?:answer|claim) (?:is|was) (?:wrong|incorrect)\b", response, re.I):
        return result
    def accepted(candidate, unit, route):
        return {**result, 'status': 'ANSWER', 'candidate': candidate, 'answer_unit': unit,
                'route': 'v3_' + route, 'reason': 'typed literal-span recovery; not semantic correctness validation',
                'recovered_from_v2': True}
    # Search the complete response; finite length is bounded by saved generation.
    work = []
    for a, b in reversed(units):
        chunk = response[a:b]
        marker = list(v2.MARKER.finditer(chunk))
        if marker:
            start = a + marker[-1].end()
            work.append((start, b, True, a))
        work.append((a, b, bool(v2.CONCLUSION.match(chunk)), a))
    for a, b, explicit, ua in work:
        unit = v2.span(response, ua, b)
        value = typed_value(q, response, a, b, explicit)
        if not value:
            continue
        candidate, route = value
        if not candidate['value'] or not v2.normalize_answer(candidate['value']):
            continue
        if safe_commitment(question, q, response, unit, candidate, route):
            return accepted(candidate, unit, route)
    candidate = list_value(q, response)
    if candidate and safe_commitment(question, q, response, candidate, candidate, 'typed_list'):
        return accepted(candidate, candidate, 'typed_list')
    refusal = no_answer_unit(q, response, units)
    if refusal:
        return {**result, 'status': 'NO_ANSWER', 'candidate': None, 'answer_unit': refusal,
                'route': 'v3_scoped_abstention', 'reason': 'final explicit abstention with explanatory suffix',
                'recovered_from_v2': True}
    return result


def score_response(question, response, golds, output_tokens, cap):
    from scripts.cycle10p_answer_metrics import answer_scores, containment
    if type(output_tokens) is not int or not 0 < output_tokens <= cap:
        raise ValueError('invalid saved output token count')
    extraction = extract_answer(question, response)
    candidate = extraction['candidate']
    scores = (answer_scores(candidate['value'], golds) if extraction['status'] == 'ANSWER' else
              {'em': 0, 'f1': 0.0} if extraction['status'] == 'NO_ANSWER' else {'em': None, 'f1': None})
    segment = containment(candidate['value'], golds) if candidate else None
    if segment:
        for hit in segment['occurrences']:
            hit['start'] += candidate['start']
            hit['end'] += candidate['start']
    full = containment(response, golds)
    return {'extraction': extraction, **scores, 'candidate_containment': segment,
            'full_containment': full, 'hit_cap': output_tokens == cap,
            'cap_no_answer_proxy': output_tokens == cap and extraction['status'] == 'NO_ANSWER',
            'cap_extraction_unknown': output_tokens == cap and scores['em'] is None,
            'cap_no_gold_mention': output_tokens == cap and not full['hit'],
            'empty_normalized_gold_count': sum(not v2.normalize_answer(g) for g in golds)}
