"""Source-span answer extraction v2. Inputs are question and response ONLY.

Rules locate expressed answers; they do not establish correctness or support.
The frozen v1 module and results remain unchanged. Uncovered constructions stay
uncertain, and the complete answer-bearing unit is retained beside the value.
"""
from __future__ import annotations
import re
from scripts.cycle10p_answer_metrics import normalize_answer

VERSION = "answer-extractor-v2"
MARKER = re.compile(
    r"\b(?:the\s+)?(?:final\s+|correct\s+)?answer"
    r"(?:\s+to\s+(?:(?:the|your|this)\s+)?question)?\s*(?:is\b\s*:?\s*|[:=]\s*)", re.I)
CONCLUSION = re.compile(r"^(?:therefore|thus|hence|so|in conclusion|in summary|"
                        r"this means that)\b[,\s:]*", re.I)
META = re.compile(r"^(?:(?:now|however|next|first)[,\s]+)?(?:to (?:find|answer|determine)|"
                  r"(?:we|i) (?:need|must|should|will)|let(?:'s| us)|"
                  r"(?:the )?question (?:asks|is asking))\b", re.I)
REFUSAL = re.compile(
    r"\b(?:i (?:do not|don't) know|(?:cannot|can't|could not) (?:determine|answer|identify|provide)|"
    r"(?:not enough|insufficient) (?:information|evidence)|"
    r"(?:context|information|passage|text|it) (?:does not|doesn't) "
    r"(?:provide|mention|specify|give)|(?:name|answer|date|founder) is not (?:mentioned|provided)|"
    r"there is no (?:specific )?information)\b", re.I)
HEDGE = re.compile(r"\b(?:maybe|perhaps|probably|possibly|might|may be|could be|not sure|"
                   r"uncertain|i (?:think|guess|believe)|likely)\b", re.I)
RETRACTION = re.compile(r"\b(?:i retract|that (?:answer|claim) (?:is|was) (?:wrong|incorrect)|"
                        r"(?:that|this|it) (?:is|was) (?:wrong|incorrect)|"
                        r"my (?:answer|conclusion) (?:is|was) (?:wrong|incorrect))\b", re.I)
CORRECTION = re.compile(r"\b(?:correction|actually|instead|on second thought|i was wrong)\b", re.I)
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
YEAR = r"(?:1[0-9]{3}|20[0-9]{2})"
DATE = re.compile(
    rf"(?<!\w)(?:{YEAR}\s+(?:to|through|[-–])\s+{YEAR}|"
    rf"\d{{1,2}}\s+{MONTH}(?:\s+{YEAR})?|{MONTH}\s+\d{{1,2}},?\s+{YEAR}|"
    rf"{MONTH}\s+{YEAR}|{MONTH}\s+\d{{1,2}}|{YEAR})(?!\w)", re.I)
NUM = r"(?:\d[\d,]*(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
QTY = rf"(?:(?:over|under|about|approximately|at least|at most|more than|less than)\s+)?{NUM}(?:\s+(?:million|billion|thousand))?"
PREFIX = re.compile(
    r"^(?:(?:\d+[.)]|[-*])\s*|Step\s+\d+:\s*|"
    r"(?:But|However)[,\s]+|"
    r"According to (?:the )?(?:given |provided )?(?:context|information|text)[,\s]+|"
    r"(?:In|From) the (?:given )?(?:context|information),?\s*(?:we (?:know|can see) that|"
    r"it is mentioned that)?\s*|"
    r"(?:the )?context (?:also )?(?:states|mentions|says)(?: that)?\s*|"
    r"(?:we can|it can be) infer(?:red)? that\s*)", re.I)


def span(text, start, end):
    trim = " \t\r\n*\x60_\"'“”‘’.,;:!?"
    while start < end and text[start] in trim:
        start += 1
    while end > start and text[end - 1] in trim:
        end -= 1
    return {"value": text[start:end], "start": start, "end": end}


def sentence_spans(text):
    """Offsets with decimal, initial, acronym and common title protection."""
    boundaries = []
    for m in re.finditer(r"[.!?\n]", text):
        pos, char = m.start(), m.group()
        if char == "\n":
            boundaries.append(pos + 1)
            continue
        following = text[pos + 1:]
        next_word = re.search(r"\w+", following)
        if char == ".":
            if pos and pos + 1 < len(text) and text[pos - 1].isdigit() and text[pos + 1].isdigit():
                continue
            if following and not re.match(r"""[\s"'”’)]""", following):
                continue
            token = re.search(r"([A-Za-z.]+)$", text[:pos])
            token = token.group(1) if token else ""
            if next_word:
                if re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", token):
                    continue
                if token.lower() in {"mr", "mrs", "ms", "dr", "prof", "st", "hon", "rev", "gen", "jr", "sr"}:
                    continue
                if (re.fullmatch(r"[A-Z]", token) and next_word.group()[0].isupper()
                        and next_word.group() not in {"The", "He", "She", "It", "This", "That",
                                                     "Therefore", "So", "However", "But"}):
                    continue
        end = pos + 1
        while end < len(text) and text[end] in "\"'”’)":
            end += 1
        if end == len(text) or text[end].isspace():
            boundaries.append(end)
    out, start = [], 0
    for end in sorted(set(boundaries + [len(text)])):
        while start < end and text[start].isspace():
            start += 1
        if start < end:
            out.append((start, end))
        start = end
    return out


def _prefix(text, start, end):
    for _ in range(5):
        chunk = text[start:end]
        match = CONCLUSION.match(chunk) or PREFIX.match(chunk)
        if not match:
            break
        start += match.end()
    inference = re.match(r"^(?:Since|Given|Because)\b.*?,\s*(?:we can infer that|"
                         r"it can be inferred that)\s+", text[start:end], re.I)
    if inference:
        start += inference.end()
    return start


def _clean_value(text, start, end, long=False):
    """Trim explanation, not factual content; retain a contiguous source span."""
    value = span(text, start, end)
    start, end = value["start"], value["end"]
    if long:
        return value
    chunk = text[start:end]
    cut = re.search(r"\s*\(|,\s+(?:who|which|when|where|having|as|after|before|"
                    r"a|an|the|specifically|along)\b|,\s+but\b|"
                    r"\s+(?:in association with|along with)\b|"
                    rf"\s+(?:in|on)\s+(?:{YEAR}|{MONTH}\s+\d)|"
                    r"\s+for (?:his|her|their) (?:debut |first )?(?:album|film|book)\b", chunk, re.I)
    if cut:
        end = start + cut.start()
    value = span(text, start, end)
    # Keep coordinated locations; unselected alternatives are checked elsewhere.
    return value


def _date_event_compatible(question, clause):
    families = [
        (r"\b(?:born|birth)\b", r"\b(?:born|birth)\b"),
        (r"\bdied\b|\bdate of death\b", r"\b(?:died|death)\b"),
        (r"\b(?:released|release)\b", r"\b(?:released|release)\b"),
        (r"\b(?:join|joined|become part)\b", r"\b(?:join|joined|admitted|part|became)\b"),
        (r"\b(?:established|created|formed)\b", r"\b(?:established|created|formed|founded)\b"),
        (r"\b(?:arrive|arrived)\b", r"\b(?:arrive|arrived|arrival|held)\b"),
        (r"\b(?:stop|stopped)\b", r"\b(?:stop|stopped|finished|ended)\b"),
        (r"\b(?:first compete|competed)\b", r"\b(?:compete|competed)\b"),
        (r"\bhit\b", r"\bhit\b"),
    ]
    relevant = []
    for query, response in families:
        if re.search(query, question, re.I):
            relevant.append(bool(re.search(response, clause, re.I)))
    return any(relevant) if relevant else True


def _value(question, text, start, end, explicit=False):
    """Locate an argument of an answer-bearing relation, never a gold match."""
    start = _prefix(text, start, end)
    clean = span(text, start, end)
    start, end = clean["start"], clean["end"]
    s, q = text[start:end], question.lower()
    if not s or META.match(s):
        return None
    # Trim explanatory subordinate clauses, retaining the full unit separately.
    stop = re.search(r",\s+(?:but|although|when|who|as|after|since)\b", s, re.I)
    main_end = start + stop.start() if stop else end
    main = text[start:main_end]
    temporal = bool(re.search(r"^when\b|what (?:year|time)|date of", q))
    who = bool(re.search(r"(?:^|[.?]\s*)who\b", q)) or bool(re.match(
        r"what is the name of the (?:speaker|president|mayor|minister)", q))
    long_answer = bool(re.search(r"^why\b|(?:economic )?effect of|work of|function of", q))
    def found(a, b, route, long=False):
        candidate = _clean_value(text, a, b, long or route == "quoted_title")
        return (candidate, route) if candidate["value"] else None
    def capture(pattern, route, group=1, segment=main, flags=re.I):
        matches = list(re.finditer(pattern, segment, flags))
        if matches:
            match = matches[-1]
            return found(start + match.start(group), start + match.end(group), route)
        return None
    if temporal:
        dates = list(DATE.finditer(main))
        if dates and (explicit or _date_event_compatible(q, main)):
            # Repeated dates with different events are not resolved by last-year guessing.
            if len(dates) > 1:
                return None
            date = dates[0]
            a, b = date.start(), date.end()
            range_match = re.fullmatch(rf"({YEAR})\s+(?:to|through|[-–])\s+({YEAR})", date.group())
            if range_match and (re.search(r"\b(?:join|joined)\b", q) or
                                re.search(r"^when did .*\b(?:start|begin|first)\b", q)):
                b = a + range_match.end(1)
            elif range_match and re.search(r"\b(?:end|ended|stop|stopped)\b", q):
                a += range_match.start(2)
            qualifier = re.search(r"\b(before|after|around|about)\s+$", main[:a], re.I)
            if qualifier:
                a = qualifier.start()
            return found(start + a, start + b, "event_date", long=True)
        relative = capture(r"\b(?:be|is|was)\s+((?:after|before|during)\s+.+)$", "relative_time")
        if relative:
            return relative
        if not explicit:
            return None
    if re.search(r"\brank\b", q):
        rank = capture(r"(\d+(?:st|nd|rd|th))[- ](?:most[- ])?populous\b", "population_rank")
        if not rank:
            rank = capture(r"\b(?:is|was|ranked)\s+(?:the\s+)?(\d+(?:st|nd|rd|th))\b", "ordinal_rank")
        if rank:
            return rank
    if re.search(r"how old|what age", q):
        age = (capture(rf"\bat the age of\s+({NUM})\b", "age") or
               capture(rf"({QTY}\s+years?\s+old)\b", "age"))
        if age:
            return age
    if "how long" in q:
        duration = capture(rf"\bfor\s+({QTY}\s+(?:years?|months?|days?|hours?|minutes?))\b", "duration")
        if duration:
            return duration
    numeric = bool(re.search(r"how many|population|salary|percentage|percent|area code|how much", q))
    if numeric:
        quantity = (capture(r"(\$\s*\d[\d,]*(?:\.\d+)?(?:\s+(?:million|billion))?)", "money")
                    if "salary" in q else None)
        if quantity:
            return quantity
        percentage = capture(rf"({QTY}\s*%)", "percentage")
        if percentage:
            return percentage
        quantity = capture(rf"\b(?:there (?:are|were)|is|was|are|were|won|has|contains|composed of)"
                           rf"\s+({QTY})(?![\w])", "quantity")
        if quantity:
            return quantity
    if "direction" in q:
        direction = capture(r"\btravel\s+((?:north|south)(?:[- ](?:east|west))?|east|west)\b", "direction")
        if direction:
            return direction
    if (explicit and 0 < len(main.split()) <= 12
            and not re.search(r"\b(?:is|was|are|were|has|have|had|need|must|will|"
                              r"founded|released|located|born|became|find)\b", main, re.I)):
        return found(start, main_end, "bare_answer")
    if who:
        agent = capture(r"\b(?:by)\s+(.+)$", "passive_agent")
        if agent and re.search(r"\b(?:made|founded|acquired|performed|published|written|built|operated)\b", main, re.I):
            return agent
        subject = capture(r"^(.+?)\s+(?:founded|owns|operates|serves as|make up|makes up)\b",
                          "active_subject")
        if subject:
            if not re.match(r"(?:he|she|it|they|this|that|we|i)\b", subject[0]["value"], re.I):
                return subject
        role = re.search(r"^(.+?)\s+(?:is|was)\s+(?:the\s+)?(?:current\s+)?"
                         r"(?:general treasurer|chief minister|mayor|president|speaker)\b", main, re.I)
        if (role and re.match(r"[A-Z]", role.group(1)) and
                not re.match(r"(?:the|a|an|he|she|it|they|this|that)\b", role.group(1), re.I)):
            return found(start + role.start(1), start + role.end(1), "role_subject")
        title = capture(r"\b(?:President|Mayor|Minister|Speaker)\s+"
                        r"([A-Z][\w.'’\-]*(?:\s+[A-Z][\w.'’\-]*)*)", "role_name", flags=0)
        if title:
            return title
        named = capture(r"\bnamed after\s+(.+)$", "named_after")
        if named:
            return named
    if long_answer and q.startswith("why"):
        purpose = capture(r"\bleft\b.+?\bfor\s+(.+)$", "purpose")
        if purpose:
            return purpose
        reason = capture(r"\bbecause\s+(.+)$", "reason")
        if reason:
            return reason
        return None
    if re.search(r"\b(?:episode|song|airport|work)\b", q) and not who and not temporal:
        title = capture(r'\b(?:episode|song|mentioned as|called|titled)\s+["“]([^"”]+)(?:["”]|$)', "quoted_title")
        if title:
            return title
        example = capture(r"\bsuch as\s+(.+?)(?:\s+in\s+.+)?$", "named_example")
        if example:
            return example
    if re.search(r"\bconflict\b", q) and not who:
        event = capture(r"\bduring\s+(.+)$", "event_name")
        if event:
            return event
    if "citizenship" in q:
        citizenship = capture(r"\bhold\s+(.+?)\s+citizenship\b", "citizenship_adjective")
        if citizenship:
            return citizenship
    # Relational complements precede generic copula handling.
    patterns = [
        (r"\bnamed after\s+(.+)$", "named_after"),
        (r"\baffiliated with\s+(.+)$", "affiliation"),
        (r"\b(?:is|was)\s+(?:the\s+)?capital of\s+(.+)$", "capital_of"),
        (r"\b(?:is|was)\s+part of\s+(.+)$", "part_of"),
        (r"\b(?:located|based|situated|born)\s+(?:in|at)\s+(.+)$", "location"),
        (r"\blies within\s+(.+)$", "location"),
        (r"\bstarted in\s+(.+)$", "location"),
    ]
    if not who and not temporal:
        for pattern, route in patterns:
            relation = capture(pattern, route)
            if relation:
                c, route = relation
                if route == "capital_of":
                    if re.match(r"(?:what|which)\s+(?:is\s+the\s+)?capital\b", q):
                        subject = re.match(r"(.+?)\s+(?:is|was)\s+(?:the\s+)?capital of", main, re.I)
                        if subject:
                            return found(start + subject.start(1), start + subject.end(1), "capital_subject")
                    loc = re.search(r"\s+in\s+", c["value"], re.I)
                    if loc:
                        c = span(text, c["start"], c["start"] + loc.start())
                return c, route
        if re.search(r"what was founded", q):
            obj = capture(r"\bfounded\s+(?:the\s+)?(.+?)(?:\s+label)?$", "founded_object")
            if obj:
                value, route = obj
                if value["value"].endswith(" label"):
                    return span(text, value["start"], value["end"] - len(" label")), route
                return obj
    copulas = list(re.finditer(r"\b(?:is|are|was|were)\s+", main, re.I))
    if copulas:
        governing = [m for m in copulas if re.match(r"that\s+", main[m.end():], re.I)]
        copula = governing[0] if long_answer and governing else copulas[-1]
        value_start = start + copula.end()
        if not who and re.match(r"(?:in|at)\s+", text[value_start:main_end], re.I):
            value_start += re.match(r"(?:in|at)\s+", text[value_start:main_end], re.I).end()
        if long_answer and re.match(r"that\s+", text[value_start:main_end], re.I):
            value_start += re.match(r"that\s+", text[value_start:main_end], re.I).end()
        value = found(value_start, main_end, "declarative_copula", long=long_answer)
        if value:
            if re.match(r"(?:difficult|unclear|unknown|uncertain|unavailable|insufficient|"
                        r"needed|necessary|possible|impossible|as follows|the following)\b",
                        value[0]["value"], re.I):
                return None
            return value
    # A marker may directly introduce an entity or date, never arbitrary prose.
    if explicit or len(sentence_spans(text)) == 1:
        if (0 < len(main.split()) <= 12 and not META.match(main)
                and not re.search(r"\b(?:is|was|are|were|has|have|had|need|must|will|"
                                  r"founded|released|located|born|became|find)\b", main, re.I)):
            return found(start, main_end, "bare_answer")
    return None


def extract_answer(question, response):
    if not isinstance(question, str) or not isinstance(response, str):
        raise ValueError("question and response must be strings")
    units = sentence_spans(response)
    fallback = span(response, *units[-1]) if units else None
    result = {"version": VERSION, "status": "UNCERTAIN", "route": "uncovered",
              "candidate": fallback, "answer_unit": fallback, "reason": "no supported answer relation"}
    if not units:
        return {**result, "candidate": None, "answer_unit": None, "reason": "empty response"}
    last = response[units[-1][0]:units[-1][1]].strip()
    if re.search(r"\bnot (?:the )?same person\b", response, re.I):
        return {**result, "reason": "response disclaims entity identity"}
    if RETRACTION.search(last):
        return {**result, "reason": "unresolved retraction"}
    if META.match(last):
        return {**result, "reason": "unfinished goal or question restatement at tail"}
    if (CONCLUSION.match(last) and re.search(r"\b(?:the|a|an|of|to|for|is|are|was|were)$", last, re.I)
            and len(last.split()) < 12):
        return {**result, "reason": "unfinished concluding answer unit"}
    if (len(last.split()) > 12 and not re.search(r"""[.!?]["'”’)]*$""", last)
            and not re.search(r"\b(?:is|are|was|were|has|have|will|can|must|make|makes)\b", last, re.I)):
        return {**result, "reason": "incomplete trailing statement"}
    refusal_scope = re.sub(r"^(?:however|but)[,\s]+", "", last, flags=re.I)
    if REFUSAL.search(refusal_scope) and not re.search(r"\b(?:however|but)\b", refusal_scope, re.I):
        return {**result, "status": "NO_ANSWER", "route": "explicit_refusal",
                "candidate": None, "reason": "final explicit information/answer refusal"}
    # Explicit markers can stand on a separate line; consume the next unit.
    markers = list(MARKER.finditer(response))
    work = []
    for marker in reversed(markers):
        start = marker.end()
        while start < len(response) and response[start].isspace():
            start += 1
        end = next((b for a, b in units if a <= start < b), len(response))
        work.append((start, end, True, marker.start()))
    for a, b in reversed(units[-4:]):
        if (a, b) not in [(x[0], x[1]) for x in work]:
            work.append((a, b, False, a))
    for start, end, explicit, cue_start in work:
        unit = span(response, start, end)
        if not unit["value"] or META.match(unit["value"]):
            continue
        control_start = next((a for a, b in units if a <= cue_start < b), start) if explicit else start
        control_start = _prefix(response, control_start, end)
        raw = response[control_start:end]
        # Front-loaded hedges belong to the commitment, even when outside value.
        if HEDGE.search(raw):
            return {**result, "answer_unit": unit, "reason": "hedged answer unit"}
        if re.search(r"\b(?:not|never|neither)\b", raw, re.I):
            # A contrast may finish with a positive claim about the requested role.
            positive = re.search(r"\bbut\s+", raw, re.I)
            negative = re.search(r"\b(?:not|never|neither)\b", raw, re.I)
            if positive and negative.start() < positive.start():
                start = control_start + positive.end()
                unit = span(response, start, end)
            elif positive and re.match(r"(?:the )?(?:exact|precise|specific)\b",
                                       raw[positive.end():], re.I):
                pass
            elif not re.search(r"\bnot until\b", raw, re.I):
                continue
        if REFUSAL.search(unit["value"]):
            continue
        located = _value(question, response, start, end, explicit)
        if not located:
            continue
        candidate, route = located
        value = candidate["value"]
        if (not normalize_answer(value) or
                re.search(r"\b(?:not|never|neither)\b", value, re.I) or HEDGE.search(value)):
            continue
        quoted_title = (bool(re.search(r"\b(?:song|book|novel|film|album|title|work|episode)\b",
                                       question, re.I))
                        and candidate["start"] > 0 and candidate["end"] < len(response)
                        and response[candidate["start"] - 1] in '"“'
                        and response[candidate["end"]] in '"”')
        if re.search(r"\b(?:or|either)\b", value, re.I) and not quoted_title:
            return {**result, "status": "UNRESOLVED", "candidate": candidate,
                    "answer_unit": unit, "reason": "unselected answer alternatives"}
        if (re.search(r"\bincluding\b", value, re.I) or
                re.search(r",.+,?\s+and\s+", value, re.I)):
            return {**result, "status": "UNRESOLVED", "answer_unit": unit,
                    "candidate": candidate, "reason": "list without a single selection"}
        if re.search(r"\b(?:the|a|an|of|to|and|or|in|by|for|is|was|not|from|with|because|as)$", value, re.I):
            continue
        if re.search(r"\b(?:is|are|was|were|need|must)\b", value, re.I) and route != "declarative_copula":
            continue
        tail = response[end:]
        if RETRACTION.search(tail) or HEDGE.search(tail) or REFUSAL.search(tail):
            return {**result, "candidate": candidate, "answer_unit": unit,
                    "reason": "later uncertainty or retraction"}
        if re.search(r"\b(?:not|wrong|incorrect)\b", tail, re.I):
            return {**result, "candidate": candidate, "answer_unit": unit,
                    "reason": "unparsed negative tail"}
        for a, b in units:
            if a < end:
                continue
            if CONCLUSION.match(response[a:b]) or CORRECTION.search(response[a:b]):
                other = _value(question, response, a, b)
                if other and normalize_answer(other[0]["value"]) != normalize_answer(value):
                    return {**result, "status": "UNRESOLVED", "candidate": candidate,
                            "answer_unit": unit, "reason": "later conflicting conclusion"}
        # Competing explicit answers require an explicit correction.
        if explicit and len(markers) > 1:
            previous = markers[-2]
            old_end = next((b for a, b in units if a <= previous.end() < b), len(response))
            old = _value(question, response, previous.end(), old_end, True)
            if (old and normalize_answer(old[0]["value"]) != normalize_answer(value)
                    and not CORRECTION.search(response[old_end:cue_start])):
                return {**result, "status": "UNRESOLVED", "candidate": candidate,
                        "answer_unit": unit, "reason": "conflicting explicit answers"}
        return {**result, "status": "ANSWER", "candidate": candidate, "answer_unit": unit,
                "route": ("explicit_" if explicit else "") + route,
                "reason": "question-conditioned source-span rule; unvalidated"}
    return result


def score_response(question, response, golds, output_tokens, cap):
    """Drop-in scoring adapter: only the subsequent scorer sees reference answers."""
    from scripts.cycle10p_answer_metrics import answer_scores, containment
    if type(output_tokens) is not int or not 0 < output_tokens <= cap:
        raise ValueError("invalid saved output token count")
    extraction = extract_answer(question, response)
    candidate = extraction["candidate"]
    if extraction["status"] == "ANSWER":
        scores = answer_scores(candidate["value"], golds)
    elif extraction["status"] == "NO_ANSWER":
        scores = {"em": 0, "f1": 0.0}
    else:
        scores = {"em": None, "f1": None}
    segment = containment(candidate["value"], golds) if candidate else None
    if segment:
        for hit in segment["occurrences"]:
            hit["start"] += candidate["start"]
            hit["end"] += candidate["start"]
    full = containment(response, golds)
    return {"extraction": extraction, **scores, "candidate_containment": segment,
            "full_containment": full, "hit_cap": output_tokens == cap,
            "cap_no_answer_proxy": output_tokens == cap and extraction["status"] == "NO_ANSWER",
            "cap_extraction_unknown": output_tokens == cap and scores["em"] is None,
            "cap_no_gold_mention": output_tokens == cap and not full["hit"],
            "empty_normalized_gold_count": sum(not normalize_answer(g) for g in golds)}
