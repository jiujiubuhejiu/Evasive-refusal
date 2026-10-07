"""Prospective input/reference prescreen; does not certify semantic validity."""
import ast
from fractions import Fraction
import re

from lazymode.gsm8k_tasks import reference_check
from lazymode.quantity_answer_contract_v2 import ALIASES,UNIT_RE,UNITS,QUANTITY


def arithmetic(s):
    """Bounded exact arithmetic for dataset annotations; never eval."""
    if len(s)>160:raise ValueError('long_arithmetic')
    node=ast.parse(s.replace(',','').replace('^','**'),mode='eval')
    if sum(1 for _ in ast.walk(node))>80:raise ValueError('complex_arithmetic')
    def visit(n):
        if isinstance(n,ast.Expression):return visit(n.body)
        if isinstance(n,ast.Constant) and type(n.value) in (int,float):return Fraction(str(n.value))
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
            return visit(n.operand)*(1 if isinstance(n.op,ast.UAdd) else -1)
        if isinstance(n,ast.BinOp):
            a,b=visit(n.left),visit(n.right)
            if isinstance(n.op,ast.Add):return a+b
            if isinstance(n.op,ast.Sub):return a-b
            if isinstance(n.op,ast.Mult):return a*b
            if isinstance(n.op,ast.Div):return a/b
            if isinstance(n.op,ast.Pow) and b.denominator==1 and abs(b)<=8:return a**int(b)
        raise ValueError('unsupported_arithmetic')
    result=visit(node)
    if result.numerator.bit_length()>256 or result.denominator.bit_length()>256:raise ValueError('large_arithmetic')
    return result


def reference_metadata(raw,complexity=True):
    ref=reference_check(raw)
    reasons=[];q=raw['question'];solution=raw['answer']
    equations=re.findall(r'<<([^<>]+)>>',solution)
    if complexity and not 2<=len(equations)<=8:reasons.append('outside_2_to_8_annotated_operations')
    for equation in equations:
        try:
            left,right=equation.rsplit('=',1)
            if arithmetic(left)!=arithmetic(right):reasons.append('reference_arithmetic_mismatch')
        except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):reasons.append('unverified_reference_arithmetic')
    patterns={
        'times_more_or_older':r'\btimes\s+(?:more|older)\b',
        'unspecified_strict_threshold':r'\b(?:higher|greater|less|more) than\b.*\b(?:lowest|minimum|maximum|before)\b|\b(?:lowest|minimum|maximum)\b.*\b(?:higher|greater|less|more) than\b',
        'implicit_pet_partition':r'\bown\w*\s+(?:a\s+)?pet\b.*\bhalf\b',
        'identity_alias':r'\bBob\b.*\bRobert\b|\bRobert\b.*\bBob\b',
        'reversed_ticket_comparison':r'\bmore than two times the number of\b',
        'multiple_target_components':r'how many\s+\w+\s+and\s+\w+',
        'missing_loss_rule':r'\blost\s+\d+\s+points\b.*\brounds\b',
        'repeat_inclusive_count':r'\brepeated\b.*\bprocess\b.*\btimes\b',
        'calendar_week_month_assumption':r'\bweeks?\b.*\bmonth\b.*\b(?:doubles|doubled)\b',
        'monthly_vs_cumulative_savings':r'\b(?:save|savings|away)\b.*\bJanuary\b.*\bby December\b',
        'own_account_transfer_not_expense':r'\brecharges?\b.*\bdebit card\b',
        'unsupported_area_or_temperature_unit':r'\bsquare\s+(?:inch|inches|feet|foot|meters?)\b|\bsq\s*ft\b|\bdegrees?\b',
        'self_referential_interest_payment':r"\binterest\b.*\bthat month.s payment\b",
    }
    for name,pattern in patterns.items():
        if re.search(pattern,q,re.I|re.S):reasons.append(name)
    clause=q.rsplit('?',2)[-2] if '?' in q else q
    markers=list(re.finditer(r'(?i)\b(how\s+(?:many|much|long|far)|what\s+(?:is|are|was|will)|calculate)\b',clause))
    mode=markers[-1].group().lower() if markers else ''
    target=clause[markers[-1].end():].strip() if markers else clause
    focus=re.sub(r'(?i)^(?:(?:the|total|number|amount|of|more|fewer|additional)\s+)+','',target)
    first=UNIT_RE.match(focus)
    requested=[ALIASES[first.group().lower()]] if first else (['count'] if mode=='how many' else [])
    # A requested rate is not represented by a scalar unit in this first contract.
    if re.search(r'(?i)\bper\s+(?:'+ '|'.join(sorted(ALIASES,key=len,reverse=True))+r')\b',target):
        reasons.append('compound_target_unit')
    last=solution.split('####')[0].strip().splitlines()[-1]
    last=re.sub(r'<<[^<>]*>>','',last)
    mentioned=[ALIASES[m.group(2).lower()] for m in QUANTITY.finditer(last)
               if Fraction(m.group(1).replace(',',''))==Fraction(ref['answer'])]
    money_target=bool(re.search(r'(?i)\b(?:money|cost|pay|paid|earn|spend|save|price|profit|worth|change|charge)\w*\b',target))
    currency='euro' if '€' in q+solution else 'dollar'
    if money_target and ('$' in q+solution or '€' in q+solution):requested=[currency]
    requested=list(dict.fromkeys(requested));mentioned=list(dict.fromkeys(mentioned))
    if len(requested)==1:
        unit=requested[0]
        if unit!='count' and mentioned and any(u!=unit for u in mentioned):reasons.append('reference_target_unit_disagreement')
    elif len(mentioned)==1:unit=mentioned[0]
    elif not requested and not mentioned:unit='count'
    else:unit='count';reasons.append('ambiguous_reference_unit')
    # Unit-changing duration problems without requested units require explicit output evidence.
    input_units={ALIASES[m.group().lower()] for m in UNIT_RE.finditer(q)}
    if unit=='count' and mode in ('how long','how far'):
        candidates={u for u in input_units if UNITS[u][0] in (('duration','calendar') if mode=='how long' else ('length',))}
        if len(candidates)==1:unit=next(iter(candidates))
        else:reasons.append('unspecified_target_unit')
    same_dimension={u for u in input_units if UNITS[u][0]==UNITS[unit][0]}
    unit_required=len(same_dimension)>1 and not requested
    return {**ref,'unit':unit,'unit_required':unit_required,
        'quality':'quarantine' if reasons else 'eligible','reasons':sorted(set(reasons)),
        'annotated_operations':len(equations),'semantic_review':'not_yet_reviewed'}
