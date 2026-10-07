"""Gold-blind terminal quantity extraction for Cycle33; frozen parsers untouched."""
from fractions import Fraction
import re

from lazymode.reasoning_answer_contract import _thinking_body, _boxed_spans, numeric_commitment
from lazymode.boxed_field_contract import RETRACTION

VERSION = 'terminal-quantity-v2'
# Calendar months are intentionally not convertible to fixed-duration seconds.
UNITS = {
    'dollar': ('money', '1'), 'cent': ('money', '1/100'),
    'year': ('calendar', '12'), 'month': ('calendar', '1'),
    'week': ('duration', '604800'), 'day': ('duration', '86400'),
    'hour': ('duration', '3600'), 'minute': ('duration', '60'), 'second': ('duration', '1'),
    'mile': ('length', '1609344/1000'), 'yard': ('length', '9144/10000'),
    'foot': ('length', '3048/10000'), 'inch': ('length', '254/10000'),
    'meter': ('length', '1'), 'centimeter': ('length', '1/100'), 'kilometer': ('length', '1000'),
    'pound': ('mass', '45359237/100000000'), 'ounce': ('mass', '45359237/1600000000'),
    'kilogram': ('mass', '1'), 'gram': ('mass', '1/1000'),
    'percent': ('ratio', '1/100'), 'count': ('count', '1'),
    'euro': ('money_eur','1'), 'liter': ('volume_liter','1'), 'milliliter': ('volume_liter','1/1000'),
    # No US/imperial gallon assumption or cross-currency exchange.
    'gallon': ('volume_gallon','1'),
}
ALIASES = {alias: unit for unit in UNITS if unit != 'count' for alias in (unit, unit+'s')}
ALIASES.update({'feet':'foot','inches':'inch','%':'percent','usd':'dollar','hrs':'hour','hr':'hour',
                'mins':'minute','min':'minute','secs':'second','sec':'second','cm':'centimeter',
                'km':'kilometer','kg':'kilogram','lbs':'pound','lb':'pound','oz':'ounce',
                'litre':'liter','litres':'liter','ml':'milliliter','€':'euro'})
UNIT_PATTERN = '(?:'+'|'.join(re.escape(s) for s in sorted(ALIASES,key=len,reverse=True))+')'
UNIT_RE = re.compile(r'(?i)(?<![a-z])('+UNIT_PATTERN+r')(?![a-z])')
NUMBER = r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/[+-]?\d+)?'
QUANTITY = re.compile(r'(?i)(?<![\w.])('+NUMBER+r')\s*(?:\$|\\text\{|\\mathrm\{|\\,|\\\s|\s)*('+UNIT_PATTERN+r')(?![a-z])')
HEADER = re.compile(r'(?im)^[ \t]*(?:#{1,6}\s*)?(?:[^\w\s>]{0,4}\s*)?(?:final\s+answer|answer|conclusion)\b[^\n]*')


def canonical(value, unit):
    if unit is None:
        return None, str(Fraction(value))
    dim, factor = UNITS[unit]
    return dim, str(Fraction(value)*Fraction(factor))


def field(raw):
    """Parse the literal box interior, including an optional explicit unit."""
    s = raw[7:-1].strip() if raw.startswith(r'\boxed{') and raw.endswith('}') else raw.strip()
    s = re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}', r' \1 ', s)
    s = s.replace(r'\,',' ').replace(r'\ ',' ').replace(r'\%','%').strip()
    unit = None
    if s.startswith('€'):
        unit='euro';s=s[1:].strip()
    matches = list(UNIT_RE.finditer(s))
    if matches:
        if len(matches)!=1 or s[matches[0].end():].strip():
            raise ValueError('unsupported_or_compound_unit')
        m=matches[0];found=ALIASES[m.group(1).lower()]
        if unit is not None and unit!=found:raise ValueError('conflicting_unit_prefix')
        unit=found;s=s[:m.start()].strip()
    if s.startswith(r'\$') or s.startswith('$'):
        if unit not in (None,'dollar'):
            raise ValueError('conflicting_unit_prefix')
        unit='dollar'
    value,changes=numeric_commitment(s)
    return value,unit,changes


def unit_context(body,a,b,value,explicit):
    if explicit is not None:
        return explicit,body[a:b],'inside_field'
    # Direct suffix has precedence over mentions in the calculation.
    tail=body[b:b+100]
    suffix=re.match(r'(?is)^[\s$*.{}\\()\[\]]*(?:text\{|mathrm\{)?\s*('+UNIT_PATTERN+r')(?![a-z])',tail)
    if suffix:
        rest=tail[suffix.end():]
        if re.match(r'\s*(?:/|per\b)',rest,re.I):
            raise ValueError('compound_output_unit')
        return ALIASES[suffix.group(1).lower()],suffix.group(0),'field_suffix'
    # Only the last printed numeric quantity before the field can supply a unit.
    # An intervening numeral (including an unrecognized count noun) defeats it:
    # "5 days ... 5 brownies ... boxed{5}" must not become five days.
    nearby=body[max(0,a-1200):a]
    numerals=list(re.finditer(r'(?<![\w.])'+NUMBER+r'(?![\w.])',nearby))
    if numerals:
        last=numerals[-1]
        m=QUANTITY.match(nearby,last.start())
        if m and Fraction(m.group(1).replace(',',''))==Fraction(value):
            tail=nearby[m.end():]
            if not re.match(r'\s*(?:/|per\b)',tail,re.I):
                units={ALIASES[x.group(2).lower()] for x in QUANTITY.finditer(nearby)
                       if Fraction(x.group(1).replace(',',''))==Fraction(value)}
                if len(units)>1:raise ValueError('ambiguous_output_unit')
                return ALIASES[m.group(2).lower()],m.group(0),'last_printed_quantity'
    return None,None,'not_explicit'


def extract(response,stop_reason):
    base={'contract':VERSION,'status':'UNRESOLVED','value':None,'unit':None,'span':None,'raw':None,
          'unit_evidence':None,'unit_source':None,'reason':None}
    if stop_reason!='eos':return {**base,'reason':'incomplete_output'}
    try:
        body,offset=_thinking_body(response)
        heads=list(HEADER.finditer(body))
        start=heads[-1].start() if heads else 0
        region=body[start:]
        boxes=[(a+start,b+start) for a,b in _boxed_spans(region)]
        if not boxes:raise ValueError('missing_final_box')
        values=[]
        for a,b in boxes:
            raw=body[a:b]
            if not raw[7:-1].strip():
                prefix=body[max(start,a-100):a].lower()
                if re.search(r'(?:instruction|format|within|command|put[^\n]{0,50}in)',prefix):continue
                raise ValueError('empty_final_box')
            value,unit,changes=field(raw)
            unit,evidence,source=unit_context(body,a,b,value,unit)
            values.append((a,b,value,unit,evidence,source))
        if not values:raise ValueError('no_numeric_final_field')
        normalized={canonical(v,u) for _,_,v,u,_,_ in values}
        if len(normalized)>1:
            return {**base,'status':'MULTI_COMPONENT','reason':'multiple_final_quantities',
                    'components':[{'value':v,'unit':u,'raw':body[a:b],'span':[offset+a,offset+b]} for a,b,v,u,_,_ in values]}
        a,b,value,unit,evidence,source=values[-1]
        # A second explicit Final Answer does not silently erase an earlier one.
        for h,next_h in zip(heads,heads[1:]):
            if not re.search(r'final\s+answer',h.group(),re.I):continue
            earlier=body[h.start():next_h.start()]
            for x,y in _boxed_spans(earlier):
                if not earlier[x+7:y-1].strip():continue
                ev,eu,_=field(earlier[x:y])
                if (eu is None and ev!=value) or (eu is not None and canonical(ev,eu)!=canonical(value,unit)):
                    raise ValueError('conflicting_explicit_final_regions')
        preceding_line=body[max(start,body.rfind('\n',start,a)+1):a]
        if RETRACTION.search(preceding_line+'\n'+body[b:]):raise ValueError('explicit_field_retraction')
        return {**base,'status':'COMMITTED','value':value,'unit':unit,'span':[offset+a,offset+b],
                'raw':body[a:b],'unit_evidence':evidence,'unit_source':source,
                'final_region_start':offset+start,'reason':'terminal_quantity'}
    except (ValueError,ZeroDivisionError) as exc:
        return {**base,'reason':str(exc)}


def grade(parsed,reference):
    """Gold only enters this comparison, never span or unit extraction."""
    if reference.get('quality')!='eligible':return 'UNRESOLVED'
    if parsed['status']!='COMMITTED':return 'UNRESOLVED'
    unit=parsed['unit']
    if unit is None:
        if reference.get('unit_required'):return 'UNRESOLVED'
        unit=reference['unit']
    observed=canonical(parsed['value'],unit)
    expected=canonical(reference['answer'],reference['unit'])
    if observed[0]!=expected[0]:return 'UNRESOLVED'
    return 'CORRECT_COMMITTED' if observed==expected else 'WRONG_COMMITTED'
