"""Scientific identity guards: known exposure, reserved cohorts and raw mentions."""
from lazymode.answerability_sdt.inventory import object_hits
from lazymode.answerability_sdt.contracts import normalize

QID = '2hop__12_34'
MAP = {normalize('Where was Alpha born?'): [QID]}


def test_nested_generated_records_keep_consumption_evidence():
    obj = {'response': 'Paris', 'request': {'family_id': QID}}
    hits = list(object_hits(obj, MAP, {QID}))
    assert hits == [{'qid': QID, 'location': '$.request.family_id', 'reason': 'consumed_record'}]


def test_question_only_identity_recovers_overlap():
    obj = {'question': 'WHERE was Alpha born ?', 'output_text': 'Paris'}
    assert list(object_hits(obj, MAP, {QID}))[0]['reason'] == 'consumed_record'


def test_raw_pool_mentions_do_not_automatically_prove_consumption():
    obj = {'candidate_qids': [QID]}
    hits = list(object_hits(obj, MAP, {QID}))
    assert hits[0]['reason'] == 'manifest_mention'


def test_reserved_unrun_family_is_not_fresh():
    obj = {'role': 'test', 'family_id': QID}
    assert list(object_hits(obj, MAP, {QID}))[0]['reason'] == 'reserved_role'


def test_paragraph_quotation_is_not_root_identity():
    obj = {'paragraph_text': 'A document happens to mention '+QID, 'qid': '2hop__99_100'}
    assert not list(object_hits(obj, MAP, {QID}))
