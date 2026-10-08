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


def test_native_dev_split_is_not_a_project_reservation():
    obj = {'split': 'dev', 'qid': QID, 'reason': 'prompt_token_limit'}
    assert list(object_hits(obj, MAP, {QID}))[0]['reason'] == 'identity_mention'


def test_capacity_is_a_unique_root_upper_bound():
    from lazymode.answerability_sdt.gate import capacity
    r = capacity({'a','b','c'}, [{'a','b'}, {'b','outside'}], 2)
    assert r['definitely_reserved_count'] == 2
    assert r['maximum_remaining_before_other_checks'] == 1
    assert r['status'] == 'DATA_NO_GO'


def test_capacity_at_minimum_does_not_qualify_unchecked_inputs():
    from lazymode.answerability_sdt.gate import capacity
    r = capacity({'a','b','c'}, [{'a'}], 2)
    assert r['status'] == 'MORE_INPUT_CHECKS_REQUIRED'


def test_misnamed_xlsx_recovers_question_identity(tmp_path):
    import zipfile
    from lazymode.answerability_sdt.inventory import spreadsheet_mentions
    path=tmp_path/'file.csv'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('[Content_Types].xml','<Types/>')
        z.writestr('xl/sharedStrings.xml','<sst><si><r><t>Where was </t></r><r><t>Alpha born?</t></r></si></sst>')
    hits=list(object_hits(spreadsheet_mentions(path),MAP,{QID}))
    assert hits[0]['qid']==QID
    assert hits[0]['reason']=='question_mention'
