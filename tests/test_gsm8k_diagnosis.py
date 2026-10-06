import json
import numpy as np
import pytest

from lazymode.gsm8k_diagnosis import (
    balanced_cosines, common_prefix, grouped_contrast, pair_after_divergence,
    permutation_coefficients, geometry, describe, unit_rows, within_family_halves,
    authenticate_report, verify_text_artifact, csv_text,
)
from lazymode.evidence_steering.contracts import sha


def record(rid, label, tokens=(1, 2, 3), prefinal=64):
    return {"request": {"request_id": rid}, "label": label, "tokens": list(tokens),
            "prefinal_states": prefinal}


@pytest.mark.parametrize("a,b,k", [([], [], 0), ([1, 2], [1], 1), ([1, 2, 3], [1, 2, 4], 2),
                                   ([2], [1], 0), ([1, 2], [1, 2], 2)])
def test_common_prefix(a, b, k):
    assert common_prefix(a, b) == k


def test_divergence_starts_at_first_consumed_different_token_and_stops_before_final():
    a = record("a", "CORRECT_COMMITTED", [1, 2, 3]+[7]*17, 15)
    b = record("b", "WRONG_COMMITTED", [1, 2, 4]+[8]*17, 12)
    sa, sb = np.ones((20, 4)), np.zeros((20, 4))
    sa[:2] = sb[:2] = 999
    sa[12:] = 555
    d, start, n = pair_after_divergence(a, b, sa, sb)
    assert start == 2 and n == 10
    np.testing.assert_array_equal(d, np.ones(4))


def test_uncaptured_late_divergence_does_not_invent_states():
    a = record("a", "CORRECT_COMMITTED", [1]*60+[2]*20)
    b = record("b", "WRONG_COMMITTED", [1]*60+[3]*20)
    d, k, n = pair_after_divergence(a, b, np.zeros((64, 4)), np.zeros((64, 4)))
    assert d is None and k == 60 and n == 4


def test_group_means_give_equal_question_weight_not_pair_count_weight():
    groups = {"q1": [record("a", "CORRECT_COMMITTED"), record("b", "WRONG_COMMITTED")],
              "q2": [record("c", "CORRECT_COMMITTED"), record("d", "CORRECT_COMMITTED"), record("e", "WRONG_COMMITTED")]}
    features = {"a": np.array([2., 0.]), "b": np.array([0., 0.]),
                "c": np.array([0., 4.]), "d": np.array([0., 4.]), "e": np.array([0., 0.])}
    ids, d = grouped_contrast(groups, features)
    assert ids == ["q1", "q2"]
    np.testing.assert_array_equal(d.mean(0), [1, 2])
    groups["q1"][0]["prefinal_states"] = 12
    assert grouped_contrast(groups, features, 32)[0] == ["q2"]


def test_permutations_preserve_counts_and_family_weight():
    groups = [np.array([1, 1, 0]), np.array([1, 0, 0, 0])]
    w = permutation_coefficients(groups, 12, 17)
    np.testing.assert_allclose(w.sum(1), 0, atol=1e-15)
    assert np.all((w[:, :3] > 0).sum(1) == 2)
    assert np.all((w[:, 3:] > 0).sum(1) == 1)
    np.testing.assert_allclose(np.maximum(w[:, :3], 0).sum(1), .5)
    np.testing.assert_allclose(np.maximum(w[:, 3:], 0).sum(1), .5)
    np.testing.assert_array_equal(w, permutation_coefficients(groups, 12, 17))


def test_invalid_permutation_support_rejected():
    with pytest.raises(RuntimeError):
        permutation_coefficients([np.array([1, 1])], 4, 17)


def test_balanced_split_geometry_and_replay():
    d = np.tile([2., 1., 4.], (8, 1))
    np.testing.assert_allclose(balanced_cosines(d, 20, 7), 1)
    d = np.random.default_rng(9).normal(size=(9, 5))
    np.testing.assert_array_equal(balanced_cosines(d, 20, 7), balanced_cosines(d, 20, 7))
    assert np.all(np.abs(balanced_cosines(d, 20, 7)) <= 1+1e-12)


def test_degenerate_rows_remain_finite_and_are_reported():
    d = np.array([[0., 0.], [0., 2.]], dtype=np.float32)
    np.testing.assert_array_equal(unit_rows(d), [[0, 0], [0, 1]])
    c = {"split_repetitions": 8, "seed": 10, "stability_reference": .25}
    g, _ = geometry(["a", "b"], d, c, 11)
    assert g["zero_question_differences"] == 1
    assert g["balanced_split_cosines"]["n"] == 0


def test_singleton_negatives_not_counted_as_independent_trace_replication():
    g = {"q": [record("a", "CORRECT_COMMITTED"), record("b", "CORRECT_COMMITTED"), record("c", "WRONG_COMMITTED")]}
    f = {"a": np.ones(3), "b": np.ones(3), "c": np.zeros(3)}
    c = {"seed": 10, "within_family_repetitions": 8}
    assert within_family_halves(g, f, c)["families"] == 0
    g["q"].append(record("d", "WRONG_COMMITTED"))
    f["d"] = np.zeros(3)
    assert within_family_halves(g, f, c)["cosines"]["median"] == pytest.approx(1)


def test_describe_does_not_serialize_nan_as_a_number():
    assert describe([np.nan])["n"] == 0


def test_saved_diagnostic_tampering_is_rejected(tmp_path):
    f = tmp_path/"report.json"
    f.write_text('{"x": 1}')
    prov = {"code": "fixed"}
    (tmp_path/"manifest.json").write_text(json.dumps({"provenance": prov, "artifacts": {str(f): sha(f)}}))
    authenticate_report(tmp_path, prov)
    with pytest.raises(RuntimeError, match="source identity"):
        authenticate_report(tmp_path, {"code": "changed"})
    f.write_text('{"x": 2}')
    with pytest.raises(RuntimeError, match="artifact changed"):
        authenticate_report(tmp_path, prov)


def test_csv_replay_preserves_crlf_bytes(tmp_path):
    value = csv_text([{"family_id": "q1", "value": 2}])
    assert "\r\n" in value
    f = tmp_path/"family.csv"
    f.write_text(value)
    assert f.read_text() != value
    verify_text_artifact(f, value)
    f.write_text(value.replace("\r\n", "\n"))
    with pytest.raises(RuntimeError, match="table replay"):
        verify_text_artifact(f, value)
