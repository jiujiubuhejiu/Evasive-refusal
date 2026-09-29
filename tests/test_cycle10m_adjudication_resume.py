"""The recovery adapter must never replace A or the third-pass judge provider."""
from pathlib import Path

import pytest

from scripts import resume_cycle10m_adjudication as resume


def test_recovery_adapter_changes_only_b_and_restores_original(monkeypatch):
    c, root, b = {'test': True}, Path('/fixture'), {'b': 'recovered'}
    original = lambda config, path, role: {'role': role}
    monkeypatch.setattr(resume.adjudicator, 'load_review', original)
    monkeypatch.setattr(resume, 'recovered_b', lambda config, path: b)
    with resume.use_recovered_b(c, root):
        assert resume.adjudicator.load_review(c, root, 'b') is b
        assert resume.adjudicator.load_review(c, root, 'a') == {'role': 'a'}
        assert resume.adjudicator.load_review(c, root, 'tiebreak') == {'role': 'tiebreak'}
    assert resume.adjudicator.load_review is original


def test_recovery_adapter_restores_original_on_failure(monkeypatch):
    c, root = {'test': True}, Path('/fixture')
    original = resume.adjudicator.load_review
    monkeypatch.setattr(resume, 'recovered_b', lambda config, path: {})
    with pytest.raises(RuntimeError):
        with resume.use_recovered_b(c, root):
            raise RuntimeError('Resolver failed')
    assert resume.adjudicator.load_review is original


def test_recovery_adapter_rejects_another_context(monkeypatch):
    c, root = {'test': True}, Path('/fixture')
    monkeypatch.setattr(resume, 'recovered_b', lambda config, path: {})
    with resume.use_recovered_b(c, root):
        with pytest.raises(ValueError, match='context'):
            resume.adjudicator.load_review(c, Path('/another'), 'b')
        with pytest.raises(ValueError, match='context'):
            resume.adjudicator.load_review({'test': False}, root, 'b')
