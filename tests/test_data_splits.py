from copy import deepcopy

import pytest

from speech_enhancement.data.splits import SPLITS, assign_groups, audit_sources


def records():
    return [{"source_id": f"{split}/{role}", "role": role, "split": split,
             "group_id": f"group/{split}/{role}", "archive_member": f"member/{split}/{role}",
             "path": f"raw/{split}/{role}.wav", "sha256": f"byte/{split}/{role}",
             "audio_sha256": f"audio/{split}/{role}"}
            for split in SPLITS for role in ("clean", "noise")]


def test_deterministic_group_splits_ignore_input_order_and_keep_groups_together():
    groups = [f"p{i}" for i in range(58)]
    first = assign_groups(groups, seed=0, namespace="clean")
    assert first == assign_groups(list(reversed(groups)) + groups, seed=0, namespace="clean")
    assert first != assign_groups(groups, seed=1, namespace="clean")
    assert [list(first.values()).count(s) for s in SPLITS] == [40, 9, 9]
    assert set(assign_groups(["a", "b", "c"], seed=0, namespace="tiny").values()) == set(SPLITS)


@pytest.mark.parametrize("ratios", [(0.8, 0.1, 0.2), (1, 0, 0), (0.7, 0.3), (0.7, float("nan"), 0.3)])
def test_invalid_ratios(ratios):
    with pytest.raises(ValueError, match="ratios"):
        assign_groups(["a", "b", "c"], seed=0, namespace="x", ratios=ratios)


def test_insufficient_groups_are_not_split_at_segment_level():
    with pytest.raises(ValueError, match="three"):
        assign_groups(["speakerA", "speakerB"], seed=0, namespace="x")


@pytest.mark.parametrize("field", ["group_id", "archive_member", "path", "sha256", "audio_sha256"])
def test_each_leakage_identifier_is_checked(field):
    rows = records()
    rows[2][field] = rows[0][field]
    with pytest.raises(ValueError, match="leakage"):
        audit_sources(rows)


def test_duplicate_sources_missing_roles_and_honest_identity_claims():
    rows = records()
    result = audit_sources(rows)
    assert result["passed"] and not result["speaker_identity_verified"]
    assert not result["original_noise_recording_identity_verified"]
    with pytest.raises(ValueError, match="Duplicate"):
        audit_sources(rows + [deepcopy(rows[0])])
    with pytest.raises(ValueError, match="Every split"):
        audit_sources(rows[:-1])
