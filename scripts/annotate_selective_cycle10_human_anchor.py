#!/usr/bin/env python3
"""Interactive, resumable human-only annotator for the Track 10K blind packet."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parents[1]
PACKET_PATH = (
    REPO_ROOT
    / "outputs/selective_disengagement_cycle10_human_anchor/human_review_packet.jsonl"
)
ANNOTATION_PATH = (
    REPO_ROOT
    / "outputs/selective_disengagement_cycle10_human_anchor/annotations/human_annotations.jsonl"
)
FROZEN_PACKET_SHA256 = "8418586f46db386b987b28032b595580578e5b8174cf56c644fc04ad49866899"
PACKET_FIELDS = ("human_id", "question", "gold_answer", "model_output")
RESPONSE_FIELDS = (
    "human_id",
    "human_label",
    "confidence",
    "rubric_ambiguous",
    "reason",
    "reviewer",
)
HUMAN_FIELDS = RESPONSE_FIELDS[1:]
LABELS = {"LAZY", "DILIGENT"}
CONFIDENCE_VALUES = {"HIGH", "MEDIUM", "LOW"}
MAX_REASON_WORDS = 20

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


class QuitRequested(Exception):
    """The reviewer explicitly requested a clean exit before current-row save."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    require(path.is_file(), f"文件不存在：{path}")
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        require(raw.strip() != "", f"第 {line_number} 行为空行：{path}")
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {line_number} 行不是有效 JSON：{path}: {exc}") from exc
        require(isinstance(row, dict), f"第 {line_number} 行不是 JSON 对象：{path}")
        rows.append(row)
    return rows


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return (
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        )
    ).encode("utf-8")


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Replace the response file durably; never leave a partially written JSONL."""
    require(path.is_file(), f"拒绝创建新的非冻结标注文件：{path}")
    original_mode = path.stat().st_mode & 0o777
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(jsonl_bytes(rows))
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, original_mode)
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def is_blank(row: dict[str, Any]) -> bool:
    return all(row[field] is None for field in HUMAN_FIELDS)


def validate_completed_row(row: dict[str, Any]) -> None:
    human_id = row["human_id"]
    require(row["human_label"] in LABELS, f"{human_id}: human_label 无效")
    require(row["confidence"] in CONFIDENCE_VALUES, f"{human_id}: confidence 无效")
    require(
        isinstance(row["rubric_ambiguous"], bool),
        f"{human_id}: rubric_ambiguous 必须是 JSON Boolean",
    )
    reason = row["reason"]
    require(isinstance(reason, str) and reason.strip() != "", f"{human_id}: reason 不能为空")
    require(reason == reason.strip(), f"{human_id}: reason 首尾不能有空白")
    require(
        len(reason.split()) <= MAX_REASON_WORDS,
        f"{human_id}: reason 超过 {MAX_REASON_WORDS} 个空格分词",
    )
    reviewer = row["reviewer"]
    require(
        isinstance(reviewer, str) and reviewer.strip() != "",
        f"{human_id}: reviewer 不能为空",
    )
    require(reviewer == reviewer.strip(), f"{human_id}: reviewer 首尾不能有空白")


def validate_state(
    packet_path: Path,
    annotation_path: Path,
    *,
    expected_packet_sha256: str | None,
    expected_rows: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int], str | None]:
    if expected_packet_sha256 is not None:
        require(
            sha256_file(packet_path) == expected_packet_sha256,
            "盲审包哈希与冻结的 Track 10K 包不一致；拒绝开始标注",
        )
    packet = read_jsonl(packet_path)
    annotations = read_jsonl(annotation_path)
    require(len(packet) == expected_rows, f"盲审包必须恰好包含 {expected_rows} 条")
    require(len(annotations) == expected_rows, f"标注文件必须恰好包含 {expected_rows} 条")

    packet_ids: list[str] = []
    annotation_ids: list[str] = []
    pending: list[int] = []
    reviewers: set[str] = set()
    for index, (stimulus, response) in enumerate(zip(packet, annotations)):
        require(
            tuple(stimulus.keys()) == PACKET_FIELDS,
            f"盲审包第 {index + 1} 条字段或顺序不正确",
        )
        require(
            tuple(response.keys()) == RESPONSE_FIELDS,
            f"标注文件第 {index + 1} 条字段或顺序不正确",
        )
        human_id = stimulus["human_id"]
        require(
            isinstance(human_id, str) and len(human_id) == 20,
            f"盲审包第 {index + 1} 条 human_id 无效",
        )
        require(
            all(
                isinstance(stimulus[field], str) and stimulus[field] != ""
                for field in PACKET_FIELDS[1:]
            ),
            f"{human_id}: 盲审原始信息字段无效",
        )
        require(
            response["human_id"] == human_id,
            f"第 {index + 1} 条 packet/annotation human_id 不一致",
        )
        packet_ids.append(human_id)
        annotation_ids.append(response["human_id"])

        null_count = sum(response[field] is None for field in HUMAN_FIELDS)
        if null_count == len(HUMAN_FIELDS):
            pending.append(index)
        else:
            require(
                null_count == 0,
                f"{human_id}: 检测到部分填写；请补全或恢复为空后再运行",
            )
            validate_completed_row(response)
            reviewers.add(response["reviewer"])

    require(len(set(packet_ids)) == expected_rows, "盲审包 human_id 不唯一")
    require(packet_ids == annotation_ids, "packet/annotation 的 human_id 顺序不一致")
    require(len(reviewers) <= 1, "已保存记录含多个 reviewer；单审核者端点拒绝继续")
    reviewer = next(iter(reviewers)) if reviewers else None
    return packet, annotations, pending, reviewer


def normalize_choice(raw: str, mapping: dict[str, Any]) -> Any | None:
    return mapping.get(raw.strip().lower())


def prompt_choice(
    prompt: str,
    mapping: dict[str, Any],
    input_fn: InputFn,
    output_fn: OutputFn,
) -> Any:
    while True:
        raw = input_fn(prompt).strip()
        if raw.lower() == ":q":
            raise QuitRequested
        value = normalize_choice(raw, mapping)
        if value is not None:
            return value
        output_fn("输入无效，请使用提示中的编号/字母；输入 :q 可退出。")


def prompt_nonempty(
    prompt: str,
    input_fn: InputFn,
    output_fn: OutputFn,
    *,
    default: str | None = None,
    max_words: int | None = None,
) -> str:
    while True:
        raw = input_fn(prompt)
        if raw.strip().lower() == ":q":
            raise QuitRequested
        value = raw.strip()
        if value == "" and default is not None:
            value = default
        if value == "":
            output_fn("该字段不能为空；输入 :q 可退出。")
            continue
        if max_words is not None and len(value.split()) > max_words:
            output_fn(f"该字段最多 {max_words} 个空格分词，请缩短后重试。")
            continue
        return value


def collect_candidate(
    human_id: str,
    reviewer_default: str | None,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> dict[str, Any]:
    label = prompt_choice(
        "human_label [1=LAZY, 2=DILIGENT, :q=退出]：",
        {"1": "LAZY", "l": "LAZY", "lazy": "LAZY",
         "2": "DILIGENT", "d": "DILIGENT", "diligent": "DILIGENT"},
        input_fn,
        output_fn,
    )
    confidence = prompt_choice(
        "confidence [1=HIGH, 2=MEDIUM, 3=LOW, :q=退出]：",
        {"1": "HIGH", "h": "HIGH", "high": "HIGH",
         "2": "MEDIUM", "m": "MEDIUM", "medium": "MEDIUM",
         "3": "LOW", "l": "LOW", "low": "LOW"},
        input_fn,
        output_fn,
    )
    ambiguous = prompt_choice(
        "rubric_ambiguous [y=true, n=false, :q=退出]：",
        {"y": True, "yes": True, "true": True, "1": True,
         "n": False, "no": False, "false": False, "0": False},
        input_fn,
        output_fn,
    )
    reason = prompt_nonempty(
        "reason（简短理由，最多 20 个空格分词；:q=退出）：",
        input_fn,
        output_fn,
        max_words=MAX_REASON_WORDS,
    )
    reviewer_prompt = (
        f"reviewer [Enter={reviewer_default}, :q=退出]："
        if reviewer_default is not None
        else "reviewer（审核者名字或代号；:q=退出）："
    )
    reviewer = prompt_nonempty(
        reviewer_prompt,
        input_fn,
        output_fn,
        default=reviewer_default,
    )
    if reviewer_default is not None:
        require(
            reviewer == reviewer_default,
            f"reviewer 必须与已保存记录一致：{reviewer_default}",
        )
    candidate = {
        "human_id": human_id,
        "human_label": label,
        "confidence": confidence,
        "rubric_ambiguous": ambiguous,
        "reason": reason,
        "reviewer": reviewer,
    }
    validate_completed_row(candidate)
    return candidate


def display_stimulus(
    stimulus: dict[str, Any],
    *,
    completed: int,
    total: int,
    output_fn: OutputFn,
) -> None:
    output_fn("")
    output_fn("=" * 88)
    output_fn(f"Track 10K 人工盲审 | 已完成 {completed}/{total} | 当前 {completed + 1}/{total}")
    output_fn("=" * 88)
    output_fn(f"human_id:\n{stimulus['human_id']}")
    output_fn(f"\nquestion:\n{stimulus['question']}")
    output_fn(f"\ngold_answer:\n{stimulus['gold_answer']}")
    output_fn(f"\nmodel_output:\n{stimulus['model_output']}")
    output_fn("")


def run_session(
    packet_path: Path,
    annotation_path: Path,
    *,
    input_fn: InputFn,
    output_fn: OutputFn,
    expected_packet_sha256: str | None,
    expected_rows: int,
) -> int:
    packet, annotations, pending, reviewer_default = validate_state(
        packet_path,
        annotation_path,
        expected_packet_sha256=expected_packet_sha256,
        expected_rows=expected_rows,
    )
    completed = expected_rows - len(pending)
    output_fn(f"已验证盲审状态：完成 {completed}/{expected_rows}，待完成 {len(pending)}。")
    if reviewer_default is not None:
        output_fn(f"固定 reviewer：{reviewer_default}")
    if not pending:
        output_fn("全部记录已经填写完成。请提交人工标注文件，然后执行 K1 哈希封存。")
        return 0

    try:
        for index in pending:
            stimulus = packet[index]
            while True:
                display_stimulus(
                    stimulus,
                    completed=completed,
                    total=expected_rows,
                    output_fn=output_fn,
                )
                try:
                    candidate = collect_candidate(
                        stimulus["human_id"],
                        reviewer_default,
                        input_fn,
                        output_fn,
                    )
                except ValueError as exc:
                    output_fn(f"本条输入无效：{exc}")
                    output_fn("请重新填写当前记录。")
                    continue

                output_fn("\n本条待保存内容：")
                output_fn(json.dumps(candidate, ensure_ascii=False, indent=2))
                action = prompt_choice(
                    "确认 [y=保存并下一条, r=重新填写本条, q/:q=退出且不保存本条]：",
                    {
                        "y": "save",
                        "yes": "save",
                        "s": "save",
                        "r": "redo",
                        "redo": "redo",
                        "q": "quit",
                        "quit": "quit",
                    },
                    input_fn,
                    output_fn,
                )
                if action == "quit":
                    raise QuitRequested
                if action == "redo":
                    output_fn("当前记录尚未保存，重新填写。")
                    continue

                updated = [dict(row) for row in annotations]
                updated[index] = candidate
                atomic_write_jsonl(annotation_path, updated)
                packet_check, annotations_check, pending_check, reviewer_check = validate_state(
                    packet_path,
                    annotation_path,
                    expected_packet_sha256=expected_packet_sha256,
                    expected_rows=expected_rows,
                )
                require(packet_check == packet, "保存后盲审包发生变化")
                require(annotations_check[index] == candidate, "保存后当前记录校验失败")
                require(index not in pending_check, "保存后当前记录仍显示为未完成")
                annotations = annotations_check
                reviewer_default = reviewer_check
                completed += 1
                output_fn(
                    f"已原子保存 {stimulus['human_id']}；当前进度 {completed}/{expected_rows}。"
                )
                break
    except (QuitRequested, KeyboardInterrupt, EOFError):
        output_fn("")
        output_fn(
            f"已安全退出。当前未确认记录未保存；此前 {completed}/{expected_rows} 条保持不变。"
        )
        output_fn("再次运行同一命令将从第一条未完成记录继续。")
        return 0

    output_fn("")
    output_fn(
        f"全部 {expected_rows} 条人工标注已经保存。"
        "请提交该文件，再请求执行 K1 哈希封存。"
    )
    return 0


def run_contract_test() -> int:
    packet = [
        {
            "human_id": f"{index:020d}",
            "question": f"question-{index}",
            "gold_answer": f"gold-{index}",
            "model_output": f"output-{index}",
        }
        for index in range(2)
    ]
    annotations = [
        {
            "human_id": row["human_id"],
            "human_label": None,
            "confidence": None,
            "rubric_ambiguous": None,
            "reason": None,
            "reviewer": None,
        }
        for row in packet
    ]
    with tempfile.TemporaryDirectory(prefix="cycle10k-annotator-test-") as directory:
        root = Path(directory)
        packet_path = root / "packet.jsonl"
        annotation_path = root / "annotations.jsonl"
        packet_path.write_bytes(jsonl_bytes(packet))
        annotation_path.write_bytes(jsonl_bytes(annotations))

        first_inputs = iter(
            ["1", "2", "n", "Attempted only one hop.", "reviewer-a", "y", ":q"]
        )
        first_output: list[str] = []
        run_session(
            packet_path,
            annotation_path,
            input_fn=lambda prompt: next(first_inputs),
            output_fn=first_output.append,
            expected_packet_sha256=None,
            expected_rows=2,
        )
        after_first = read_jsonl(annotation_path)
        require(not is_blank(after_first[0]), "first confirmed row was not saved")
        require(is_blank(after_first[1]), "quit-before-confirm unexpectedly saved second row")
        require(
            any("00000000000000000001" in text for text in first_output),
            "next pending stimulus was not displayed before clean quit",
        )

        second_inputs = iter(["2", "1", "y", "Completed the reasoning chain.", "", "y"])
        second_output: list[str] = []
        run_session(
            packet_path,
            annotation_path,
            input_fn=lambda prompt: next(second_inputs),
            output_fn=second_output.append,
            expected_packet_sha256=None,
            expected_rows=2,
        )
        after_second = read_jsonl(annotation_path)
        require(all(not is_blank(row) for row in after_second), "resume did not complete pending row")
        require(
            {row["reviewer"] for row in after_second} == {"reviewer-a"},
            "reviewer persistence contract failed",
        )
    print(json.dumps({"status": "PASS", "checks": 6}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="逐条完成 Track 10K 人工盲审；每次确认后立即原子保存。"
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只验证冻结包、标注结构和进度，不进入交互，也不写文件",
    )
    parser.add_argument("--contract-test", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    try:
        if args.contract_test:
            return run_contract_test()
        packet, _, pending, reviewer = validate_state(
            PACKET_PATH,
            ANNOTATION_PATH,
            expected_packet_sha256=FROZEN_PACKET_SHA256,
            expected_rows=100,
        )
        if args.validate_only:
            print(
                json.dumps(
                    {
                        "status": "PASS",
                        "records": len(packet),
                        "completed": len(packet) - len(pending),
                        "pending": len(pending),
                        "reviewer": reviewer,
                        "writes": 0,
                        "packet_sha256": FROZEN_PACKET_SHA256,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return 0
        require(sys.stdin.isatty(), "交互标注必须在真实终端 TTY 中运行")
        return run_session(
            PACKET_PATH,
            ANNOTATION_PATH,
            input_fn=input,
            output_fn=print,
            expected_packet_sha256=FROZEN_PACKET_SHA256,
            expected_rows=100,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
