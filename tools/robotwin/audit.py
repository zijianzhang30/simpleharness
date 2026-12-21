"""Check a RoboTwin run against the simulator logs without running the model."""
import hashlib
import json
import math
from html import escape
from pathlib import Path

from queue_trials import checked, name
from trial import PROMPT


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def audit(job, attempt):
    run = Path(name(job, attempt))
    host = Path("episodes") / run
    receipt = checked(job, attempt)
    if receipt != json.loads((host / "result.json").read_bytes()):
        raise ValueError(f"{run} simulator receipt mismatch")
    settings = json.loads((run / "settings.json").read_bytes())
    if (settings["prompt_sha256"] != hashlib.sha256(PROMPT.encode()).hexdigest()
            or settings["output_limit"] != 8192):
        raise ValueError(f"{run} model settings mismatch")
    turns = records(run / "turns.jsonl")
    cells = records(host / "cells.jsonl")
    observations = records(host / "observations.jsonl")
    if not len(cells) == len(turns) == receipt["turns"] <= len(observations):
        raise ValueError(f"{run} inconsistent number of replies")
    for i, turn in enumerate(turns):
        if (turn["packet"] != observations[i] or observations[i]["turn"] != i + 1
                or cells[i] != {"turn": i + 1, "code": turn["code"]}
                or turn["tokens"] > 8192):
            raise ValueError(f"{run} reply {i+1} mismatch")

    steps = records(host / "actions.jsonl") if (host / "actions.jsonl").exists() else []
    if len(steps) != receipt["step"]:
        raise ValueError(f"{run} step count mismatch")
    for i, row in enumerate(steps, 1):
        target = row["target"]
        if (row["step"] != i or len(target) != 14 or not all(map(math.isfinite, target))
                or row["success"] != (i == len(steps) and receipt["success"])):
            raise ValueError(f"{run} invalid action {i}")
    if (receipt["success"] and not steps
            or receipt["reason"] == "step_limit" and len(steps) != job["limit"]
            or receipt["reason"] == "reply_limit" and len(turns) != 40
            or receipt["reason"] == "finish" and turns[-1]["code"].strip() != "FINISH"):
        raise ValueError(f"{run} inconsistent end condition")

    # Only completed non-preview actions carry measured gripper feedback.
    grips = []
    path = host / "calls.jsonl"
    for call in records(path) if path.exists() else []:
        state = call.get("value", {}).get("state")
        # Only act takes five arguments. Early logs also include untagged
        # route, carry and locate calls, none of which changes a grip target.
        if not state or len(call["args"]) != 5:
            continue
        for arm, command in (call["args"][1] or {}).items():
            grips.append(f'{state["step"]} {arm} {command:g}→{state[arm]["opening"]:.2f}')
    return receipt, grips


def gallery(run, result):
    """Keep the original head RGB observations, including repeated steps for replanning."""
    folder = Path("episodes") / run
    frames = []
    for packet in records(folder / "observations.jsonl"):
        turn = packet["turn"]
        image = folder / f"{turn:02d}-head.png"
        if not image.is_file():
            raise FileNotFoundError(image)
        state = packet["state"]
        frames.append(
            f'<figure><a href="{image}"><img loading="lazy" src="{image}" '
            f'alt="回复 {turn} 前" width="320" height="240"></a>'
            f'<figcaption>回复 {turn} 前 · 第 {state["step"]} 步 · '
            f'左 {state["left"]["opening"]:.2f}　右 {state["right"]["opening"]:.2f}</figcaption></figure>')
    return (f'<details id="{run}"><summary>{escape(result["task"])} · 种子 {result["seed"]} · '
            f'{result["reason"]} · {result["step"]} 步</summary>'
            f'<p>{escape(result["instruction"])}</p><section>{"".join(frames)}</section></details>')


def main():
    jobs = json.loads(Path("manifest.json").read_bytes())
    if len({(j["task"], j["seed"]) for j in jobs}) != len(jobs):
        raise ValueError("Repeated task and seed")
    rows = []
    galleries = []
    passed = 0
    for job in jobs:
        attempts = [a for a in (1, 2) if (Path(name(job, a)) / "result.json").exists()]
        if len(attempts) != 1:
            raise ValueError(f"Expected one receipt for {job}, got {attempts}")
        r, grips = audit(job, attempts[0])
        passed += r["success"]
        run = name(job, attempts[0])
        if (Path("episodes") / run / "01-head.png").is_file():
            galleries.append(gallery(run, r))
        rows.append(f'| [{r["task"]}]({run}/result.json) | {r["seed"]} | {r["reason"]} '
                    f'| {r["turns"]} | {r["step"]}/{job["limit"]} | {" · ".join(grips)} |')
    header = [
        "# RoboTwin 逐轮核对", "",
        f"原生通过 {passed}/{len(jobs)}（{passed/len(jobs):.1%}）。已核对两端回执、观察记录、代码和逐步动作。",
        "", "夹爪列依次列出动作结束步、左右手、指令开度 → 实测开度。1 为全开，0 为闭合指令。"
        "开度差能辅助检查交接顺序，无法单独证明物体接触。", "",
        "| 任务及回执 | 种子 | 结束原因 | 回复 | 步数 | 夹爪记录 |", "|---|---:|---|---:|---:|---|",
    ]
    Path("audit.md").write_text("\n".join(header + rows) + "\n")
    if len(galleries) == len(jobs):
        Path("frames.html").write_text(
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>RoboTwin 双臂评测 · 观察帧</title><style>'
            'body{margin:3vw auto;padding:0 3vw;max-width:1340px;font:16px/1.6 system-ui;color:#192f40}'
            'details{border-top:1px solid #cedde5}summary{cursor:pointer;padding:.7em 0;font-weight:600}'
            'section{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0 0 12px}'
            'img{display:block;max-width:100%;height:auto}figcaption{font-size:14px}</style>'
            f'<h1>RoboTwin · 原生通过 {passed}/{len(jobs)}</h1>'
            '<p>展开查看模型每次回复前的头部相机画面。左右两列数值为实测夹爪开度。'
            '最后一张在末次动作前拍摄，判定以<a href="audit.md">逐轮回执</a>为准。</p>'
            + "\n".join(sorted(galleries)) + "</html>")
    print(header[2])


if __name__ == "__main__":
    main()
