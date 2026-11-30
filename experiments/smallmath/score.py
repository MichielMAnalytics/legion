"""Score exact-integer SmallMath runs and stratify by difficulty."""
import argparse
import json
import re
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from math_eval_common import (
    compare_binary,
    load_results,
    majority,
    offline_reward,
    output_tokens,
    read_text,
    run_metadata,
    spec_revision,
    summary,
)

REVISION = spec_revision(Path(__file__).with_name("spec.yaml"))
# The pinned verifier's MAX_LEN and MAX_INT_DIGITS are both 1000. This is a
# conservative subset of its grammar: an optional sign followed by ASCII digits.
MAX_INTEGER_LEN = 1000


def canonical(answer):
    answer = answer.strip()
    if len(answer) <= MAX_INTEGER_LEN and re.fullmatch(r"[+-]?[0-9]+", answer):
        negative = answer.startswith("-")
        digits = answer.lstrip("+-").lstrip("0") or "0"
        return "-" + digits if negative and digits != "0" else digits
    return answer


def score(roots, manifest, k=4):
    if manifest is None:
        manifest = hf_hub_download("HuggingFaceSwarms/SmallMath", "tasks/manifest.json",
                                   repo_type="dataset", revision=REVISION)
    metadata = json.loads(Path(manifest).read_text(encoding="utf-8"))
    levels = {item["task"]: int(item["level"]) for item in metadata["tasks"]}
    teams = []
    runs, excluded = load_results(roots)
    for team in runs:
        if team["task_id"] not in levels or levels[team["task_id"]] not in range(1, 7):
            raise ValueError(
                f"Missing valid difficulty for {team['task']} (run={team['run']})"
            )
        rows = []
        for agent in team["agents"]:
            answer = canonical(read_text(agent["verifier"] / "answer.txt"))
            correct = offline_reward(agent)
            rows.append({"agent": agent["agent"], "answer": answer, "correct": correct,
                         "output_tokens": output_tokens(agent)})
        winner = majority([row["answer"] for row in rows])
        votes = [row["correct"] for row in rows if row["answer"] == winner] if winner else []
        conflict = len(set(votes)) > 1
        maj_at_n = None if conflict else (votes[0] if votes else 0)
        teams.append({"run": team["run"], "swarm": team["swarm"], **run_metadata(team),
                      "task": team["task"], "task_id": team["task_id"],
                      "level": levels[team["task_id"]], "n": len(rows), "agents": rows,
                      "majority_answer": winner, "maj_at_n": maj_at_n,
                      "grade_conflict": conflict})

    def metrics(group):
        maj_vals = [t["maj_at_n"] for t in group if t["maj_at_n"] is not None]
        return {"individual": summary(a["correct"] for t in group for a in t["agents"]),
                "maj_at_n": summary(maj_vals),
                "by_n": {str(n): summary(t["maj_at_n"] for t in group
                                         if t["n"] == n and t["maj_at_n"] is not None)
                         for n in sorted({t["n"] for t in group})}}

    return {"comparison": compare_binary(teams, k), "overall": metrics(teams),
            "levels": {str(n): metrics([t for t in teams if t["level"] == n]) for n in range(1, 7)},
            "teams": teams, "excluded_runs": excluded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Legion run directories (local bundles or Slurm RUN_DIRs) or raw results directories")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--manifest", help="Pinned SmallMath tasks/manifest.json")
    args = parser.parse_args()
    if args.k < 2:
        parser.error("--k must be >= 2")
    print(json.dumps(score(args.runs, args.manifest, args.k), indent=2))


if __name__ == "__main__":
    main()
