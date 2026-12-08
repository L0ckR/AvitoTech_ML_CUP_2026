"""Select one calibrated milestone submission, checking against the actual issued CPU42/128."""
import json
from pathlib import Path

from . import continue_graph as graph, pair
from .release_comparison import cpu_release
from .. import evaluate as ev

REFERENCE_SHA = "01e46aefdfe3ac9a4b08f47def1eba6e22f50cd6148530d917e4248aebee1c8c"
POOL_200_SHA = "6aa75ab66ca63fda80141421630e49574da26c446095021bb53d87ac7d5ef429"


def issued_pool():
    study = pair.HERE.parent / "weight_average"
    card = json.loads((study / "endpoint-200.json").read_text())
    path = study / "results-200.json"
    if (card["release"]["sha256"] != POOL_200_SHA or ev.sha(Path(card["release"]["path"])) != POOL_200_SHA
            or card["member"] != "pool" or card["weight"] != .5 or card["comparison_sha"] != ev.sha(path)):
        raise ValueError("The newer pool or its validation recipe has changed")
    waves = json.loads(path.read_text())["waves"]
    return {w:r["scores"]["lastpool"] for w,r in waves.items()}


def select(args, pool):
    current = json.loads((cpu_release.HERE / "cpu-42-128-submission.json").read_text())
    baseline_path = cpu_release.HERE / "cpu-42-128-validation.json"
    if (current["sha256"] != REFERENCE_SHA or ev.sha(cpu_release.OUT) != REFERENCE_SHA
            or current["validation_report_sha256"] != ev.sha(baseline_path)):
        raise ValueError("Incumbent file or validation has changed")
    baseline = json.loads(baseline_path.read_text())
    pool_200 = issued_pool()
    reports = {"pool": pool}
    for seed in (42, 666):
        name = f"{graph.tag(seed)}-{args.step}-source"
        reports[str(seed)] = json.loads((pair.HERE / f"{name}-metrics.json").read_text())
    vs_incumbent = {}
    vs_pool = {}
    for member, report in reports.items():
        if (report["validation_sha256"] != ev.DATA_SHA or report["parent_sha256"] != ev.PARENT_SHA
                or report["selected_weight"] not in ev.GRID):
            raise ValueError("Milestone candidate has a different reference recipe")
        vs_incumbent[member] = {w:report["waves"][w]["selected_ndcg"] - baseline["waves"][w]["vs_issued"]["ndcg"]
                                for w in ev.GROUPS}
        vs_pool[member] = {w:report["waves"][w]["selected_ndcg"] - pool_200[w] for w in ev.GROUPS}
    # Freeze one member using only chronological calibration, before screening
    # its two deltas. Stable dict order resolves exact calibration ties.
    chosen = max(reports, key=lambda name: reports[name]["waves"]["cal"]["selected_ndcg"])
    report = reports[chosen]
    passed = report["eligible"] and all(vs_incumbent[chosen][w] > 0 and vs_pool[chosen][w] > 0
                                         for w in ("early", "late"))
    card = dict(step=args.step, selected_on_calibration=chosen, weight=report["selected_weight"],
                reference_sha=REFERENCE_SHA, reference_metrics_sha=ev.sha(baseline_path), deltas=vs_incumbent,
                pool_200_sha=POOL_200_SHA, deltas_vs_200=vs_pool, eligible=bool(passed))
    out = pair.HERE / f"candidate-{args.step}.json"
    ev.write_report(out, card)
    if not passed:
        return
    if chosen == "pool":
        submission = report["release"]
    else:
        seed = int(chosen)
        test, proof = graph.predictions(seed, args.step, args, "test", "source")
        if proof["source_sha"] != report["graph_provenance"]["source_sha"]:
            raise ValueError("Validation and test inference used different weights")
        name = f"{graph.tag(seed)}-{args.step}-source"
        submission = ev.build_test(test, pair.HERE/f"submission-{name}.parquet", report["selected_weight"])
        submission["test_graph_provenance"] = proof
        report["release"] = submission
        ev.write_report(pair.HERE/f"{name}-metrics.json", report)
    if ev.sha(Path(submission["path"])) != submission["sha256"]:
        raise ValueError("Submission changed after building")
    card.update(release=submission, public=None)
    ev.write_report(out, card)
    print("Candidate vs issued pool/200", chosen, vs_pool[chosen], submission["path"], flush=True)
