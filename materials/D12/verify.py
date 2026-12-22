"""Recalculate inter-rater agreement and five test scores using Python 3.11+."""

import csv
import json
import math
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent


def check(ok, description):
    if not ok:
        raise ValueError(description)


def read_csv(name, expected_rows):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by_id = {row["id"]: row for row in rows}
    check(len(by_id) == len(rows) == expected_rows, f"{name}: count or duplicate ID")
    return by_id


def binary(value):
    check(value in ("0", "1"), "Nonbinary label or prediction")
    return int(value)


def agreement(rows, ref):
    n = len(rows)
    counts = Counter((binary(r["a"]), binary(r["b"])) for r in rows)
    matrix = [[counts[a, b] for b in (0, 1)] for a in (0, 1)]
    votes_a = {str(a): sum(matrix[a]) for a in (0, 1)}
    votes_b = {str(b): sum(row[b] for row in matrix) for b in (0, 1)}
    equal = counts[0, 0] + counts[1, 1]
    expected = sum(votes_a[k] * votes_b[k] for k in votes_a) / n**2
    kappa = (equal / n - expected) / (1 - expected)
    check(n == ref["n"] and equal == ref["agreements"], "Agreement counts")
    check(n - equal == ref["disagreements"], "Disagreement counts")
    check(matrix == ref["contingency_rows_A_cols_B_order_0_1"], "Contingency table")
    check(votes_a == ref["reviewer_a_counts"] and votes_b == ref["reviewer_b_counts"],
          "Reviewer marginals")
    check(math.isclose(expected, ref["kappa_expected_agreement"]), "Chance agreement")
    check(math.isclose(equal / n, ref["agreement_fraction"]), "Raw agreement")
    check(math.isclose(kappa, ref["cohen_kappa"]), "Cohen kappa")
    return f"{equal}/{n} ({equal/n:.2%}), kappa={kappa:.6f}"


def model_predictions(row):
    # Check that precomputed margins equal class-1 minus class-0 logits.
    margins = []
    for prefix in ("x_ab", "m_ab", "x_ba", "m_ba"):
        delta = float(row[prefix + "_logit1"]) - float(row[prefix + "_logit0"])
        check(math.isfinite(delta) and delta == float(row[prefix]), "Logit margin")
        margins.append(delta)
    x, m, xb, mb = margins
    mean, sym = (x + m) / 2, (x + m + xb + mb) / 4
    check(mean == float(row["mean_margin"]) and sym == float(row["sym_margin"]),
          "Ensemble margins")
    scores = dict(xlmr=x, mbert=m, mean=mean, sym=sym, xlmr_reverse=xb,
                  mbert_reverse=mb, mean_reverse=(xb + mb) / 2,
                  xlmr_sym=(x + xb) / 2, mbert_sym=(m + mb) / 2)
    predictions = {key: int(value > 0) for key, value in scores.items()}
    check(all(binary(row[k]) == v for k, v in predictions.items()), "Model decisions")
    return predictions


def main():
    labels = read_csv("labels_48.csv", 48)
    models = read_csv("model_outputs_48.csv", 48)
    test = read_csv("test_predictions_32.csv", 32)
    similarities = read_csv("tfidf_scores_47.csv", 47)
    ref = json.loads((HERE / "metrics.json").read_bytes())
    raw = json.loads((HERE / "agreement.json").read_bytes())
    check(labels.keys() == models.keys(), "Model output IDs")
    check(set(test) == {i for i, r in labels.items() if r["split"] == "test"}, "Test IDs")
    groups = {s: {r["group_id"] for r in labels.values() if r["split"] == s}
              for s in ("test", "calibration")}
    check(len(groups["test"]) == ref["test_groups"] == 8, "Test groups")
    check(len(groups["calibration"]) == 4 and groups["test"].isdisjoint(groups["calibration"]),
          "Calibration groups")
    check(set(Counter(r["group_id"] for r in labels.values()).values()) == {4}, "Group sizes")
    for key in ("all", "calibration", "test"):
        rows = [r for r in labels.values() if key == "all" or key == r["split"]]
        print(f"Agreement ({key}): {agreement(rows, raw[key])}")

    final, predictions = {}, {}
    for i, r in labels.items():
        check(all(r[k] == models[i][k] for k in ("split", "group_id")), "Group or split")
        predictions[i] = model_predictions(models[i])
        if r["a"] == r["b"]:
            check(r["basis"] == "two_reviewers_agree" and r["final_label"] == r["a"],
                  "Agreed label")
        elif r["final_label"] == "exclude":
            check(r["basis"] == "excluded" and r["split"] == "calibration", "Exclusion")
            continue
        else:
            check(r["basis"] == "adjudicated", "Adjudicated label")
        final[i] = binary(r["final_label"])

    check(final.keys() == similarities.keys(), "TF-IDF input IDs")
    calibration = sorted(set(final) - set(test))
    check(len(calibration) == ref["calibration_rows"] == 15, "Calibration size")
    check(len(test) == ref["test_rows"] == 32, "Test size")
    cosine = {i: float(r["cosine"]) for i, r in similarities.items()}
    check(all(0 <= x <= 1 for x in cosine.values()), "Cosine range")
    observed = {cosine[i] for i in calibration}
    candidates = {0.0, *observed, math.nextafter(max(observed), math.inf)}

    def quality(t):
        correct = sum(int(cosine[i] >= t) == final[i] for i in calibration)
        return correct, t  # Largest threshold breaks ties.

    threshold = max(candidates, key=quality)
    check(threshold == ref["threshold"], "TF-IDF threshold")
    print(f"TF-IDF threshold: {threshold}")
    for i, r in test.items():
        check(final[i] == binary(r["label"]) and labels[i]["basis"] == r["basis"],
              "Final test label")
        predictions[i]["tfidf"] = int(cosine[i] >= threshold)

    for method in ("tfidf", "mbert", "xlmr", "mean", "sym"):
        check(all(predictions[i][method] == binary(r[method]) for i, r in test.items()),
              f"{method}: test predictions")
        counts = Counter((final[i], predictions[i][method]) for i in test)
        n, correct = len(test), counts[0, 0] + counts[1, 1]
        measured = dict(n=n, correct=correct, accuracy_pct=100 * correct / n,
                        tn=counts[0, 0], fp=counts[0, 1], fn=counts[1, 0], tp=counts[1, 1])
        check(measured == ref["scores"][method], f"{method}: scores")
        print(f"{method}: {correct}/{n} ({100*correct/n:.3f}%)")


if __name__ == "__main__":
    main()
