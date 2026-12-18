# SPDX-License-Identifier: MIT
"""Score matched text-to-duplex conversion runs from per-question grades."""

import argparse
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import mean

SUITES = ("bba", "mmsu", "gpqa", "ifeval")
SPOKEN_FLOOR = Fraction(87, 100)
SPOKEN_TARGET = Fraction(95, 100)


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def read_run(path, modalities):
    run = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object, parse_float=Decimal)
    if not isinstance(run, dict) or run.get("modality") not in modalities:
        raise ValueError(f"{path}: modality must be one of {', '.join(modalities)}")
    suites = run.get("suites")
    if not isinstance(suites, dict) or set(suites) != set(SUITES):
        raise ValueError(f"{path}: expected exactly {', '.join(SUITES)}")
    for suite, grades in suites.items():
        if not isinstance(grades, dict) or not grades:
            raise ValueError(f"{path}: {suite} must map question IDs to grades")
        for question, grade in grades.items():
            if not question or type(grade) not in (int, Decimal) or not 0 <= grade <= 1:
                raise ValueError(f"{path}: invalid question ID or grade in {suite}/{question}")
            if grade and not float(grade):
                raise ValueError(f"{path}: grade too small to report in {suite}/{question}")
    return run


def mean_grade(grades):
    # CLI grades have exact decimal values. Keep direct callers with floats consistent.
    return mean(Fraction(str(g)) if isinstance(g, float) else Fraction(g) for g in grades.values())


def score(base, candidate):
    suites = {}
    ratios = []
    for suite in SUITES:
        base_grades = base["suites"][suite]
        candidate_grades = candidate["suites"][suite]
        if base_grades.keys() != candidate_grades.keys():
            raise ValueError(f"{suite}: question IDs differ between the baseline and candidate")
        # Sum the validated decimal grades exactly; round only for JSON output.
        base_score = mean_grade(base_grades)
        if base_score == 0:
            raise ValueError(f"{suite}: text baseline is zero, so retention is undefined")
        candidate_score = mean_grade(candidate_grades)
        ratio = candidate_score / base_score
        ratios.append(ratio)
        suites[suite] = {
            "questions": len(base_grades),
            "baseline": float(base_score),
            "candidate": float(candidate_score),
            "retention": float(ratio),
        }
    retention = mean(ratios)
    modality = candidate["modality"]
    return {
        "candidate_modality": modality,
        "retention": float(retention),
        "spoken_floor_met": retention >= SPOKEN_FLOOR if modality == "transcript" else None,
        "spoken_target_met": retention >= SPOKEN_TARGET if modality == "transcript" else None,
        "suites": suites,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=('Input schema: {"modality": "...", "suites": '
                '{"bba": {"question-id": 1}, "mmsu": {...}, '
                '"gpqa": {...}, "ifeval": {...}}}. Use written for the baseline '
                'and transcript or inner-monologue for the candidate. '
                'Use the same questions and grading protocol in both files.'),
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        base = read_run(args.baseline, ("written",))
        candidate = read_run(args.candidate, ("transcript", "inner-monologue"))
        print(json.dumps(score(base, candidate), indent=2, allow_nan=False))
    except (ArithmeticError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
