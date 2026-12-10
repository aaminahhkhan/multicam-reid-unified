"""Compare a saved CITIC Capture 1 timeline with manually reviewed checkpoints."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path


REFERENCE = Path(__file__).resolve().parents[1] / "reports" / "citic-capture1-reference.csv"


def audit(timeline, reference):
    observations = defaultdict(list)
    with timeline.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            observations[row["seconds"], row["camera"]].append(row)
    id_by_person = defaultdict(set)
    person_by_id = defaultdict(set)
    counts = dict(assigned=0, missed=0, unassigned=0, ambiguous=0)
    matches = []
    with reference.open(newline="", encoding="utf-8") as stream:
        for point in csv.DictReader(stream):
            seconds, camera, volunteer = (point[key] for key in ("seconds", "camera", "volunteer"))
            x, y = float(point["x"]), float(point["y"])
            hits = [row for row in observations[seconds, camera]
                    if float(row["left"]) <= x <= float(row["right"])
                    and float(row["top"]) <= y <= float(row["bottom"])]
            matches.append((seconds, camera, volunteer, hits))
    # Two reference points falling inside the same box cannot establish an ID merge.
    claims = Counter(id(hits[0]) for _, _, _, hits in matches if len(hits) == 1)
    for seconds, camera, volunteer, hits in matches:
        if not hits:
            outcome = "missed"
        elif len(hits) > 1 or claims[id(hits[0])] > 1:
            outcome = "ambiguous"
        elif not hits[0]["global_id"]:
            outcome = "unassigned"
        else:
            outcome = "assigned"
            label = f"G{int(hits[0]['global_id']):04d}"
            id_by_person[volunteer].add(label)
            person_by_id[label].add(volunteer)
        counts[outcome] += 1
        print(f"{seconds:>6} s {camera:8} volunteer {volunteer} "
              f"{label if outcome == 'assigned' else outcome}")
    splits = {person: sorted(ids) for person, ids in id_by_person.items() if len(ids) > 1}
    merges = {label: sorted(people) for label, people in person_by_id.items() if len(people) > 1}
    print(f"Checkpoints: {sum(counts.values())} | " +
          " | ".join(f"{name}: {count}" for name, count in counts.items()))
    print(f"Volunteers with split IDs: {splits or 'none'}")
    print(f"IDs assigned to multiple volunteers: {merges or 'none'}")
    return counts, splits, merges


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--require-pass", action="store_true",
                        help="Exit with an error if any labeled checkpoint fails")
    args = parser.parse_args()
    counts, splits, merges = audit(args.timeline, args.reference)
    if args.require_pass and (not counts["assigned"] or splits or merges
                              or counts["missed"] or counts["unassigned"] or counts["ambiguous"]):
        raise SystemExit(1)
