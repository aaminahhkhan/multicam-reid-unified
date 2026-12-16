"""Evaluate cross-camera matching after manually labeling consenting tracklets.

Usage:
    python tools/evaluate_tracks.py --db outputs/events.db --labels my_labels.csv

CSV columns: camera_id,local_id,person_id
    entrance,1,volunteer_A
    hallway,8,volunteer_A
    entrance,2,volunteer_B

Assign the SAME person_id to the same consenting person across camera views.
"""
import argparse
import json
from multicam.evaluation import evaluate_tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="SQLite observations database")
    parser.add_argument("--labels", required=True, help="Hand-labeled tracklets CSV")
    args = parser.parse_args()
    print(json.dumps(evaluate_tracks(args.db, args.labels), indent=2))
    print("Note: pairwise tracklet metrics are NOT frame-level IDF1/HOTA.")


if __name__ == "__main__":
    main()
