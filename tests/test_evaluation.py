import csv

from multicam.evaluation import evaluate_tracks
from multicam.events import EventLog


def test_cross_camera_metrics_catch_false_merge_and_split(tmp_path):
    db = tmp_path / "events.db"
    with_db = EventLog(str(db))
    # Person A: cam1 track 1 and cam2 track 9, but gets two GIDs (false split)
    # Person B: cam3 track 2 gets same GID as Person A (false merge)
    for cam, local, gid in [('cam1', 1, 1), ('cam2', 9, 2), ('cam3', 2, 1)]:
        with_db.record(100, cam, local, gid, 'confirmed', 0.8, (0, 0, 1, 1))
    with_db.close()
    labels = tmp_path / 'labels.csv'
    with labels.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['camera_id', 'local_id', 'person_id'])
        writer.writerows([('cam1', 1, 'A'), ('cam2', 9, 'A'), ('cam3', 2, 'B')])
    result = evaluate_tracks(db, labels)
    assert result['false_merge_pairs'] == 1
    assert result['false_split_pairs'] == 1
    assert result['cross_camera_pairs'] == 3
    assert result['pairwise_recall'] == 0
    assert result['pairwise_precision'] == 0


def test_all_correct_cross_camera_pairwise_metrics(tmp_path):
    db = tmp_path / "events.db"
    logger = EventLog(str(db))
    logger.record(100, 'a', 1, 1, 'confirmed', .9, (0, 0, 1, 1))
    logger.record(110, 'b', 8, 1, 'confirmed', .9, (0, 0, 1, 1))
    logger.record(110, 'b', 9, 2, 'confirmed', .9, (0, 0, 1, 1))
    logger.close()
    labels = tmp_path / 'labels.csv'
    labels.write_text('camera_id,local_id,person_id\na,1,A\nb,8,A\nb,9,B\n')
    result = evaluate_tracks(db, labels)
    assert result['false_merge_pairs'] == result['false_split_pairs'] == 0
    assert result['pairwise_precision'] == result['pairwise_recall'] == 1.0
