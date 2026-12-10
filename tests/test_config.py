from dataclasses import replace
import pytest

from multicam.config import Settings, Source, Transition, load_settings


def test_8_cameras_allowed_and_nine_rejected():
    eight = tuple(Source(id=f"cam{i}", kind="file", uri=f"file{i}.mp4") for i in range(8))
    Settings(sources=eight).validate()
    with pytest.raises(ValueError, match="1 and 8"):
        Settings(sources=eight + (Source("cam8", "file", "extra.mp4"),)).validate()


def test_mixed_sources_and_invalid_duplicate():
    cameras = (Source("a", "rtsp", "rtsp://example"),
               Source("b", "webcam", 0), Source("c", "snapshot", "http://camera/shot.jpg"))
    Settings(sources=cameras).validate()
    with pytest.raises(ValueError, match="unique"):
        Settings(sources=cameras + (Source("a", "file", "x.mp4"),)).validate()


def test_relative_paths_and_transitions(tmp_path):
    path = tmp_path / "cameras.yaml"
    path.write_text('''
sources:
  - {id: entry, kind: file, uri: samples/entry.mp4}
  - {id: exit, kind: webcam, uri: 0}
transitions:
  - {source: entry, destination: exit, min_seconds: 3, max_seconds: 20}
reid_checkpoint: models/osnet.pth
''')
    cfg = load_settings(path)
    assert cfg.sources[0].uri == str(tmp_path / "samples" / "entry.mp4")
    assert cfg.reid_checkpoint == str(tmp_path / "models" / "osnet.pth")
    assert cfg.transitions[0].min_seconds == 3


def test_bad_topology_rejected():
    with pytest.raises(ValueError, match="Unknown/invalid"):
        Settings(sources=(Source("a", "file", "a.mp4"),),
                 transitions=(Transition("a", "missing", 1, 10),)).validate()
