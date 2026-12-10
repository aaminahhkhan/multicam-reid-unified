import numpy as np
from multicam.sources import LatestFrameBus, Packet


def pkt(cam, seq):
    return Packet(cam, np.zeros((2, 2, 3), dtype=np.uint8), float(seq), seq, 8.0)


def test_latest_frame_bus_keeps_one_frame_per_camera():
    b = LatestFrameBus()
    b.publish(pkt('c1', 1))
    b.publish(pkt('c1', 2))
    b.publish(pkt('c2', 1))
    result = b.take(8, 0)
    assert {(x.camera_id, x.sequence) for x in result} == {('c1', 2), ('c2', 1)}
    assert b.dropped == {'c1': 1}


def test_batch_limited():
    b = LatestFrameBus()
    for i in range(8):
        b.publish(pkt(f'c{i}', i))
    assert len(b.take(3, 0)) == 3
    assert len(b.take(8, 0)) == 5
