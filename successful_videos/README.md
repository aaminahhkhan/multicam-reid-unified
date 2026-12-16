# Successful result videos

Each video shows the cameras side by side. A green box with `G<number>` is a
global ID: the same number in every camera means the system linked the same
person across cameras. A yellow `L<number>?` box is a person who is still
waiting for a global ID.

| Video | Cameras | Result |
| --- | --- | --- |
| [room-4-cameras.mp4](room-4-cameras.mp4) | 4 | Both people keep one ID in all four cameras; 0 wrong merges. |
| [room-4-cameras-floor.mp4](room-4-cameras-floor.mp4) | 4 | Same room, first 25 seconds, with the floor-calibrated matcher: both people keep one ID (G1 and G2) in all four cameras; 0 splits and 0 wrong merges over 47 labelled points (see [`four_camera_test/BENCHMARK.md`](../four_camera_test/BENCHMARK.md)). |
| [walking-3-cameras.mp4](walking-3-cameras.mp4) | 3 | Three people (two in the same clothes) end with one ID each in all three cameras; 0 wrong merges. |
| [bus-stop-2-cameras.mp4](bus-stop-2-cameras.mp4) | 2 | Unseen security footage, 3 minutes: the man in red and the woman in the grey beanie keep one ID in both cameras, also when one is hidden behind a pillar; 0 wrong merges. |

More verified replays (three-camera CITIC recordings) are in
[`verified-replays/`](../verified-replays/README.md).

Scores for these clips are in
[`four_camera_test/NEW_SCENES.md`](../four_camera_test/NEW_SCENES.md).

## Video sources

- Room: EPFL multi-camera pedestrian dataset ("lab" sequence), EPFL CVLab.
- Walking: recorded by the project team with three phones.
- Bus stop: MEVA dataset (Multiview Extended Video with Activities), cameras
  G505 and G506, released under CC BY 4.0. Kitware and IARPA,
  [arXiv:2012.00914](https://arxiv.org/abs/2012.00914). This video adds tracking
  boxes and labels to a 3-minute excerpt.
