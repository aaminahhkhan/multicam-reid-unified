# Verified three-camera replays

Each combined video shows HallWide, HallSeg, and PF from left to right. The run manifest records the source hashes, checkpoint results, and decoded frame counts. The audits distinguish tracked detections from interpolated boxes and cover the labeled checkpoints listed in each report.

The videos adapt the **CITIC-MTMC dataset** by Ángel Carro-Lagoa, Valentín Barral, Miguel González-López, Carlos J. Escudero, and Luis Castedo. This project adds tracking overlays and combines three synchronized views. The replay videos are shared under the source dataset's [CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/). [Dataset record](https://doi.org/10.5281/zenodo.17512043)

## Capture 3 PF

The combined video passed 28 labeled checks, including the previously missed return split at 150.40 s and 152.80 s. The checks included 26 tracked detections and two interpolated boxes. Both volunteers kept their IDs across the audited points. The combined video fully decoded through 2,047 frames. [Video](capture-3-pf/three-camera.mp4) · [Audit](capture-3-pf/checkpoint-audit.csv) · [Manifest](capture-3-pf/manifest.json)

## Capture 1 PF

All 15 labeled checks were tracked detections. Both volunteers kept separate, consistent IDs at the audited points. HallWide, HallSeg, PF, and the combined video each fully decoded through 2,159 frames. [Video](capture-1-pf/three-camera.mp4) · [Audit](capture-1-pf/checkpoint-audit.csv) · [Manifest](capture-1-pf/manifest.json)
