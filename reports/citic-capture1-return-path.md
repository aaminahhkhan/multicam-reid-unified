# CITIC Capture 1 return path and live-test handoff

The replay used all three synchronized views at five analyzed frames per second. It saved 864 frames per camera and sampled the final frame set at 172.6 s. The local run took 133.5 seconds including export verification. All 22 automated tests passed.

Volunteer 1 retained G0003 from Passageway at 83.8 s through both Hall views at 137.2 s. Before the change, the Hall return received G0006. Volunteer 2 kept G0002 from Hall to Passageway at 81.2 s. The 15 labeled checkpoints contained 14 assigned observations, one missed box, and zero IDs shared by the two volunteers. Both volunteers still had other splits. See [checkpoint audit](citic-capture1-return-path.txt).

The Capture 1 replay preset uses a 30-second minimum travel time and a 0.61 appearance threshold for Passageway-to-Hall routes. The original forward settings and the default live settings remain in effect. The preset is based on this recording and needs validation on other routes and recordings.

Run from the repository root with its Python environment and installed package:

    python tools/replay_citic_return.py

Use the saved folder printed by the command. The verified run's three annotated videos and full timeline are on D: under outputs/citic-handoff/saved/CITIC-20261210-182806-7ezpuu7k.

## Chuchu's live validation

Run only Hall Camera 1, Hall Camera 2, and Passageway using synchronized authorized feeds and consenting volunteers. Test Passageway-to-Hall and Hall-to-Passageway, a two-person overlap crossing, and a brief disappearance followed by re-entry. Measure the actual travel times before configuring the live route. Record the tested commit, camera names, timestamps, expected and displayed anonymous IDs, missed boxes, and analyzed frames per second. Do not put stream credentials in the repository.
