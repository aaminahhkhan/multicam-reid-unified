# Long-term vision: the "Smart Hallway" system

This is where the project is going after the core multi-camera tracking and
re-identification is accurate. It follows our supervisor's idea.

## The problem it solves

A university department has many hallway cameras, but today a person has to watch
every screen by hand. When something matters (a student is missing, someone needs
help, the building must be emptied in an emergency), finding one person across
many cameras takes a long time.

The system turns many cameras into **one story per person**: pick a person once,
and see only that person's path across every camera, on a timeline and (later) on
a floor map.

Realistic uses (all with consent and approval, see "Privacy and safety" below):

- **Find a person who needs help quickly**, for example a student with a cognitive
  disability or memory problem who has **opted in** and is lost or confused in the
  building.
- **Emergency support**: during an evacuation, show which hallways still have people
  (counts, not names).
- **Incident review**: after a reported incident, an authorised staff member reviews
  one person's path, and every search is logged.
- **Better, more accessible buildings (anonymous)**: see crowded or blocked routes,
  for example routes wheelchair users must take.

## Features

**Rule: no feature is built on top of shaky accuracy.** The features below start
only after cross-camera tracking passes its accuracy targets (0 wrong merges).

| # | Feature | What the user sees | When |
| --- | --- | --- | --- |
| F1 | **Focus mode ("follow one person")** | Click a person in any camera. Every camera now shows only that person; everyone else is blurred or greyed out. | First |
| F2 | **Cross-camera trail** | A trail line is drawn behind the person in each camera. When they leave one camera, the view jumps to the next camera they appear in, with a "came from camera 2, 8 s ago" note. | First |
| F3 | **Timeline and search** | A bar showing every sighting of that person (camera, time, thumbnail). Click to jump there. Search by time, camera, or by clicking a photo crop ("find this person"). | First |
| F4 | **Confidence and human check** | Each link says "likely same person" or "unsure". The operator can confirm or reject. Rejected links are saved and become training data. | First |
| F5 | **Registered student details (opt-in only)** | For students who **enrolled themselves** with consent, a confirmed match can show a small card (name, programme, photo they gave) and an "Open portal" button. Unknown people never get details. The FYP demo uses a **mock portal** with team members and volunteers, not the real university system. | First (mock); real portal only with university approval |
| F6 | **Alerts** | Camera offline; someone in a restricted zone after hours; an opted-in student leaves an agreed safe area. Alerts never act by themselves; a person decides. | First |
| F7 | **Floor-plan map** | The building map with each camera marked. The selected person is a moving dot with a path line; past positions fade. Optional anonymous heatmap. | Later |
| F8 | **Building-wide tracking** | Track through rooms, doors and floors using the building's map (camera layout and door graph). | Later |
| F9 | **Attribute search** | "Person in a red jacket with a backpack". | Later (stretch) |
| F10 | **Edge boxes** | A small GPU computer per hallway runs detection near the cameras; only results go to the server. | Later (stretch) |

**What we will not build:** face recognition of the public, emotion detection, or
automatic punishment or decisions about people. (For example, the EU AI Act has
banned systems that infer emotions in education since 2 February 2025;
[Bundesnetzagentur summary](https://bundesnetzagentur.de/EN/Areas/Digitalisation/AI/08_ProhibitedPractices/start.html).
Local laws and university policy must also be checked.)

## Map datasets for the later features

| Dataset | Why it fits | Notes |
| --- | --- | --- |
| [WiseNET](https://pmc.ncbi.nlm.nih.gov/articles/PMC6838453) | **Indoor building hallways**, 6 cameras on one floor, includes the building's **IFC/BIM model** (the map), camera calibration, person boxes with IDs, and "which space is the person in" labels. People signed informed consent. CC BY 4.0. [Download (4TU)](https://doi.org/10.4121/uuid:c1fb5962-e939-4c51-bfd5-eac6f2935d44) | Best match for the Smart Hallway idea |
| [MMPTRACK](https://arxiv.org/abs/2111.15157) | 23 calibrated cameras in 5 indoor settings (lobby, office, retail, cafe, industry), about 9.6 hours, top-down 3D ground truth | Large; check licence |
| [EPFL](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/) and [WILDTRACK](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) | Ground-plane calibration (floor coordinates) | EPFL is already used in this repo |
| Our own department | Floor plan from the university plan; taped points with measured positions; one homography per camera into map coordinates | Needs approval |

## Accessibility and human-computer interaction

The people using this screen may be staff with different abilities, under stress. So:

- Follow **WCAG 2.2 level AA** ([W3C](https://www.w3.org/TR/WCAG22/)): full keyboard
  use, screen-reader labels, good contrast, text that can be enlarged.
- Trails and IDs use **colour plus shape plus a text label**, never colour alone
  (colour-blind safe).
- **Low mental load**: one main task per screen, big clear buttons, plain words
  ("Unsure: please check"), no flashing.
- Optional sound cue for alerts, always with a visible text version.
- **User study**: at least 5 people do set tasks (for example "find where person X
  went after camera 2"). Measure task time, mistakes, and the System Usability Scale
  (SUS). Include at least one participant who uses assistive technology, if they agree.

## Privacy and safety (needed before any real use)

- **Ethics approval** from the university and the department before using real
  students' video. Signs in hallways.
- **Opt-in only** for linking a track to a student's name or portal. Students can
  withdraw at any time.
- **Blur everyone else** in focus mode and in every export.
- **Roles and log-in**: admin, authorised staff, viewer. Only authorised staff can use
  focus mode or open student details.
- **Audit log**: every search, selection and details view is recorded (who, when,
  which camera and time, and a typed reason). Normal users cannot edit the log.
- **Retention**: video and tracks are deleted automatically after a fixed time (for
  example 7 days), unless kept for a logged incident.
- **Human in the loop**: the system suggests; a person confirms. Confidence is always
  shown.
- **Data minimisation**: store tracks and small crops, not full video, where possible.
