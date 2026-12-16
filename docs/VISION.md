# Long-term vision: the "Smart Hallway" system

This is where the project is going after the core multi-camera tracking and
re-identification is accurate. It follows our supervisor's idea.

**The product goal:** pick one student and follow only that person across all
department cameras, with a trail, a timeline, (opt-in) student details, and later a
floor map. **Accuracy comes first**: product features start only after cross-camera
tracking is accurate; the map comes later still.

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

## How the tracking features work (F1 to F4)

**Focus mode (F1).** The operator clicks a person in any camera, or gives a photo
crop ("find this person"). The system looks up that person's global ID and filters
every camera to show only that ID; everyone else is blurred or greyed out, on screen
and in every exported video.

**Cross-camera trail (F2).** Each camera draws a trail line behind the selected
person. When the person leaves one camera, the system uses the cross-camera links
(and the camera layout with measured walk times) to find the **next camera** they
appear in, jumps the view there, and shows a note such as "came from camera 2,
8 s ago".

**Timeline and search (F3).** Every sighting of the person is stored as (camera,
time, box, small thumbnail). The timeline shows them in order; clicking one jumps
the video there. Search works by time, by camera, or by a photo crop.

**Confidence and human check (F4).** Every link carries a confidence ("likely same
person" or "unsure"). The operator confirms or rejects it. Rejected links are saved
and later turned into training pairs, so the ReID model learns from its mistakes.

## How the map and building-wide tracking work (F7 and F8)

**Camera-to-map projection.** Each camera gets a floor homography: at least 4
floor points with measured positions (tape marks in metres, or points from the
building plan), solved with OpenCV `findHomography` and checked with extra points
(target error under 15 cm indoors). A person's foot point (bottom centre of the box)
is projected through it onto the floor plan. Boxes cut off at the bottom are
flagged, because their feet are not visible. The repo already does this for the
EPFL clips (`four_camera_test/*-floor-homographies.json`).

**Floor-plan map (F7).** The building map is loaded (our own department's plan, or
WiseNET's IFC/BIM building model) and every camera is placed on it. The selected
person is shown as a moving dot with a path line; past positions fade out. An
optional heatmap shows busy or blocked areas, **anonymously** (counts, not names).
The map, the camera views and the timeline stay in step.

**Building-wide tracking (F8).** The building is turned into a **space and door
graph** (rooms, hallways and the doors between them) from the building plan. A
person can only move between spaces that are connected by a door, and only as fast
as a person can walk. This rules out impossible jumps and helps link people across
cameras that do not overlap, through rooms, doors and floors.

**Map targets.**
- Position on the map within **0.5 m** (median) on the EPFL and WILDTRACK
  ground-plane labels.
- On WiseNET, the "which space is the person in" sequence is correct for **at least
  90%** of labelled tracks, with **0 wrong merges**.
- The map view passes the same accessibility checks as the rest of the screen.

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

General rules for all recordings:

- Written consent from everyone recorded: tell them what, why, how long, and how to
  be removed.
- Global IDs are numbers, never names (except opted-in students in F5).
- Raw videos stay private; own recordings are deleted after the project unless
  agreed.
- No testing on the public.
- Dataset licences are respected (for example CITIC is CC BY-NC-SA 4.0,
  non-commercial).
- The report states clearly: research prototype, can make mistakes, not for
  decisions about real people.

## How it will be built

### Stage 1: Smart Hallway features (after tracking is accurate)

- **Backend:** focus mode (select a person, query by photo, filter all cameras),
  trail and next-camera data, timeline and search API, confidence values, store for
  human-check feedback, audit log, roles, automatic deletion, opt-in enrolment rules,
  alerts engine.
- **Screen:** focus mode with blur, trail drawing and camera jump, timeline, mock
  student registry and portal card, log-in screen, alerts screen, accessibility
  (WCAG 2.2 AA), user study with SUS.
- **Together:** ethics approval request with the supervisor, demo script, report
  chapter "Product and HCI".

**Stage 1 is done when:**
- Focus mode finds **at least 95%** of the selected person's sightings on the
  labelled test clips, with **0 sightings of a wrong person**.
- The "next camera" is correct for **at least 95%** of labelled camera-to-camera moves.
- **100 of 100** test searches are in the audit log with user, time and reason, and a
  normal user cannot edit the log.
- A test with a fake clock shows old data is deleted after the time limit.
- Human-check answers are saved and can be turned into training pairs.
- A test proves a person who is **not enrolled** can never be linked to student details.
- Focus mode, trail, camera jump and timeline work on 3 clips (demo recorded).
- In exported focus-mode video, **100%** of other labelled people are blurred.
- The mock portal works only for enrolled volunteers, and a details card needs a
  confirmed match.
- A viewer account cannot open focus mode or student details.
- An automated accessibility check (for example axe) shows **0 serious or critical
  issues**, a keyboard-only walk-through passes, and trails pass a colour-blind check.
- User study: **at least 5 users**, average **SUS at least 70**, task success **at
  least 90%**.

### Stage 2 (later): floor map and building-wide tracking

- Download WiseNET (and MMPTRACK if the licence allows).
- Camera-to-map projection; space and door graph from the building plan; scoring
  on WiseNET.
- Map view: dot, path, fading history, optional anonymous heatmap; load the floor
  plan and place the cameras; accessibility checks.
- If the department agrees, a small real test in our own hallway with volunteers.

**Stage 2 is done when** the map targets above are met, the floor plan (our own
department's or WiseNET's) is loaded with every camera placed correctly, and the
map view shows the selected person's dot and path in step with the camera views
and timeline.

### Week by week

| Week | Backend (matching side) | Screen (user interface side) | Together |
| --- | --- | --- | --- |
| 16 | Focus-mode backend; trail and next-camera data | Focus-mode screen with blur; trail drawing | Ask the supervisor and university for ethics approval |
| 17 | Timeline and search API; confidence and human-check feedback | Timeline screen; camera jump; mock student registry | Enrol volunteers (with consent) for the mock portal |
| 18 | Audit log, roles, automatic deletion, opt-in rules, alerts engine | Log-in screen, alerts screen, accessibility fixes | Demo script |
| 19 | Fixes; report section | User study (at least 5 users, SUS); fixes | Stage 1 done |
| 20 to 23 (later) | WiseNET download; map projection; door graph; scoring | Map view; floor plan; accessibility | Stage 2 done |

## Questions to be ready for in the viva

- What real problem does focus mode solve, and how do you stop it being misused
  (opt-in, roles, audit log, blur)?
- How did you make the interface usable for people with disabilities, and what did
  the user study show?

## Risks for the product

| Risk | What we do |
| --- | --- |
| Features used for surveillance without consent | Opt-in only, roles, audit log, blur, automatic deletion, ethics approval first |
| No approval for real department cameras | Demo on datasets (WiseNET, EPFL) and volunteer recordings with a mock portal |
| Running out of time | The floor map (Stage 2) comes later and can be cut |
