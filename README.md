# Public Safety AI: Real-Time Missing Person Facial Recognition

A local, webcam-based demo that matches faces seen on a simulated CCTV feed
against a registry of enrolled missing persons, using face-embedding
similarity search.

## Architecture

```
missing_person_ai/
├── app.py          # Streamlit frontend: registry UI, live feed, alerts
├── registry.py      # Registry Module: enroll people, store embeddings as JSON
├── pipeline.py       # Processing Pipeline: detect, embed, match, draw boxes
├── utils.py           # Shared math helpers (cosine/euclidean distance, etc.)
├── requirements.txt
└── data/
    ├── registry.json  # local "database" (created automatically)
    └── faces/         # stored enrollment photos (created automatically)
```

**Registry Module (`registry.py`)** — Turns an uploaded photo into a
512-dimensional embedding vector (via DeepFace's `Facenet512` model) and
stores it, along with the person's name and emergency contact number, in a
local JSON file. No cloud calls, no external database.

**Processing Pipeline (`pipeline.py`)** — For every camera frame: runs a
fast Haar Cascade detector (every frame, so boxes stay smooth), and every
`N`th frame runs the deep embedding model on each detected face, then
compares that embedding against every enrolled embedding using cosine (or
Euclidean) distance. If the closest distance is below the threshold, it's
a match.

**Streamlit Frontend (`app.py`)** — Sidebar for enrolling people and tuning
detection settings; main panel shows the live annotated feed and a running
notification log of flagged matches.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows PowerShell, this avoids activating the wrong Python environment:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

Do not use `streamlit run app.py` by itself on this computer: that command
selects the global Python installation, which does not contain the required
OpenCV Haar Cascade data files.

The registry data is stored beside `registry.py`, so the app can also be
launched from a different working directory without losing access to its
enrolled-person records.

The project intentionally uses OpenCV 4.x because the live detector relies
on its Haar Cascade API.

First run will download DeepFace's pretrained model weights automatically
(requires an internet connection once; cached afterward).

## Using the demo

1. In the sidebar, upload a clear front-facing photo of a "missing person,"
   enter a name and contact number, click **Enroll**.
2. Click **Start Camera**. Look into your webcam — your face is treated as
   a live CCTV detection.
3. If you enrolled your own photo, your bounding box turns **RED** with
   your name once the system finds a match; your name and timestamp appear
   in the Live Notification Center below. Anyone else in frame stays
   **GREEN** / "Unknown."
4. Tune the **match threshold** slider live to see the precision/recall
   trade-off discussed below.

## The math, in one paragraph

Every face is mapped to a point in high-dimensional space by the embedding
model, such that photos of the *same* person land close together and
photos of *different* people land far apart. "Close" is measured with
cosine distance (angle between vectors) or Euclidean distance (straight-line
distance). We pick a threshold: if the nearest enrolled face is closer than
the threshold, we call it a match. Lower thresholds reduce false alarms but
risk missing real matches under bad lighting or extreme angles; higher
thresholds catch more real matches but risk falsely flagging the wrong
person — a serious concern in any public-safety deployment.

## Performance notes

- Face **detection** (Haar Cascade) runs every frame — cheap, keeps boxes
  smooth.
- Face **embedding extraction** (DeepFace) runs every `N`th frame (default
  3) — expensive, so we amortize its cost. Between embedding cycles, the
  last known label is reused for on-screen continuity.
- All camera and model failures are wrapped in `try/except` so a bad frame,
  disconnected webcam, or a face moving out of bounds never crashes the
  live presentation.

## Responsible-use note

This is a local, consent-based classroom demo run against your own webcam.
Any real deployment of facial recognition against CCTV footage of the
public raises significant legal and privacy considerations (data retention,
consent, oversight, bias/accuracy across demographics) that are outside the
scope of this demo but worth a mention if your professor asks about
real-world deployment.
