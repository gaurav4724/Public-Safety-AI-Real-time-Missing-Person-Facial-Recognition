"""
app.py
------
Streamlit Frontend (per architecture spec).

This is the only file you run:  streamlit run app.py

It wires together:
    - registry.py  (enroll / list / delete missing persons)
    - pipeline.py  (per-frame face detection + matching)

into an interactive dashboard with three regions:
    1. Sidebar          -> Registry Module UI (enroll a missing person)
    2. Main / top        -> CCTV Simulation UI (live webcam feed w/ boxes)
    3. Main / bottom      -> Live Notification Center (match alerts)

NOTE ON THE "LIVE VIDEO" PATTERN
---------------------------------
Streamlit re-runs the whole script top-to-bottom on every interaction.
There is no native "infinite while loop with a live video frame" widget,
so we use the standard community pattern for this:

    - The camera (cv2.VideoCapture) and the FaceMatcher are created once
      and stored in st.session_state so they persist across reruns.
    - While st.session_state.running is True, we grab ONE frame, process
      it, render it into a placeholder, then explicitly call st.rerun()
      to loop back to the top of the script and grab the next frame.
    - Clicking "Stop Camera" sets running = False; because Streamlit
      widgets are only processed at the start of a script run, the next
      rerun triggered by that click sees running == False and the loop
      simply doesn't restart -- which is what releases the camera.
"""

import os
import time
import tempfile
from pathlib import Path

import streamlit as st

# --------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------- #
st.set_page_config(
    page_title="Public Safety AI — Missing Person Recognition",
    page_icon="🛡️",
    layout="wide",
)

try:
    import cv2
    from registry import FaceRegistry
    from pipeline import FaceMatcher
except (ImportError, OSError) as exc:
    st.error(f"Unable to load the facial-recognition dependencies: {exc}")
    st.code(".\\venv\\Scripts\\python.exe -m pip install -r requirements.txt")
    st.stop()

haar_cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
if not haar_cascade_path.is_file():
    st.error("OpenCV's Haar Cascade data files are missing from the active Python environment.")
    st.code(".\\venv\\Scripts\\python.exe -m streamlit run app.py")
    st.stop()

st.title("🛡️ Public Safety AI: Real-Time Missing Person Facial Recognition")
st.caption(
    "Local demo: simulates a CCTV feed using your webcam. Faces are matched "
    "in real time against a locally-enrolled registry of missing persons. "
    "No data leaves this machine."
)

# --------------------------------------------------------------------- #
# Session state initialization (persists across reruns)
# --------------------------------------------------------------------- #
if "registry" not in st.session_state:
    st.session_state.registry = FaceRegistry()

if "running" not in st.session_state:
    st.session_state.running = False

if "cap" not in st.session_state:
    st.session_state.cap = None

if "matcher" not in st.session_state:
    st.session_state.matcher = None

if "alerts" not in st.session_state:
    st.session_state.alerts = []   # list of dicts: name, contact, distance, time

if "last_alert_time" not in st.session_state:
    st.session_state.last_alert_time = {}  # name -> unix timestamp, for cooldown

ALERT_COOLDOWN_SECONDS = 8  # avoid spamming the notification center every frame


# ======================================================================= #
# SIDEBAR — Registry Module UI
# ======================================================================= #
with st.sidebar:
    st.header("📋 Missing Person Registry")

    with st.form("enroll_form", clear_on_submit=True):
        st.subheader("Enroll a Missing Person")
        name_input = st.text_input("Full name")
        contact_input = st.text_input("Critical alert contact number", placeholder="+1-555-0100")
        photo_input = st.file_uploader(
            "Upload a clear, front-facing photo",
            type=["jpg", "jpeg", "png"],
        )
        submitted = st.form_submit_button("➕ Enroll")

        if submitted:
            if not name_input.strip() or not contact_input.strip() or photo_input is None:
                st.error("Please provide a name, contact number, and photo.")
            else:
                # Write the uploaded photo to a temp file -- DeepFace's
                # represent() works most reliably from a file path.
                suffix = os.path.splitext(photo_input.name)[1] or ".jpg"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(photo_input.getbuffer())
                    tmp_path = tmp.name

                try:
                    with st.spinner("Extracting facial embedding..."):
                        record = st.session_state.registry.enroll(
                            name=name_input,
                            contact=contact_input,
                            source_image_path=tmp_path,
                        )
                    st.success(f"Enrolled {record['name']} successfully.")
                except ValueError as exc:
                    st.error(str(exc))
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

    st.divider()
    st.subheader("Currently Enrolled")

    persons = st.session_state.registry.list_all()
    if not persons:
        st.info("No one enrolled yet. Add a person above.")
    else:
        for p in persons:
            cols = st.columns([1, 2, 1])
            with cols[0]:
                if os.path.exists(p["image_path"]):
                    st.image(p["image_path"], width=60)
            with cols[1]:
                st.markdown(f"**{p['name']}**")
                st.caption(f"📞 {p['contact']}")
            with cols[2]:
                if st.button("🗑️", key=f"del_{p['id']}"):
                    st.session_state.registry.delete(p["id"])
                    st.rerun()

    st.divider()
    st.subheader("⚙️ Detection Settings")
    threshold = st.slider(
        "Match threshold (cosine distance — lower = stricter)",
        min_value=0.10, max_value=0.60, value=0.35, step=0.01,
        help=(
            "Distance below this value is treated as a MATCH. Lower values "
            "reduce false positives but may miss real matches under poor "
            "lighting or extreme angles."
        ),
    )
    skip_n = st.slider(
        "Extract embeddings every N frames",
        min_value=1, max_value=10, value=3,
        help="Higher values = smoother video, slightly slower to flag a match.",
    )
    camera_index = st.number_input("Camera index", min_value=0, max_value=5, value=0, step=1)


# ======================================================================= #
# MAIN — CCTV Simulation UI
# ======================================================================= #
st.subheader("📹 Live CCTV Feed Simulation")

control_cols = st.columns([1, 1, 4])
start_clicked = control_cols[0].button("▶️ Start Camera", disabled=st.session_state.running)
stop_clicked = control_cols[1].button("⏹️ Stop Camera", disabled=not st.session_state.running)

video_placeholder = st.empty()
status_placeholder = st.empty()

if start_clicked:
    st.session_state.running = True
    st.session_state.matcher = FaceMatcher(
        registry=st.session_state.registry,
        threshold=threshold,
        skip_n=skip_n,
    )
    st.rerun()

if stop_clicked:
    st.session_state.running = False
    if st.session_state.cap is not None:
        st.session_state.cap.release()
        st.session_state.cap = None
    st.rerun()


# ======================================================================= #
# Notification Center (rendered every run, so alerts persist visually)
# ======================================================================= #
st.subheader("🔔 Live Notification Center")
notification_container = st.container()


def render_notifications():
    with notification_container:
        if not st.session_state.alerts:
            st.info("No matches flagged yet.")
        else:
            # Most recent first
            for alert in reversed(st.session_state.alerts[-20:]):
                st.error(
                    f"🚨 **MATCH FOUND:** {alert['name']}  |  "
                    f"🕒 {alert['time']}  |  "
                    f"📞 Contact: {alert['contact']}  |  "
                    f"distance={alert['distance']}"
                )


render_notifications()


# ======================================================================= #
# Camera loop (single-frame-per-script-run pattern described above)
# ======================================================================= #
if st.session_state.running:
    try:
        # Open the camera once and keep it open across reruns.
        if st.session_state.cap is None:
            st.session_state.cap = cv2.VideoCapture(int(camera_index))
            if not st.session_state.cap.isOpened():
                raise RuntimeError(
                    f"Could not open camera index {camera_index}. "
                    "Check that no other application is using the webcam."
                )

        ok, frame = st.session_state.cap.read()
        if not ok or frame is None:
            status_placeholder.warning(
                "⚠️ Could not read a frame from the camera. Retrying..."
            )
        else:
            st.session_state.matcher.threshold = threshold
            st.session_state.matcher.skip_n = max(1, int(skip_n))
            # Mirror the frame horizontally -- feels more natural for a
            # "look at the camera" demo (purely cosmetic).
            frame = cv2.flip(frame, 1)

            try:
                annotated, events = st.session_state.matcher.process_frame(frame)
            except Exception as exc:
                # A single bad frame (e.g. face partially out of bounds
                # during the embedding step) must never kill the whole
                # live demo -- log it and keep showing the raw frame.
                status_placeholder.warning(f"⚠️ Frame processing hiccup: {exc}")
                annotated = frame
                events = []

            # Push new match events into the notification center, with a
            # per-person cooldown so a person standing in frame for 10
            # seconds doesn't create 30 duplicate alerts.
            now_ts = time.time()
            for ev in events:
                last_ts = st.session_state.last_alert_time.get(ev["name"], 0)
                if now_ts - last_ts >= ALERT_COOLDOWN_SECONDS:
                    st.session_state.alerts.append(ev)
                    st.session_state.last_alert_time[ev["name"]] = now_ts

            # Streamlit's st.image expects RGB, OpenCV gives BGR.
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            video_placeholder.image(annotated_rgb, channels="RGB", use_container_width=True)
            status_placeholder.success("🟢 Live — scanning for matches...")

    except Exception as exc:
        # Camera-level failure (device busy, disconnected, permissions).
        status_placeholder.error(f"Camera error: {exc}")
        st.session_state.running = False
        if st.session_state.cap is not None:
            st.session_state.cap.release()
            st.session_state.cap = None

    # Loop back to the top of the script to grab the next frame. This is
    # what makes the feed feel "live" within Streamlit's rerun model.
    if st.session_state.running:
        time.sleep(0.03)  # small yield, ~30fps ceiling, keeps UI responsive
        st.rerun()
else:
    video_placeholder.info("Camera is stopped. Click **Start Camera** to begin the live demo.")
