"""🌿 Plant Doctor — AI plant identification & health detection with generative-AI explanations.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html
import io
import os
from datetime import datetime

import streamlit as st
from PIL import Image

from core.classifier import PlantClassifier, model_available
from core.explainer import BUILD, DEFAULT_MODEL, PlantExplainer, normalize_report

st.set_page_config(page_title="Plant Doctor", page_icon="🌿", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      .hero h1 {margin-bottom: 0; color: #1f5f3a;}
      .hero p {color: #5b6b60; margin-top: .2rem;}
      .badge {display:inline-block; padding: .25rem .7rem; border-radius: 999px; font-weight: 600; font-size: .9rem;}
      .b-healthy {background:#dff3e4; color:#1d6b38;}
      .b-mild {background:#fff4d6; color:#8a6100;}
      .b-moderate {background:#ffe4cc; color:#9a4a00;}
      .b-severe {background:#fde0e0; color:#a01d1d;}
      .b-unknown {background:#e8ecef; color:#45525c;}
      .card {background:#f6faf7; border:1px solid #e1ece4; border-radius:14px; padding:1rem 1.2rem; margin-bottom:.8rem;}
      .muted {color:#6b7a70; font-size:.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- cached resources ----------
@st.cache_resource(show_spinner="Loading plant disease model…")
def load_classifier():
    return PlantClassifier() if model_available() else None


def get_api_key() -> str:
    try:
        secret = st.secrets.get("ANTHROPIC_API_KEY", "")
    except Exception:
        secret = ""
    return secret or os.environ.get("ANTHROPIC_API_KEY", "")


classifier = load_classifier()

# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    default_key = get_api_key()
    api_key = st.text_input("Anthropic API key", value="", type="password",
                            placeholder="Loaded from secrets" if default_key else "sk-ant-…",
                            help="Get one at console.anthropic.com. You can also set ANTHROPIC_API_KEY in .streamlit/secrets.toml.")
    api_key = api_key or default_key
    model_name = st.text_input("Claude model", value=DEFAULT_MODEL)

    st.divider()
    st.subheader("🧠 Detection engine")
    if classifier:
        acc = f" · val acc {classifier.val_acc*100:.1f}%" if classifier.val_acc else ""
        st.success(f"CNN loaded (EfficientNet-B0, {len(classifier.classes)} classes{acc})")
        use_cnn = st.toggle("Use CNN predictions", value=True)
    else:
        st.warning("No trained model in `model/` yet — running in **Claude vision mode**. "
                   "Train with `train_plant_model.ipynb` and drop `plant_model.pt` + `class_names.json` into `model/`.")
        use_cnn = False

    st.divider()
    st.subheader("🪴 About your plant (optional)")
    location = st.selectbox("Where does it live?", ["", "Indoors", "Outdoors – garden", "Outdoors – pot / balcony", "Greenhouse"])
    climate = st.text_input("City / climate", placeholder="e.g. Bengaluru, warm & humid")
    watering_now = st.text_input("How often do you water now?", placeholder="e.g. every 2 days")
    notes = st.text_area("Anything else you noticed?", placeholder="e.g. leaves yellowing from the bottom for a week")
    st.caption(f"Plant Doctor · {BUILD}")

context = {"Location": location, "City / climate": climate, "Current watering": watering_now, "Owner's notes": notes}

# ---------- header ----------
st.markdown('<div class="hero"><h1>🌿 Plant Doctor</h1>'
            '<p>Upload a leaf photo — we identify the plant, detect diseases, and explain in plain words how to care for it.</p></div>',
            unsafe_allow_html=True)

src = st.radio("Image source", ["Upload a photo", "Use camera"], horizontal=True, label_visibility="collapsed")
file = st.file_uploader("Upload a leaf / plant image", type=["jpg", "jpeg", "png", "webp"]) if src == "Upload a photo" \
    else st.camera_input("Take a photo of the leaf")

if not file:
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="card"><b>1 · Upload</b><br><span class="muted">A clear, close photo of one leaf in daylight works best.</span></div>', unsafe_allow_html=True)
    c2.markdown('<div class="card"><b>2 · Detect</b><br><span class="muted">A CNN trained on 87k leaf images spots 38 plant/disease classes.</span></div>', unsafe_allow_html=True)
    c3.markdown('<div class="card"><b>3 · Explain</b><br><span class="muted">Claude turns the result into friendly care, watering and treatment advice.</span></div>', unsafe_allow_html=True)
    st.stop()

img_bytes = file.getvalue()
img_hash = hashlib.md5(img_bytes).hexdigest()
image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

if st.session_state.get("img_hash") != img_hash:
    st.session_state.update(img_hash=img_hash, report=None, preds=None, chat=[])

left, right = st.columns([1, 1.35], gap="large")
with left:
    st.image(image, width="stretch")
    analyse = st.button("🔍 Analyse plant", type="primary", width="stretch")

if analyse:
    if not api_key:
        st.error("Please add your Anthropic API key in the sidebar to get explanations.")
        st.stop()
    preds = None
    if classifier and use_cnn:
        with st.spinner("Running disease detection model…"):
            preds = classifier.predict(image, top_k=3)
    with st.spinner("Asking Plant Doctor for a friendly explanation…"):
        try:
            report = PlantExplainer(api_key, model_name).analyse(image, preds, context)
        except Exception as e:  # noqa: BLE001
            st.error(f"Couldn't get an explanation: {e}")
            st.stop()
    st.session_state.update(preds=preds, report=report, chat=[])

report, preds = st.session_state.get("report"), st.session_state.get("preds")
if report:
    report = normalize_report(report)  # clean again right before display (also cleans any older saved result)
if not report:
    with right:
        st.info("Press **Analyse plant** to start.")
    st.stop()

# ---------- results ----------
status = report.get("health_status", "unknown")
status_label = {"healthy": "🌱 Healthy", "mild": "🟡 Mild issue", "moderate": "🟠 Needs attention",
                "severe": "🔴 Severe", "unknown": "❔ Unclear"}.get(status, status)

with left:
    if preds and report.get("is_plant", True):
        st.markdown("##### 🧠 CNN detection")
        for p in preds:
            st.markdown(f"<span class='muted'>{html.escape(p['plant'])} — {html.escape(p['condition'])}</span>", unsafe_allow_html=True)
            st.progress(min(max(p["confidence"], 0.0), 1.0), text=f"{p['confidence']*100:.1f}%")
        if report.get("cnn_comment"):
            st.caption(("✅ " if report.get("agrees_with_cnn") else "⚠️ ") + report["cnn_comment"])
    elif not preds:
        st.caption("Identified with Claude vision (no CNN model loaded).")

with right:
    if not report.get("is_plant", True):
        st.warning("This doesn't look like a plant photo. Try a close-up of a leaf.")
        st.stop()
    st.markdown(f"## {report.get('plant_name', 'Your plant')}")
    if report.get("scientific_name"):
        st.markdown(f"<span class='muted'><i>{html.escape(report['scientific_name'])}</i> · identification confidence: "
                    f"{html.escape(report.get('identification_confidence') or '–')}</span>", unsafe_allow_html=True)
    st.markdown(f"<span class='badge b-{status}'>{status_label}</span> &nbsp; <b>{html.escape(report.get('diagnosis') or '')}</b>",
                unsafe_allow_html=True)
    st.write("")

    t1, t2, t3, t4 = st.tabs(["🌱 About", "💧 Watering & care", "🩺 Condition", "💊 Treatment"])
    with t1:
        st.write(report.get("about_the_plant") or "No description available.")
        if report.get("light_and_environment"):
            st.markdown("**☀️ Light & environment**")
            st.write(report["light_and_environment"])
    with t2:
        w = report.get("watering", {}) or {}
        if not isinstance(w, dict):
            w = {"frequency": str(w)}
        for icon_title, key in (("⏰ When to water", "frequency"), ("👆 How to check", "how_to_check"),
                                ("🚿 How much & how", "amount_and_method")):
            if w.get(key):
                st.markdown(f'<div class="card"><b>{icon_title}</b><br>{html.escape(w[key])}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if w.get("overwatering_signs"):
            c1.markdown(f"**Too much water looks like:**  \n{w['overwatering_signs']}")
        if w.get("underwatering_signs"):
            c2.markdown(f"**Too little water looks like:**  \n{w['underwatering_signs']}")
    with t3:
        st.write(report.get("condition_summary", ""))
        if report.get("why_is_it_struggling"):
            st.markdown("**🤔 Why is my plant struggling?**")
            for r in report["why_is_it_struggling"]:
                st.markdown(f"- {r}")
        urg = report.get("urgency", "none")
        msg = {"high": st.error, "medium": st.warning, "low": st.info, "none": st.success}.get(urg, st.info)
        msg(f"Urgency: **{urg}**" + (f" — {report['recovery_outlook']}" if report.get("recovery_outlook") else ""))
    with t4:
        if report.get("treatment_steps"):
            st.markdown("**Step-by-step plan**")
            for i, s in enumerate(report["treatment_steps"], 1):
                st.markdown(f"{i}. {s}")
        c1, c2 = st.columns(2)
        if report.get("organic_options"):
            c1.markdown("**🌿 Organic options**")
            for s in report["organic_options"]:
                c1.markdown(f"- {s}")
        if report.get("chemical_options"):
            c2.markdown("**🧪 Chemical options** *(always follow the label)*")
            for s in report["chemical_options"]:
                c2.markdown(f"- {s}")
        if report.get("prevention_tips"):
            st.markdown("**🛡️ Prevent it next time**")
            for s in report["prevention_tips"]:
                st.markdown(f"- {s}")


# ---------- downloadable report ----------
def to_markdown(r: dict, p: list | None) -> str:
    w = r.get("watering", {}) or {}
    bullets = lambda xs: "\n".join(f"- {x}" for x in (xs or [])) or "-"
    cnn = "\n".join(f"- {x['plant']} / {x['condition']}: {x['confidence']*100:.1f}%" for x in p) if p else "Not used"
    return f"""# Plant Doctor report — {r.get('plant_name','')}
_{datetime.now():%d %b %Y %H:%M}_

**Diagnosis:** {r.get('diagnosis','')} ({r.get('health_status','')}, urgency {r.get('urgency','')})

## CNN detection
{cnn}

## About the plant
{r.get('about_the_plant','')}

## Watering
- When: {w.get('frequency','')}
- Check: {w.get('how_to_check','')}
- How: {w.get('amount_and_method','')}

## Light & environment
{r.get('light_and_environment','')}

## Current condition
{r.get('condition_summary','')}

### Why it's struggling
{bullets(r.get('why_is_it_struggling'))}

## Treatment
{bullets(r.get('treatment_steps'))}

### Organic options
{bullets(r.get('organic_options'))}

### Chemical options
{bullets(r.get('chemical_options'))}

## Prevention
{bullets(r.get('prevention_tips'))}

**Outlook:** {r.get('recovery_outlook','')}
"""


with right:
    st.download_button("📄 Download report", to_markdown(report, preds), file_name="plant_report.md", mime="text/markdown")

# ---------- follow-up chat ----------
st.divider()
st.markdown("### 💬 Ask Plant Doctor a follow-up")
for m in st.session_state.chat:
    st.chat_message(m["role"], avatar="🌿" if m["role"] == "assistant" else None).write(m["content"])
q = st.chat_input("e.g. Can I still eat the tomatoes? Should I repot it?")
if q:
    st.chat_message("user").write(q)
    with st.spinner("Thinking…"):
        try:
            ans = PlantExplainer(api_key, model_name).follow_up(report, st.session_state.chat, q)
        except Exception as e:  # noqa: BLE001
            ans = f"Sorry, something went wrong: {e}"
    st.chat_message("assistant", avatar="🌿").write(ans)
    st.session_state.chat += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
