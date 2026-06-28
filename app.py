"""
CancerScan AI — Lung Cancer Detection Web App
Run: python -m streamlit run app.py
"""

import sys, os
import torch
from PIL import Image
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.dataset import CLASS_LABELS, CLASS_NAMES, EVAL_TRANSFORMS
from src.model import build_model, load_checkpoint

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CancerScan AI",
    page_icon="🔬",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Force light mode everywhere */
html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"],
.main, section[data-testid="stSidebar"], [class*="css"] {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    font-family: 'Inter', sans-serif !important;
}

/* Hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding: 0 !important;
    max-width: 680px !important;
}

/* ── Navbar ── */
.navbar {
    background: linear-gradient(135deg, #1E3A5F 0%, #1E40AF 100%);
    padding: 20px 28px;
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 36px;
    box-shadow: 0 4px 24px rgba(30,58,95,0.18);
}
.nav-icon {
    width: 42px; height: 42px;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
}
.nav-title {
    font-size: 18px; font-weight: 700;
    color: #fff; letter-spacing: -0.3px;
}
.nav-sub { font-size: 12px; color: rgba(255,255,255,0.6); margin-top: 1px; }
.nav-pill {
    margin-left: auto;
    background: rgba(255,255,255,0.1);
    border: 1px solid rgba(255,255,255,0.2);
    color: rgba(255,255,255,0.8);
    font-size: 11px; font-weight: 500;
    padding: 4px 12px; border-radius: 99px;
    letter-spacing: 0.3px;
}

/* ── Body wrapper ── */
.body { padding: 0 24px 48px; }

/* ── Section label ── */
.label {
    font-size: 10px; font-weight: 600;
    color: #94A3B8; letter-spacing: 1px;
    text-transform: uppercase; margin-bottom: 8px;
}

/* ── Upload box ── */
[data-testid="stFileUploader"] > div {
    background: #fff !important;
    border: 2px dashed #CBD5E1 !important;
    border-radius: 16px !important;
    padding: 40px 24px !important;
    transition: border-color 0.2s ease !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04) !important;
}
[data-testid="stFileUploader"] > div:hover {
    border-color: #2563EB !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] {
    color: #64748B !important;
}

/* ── Stats row ── */
.stats {
    display: grid; grid-template-columns: repeat(4,1fr);
    gap: 12px; margin-top: 28px;
}
.stat {
    background: #fff;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px 14px;
    text-align: center;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stat:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 16px rgba(0,0,0,0.08);
}
.stat-val {
    font-size: 22px; font-weight: 700;
    color: #1E3A5F; letter-spacing: -0.5px;
    line-height: 1;
}
.stat-lbl { font-size: 11px; color: #94A3B8; margin-top: 5px; font-weight: 500; }

/* ── Preview card ── */
.preview {
    background: #fff;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    overflow: hidden;
    margin-bottom: 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
.preview-hdr {
    padding: 11px 16px;
    border-bottom: 1px solid #F1F5F9;
    font-size: 11px; font-weight: 600;
    color: #94A3B8; letter-spacing: 0.8px;
    text-transform: uppercase;
    background: #FAFBFC;
}

/* ── Result card ── */
.result {
    background: #fff;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    animation: fadeUp 0.3s cubic-bezier(0.23,1,0.32,1) both;
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Verdict row ── */
.verdict {
    display: flex; align-items: center; gap: 14px;
    padding-bottom: 20px; margin-bottom: 20px;
    border-bottom: 1px solid #F1F5F9;
}
.verdict-dot {
    width: 50px; height: 50px; border-radius: 14px;
    display: flex; align-items: center; justify-content: center;
    font-size: 26px; flex-shrink: 0;
}
.dot-cancer { background: #FEF2F2; }
.dot-normal { background: #F0FDF4; }
.verdict-name {
    font-size: 20px; font-weight: 700;
    color: #0F172A; letter-spacing: -0.3px; line-height: 1.2;
}
.verdict-conf { font-size: 13px; color: #64748B; margin-top: 3px; }

/* ── Probability bars ── */
.bar-row { margin-bottom: 13px; }
.bar-meta {
    display: flex; justify-content: space-between;
    font-size: 13px; font-weight: 500; color: #374151;
    margin-bottom: 6px;
}
.bar-pct { font-weight: 600; color: #0F172A; }
.track {
    height: 7px; background: #F1F5F9;
    border-radius: 99px; overflow: hidden;
}
.fill {
    height: 100%; border-radius: 99px;
    transition: width 0.6s cubic-bezier(0.23,1,0.32,1);
}
.fill-aca    { background: linear-gradient(90deg, #DC2626, #EF4444); }
.fill-normal { background: linear-gradient(90deg, #059669, #10B981); }
.fill-scc    { background: linear-gradient(90deg, #D97706, #F59E0B); }

/* ── Risk badge ── */
.risk {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 13px; border-radius: 99px;
    font-size: 12px; font-weight: 600;
    margin-top: 18px; letter-spacing: 0.2px;
}
.risk-high { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
.risk-mod  { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.risk-low  { background: #F0FDF4; color: #047857; border: 1px solid #A7F3D0; }

/* ── Divider ── */
.divider {
    height: 1px; background: #F1F5F9;
    margin: 20px 0;
}

/* ── Disclaimer ── */
.disclaimer {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 12px;
    padding: 14px 16px;
    font-size: 12px; color: #92400E;
    line-height: 1.7; margin-top: 20px;
}

/* ── Tip box ── */
.tip {
    text-align: center; padding: 10px 0 4px;
    font-size: 12px; color: #94A3B8;
}

/* Force white background on images */
[data-testid="stImage"] { background: #fff; }
</style>
""", unsafe_allow_html=True)


# ─── Navbar ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="navbar">
    <div class="nav-icon">🔬</div>
    <div>
        <div class="nav-title">CancerScan AI</div>
        <div class="nav-sub">Lung Histopathology Classifier</div>
    </div>
    <div class="nav-pill">Prototype · v1.0</div>
</div>
<div class="body">
""", unsafe_allow_html=True)


# ─── Load model ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    ckpt = "outputs/checkpoints/best_model.pth"
    if not os.path.exists(ckpt):
        return None, None, "No trained model found. Run python src/train.py first."
    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    model = build_model(num_classes=len(CLASS_NAMES)).to(device)
    try:
        load_checkpoint(model, ckpt, device=device)
        model.eval()
        return model, device, None
    except Exception as e:
        return None, None, str(e)

with st.spinner("Loading model weights..."):
    model, device, err = load_model()

if err:
    st.error(err)
    st.stop()


# ─── Upload ───────────────────────────────────────────────────────────────────
st.markdown('<div class="label">Upload Histopathology Slide</div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Upload slide",
    type=["jpg","jpeg","png","tif","tiff"],
    label_visibility="collapsed",
)

if uploaded is None:
    st.markdown("""
    <div class="tip">Drag & drop or click to upload · JPG, PNG, TIF supported</div>
    <div class="stats">
        <div class="stat">
            <div class="stat-val">92.8%</div>
            <div class="stat-lbl">Test Accuracy</div>
        </div>
        <div class="stat">
            <div class="stat-val">15K</div>
            <div class="stat-lbl">Training Images</div>
        </div>
        <div class="stat">
            <div class="stat-val">3</div>
            <div class="stat-lbl">Cancer Classes</div>
        </div>
        <div class="stat">
            <div class="stat-val">ResNet</div>
            <div class="stat-lbl">Architecture</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.stop()


# ─── Inference ────────────────────────────────────────────────────────────────
image = Image.open(uploaded).convert("RGB")

with st.spinner("Analyzing slide..."):
    tensor = EVAL_TRANSFORMS(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]

results = sorted([
    {"class": CLASS_NAMES[i], "label": CLASS_LABELS[CLASS_NAMES[i]], "prob": probs[i].item()}
    for i in range(len(CLASS_NAMES))
], key=lambda x: x["prob"], reverse=True)

top  = results[0]
aca  = next(r for r in results if r["class"] == "lung_aca")

is_cancer    = top["class"] in ("lung_aca", "lung_scc")
verdict_icon = "🔴" if is_cancer else "🟢"
dot_class    = "dot-cancer" if is_cancer else "dot-normal"

aca_p = aca["prob"]
if aca_p >= 0.5:
    risk_cls, risk_txt = "risk-high", "HIGH RISK"
elif aca_p >= 0.3:
    risk_cls, risk_txt = "risk-mod",  "MODERATE RISK"
else:
    risk_cls, risk_txt = "risk-low",  "LOW RISK"

fill_map = {"lung_aca": "fill-aca", "lung_n": "fill-normal", "lung_scc": "fill-scc"}


# ─── Image preview ────────────────────────────────────────────────────────────
st.markdown('<div class="preview">', unsafe_allow_html=True)
st.markdown('<div class="preview-hdr">Uploaded Image</div>', unsafe_allow_html=True)
st.image(image, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)


# ─── Result card ─────────────────────────────────────────────────────────────
bars_html = ""
for r in results:
    pct = r["prob"] * 100
    bars_html += f"""
    <div class="bar-row">
        <div class="bar-meta">
            <span>{r['label']}</span>
            <span class="bar-pct">{pct:.1f}%</span>
        </div>
        <div class="track">
            <div class="fill {fill_map[r['class']]}" style="width:{pct:.1f}%"></div>
        </div>
    </div>"""

st.markdown(f"""
<div class="result">
    <div class="verdict">
        <div class="verdict-dot {dot_class}">{verdict_icon}</div>
        <div>
            <div class="verdict-name">{top['label']}</div>
            <div class="verdict-conf">Confidence: <strong>{top['prob']*100:.1f}%</strong></div>
        </div>
    </div>

    <div class="label" style="margin-bottom:14px;">Class Probabilities</div>
    {bars_html}

    <div class="divider"></div>

    <div class="label">Adenocarcinoma Risk</div>
    <span class="risk {risk_cls}">{risk_txt} &mdash; {aca_p*100:.1f}%</span>
</div>

<div class="disclaimer">
    <strong>Research Prototype Only.</strong> This tool is a machine learning demonstration
    built for educational and portfolio purposes. It is not validated as a medical device
    and must not be used for clinical diagnosis or any treatment decisions.
    Always consult a qualified pathologist.
</div>
</div>
""", unsafe_allow_html=True)
