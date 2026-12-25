"""Streamlit dashboard:  streamlit run apps/app_streamlit.py"""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from _common import ROOT, load_recognizer

st.set_page_config(page_title="CMAT-HOI Sports Action Recognition", layout="wide")


@st.cache_resource(show_spinner="Loading models (ResNet-50, Keypoint R-CNN, Faster R-CNN, CMAT-HOI)...")
def recognizer():
    return load_recognizer()


st.title("CMAT-HOI: sports action recognition")
st.caption("Four streams: visual (ResNet-50), pose (Keypoint R-CNN), sports object (Faster R-CNN) and "
           "limb-object geometry (HOI), fused by cross-attention and gated fusion. 82 classes.")

src = st.radio("Video source", ["Upload", "Sample from test split"], horizontal=True)
path = None
if src == "Upload":
    f = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"])
    if f:
        tmp = Path(tempfile.mkdtemp()) / f.name
        tmp.write_bytes(f.read())
        path = tmp
else:
    vids = sorted((ROOT.parent / "Model Data" / "Test").rglob("*.avi"))
    if vids:
        path = st.selectbox("Clip", vids, format_func=lambda p: f"{p.parent.name}/{p.name}")
    else:
        st.info("No sample videos found next to the project.")

if path and st.button("Analyse", type="primary"):
    rec = recognizer()
    with st.spinner("Extracting features and classifying..."):
        r = rec.predict_video(path)
    c1, c2 = st.columns([3, 2])
    with c1:
        frames = rec.annotated_frames(r)
        grid = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
        st.image(grid[::2], width=200, caption=[f"frame {i + 1}" for i in range(0, 16, 2)])
    with c2:
        lab, p = r["top"][0]
        st.metric("Prediction", lab, f"{100 * p:.1f}% confidence")
        st.bar_chart(pd.DataFrame({"probability": [q for _, q in r["top"]]}, index=[c for c, _ in r["top"]]))
        if r["gates"]:
            st.write("Mean fusion gate per stream")
            st.dataframe(pd.DataFrame([r["gates"]]).round(3), hide_index=True)
        if r["temporal_attention"] is not None:
            st.write("Temporal attention over the 16 sampled frames")
            st.line_chart(pd.DataFrame({"attention": r["temporal_attention"]}, index=np.arange(1, 17)))
        st.caption(f"Person detected in {r['person_frames']}/16 frames, sports object in {r['object_frames']}/16. "
                   f"Feature extraction {r['seconds_features']:.1f}s, total {r['seconds_total']:.1f}s.")
