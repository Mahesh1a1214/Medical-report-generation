"""Main Streamlit entrypoint for GenAI Medical Imaging, Report Generation & Clinical Decision Support."""

from __future__ import annotations

import streamlit as st

from models.model_loader import is_weights_available
from modules.llm_provider import get_provider_status_summary
from utils.ui_shared import get_cached_config, get_db_manager, get_verified_binary_status

st.set_page_config(
    page_title="MedGenAI Clinical CDS",
    page_icon=":material/radiology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

cfg = get_cached_config()
db = get_db_manager()

# Initialize per-session state cleanly in one central location
st.session_state.setdefault("active_analysis_id", None)
st.session_state.setdefault("active_report_id", None)
st.session_state.setdefault("cds_messages", [])
st.session_state.setdefault("selected_llm_provider", cfg.llm_provider)

pages = {
    "Overview": [
        st.Page("app_pages/dashboard.py", title="Home Dashboard", icon=":material/dashboard:", default=True),
    ],
    "Module 1 · Image Analysis": [
        st.Page("app_pages/image_upload.py", title="Medical Image Upload", icon=":material/upload_file:"),
        st.Page("app_pages/image_analysis.py", title="Image Analysis Results", icon=":material/radiology:"),
    ],
    "Module 2 · Report Generation": [
        st.Page("app_pages/report_generation.py", title="Medical Report Generation", icon=":material/description:"),
    ],
    "Module 3 · Clinical Support": [
        st.Page("app_pages/clinical_support.py", title="Clinical Decision Support", icon=":material/clinical_notes:"),
    ],
    "Records & Documentation": [
        st.Page("app_pages/history.py", title="Previous Analysis History", icon=":material/history:"),
        st.Page("app_pages/about.py", title="About Project", icon=":material/info:"),
    ],
}

pg = st.navigation(pages, position="sidebar", expanded=True)

with st.sidebar:
    st.markdown("### :material/local_hospital: MedGenAI Clinical")
    st.caption("Chest X-Ray AI · Report Gen · RAG CDS")

    binary_ready, binary_status_msg = get_verified_binary_status(str(cfg.binary_model_dir))
    weights_ready = is_weights_available(cfg.xrv_model_weights)
    provider_summary = get_provider_status_summary(cfg)
    active_provider = st.session_state.get("selected_llm_provider", cfg.llm_provider)

    with st.container(border=True):
        st.caption("**System readiness**")
        if binary_ready:
            st.markdown(":green-badge[:material/check_circle: Binary v2 model ready]")
        elif weights_ready:
            st.markdown(":orange-badge[:material/warning: Binary v2 not verified (18-class ready)]")
            st.caption(binary_status_msg)
        else:
            st.markdown(":orange-badge[:material/download: Weights setup needed]")
            st.caption(binary_status_msg)
        st.caption(f"LLM mode: `{active_provider}`")

        active_id = st.session_state.get("active_analysis_id")
        if active_id is not None:
            rec = db.get_analysis_by_id(int(active_id))
            if rec:
                st.caption(f"Active case: `{rec['record_uid']}`")
            else:
                st.session_state["active_analysis_id"] = None
                st.caption("Active case: None selected")
        else:
            st.caption("Active case: None selected")

    st.caption(
        "Academic prototype only. Not a clinically validated diagnostic tool. "
        "All outputs require qualified clinician review."
    )

pg.run()
