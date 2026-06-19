"""
app.py  –  House Price Prediction  |  Streamlit front-end
Run:  streamlit run app.py
"""

import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🏠 House Price Predictor",
    page_icon="🏠",
    layout="centered",
)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

try:
    model = load_model()
except FileNotFoundError:
    st.error(
        "❌ **model.pkl not found.**\n\n"
        "Please run `python train_model.py` first to generate the model file."
    )
    st.stop()

# ── Feature metadata (name, description, min, max, default) ──────────────────
FEATURES = [
    ("CRIM",    "Per capita crime rate by town",                        0.006,  89.0,   3.6),
    ("ZN",      "% of residential land zoned for lots >25,000 sq ft",  0.0,   100.0,  11.4),
    ("INDUS",   "% non-retail business acres per town",                 0.46,  27.74,  11.1),
    ("CHAS",    "Charles River dummy (1 = tract bounds river, 0 = not)",0,     1,      0),
    ("NOX",     "Nitric oxides concentration (parts per 10 million)",   0.385,  0.871, 0.555),
    ("RM",      "Average number of rooms per dwelling",                 3.56,   8.78,  6.28),
    ("AGE",     "% of owner-occupied units built before 1940",          2.9,  100.0,  68.6),
    ("DIS",     "Weighted distances to Boston employment centres",      1.13,   12.13, 3.79),
    ("RAD",     "Index of accessibility to radial highways",            1,     24,     9),
    ("TAX",     "Full-value property-tax rate per $10,000",            187,    711,   408),
    ("PTRATIO", "Pupil-teacher ratio by town",                         12.6,   22.0,  18.5),
    ("B",       "1000(Bk - 0.63)² where Bk = proportion of Black pop", 0.32,  396.9, 356.7),
    ("LSTAT",   "% lower status of the population",                    1.73,   37.97, 12.65),
]

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🏠 House Price Prediction")
st.markdown(
    "Adjust the sliders below to describe a house, "
    "then click **Predict Price** to see the estimated value (in $1,000s)."
)
st.divider()

# Two-column layout for sliders
col1, col2 = st.columns(2)
values = {}

for i, (name, desc, lo, hi, default) in enumerate(FEATURES):
    target_col = col1 if i % 2 == 0 else col2
    with target_col:
        if name == "CHAS":
            values[name] = float(
                st.selectbox(f"**{name}** – {desc}", options=[0, 1], index=int(default))
            )
        elif name == "RAD":
            values[name] = float(
                st.slider(f"**{name}** – {desc}", min_value=int(lo), max_value=int(hi),
                          value=int(default), step=1)
            )
        elif name in ("TAX",):
            values[name] = float(
                st.slider(f"**{name}** – {desc}", min_value=int(lo), max_value=int(hi),
                          value=int(default), step=1)
            )
        else:
            values[name] = st.slider(
                f"**{name}** – {desc}",
                min_value=float(lo), max_value=float(hi),
                value=float(default), step=round((hi - lo) / 100, 3),
            )

st.divider()

# ── Predict button ────────────────────────────────────────────────────────────
if st.button("🔮 Predict Price", use_container_width=True, type="primary"):
    input_array = np.array([[values[name] for name, *_ in FEATURES]])
    prediction  = model.predict(input_array)[0]

    st.success(f"### Estimated House Price: **${prediction * 1000:,.0f}**")

    # Show input summary table
    with st.expander("📋 View input summary"):
        summary = pd.DataFrame(
            {"Feature": [n for n, *_ in FEATURES],
             "Value":   [values[n] for n, *_ in FEATURES]}
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Model: XGBoost Regressor trained on the Boston Housing Dataset")
