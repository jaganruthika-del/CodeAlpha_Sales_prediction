TITLE="Sales Predictor"

import streamlit as st
st.set_page_config(page_title=TITLE, page_icon="✨", layout="wide")
st.markdown("""<style>
.stApp{background:radial-gradient(1000px 600px at 50% -10%,#052e16,#050816 60%);color:#e5e7eb}
h1{text-align:center;background:linear-gradient(90deg,#93c5fd,#6ee7b7);-webkit-background-clip:text;color:transparent;font-size:3rem}
.sub{text-align:center;color:#cbd5e1;margin-bottom:2rem}
div[data-testid="stNumberInput"],div[data-testid="stSelectbox"]{background:rgba(255,255,255,.04);padding:.4rem;border-radius:12px}
.stButton>button{width:100%;background:linear-gradient(90deg,#059669,#16a34a);color:white;border:0;border-radius:12px;padding:.8rem;font-weight:700}
.result{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12);border-radius:18px;padding:1.5rem}
.big{font-size:2.2rem;font-weight:800}
</style>""", unsafe_allow_html=True)

import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
st.markdown("# Sales Predictor")
st.markdown('<p class="sub">Predict product sales from advertising spend using machine learning.</p>',unsafe_allow_html=True)
@st.cache_resource
def train():
    df=pd.read_csv(Path(__file__).parent/"data"/"Advertising.csv")
    m=RandomForestRegressor(n_estimators=400,random_state=42); m.fit(df[["TV","Radio","Newspaper"]],df["Sales"]); return m
model=train()
left,right=st.columns(2)
with left:
    tv=st.number_input("TV Spend ($ thousands)",0.0,500.0,150.0,5.0)
    radio=st.number_input("Radio Spend ($ thousands)",0.0,200.0,25.0,1.0)
    news=st.number_input("Newspaper Spend ($ thousands)",0.0,200.0,20.0,1.0)
    go=st.button("✨ Predict Sales")
with right:
    if go:
        pred=float(model.predict([[tv,radio,news]])[0])
        st.markdown(f'<div class="result"><div>PREDICTED SALES</div><div class="big">{pred:.2f} thousand units</div><div>approx {pred*1000:,.0f} units</div></div>',unsafe_allow_html=True)
        st.write("TV is the strongest sales driver, followed by Radio.")
    else:
        st.info("Enter advertising spend and click Predict Sales.")
st.caption("Best model: Random Forest · Test R²: 0.983 · CodeAlpha · Ruthika Jagan")
