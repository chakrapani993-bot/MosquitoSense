import streamlit as st
import pandas as pd
import numpy as np
import sqlite3, io, json, pickle
from datetime import datetime
from pathlib import Path
import soundfile as sf
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import plotly.express as px

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "mosquitosense.db"
MODEL_PATH = APP_DIR / "models" / "random_forest.pkl"
st.set_page_config(page_title="MosquitoSense", page_icon="🦟", layout="wide")

st.markdown("""
<style>
.main {background:#f6f8fb}
.block-container {padding-top:1.5rem; max-width:1450px}
.hero {padding:25px 28px;border-radius:18px;background:linear-gradient(120deg,#102a43,#176b60);color:white;margin-bottom:20px}
.hero h1 {font-size:2.2rem;margin:0}
.hero p {opacity:.85;margin:8px 0 0}
div[data-testid="stMetric"] {background:white;padding:16px;border:1px solid #e7edf2;border-radius:14px}
section[data-testid="stSidebar"] {background:#102a43}
section[data-testid="stSidebar"] * {color:white}
.small-note {color:#64748b;font-size:.9rem}
</style>
""", unsafe_allow_html=True)

def db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.execute("""CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, filename TEXT,
        location TEXT, result TEXT, confidence REAL, duration REAL, notes TEXT
    )""")
    con.execute("""CREATE TABLE IF NOT EXISTS areas (
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE, description TEXT
    )""")
    con.commit()
    return con

con = db()

def audio_features(upload):
    raw = upload.getvalue()
    y, sr = sf.read(io.BytesIO(raw))
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.asarray(y, dtype=np.float32)
    if len(y) < 2048:
        raise ValueError("Audio is too short. Please upload at least 0.1 seconds of audio.")
    y = np.nan_to_num(y)
    duration = len(y) / float(sr)
    # Standardize feature calculation to a fixed-length vector.
    if len(y) > sr * 15:
        y = y[:sr * 15]
    rms = float(np.sqrt(np.mean(y ** 2)))
    peak = float(np.max(np.abs(y)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(y)))))
    freqs, psd = welch(y, sr, nperseg=min(4096, len(y)))
    psd = np.maximum(psd, 1e-12)
    centroid = float(np.sum(freqs * psd) / np.sum(psd))
    bandwidth = float(np.sqrt(np.sum(((freqs-centroid)**2)*psd)/np.sum(psd)))
    dom = float(freqs[int(np.argmax(psd))])
    roll_idx = np.searchsorted(np.cumsum(psd), 0.85*np.sum(psd))
    rolloff = float(freqs[min(roll_idx, len(freqs)-1)])
    bands = [(0,500),(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000, min(16000,sr/2))]
    bandpowers=[]
    for lo, hi in bands:
        mask=(freqs>=lo)&(freqs<hi)
        bandpowers.append(float(np.sum(psd[mask])) if np.any(mask) else 0.0)
    quantiles=np.quantile(y,[.1,.25,.5,.75,.9])
    feats=[duration, sr, rms, peak, zcr, centroid, bandwidth, dom, rolloff,
           float(np.std(y)), float(np.mean(np.abs(y)))] + [float(v) for v in quantiles] + bandpowers
    names=["duration","sample_rate","rms","peak","zero_crossing_rate","spectral_centroid",
           "spectral_bandwidth","dominant_frequency","spectral_rolloff","std","mean_abs",
           "q10","q25","q50","q75","q90","band_0_500","band_500_1k","band_1k_2k",
           "band_2k_4k","band_4k_8k","band_8k_plus"]
    return np.array(feats,dtype=float), dict(zip(names,feats)), duration

def load_model():
    if "model" in st.session_state:
        return st.session_state.model
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH,"rb") as f:
                st.session_state.model=pickle.load(f)
                return st.session_state.model
        except Exception:
            return None
    return None

def records():
    return pd.read_sql_query("SELECT * FROM detections ORDER BY id DESC", con)

def add_detection(filename, location, result, confidence, duration, notes=""):
    con.execute("INSERT INTO detections(created_at,filename,location,result,confidence,duration,notes) VALUES(?,?,?,?,?,?,?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),filename,location,result,float(confidence),float(duration),notes))
    con.commit()

st.sidebar.markdown("## 🦟 MosquitoSense")
st.sidebar.caption("Acoustic detection & monitoring")
page=st.sidebar.radio("NAVIGATION",["Overview","Mosquito Detection","Train Random Forest","Monitoring Areas","Alerts & Notifications","Activity Analysis","Detection History","About Project"])
st.sidebar.divider()
st.sidebar.caption("Model status")
model=load_model()
if model:
    st.sidebar.success("Random Forest model loaded")
else:
    st.sidebar.warning("No trained model yet")

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)

if page=="Overview":
    hero("MosquitoSense","IoT-enabled intelligent framework for mosquito detection and monitoring")
    df=records()
    total=len(df); positive=int((df.result=="Mosquito Detected").sum()) if total else 0
    avg=float(df.confidence.mean()*100) if total else 0
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Total Analyses",total)
    c2.metric("Mosquito Alerts",positive)
    c3.metric("Detection Rate",f"{(positive/total*100):.1f}%" if total else "—")
    c4.metric("Avg. Model Confidence",f"{avg:.1f}%" if total else "—")
    st.subheader("Recent monitoring activity")
    if total:
        st.dataframe(df.head(8),use_container_width=True,hide_index=True)
        daily=df.assign(day=pd.to_datetime(df.created_at).dt.date).groupby(["day","result"]).size().reset_index(name="count")
        st.plotly_chart(px.bar(daily,x="day",y="count",color="result",barmode="group",title="Recent detection activity"),use_container_width=True)
    else:
        st.info("No detection records yet. Open Mosquito Detection to analyse an audio sample.")
    st.markdown("#### Workflow")
    st.write("1. Prepare labelled mosquito and non-mosquito audio samples.  2. Train the Random Forest model.  3. Upload an audio recording for classification.  4. Review alerts, trends and exported history.")

elif page=="Mosquito Detection":
    hero("Mosquito Detection","Upload a WAV audio sample and classify its acoustic signature.")
    model=load_model()
    if not model:
        st.warning("A trained model is required before predictions can be made. Go to **Train Random Forest** and upload labelled audio samples.")
    audio=st.file_uploader("Upload audio",type=["wav"],help="WAV is supported for consistent signal processing.")
    areas=pd.read_sql_query("SELECT name FROM areas ORDER BY name",con)
    area_opts=areas.name.tolist() if len(areas) else ["Unassigned"]
    location=st.selectbox("Monitoring area",area_opts)
    if audio:
        st.audio(audio)
        try:
            feat, details, duration=audio_features(audio)
            with st.expander("Extracted acoustic features"):
                st.json(details)
            if st.button("Analyse audio",type="primary",disabled=not bool(model)):
                pred=model.predict(feat.reshape(1,-1))[0]
                probs=model.predict_proba(feat.reshape(1,-1))[0]
                classes=list(model.classes_)
                conf=float(probs[classes.index(pred)])
                label="Mosquito Detected" if str(pred).lower() in ["mosquito","mosquito detected","1","true"] else "No Mosquito Detected"
                add_detection(audio.name,location,label,conf,duration)
                if label=="Mosquito Detected":
                    st.error(f"🦟 {label} — model confidence {conf*100:.1f}%")
                else:
                    st.success(f"✓ {label} — model confidence {conf*100:.1f}%")
                st.caption("This is an audio-classification result, not a medical or disease diagnosis.")
        except Exception as e:
            st.error(f"Could not process this audio: {e}")

elif page=="Train Random Forest":
    hero("Train Random Forest","Create a real classifier from labelled mosquito and background audio recordings.")
    st.info("Upload WAV files separately by class. Use recordings collected under varied real-world conditions. Training accuracy alone is not proof of field performance.")
    a,b=st.columns(2)
    with a:
        mosq=st.file_uploader("Mosquito audio samples",type=["wav"],accept_multiple_files=True,key="mosq")
    with b:
        other=st.file_uploader("Non-mosquito / background samples",type=["wav"],accept_multiple_files=True,key="other")
    trees=st.slider("Number of decision trees",50,500,200,50)
    if st.button("Train model",type="primary"):
        if not mosq or not other:
            st.error("Please upload at least one WAV file in each class.")
        elif len(mosq)<2 or len(other)<2:
            st.error("Upload at least two samples per class so a test split can be created.")
        else:
            X=[]; y=[]; failures=[]
            bar=st.progress(0)
            files=[(f,"mosquito") for f in mosq]+[(f,"background") for f in other]
            for i,(f,label) in enumerate(files):
                try:
                    vec,_,_=audio_features(f); X.append(vec); y.append(label)
                except Exception as e:
                    failures.append(f"{f.name}: {e}")
                bar.progress((i+1)/len(files))
            if len(set(y))<2 or min([y.count("mosquito"),y.count("background")])<2:
                st.error("Not enough valid samples in both classes.")
            else:
                X=np.asarray(X); y=np.asarray(y)
                Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
                clf=RandomForestClassifier(n_estimators=trees,class_weight="balanced",random_state=42)
                clf.fit(Xtr,ytr); yp=clf.predict(Xte)
                metrics={"Accuracy":accuracy_score(yte,yp),"Precision":precision_score(yte,yp,pos_label="mosquito",zero_division=0),
                         "Recall":recall_score(yte,yp,pos_label="mosquito",zero_division=0),"F1-score":f1_score(yte,yp,pos_label="mosquito",zero_division=0)}
                MODEL_PATH.parent.mkdir(exist_ok=True)
                with open(MODEL_PATH,"wb") as f: pickle.dump(clf,f)
                st.session_state.model=clf
                st.success(f"Model trained and saved using {len(y)} valid audio samples.")
                st.download_button(
    "Download Trained Model",
    data=MODEL_PATH.read_bytes(),
    file_name="random_forest.pkl",
    mime="application/octet-stream"
)
                cols=st.columns(4)
                for col,(k,v) in zip(cols,metrics.items()): col.metric(k,f"{v*100:.1f}%")
                st.caption(f"Training samples: {len(ytr)} | Held-out test samples: {len(yte)}")
                st.warning("Small datasets can produce unstable metrics. For a credible evaluation, collect many independent recordings and keep recordings from the same session out of both train and test sets.")
                if failures: st.write("Files skipped:",failures)

elif page=="Monitoring Areas":
    hero("Monitoring Areas","Organise detection records by physical monitoring location.")
    with st.form("area_form"):
        name=st.text_input("Area name",placeholder="e.g. Hostel Block A")
        desc=st.text_input("Description",placeholder="Optional notes")
        submit=st.form_submit_button("Add monitoring area")
    if submit:
        if name.strip():
            try:
                con.execute("INSERT INTO areas(name,description) VALUES(?,?)",(name.strip(),desc.strip())); con.commit()
                st.success("Monitoring area added.")
            except sqlite3.IntegrityError: st.warning("That area already exists.")
        else: st.error("Enter an area name.")
    areas=pd.read_sql_query("SELECT * FROM areas ORDER BY name",con)
    st.dataframe(areas,use_container_width=True,hide_index=True)
    if len(areas):
        selected=st.selectbox("Remove an area",areas.name.tolist())
        if st.button("Delete selected area"):
            con.execute("DELETE FROM areas WHERE name=?",(selected,)); con.commit(); st.rerun()

elif page=="Alerts & Notifications":
    hero("Alerts & Notifications","Review positive detections recorded by the application.")
    df=records()
    alerts=df[df.result=="Mosquito Detected"] if len(df) else df
    if len(alerts):
        st.error(f"{len(alerts)} mosquito-positive detection(s) recorded.")
        st.dataframe(alerts[["created_at","filename","location","confidence","duration"]],use_container_width=True,hide_index=True)
    else:
        st.success("No mosquito-positive detections have been recorded.")
    st.caption("Alerts are displayed in this application. External SMS/email/push delivery is not configured.")

elif page=="Activity Analysis":
    hero("Activity Analysis","Explore detection patterns from saved analysis records.")
    df=records()
    if len(df):
        df["created_at"]=pd.to_datetime(df.created_at)
        col1,col2=st.columns(2)
        with col1:
            by_result=df.groupby("result").size().reset_index(name="count")
            st.plotly_chart(px.pie(by_result,names="result",values="count",title="Detection outcome distribution"),use_container_width=True)
        with col2:
            by_area=df.groupby("location").size().reset_index(name="count")
            st.plotly_chart(px.bar(by_area,x="location",y="count",title="Analyses by monitoring area"),use_container_width=True)
        daily=df.assign(day=df.created_at.dt.date).groupby(["day","result"]).size().reset_index(name="count")
        st.plotly_chart(px.line(daily,x="day",y="count",color="result",markers=True,title="Detection history over time"),use_container_width=True)
    else: st.info("Run an audio analysis to populate activity charts.")

elif page=="Detection History":
    hero("Detection History","Search, review and export saved detection results.")
    df=records()
    search=st.text_input("Search filename, location or result")
    if search and len(df):
        mask=df.astype(str).apply(lambda c:c.str.contains(search,case=False,na=False)).any(axis=1)
        df=df[mask]
    st.dataframe(df,use_container_width=True,hide_index=True)
    if len(df):
        st.download_button("Download CSV",df.to_csv(index=False).encode("utf-8"),"mosquitosense_history.csv","text/csv")
        if st.button("Clear all detection history"):
            con.execute("DELETE FROM detections"); con.commit(); st.rerun()
    else: st.caption("No records match your search.")

else:
    hero("About MosquitoSense","IoT-enabled intelligent framework for real-time mosquito detection and monitoring.")
    st.subheader("Project objective")
    st.write("Capture mosquito-related acoustic signals, extract numerical signal features, classify them using a Random Forest model, and present the results in a monitoring dashboard.")
    st.subheader("Technology")
    st.write("Python • Streamlit • SciPy • SoundFile • Scikit-learn • Pandas • Plotly • SQLite")
    st.subheader("Important limitations")
    st.write("- This application currently classifies uploaded WAV audio; it does not connect to a physical IoT microphone automatically.")
    st.write("- You must train the Random Forest model with labelled audio recordings before predictions are enabled.")
    st.write("- The model predicts mosquito-like acoustic patterns; it does not identify mosquito species or diagnose disease.")
    st.write("- The project report mentions both audio and camera input in different sections. This implementation follows the acoustic-audio and Random Forest approach described in the project objectives.")
