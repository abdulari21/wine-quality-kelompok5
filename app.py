"""Wine Quality Studio — Dashboard eksplorasi dan demo machine learning."""
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Wine Quality Studio | Kelompok 5", page_icon="🍷", layout="wide", initial_sidebar_state="expanded")

MAROON = "#8B2943"
ROSE = "#DF7189"
GOLD = "#D9A65A"
TEAL = "#24A89B"
INK = "#29253D"
PALETTE = [MAROON, ROSE, GOLD, TEAL, "#6E84D5", "#B28BDD"]

st.markdown("""
<style>
.stApp {background: linear-gradient(145deg,#fffafa 0%,#f5f6fc 55%,#f8f1f5 100%);}
[data-testid="stSidebar"] {background: linear-gradient(175deg,#32192d 0%,#55243c 100%);}
[data-testid="stSidebar"] * {color: #fff4f8 !important;}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {background:rgba(255,255,255,.14);border-radius:12px;}
.block-container {padding-top:1.6rem;max-width:1380px;}
h1,h2,h3 {color:#31253a;letter-spacing:-.025em;}
.hero {background:linear-gradient(115deg,#451d36 0%,#8b2943 58%,#d17283 100%);border-radius:22px;padding:33px 38px;color:white;margin:6px 0 25px;box-shadow:0 14px 32px rgba(83,26,56,.16);}
.hero .eyebrow {font-size:12px;letter-spacing:.18em;font-weight:800;color:#ffdbac;text-transform:uppercase;}
.hero h1 {color:white;font-size:42px;margin:7px 0 10px;line-height:1.15;}
.hero p {color:#ffeef3;font-size:16px;margin:0;max-width:800px;}
.metric-box {background:white;border:1px solid #eee6ee;box-shadow:0 5px 20px rgba(62,31,59,.055);padding:20px;border-radius:17px;min-height:125px;}
.metric-label {font-size:13px;color:#74687c;font-weight:650;}
.metric-value {font-size:31px;color:#742a48;font-weight:850;margin-top:8px;}
.metric-foot {color:#a08b9e;font-size:11px;margin-top:3px;}
.section-note {background:#fff;border:1px solid #f0e6ed;border-left:5px solid #bc5673;border-radius:14px;padding:18px 20px;margin:16px 0 22px;color:#554457;}
.small-label {color:#855c70;font-size:13px;font-weight:800;letter-spacing:.07em;text-transform:uppercase;}
[data-testid="stMetric"] {background:white;border:1px solid #eee5ef;padding:15px;border-radius:15px;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    filename = Path(__file__).resolve().parent / "wineQualityReds.csv"
    df = pd.read_csv(filename)
    # File sumber berisi kolom nomor urut tanpa judul: bukan parameter kimia.
    extra = [col for col in df.columns if str(col).startswith("Unnamed:") or str(col).strip() == ""]
    df = df.drop(columns=extra, errors="ignore")
    required = {"quality", "alcohol", "pH", "volatile.acidity", "fixed.acidity", "residual.sugar"}
    if not required.issubset(df.columns):
        raise ValueError("Kolom utama dataset tidak ditemukan. Pastikan memakai wineQualityReds.csv asli.")
    return df

try:
    raw = load_data()
except Exception as exc:
    st.error(f"Dataset gagal dibaca: {exc}")
    st.stop()

@st.cache_resource(show_spinner="Melatih model Random Forest...")
def train_model():
    # Model demonstrasi: seluruh atribut fisikokimia sebagai prediktor, quality sebagai target.
    X = raw.drop(columns=["quality"])
    y = raw["quality"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    return model, X_train, X_test, y_train, y_test, prediction


def chart_style(fig, height=445):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", color=INK, size=13),
        margin=dict(l=16, r=18, t=68, b=28),
        title=dict(font=dict(size=21, color=INK)),
        legend_title_text="", coloraxis_showscale=False,
        hoverlabel=dict(bgcolor="white", font_size=13),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#eee4ed", zeroline=False)
    return fig


def show_chart(fig):
    st.plotly_chart(chart_style(fig), use_container_width=True, config={"displaylogo": False})


def section_intro(tag, title, description):
    st.markdown(f'<div class="small-label">{tag}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(description)


def info_box(message):
    st.markdown(f'<div class="section-note">{message}</div>', unsafe_allow_html=True)


def metric_card(label, value, foot=""):
    st.markdown(f'<div class="metric-box"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🍷 WINE QUALITY")
    st.caption("INTERACTIVE DATA STUDIO · KELOMPOK 5")
    page = st.radio("Navigasi", ["🏠 Dashboard", "📋 Eksplorasi Data", "📊 Galeri Visualisasi", "🧠 Prediksi Machine Learning", "💡 Insight & Tentang"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Filter global: Quality**")
    quality_values = sorted(raw["quality"].dropna().astype(int).unique().tolist())
    chosen = st.multiselect("Pilih skor kualitas", options=quality_values, default=quality_values, help="Filter ini berlaku untuk dashboard, tabel, dan grafik. Prediksi menggunakan seluruh data asli.")
    st.caption("Dataset: Wine Quality Reds · 1.599 observasi")
    st.markdown("---")
    st.caption("Python · Streamlit · Plotly · scikit-learn")

filtered = raw[raw["quality"].isin(chosen)].copy()
if filtered.empty and page not in ["🧠 Prediksi Machine Learning", "💡 Insight & Tentang"]:
    st.warning("Pilih minimal satu kategori quality pada sidebar untuk menampilkan data.")
    st.stop()

if page == "🏠 Dashboard":
    st.markdown('''<div class="hero"><div class="eyebrow">Machine Learning • Interactive Dashboard</div><h1>Wine Quality Studio 🍷</h1><p>Eksplorasi karakteristik fisikokimia wine merah melalui dashboard modern, grafik interaktif, dan eksperimen prediksi kualitas.</p></div>''', unsafe_allow_html=True)
    cols = st.columns(4, gap="medium")
    values = [
        ("Total Sampel", f"{len(filtered):,}", "data setelah filter"),
        ("Atribut Kimia", str(raw.shape[1] - 1), "fitur untuk analisis"),
        ("Kategori Kualitas", str(filtered["quality"].nunique()), "skor quality terpilih"),
        ("Rata-rata Alkohol", f"{filtered['alcohol'].mean():.2f}%", "rata-rata sampel terpilih"),
    ]
    for c, (label, value, foot) in zip(cols, values):
        with c:
            metric_card(label, value, foot)
    st.write("")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        distribution = filtered["quality"].value_counts().sort_index().rename_axis("quality").reset_index(name="jumlah")
        fig = px.bar(distribution, x="quality", y="jumlah", color="quality", text="jumlah", title="Sebaran Skor Kualitas", color_continuous_scale=["#f3bdc8", MAROON])
        fig.update_traces(textposition="outside", marker_line_width=0)
        show_chart(fig)
    with right:
        fig = px.histogram(filtered, x="alcohol", nbins=23, title="Distribusi Kadar Alkohol", color_discrete_sequence=[TEAL], marginal="box")
        fig.update_layout(xaxis_title="Alkohol (% vol)", yaxis_title="Jumlah wine")
        show_chart(fig)
    info_box("<b>Ringkasan:</b> Skor quality merupakan label penilaian pada dataset, bukan hasil prediksi aplikasi. Gunakan menu <b>Galeri Visualisasi</b> untuk mengganti jenis grafik dan menu <b>Prediksi Machine Learning</b> untuk mencoba model Random Forest.")

elif page == "📋 Eksplorasi Data":
    section_intro("DATA EXPLORER", "Eksplorasi Dataset", "Telusuri data, pilih kolom, lihat statistik, serta unduh hasil filter.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Baris terpilih", f"{len(filtered):,}")
    c2.metric("Kolom analisis", raw.shape[1])
    c3.metric("Sel kosong", int(filtered.isna().sum().sum()))
    options = filtered.columns.tolist()
    selected_cols = st.multiselect("Pilih kolom tabel", options, default=options)
    if not selected_cols:
        st.info("Pilih minimal satu kolom.")
    else:
        st.dataframe(filtered[selected_cols], use_container_width=True, hide_index=True, height=375)
        st.download_button("⬇ Unduh hasil filter (.csv)", filtered[selected_cols].to_csv(index=False).encode("utf-8"), "wine_quality_filtered.csv", "text/csv")
    t1, t2, t3 = st.tabs(["Statistik Deskriptif", "Kualitas Data", "Kamus Variabel"])
    with t1:
        st.dataframe(filtered.describe().round(3), use_container_width=True)
    with t2:
        missing = filtered.isna().sum().rename("Jumlah kosong").to_frame()
        missing["Tipe data"] = filtered.dtypes.astype(str)
        st.dataframe(missing, use_container_width=True)
        st.caption(f"Baris duplikat persis pada data terfilter: {filtered.duplicated().sum()} (tidak otomatis dihapus).")
    with t3:
        desc = {
            "fixed.acidity": "Keasaman tetap", "volatile.acidity": "Keasaman volatil", "citric.acid": "Asam sitrat",
            "residual.sugar": "Sisa gula", "chlorides": "Klorida", "free.sulfur.dioxide": "Sulfur dioksida bebas",
            "total.sulfur.dioxide": "Total sulfur dioksida", "density": "Massa jenis", "pH": "Tingkat pH",
            "sulphates": "Sulfat", "alcohol": "Kadar alkohol", "quality": "Skor kualitas (target)"
        }
        st.dataframe(pd.DataFrame([{"Kolom": k, "Keterangan": v} for k, v in desc.items()]), use_container_width=True, hide_index=True)

elif page == "📊 Galeri Visualisasi":
    section_intro("VISUALIZATION GALLERY", "Galeri Grafik Interaktif", "Pilih satu dari 14 visualisasi. Arahkan kursor ke grafik untuk melihat detail data.")
    graph_options = [
        "01 · Distribusi skor quality", "02 · Proporsi quality (donut)", "03 · Histogram alkohol",
        "04 · Histogram pH", "05 · Rata-rata alkohol per quality", "06 · Rata-rata keasaman volatil",
        "07 · Rata-rata gula sisa", "08 · Rata-rata pH per quality", "09 · Boxplot alkohol",
        "10 · Boxplot keasaman volatil", "11 · Scatter alkohol vs keasaman",
        "12 · Scatter pH vs alkohol", "13 · Heatmap korelasi", "14 · Profil rata-rata atribut (line)"
    ]
    choice = st.selectbox("Pilih jenis grafik", graph_options)
    qcounts = filtered["quality"].value_counts().sort_index().rename_axis("quality").reset_index(name="jumlah")
    bar_opts = {
        "05": ("alcohol", "Rata-rata Alkohol Menurut Quality", "% vol"),
        "06": ("volatile.acidity", "Rata-rata Keasaman Volatil Menurut Quality", ""),
        "07": ("residual.sugar", "Rata-rata Gula Sisa Menurut Quality", ""),
        "08": ("pH", "Rata-rata pH Menurut Quality", "")
    }
    prefix = choice[:2]
    if prefix == "01":
        fig = px.bar(qcounts, x="quality", y="jumlah", color="quality", text="jumlah", title="Jumlah Wine Berdasarkan Skor Quality", color_continuous_scale=["#f6b8ca", MAROON])
        fig.update_traces(textposition="outside")
    elif prefix == "02":
        fig = px.pie(qcounts, values="jumlah", names="quality", hole=.56, title="Proporsi Kategori Quality", color_discrete_sequence=PALETTE)
    elif prefix in ["03", "04"]:
        feature = "alcohol" if prefix == "03" else "pH"
        fig = px.histogram(filtered, x=feature, color="quality", nbins=28, title=f"Distribusi {feature} Menurut Quality", barmode="overlay", opacity=.74, color_discrete_sequence=PALETTE)
    elif prefix in bar_opts:
        feature, title, unit = bar_opts[prefix]
        means = filtered.groupby("quality", as_index=False)[feature].mean()
        fig = px.bar(means, x="quality", y=feature, color="quality", text_auto=".2f", title=title, color_continuous_scale=["#f2b9cb", MAROON])
        fig.update_traces(textposition="outside")
        if unit:
            fig.update_yaxes(title_text=unit)
    elif prefix in ["09", "10"]:
        feature = "alcohol" if prefix == "09" else "volatile.acidity"
        fig = px.box(filtered, x="quality", y=feature, color="quality", title=f"Sebaran {feature} pada Tiap Quality", color_discrete_sequence=PALETTE, points="outliers")
    elif prefix == "11":
        fig = px.scatter(filtered, x="alcohol", y="volatile.acidity", color="quality", opacity=.65, title="Alkohol vs Keasaman Volatil", color_continuous_scale="RdPu", hover_data=["pH", "sulphates"])
    elif prefix == "12":
        fig = px.scatter(filtered, x="pH", y="alcohol", color="quality", opacity=.65, title="pH vs Alkohol", color_continuous_scale="Tealrose", hover_data=["citric.acid", "density"])
    elif prefix == "13":
        corr = filtered.corr(numeric_only=True)
        fig = px.imshow(corr, zmin=-1, zmax=1, text_auto=".2f", color_continuous_scale="RdBu_r", title="Korelasi Pearson Antarvariabel", aspect="auto")
        fig.update_layout(height=670)
    else:
        # Z-score agar atribut berbeda satuan dapat dibandingkan dalam satu plot.
        cols = ["fixed.acidity", "volatile.acidity", "citric.acid", "residual.sugar", "pH", "alcohol"]
        standard = (filtered[cols] - raw[cols].mean()) / raw[cols].std().replace(0, 1)
        standard["quality"] = filtered["quality"].values
        profile = standard.groupby("quality", as_index=False).mean().melt(id_vars="quality", var_name="Atribut", value_name="Skor baku")
        fig = px.line(profile, x="Atribut", y="Skor baku", color="quality", markers=True, title="Profil Rata-rata Atribut per Quality (Z-score)", color_discrete_sequence=PALETTE)
    show_chart(fig)
    if prefix == "13":
        st.caption("Korelasi mengukur hubungan linear antarnilai, bukan bukti sebab-akibat.")
    if prefix == "14":
        st.caption("Nilai grafik telah distandardisasi (Z-score) menggunakan mean dan simpangan baku seluruh dataset.")
    st.markdown("**Tip presentasi:** Jelaskan terlebih dahulu grafik distribusi quality, lalu pilih rata-rata alkohol dan korelasi agar penonton melihat kemampuan interaktif website.")

elif page == "🧠 Prediksi Machine Learning":
    section_intro("MACHINE LEARNING LAB", "Eksperimen Prediksi Quality", "Demo model klasifikasi Random Forest dari atribut fisikokimia. Model berlatih pada data asli, tidak terpengaruh filter sidebar.")
    model, X_train, X_test, y_train, y_test, y_pred = train_model()
    acc = accuracy_score(y_test, y_pred)
    c1, c2, c3 = st.columns(3)
    c1.metric("Akurasi data uji", f"{acc:.1%}")
    c2.metric("Data latih", f"{len(X_train):,}")
    c3.metric("Data uji", f"{len(X_test):,}")
    info_box("<b>Metodologi:</b> Data dibagi 80% pelatihan dan 20% pengujian secara stratified dengan random_state=42. Random Forest menggunakan 150 pohon. Akurasi di atas adalah hasil pada data uji, bukan jaminan performa untuk sampel baru.")
    tab1, tab2, tab3 = st.tabs(["🧪 Coba Prediksi", "📉 Evaluasi Model", "🌿 Pentingnya Fitur"])
    with tab1:
        st.write("Atur karakteristik kimia di bawah untuk mencoba prediksi kelas quality.")
        inputs = {}
        c_left, c_right = st.columns(2)
        for i, col in enumerate(X_train.columns):
            with (c_left if i % 2 == 0 else c_right):
                mn = float(raw[col].min())
                mx = float(raw[col].max())
                med = float(raw[col].median())
                # Gunakan number_input agar input bisa disesuaikan presisi desimalnya.
                inputs[col] = st.number_input(col, min_value=mn, max_value=mx, value=med, format="%.4f", key=f"input_{col}")
        if st.button("🔮 Prediksi kualitas", type="primary", use_container_width=True):
            sample = pd.DataFrame([inputs], columns=X_train.columns)
            result = int(model.predict(sample)[0])
            prob = pd.DataFrame({"Skor": model.classes_.astype(int).astype(str), "Probabilitas": model.predict_proba(sample)[0]})
            st.success(f"Prediksi model: Quality {result}")
            st.caption("Probabilitas adalah keluaran model, bukan tingkat kepastian ilmiah atau penilaian kualitas resmi.")
            show_chart(px.bar(prob, x="Skor", y="Probabilitas", color="Probabilitas", title="Probabilitas Setiap Skor Quality", color_continuous_scale=["#edacbc", MAROON]))
    with tab2:
        labels = sorted(raw["quality"].astype(int).unique().tolist())
        mat = confusion_matrix(y_test, y_pred, labels=labels)
        fig = px.imshow(mat, x=labels, y=labels, text_auto=True, color_continuous_scale="RdPu", title="Confusion Matrix (Data Uji)", labels={"x":"Prediksi", "y":"Aktual", "color":"Jumlah"})
        show_chart(fig)
        st.dataframe(pd.DataFrame(classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)).T.round(3), use_container_width=True)
    with tab3:
        imp = pd.DataFrame({"Fitur": X_train.columns, "Importance": model.feature_importances_}).sort_values("Importance", ascending=True)
        show_chart(px.bar(imp, x="Importance", y="Fitur", orientation="h", color="Importance", title="Feature Importance — Random Forest", color_continuous_scale=["#d8b3c0", MAROON]))
        st.caption("Feature importance menunjukkan kontribusi dalam model, bukan hubungan kausal.")

else:
    section_intro("KEY TAKEAWAYS", "Insight & Tentang Proyek", "Ringkasan hasil eksplorasi dataset dan alur pengembangan aplikasi.")
    counts = raw["quality"].value_counts().sort_index()
    most_common = int(counts.idxmax())
    avg_alc = raw.groupby("quality")["alcohol"].mean()
    st.metric("Kategori terbanyak", f"Quality {most_common} · {int(counts.max())} sampel")
    st.metric("Rata-rata alkohol seluruh data", f"{raw['alcohol'].mean():.2f}%")
    st.metric("Rentang pH teramati", f"{raw['pH'].min():.2f} – {raw['pH'].max():.2f}")
    st.write("### Apa yang bisa kita pelajari?")
    st.write(f"Kategori yang paling banyak muncul adalah quality {most_common}. Rata-rata kadar alkohol quality 5 sekitar {avg_alc.get(5, float('nan')):.2f}% dan quality 7 sekitar {avg_alc.get(7, float('nan')):.2f}%. Ini merupakan perbandingan deskriptif, bukan bukti bahwa alkohol menyebabkan skor quality tertentu.")
    st.write("### Alur pembuatan")
    st.markdown("**Dataset CSV → Python & Pandas → Grafik Plotly → Streamlit → GitHub → Streamlit Community Cloud**")
    info_box("<b>Batasan:</b> Data ini hanya sampel wine merah dalam dataset pelatihan. Analisis grafik bersifat eksploratif. Model prediksi bersifat demonstrasi untuk pembelajaran Machine Learning dan tidak menggantikan pengujian kualitas profesional.")
    st.write("**Dibuat untuk tugas Machine Learning — Kelompok 5.**")

st.divider()
st.caption("© 2026 · Wine Quality Studio · Kelompok 5 | Streamlit Community Cloud")
