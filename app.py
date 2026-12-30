from pathlib import Path
import io
import numpy as np
import pandas as pd
import streamlit as st
import statsmodels.formula.api as smf
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# KONFIGURASI APLIKASI
# ============================================================
BASE_DIR = Path(__file__).parent
ASSET_DIR = BASE_DIR / "assets"
YEARS = [2023, 2024, 2025]

st.set_page_config(
    page_title="PadiLampung | Dashboard Analisis OLS",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Dataset yang sama dengan notebook Google Colab.
RAW_CSV = """Kabupaten/Kota,Luas Panen Tanaman Padi (ha) (Ha),,,Rekap Produksi Padi (ton) (Ton),,,Curah Hujan (mm),,
,2023,2024,2025,2023,2024,2025,2023,2024,2025
Lampung Barat,13514,13405,11638,70923,63046,59774,157,256,241
Tanggamus,25431,23943,25801,147163,135017,147440,162,231,251
Lampung Selatan,52334,57885,76006,294549,317834,460853,134,182,205
Lampung Timur,94070,93340,98026,475668,482716,526198,173,190,211
Lampung Tengah,108130,107705,121929,608009,614017,694734,171,204,218
Lampung Utara,17835,15093,23689,72391,63179,107276,173,230,233
Way Kanan,18721,19986,25712,84631,95711,119142,180,229,233
Tulangbawang,72025,75344,75524,319194,375140,383194,173,262,228
Pesawaran,23010,21910,30348,121693,115934,157354,144,183,200
Pringsewu,21753,22651,24882,128638,143903,154782,127,172,172
Mesuji,56726,56395,51901,296527,271572,282558,176,206,209
Tulang Bawang Barat,9943,7283,11561,45954,29539,53623,196,174,195
Pesisir Barat,10860,11091,13582,60121,51619,72007,187,245,272
Kota Bandar Lampung,478,531,630,2444,2716,3365,134,212,207
Kota Metro,5279,5154,4786,29993,29404,30328,148,182,194"""

# ============================================================
# FUNGSI PENGOLAHAN DATA DAN MODEL
# ============================================================
@st.cache_data
def muat_dan_bersihkan_data(tahun_target: int) -> pd.DataFrame:
    """Membaca dan membersihkan data padi untuk tahun terpilih.

    Parameters
    ----------
    tahun_target : int
        Tahun data yang dianalisis; harus 2023, 2024, atau 2025.

    Returns
    -------
    pandas.DataFrame
        Data bersih dengan kolom Kabupaten_Kota, Luas_Panen,
        Produksi_Padi, dan Curah_Hujan.

    Raises
    ------
    ValueError
        Jika tahun tidak tersedia atau terdapat data tidak valid.
    """
    if tahun_target not in YEARS:
        raise ValueError("Tahun harus 2023, 2024, atau 2025.")
    raw = pd.read_csv(io.StringIO(RAW_CSV), header=1)
    if raw.shape[1] == 11:
        raw = raw.iloc[:, 1:]
    raw.columns = [
        "Kabupaten_Kota", "Luas_2023", "Luas_2024", "Luas_2025",
        "Produksi_2023", "Produksi_2024", "Produksi_2025",
        "Hujan_2023", "Hujan_2024", "Hujan_2025",
    ]
    raw = raw.dropna(subset=["Kabupaten_Kota"]).copy()
    result = pd.DataFrame({
        "Kabupaten_Kota": raw["Kabupaten_Kota"].astype(str).str.strip(),
        "Luas_Panen": pd.to_numeric(raw[f"Luas_{tahun_target}"], errors="coerce"),
        "Produksi_Padi": pd.to_numeric(raw[f"Produksi_{tahun_target}"], errors="coerce"),
        "Curah_Hujan": pd.to_numeric(raw[f"Hujan_{tahun_target}"], errors="coerce"),
    })
    if result.isna().any().any():
        raise ValueError("Terdapat data kosong atau tidak valid pada dataset.")
    return result.reset_index(drop=True)


def bangun_model_ols(data: pd.DataFrame):
    """Membangun model OLS dari curah hujan dan luas panen.

    Parameters
    ----------
    data : pandas.DataFrame
        Data bersih yang memiliki Produksi_Padi, Curah_Hujan,
        dan Luas_Panen.

    Returns
    -------
    statsmodels.regression.linear_model.RegressionResultsWrapper
        Model regresi linear berganda yang telah di-fit.
    """
    return smf.ols("Produksi_Padi ~ Curah_Hujan + Luas_Panen", data=data).fit()


def evaluasi_dan_prediksi(model, data: pd.DataFrame) -> dict:
    """Menghitung MAE, RMSE, MAPE, dan nilai prediksi data.

    Parameters
    ----------
    model : RegressionResultsWrapper
        Model OLS yang sudah dibangun.
    data : pandas.DataFrame
        Data aktual untuk evaluasi.

    Returns
    -------
    dict
        Nilai MAE, RMSE, MAPE, dan array prediksi.
        Metrik dihitung pada data pemodelan (in-sample).
    """
    actual = data["Produksi_Padi"].to_numpy(dtype=float)
    predicted = model.predict(data).to_numpy(dtype=float)
    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    nonzero = actual != 0
    mape = float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "prediksi": predicted}


def prediksi_data_baru(model, curah_hujan: float, luas_panen: float) -> float:
    """Memprediksi produksi padi dari curah hujan dan luas panen.

    Parameters
    ----------
    model : RegressionResultsWrapper
        Model OLS hasil pemodelan.
    curah_hujan : float
        Curah hujan dalam mm, tidak boleh negatif.
    luas_panen : float
        Luas panen dalam hektare, harus lebih dari nol.

    Returns
    -------
    float
        Estimasi produksi padi dalam ton.

    Raises
    ------
    ValueError
        Jika nilai input berada di luar batas yang diperbolehkan.
    """
    if curah_hujan < 0 or luas_panen <= 0:
        raise ValueError("Curah hujan tidak boleh negatif dan luas panen harus lebih dari 0 ha.")
    baru = pd.DataFrame({"Curah_Hujan": [curah_hujan], "Luas_Panen": [luas_panen]})
    return float(model.predict(baru).iloc[0])


@st.cache_data
def hitung_semua_tahun():
    hasil = {}
    for tahun in YEARS:
        data = muat_dan_bersihkan_data(tahun)
        model = bangun_model_ols(data)
        evaluasi = evaluasi_dan_prediksi(model, data)
        data["Prediksi_OLS"] = np.round(evaluasi["prediksi"], 2)
        hasil[tahun] = {"data": data, "model": model, "evaluasi": evaluasi}
    return hasil


# ============================================================
# TAMPILAN DAN GAYA
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: 'DM Sans', sans-serif;}
.block-container {padding-top: 1.3rem; padding-bottom: 2.5rem; max-width: 1440px;}
[data-testid="stHeader"] {background: rgba(0,0,0,0);}
.hero {background: linear-gradient(120deg,#102b24 0%,#174c3a 58%,#28704f 100%); padding: 28px 32px; border-radius: 22px; color: white; margin-bottom: 20px; box-shadow: 0 12px 28px rgba(20,70,50,.16);}
.hero-kicker {font-size: 12px; font-weight: 700; letter-spacing: 1.7px; text-transform: uppercase; color:#b9e4c9; margin-bottom:8px;}
.hero h1 {font-family:Manrope,sans-serif; font-size: clamp(26px,3vw,38px); line-height:1.2; margin:0; color:#fff;}
.hero p {color:#d9eee2; margin:9px 0 0 0; font-size:14px;}
.section-head {font-family:Manrope,sans-serif; font-weight:800; color:#17372b; font-size:23px; margin: 4px 0 5px 0;}
.section-sub {color:#687a70; font-size:13px; margin-bottom:14px;}
.metric-card {background:#fff; border:1px solid #e4ebe6; border-radius:16px; padding:17px 18px; box-shadow:0 4px 14px rgba(26,55,42,.045); min-height:104px;}
.metric-label {font-size:12px; color:#6a7a70; font-weight:600; margin-bottom:8px;}
.metric-value {font-family:Manrope,sans-serif; font-size:25px; font-weight:800; color:#173b2c; line-height:1.1;}
.metric-note {font-size:11px; color:#89968e; margin-top:7px;}
.map-shell {background:#fff; border:1px solid #e5ebe7; border-radius:20px; padding:14px 16px 10px 16px; box-shadow:0 8px 24px rgba(22,53,38,.06);}
.legend {display:flex; flex-wrap:wrap; gap:12px; align-items:center; background:#f5f8f5; border:1px solid #e6eee8; padding:12px 15px; border-radius:12px; color:#34473c; font-size:12px; margin-top:10px;}
.dot {display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px;}
div[data-testid="stRadio"] > div {gap: 8px;}
div[data-testid="stRadio"] label {background:#edf4ef; border:1px solid #dce9df; border-radius:12px; padding:8px 18px; font-weight:700;}
div[data-testid="stRadio"] label:has(input:checked) {background:#1d6044; border-color:#1d6044; color:white;}
.stTabs [data-baseweb="tab-list"] {gap:8px; background:#f1f5f2; padding:6px; border-radius:13px;}
.stTabs [data-baseweb="tab"] {border-radius:9px; padding:9px 16px; font-weight:650;}
.stTabs [aria-selected="true"] {background:white; color:#155b3b;}
div[data-testid="stPlotlyChart"] {background:#fff; border:1px solid #e8eee9; border-radius:16px; padding:8px;}
div[data-testid="stDataFrame"] {border:1px solid #e4ebe6; border-radius:12px; overflow:hidden;}
.small-note {font-size:11px; color:#78877e;}
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER + PILIH TAHUN DENGAN KLIK
# ============================================================
st.markdown("""
<div class="hero">
  <div class="hero-kicker">Dashboard riset · Provinsi Lampung</div>
  <h1>🌾 Analisis Prediksi Produksi Padi</h1>
  <p>Regresi Linear Berganda (OLS) berdasarkan curah hujan dan luas panen · Periode 2023–2025</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-head">Pilih tahun analisis</div><div class="section-sub">Klik salah satu tahun. Peta, indikator, tabel, dan grafik akan mengikuti tahun yang dipilih secara otomatis.</div>', unsafe_allow_html=True)
year = st.radio("Tahun", YEARS, index=2, horizontal=True, format_func=lambda y: f"TAHUN {y}", label_visibility="collapsed")

all_results = hitung_semua_tahun()
data = all_results[year]["data"].copy()
model = all_results[year]["model"]
metrics = all_results[year]["evaluasi"]
total = int(data["Produksi_Padi"].sum())

# Kartu indikator ringkas
k1, k2, k3, k4 = st.columns(4)
items = [
    ("TOTAL PRODUKSI PADI", f"{total:,.0f} ton", f"Akumulasi 15 kabupaten/kota · {year}"),
    ("R-SQUARED", f"{model.rsquared:.4f}", "Proporsi variasi yang dijelaskan model"),
    ("ADJUSTED R-SQUARED", f"{model.rsquared_adj:.4f}", "Koefisien determinasi terkoreksi"),
    ("MAPE · IN-SAMPLE", f"{metrics['MAPE']:.2f}%", "Evaluasi pada data pemodelan"),
]
for col, (label, value, note) in zip([k1,k2,k3,k4], items):
    col.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

st.write("")
# ============================================================
# PETA ASLI OUTPUT COLAB - LANGSUNG TERSEDIA, TANPA UPLOAD
# ============================================================
st.markdown(f'<div class="section-head">Peta persebaran produksi padi · {year}</div><div class="section-sub">Peta batas kabupaten/kota dan pewarnaan wilayah menggunakan hasil peta dari notebook Google Colab. Tidak perlu mengunggah GeoJSON.</div>', unsafe_allow_html=True)
map_path = ASSET_DIR / f"peta_lampung_{year}.png"
with st.container(border=True):
    st.image(str(map_path), use_container_width=True)
    st.markdown("""
    <div class="legend">
      <strong>Keterangan kategori produksi:</strong>
      <span><i class="dot" style="background:#6aa5d8"></i>Rendah</span>
      <span><i class="dot" style="background:#f4bd4e"></i>Sedang</span>
      <span><i class="dot" style="background:#e66c67"></i>Tinggi</span>
      <span class="small-note">Kategori dan label mengikuti peta output Colab.</span>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# TAB ANALISIS
# ============================================================
tab_data, tab_grafik, tab_model = st.tabs(["📋 Data & ringkasan", "📈 Grafik analisis", "🧮 Model & simulasi"])

with tab_data:
    st.markdown(f'<div class="section-head">Data kabupaten/kota tahun {year}</div>', unsafe_allow_html=True)
    st.dataframe(data, use_container_width=True, hide_index=True,
                 column_config={
                     "Luas_Panen": st.column_config.NumberColumn("Luas panen (ha)", format="%,.0f"),
                     "Produksi_Padi": st.column_config.NumberColumn("Produksi padi (ton)", format="%,.0f"),
                     "Curah_Hujan": st.column_config.NumberColumn("Curah hujan (mm)", format="%,.0f"),
                     "Prediksi_OLS": st.column_config.NumberColumn("Prediksi OLS (ton)", format="%,.2f"),
                 })
    st.download_button("⬇ Unduh data tahun ini (CSV)", data.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"analisis_padi_lampung_{year}.csv", mime="text/csv")
    st.markdown("#### Statistik deskriptif")
    st.dataframe(data[["Luas_Panen", "Produksi_Padi", "Curah_Hujan", "Prediksi_OLS"]].describe().T,
                 use_container_width=True)

with tab_grafik:
    st.markdown('<div class="section-head">Visualisasi hasil analisis</div><div class="section-sub">Grafik berikut mempertahankan visualisasi evaluasi dari output Google Colab.</div>', unsafe_allow_html=True)
    st.markdown("**Perbandingan aktual dan prediksi OLS serta kesesuaian model untuk 2023–2025**")
    st.image(str(ASSET_DIR / "grafik_evaluasi_ols_2023_2025.png"), use_container_width=True)
    st.markdown("**Ringkasan total produksi dan tren MAPE**")
    st.image(str(ASSET_DIR / "grafik_ringkasan_ols_2023_2025.png"), use_container_width=True)
    st.divider()
    st.markdown(f'<div class="section-head">Grafik interaktif tahun {year}</div>', unsafe_allow_html=True)
    sorted_data = data.sort_values("Produksi_Padi", ascending=True)
    fig = go.Figure()
    fig.add_bar(y=sorted_data["Kabupaten_Kota"], x=sorted_data["Produksi_Padi"], orientation="h", name="Aktual BPS", marker_color="#245f9e")
    fig.add_bar(y=sorted_data["Kabupaten_Kota"], x=sorted_data["Prediksi_OLS"], orientation="h", name="Prediksi OLS", marker_color="#2c9b58")
    fig.update_layout(barmode="group", height=560, margin=dict(l=12,r=18,t=35,b=20),
                      xaxis_title="Produksi padi (ton)", yaxis_title="", legend_title="", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    scatter = px.scatter(data, x="Produksi_Padi", y="Prediksi_OLS", text="Kabupaten_Kota",
                         labels={"Produksi_Padi":"Produksi aktual (ton)","Prediksi_OLS":"Prediksi OLS (ton)"},
                         title=f"Kesesuaian produksi aktual dan prediksi OLS · {year}",
                         color_discrete_sequence=["#16865a"])
    lim = float(max(data["Produksi_Padi"].max(), data["Prediksi_OLS"].max()) * 1.05)
    scatter.add_shape(type="line", x0=0, y0=0, x1=lim, y1=lim, line=dict(color="#dc625d", dash="dash", width=2))
    scatter.update_traces(textposition="top center")
    scatter.update_layout(height=520, template="plotly_white", margin=dict(l=15,r=15,t=55,b=25))
    st.plotly_chart(scatter, use_container_width=True)

with tab_model:
    st.markdown(f'<div class="section-head">Model regresi linear berganda · {year}</div>', unsafe_allow_html=True)
    params = model.params
    st.code(f"Produksi_Padi = {params['Intercept']:.4f} + ({params['Curah_Hujan']:.4f} × Curah_Hujan) + ({params['Luas_Panen']:.4f} × Luas_Panen)")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{metrics['MAE']:,.2f} ton")
    c2.metric("RMSE", f"{metrics['RMSE']:,.2f} ton")
    c3.metric("MAPE", f"{metrics['MAPE']:.2f}%")
    st.markdown("#### Koefisien dan signifikansi")
    coef = pd.DataFrame({"Koefisien": model.params, "P-value": model.pvalues})
    st.dataframe(coef, use_container_width=True)

    st.markdown("#### Simulasi prediksi produksi")
    left, right = st.columns(2)
    rainfall = left.number_input("Curah hujan (mm)", min_value=0.0, value=210.0, step=1.0)
    area = right.number_input("Luas panen (ha)", min_value=0.01, value=50000.0, step=100.0)
    if st.button("Hitung prediksi", type="primary"):
        try:
            prediction = prediksi_data_baru(model, rainfall, area)
            st.success(f"Estimasi produksi padi: {prediction:,.2f} ton")
        except ValueError as exc:
            st.error(str(exc))
    with st.expander("Lihat ringkasan statistik OLS lengkap"):
        st.text(model.summary().as_text())

st.markdown("---")
st.caption("Sumber data: dataset BPS/BMKG Provinsi Lampung yang digunakan pada notebook. Catatan metodologis: MAE, RMSE, dan MAPE dihitung pada data pemodelan (in-sample), bukan pada data uji terpisah. Model dibangun secara terpisah untuk setiap tahun.")
