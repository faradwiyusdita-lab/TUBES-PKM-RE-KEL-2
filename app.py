import io
import json
import re
import numpy as np
import pandas as pd
import streamlit as st
import statsmodels.formula.api as smf
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="Analisis Padi Lampung", page_icon="🌾", layout="wide")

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

@st.cache_data
def load_data(year: int) -> pd.DataFrame:
    if year not in (2023, 2024, 2025):
        raise ValueError("Tahun harus 2023, 2024, atau 2025.")
    raw = pd.read_csv(io.StringIO(RAW_CSV), header=1)
    raw = raw.iloc[:, 1:] if raw.shape[1] == 11 else raw
    raw.columns = [
        "Kabupaten_Kota", "Luas_2023", "Luas_2024", "Luas_2025",
        "Produksi_2023", "Produksi_2024", "Produksi_2025",
        "Hujan_2023", "Hujan_2024", "Hujan_2025"
    ]
    raw = raw.dropna(subset=["Kabupaten_Kota"]).copy()
    data = pd.DataFrame({
        "Kabupaten_Kota": raw["Kabupaten_Kota"].str.strip(),
        "Luas_Panen": pd.to_numeric(raw[f"Luas_{year}"], errors="coerce"),
        "Produksi_Padi": pd.to_numeric(raw[f"Produksi_{year}"], errors="coerce"),
        "Curah_Hujan": pd.to_numeric(raw[f"Hujan_{year}"], errors="coerce")
    })
    if data.isna().any().any():
        raise ValueError("Dataset memiliki nilai kosong atau tidak valid.")
    return data.reset_index(drop=True)

def build_ols(data: pd.DataFrame):
    """Membangun regresi OLS: produksi padi ~ curah hujan + luas panen."""
    return smf.ols("Produksi_Padi ~ Curah_Hujan + Luas_Panen", data=data).fit()

def evaluate_model(model, data: pd.DataFrame) -> dict:
    """Menghitung MAE, RMSE, dan MAPE pada data yang digunakan untuk fitting."""
    actual = data["Produksi_Padi"].to_numpy()
    predicted = model.predict(data).to_numpy()
    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    nonzero = actual != 0
    mape = float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "prediksi": predicted}

def predict_new(model, rainfall: float, area: float) -> float:
    """Memprediksi produksi untuk input curah hujan (mm) dan luas panen (ha)."""
    if rainfall < 0 or area <= 0:
        raise ValueError("Curah hujan tidak boleh negatif dan luas panen harus lebih dari 0 ha.")
    new_data = pd.DataFrame({"Curah_Hujan": [rainfall], "Luas_Panen": [area]})
    return float(model.predict(new_data).iloc[0])

def normalize_name(name):
    if pd.isna(name):
        return ""
    value = re.sub(r"^(kab\.?|kabupaten|kota\s+adm\.?|kota)\s+", "", str(name).lower().strip())
    value = re.sub(r"\s+", " ", value)
    aliases = {
        "bandar lampung": "kota bandar lampung",
        "metro": "kota metro",
        "tulangbawang": "tulang bawang",
        "tubaba": "tulang bawang barat"
    }
    return aliases.get(value, value)

def make_map(data: pd.DataFrame, geojson, name_field: str, year: int):
    map_data = data.copy()
    map_data["Wilayah_Key"] = map_data["Kabupaten_Kota"].map(normalize_name)
    map_data["Kategori"] = pd.cut(
        map_data["Produksi_Padi"],
        bins=[-np.inf, 75000, 200000, np.inf],
        labels=["Rendah", "Sedang", "Tinggi"],
        right=True
    ).astype(str)
    values = map_data.set_index("Wilayah_Key")["Produksi_Padi"].to_dict()
    categories = map_data.set_index("Wilayah_Key")["Kategori"].to_dict()
    center = [-5.0, 105.2]
    fmap = folium.Map(location=center, zoom_start=7, tiles="CartoDB positron", control_scale=True)

    def style(feature):
        props = feature.get("properties", {})
        key = normalize_name(props.get(name_field, ""))
        category = categories.get(key, "")
        colors = {"Rendah": "#6BA5D9", "Sedang": "#F5BB4F", "Tinggi": "#E56C64"}
        return {"fillColor": colors.get(category, "#D9D9D9"), "color": "#ffffff",
                "weight": 1.2, "fillOpacity": 0.8}

    def popup(feature):
        props = feature.get("properties", {})
        key = normalize_name(props.get(name_field, ""))
        val = values.get(key)
        if val is None:
            return folium.Popup(f"{props.get(name_field, 'Wilayah')}: data tidak cocok", max_width=260)
        return folium.Popup(
            f"<b>{props.get(name_field, 'Wilayah')}</b><br>"
            f"Produksi {year}: {val:,.0f} ton<br>Kategori: {categories[key]}",
            max_width=260
        )

    folium.GeoJson(
        geojson, name="Produksi padi",
        style_function=style,
        highlight_function=lambda x: {"weight": 3, "color": "#334155", "fillOpacity": 0.95},
        tooltip=folium.GeoJsonTooltip(fields=[name_field], aliases=["Kabupaten/Kota:"]),
        popup=folium.GeoJsonPopup(fields=[name_field]),
    ).add_to(fmap)
    folium.LayerControl().add_to(fmap)
    return fmap

st.title("🌾 Analisis Produksi Padi Provinsi Lampung")
st.caption("Regresi linear berganda (OLS) berdasarkan curah hujan dan luas panen | Tahun 2023–2025")
st.info("Data pada aplikasi ini mengikuti dataset yang tertanam pada notebook yang diberikan. Hasil evaluasi MAE, RMSE, dan MAPE dihitung pada data pemodelan (in-sample), bukan data uji terpisah.")

with st.sidebar:
    st.header("Pengaturan analisis")
    year = st.selectbox("Pilih tahun", [2023, 2024, 2025], index=2)
    st.markdown("---")
    st.subheader("Simulasi prediksi")
    rainfall = st.number_input("Curah hujan (mm)", min_value=0.0, value=210.0, step=1.0)
    area = st.number_input("Luas panen (ha)", min_value=0.01, value=50000.0, step=100.0)

data = load_data(year)
model = build_ols(data)
metrics = evaluate_model(model, data)
data["Prediksi_OLS"] = np.round(metrics["prediksi"], 2)

total_actual = data["Produksi_Padi"].sum()
total_pred = data["Prediksi_OLS"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total produksi aktual", f"{total_actual:,.0f} ton")
c2.metric("R-squared", f"{model.rsquared:.4f}")
c3.metric("Adjusted R-squared", f"{model.rsquared_adj:.4f}")
c4.metric("MAPE (data pemodelan)", f"{metrics['MAPE']:.2f}%")

tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan & data", "Grafik", "Peta sebaran", "Model & simulasi"])

with tab1:
    st.subheader(f"Data kabupaten/kota tahun {year}")
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button(
        "Unduh data hasil analisis (CSV)",
        data=data.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"hasil_analisis_padi_lampung_{year}.csv",
        mime="text/csv"
    )
    st.subheader("Statistik deskriptif")
    st.dataframe(data[["Luas_Panen", "Produksi_Padi", "Curah_Hujan"]].describe().T, use_container_width=True)

with tab2:
    st.subheader("Produksi aktual dan prediksi OLS per kabupaten/kota")
    chart_data = data.sort_values("Produksi_Padi")
    fig = go.Figure()
    fig.add_bar(x=chart_data["Kabupaten_Kota"], y=chart_data["Produksi_Padi"], name="Aktual BPS")
    fig.add_bar(x=chart_data["Kabupaten_Kota"], y=chart_data["Prediksi_OLS"], name="Prediksi OLS")
    fig.update_layout(barmode="group", xaxis_title="Kabupaten/Kota", yaxis_title="Produksi padi (ton)", xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

    scatter = px.scatter(
        data, x="Produksi_Padi", y="Prediksi_OLS", text="Kabupaten_Kota",
        title=f"Kesesuaian produksi aktual dan prediksi OLS ({year})",
        labels={"Produksi_Padi": "Produksi aktual (ton)", "Prediksi_OLS": "Prediksi OLS (ton)"}
    )
    max_value = float(max(data["Produksi_Padi"].max(), data["Prediksi_OLS"].max()))
    scatter.add_shape(type="line", x0=0, y0=0, x1=max_value, y1=max_value, line={"dash": "dash", "color": "red"})
    st.plotly_chart(scatter, use_container_width=True)

with tab3:
    st.subheader(f"Peta produksi padi kabupaten/kota Lampung ({year})")
    st.write("Unggah GeoJSON batas administrasi kabupaten/kota Provinsi Lampung. Nama wilayah pada GeoJSON harus dapat dicocokkan dengan nama kabupaten/kota pada dataset.")
    geo_file = st.file_uploader("Unggah file GeoJSON", type=["geojson", "json"])
    if geo_file is not None:
        try:
            geojson = json.loads(geo_file.getvalue().decode("utf-8"))
            features = geojson.get("features", [])
            if not features:
                st.error("GeoJSON tidak memiliki features.")
            else:
                property_names = list(features[0].get("properties", {}).keys())
                name_candidates = [x for x in property_names if x.lower() in ["nama", "namobj", "kabupaten", "kabkota", "wadmkk", "name", "kabupaten_kota"]]
                default_idx = property_names.index(name_candidates[0]) if name_candidates else 0
                name_field = st.selectbox("Kolom nama wilayah pada GeoJSON", property_names, index=default_idx)
                fmap = make_map(data, geojson, name_field, year)
                st_folium(fmap, use_container_width=True, height=620)
                st.caption("Warna: biru = rendah (<75.000 ton), kuning = sedang (75.000–200.000 ton), merah = tinggi (>200.000 ton). Wilayah yang tidak cocok ditampilkan abu-abu.")
        except Exception as exc:
            st.error(f"Gagal membaca GeoJSON: {exc}")
    else:
        st.warning("Peta choropleth membutuhkan file batas wilayah GeoJSON. Unggah file GeoJSON Lampung untuk menampilkan batas kabupaten/kota dan warna kategori produksi.")

with tab4:
    st.subheader("Persamaan regresi linear berganda")
    params = model.params
    st.code(
        f"Produksi_Padi = {params['Intercept']:.4f} "
        f"+ ({params['Curah_Hujan']:.4f} × Curah_Hujan) "
        f"+ ({params['Luas_Panen']:.4f} × Luas_Panen)"
    )
    col1, col2 = st.columns(2)
    col1.metric("MAE", f"{metrics['MAE']:,.2f} ton")
    col2.metric("RMSE", f"{metrics['RMSE']:,.2f} ton")
    st.subheader("Koefisien dan signifikansi")
    coef = pd.DataFrame({"Koefisien": model.params, "P-value": model.pvalues})
    st.dataframe(coef, use_container_width=True)
    st.subheader("Simulasi prediksi")
    try:
        prediction = predict_new(model, rainfall, area)
        st.success(f"Estimasi produksi padi: **{prediction:,.2f} ton**")
    except ValueError as exc:
        st.error(str(exc))
    with st.expander("Ringkasan statistik OLS lengkap"):
        st.text(model.summary().as_text())

st.markdown("---")
st.caption("Catatan: model dibangun terpisah untuk tahun yang dipilih. Interpretasi hubungan statistik tidak otomatis membuktikan hubungan sebab-akibat.")
