import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge

# ---------------------------------------------------------
# 1. Page Configuration
# ---------------------------------------------------------
is_embed = str(st.query_params.get("embed", "false")).lower() == "true"

st.set_page_config(
    page_title="Marching Pose - Sales & Order Analytics",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="collapsed" if is_embed else "expanded",
)

NAVY_900 = "#071527"
GOLD_600 = "#b47b1b"
GOLD_400 = "#e2bd34"
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def style_dark_chart(fig: go.Figure, height: int = 390, show_legend: bool = False) -> go.Figure:
    """Menjaga tampilan grafik tetap bersih dan serasi dengan tema gelap sebelumnya."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        showlegend=show_legend,
        margin=dict(l=12, r=24, t=44, b=16),
    )
    return fig


# ---------------------------------------------------------
# 2. Data Loading, Preprocessing & Cached ML Models
# ---------------------------------------------------------
def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan dan menstandarisasi kolom dataset transaksi Marching Pose."""
    df_clean = df.copy()

    if "Tanggal" in df_clean.columns:
        df_clean = df_clean.rename(columns={"Tanggal": "Tanggal_Pesanan"})
    elif "Unnamed: 1" in df_clean.columns:
        df_clean = df_clean.rename(columns={"Unnamed: 1": "Tanggal_Pesanan"})
    elif "" in df_clean.columns:
        df_clean = df_clean.rename(columns={"": "Tanggal_Pesanan"})

    if "Tanggal_Pesanan" in df_clean.columns:
        df_clean["Tanggal_Pesanan"] = pd.to_datetime(df_clean["Tanggal_Pesanan"], errors="coerce")
        df_clean["Tahun"] = df_clean["Tanggal_Pesanan"].dt.year
        df_clean["Bulan"] = df_clean["Tanggal_Pesanan"].dt.month
        df_clean["Bulan_Tahun"] = df_clean["Tanggal_Pesanan"].dt.to_period("M").astype(str)
        df_clean["Nama_Bulan"] = df_clean["Tanggal_Pesanan"].dt.strftime("%b")

    str_cols = df_clean.select_dtypes(include=["object", "string"]).columns
    for c in str_cols:
        df_clean[c] = df_clean[c].astype(str).str.strip()

    if "Kategori_Pelanggan" in df_clean.columns:
        df_clean["Kategori_Pelanggan"] = df_clean["Kategori_Pelanggan"].replace({
            "Sekolah Kedinasan/ Taruna": "Sekolah Kedinasan / Taruna",
            "nan": "Umum / Komunitas",
        })

    if "Jumlah" in df_clean.columns and "Harga_Satuan" in df_clean.columns:
        df_clean["Jumlah"] = pd.to_numeric(df_clean["Jumlah"], errors="coerce").fillna(0).astype("int64")
        df_clean["Harga_Satuan"] = pd.to_numeric(df_clean["Harga_Satuan"], errors="coerce").fillna(0).astype("int64")
        if "Total_Harga" not in df_clean.columns or df_clean["Total_Harga"].isna().any():
            df_clean["Total_Harga"] = (df_clean["Jumlah"] * df_clean["Harga_Satuan"]).astype("int64")
        else:
            df_clean["Total_Harga"] = pd.to_numeric(df_clean["Total_Harga"], errors="coerce")
            mask_na = df_clean["Total_Harga"].isna()
            if mask_na.any():
                df_clean.loc[mask_na, "Total_Harga"] = df_clean.loc[mask_na, "Jumlah"] * df_clean.loc[mask_na, "Harga_Satuan"]
            df_clean["Total_Harga"] = df_clean["Total_Harga"].astype("int64")

    if "Sumber_Data" not in df_clean.columns:
        df_clean["Sumber_Data"] = "Asli"
    if "Keterangan_Order" not in df_clean.columns:
        df_clean["Keterangan_Order"] = "Baru"
    if "Momen_Kebutuhan" not in df_clean.columns:
        df_clean["Momen_Kebutuhan"] = "Inventaris"

    return df_clean


@st.cache_data
def load_default_data() -> pd.DataFrame:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    candidates = [
        os.path.join(current_dir, "main_data.csv"),
        "dashboard/main_data.csv",
        "../dashboard/main_data.csv",
        os.path.join(project_root, "data", "processed", "data_gabungan.csv"),
        "data/processed/data_gabungan.csv",
        "../data/processed/data_gabungan.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            return preprocess_dataset(pd.read_csv(path))
    raise FileNotFoundError(
        "File dashboard/main_data.csv maupun data/processed/data_gabungan.csv tidak ditemukan."
    )


@st.cache_data
def load_catatan_data() -> pd.DataFrame:
    """Dokumentasi metodologi penyesuaian ekonomi makro (2015–2026) & batasan data simulasi."""
    return pd.DataFrame([
        ("Tujuan Dokumentasi", "Menjelaskan sumber, metodologi penyesuaian ekonomi makro Indonesia (2015–2026), dan keterbatasan dataset untuk Capstone Asah 2026."),
        ("Komposisi Dataset", "\"Asli\" = 149 baris transaksi nyata UMKM (Jan 2025 – Jul 2026). \"Simulasi\" = 6.000 baris data sintetis (Jan 2015 – Nov 2026). Total = 6.149 baris. Filter kolom Sumber_Data untuk memisahkan keduanya."),
        ("Asumsi 1: Harga & Inflasi RI (2015–2026)", "Harga satuan diskalakan mengikuti tren inflasi tahunan BPS RI, kurs USD/IDR (komponen logam/tiup impor), kenaikan PPN 11% (2022), serta stagnasi pandemi 2020–2021. Indeks relatif katalog 2026 (1.00): 2015 (0.725) hingga 2026 (1.000)."),
        ("Asumsi 2: Dampak Pandemi COVID-19 (2020–2021)", "Pada 2020 volume pesanan simulasi anjlok ~75% (145 transaksi) dan pesanan paket lengkap sangat jarang (PSBB, sekolah daring, tanpa pawai/lomba). Pada 2021 (235 transaksi) sempat turun lagi saat PPKM Darurat Jul–Agt 2021 sebelum pulih bertahap di Q4 2021 dan melonjak 2022–2026."),
        ("Asumsi 3: Musiman & Momen Kebutuhan", "Lonjakan pesanan terjadi pada Juni–Agustus (menjelang tahun ajaran baru & HUT RI 17 Agustus) serta 1–4 minggu sebelum Idul Fitri untuk momen Takbiran."),
        ("Asumsi 4: Pelanggan & Lokasi Indonesia", "Nama sekolah (TK/SD/SMP/SMA/Kedinasan), instansi pemerintah, komunitas, toko musik, serta alamat menggunakan pola penamaan Indonesia nyata dari 7 wilayah geografis, dengan nomor HP disamarkan (XXXX)."),
        ("Keterbatasan Data", "Baris berlabel 'Simulasi' tetap merupakan data sintetis untuk kebutuhan pemodelan & visualisasi jangka panjang (2015–2026) dan tidak boleh diklaim sebagai catatan pembukuan nyata UMKM."),
    ], columns=["Item", "Keterangan"])


@st.cache_resource
def train_priority_model(df_tuple_key: int, df_train_ref: pd.DataFrame):
    """Melatih model Random Forest Classifier untuk deteksi prioritas pesanan."""
    df_m = df_train_ref.copy()
    df_m["Is_High"] = ((df_m["Total_Harga"] >= 3_000_000) | (df_m["Jumlah"] >= 15)).astype(int)
    feats = ["Kategori_Produk", "Kategori_Pelanggan", "Wilayah", "Momen_Kebutuhan"]
    preprocessor = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), feats)]
    )
    pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)),
    ])
    pipe.fit(df_m[feats], df_m["Is_High"])
    return pipe


@st.cache_resource
def train_demand_model(df_tuple_key: int, df_sim_ref: pd.DataFrame):
    """Melatih model Ridge Regression peramalan unit bulanan berbasis pola 2015–2026."""
    mo_agg = (
        df_sim_ref.groupby(["Tahun", "Bulan", "Bulan_Tahun"])
        .agg(Total_Unit=("Jumlah", "sum"))
        .reset_index()
        .sort_values(by=["Tahun", "Bulan"])
        .reset_index(drop=True)
    )
    mo_agg["Is_Peak_Season"] = mo_agg["Bulan"].isin([6, 7, 8]).astype(int)
    mo_agg["Is_Covid"] = mo_agg["Tahun"].isin([2020, 2021]).astype(int)
    mo_agg["Bulan_Sin"] = np.sin(2 * np.pi * mo_agg["Bulan"] / 12)
    mo_agg["Bulan_Cos"] = np.cos(2 * np.pi * mo_agg["Bulan"] / 12)
    mo_agg["Trend_Index"] = np.arange(len(mo_agg))
    mo_agg["Lag_1_Unit"] = mo_agg["Total_Unit"].shift(1)
    mo_agg["Lag_2_Unit"] = mo_agg["Total_Unit"].shift(2)
    mo_agg["Lag_12_Unit"] = mo_agg["Total_Unit"].shift(12)
    mo_agg["Rolling_3M_Unit"] = mo_agg["Total_Unit"].shift(1).rolling(3).mean()

    mo_clean = mo_agg.dropna().reset_index(drop=True)
    reg_feats = [
        "Bulan", "Is_Peak_Season", "Is_Covid", "Bulan_Sin", "Bulan_Cos",
        "Trend_Index", "Lag_1_Unit", "Lag_2_Unit", "Lag_12_Unit", "Rolling_3M_Unit",
    ]
    ridge = Ridge(alpha=1.0)
    ridge.fit(mo_clean[reg_feats], mo_clean["Total_Unit"])
    return ridge, mo_clean


def format_rupiah_short(val: float) -> str:
    if val >= 1e9:
        return f"Rp {val / 1e9:,.2f} M"
    if val >= 1e6:
        return f"Rp {val / 1e6:,.2f} Jt"
    return f"Rp {val:,.0f}"


# ---------------------------------------------------------
# 3. Sidebar: Brand Logo, Navigation & Filters
# ---------------------------------------------------------
NAV_PAGES = [
    "Ringkasan Bisnis",
    "Portofolio Produk (PB1)",
    "Tren & Musiman (PB2)",
    "Segmen & Wilayah (PB3)",
    "Makro & Inflasi (PB4)",
    "RFM & Rekomendasi",
    "Prediksi Machine Learning",
    "Informasi Dataset & Tim",
]

NAV_LABELS = {
    "Ringkasan Bisnis": ":material/dashboard: Ringkasan Bisnis",
    "Portofolio Produk (PB1)": ":material/inventory_2: Portofolio Produk (PB1)",
    "Tren & Musiman (PB2)": ":material/trending_up: Tren & Musiman (PB2)",
    "Segmen & Wilayah (PB3)": ":material/groups: Segmen & Wilayah (PB3)",
    "Makro & Inflasi (PB4)": ":material/public: Makro & Inflasi (PB4)",
    "RFM & Rekomendasi": ":material/workspace_premium: RFM & Rekomendasi",
    "Prediksi Machine Learning": ":material/auto_awesome: Prediksi Machine Learning",
    "Informasi Dataset & Tim": ":material/info: Informasi Dataset & Tim",
}

current_dir = os.path.dirname(os.path.abspath(__file__))
logo_path = os.path.join(current_dir, "logo.jpg")

with st.sidebar:
    # 1. Brand Logo Header
    if os.path.exists(logo_path):
        b_col1, b_col2 = st.columns([1, 3], vertical_alignment="center")
        with b_col1:
            st.image(logo_path, width=48, alt="Logo Marching Pose")
        with b_col2:
            st.markdown(
                "<div style='line-height:1.15;'>"
                "<div style='font-size:1.05rem;font-weight:800;letter-spacing:0.04em;color:#f8fafc;'>MARCHING POSE</div>"
                "<div style='font-size:0.68rem;font-weight:700;letter-spacing:0.12em;color:#e2bd34;margin-top:2px;'>ALL ABOUT MARCHING</div>"
                "</div>",
                unsafe_allow_html=True,
            )
    else:
        st.title("Marching Pose")
    st.caption("Analisis penjualan, pola musiman, dan dinamika makro (2015–2026)")
    st.divider()

    # 2. Navigasi Sidebar
    st.caption("NAVIGASI")
    active_page = st.radio(
        "Navigasi halaman",
        options=NAV_PAGES,
        format_func=lambda p: NAV_LABELS[p],
        index=0,
        key="sidebar_nav_page",
        label_visibility="collapsed",
    )
    st.divider()

    # 3. Sumber Data & Filter (tetap seperti versi sebelumnya)
    st.subheader("Sumber data")
    uploaded_file = st.file_uploader(
        "Unggah data baru (.csv / .xlsx)",
        type=["csv", "xlsx"],
        key="data_uploader",
        help="Mendukung file CSV atau Excel (sheet Data_Mentah_Pesanan) untuk memperbarui seluruh grafik dan metrik.",
    )

    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                uploaded_raw = pd.read_csv(uploaded_file)
            else:
                xl = pd.ExcelFile(uploaded_file)
                target_sheet = "Data_Mentah_Pesanan" if "Data_Mentah_Pesanan" in xl.sheet_names else xl.sheet_names[0]
                uploaded_raw = pd.read_excel(xl, sheet_name=target_sheet)
            df_source = preprocess_dataset(uploaded_raw)
            st.success(f"Data diperbarui: {uploaded_file.name} ({len(df_source):,} baris)")
        except Exception as err:
            st.error(f"Gagal memproses file: {err}. Kembali memuat dataset bawaan.")
            df_source = load_default_data()
    else:
        df_source = load_default_data()
        st.info(f"Menggunakan dataset bawaan ({len(df_source):,} baris).")

    counts_src = df_source["Sumber_Data"].value_counts().to_dict()
    n_asli = counts_src.get("Asli", 0)
    n_sim = counts_src.get("Simulasi", 0)

    scope_options = []
    if n_asli > 0:
        scope_options.append(f"Data Riil Operasional ({n_asli:,} Transaksi)")
    if n_sim > 0:
        scope_options.append(f"Data Simulasi Makro 2015–2026 ({n_sim:,} Transaksi)")
    if n_asli > 0 and n_sim > 0:
        scope_options.append(f"Seluruh Data Gabungan ({len(df_source):,} Transaksi)")

    if len(scope_options) > 1:
        data_scope = st.radio(
            "Lingkup data",
            options=scope_options,
            index=0,
            key="data_scope_radio",
            help="Data riil (Asli) menggambarkan transaksi aktual UMKM; data simulasi dipakai untuk tren jangka panjang dan pemodelan.",
        )
        if data_scope.startswith("Data Riil"):
            df_active = df_source[df_source["Sumber_Data"] == "Asli"].copy()
            active_mode = "Asli"
        elif data_scope.startswith("Data Simulasi"):
            df_active = df_source[df_source["Sumber_Data"] == "Simulasi"].copy()
            active_mode = "Simulasi"
        else:
            df_active = df_source.copy()
            active_mode = "Gabungan"
    else:
        df_active = df_source.copy()
        active_mode = "Asli" if n_asli > 0 else "Simulasi"

    st.divider()
    st.subheader("Filter")

    min_avail_date = df_active["Tanggal_Pesanan"].min().date()
    max_avail_date = df_active["Tanggal_Pesanan"].max().date()
    selected_date_range = st.date_input(
        "Rentang tanggal",
        value=(min_avail_date, max_avail_date),
        min_value=min_avail_date,
        max_value=max_avail_date,
        format="DD/MM/YYYY",
        key=f"filter_date_range_{active_mode}",
        help="Pilih tanggal mulai dan akhir transaksi.",
    )
    if isinstance(selected_date_range, tuple) and len(selected_date_range) == 2:
        start_date, end_date = selected_date_range
    elif isinstance(selected_date_range, tuple) and len(selected_date_range) == 1:
        start_date, end_date = selected_date_range[0], max_avail_date
    else:
        start_date, end_date = selected_date_range, selected_date_range

    available_categories = sorted(df_active["Kategori_Produk"].dropna().unique().tolist())
    selected_categories = st.multiselect(
        "Kategori produk",
        options=available_categories,
        default=available_categories,
        key=f"filter_categories_{active_mode}",
    )

    available_regions = sorted(df_active["Wilayah"].dropna().unique().tolist())
    selected_regions = st.multiselect(
        "Wilayah pengiriman",
        options=available_regions,
        default=available_regions,
        key=f"filter_regions_{active_mode}",
    )

    available_cust_types = sorted(df_active["Kategori_Pelanggan"].dropna().unique().tolist())
    selected_cust_types = st.multiselect(
        "Segmen pelanggan",
        options=available_cust_types,
        default=available_cust_types,
        key=f"filter_cust_types_{active_mode}",
    )

# Filter Logic
filtered_df = df_active[
    (df_active["Tanggal_Pesanan"].dt.date >= start_date)
    & (df_active["Tanggal_Pesanan"].dt.date <= end_date)
    & (df_active["Kategori_Produk"].isin(selected_categories))
    & (df_active["Wilayah"].isin(selected_regions))
    & (df_active["Kategori_Pelanggan"].isin(selected_cust_types))
]

if filtered_df.empty:
    st.warning(
        "Tidak ada data yang sesuai dengan kombinasi filter yang dipilih. "
        "Silakan sesuaikan kembali kriteria filter di sidebar."
    )
    st.stop()


# ---------------------------------------------------------
# 4. Header & KPI Row (seperti versi sebelumnya)
# ---------------------------------------------------------
st.title("Dashboard Penjualan & Pola Pesanan UMKM Marching Pose")

min_dt = filtered_df["Tanggal_Pesanan"].min().strftime("%d %b %Y")
max_dt = filtered_df["Tanggal_Pesanan"].max().strftime("%d %b %Y")
st.caption(
    f"Halaman: **{active_page}** • Mode data: **{active_mode}** • **{len(filtered_df):,} transaksi** • Periode: **{min_dt} s/d {max_dt}**"
)

if active_mode != "Asli":
    st.warning(
        "Tampilan ini mencakup data **Simulasi (2015–2026)**. Data simulasi dipakai untuk melihat tren jangka panjang "
        "dan pemodelan, bukan sebagai catatan pembukuan aktual UMKM.",
        title="Catatan data simulasi",
    )

total_omzet = int(filtered_df["Total_Harga"].sum())
total_transaksi = int(filtered_df["ID_Pesanan"].count())
total_unit = int(filtered_df["Jumlah"].sum())
aov = total_omzet / total_transaksi if total_transaksi > 0 else 0
repeat_trx_count = int((filtered_df["Keterangan_Order"] == "Repeat Order").sum())
repeat_trx_rate = (repeat_trx_count / total_transaksi * 100) if total_transaksi > 0 else 0
unique_cust = int(filtered_df["Nama_Pelanggan"].nunique())
repeat_cust = int((filtered_df.groupby("Nama_Pelanggan")["ID_Pesanan"].count() > 1).sum())
repeat_cust_rate = (repeat_cust / unique_cust * 100) if unique_cust > 0 else 0

kpi_cols = st.columns(5)
with kpi_cols[0]:
    st.metric(
        "Total omzet",
        format_rupiah_short(total_omzet),
        delta=f"Rp {total_omzet:,.0f}",
        delta_color="off",
        border=True,
    )
with kpi_cols[1]:
    st.metric(
        "Total pesanan",
        f"{total_transaksi:,}",
        delta=f"{unique_cust:,} pelanggan unik",
        delta_color="off",
        border=True,
    )
with kpi_cols[2]:
    st.metric(
        "Unit terjual",
        f"{total_unit:,} pcs",
        delta=f"Rata-rata {total_unit / total_transaksi:,.1f} pcs/order",
        delta_color="off",
        border=True,
    )
with kpi_cols[3]:
    st.metric(
        "Rata-rata order (AOV)",
        format_rupiah_short(aov),
        delta="per transaksi",
        delta_color="off",
        border=True,
    )
with kpi_cols[4]:
    st.metric(
        "Repeat order rate",
        f"{repeat_trx_rate:.1f}%",
        delta=f"{repeat_cust}/{unique_cust} klien ({repeat_cust_rate:.1f}%) >1x",
        delta_color="off",
        border=True,
    )


# =========================================================
# PAGE 1: RINGKASAN BISNIS
# =========================================================
if active_page == "Ringkasan Bisnis":
    st.subheader("Ringkasan bisnis")
    st.caption("Gambaran cepat tren penjualan, produk terlaris, kategori utama, dan sebaran wilayah.")

    ov_l, ov_r = st.columns([1.5, 1])
    with ov_l:
        with st.container(border=True):
            if filtered_df["Tahun"].nunique() <= 2:
                ov_tr = (
                    filtered_df.groupby("Bulan_Tahun")
                    .agg(Total_Omzet=("Total_Harga", "sum"))
                    .reset_index()
                    .sort_values("Bulan_Tahun")
                )
                x_k, x_l = "Bulan_Tahun", "Bulan – Tahun"
            else:
                ov_tr = (
                    filtered_df.groupby("Tahun")
                    .agg(Total_Omzet=("Total_Harga", "sum"))
                    .reset_index()
                    .sort_values("Tahun")
                )
                ov_tr["Tahun"] = ov_tr["Tahun"].astype(str)
                x_k, x_l = "Tahun", "Tahun"

            if total_omzet < 1e9:
                ov_tr["Omzet_Disp"] = ov_tr["Total_Omzet"] / 1e6
                y_l, t_tmpl = "Omzet (Juta Rupiah)", "Rp %{y:,.1f} Jt"
            else:
                ov_tr["Omzet_Disp"] = ov_tr["Total_Omzet"] / 1e9
                y_l, t_tmpl = "Omzet (Miliar Rupiah)", "Rp %{y:,.2f} M"

            fig_ov = px.bar(
                ov_tr,
                x=x_k,
                y="Omzet_Disp",
                text="Omzet_Disp",
                title="Grafik Omzet Penjualan Periodik",
                color_discrete_sequence=[GOLD_600],
            )
            fig_ov.update_traces(texttemplate=t_tmpl, textposition="outside", cliponaxis=False)
            style_dark_chart(fig_ov, height=380)
            fig_ov.update_layout(
                xaxis_title=x_l,
                yaxis_title=y_l,
                yaxis_range=[0, float(ov_tr["Omzet_Disp"].max()) * 1.2],
            )
            st.plotly_chart(fig_ov, width="stretch", alt="Grafik batang omzet penjualan periodik")

    with ov_r:
        with st.container(border=True):
            st.markdown("#### Produk terlaris (Top 5)")
            rank_mode = st.segmented_control(
                "Urutkan berdasarkan",
                options=["Jumlah Unit", "Total Omzet"],
                default="Jumlah Unit",
                key="ov_rank_mode",
                label_visibility="collapsed",
            )
            sort_col = "Total_Unit" if rank_mode == "Jumlah Unit" else "Total_Omzet"
            top5 = (
                filtered_df.groupby("Item_Pesanan")
                .agg(Total_Unit=("Jumlah", "sum"), Total_Omzet=("Total_Harga", "sum"))
                .reset_index()
                .sort_values(sort_col, ascending=False)
                .head(5)
                .reset_index(drop=True)
            )
            for idx, row in top5.iterrows():
                sub_txt = (
                    f"{int(row['Total_Unit']):,} unit • {format_rupiah_short(row['Total_Omzet'])}"
                    if rank_mode == "Jumlah Unit"
                    else f"{format_rupiah_short(row['Total_Omzet'])} • {int(row['Total_Unit']):,} unit"
                )
                with st.container(border=True):
                    c1, c2 = st.columns([0.5, 3.2], vertical_alignment="center")
                    with c1:
                        st.markdown(
                            f"<div style='background:{NAVY_900};color:{GOLD_400};font-weight:800;font-size:0.78rem;"
                            f"text-align:center;border-radius:8px;padding:6px 4px;border:1px solid #193963;'>#{idx + 1}</div>",
                            unsafe_allow_html=True,
                        )
                    with c2:
                        st.markdown(f"**{row['Item_Pesanan']}**")
                        st.caption(sub_txt)

    ov_b1, ov_b2 = st.columns(2)
    with ov_b1:
        with st.container(border=True):
            cat_ov = (
                filtered_df.groupby("Kategori_Produk")
                .agg(Total_Omzet=("Total_Harga", "sum"))
                .reset_index()
                .sort_values("Total_Omzet", ascending=False)
            )
            fig_ov_cat = px.pie(
                cat_ov,
                names="Kategori_Produk",
                values="Total_Omzet",
                title="Proporsi Omzet per Kategori Produk",
                hole=0.5,
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            style_dark_chart(fig_ov_cat, height=350, show_legend=True)
            st.plotly_chart(fig_ov_cat, width="stretch", alt="Proporsi omzet per kategori produk")

    with ov_b2:
        with st.container(border=True):
            wil_ov = (
                filtered_df.groupby("Wilayah")
                .agg(Total_Omzet=("Total_Harga", "sum"))
                .reset_index()
                .sort_values("Total_Omzet", ascending=True)
            )
            wil_ov["Omzet_Jt"] = wil_ov["Total_Omzet"] / 1e6
            fig_ov_wil = px.bar(
                wil_ov,
                x="Omzet_Jt",
                y="Wilayah",
                orientation="h",
                title="Sebaran Omzet pada 7 Wilayah",
                text="Omzet_Jt",
                color="Omzet_Jt",
                color_continuous_scale="Teal",
            )
            fig_ov_wil.update_traces(texttemplate="Rp %{x:,.1f} Jt", textposition="outside", cliponaxis=False)
            style_dark_chart(fig_ov_wil, height=350)
            fig_ov_wil.update_layout(
                xaxis_title="Omzet (Juta Rupiah)",
                xaxis_range=[0, float(wil_ov["Omzet_Jt"].max()) * 1.28],
                yaxis_title="",
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_ov_wil, width="stretch", alt="Sebaran omzet pada 7 wilayah")


# =========================================================
# PAGE 2: PORTOFOLIO PRODUK (PB1)
# =========================================================
elif active_page == "Portofolio Produk (PB1)":
    st.subheader("PB1: Portofolio produk dan kontribusi omzet")
    st.caption("Melihat kategori produk dan item penyumbang omzet terbesar serta volume unit tertinggi.")

    cat_summary = (
        filtered_df.groupby("Kategori_Produk")
        .agg(
            Total_Omzet=("Total_Harga", "sum"),
            Total_Unit=("Jumlah", "sum"),
            Frekuensi=("ID_Pesanan", "count"),
            AOV=("Total_Harga", "mean"),
        )
        .reset_index()
        .sort_values(by="Total_Omzet", ascending=True)
    )

    if total_omzet < 1e9:
        cat_summary["Omzet_Disp"] = cat_summary["Total_Omzet"] / 1e6
        rev_unit_title = "Total Omzet (Juta Rupiah)"
        rev_template = "Rp %{x:,.1f} Jt"
    else:
        cat_summary["Omzet_Disp"] = cat_summary["Total_Omzet"] / 1e9
        rev_unit_title = "Total Omzet (Miliar Rupiah)"
        rev_template = "Rp %{x:,.2f} M"

    col_t1_a, col_t1_b = st.columns(2)
    with col_t1_a:
        with st.container(border=True):
            fig_cat_rev = px.bar(
                cat_summary,
                x="Omzet_Disp",
                y="Kategori_Produk",
                orientation="h",
                title="Kontribusi Omzet per Kategori Produk",
                text="Omzet_Disp",
                color="Omzet_Disp",
                color_continuous_scale="Blues",
            )
            fig_cat_rev.update_traces(texttemplate=rev_template, textposition="outside", cliponaxis=False)
            style_dark_chart(fig_cat_rev, height=410)
            fig_cat_rev.update_layout(
                xaxis_title=rev_unit_title,
                xaxis_range=[0, float(cat_summary["Omzet_Disp"].max()) * 1.28],
                yaxis_title="",
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_cat_rev, width="stretch", alt="Kontribusi omzet per kategori produk")

    with col_t1_b:
        with st.container(border=True):
            cat_summary_qty = cat_summary.sort_values(by="Total_Unit", ascending=True)
            fig_cat_qty = px.bar(
                cat_summary_qty,
                x="Total_Unit",
                y="Kategori_Produk",
                orientation="h",
                title="Total Volume Unit Terjual per Kategori",
                text="Total_Unit",
                color="Total_Unit",
                color_continuous_scale="Greens",
            )
            fig_cat_qty.update_traces(texttemplate="%{x:,} pcs", textposition="outside", cliponaxis=False)
            style_dark_chart(fig_cat_qty, height=410)
            fig_cat_qty.update_layout(
                xaxis_title="Volume Penjualan (Pcs)",
                xaxis_range=[0, float(cat_summary_qty["Total_Unit"].max()) * 1.25],
                yaxis_title="",
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_cat_qty, width="stretch", alt="Volume unit terjual per kategori produk")

    with st.container(border=True):
        st.markdown("#### Top 10 item produk terlaris berdasarkan omzet")
        top_items = (
            filtered_df.groupby(["Kategori_Produk", "Item_Pesanan"])
            .agg(
                Total_Omzet=("Total_Harga", "sum"),
                Total_Unit=("Jumlah", "sum"),
                Frekuensi_Pesanan=("ID_Pesanan", "count"),
                Rata_Rata_Harga=("Harga_Satuan", "mean"),
            )
            .reset_index()
            .sort_values(by="Total_Omzet", ascending=False)
            .head(10)
        )
        top_items["Total_Omzet_Format"] = top_items["Total_Omzet"].apply(lambda x: f"Rp {x:,.0f}")
        top_items["Rata_Harga_Format"] = top_items["Rata_Rata_Harga"].apply(lambda x: f"Rp {x:,.0f}")

        st.dataframe(
            top_items[["Kategori_Produk", "Item_Pesanan", "Total_Omzet_Format", "Total_Unit", "Frekuensi_Pesanan", "Rata_Harga_Format"]],
            column_config={
                "Kategori_Produk": "Kategori",
                "Item_Pesanan": "Nama Item Produk",
                "Total_Omzet_Format": "Total Omzet",
                "Total_Unit": "Unit Terjual (Pcs)",
                "Frekuensi_Pesanan": "Jumlah Order",
                "Rata_Harga_Format": "Harga Rata-rata",
            },
            width="stretch",
            hide_index=True,
            alt="Tabel 10 item produk terlaris berdasarkan total omzet",
        )

    top_cat = cat_summary.iloc[-1]
    top_cat_pct = top_cat["Total_Omzet"] / total_omzet * 100
    top_qty_cat = cat_summary_qty.iloc[-1]
    top_qty_pct = top_qty_cat["Total_Unit"] / total_unit * 100
    top_item_row = top_items.iloc[0]

    st.info(
        f"- **Penyumbang omzet terbesar:** **{top_cat['Kategori_Produk']}** sebesar **{format_rupiah_short(top_cat['Total_Omzet'])} ({top_cat_pct:.2f}%)**.\n"
        f"- **Volume unit tertinggi:** **{top_qty_cat['Kategori_Produk']}** sebanyak **{int(top_qty_cat['Total_Unit']):,} pcs ({top_qty_pct:.2f}% total unit)**.\n"
        f"- **Item terlaris:** **{top_item_row['Item_Pesanan']}** ({top_item_row['Total_Omzet_Format']}, {int(top_item_row['Total_Unit']):,} pcs dari {int(top_item_row['Frekuensi_Pesanan']):,} order).",
        title="Ringkasan portofolio produk",
    )


# =========================================================
# PAGE 3: TREN WAKTU & POLA MUSIMAN (PB2)
# =========================================================
elif active_page == "Tren & Musiman (PB2)":
    st.subheader("PB2: Tren penjualan, pola musiman, dan momen kebutuhan")
    st.caption(
        "Memetakan pergerakan omzet bulanan, periode ramai Juni–Agustus (Tahun Ajaran Baru & HUT RI), serta pemicu pesanan."
    )

    col_t2_a, col_t2_b = st.columns(2)
    with col_t2_a:
        with st.container(border=True):
            if filtered_df["Tahun"].nunique() <= 2:
                trend_df = (
                    filtered_df.groupby("Bulan_Tahun")
                    .agg(Total_Omzet=("Total_Harga", "sum"), Total_Pesanan=("ID_Pesanan", "count"))
                    .reset_index()
                    .sort_values(by="Bulan_Tahun")
                )
                x_col, x_label, chart_title = "Bulan_Tahun", "Bulan – Tahun", "Tren Omzet Bulanan"
            else:
                trend_df = (
                    filtered_df.groupby("Tahun")
                    .agg(Total_Omzet=("Total_Harga", "sum"), Total_Pesanan=("ID_Pesanan", "count"))
                    .reset_index()
                    .sort_values(by="Tahun")
                )
                trend_df["Tahun"] = trend_df["Tahun"].astype(str)
                x_col, x_label, chart_title = "Tahun", "Tahun", "Tren Omzet Tahunan"

            if total_omzet < 1e9:
                trend_df["Omzet_Disp"] = trend_df["Total_Omzet"] / 1e6
                y_title = "Omzet (Juta Rupiah)"
            else:
                trend_df["Omzet_Disp"] = trend_df["Total_Omzet"] / 1e9
                y_title = "Omzet (Miliar Rupiah)"

            fig_tr = px.line(trend_df, x=x_col, y="Omzet_Disp", markers=True, title=chart_title)
            fig_tr.update_traces(line=dict(color="#60A5FA", width=3), marker=dict(size=8, color=GOLD_400))
            style_dark_chart(fig_tr, height=390)
            fig_tr.update_layout(xaxis_title=x_label, yaxis_title=y_title)
            st.plotly_chart(fig_tr, width="stretch", alt="Tren omzet berdasarkan periode waktu")

    with col_t2_b:
        with st.container(border=True):
            mo_df = (
                filtered_df.groupby("Bulan")
                .agg(Total_Omzet=("Total_Harga", "sum"), Total_Pesanan=("ID_Pesanan", "count"))
                .reset_index()
                .sort_values(by="Bulan")
            )
            mo_df["Nama_Bulan"] = pd.to_datetime(mo_df["Bulan"].astype(str), format="%m").dt.strftime("%b")
            if total_omzet < 1e9:
                mo_df["Omzet_Disp"] = mo_df["Total_Omzet"] / 1e6
                mo_y_title, mo_tmpl = "Akumulasi Omzet (Juta Rp)", "Rp %{y:,.1f} Jt"
            else:
                mo_df["Omzet_Disp"] = mo_df["Total_Omzet"] / 1e9
                mo_y_title, mo_tmpl = "Akumulasi Omzet (Miliar Rp)", "Rp %{y:,.2f} M"

            mo_df["Warna"] = mo_df["Bulan"].apply(
                lambda m: "#DC2626" if m in [6, 7, 8] else ("#F59E0B" if m in [4, 12] else "#3B82F6")
            )
            fig_mo = px.bar(
                mo_df,
                x="Nama_Bulan",
                y="Omzet_Disp",
                title="Akumulasi Bulanan (Merah: Jun–Agt HUT RI/TA Baru | Oranye: Apr & Des)",
                text="Omzet_Disp",
                color="Warna",
                color_discrete_map="identity",
                category_orders={"Nama_Bulan": MONTH_ORDER},
            )
            fig_mo.update_traces(texttemplate=mo_tmpl, textposition="outside", cliponaxis=False)
            style_dark_chart(fig_mo, height=390)
            fig_mo.update_layout(
                xaxis_title="Bulan Kalender",
                yaxis_title=mo_y_title,
                yaxis_range=[0, float(mo_df["Omzet_Disp"].max()) * 1.2],
            )
            st.plotly_chart(fig_mo, width="stretch", alt="Akumulasi omzet per bulan kalender")

    col_t2_c, col_t2_d = st.columns(2)
    with col_t2_c:
        with st.container(border=True):
            momen_df = (
                filtered_df.groupby("Momen_Kebutuhan")
                .agg(Total_Omzet=("Total_Harga", "sum"), Total_Pesanan=("ID_Pesanan", "count"))
                .reset_index()
                .sort_values(by="Total_Omzet", ascending=False)
            )
            fig_momen = px.pie(
                momen_df,
                names="Momen_Kebutuhan",
                values="Total_Omzet",
                title="Proporsi Omzet Berdasarkan Momen Kebutuhan",
                hole=0.48,
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            style_dark_chart(fig_momen, height=360, show_legend=True)
            st.plotly_chart(fig_momen, width="stretch", alt="Proporsi omzet berdasarkan momen kebutuhan")

    with col_t2_d:
        with st.container(border=True):
            top_momen = momen_df.iloc[0]
            top_momen_pct = top_momen["Total_Omzet"] / total_omzet * 100
            peak_mo_row = mo_df.sort_values("Total_Omzet", ascending=False).iloc[0]
            st.markdown("#### Ringkasan pola musiman & persiapan produksi")
            st.markdown(
                f"- **Bulan dengan omzet tertinggi:** **{peak_mo_row['Nama_Bulan']}** "
                f"({format_rupiah_short(peak_mo_row['Total_Omzet'])}, {int(peak_mo_row['Total_Pesanan']):,} pesanan).\n"
                f"- **Momen kebutuhan utama:** **{top_momen['Momen_Kebutuhan']}** "
                f"({format_rupiah_short(top_momen['Total_Omzet'])} / **{top_momen_pct:.1f}% omzet**).\n"
                "- **Pola musiman jangka panjang (simulasi 2015–2026):** Permintaan banyak terkonsentrasi di **Juni–Agustus** "
                "(35,97% pesanan, puncak di Agustus) menjelang Tahun Ajaran Baru & HUT RI, serta 1–4 minggu sebelum Idul Fitri (**Takbiran**).\n"
                "- **Saran pengadaan bahan:** Siapkan kain drill, shako, dan sparepart sejak **April–Mei** (menjelang Juni–Agustus) "
                "serta **Oktober** (menjelang tutup anggaran Desember)."
            )


# =========================================================
# PAGE 4: SEGMEN PELANGGAN & 7 WILAYAH (PB3)
# =========================================================
elif active_page == "Segmen & Wilayah (PB3)":
    st.subheader("PB3: Segmen pelanggan, sebaran 7 wilayah, dan repeat order")
    st.caption(
        "Melihat rata-rata nilai pesanan (AOV) per segmen, sebaran pasar di 7 wilayah Indonesia, serta tingkat pembelian berulang."
    )

    seg_summary = (
        filtered_df.groupby("Kategori_Pelanggan")
        .agg(
            Total_Omzet=("Total_Harga", "sum"),
            Total_Pesanan=("ID_Pesanan", "count"),
            AOV=("Total_Harga", "mean"),
        )
        .reset_index()
        .sort_values(by="Total_Omzet", ascending=False)
    )

    wil_summary = (
        filtered_df.groupby("Wilayah")
        .agg(Total_Omzet=("Total_Harga", "sum"), Total_Pesanan=("ID_Pesanan", "count"))
        .reset_index()
        .sort_values(by="Total_Omzet", ascending=True)
    )

    col_t3_a, col_t3_b = st.columns(2)
    with col_t3_a:
        with st.container(border=True):
            seg_aov_plot = seg_summary.sort_values(by="AOV", ascending=True)
            seg_aov_plot["AOV_Jt"] = seg_aov_plot["AOV"] / 1e6
            fig_aov = px.bar(
                seg_aov_plot,
                x="AOV_Jt",
                y="Kategori_Pelanggan",
                orientation="h",
                title="Rata-rata Nilai Pesanan (AOV) per Segmen Pelanggan",
                text="AOV_Jt",
                color="AOV_Jt",
                color_continuous_scale="Purples",
            )
            fig_aov.update_traces(texttemplate="Rp %{x:,.2f} Jt", textposition="outside", cliponaxis=False)
            style_dark_chart(fig_aov, height=400)
            fig_aov.update_layout(
                xaxis_title="AOV (Juta Rupiah)",
                xaxis_range=[0, float(seg_aov_plot["AOV_Jt"].max()) * 1.28],
                yaxis_title="",
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_aov, width="stretch", alt="Rata-rata nilai pesanan AOV per segmen pelanggan")

    with col_t3_b:
        with st.container(border=True):
            if total_omzet < 1e9:
                wil_summary["Omzet_Disp"] = wil_summary["Total_Omzet"] / 1e6
                w_title, w_tmpl = "Omzet (Juta Rupiah)", "Rp %{x:,.1f} Jt"
            else:
                wil_summary["Omzet_Disp"] = wil_summary["Total_Omzet"] / 1e9
                w_title, w_tmpl = "Omzet (Miliar Rupiah)", "Rp %{x:,.2f} M"

            fig_wil = px.bar(
                wil_summary,
                x="Omzet_Disp",
                y="Wilayah",
                orientation="h",
                title="Sebaran Omzet pada 7 Wilayah Geografis Indonesia",
                text="Omzet_Disp",
                color="Omzet_Disp",
                color_continuous_scale="Teal",
            )
            fig_wil.update_traces(texttemplate=w_tmpl, textposition="outside", cliponaxis=False)
            style_dark_chart(fig_wil, height=400)
            fig_wil.update_layout(
                xaxis_title=w_title,
                xaxis_range=[0, float(wil_summary["Omzet_Disp"].max()) * 1.28],
                yaxis_title="",
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_wil, width="stretch", alt="Sebaran omzet berdasarkan wilayah pengiriman Indonesia")

    omzet_diy = wil_summary.loc[wil_summary["Wilayah"] == "D.I. Yogyakarta", "Total_Omzet"].sum()
    pct_diy = (omzet_diy / total_omzet * 100) if total_omzet > 0 else 0
    pct_luar_diy = 100 - pct_diy
    top_aov_seg = seg_summary.sort_values("AOV", ascending=False).iloc[0]
    top_rev_seg = seg_summary.iloc[0]

    st.info(
        f"- **Segmen dengan AOV tertinggi:** **{top_aov_seg['Kategori_Pelanggan']}** sebesar **{format_rupiah_short(top_aov_seg['AOV'])}/pesanan**.\n"
        f"- **Segmen penyumbang omzet terbesar:** **{top_rev_seg['Kategori_Pelanggan']}** (**{format_rupiah_short(top_rev_seg['Total_Omzet'])}** dari {int(top_rev_seg['Total_Pesanan']):,} order).\n"
        f"- **Pasar luar D.I. Yogyakarta:** **{pct_luar_diy:.2f}% omzet** berasal dari luar DIY (DIY: {pct_diy:.2f}%), sehingga estimasi ongkir kargo antarpulau sangat penting ditampilkan di website.\n"
        f"- **Pembelian berulang:** **{repeat_cust:,} dari {unique_cust:,} pelanggan unik ({repeat_cust_rate:.1f}%)** bertransaksi lebih dari sekali, dan **{repeat_trx_count:,} transaksi ({repeat_trx_rate:.1f}%)** tercatat sebagai *Repeat Order*.",
        title="Ringkasan segmen & wilayah",
    )


# =========================================================
# PAGE 5: DINAMIKA MAKROEKONOMI, COVID-19 & INFLASI (PB4)
# =========================================================
elif active_page == "Makro & Inflasi (PB4)":
    st.subheader("PB4: Dinamika makroekonomi, COVID-19 (2020–2021), dan inflasi (2015–2026)")
    st.caption(
        "Menggunakan subset Data Simulasi (6.000 baris, Jan 2015 – Nov 2026) untuk analisis skenario jangka panjang, bukan pembukuan aktual UMKM."
    )

    df_sim_all = df_source[df_source["Sumber_Data"] == "Simulasi"].copy()
    if df_sim_all.empty:
        st.info("Dataset aktif tidak memuat baris berlabel 'Simulasi' untuk analisis makroekonomi 2015–2026.")
    else:
        yr_sim = (
            df_sim_all.groupby("Tahun")
            .agg(
                Jumlah_Pesanan=("ID_Pesanan", "count"),
                Total_Unit=("Jumlah", "sum"),
                Total_Omzet=("Total_Harga", "sum"),
                Paket_Lengkap=("Kategori_Produk", lambda s: (s == "Paket Produk").sum()),
            )
            .reset_index()
            .sort_values("Tahun")
        )
        yr_sim["Omzet_Jt"] = yr_sim["Total_Omzet"] / 1e6
        yr_sim["Periode"] = yr_sim["Tahun"].apply(
            lambda y: "Pandemi COVID-19 (2020–2021)" if y in [2020, 2021] else "Pra / Pasca Pandemi"
        )

        col_m4_a, col_m4_b = st.columns(2)
        with col_m4_a:
            with st.container(border=True):
                fig_covid = px.bar(
                    yr_sim,
                    x=yr_sim["Tahun"].astype(str),
                    y="Omzet_Jt",
                    color="Periode",
                    text="Jumlah_Pesanan",
                    title="Omzet (Juta Rp) & Volume Pesanan Tahunan 2015–2026 (Simulasi)",
                    color_discrete_map={
                        "Pandemi COVID-19 (2020–2021)": "#DC2626",
                        "Pra / Pasca Pandemi": "#2563EB",
                    },
                )
                fig_covid.update_traces(texttemplate="%{text} trx", textposition="outside", cliponaxis=False)
                style_dark_chart(fig_covid, height=400, show_legend=True)
                fig_covid.update_layout(
                    xaxis_title="Tahun (*2026: Jan–Nov)",
                    yaxis_title="Total Omzet Simulasi (Juta Rp)",
                    yaxis_range=[0, float(yr_sim["Omzet_Jt"].max()) * 1.2],
                    legend_title="",
                    legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_covid, width="stretch", alt="Omzet tahunan simulasi 2015 sampai 2026 dengan sorotan COVID-19")

        with col_m4_b:
            with st.container(border=True):
                item_counts = df_sim_all["Item_Pesanan"].value_counts()
                top_bench_items = item_counts[item_counts >= 100].index.tolist()
                default_idx = top_bench_items.index("Drum Head") if "Drum Head" in top_bench_items else 0
                selected_item = st.selectbox(
                    "Pilih item benchmark indeks inflasi harga (2015–2026)",
                    options=top_bench_items,
                    index=default_idx,
                    key="inflation_item_select",
                )
                price_yr = (
                    df_sim_all[df_sim_all["Item_Pesanan"] == selected_item]
                    .groupby("Tahun")
                    .agg(Rata_Harga=("Harga_Satuan", "mean"), Median_Harga=("Harga_Satuan", "median"))
                    .reset_index()
                )
                fig_inf = px.line(
                    price_yr,
                    x="Tahun",
                    y="Rata_Harga",
                    markers=True,
                    title=f"Eskalasi Harga Satuan '{selected_item}' (Inflasi RI & PPN 11%)",
                )
                fig_inf.add_vrect(x0=2019.6, x1=2021.4, fillcolor="rgba(239, 68, 68, 0.22)", line_width=0, annotation_text="COVID-19")
                fig_inf.add_vline(x=2022, line_dash="dash", line_color="#F59E0B", annotation_text="PPN 11%")
                fig_inf.update_traces(line=dict(color="#34D399", width=3), marker=dict(size=8))
                style_dark_chart(fig_inf, height=330)
                fig_inf.update_layout(xaxis_title="Tahun", yaxis_title="Rata-rata Harga Satuan (Rp)")
                st.plotly_chart(fig_inf, width="stretch", alt="Tren eskalasi harga satuan produk 2015 sampai 2026")

        trx_19 = int(yr_sim.loc[yr_sim["Tahun"] == 2019, "Jumlah_Pesanan"].values[0]) if 2019 in yr_sim["Tahun"].values else 0
        trx_20 = int(yr_sim.loc[yr_sim["Tahun"] == 2020, "Jumlah_Pesanan"].values[0]) if 2020 in yr_sim["Tahun"].values else 0
        pkt_20 = int(yr_sim.loc[yr_sim["Tahun"] == 2020, "Paket_Lengkap"].values[0]) if 2020 in yr_sim["Tahun"].values else 0
        p_first = price_yr["Rata_Harga"].iloc[0]
        p_last = price_yr["Rata_Harga"].iloc[-1]
        pct_inf = (p_last - p_first) / p_first * 100 if p_first > 0 else 0

        st.info(
            f"- **Dampak COVID-19 (2020 vs 2019):** Jumlah pesanan turun **{(trx_20 - trx_19) / trx_19 * 100:.1f}%** "
            f"({trx_19} → {trx_20} pesanan) dengan **{pkt_20} pesanan Paket Produk lengkap**. Pemulihan dimulai Q4 2021 pasca PPKM Darurat hingga mencapai 760 pesanan (Rp 78,22 Jt) pada 2025.\n"
            f"- **Kenaikan harga '{selected_item}' (2015–2026):** Naik **+{pct_inf:.1f}%** (Rp {p_first:,.0f} → Rp {p_last:,.0f}) sejalan dengan inflasi, kurs komponen impor, dan PPN 11% (2022).",
            title="Ringkasan tren makroekonomi (simulasi)",
        )


# =========================================================
# PAGE 6: RFM ANALYSIS & REKOMENDASI
# =========================================================
elif active_page == "RFM & Rekomendasi":
    st.subheader("Segmentasi pelanggan (RFM) dan rekomendasi")
    st.caption("Mengelompokkan pelanggan berdasarkan waktu transaksi terakhir (Recency), frekuensi (Frequency), dan total belanja (Monetary).")

    snapshot_date = filtered_df["Tanggal_Pesanan"].max()
    rfm = (
        filtered_df.groupby("Nama_Pelanggan")
        .agg(
            Recency=("Tanggal_Pesanan", lambda x: (snapshot_date - x.max()).days),
            Frequency=("ID_Pesanan", "count"),
            Monetary=("Total_Harga", "sum"),
            Kategori=("Kategori_Pelanggan", "first"),
            Wilayah=("Wilayah", "first"),
        )
        .reset_index()
    )

    is_small_data = len(filtered_df) <= 500
    whale_limit = 15_000_000 if is_small_data else 100_000_000
    freq_limit = 3 if is_small_data else 15
    rec_limit = 120 if is_small_data else 180

    def get_rfm_segment(row):
        if row["Monetary"] >= whale_limit:
            return f"Top Whale Client (>= Rp {whale_limit / 1e6:,.0f} Jt)"
        if row["Frequency"] >= freq_limit:
            return f"Loyal Repeat Customer (>= {freq_limit} Orders)"
        if row["Recency"] <= rec_limit:
            return f"Active Recent Customer (<= {rec_limit} Hari)"
        return "Occasional Customer"

    rfm["Segment"] = rfm.apply(get_rfm_segment, axis=1)

    col_t5_a, col_t5_b = st.columns(2)
    with col_t5_a:
        with st.container(border=True):
            seg_count = rfm["Segment"].value_counts().reset_index()
            seg_count.columns = ["Segmen", "Jumlah_Pelanggan"]
            fig_rfm_seg = px.pie(
                seg_count,
                names="Segmen",
                values="Jumlah_Pelanggan",
                title="Proporsi Segmen Pelanggan RFM",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            style_dark_chart(fig_rfm_seg, height=360, show_legend=True)
            st.plotly_chart(fig_rfm_seg, width="stretch", alt="Proporsi segmen pelanggan berdasarkan analisis RFM")

    with col_t5_b:
        with st.container(border=True):
            st.markdown("#### Top 5 klien berdasarkan total akumulasi pembelian")
            top_monetary = rfm.sort_values(by="Monetary", ascending=False).head(5).copy()
            top_monetary["Monetary_Format"] = top_monetary["Monetary"].apply(lambda x: f"Rp {x:,.0f}")
            top_monetary["Recency_Format"] = top_monetary["Recency"].apply(lambda x: f"{x} hari lalu")
            st.dataframe(
                top_monetary[["Nama_Pelanggan", "Kategori", "Wilayah", "Monetary_Format", "Frequency", "Recency_Format"]],
                column_config={
                    "Nama_Pelanggan": "Nama Klien / Instansi",
                    "Kategori": "Kategori",
                    "Wilayah": "Wilayah",
                    "Monetary_Format": "Total Belanja",
                    "Frequency": "Frekuensi",
                    "Recency_Format": "Transaksi Terakhir",
                },
                width="stretch",
                hide_index=True,
                alt="Tabel 5 klien terbesar berdasarkan total akumulasi pembelian",
            )

    st.markdown("### Rekomendasi tindak lanjut untuk Marching Pose")
    rec_c1, rec_c2 = st.columns(2)
    with rec_c1:
        with st.container(border=True):
            st.markdown("#### 1. Penataan katalog digital")
            st.write(
                "Tampilkan **Kostum & Atribut Tim (51,27% omzet riil)**, **Paket Produk Lengkap (29,41%)**, dan "
                "**Terompet Drumband (7,47%)** di bagian utama katalog website lengkap dengan unduh katalog PDF, "
                "serta rekomendasi tambahan untuk *Drum Head* dan *Stik*."
            )
        with st.container(border=True):
            st.markdown("#### 2. Persiapan bahan baku pra-musim")
            st.write(
                "Siapkan stok kain drill, aksesoris shako, dan komponen logam 1–2 bulan sebelum periode ramai: "
                "mulai **April–Mei** untuk menghadapi gelombang **Juni–Agustus** (Tahun Ajaran Baru & HUT RI) "
                "serta **Oktober** untuk mengantisipasi serapan anggaran dinas bulan **Desember**."
            )

    with rec_c2:
        with st.container(border=True):
            st.markdown("#### 3. Tindak lanjut pelanggan (CRM & WhatsApp)")
            st.write(
                "Dari 96 pelanggan unik pada data riil, 46,88% sudah bertransaksi lebih dari sekali dan 19,46% transaksi berlabel "
                "*Repeat Order*. Beri perhatian khusus pada 5 *Top Whale Client* instansi pemerintah dan kirimkan pengingat "
                "servis alat atau peremajaan seragam bagi pelanggan satu kali beli."
            )
        with st.container(border=True):
            st.markdown("#### 4. Estimasi ongkir antarpulau & evaluasi harga")
            st.write(
                "Karena **65,59% omzet riil** berasal dari luar D.I. Yogyakarta, sediakan perkiraan berat paket dan "
                "pilihan kargo (JNE Trucking / Indah Logistik) pada form pemesanan. Tinjau harga katalog setiap tahun "
                "mengikuti kenaikan bahan baku dan tawarkan layanan servis/sparepart saat permintaan sedang landai."
            )


# =========================================================
# PAGE 7: PREDIKSI MACHINE LEARNING
# =========================================================
elif active_page == "Prediksi Machine Learning":
    st.subheader("Prediksi Machine Learning untuk operasional & produksi")
    st.caption(
        "Menggunakan model klasifikasi prioritas pesanan (Random Forest, akurasi 99,67%, F1 0,94) dan peramalan "
        "permintaan unit bulanan (Ridge Regression MAE 19,9 pcs / R² = 0,61; Random Forest R² = 0,70)."
    )

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        with st.container(border=True, height="stretch"):
            st.markdown("#### 1. Prediksi prioritas pesanan")
            st.write(
                "Memperkirakan apakah pesanan baru termasuk **Prioritas Tinggi / Partai Besar** "
                "(Total >= Rp 3 juta atau Jumlah >= 15 pcs) agar antrean produksi dapat diatur lebih awal."
            )
            with st.form("form_priority_predict"):
                pr_r1_a, pr_r1_b = st.columns(2)
                with pr_r1_a:
                    in_cat = st.selectbox(
                        "Kategori produk",
                        options=sorted(df_source["Kategori_Produk"].dropna().unique().tolist()),
                        key="ml_in_cat",
                    )
                with pr_r1_b:
                    in_cust = st.selectbox(
                        "Kategori pelanggan",
                        options=sorted(df_source["Kategori_Pelanggan"].dropna().unique().tolist()),
                        key="ml_in_cust",
                    )
                pr_r2_a, pr_r2_b = st.columns(2)
                with pr_r2_a:
                    in_wil = st.selectbox(
                        "Wilayah tujuan",
                        options=sorted(df_source["Wilayah"].dropna().unique().tolist()),
                        key="ml_in_wil",
                    )
                with pr_r2_b:
                    in_momen = st.selectbox(
                        "Momen kebutuhan",
                        options=sorted(df_source["Momen_Kebutuhan"].dropna().unique().tolist()),
                        key="ml_in_momen",
                    )
                btn_predict = st.form_submit_button("Jalankan prediksi prioritas", type="primary", width="stretch", key="btn_predict_prio")

            if btn_predict:
                pipe = train_priority_model(len(df_source), df_source)
                sample_in = pd.DataFrame([{
                    "Kategori_Produk": in_cat,
                    "Kategori_Pelanggan": in_cust,
                    "Wilayah": in_wil,
                    "Momen_Kebutuhan": in_momen,
                }])
                pred_res = int(pipe.predict(sample_in)[0])
                pred_prob = float(pipe.predict_proba(sample_in)[0][1])

                if pred_res == 1:
                    st.success(
                        f"- **Tingkat keyakinan:** {pred_prob * 100:.1f}%\n"
                        "- **Saran tindakan:** Siapkan stok kain drill dan komponen instrumen serta tempatkan di awal antrean produksi.",
                        title="Pesanan Prioritas Tinggi (Partai Besar)",
                    )
                else:
                    st.info(
                        f"- **Tingkat keyakinan:** {(1 - pred_prob) * 100:.1f}%\n"
                        "- **Saran tindakan:** Masukkan pesanan ke antrean produksi reguler.",
                        title="Pesanan Standar",
                    )

    with col_m2:
        with st.container(border=True, height="stretch"):
            st.markdown("#### 2. Peramalan kebutuhan unit bulanan")
            st.write(
                "Memperkirakan kebutuhan unit produk per bulan berdasarkan pola musiman **Juni–Agustus**, "
                "tren 2015–2026, dan data historis tahun sebelumnya (`Lag_12_Unit`)."
            )
            with st.form("form_demand_forecast"):
                in_bulan = st.selectbox(
                    "Pilih bulan proyeksi",
                    options=list(range(1, 13)),
                    format_func=lambda x: pd.to_datetime(str(x), format="%m").strftime("%B"),
                    index=7,
                    key="ml_in_bulan",
                )
                in_peak = 1 if in_bulan in [6, 7, 8] else 0
                st.caption(
                    "Status musim: "
                    + ("**Peak Season (Juni–Agustus: Tahun Ajaran Baru & HUT RI)**" if in_peak else "Reguler / Non-Peak")
                )
                btn_forecast = st.form_submit_button("Hitung estimasi permintaan", type="primary", width="stretch", key="btn_forecast_demand")

            if btn_forecast:
                df_sim_model = df_source[df_source["Sumber_Data"] == "Simulasi"].copy()
                if len(df_sim_model) < 24:
                    df_sim_model = df_source.copy()
                ridge, mo_clean = train_demand_model(len(df_sim_model), df_sim_model)

                last_trend = int(mo_clean["Trend_Index"].iloc[-1]) + 1
                last_1 = float(mo_clean["Total_Unit"].iloc[-1])
                last_2 = float(mo_clean["Total_Unit"].iloc[-2]) if len(mo_clean) >= 2 else last_1
                same_month_hist = mo_clean[mo_clean["Bulan"] == in_bulan]["Total_Unit"]
                lag_12 = float(same_month_hist.iloc[-1]) if not same_month_hist.empty else last_1
                roll_3 = float(mo_clean["Total_Unit"].tail(3).mean())

                pred_unit = int(max(
                    ridge.predict(pd.DataFrame([{
                        "Bulan": in_bulan,
                        "Is_Peak_Season": in_peak,
                        "Is_Covid": 0,
                        "Bulan_Sin": np.sin(2 * np.pi * in_bulan / 12),
                        "Bulan_Cos": np.cos(2 * np.pi * in_bulan / 12),
                        "Trend_Index": last_trend,
                        "Lag_1_Unit": last_1,
                        "Lag_2_Unit": last_2,
                        "Lag_12_Unit": lag_12,
                        "Rolling_3M_Unit": roll_3,
                    }]))[0],
                    50,
                ))

                nama_bln = pd.to_datetime(str(in_bulan), format="%m").strftime("%B")
                st.metric(
                    label=f"Proyeksi kebutuhan unit ({nama_bln})",
                    value=f"{pred_unit:,} pcs",
                    delta="Kapasitas tinggi (Peak Season)" if in_peak else "Kapasitas normal",
                    border=True,
                )
                st.info(
                    f"Berdasarkan proyeksi **{pred_unit:,} pcs** (skala skenario simulasi jangka panjang), "
                    f"estimasi kebutuhan *buffer* bahan baku setara **{int(pred_unit * 1.5):,} meter kain drill** "
                    f"dan alokasi minimal **{max(4, int(pred_unit / 40))} tenaga penjahit aktif**.",
                    title="Rekomendasi perencanaan kapasitas",
                )

    with st.expander("Ringkasan evaluasi Before vs After Feature Engineering & kesiapan integrasi API"):
        eval_col1, eval_col2 = st.columns(2)
        with eval_col1:
            st.markdown("**Model 1: Klasifikasi Prioritas (Test Set 20%)**")
            st.dataframe(
                pd.DataFrame([
                    {"Eksperimen": "Before FE (2 Fitur)", "Model": "Logistic Regression", "Accuracy": "97,07%", "F1-Score": "0,0000"},
                    {"Eksperimen": "After FE (4 Fitur)", "Model": "Logistic Regression", "Accuracy": "99,67%", "F1-Score": "0,9429"},
                    {"Eksperimen": "Before FE (2 Fitur)", "Model": "Random Forest", "Accuracy": "97,07%", "F1-Score": "0,0000"},
                    {"Eksperimen": "After FE (4 Fitur)", "Model": "Random Forest", "Accuracy": "99,67%", "F1-Score": "0,9429"},
                ]),
                width="stretch",
                hide_index=True,
                alt="Perbandingan kinerja model klasifikasi sebelum dan sesudah feature engineering",
            )
        with eval_col2:
            st.markdown("**Model 2: Peramalan Unit Bulanan (Time-Series Test 27 Bulan)**")
            st.dataframe(
                pd.DataFrame([
                    {"Eksperimen": "Before FE (Tahun+Bulan)", "Model": "Ridge Regression", "MAE": "31,8 pcs", "R²": "-0,2935"},
                    {"Eksperimen": "After FE (+Peak/COVID/Lag)", "Model": "Ridge Regression", "MAE": "19,9 pcs", "R²": "+0,6118"},
                    {"Eksperimen": "Before FE (Tahun+Bulan)", "Model": "Random Forest", "MAE": "18,7 pcs", "R²": "+0,6281"},
                    {"Eksperimen": "After FE (+Peak/COVID/Lag)", "Model": "Random Forest", "MAE": "17,3 pcs", "R²": "+0,6962"},
                ]),
                width="stretch",
                hide_index=True,
                alt="Perbandingan kinerja model peramalan sebelum dan sesudah feature engineering",
            )
        st.caption(
            "Artefak model terlatih (`models/priority_classifier.joblib`, `models/demand_forecaster_ridge.joblib`) "
            "dan modul inferensi `models/predict.py` siap digunakan oleh tim Full-Stack. "
            "Tambahkan query `?embed=true` pada URL Streamlit untuk mode sematan `<iframe>`."
        )


# =========================================================
# PAGE 8: INFORMASI DATASET & TIM
# =========================================================
elif active_page == "Informasi Dataset & Tim":
    st.subheader("Informasi dataset & tim")
    st.caption("Dokumentasi sumber data, metodologi simulasi ekonomi makro, dan profil tim Capstone A26-CS056.")

    info_c1, info_c2 = st.columns([1.4, 1])
    with info_c1:
        with st.container(border=True):
            st.markdown("#### Metodologi & batasan dataset (Catatan_Data)")
            st.dataframe(
                load_catatan_data(),
                width="stretch",
                hide_index=True,
                alt="Dokumentasi metodologi dan batasan dataset Marching Pose",
            )

    with info_c2:
        with st.container(border=True):
            st.markdown("#### Komposisi dataset aktif")
            st.metric("Data riil operasional (Asli)", f"{n_asli:,} baris", delta="Jan 2025 – Jul 2026", delta_color="off", border=True)
            st.metric("Data simulasi makro (Simulasi)", f"{n_sim:,} baris", delta="Jan 2015 – Nov 2026", delta_color="off", border=True)
            st.metric("Total data gabungan", f"{len(df_source):,} baris", delta="0 missing values • 0 duplikat", delta_color="off", border=True)

        with st.container(border=True):
            st.markdown("#### Tim Capstone A26-CS056")
            st.markdown(
                "- **Mitra UMKM:** Marching Pose (D.I. Yogyakarta)\n"
                "- **Divisi:** Data Science Specialist\n"
                "- **Program:** Asah 2026 led by Dicoding supported by GoTo\n"
                "- **Struktur dataset:** `data/raw/` (`data_asli.csv`, `data_simulasi.csv`) & `data/processed/` (`data_gabungan.csv`, `data_faq.csv`, `data_dictionary.csv`, `katalog_produk.csv`, `genai_catalog_kb.json`)"
            )


# ---------------------------------------------------------
# 5. Footer Bar
# ---------------------------------------------------------
st.html(
    f"""
    <div style="margin-top:10px;background:{NAVY_900};color:#cbd5e1;border-radius:12px;
                padding:9px 18px;display:flex;justify-content:space-between;align-items:center;
                font-size:0.78rem;letter-spacing:0.03em;border-top:2px solid {GOLD_600};">
        <span><strong style="color:#f8fafc;">MARCHING POSE</strong> &nbsp;•&nbsp; Sales &amp; Order Analytics</span>
        <span style="color:{GOLD_400};">Tim Capstone A26-CS056 &nbsp;•&nbsp; Asah 2026</span>
    </div>
    """
)
