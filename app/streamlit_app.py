"""Interactive Streamlit Dashboard untuk Customer Segmentation (RFM + K-Means).

Capstone Project AC-06 — Team A25-CS334
"""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Pastikan project root ada di sys.path agar import src.* selalu berhasil
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ELBOW_SILHOUETTE_PATH,
    FEATURE_COLS,
    METADATA_PATH,
    OPTIMAL_K,
    PROCESSED_RFM_PATH,
    SEGMENT_INFO,
)
from src.predict import load_artifacts, predict_batch, predict_single

st.set_page_config(
    page_title="Customer Segmentation · RFM + KMeans",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS untuk tampilan modern dark dashboard
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .kpi-card {
        background: #161B26;
        border: 1px solid #263044;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.5rem;
    }
    .kpi-label {
        color: #9CA3AF;
        font-size: 0.85rem;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        color: #F9FAFB;
        font-size: 1.6rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .kpi-sub {
        color: #60A5FA;
        font-size: 0.78rem;
        margin-top: 0.2rem;
    }
    .seg-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #FFFFFF;
    }
    .sidebar-stat {
        font-size: 2.1rem;
        font-weight: 700;
        line-height: 1.1;
        color: #F9FAFB;
        margin-bottom: 0.8rem;
    }
    .sidebar-label {
        font-size: 0.82rem;
        color: #9CA3AF;
        margin-bottom: 0.1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rfm_df = pd.read_csv(PROCESSED_RFM_PATH)
    eval_df = pd.read_csv(ELBOW_SILHOUETTE_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return rfm_df, eval_df, metadata


@st.cache_resource(show_spinner=False)
def get_model_artifacts() -> dict:
    return load_artifacts()


def format_gbp(val: float) -> str:
    return f"£{val:,.2f}"


def kpi_card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{sub_html}"
        f"</div>"
    )


def build_color_map() -> dict[str, str]:
    return {SEGMENT_INFO[c]["name"]: SEGMENT_INFO[c]["color"] for c in sorted(SEGMENT_INFO)}


def apply_plotly_dark(fig: go.Figure, height: int | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(22,27,38,0.65)",
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    if height:
        fig.update_layout(height=height)
    return fig


def main() -> None:
    if not PROCESSED_RFM_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "Artefak model belum ditemukan! Jalankan terlebih dahulu: `python -m src.train`"
        )
        st.stop()

    rfm_df, eval_df, metadata = load_dashboard_data()
    artifacts = get_model_artifacts()
    color_map = build_color_map()
    ordered_segments = [SEGMENT_INFO[c]["name"] for c in sorted(SEGMENT_INFO)]

    # ── SIDEBAR ────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 🏠 Overview")
        st.caption("Capstone Project **AC-06** · Team **A25-CS334**")
        st.divider()

        st.markdown(
            f'<div class="sidebar-label">Total Customers</div>'
            f'<div class="sidebar-stat">{metadata["n_customers"]:,}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="sidebar-label">Clusters</div>'
            f'<div class="sidebar-stat">{metadata["n_clusters"]}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="sidebar-label">Total Revenue</div>'
            f'<div class="sidebar-stat" style="font-size:1.55rem;">£{metadata["total_revenue"]:,.0f}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="sidebar-label">Silhouette Score (K={OPTIMAL_K})</div>'
            f'<div class="sidebar-stat" style="font-size:1.55rem; color:#10B981;">'
            f'{metadata["silhouette_score_k4"]:.4f}</div>',
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("#### 🎛️ Filter Segmen")
        selected_segments = st.multiselect(
            "Tampilkan segmen di halaman Analysis:",
            options=ordered_segments,
            default=ordered_segments,
            label_visibility="collapsed",
        )
        if not selected_segments:
            st.warning("Minimal pilih 1 segmen.")
            selected_segments = ordered_segments

        st.divider()
        with st.expander("ℹ️ Info Model & Dataset"):
            st.markdown(
                f"""
                - **Dataset**: {metadata["dataset"]}
                - **Snapshot Date**: `{metadata["snapshot_date"]}`
                - **Baris Awal → Bersih**: `{metadata["cleaning_stats"]["initial_rows"]:,}` → `{metadata["cleaning_stats"]["final_rows"]:,}`
                - **Scaling**: `StandardScaler`
                - **Algoritma**: `K-Means (K={metadata["n_clusters"]}, random_state={metadata["random_state"]})`
                - **PCA 2D Variance**: `{metadata["pca_total_variance_explained"] * 100:.1f}%`
                  (`PC1: {metadata["pca_explained_variance_ratio"][0]*100:.1f}%`, `PC2: {metadata["pca_explained_variance_ratio"][1]*100:.1f}%`)
                """
            )

    filtered_df = rfm_df[rfm_df["Segment"].isin(selected_segments)].copy()

    # ── HEADER ─────────────────────────────────────────────────────────────────
    st.title("🛍️ Customer Segmentation using RFM + KMeans")
    st.markdown(
        "Dashboard interaktif untuk analisis segmentasi pelanggan berdasarkan **Recency**, **Frequency**, dan **Monetary** value."
    )

    tab_analysis, tab_explorer, tab_predict, tab_batch = st.tabs(
        ["📊 Analysis", "🔎 Customer Explorer", "🤖 Prediction", "📂 Batch Prediction"]
    )

    # ── TAB 1: ANALYSIS ────────────────────────────────────────────────────────
    with tab_analysis:
        # KPI Cards (responsif terhadap filter sidebar)
        c1, c2, c3, c4 = st.columns(4)
        total_filt = len(filtered_df)
        pct_cust = (total_filt / len(rfm_df)) * 100 if len(rfm_df) else 0
        rev_filt = float(filtered_df["Monetary"].sum())
        pct_rev = (rev_filt / float(rfm_df["Monetary"].sum())) * 100 if float(rfm_df["Monetary"].sum()) else 0

        c1.markdown(
            kpi_card("Pelanggan Ditampilkan", f"{total_filt:,}", f"{pct_cust:.1f}% dari total pelanggan"),
            unsafe_allow_html=True,
        )
        c2.markdown(
            kpi_card("Total Revenue", f"£{rev_filt:,.0f}", f"{pct_rev:.1f}% dari total revenue"),
            unsafe_allow_html=True,
        )
        c3.markdown(
            kpi_card("Rata-rata Recency", f"{filtered_df['Recency'].mean():.1f} hari", f"Median: {filtered_df['Recency'].median():.0f} hari"),
            unsafe_allow_html=True,
        )
        c4.markdown(
            kpi_card("Rata-rata Frequency", f"{filtered_df['Frequency'].mean():.2f}x", f"Avg Monetary: £{filtered_df['Monetary'].mean():,.0f}"),
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.subheader("📌 Cluster Profiling")

        profile_rows = []
        mapping_rows = []
        for cid in ["0", "1", "2", "3"]:
            p = metadata["cluster_profiles"][cid]
            profile_rows.append(
                {
                    "Cluster": p["cluster"],
                    "Recency (hari)": p["mean_recency"],
                    "Frequency": p["mean_frequency"],
                    "Monetary (£)": p["mean_monetary"],
                    "Customers": p["count"],
                    "% Customers": f"{p['pct_customers']:.1f}%",
                    "% Revenue": f"{p['pct_revenue']:.1f}%",
                }
            )
            mapping_rows.append({"Cluster": p["cluster"], "Segment": p["segment"]})

        col_prof, col_map = st.columns([2.2, 1])
        with col_prof:
            st.markdown("**Mean RFM per Cluster**")
            prof_df = pd.DataFrame(profile_rows)
            st.dataframe(
                prof_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Recency (hari)": st.column_config.NumberColumn(format="%.2f"),
                    "Frequency": st.column_config.NumberColumn(format="%.2f"),
                    "Monetary (£)": st.column_config.NumberColumn(format="£%,.2f"),
                    "Customers": st.column_config.NumberColumn(format="%d"),
                },
            )
        with col_map:
            st.markdown("**Segment Mapping**")
            st.dataframe(pd.DataFrame(mapping_rows), hide_index=True, width="stretch")

        # Interactive PCA 2D & 3D RFM
        st.markdown("---")
        st.subheader("🗺️ Visualisasi Cluster Interaktif")
        col_pca, col_3d = st.columns(2)

        with col_pca:
            fig_pca = px.scatter(
                filtered_df,
                x="PC1",
                y="PC2",
                color="Segment",
                color_discrete_map=color_map,
                category_orders={"Segment": ordered_segments},
                hover_data={
                    "CustomerID": True,
                    "Cluster": True,
                    "Recency": ":.0f",
                    "Frequency": ":.0f",
                    "Monetary": ":,.2f",
                    "PC1": ":.2f",
                    "PC2": ":.2f",
                },
                title="Customer Clusters (PCA 2D)",
                opacity=0.82,
            )
            fig_pca.update_traces(marker=dict(size=7, line=dict(width=0.4, color="#0E1117")))
            fig_pca.update_xaxes(
                title=f"PC1 ({metadata['pca_explained_variance_ratio'][0]*100:.1f}% variance)"
            )
            fig_pca.update_yaxes(
                title=f"PC2 ({metadata['pca_explained_variance_ratio'][1]*100:.1f}% variance)"
            )
            apply_plotly_dark(fig_pca, height=450)
            st.plotly_chart(fig_pca, width="stretch")

        with col_3d:
            use_log = st.checkbox("Gunakan Log Scale untuk Frequency & Monetary (3D)", value=True)
            df_3d = filtered_df.copy()
            if use_log:
                df_3d["F_plot"] = np.log1p(df_3d["Frequency"])
                df_3d["M_plot"] = np.log1p(df_3d["Monetary"])
                y_title, z_title = "log(1 + Frequency)", "log(1 + Monetary)"
            else:
                df_3d["F_plot"] = df_3d["Frequency"]
                df_3d["M_plot"] = df_3d["Monetary"]
                y_title, z_title = "Frequency", "Monetary (£)"

            fig_3d = px.scatter_3d(
                df_3d,
                x="Recency",
                y="F_plot",
                z="M_plot",
                color="Segment",
                color_discrete_map=color_map,
                category_orders={"Segment": ordered_segments},
                custom_data=["CustomerID", "Recency", "Frequency", "Monetary", "Segment"],
                title="Ruang Fitur RFM (3D Interaktif)",
                opacity=0.78,
            )
            fig_3d.update_traces(
                marker=dict(size=3.5),
                hovertemplate=(
                    "<b>CustomerID: %{customdata[0]}</b><br>"
                    "Segment: %{customdata[4]}<br>"
                    "Recency: %{customdata[1]} hari<br>"
                    "Frequency: %{customdata[2]}x<br>"
                    "Monetary: £%{customdata[3]:,.2f}<extra></extra>"
                ),
            )
            fig_3d.update_layout(
                scene=dict(
                    xaxis_title="Recency (hari)",
                    yaxis_title=y_title,
                    zaxis_title=z_title,
                )
            )
            apply_plotly_dark(fig_3d, height=415)
            st.plotly_chart(fig_3d, width="stretch")

        # Customer Share vs Revenue Share + Radar Chart
        col_share, col_radar = st.columns(2)
        with col_share:
            share_records = []
            for cid in ["0", "1", "2", "3"]:
                p = metadata["cluster_profiles"][cid]
                if p["segment"] in selected_segments:
                    share_records.append(
                        {"Segment": p["segment"], "Metrik": "% Pelanggan", "Persentase": p["pct_customers"]}
                    )
                    share_records.append(
                        {"Segment": p["segment"], "Metrik": "% Revenue", "Persentase": p["pct_revenue"]}
                    )
            share_df = pd.DataFrame(share_records)
            fig_share = px.bar(
                share_df,
                x="Segment",
                y="Persentase",
                color="Metrik",
                barmode="group",
                text_auto=".1f",
                color_discrete_map={"% Pelanggan": "#60A5FA", "% Revenue": "#10B981"},
                title="Perbandingan Pangsa Pelanggan vs Kontribusi Revenue (%)",
            )
            fig_share.update_yaxes(title="Persentase (%)")
            apply_plotly_dark(fig_share, height=390)
            st.plotly_chart(fig_share, width="stretch")

        with col_radar:
            # Normalisasi 0..1 dari rata-rata RFM tiap cluster (Recency dibalik agar "lebih besar = lebih baik")
            all_means = pd.DataFrame([metadata["cluster_profiles"][str(c)] for c in range(4)])
            r_min, r_max = all_means["mean_recency"].min(), all_means["mean_recency"].max()
            f_min, f_max = all_means["mean_frequency"].min(), all_means["mean_frequency"].max()
            m_min, m_max = all_means["mean_monetary"].min(), all_means["mean_monetary"].max()

            fig_radar = go.Figure()
            categories = ["Keaktifan (inv. Recency)", "Frequency", "Monetary", "Keaktifan (inv. Recency)"]
            for cid in [0, 1, 2, 3]:
                info = SEGMENT_INFO[cid]
                if info["name"] not in selected_segments:
                    continue
                p = metadata["cluster_profiles"][str(cid)]
                r_score = 1 - (p["mean_recency"] - r_min) / max(r_max - r_min, 1e-9)
                f_score = (p["mean_frequency"] - f_min) / max(f_max - f_min, 1e-9)
                m_score = (p["mean_monetary"] - m_min) / max(m_max - m_min, 1e-9)
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=[r_score, f_score, m_score, r_score],
                        theta=categories,
                        fill="toself",
                        name=f"C{cid} – {info['name']}",
                        line_color=info["color"],
                        opacity=0.65,
                    )
                )
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 1], showticklabels=False),
                    bgcolor="rgba(22,27,38,0.5)",
                ),
                title="Profil Relatif Segmen (Skor 0–1)",
            )
            apply_plotly_dark(fig_radar, height=390)
            st.plotly_chart(fig_radar, width="stretch")

        # Model Evaluation: Elbow & Silhouette
        st.markdown("---")
        st.subheader("📐 Evaluasi Model: Elbow Method & Silhouette Score")
        col_el, col_sil = st.columns(2)

        with col_el:
            fig_el = px.line(
                eval_df,
                x="K",
                y="Inertia",
                markers=True,
                title="Elbow Method for Optimal K",
            )
            fig_el.update_traces(line=dict(color="#3B82F6", width=3), marker=dict(size=9))
            k4_in = float(eval_df.loc[eval_df["K"] == OPTIMAL_K, "Inertia"].iloc[0])
            fig_el.add_vline(x=OPTIMAL_K, line_dash="dash", line_color="#EF4444")
            fig_el.add_trace(
                go.Scatter(
                    x=[OPTIMAL_K],
                    y=[k4_in],
                    mode="markers+text",
                    name="Optimal K = 4",
                    marker=dict(color="#EF4444", size=13),
                    text=[f"K=4 ({k4_in:,.0f})"],
                    textposition="top right",
                )
            )
            fig_el.update_xaxes(dtick=1, title="Number of Clusters (K)")
            fig_el.update_yaxes(title="Inertia")
            apply_plotly_dark(fig_el, height=340)
            st.plotly_chart(fig_el, width="stretch")

        with col_sil:
            fig_sil = px.line(
                eval_df,
                x="K",
                y="Silhouette",
                markers=True,
                title="Silhouette Score by K",
            )
            fig_sil.update_traces(line=dict(color="#10B981", width=3), marker=dict(size=9))
            k4_sil = float(eval_df.loc[eval_df["K"] == OPTIMAL_K, "Silhouette"].iloc[0])
            fig_sil.add_vline(x=OPTIMAL_K, line_dash="dash", line_color="#EF4444")
            fig_sil.add_trace(
                go.Scatter(
                    x=[OPTIMAL_K],
                    y=[k4_sil],
                    mode="markers+text",
                    name="K = 4",
                    marker=dict(color="#EF4444", size=13),
                    text=[f"K=4 ({k4_sil:.4f})"],
                    textposition="top right",
                )
            )
            fig_sil.update_xaxes(dtick=1, title="Number of Clusters (K)")
            fig_sil.update_yaxes(title="Silhouette Score")
            apply_plotly_dark(fig_sil, height=340)
            st.plotly_chart(fig_sil, width="stretch")

        # Marketing Strategy per Segment (matching Slide 9)
        st.markdown("---")
        st.subheader("🎯 Marketing Strategy per Segment")
        for cid in [0, 1, 2, 3]:
            info = SEGMENT_INFO[cid]
            p = metadata["cluster_profiles"][str(cid)]
            expanded = cid == 0
            with st.expander(
                f"✦ Cluster {cid} – {info['name']}  ({p['count']:,} pelanggan · {p['pct_revenue']:.1f}% revenue)",
                expanded=expanded,
            ):
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Jumlah Pelanggan", f"{p['count']:,}", f"{p['pct_customers']:.1f}%")
                m2.metric("Mean Recency", f"{p['mean_recency']:.1f} hari")
                m3.metric("Mean Frequency", f"{p['mean_frequency']:.2f}x")
                m4.metric("Mean Monetary", f"£{p['mean_monetary']:,.2f}", f"{p['pct_revenue']:.1f}% rev")

                col_char, col_strat = st.columns(2)
                with col_char:
                    st.markdown("**Karakteristik:**")
                    for item in info["characteristics"]:
                        st.markdown(f"- {item}")
                with col_strat:
                    st.markdown("**Strategi Marketing:**")
                    for icon, strat in info["strategies"]:
                        st.markdown(f"- {icon} {strat}")

    # ── TAB 2: CUSTOMER EXPLORER ───────────────────────────────────────────────
    with tab_explorer:
        st.subheader("🔎 Customer Explorer & Target Export")
        st.caption("Filter pelanggan berdasarkan segmen dan rentang nilai RFM, lalu unduh daftar target kampanye sebagai CSV.")

        f_col1, f_col2 = st.columns([2, 1])
        with f_col1:
            exp_segments = st.multiselect(
                "Segmen",
                options=ordered_segments,
                default=ordered_segments,
                key="explorer_segments",
            )
        with f_col2:
            search_cid = st.text_input("Cari CustomerID (opsional)", placeholder="Contoh: 17850")

        s_col1, s_col2, s_col3 = st.columns(3)
        r_min, r_max = int(rfm_df["Recency"].min()), int(rfm_df["Recency"].max())
        f_min, f_max = int(rfm_df["Frequency"].min()), int(rfm_df["Frequency"].max())
        m_min, m_max = float(rfm_df["Monetary"].min()), float(rfm_df["Monetary"].max())

        r_range = s_col1.slider("Rentang Recency (hari)", r_min, r_max, (r_min, r_max))
        f_range = s_col2.slider("Rentang Frequency (transaksi)", f_min, f_max, (f_min, f_max))
        m_range = s_col3.slider("Rentang Monetary (£)", m_min, m_max, (m_min, m_max))

        exp_df = rfm_df[
            rfm_df["Segment"].isin(exp_segments)
            & rfm_df["Recency"].between(r_range[0], r_range[1])
            & rfm_df["Frequency"].between(f_range[0], f_range[1])
            & rfm_df["Monetary"].between(m_range[0], m_range[1])
        ].copy()

        if search_cid.strip():
            exp_df = exp_df[exp_df["CustomerID"].astype(str).str.contains(search_cid.strip(), na=False)]

        # Interactive Distribution Chart
        d_col1, d_col2, d_col3 = st.columns([1.2, 1.2, 1])
        metric_choice = d_col1.selectbox("Distribusi Metrik", FEATURE_COLS, index=0)
        chart_type = d_col2.radio("Tipe Grafik", ["Histogram", "Box Plot"], horizontal=True)
        log_dist = d_col3.checkbox("Log Scale (sumbu nilai)", value=metric_choice != "Recency")

        if len(exp_df) > 0:
            if chart_type == "Histogram":
                fig_dist = px.histogram(
                    exp_df,
                    x=metric_choice,
                    color="Segment",
                    color_discrete_map=color_map,
                    category_orders={"Segment": ordered_segments},
                    barmode="overlay",
                    opacity=0.65,
                    nbins=45,
                    title=f"Distribusi {metric_choice} per Segmen",
                    log_y=False,
                )
                if log_dist:
                    fig_dist.update_xaxes(type="log")
            else:
                fig_dist = px.box(
                    exp_df,
                    x="Segment",
                    y=metric_choice,
                    color="Segment",
                    color_discrete_map=color_map,
                    category_orders={"Segment": ordered_segments},
                    title=f"Box Plot {metric_choice} per Segmen",
                    log_y=log_dist,
                )
            apply_plotly_dark(fig_dist, height=340)
            st.plotly_chart(fig_dist, width="stretch")
        else:
            st.info("Tidak ada pelanggan yang cocok dengan filter saat ini.")

        st.markdown(f"**Hasil Filter: {len(exp_df):,} pelanggan**")
        st.dataframe(
            exp_df[["CustomerID", "Cluster", "Segment", "Recency", "Frequency", "Monetary", "PC1", "PC2"]]
            .sort_values("Monetary", ascending=False),
            hide_index=True,
            width="stretch",
            column_config={
                "CustomerID": st.column_config.NumberColumn(format="%d"),
                "Monetary": st.column_config.NumberColumn(format="£%,.2f"),
            },
        )

        csv_bytes = exp_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"⬇️ Download Data Segmen Terfilter ({len(exp_df):,} baris CSV)",
            data=csv_bytes,
            file_name="target_customers_rfm.csv",
            mime="text/csv",
            type="primary",
        )

    # ── TAB 3: PREDICTION ──────────────────────────────────────────────────────
    with tab_predict:
        st.subheader("🧪 Predict Customer Segment")
        st.markdown("Masukkan nilai RFM untuk memprediksi cluster pelanggan baru.")

        # Session state default (sesuai contoh Slide 9: R=10, F=40, M=2000)
        if "pred_r" not in st.session_state:
            st.session_state["pred_r"] = 10.0
            st.session_state["pred_f"] = 40.0
            st.session_state["pred_m"] = 2000.0

        st.caption("⚡ Contoh cepat (klik untuk mengisi otomatis):")
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("💠 Active Regular", width="stretch"):
            st.session_state["pred_r"], st.session_state["pred_f"], st.session_state["pred_m"] = 45.0, 4.0, 1200.0
        if b2.button("⚠️ At Risk", width="stretch"):
            st.session_state["pred_r"], st.session_state["pred_f"], st.session_state["pred_m"] = 250.0, 1.0, 300.0
        if b3.button("👑 VIP / Big Spender", width="stretch"):
            st.session_state["pred_r"], st.session_state["pred_f"], st.session_state["pred_m"] = 5.0, 80.0, 120000.0
        if b4.button("🌟 Loyalist (Slide 9)", width="stretch"):
            st.session_state["pred_r"], st.session_state["pred_f"], st.session_state["pred_m"] = 10.0, 40.0, 2000.0

        in1, in2, in3 = st.columns(3)
        recency_in = in1.number_input(
            "Recency (hari sejak pembelian)",
            min_value=0.0,
            max_value=2000.0,
            step=1.0,
            format="%.2f",
            key="pred_r",
        )
        frequency_in = in2.number_input(
            "Frequency (jumlah transaksi)",
            min_value=1.0,
            max_value=1000.0,
            step=1.0,
            format="%.2f",
            key="pred_f",
        )
        monetary_in = in3.number_input(
            "Monetary (total pembelian £)",
            min_value=0.0,
            max_value=1000000.0,
            step=50.0,
            format="%.2f",
            key="pred_m",
        )

        predict_clicked = st.button("🤖 Prediksi Cluster", type="primary", width="stretch")
        if predict_clicked or "last_prediction" not in st.session_state:
            st.session_state["last_prediction"] = predict_single(
                recency_in, frequency_in, monetary_in, artifacts=artifacts
            )

        res = st.session_state["last_prediction"]
        seg_info = res["segment_info"]
        avg = res["cluster_average"]
        inp = res["input"]

        st.success(f"✅ Pelanggan diprediksi: **Cluster {res['cluster']} - {res['segment']}**")

        col_val, col_avg = st.columns(2)
        with col_val:
            st.markdown("**Input Value:**")
            st.markdown(
                f"""
                - Recency: **{inp['Recency']:.0f} days**
                - Frequency: **{inp['Frequency']:.0f} times**
                - Monetary: **£{inp['Monetary']:,.2f}**
                """
            )
        with col_avg:
            st.markdown("**Cluster Average:**")
            st.markdown(
                f"""
                - Recency: **{avg['Recency']:.1f} days**
                - Frequency: **{avg['Frequency']:.2f} times**
                - Monetary: **£{avg['Monetary']:,.2f}**
                """
            )

        # Visual posisi pelanggan baru di PCA 2D & perbandingan bar
        v1, v2 = st.columns([1.35, 1])
        with v1:
            fig_pos = px.scatter(
                rfm_df,
                x="PC1",
                y="PC2",
                color="Segment",
                color_discrete_map=color_map,
                category_orders={"Segment": ordered_segments},
                opacity=0.42,
                title="Posisi Pelanggan Baru pada Peta PCA 2D",
                hover_data={"CustomerID": True, "Recency": True, "Frequency": True, "Monetary": ":,.2f"},
            )
            fig_pos.update_traces(marker=dict(size=5.5))
            fig_pos.add_trace(
                go.Scatter(
                    x=[res["pc1"]],
                    y=[res["pc2"]],
                    mode="markers+text",
                    name="New Customer",
                    marker=dict(
                        symbol="star",
                        size=20,
                        color="#FFFFFF",
                        line=dict(color=seg_info["color"], width=2.5),
                    ),
                    text=["Pelanggan Baru"],
                    textposition="top center",
                    hovertemplate=(
                        f"<b>Pelanggan Baru → Cluster {res['cluster']} ({res['segment']})</b><br>"
                        f"Recency: {inp['Recency']:.0f} hari<br>"
                        f"Frequency: {inp['Frequency']:.0f}x<br>"
                        f"Monetary: £{inp['Monetary']:,.2f}<extra></extra>"
                    ),
                )
            )
            apply_plotly_dark(fig_pos, height=390)
            st.plotly_chart(fig_pos, width="stretch")

        with v2:
            comp_df = pd.DataFrame(
                [
                    {"Metrik": "Recency (hari)", "Tipe": "Input", "Nilai": inp["Recency"]},
                    {"Metrik": "Recency (hari)", "Tipe": "Rata-rata Cluster", "Nilai": avg["Recency"]},
                    {"Metrik": "Frequency (x)", "Tipe": "Input", "Nilai": inp["Frequency"]},
                    {"Metrik": "Frequency (x)", "Tipe": "Rata-rata Cluster", "Nilai": avg["Frequency"]},
                    {"Metrik": "Monetary (£)", "Tipe": "Input", "Nilai": inp["Monetary"]},
                    {"Metrik": "Monetary (£)", "Tipe": "Rata-rata Cluster", "Nilai": avg["Monetary"]},
                ]
            )
            fig_comp = px.bar(
                comp_df,
                x="Metrik",
                y="Nilai",
                color="Tipe",
                barmode="group",
                log_y=True,
                title="Input vs Rata-rata Cluster (Log Scale)",
                color_discrete_map={"Input": seg_info["color"], "Rata-rata Cluster": "#64748B"},
            )
            apply_plotly_dark(fig_comp, height=390)
            st.plotly_chart(fig_comp, width="stretch")

        # Rekomendasi strategi otomatis
        st.markdown(
            f"""
            <div style="background:#161B26; border-left:4px solid {seg_info['color']}; border-radius:8px; padding:1rem 1.25rem; margin-top:0.5rem;">
              <h4 style="margin:0 0 0.4rem 0;">{seg_info['icon']} Rekomendasi Strategi Marketing — Cluster {res['cluster']} ({seg_info['name']})</h4>
              <p style="color:#D1D5DB; margin:0 0 0.6rem 0;">{seg_info['description']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("**Karakteristik Segmen:**")
            for item in seg_info["characteristics"]:
                st.markdown(f"- {item}")
        with sc2:
            st.markdown("**Taktik Utama yang Disarankan:**")
            for icon, strat in seg_info["strategies"]:
                st.markdown(f"- {icon} {strat}")

    # ── TAB 4: BATCH PREDICTION ────────────────────────────────────────────────
    with tab_batch:
        st.subheader("📂 Batch Prediction (Upload CSV)")
        st.markdown(
            "Unggah file CSV berisi kolom **`Recency`**, **`Frequency`**, dan **`Monetary`** "
            "(kolom tambahan seperti `CustomerID` akan dipertahankan) untuk memprediksi segmen banyak pelanggan sekaligus."
        )

        sample_df = pd.DataFrame(
            [
                {"CustomerID": 90001, "Recency": 42, "Frequency": 4, "Monetary": 1300},
                {"CustomerID": 90002, "Recency": 260, "Frequency": 1, "Monetary": 350},
                {"CustomerID": 90003, "Recency": 6, "Frequency": 85, "Monetary": 135000},
                {"CustomerID": 90004, "Recency": 10, "Frequency": 40, "Monetary": 2000},
                {"CustomerID": 90005, "Recency": 18, "Frequency": 20, "Monetary": 11500},
            ]
        )
        st.download_button(
            label="📥 Download Template CSV Contoh",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="template_batch_rfm.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload file CSV pelanggan", type=["csv"])
        if uploaded is not None:
            try:
                input_batch = pd.read_csv(uploaded)
                predicted_batch = predict_batch(input_batch, artifacts=artifacts)

                st.success(f"✅ Berhasil memprediksi **{len(predicted_batch):,}** pelanggan!")

                bc1, bc2 = st.columns([1, 1.4])
                dist = (
                    predicted_batch["Segment"]
                    .value_counts()
                    .rename_axis("Segment")
                    .reset_index(name="Count")
                )
                with bc1:
                    fig_b = px.pie(
                        dist,
                        values="Count",
                        names="Segment",
                        color="Segment",
                        color_discrete_map=color_map,
                        hole=0.45,
                        title="Distribusi Hasil Prediksi Segmen",
                    )
                    apply_plotly_dark(fig_b, height=340)
                    st.plotly_chart(fig_b, width="stretch")
                with bc2:
                    st.markdown("**Ringkasan per Segmen:**")
                    summary_b = (
                        predicted_batch.groupby(["Cluster", "Segment"], as_index=False)
                        .agg(
                            Jumlah=("Segment", "size"),
                            Avg_Recency=("Recency", "mean"),
                            Avg_Frequency=("Frequency", "mean"),
                            Avg_Monetary=("Monetary", "mean"),
                        )
                    )
                    st.dataframe(summary_b, hide_index=True, width="stretch")

                st.markdown("**Preview Hasil Prediksi:**")
                st.dataframe(predicted_batch, hide_index=True, width="stretch")

                out_buf = io.StringIO()
                predicted_batch.to_csv(out_buf, index=False)
                st.download_button(
                    label="⬇️ Download Hasil Prediksi CSV",
                    data=out_buf.getvalue().encode("utf-8"),
                    file_name="hasil_prediksi_rfm.csv",
                    mime="text/csv",
                    type="primary",
                )
            except Exception as exc:
                st.error(f"Gagal memproses file CSV: {exc}")
        else:
            st.info("Belum ada file yang diunggah. Kamu bisa mengunduh template CSV di atas untuk mencoba fitur ini.")


if __name__ == "__main__":
    main()
