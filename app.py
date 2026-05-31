# -*- coding: utf-8 -*-
"""
GDSun Synergy — Análise de Clusters e Mapas
App Streamlit para clusterização de usinas e geração de mapas de sinergia.
"""

from __future__ import annotations

import io
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.core.clustering import ClusterParams, run_clustering
from src.core.map_factory import MapParams, build_synergy_maps


# Caminho padrão do GeoJSON de estados (relativo ao projeto)
DEFAULT_GEOJSON = Path(__file__).resolve().parent / "assets" / "br_states.geojson"

# Valor sentinela para "deixar o app detectar automaticamente"
AUTO = "(detectar automaticamente)"


# --------------------------------------------------------------------------- #
#  Configuração da página
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="GDSun Synergy",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS para layout mais profissional
st.markdown(
    """
    <style>
    .metric-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 8px;
        padding: 1rem 1.25rem;
        border-left: 4px solid #0d6efd;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .metric-value { font-size: 1.75rem; font-weight: 700; color: #212529; }
    .metric-label { font-size: 0.85rem; color: #6c757d; }
    hr.section-divider { margin: 1.5rem 0; border: none; border-top: 2px solid #dee2e6; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
#  Leitura robusta do arquivo de portfolio
# --------------------------------------------------------------------------- #


def _read_csv_robust(data: bytes) -> pd.DataFrame:
    """Lê CSV tentando separadores comuns (',', ';', tab) e escolhe o melhor."""
    last_err: Exception | None = None
    best: pd.DataFrame | None = None
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(io.BytesIO(data), sep=sep)
            # Heurística: o separador correto produz mais de uma coluna.
            if best is None or df.shape[1] > best.shape[1]:
                best = df
        except Exception as e:  # noqa: BLE001
            last_err = e
    if best is None:
        # último recurso: deixar o pandas tentar inferir
        try:
            return pd.read_csv(io.BytesIO(data), sep=None, engine="python")
        except Exception as e:  # noqa: BLE001
            raise last_err or e
    return best


def _detect_header_row(df_raw: pd.DataFrame) -> int:
    """
    Procura a linha de cabeçalho em uma planilha lida com header=None.

    Robusto a linhas de título/linhas em branco acima do cabeçalho: cada célula
    é convertida para string com str(x) ANTES de qualquer teste de substring,
    evitando o erro 'argument of type float is not iterable' quando há NaN.
    """
    for i in range(min(15, len(df_raw))):
        cells = [str(x).strip().lower() for x in df_raw.iloc[i].tolist()]
        has_lat = any(("lat" in c) for c in cells)
        has_lon = any(("lon" in c or "lng" in c or "long" in c) for c in cells)
        if has_lat and has_lon:
            return i
    return 0  # fallback


@st.cache_data(show_spinner=False)
def load_portfolio_bytes(data: bytes, filename: str) -> pd.DataFrame:
    """Carrega o portfolio a partir dos bytes do upload (CSV ou XLSX)."""
    ext = Path(filename).suffix.lower()
    if ext in (".csv", ".txt"):
        return _read_csv_robust(data)
    if ext in (".xlsx", ".xls"):
        df_raw = pd.read_excel(io.BytesIO(data), sheet_name=0, header=None)
        header_row = _detect_header_row(df_raw)
        return pd.read_excel(io.BytesIO(data), sheet_name=0, header=header_row)
    raise ValueError(f"Formato não suportado: {ext}. Envie um .csv ou .xlsx.")


def apply_manual_mapping(
    df: pd.DataFrame,
    id_col: str,
    lat_col: str,
    lon_col: str,
    pot_col: str,
    pot_unit: str,
    grupo_col: str,
) -> pd.DataFrame:
    """
    Renomeia as colunas escolhidas manualmente para nomes canônicos e funila
    pelo mesmo pipeline de normalização (que faz a conversão MWp->kWp).

    A potência é renomeada para 'pot_mwp' (se MWp) ou 'pot_kwp' (se kWp), de modo
    que normalize_columns aplique a conversão de unidade testada e única.
    """
    out = df.copy()
    rename: dict[str, str] = {}
    if id_col != AUTO:
        rename[id_col] = "usina_id"
    if lat_col != AUTO:
        rename[lat_col] = "lat"
    if lon_col != AUTO:
        rename[lon_col] = "lon"
    if grupo_col != AUTO:
        rename[grupo_col] = "grupo"
    if pot_col != AUTO:
        rename[pot_col] = "pot_mwp" if pot_unit == "MWp" else "pot_kwp"
    return out.rename(columns=rename)


# --------------------------------------------------------------------------- #
#  Execução da análise
# --------------------------------------------------------------------------- #


def run_full_analysis(
    df: pd.DataFrame,
    run_dir: Path,
    cluster_params: ClusterParams,
    map_params: MapParams,
    geojson_path: str | None,
) -> dict | None:
    """Executa clustering e map_factory; salva em run_dir."""
    try:
        clustering_result = run_clustering(df, cluster_params)
    except Exception as e:  # noqa: BLE001
        st.error(f"Erro na clusterização: {e}")
        return None

    assignment_df = clustering_result["assignment_df"]
    summary_df = clustering_result["summary_df"]
    colors_df = clustering_result["colors_df"]
    report_df = clustering_result.get("report_df", pd.DataFrame())
    notes = clustering_result.get("notes", [])

    # Salvar CSVs
    assignment_df.to_csv(run_dir / "assignment.csv", index=False)
    summary_df.to_csv(run_dir / "summary.csv", index=False)
    colors_df.to_csv(run_dir / "colors.csv", index=False)
    # clusters.report -> distâncias entre UFVs dentro de cada cluster
    report_df.to_csv(run_dir / "clusters_report.csv", index=False)

    maps_result = {
        "overview_html_path": None,
        "overview_png_path": None,
        "block_items": [],
        "blocks_meta": pd.DataFrame(),
    }

    if geojson_path and Path(geojson_path).exists() and (map_params.make_html or map_params.make_png):
        try:
            map_params_out = MapParams(
                output_dir=str(run_dir),
                make_png=map_params.make_png,
                make_html=map_params.make_html,
                dpi=map_params.dpi,
                zoom_padding=map_params.zoom_padding,
                other_group_label=map_params.other_group_label,
            )
            maps_result = build_synergy_maps(
                assignment_df=assignment_df,
                colors_df=colors_df,
                br_states_geojson_path=geojson_path,
                params=map_params_out,
            )
        except Exception as e:  # noqa: BLE001
            st.warning(f"Mapas não gerados: {e}")

    return {
        "assignment_df": assignment_df,
        "summary_df": summary_df,
        "colors_df": colors_df,
        "report_df": report_df,
        "notes": notes,
        "maps_result": maps_result,
        "run_dir": run_dir,
    }


def build_zip_bytes(run_dir: Path) -> bytes:
    """Monta ZIP com CSVs (incl. clusters_report) e mapas gerados."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ["assignment.csv", "summary.csv", "colors.csv", "clusters_report.csv"]:
            p = run_dir / name
            if p.exists():
                zf.write(p, name)
        for p in run_dir.glob("*.html"):
            zf.write(p, p.name)
        for p in run_dir.glob("*.png"):
            zf.write(p, p.name)
        blocks_dir = run_dir / "blocks"
        if blocks_dir.exists():
            for p in blocks_dir.iterdir():
                if p.is_file():
                    zf.write(p, f"blocks/{p.name}")
    buf.seek(0)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
#  Sidebar — Parâmetros
# --------------------------------------------------------------------------- #

st.sidebar.header("📁 Entrada")
uploaded_file = st.sidebar.file_uploader(
    "Portfolio (CSV ou XLSX)",
    type=["csv", "xlsx", "xls"],
    help="Aceita colunas como: usina_id/ufv, lat/latitude, lon/longitude, "
         "pot_kwp ou mwp, grupo. Unidades MWp são convertidas para kWp.",
)

# GeoJSON (padrão ou upload)
st.sidebar.subheader("Mapa — Estados do Brasil")
geojson_option = st.sidebar.radio(
    "GeoJSON de UFs",
    ["Usar padrão (assets/br_states.geojson)", "Upload customizado"],
    horizontal=False,
)
geojson_path = None
if geojson_option == "Usar padrão (assets/br_states.geojson)":
    if DEFAULT_GEOJSON.exists():
        geojson_path = str(DEFAULT_GEOJSON)
    else:
        st.sidebar.error("Arquivo padrão não encontrado. Faça upload de um GeoJSON.")
        geojson_upload = st.sidebar.file_uploader("GeoJSON estados", type=["geojson", "json"])
        if geojson_upload:
            tmp = Path("outputs") / "tmp_geojson.geojson"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(geojson_upload.getvalue())
            geojson_path = str(tmp)
else:
    geojson_upload = st.sidebar.file_uploader("GeoJSON estados", type=["geojson", "json"])
    if geojson_upload:
        tmp = Path("outputs") / "tmp_geojson.geojson"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(geojson_upload.getvalue())
        geojson_path = str(tmp)
    else:
        st.sidebar.warning("Faça upload de um GeoJSON para gerar mapas.")

st.sidebar.markdown("---")
st.sidebar.header("⚙️ Clusterização")
radius_km = st.sidebar.number_input("radius_km (km)", min_value=1.0, value=100.0, step=10.0)
cap_kwp = st.sidebar.number_input("cap_kwp (kWp)", min_value=100.0, value=12_000.0, step=1000.0)
max_nodes = st.sidebar.number_input("max_nodes", min_value=1, value=3, step=1)
aggregate_colocated = st.sidebar.checkbox("aggregate_colocated", value=False)
colocated_tol_km = st.sidebar.number_input(
    "colocated_tol_km (km)", min_value=0.0, value=0.1, step=0.05, disabled=not aggregate_colocated
)

st.sidebar.markdown("---")
st.sidebar.header("🗺️ Mapas")
make_png = st.sidebar.checkbox("Gerar PNG", value=True)
make_html = st.sidebar.checkbox("Gerar HTML", value=True)
dpi = st.sidebar.number_input("DPI (PNG)", min_value=72, value=200, step=50)
zoom_padding = st.sidebar.slider("zoom_padding", min_value=0.0, max_value=0.5, value=0.10, step=0.02)

btn_run = st.sidebar.button("▶️ Rodar Análise", use_container_width=True)


# --------------------------------------------------------------------------- #
#  Inicialização do session_state
# --------------------------------------------------------------------------- #

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None


# --------------------------------------------------------------------------- #
#  Pré-visualização + mapeamento de colunas (antes de rodar)
# --------------------------------------------------------------------------- #

st.title("🗺️ GDSun Synergy")
st.markdown("Clusterização de usinas solares e mapas de sinergia por blocos regionais.")

df_raw: pd.DataFrame | None = None
load_error: str | None = None

if uploaded_file is not None:
    try:
        df_raw = load_portfolio_bytes(uploaded_file.getvalue(), uploaded_file.name)
    except Exception as e:  # noqa: BLE001
        load_error = str(e)

# Defaults de mapeamento (serão preenchidos se houver arquivo)
id_col = lat_col = lon_col = pot_col = grupo_col = AUTO
pot_unit = "kWp"

if load_error:
    st.error(f"Erro ao ler arquivo: {load_error}")
elif df_raw is not None:
    with st.expander("🔍 Pré-visualização e mapeamento de colunas", expanded=True):
        st.caption("Confira as primeiras linhas e, se necessário, indique manualmente "
                   "qual coluna é cada campo. Deixe em '(detectar automaticamente)' para "
                   "usar a detecção do app.")
        st.dataframe(df_raw.head(10), use_container_width=True)

        cols = [AUTO] + list(df_raw.columns)

        def _guess(cands: list[str]) -> str:
            low = {str(c).strip().lower(): c for c in df_raw.columns}
            for cand in cands:
                if cand in low:
                    return low[cand]
            for cand in cands:
                for lc, orig in low.items():
                    if cand in lc:
                        return orig
            return AUTO

        c1, c2, c3 = st.columns(3)
        with c1:
            id_col = st.selectbox("Coluna de ID (UFV)", cols,
                                  index=cols.index(_guess(["ufv", "usina", "id", "nome", "name"]))
                                  if _guess(["ufv", "usina", "id", "nome", "name"]) in cols else 0)
            grupo_col = st.selectbox("Coluna de Grupo", cols,
                                     index=cols.index(_guess(["grupo", "group", "owner", "empresa"]))
                                     if _guess(["grupo", "group", "owner", "empresa"]) in cols else 0)
        with c2:
            lat_col = st.selectbox("Coluna de Latitude", cols,
                                   index=cols.index(_guess(["latitude", "lat"]))
                                   if _guess(["latitude", "lat"]) in cols else 0)
            lon_col = st.selectbox("Coluna de Longitude", cols,
                                   index=cols.index(_guess(["longitude", "lon", "lng", "long"]))
                                   if _guess(["longitude", "lon", "lng", "long"]) in cols else 0)
        with c3:
            pot_guess = _guess(["pot_kwp", "kwp", "mwp", "mw", "potencia", "potência"])
            pot_col = st.selectbox("Coluna de Potência", cols,
                                   index=cols.index(pot_guess) if pot_guess in cols else 0)
            # palpite de unidade pelo nome
            unit_default = "MWp" if (pot_guess != AUTO and "mw" in str(pot_guess).lower()
                                     and "kw" not in str(pot_guess).lower()) else "kWp"
            pot_unit = st.radio("Unidade da potência", ["kWp", "MWp"],
                                index=0 if unit_default == "kWp" else 1, horizontal=True)


# --------------------------------------------------------------------------- #
#  Lógica ao clicar em Rodar Análise
# --------------------------------------------------------------------------- #

if btn_run:
    if df_raw is None:
        st.sidebar.error("Faça upload de um portfolio válido antes de rodar.")
    else:
        df_input = apply_manual_mapping(
            df_raw, id_col, lat_col, lon_col, pot_col, pot_unit, grupo_col
        )
        with st.spinner("Executando clusterização e mapas..."):
            run_dir = Path("outputs") / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            run_dir.mkdir(parents=True, exist_ok=True)

            cparams = ClusterParams(
                radius_km=float(radius_km),
                cap_kwp=float(cap_kwp),
                max_nodes=int(max_nodes),
                aggregate_colocated=aggregate_colocated,
                colocated_tol_km=float(colocated_tol_km),
            )
            mparams = MapParams(
                output_dir=str(run_dir),
                make_png=make_png,
                make_html=make_html,
                dpi=int(dpi),
                zoom_padding=float(zoom_padding),
            )

            geojson = geojson_path or (str(DEFAULT_GEOJSON) if DEFAULT_GEOJSON.exists() else None)
            result = run_full_analysis(df_input, run_dir, cparams, mparams, geojson)

        if result:
            st.session_state.analysis_result = result
            st.success(f"Análise concluída. Resultados em `{run_dir}`")
            st.rerun()


# --------------------------------------------------------------------------- #
#  Área principal — Resultados
# --------------------------------------------------------------------------- #

if st.session_state.analysis_result is None:
    st.info("👉 Carregue um portfolio na sidebar e clique em **Rodar Análise** para iniciar.")
    st.markdown("---")
    st.caption("Colunas aceitas: usina_id/ufv, lat/latitude, lon/longitude, "
               "pot_kwp ou mwp (convertida para kWp), grupo/group.")
    st.stop()

res = st.session_state.analysis_result
assignment_df = res["assignment_df"]
summary_df = res["summary_df"]
colors_df = res["colors_df"]
report_df = res.get("report_df", pd.DataFrame())
notes = res.get("notes", [])
maps_result = res["maps_result"]
run_dir = res["run_dir"]

# Avisos de normalização (ex.: conversão de unidade)
for note in notes:
    st.info(f"ℹ️ {note}")

# KPIs principais
n_clusters = int(assignment_df["cluster_id"].nunique())
col_pot = None
for c in assignment_df.columns:
    if c.lower() == "pot_kwp":
        col_pot = c
        break

if col_pot is None:
    st.error(f"Coluna de potência não encontrada. Colunas disponíveis: {assignment_df.columns.tolist()}")
    st.stop()

pot_total = float(assignment_df[col_pot].sum())
n_usinas = len(assignment_df)
blocks_meta = maps_result.get("blocks_meta")
n_blocos = len(blocks_meta) if isinstance(blocks_meta, pd.DataFrame) and not blocks_meta.empty else 0

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(
        '<div class="metric-card"><div class="metric-value">' + str(n_clusters) + '</div><div class="metric-label">Clusters</div></div>',
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-value">{pot_total:,.0f}</div><div class="metric-label">Potência Total (kWp)</div></div>',
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        '<div class="metric-card"><div class="metric-value">' + str(n_usinas) + '</div><div class="metric-label">Usinas</div></div>',
        unsafe_allow_html=True,
    )
with col4:
    st.markdown(
        '<div class="metric-card"><div class="metric-value">' + str(n_blocos) + '</div><div class="metric-label">Blocos de Sinergia</div></div>',
        unsafe_allow_html=True,
    )

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

# Tabelas em colunas
col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Summary por Cluster")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

with col_b:
    st.subheader("Assignment — Filtro por Cluster")
    cluster_ids = sorted(assignment_df["cluster_id"].unique())
    selected_cluster = st.selectbox("Cluster", cluster_ids, format_func=lambda x: f"Cluster {x}")
    df_filtered = assignment_df[assignment_df["cluster_id"] == selected_cluster]
    st.dataframe(df_filtered, use_container_width=True, hide_index=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

# Relatório de distâncias entre UFVs dentro dos clusters (clusters.report)
st.subheader("Distâncias entre UFVs por Cluster (clusters_report)")
if isinstance(report_df, pd.DataFrame) and not report_df.empty:
    st.dataframe(report_df, use_container_width=True, hide_index=True)
else:
    st.caption("Sem pares de UFVs no mesmo cluster (todos os clusters têm uma única usina).")

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

# Embed do overview.html
overview_html = maps_result.get("overview_html_path")
if overview_html and Path(overview_html).exists():
    st.subheader("Mapa Overview")
    with open(overview_html, "r", encoding="utf-8") as f:
        html_content = f.read()
    st.components.v1.html(html_content, height=600, scrolling=True)
else:
    st.info("Nenhum mapa overview disponível (verifique se HTML foi gerado e GeoJSON está correto).")

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

# Blocos de sinergia (se houver)
if isinstance(blocks_meta, pd.DataFrame) and not blocks_meta.empty:
    st.subheader("Blocos de Sinergia")
    st.dataframe(blocks_meta, use_container_width=True, hide_index=True)

# Botão de exportar ZIP
st.markdown("---")
zip_bytes = build_zip_bytes(run_dir)
st.download_button(
    label="📦 Exportar ZIP (assignment, summary, colors, clusters_report, mapas)",
    data=zip_bytes,
    file_name=f"gdsun_synergy_{run_dir.name}.zip",
    mime="application/zip",
    use_container_width=False,
)
