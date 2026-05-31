from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import math
import uuid

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from branca.element import MacroElement, Template
from folium.features import DivIcon
from shapely.geometry import box


# ======================================================================================
#  Public API
# ======================================================================================


@dataclass
class MapParams:
    """
    Parâmetros de geração de mapas de sinergia.

    - output_dir: pasta base onde todos os arquivos serão salvos.
    - make_png: se True, gera arquivos PNG.
    - make_html: se True, gera arquivos HTML interativos (Folium).
    - dpi: resolução dos PNG gerados.
    - zoom_padding: fração adicional usada ao expandir o bounding box (zoom) dos mapas.
    - other_group_label: rótulo para o grupo alvo (não GDSun) na legenda.
    """

    output_dir: str
    make_png: bool = True
    make_html: bool = True
    dpi: int = 200
    zoom_padding: float = 0.10
    other_group_label: str = "Outros"


def build_synergy_maps(
    assignment_df: pd.DataFrame,
    colors_df: Optional[pd.DataFrame],
    br_states_geojson_path: str,
    params: MapParams,
) -> Dict[str, object]:
    """Constrói os mapas de sinergia com garantia de execução e logs robustos."""
    try:
        if assignment_df.empty:
            raise ValueError("O DataFrame de assignment está vazio. Não há usinas para gerar mapas.")

        df = assignment_df.copy()
        
        # Garante a existência das colunas
        required_cols = {"cluster_id", "lat", "lon", "grupo"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Colunas obrigatórias faltando no assignment_df para o mapa: {missing}")

        df["grupo_norm"] = df["grupo"].astype(str).str.strip().str.lower()

        # 1. Carrega GeoJSON
        states_gdf = _load_states_geojson(br_states_geojson_path)

        # 2. Cores e Blocos
        ccolors = _build_cluster_color_map(df, colors_df)
        blocks, mixed_ids_global = _identify_synergy_blocks(df, states_gdf)

        # 3. Diretórios com caminhos absolutos garantidos
        base_out = Path(params.output_dir).resolve()
        base_out.mkdir(parents=True, exist_ok=True)
        blocks_dir = base_out / "blocks"
        blocks_dir.mkdir(parents=True, exist_ok=True)

        # 4. Geração Overview
        overview_meta = _build_map_files(
            df=df,
            states_gdf=states_gdf,
            ccolors=ccolors,
            out_prefix="overview",
            out_dir=base_out,
            scope_ufs=None,
            mixed_ids_global=mixed_ids_global,
            other_label=params.other_group_label,
            highlight_color="#ffcc00",
            params=params,
        )

        # 5. Geração Blocks
        block_items = []
        blocks_meta_rows = []

        for idx, block_ufs in enumerate(blocks, start=1):
            block_id = f"block_{idx:02d}"
            block_prefix = f"{block_id}_{'_'.join(block_ufs)}"

            block_meta = _build_map_files(
                df=df,
                states_gdf=states_gdf,
                ccolors=ccolors,
                out_prefix=block_prefix,
                out_dir=blocks_dir,
                scope_ufs=block_ufs,
                mixed_ids_global=mixed_ids_global,
                other_label=params.other_group_label,
                highlight_color="#ffcc00",
                params=params,
            )

            block_items.append({
                "block_id": block_id,
                "ufs": block_ufs,
                "html_path": block_meta.get("html_path"),
                "png_path": block_meta.get("png_path"),
            })

            block_df = block_meta.get("df_draw")
            if isinstance(block_df, pd.DataFrame) and not block_df.empty:
                mixed_ids_local = set(block_meta.get("mixed_cluster_ids", []))
                df_block_mixed = block_df[block_df["cluster_id"].isin(mixed_ids_local)]
                
                # Resgate seguro do valor de potencia
                pot_col = "pot_kwp" if "pot_kwp" in df_block_mixed.columns else "pot_kWp"
                pot_total = float(df_block_mixed[pot_col].sum()) if pot_col in df_block_mixed.columns and not df_block_mixed.empty else 0.0
                
                blocks_meta_rows.append({
                    "block_id": block_id,
                    "ufs": ",".join(block_ufs),
                    "n_mixed_clusters": int(df_block_mixed["cluster_id"].nunique()) if not df_block_mixed.empty else 0,
                    "n_usinas": int(len(df_block_mixed)),
                    "pot_total_kWp": pot_total,
                })

        return {
            "overview_html_path": overview_meta.get("html_path"),
            "overview_png_path": overview_meta.get("png_path"),
            "block_items": block_items,
            "blocks_meta": pd.DataFrame(blocks_meta_rows),
        }

    except Exception as e:
        # Relança um erro explícito detalhando o trace no terminal do streamllit
        raise RuntimeError(f"ERRO CRÍTICO no Map Factory: {str(e)}") from e


# ======================================================================================
#  Helpers de dados / cores / blocos
# ======================================================================================


def _load_states_geojson(states_path: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(states_path)
    # Corrige geometrias inválidas
    gdf["geometry"] = gdf.geometry.buffer(0)

    # Normaliza coluna de sigla de UF
    for c in ["sigla", "SIGLA", "uf", "UF", "SIGLA_UF"]:
        if c in gdf.columns:
            gdf["UF_NORM"] = gdf[c].astype(str).str.strip().str.upper()
            break

    if gdf.crs is None:
        gdf.set_crs(epsg=4326, inplace=True)
    else:
        gdf = gdf.to_crs(epsg=4326)

    return gdf


def _build_cluster_color_map(
    df: pd.DataFrame,
    colors_df: Optional[pd.DataFrame],
) -> Dict[int, str]:
    """
    Constrói o dicionário {cluster_id -> cor_hex}.
    Se colors_df for None ou incompleto, cores padrão são geradas.
    """
    ccolors: Dict[int, str] = {}

    if colors_df is not None and not colors_df.empty:
        cols = {str(c).strip().lower(): c for c in colors_df.columns}
        cid_col = cols.get("cluster_id")
        col_col = cols.get("color_hex") or cols.get("color")
        if cid_col and col_col:
            for _, r in colors_df.iterrows():
                try:
                    cid = int(r[cid_col])
                    cval = str(r[col_col]).strip()
                    if cval:
                        ccolors[cid] = cval
                except Exception:
                    continue

    # Preenche cores padrão para clusters sem definição explícita
    for cid in sorted(df["cluster_id"].unique()):
        cid_int = int(cid)
        if cid_int not in ccolors:
            ccolors[cid_int] = _color_from_id(cid_int)

    return ccolors


def _identify_synergy_blocks(
    df: pd.DataFrame,
    states_gdf: gpd.GeoDataFrame,
) -> Tuple[List[List[str]], set]:
    """
    Identifica blocos de sinergia entre UF's:
    - Primeiro encontra clusters mistos (GDSun + Outros).
    - Depois vê em quais UF's esses clusters estão presentes e constrói
      componentes conexos de UF's.
    """
    import networkx as nx
    import geopandas as gpd  # type: ignore

    comp = df.groupby("cluster_id")["grupo_norm"].apply(lambda s: set(s.unique()))
    mixed_ids = {cid for cid, gset in comp.items() if len(gset) > 1}

    df_mixed = df[df["cluster_id"].isin(mixed_ids)].copy()
    if df_mixed.empty:
        return [], mixed_ids

    gdf_pts = gpd.GeoDataFrame(
        df_mixed,
        geometry=gpd.points_from_xy(df_mixed.lon, df_mixed.lat),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(gdf_pts, states_gdf, how="inner", predicate="intersects")
    if joined.empty:
        return [], mixed_ids

    G = nx.Graph()
    all_mixed_ufs = joined["UF_NORM"].unique()
    G.add_nodes_from(all_mixed_ufs)

    for cid, block in joined.groupby("cluster_id"):
        ufs_in_cluster = block["UF_NORM"].unique()
        if len(ufs_in_cluster) > 1:
            for i in range(len(ufs_in_cluster)):
                for j in range(i + 1, len(ufs_in_cluster)):
                    G.add_edge(ufs_in_cluster[i], ufs_in_cluster[j])

    blocks = [list(c) for c in nx.connected_components(G)]
    return blocks, mixed_ids


# ======================================================================================
#  Visual helpers (mantendo estética original)
# ======================================================================================


def _haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def _midpoint(lat1, lon1, lat2, lon2):
    return (lat1 + lat2) / 2, (lon1 + lon2) / 2


def _sort_points_angularly(coords):
    """Ordena pontos angularmente em torno do centróide."""
    if not coords:
        return []
    if len(coords) <= 2:
        return coords
    c_lat = sum(p[0] for p in coords) / len(coords)
    c_lon = sum(p[1] for p in coords) / len(coords)
    return sorted(coords, key=lambda p: math.atan2(p[0] - c_lat, p[1] - c_lon))


def _get_perpendicular_callout(p1, p2, offset_deg=0.10):
    """Calcula callout perpendicular (para linhas de 2 pontos)."""
    lat1, lon1 = p1
    lat2, lon2 = p2
    mid_lat, mid_lon = _midpoint(lat1, lon1, lat2, lon2)

    d_lat = lat2 - lat1
    d_lon = lon2 - lon1
    length = math.sqrt(d_lat**2 + d_lon**2)

    if length == 0:
        return (mid_lat, mid_lon), (mid_lat, mid_lon)

    # Vetor perpendicular (-y, x)
    perp_lat = -d_lon / length
    perp_lon = d_lat / length

    label_lat = mid_lat + perp_lat * offset_deg
    label_lon = mid_lon + perp_lon * offset_deg

    return (mid_lat, mid_lon), (label_lat, label_lon)


def _get_outward_callout(p1, p2, centroid, offset_deg=0.10):
    """Calcula callout radial para fora (para polígonos)."""
    mid_lat, mid_lon = _midpoint(p1[0], p1[1], p2[0], p2[1])
    c_lat, c_lon = centroid

    vec_lat = mid_lat - c_lat
    vec_lon = mid_lon - c_lon

    length = math.sqrt(vec_lat**2 + vec_lon**2)

    # Fallback se geometria for inválida
    if length == 0:
        return _get_perpendicular_callout(p1, p2, offset_deg)

    norm_lat = vec_lat / length
    norm_lon = vec_lon / length

    label_lat = mid_lat + norm_lat * offset_deg
    label_lon = mid_lon + norm_lon * offset_deg

    return (mid_lat, mid_lon), (label_lat, label_lon)


def _get_svg_icon(shape, color="black", size=14):
    if shape == "circle":
        return (
            f'<svg width="{size}" height="{size}" style="vertical-align:middle;">'
            f'<circle cx="{size/2}" cy="{size/2}" r="{size/2-1}" '
            f'stroke="{color}" stroke-width="1.5" fill="{color}" fill-opacity="0.3" />'
            f"</svg>"
        )
    if shape == "triangle":
        return (
            f'<svg width="{size}" height="{size}" style="vertical-align:middle;">'
            f'<polygon points="{size/2},1 {size-1},{size-1} 1,{size-1}" '
            f'stroke="{color}" stroke-width="1.5" fill="{color}" fill-opacity="0.3" />'
            f"</svg>"
        )
    return ""


def _color_from_id(cid: int) -> str:
    palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]
    return palette[int(cid) % len(palette)]


def _get_text_color(hex_color: str) -> str:
    hex_color = hex_color.strip().lstrip("#")
    try:
        r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
        return "#000000" if (0.299 * r + 0.587 * g + 0.114 * b) / 255 > 0.6 else "#ffffff"
    except Exception:
        return "#000000"


# ======================================================================================
#  Builder principal (overview + zoom), mantendo estética HTML original
# ======================================================================================


def _build_map_files(
    df: pd.DataFrame,
    states_gdf: gpd.GeoDataFrame,
    ccolors: Dict[int, str],
    out_prefix: str,
    out_dir: Path,
    scope_ufs: Optional[Sequence[str]],
    mixed_ids_global: Sequence[int],
    other_label: str,
    highlight_color: str,
    params: MapParams,
) -> Dict[str, object]:
    """
    Cria os arquivos de mapa (PNG/HTML) para:
      - overview (scope_ufs=None) ou
      - zoom de um bloco específico (scope_ufs != None).

    Retorna metadados com paths gerados e alguns dados auxiliares.
    """
    is_zoom = scope_ufs is not None

    # Parâmetros dependentes de overview/zoom
    if is_zoom:
        radius_gdsun = 10
        radius_maxima = 12
        png_size_gdsun = 180
        png_size_maxima = 220
        line_weight = 3.5
        font_size_dist = "10px"
        marker_lw_mixed = 2.0
        callout_offset = 0.12  # offset maior para callouts em zoom
    else:
        radius_gdsun = 4
        radius_maxima = 5
        png_size_gdsun = 30
        png_size_maxima = 45
        line_weight = 1.5
        font_size_dist = "9px"
        marker_lw_mixed = 0.8
        callout_offset = 0.0

    # ------------------------------------------------------------------ #
    #  Filtragem por escopo (overview vs bloco)
    # ------------------------------------------------------------------ #

    if is_zoom:
        target_gdf = states_gdf[states_gdf["UF_NORM"].isin(scope_ufs)]
        gdf_all_pts = gpd.GeoDataFrame(
            df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326"
        )
        pts_in_scope = gpd.sjoin(gdf_all_pts, target_gdf, how="inner", predicate="intersects")

        ids_touching = pts_in_scope["cluster_id"].unique()
        valid_ids = [cid for cid in ids_touching if cid in mixed_ids_global]

        df_draw = df[df["cluster_id"].isin(valid_ids)].copy()
        bounds = target_gdf.total_bounds
    else:
        target_gdf = states_gdf
        df_draw = df.copy()
        # bounding box "fixo" aproximado do Brasil
        bounds = [-75, -35, -30, 5]

    if df_draw.empty and is_zoom:
        # Nada para desenhar neste bloco
        return {
            "html_path": None,
            "png_path": None,
            "df_draw": df_draw,
            "mixed_cluster_ids": [],
        }

    comp_local = df_draw.groupby("cluster_id")["grupo_norm"].apply(lambda s: set(s.unique()))
    mixed_ids_local = {cid for cid, gset in comp_local.items() if len(gset) > 1}

    total_gdsun = int((df_draw["grupo_norm"] == "gdsun").sum())
    total_other = int(len(df_draw) - total_gdsun)
    count_mixed = len(mixed_ids_local)

    # Resolução robusta dos caminhos de saída
    png_path_obj = (out_dir / f"{out_prefix}.png").resolve()
    html_path_obj = (out_dir / f"{out_prefix}.html").resolve()

    # ------------------------------------------------------------------ #
    #  PNG (matplotlib)
    # ------------------------------------------------------------------ #

    if params.make_png:
        fig, ax = plt.subplots(figsize=(12, 12))

        if is_zoom:
            target_gdf.plot(
                ax=ax,
                facecolor="#fdfdfd",
                edgecolor="#444",
                linewidth=1.2,
                alpha=1.0,
            )
            ax.set_facecolor("white")
        else:
            states_gdf.plot(
                ax=ax,
                facecolor="white",
                edgecolor="#ddd",
                linewidth=0.5,
            )
            df_glob_mixed = df[df["cluster_id"].isin(mixed_ids_global)]
            
            # Correção de sjoin com DataFrame vazio
            if not df_glob_mixed.empty:
                gdf_glob_mixed = gpd.GeoDataFrame(
                    df_glob_mixed,
                    geometry=gpd.points_from_xy(df_glob_mixed.lon, df_glob_mixed.lat),
                    crs="EPSG:4326",
                )
                states_with_mixed = gpd.sjoin(
                    states_gdf, gdf_glob_mixed, how="inner", predicate="intersects"
                )["UF_NORM"].unique()
                gdf_highlight = states_gdf[states_gdf["UF_NORM"].isin(states_with_mixed)]
            else:
                gdf_highlight = gpd.GeoDataFrame(columns=states_gdf.columns, crs=states_gdf.crs)
                
            if not gdf_highlight.empty:
                gdf_highlight.plot(
                    ax=ax,
                    facecolor=highlight_color,
                    edgecolor="#666",
                    linewidth=0.8,
                    alpha=0.9,
                )

        gdf_plot = gpd.GeoDataFrame(
            df_draw, geometry=gpd.points_from_xy(df_draw.lon, df_draw.lat)
        )
        gdf_plot["c"] = gdf_plot["cluster_id"].apply(
            lambda x: ccolors.get(int(x), _color_from_id(int(x)))
        )

        # Desenho das linhas/polígonos
        for cid, block in gdf_plot.groupby("cluster_id"):
            color = block.iloc[0]["c"]
            coords = block.geometry.apply(lambda g: (g.x, g.y)).tolist()  # lon, lat
            coords_latlon = [(y, x) for x, y in coords]

            if len(coords) >= 2:
                if len(coords) == 2:
                    ax.plot(
                        [coords[0][0], coords[1][0]],
                        [coords[0][1], coords[1][1]],
                        color=color,
                        linestyle="--",
                        linewidth=1.5 if is_zoom else 0.5,
                        alpha=0.7,
                    )
                else:
                    sorted_latlon = _sort_points_angularly(coords_latlon)
                    sorted_xy = [(lo, la) for la, lo in sorted_latlon]
                    sorted_xy.append(sorted_xy[0])
                    xs, ys = zip(*sorted_xy)
                    ax.plot(
                        xs,
                        ys,
                        color=color,
                        linestyle="--",
                        linewidth=1.5 if is_zoom else 0.5,
                        alpha=0.7,
                    )

        # Marcadores
        for _, r in gdf_plot.iterrows():
            marker = "o" if r["grupo_norm"] == "gdsun" else "^"
            size = png_size_gdsun if r["grupo_norm"] == "gdsun" else png_size_maxima
            is_mixed = r["cluster_id"] in mixed_ids_local
            edge_c = "black" if is_mixed else "#999"
            lw = marker_lw_mixed if is_mixed else 0.5
            z = 10 if is_mixed else 5
            ax.scatter(
                r.geometry.x,
                r.geometry.y,
                marker=marker,
                c=r["c"],
                edgecolor=edge_c,
                linewidth=lw,
                s=size,
                zorder=z,
            )

        minx, miny, maxx, maxy = bounds
        dx, dy = (maxx - minx) * params.zoom_padding, (maxy - miny) * params.zoom_padding
        ax.set_xlim(minx - dx, maxx + dx)
        ax.set_ylim(miny - dy, maxy + dy)
        ax.set_axis_off()
        plt.tight_layout()

        fig.savefig(
            png_path_obj,
            dpi=params.dpi,
            bbox_inches="tight",
            transparent=False,
            facecolor="white",
        )
        plt.close(fig)

    # ------------------------------------------------------------------ #
    #  HTML (folium, com drawer lateral + legenda)
    # ------------------------------------------------------------------ #

    if params.make_html:
        minx, miny, maxx, maxy = bounds

        if is_zoom:
            m = folium.Map(
                location=[(miny + maxy) / 2, (minx + maxx) / 2],
                zoom_start=6,
                tiles="OpenStreetMap",
            )

            try:
                state_geom = target_gdf.union_all()
            except AttributeError:
                state_geom = target_gdf.unary_union

            mask_geo = box(minx - 5, miny - 5, maxx + 5, maxy + 5)
            mask_poly = mask_geo.difference(state_geom)
            folium.GeoJson(
                mask_poly,
                style_function=lambda x: {
                    "fillColor": "white",
                    "color": "white",
                    "weight": 0,
                    "fillOpacity": 1,
                },
            ).add_to(m)
            folium.GeoJson(
                target_gdf.__geo_interface__,
                style_function=lambda x: {
                    "fillColor": highlight_color,
                    "color": "#333",
                    "weight": 2,
                    "fillOpacity": 0.4,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["UF_NORM"],
                    aliases=["Estado:"],
                ),
            ).add_to(m)
        else:
            m = folium.Map(
                location=[(miny + maxy) / 2, (minx + maxx) / 2],
                zoom_start=6,
                tiles=None,
            )
            m.get_root().header.add_child(
                folium.Element(
                    "<style>.leaflet-container { background: #FFFFFF !important; }</style>"
                )
            )

            df_glob_mixed = df[df["cluster_id"].isin(mixed_ids_global)]
            
            # Correção de sjoin com DataFrame vazio para o HTML
            if not df_glob_mixed.empty:
                gdf_glob_mixed = gpd.GeoDataFrame(
                    df_glob_mixed,
                    geometry=gpd.points_from_xy(df_glob_mixed.lon, df_glob_mixed.lat),
                    crs="EPSG:4326",
                )
                states_with_mixed = gpd.sjoin(
                    states_gdf, gdf_glob_mixed, how="inner", predicate="intersects"
                )["UF_NORM"].unique()
            else:
                states_with_mixed = []

            def style_fn(x):
                uf = x["properties"].get("UF_NORM")
                is_mixed_state = uf in states_with_mixed
                return {
                    "fillColor": highlight_color if is_mixed_state else "white",
                    "color": "#aaaaaa",
                    "weight": 1,
                    "fillOpacity": 0.9 if is_mixed_state else 1,
                }

            folium.GeoJson(states_gdf.__geo_interface__, style_function=style_fn).add_to(
                m
            )

        m.fit_bounds([[miny, minx], [maxy, maxx]])

        # Desenho dos clusters (linhas/polígonos + callouts)
        for cid, block in df_draw.groupby("cluster_id"):
            color = ccolors.get(int(cid), _color_from_id(int(cid)))
            is_m = cid in mixed_ids_local
            coords = list(zip(block["lat"], block["lon"]))

            # Caso 1: linha (2 pontos)
            if len(coords) == 2:
                p1, p2 = coords[0], coords[1]
                folium.PolyLine(
                    [p1, p2],
                    color=color,
                    weight=line_weight,
                    opacity=0.9,
                    dash_array="6,4",
                ).add_to(m)

                if is_zoom:
                    dist_km = _haversine(p1[0], p1[1], p2[0], p2[1])
                    pt_anchor, pt_label = _get_perpendicular_callout(
                        p1, p2, offset_deg=callout_offset
                    )

                    folium.PolyLine(
                        [pt_anchor, pt_label],
                        color="#666",
                        weight=1,
                        dash_array="3,3",
                        opacity=0.8,
                    ).add_to(m)

                    label_html = f"""
                    <div style="font-size:{font_size_dist}; font-weight:bold; color:#000; background:#fff;
                    padding:1px 3px; border:1px solid #777; border-radius:3px;
                    width: max-content; white-space: nowrap; box-shadow:1px 1px 3px rgba(0,0,0,0.2);">
                        {dist_km:.1f} km
                    </div>"""
                    folium.Marker(
                        location=pt_label,
                        icon=DivIcon(
                            html=label_html,
                            icon_size=(80, 20),
                            icon_anchor=(40, 10),
                        ),
                    ).add_to(m)

            # Caso 2: polígono (> 2 pontos)
            elif len(coords) > 2:
                cent_lat = sum(c[0] for c in coords) / len(coords)
                cent_lon = sum(c[1] for c in coords) / len(coords)
                centroid = (cent_lat, cent_lon)

                sorted_coords = _sort_points_angularly(coords)
                loop_coords = sorted_coords + [sorted_coords[0]]

                folium.PolyLine(
                    loop_coords,
                    color=color,
                    weight=line_weight,
                    opacity=0.9,
                    dash_array="6,4",
                ).add_to(m)

                if is_zoom:
                    for i in range(len(sorted_coords)):
                        p1 = sorted_coords[i]
                        p2 = sorted_coords[(i + 1) % len(sorted_coords)]

                        dist_km = _haversine(p1[0], p1[1], p2[0], p2[1])
                        pt_anchor, pt_label = _get_outward_callout(
                            p1, p2, centroid, offset_deg=callout_offset
                        )

                        folium.PolyLine(
                            [pt_anchor, pt_label],
                            color="#666",
                            weight=1,
                            dash_array="3,3",
                            opacity=0.8,
                        ).add_to(m)

                        label_html = f"""
                        <div style="font-size:{font_size_dist}; font-weight:bold; color:#000; background:#fff;
                        padding:1px 3px; border:1px solid #777; border-radius:3px;
                        width: max-content; white-space: nowrap; box-shadow:1px 1px 3px rgba(0,0,0,0.2);">
                            {dist_km:.1f} km
                        </div>"""
                        folium.Marker(
                            location=pt_label,
                            icon=DivIcon(
                                html=label_html,
                                icon_size=(80, 20),
                                icon_anchor=(40, 10),
                            ),
                        ).add_to(m)

            # Marcadores
            for _, r in block.iterrows():
                rad = radius_gdsun if r["grupo_norm"] == "gdsun" else radius_maxima
                str_c = "black" if is_m else "#666"
                wei = marker_lw_mixed if is_m else 1
                op = 1.0 if is_m else 0.7
                
                # Resgate seguro dos valores para evitar KeyError
                usina_id_val = r.get('usina_id', 'N/A')
                pot_val = r.get('pot_kwp', r.get('pot_kWp', 0.0))
                
                popup_html = (
                    "<div style=\"font-family:Arial; font-size:12px;\">"
                    f"<b>{usina_id_val}</b><br>{pot_val:.0f} kWp</div>"
                )

                if r["grupo_norm"] == "gdsun":
                    folium.CircleMarker(
                        [r["lat"], r["lon"]],
                        radius=rad,
                        color=str_c,
                        weight=wei,
                        fill=True,
                        fill_color=color,
                        fill_opacity=op,
                        popup=popup_html,
                    ).add_to(m)
                else:
                    folium.features.RegularPolygonMarker(
                        [r["lat"], r["lon"]],
                        number_of_sides=3,
                        radius=rad,
                        rotation=0,
                        color=str_c,
                        weight=wei,
                        fill_color=color,
                        fill_opacity=op,
                        popup=popup_html,
                    ).add_to(m)

        # ------------------------------------------------------------------ #
        #  UI Slide-in (drawer lateral + legenda), preservando estética
        # ------------------------------------------------------------------ #

        unique_id = uuid.uuid4().hex[:6]
        block_display_name = (
            f"Sinergia {'-'.join(scope_ufs)}" if scope_ufs else "Sinergia"
        )

        # 1. Tabela lateral (apenas em zoom)
        if is_zoom:
            rows_html = []
            df_tab = df_draw[df_draw["cluster_id"].isin(mixed_ids_local)].copy()
            if not df_tab.empty:
                clust_sum = df_tab.groupby("cluster_id")["pot_kwp"].sum()
                for cid in sorted(clust_sum.index):
                    block_c = df_tab[df_tab["cluster_id"] == cid].sort_values(
                        "grupo_norm"
                    )
                    c_hex = ccolors.get(int(cid), _color_from_id(int(cid)))
                    txt_c = _get_text_color(c_hex)
                    tot = clust_sum[cid]
                    rows_html.append(
                        "<tr style='background:{bg}; color:{fg}; font-weight:bold;'>"
                        "<td colspan='4'>Cluster {cid} ({tot:.0f} kWp)</td></tr>".format(
                            bg=c_hex, fg=txt_c, cid=cid, tot=tot
                        )
                    )
                    for r in block_c.to_dict("records"):
                        icon = _get_svg_icon(
                            "circle" if r.get("grupo_norm") == "gdsun" else "triangle",
                            color="#555",
                        )
                        uid_val = r.get("usina_id", "N/A")
                        pot_val = r.get("pot_kwp", r.get("pot_kWp", 0.0))
                        grp_val = r.get("grupo", "N/A")
                        
                        rows_html.append(
                            "<tr><td>{icon}</td><td>{uid}</td>"
                            "<td style='text-align:right'>{pot:.0f}</td>"
                            "<td>{grp}</td></tr>".format(
                                icon=icon,
                                uid=uid_val,
                                pot=pot_val,
                                grp=grp_val,
                            )
                        )
                full_tbl = "".join(rows_html)

                html_tbl = f"""
                {{% macro html(this, kwargs) %}}
                <style>
                    .drawer-right {{ position: fixed; top: 100px; right: -320px; width: 320px; height: auto; transition: right 0.3s; z-index: 9999; font-family: 'Segoe UI', Arial; }}
                    .drawer-right:hover {{ right: 0; }}
                    .drawer-tab-r {{ position: absolute; left: -30px; top: 0; width: 30px; height: 100px; background: #343a40; color: white; border-radius: 5px 0 0 5px; display: flex; align-items: center; justify-content: center; cursor: pointer; box-shadow: -2px 2px 5px rgba(0,0,0,0.2); }}
                    .drawer-content-r {{ background: white; border-left: 1px solid #ccc; height: 100%; max-height: 500px; overflow-y: auto; padding: 0; box-shadow: -4px 4px 12px rgba(0,0,0,0.15); }}
                    table {{ width: 100%; border-collapse: collapse; font-size: 11px; }} td, th {{ padding: 6px; border-bottom: 1px solid #eee; }}
                </style>
                <div class="drawer-right">
                    <div class="drawer-tab-r">
                        <div style="writing-mode: vertical-rl; transform: rotate(180deg); font-weight:bold; font-size:12px;">
                            {block_display_name}
                        </div>
                    </div>
                    <div class="drawer-content-r">
                        <div style="background:#343a40; color:white; padding:10px;">{block_display_name}</div>
                        <table><tbody>{full_tbl}</tbody></table>
                    </div>
                </div>
                {{% endmacro %}}
                """
                macro_tbl = MacroElement()
                macro_tbl._template = Template(html_tbl)
                m.get_root().add_child(macro_tbl)

        # 2. Legenda (drawer esquerdo)
        dist_legend_item = (
            "<div>📍 Distâncias (Callout)</div>" if is_zoom else ""
        )
        leg_html = f"""
        {{% macro html(this, kwargs) %}}
        <style>
            .drawer-left {{ position: fixed; bottom: 80px; left: -220px; width: 220px; height: auto; transition: left 0.3s; z-index: 9999; font-family: 'Segoe UI', Arial; }}
            .drawer-left:hover {{ left: 0; }}
            .drawer-tab-l {{ position: absolute; right: -30px; top: 0; width: 30px; height: 80px; background: #f8f9fa; color: #333; border: 1px solid #ccc; border-left: none; border-radius: 0 5px 5px 0; display: flex; align-items: center; justify-content: center; cursor: pointer; box-shadow: 2px 2px 5px rgba(0,0,0,0.1); }}
            .drawer-content-l {{ background: white; border: 1px solid #ccc; padding: 15px; box-shadow: 4px 4px 12px rgba(0,0,0,0.15); border-radius: 0 4px 4px 0; }}
        </style>
        <div class="drawer-left">
            <div class="drawer-tab-l">
                <div style="writing-mode: vertical-rl; font-weight:bold; font-size:12px;">LEGENDA</div>
            </div>
            <div class="drawer-content-l">
                <div style="font-weight:bold; margin-bottom:10px; border-bottom:1px solid #eee;">Legenda</div>
                <div style="display:flex; align-items:center; gap:10px; margin-bottom:8px; font-size:12px;">
                    {_get_svg_icon('circle', color='#333', size=16)}
                    <span><b>GDSun</b> ({total_gdsun})</span>
                </div>
                <div style="display:flex; align-items:center; gap:10px; margin-bottom:12px; font-size:12px;">
                    {_get_svg_icon('triangle', color='#333', size=16)}
                    <span><b>{other_label}</b> ({total_other})</span>
                </div>
                <div style="background:#f8f9fa; padding:8px; border-radius:4px; font-size:11px; color:#666;">
                    <div>⚡ <b>{count_mixed}</b> Clusters Mistos</div>
                    {dist_legend_item}
                </div>
            </div>
        </div>
        {{% endmacro %}}
        """
        macro_leg = MacroElement()
        macro_leg._template = Template(leg_html)
        m.get_root().add_child(macro_leg)

        m.save(str(html_path_obj))

    return {
        "html_path": str(html_path_obj) if params.make_html else None,
        "png_path": str(png_path_obj) if params.make_png else None,
        "df_draw": df_draw,
        "mixed_cluster_ids": list(mixed_ids_local),
    }