#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
icm_map_factory_v21_final.py
----------------------------------------------------------------------
Ajustes Finais V21 (Polygon + Callout):
1. Topologia: Polígono (3+ pontos) ou Linha (2 pontos).
2. Callouts nas Arestas: As etiquetas de distância partem do meio da aresta
   e são projetadas para FORA do polígono com uma linha guia (Leader Line).
   Isso deixa o perímetro do polígono limpo e legível.
3. Fixes: Mantidos os fixes de geometria (union_all) e estabilidade da V20.
"""

import argparse
import math
import os
import uuid
from pathlib import Path

import pandas as pd
import folium
from folium.features import DivIcon
from branca.element import MacroElement, Template
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import box

# ----------------- Math Helpers ----------------- #

def _haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def _midpoint(lat1, lon1, lat2, lon2):
    return ((lat1 + lat2) / 2, (lon1 + lon2) / 2)

def _sort_points_angularly(coords):
    """Ordena pontos angularmente em torno do centróide."""
    if not coords: return []
    if len(coords) <= 2: return coords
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

# ----------------- Visual Helpers ----------------- #

def _get_svg_icon(shape, color="black", size=14):
    if shape == "circle":
        return f'''<svg width="{size}" height="{size}" style="vertical-align:middle;"><circle cx="{size/2}" cy="{size/2}" r="{size/2-1}" stroke="{color}" stroke-width="1.5" fill="{color}" fill-opacity="0.3" /></svg>'''
    elif shape == "triangle":
        return f'''<svg width="{size}" height="{size}" style="vertical-align:middle;"><polygon points="{size/2},1 {size-1},{size-1} 1,{size-1}" stroke="{color}" stroke-width="1.5" fill="{color}" fill-opacity="0.3" /></svg>'''
    return ""

def _color_from_id(cid: int) -> str:
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    return palette[int(cid) % len(palette)]

def _get_text_color(hex_color: str) -> str:
    hex_color = hex_color.strip().lstrip('#')
    try:
        r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        return "#000000" if (0.299*r + 0.587*g + 0.114*b)/255 > 0.6 else "#ffffff"
    except: return "#000000"

# ----------------- Loaders ----------------- #

def load_data(assign_path, states_path, colors_path):
    df = pd.read_csv(assign_path)
    df["grupo_norm"] = df["grupo"].astype(str).str.strip().str.lower()
    
    gdf = gpd.read_file(states_path)
    gdf["geometry"] = gdf.geometry.buffer(0)
    for c in ["sigla", "SIGLA", "uf", "UF", "SIGLA_UF"]:
        if c in gdf.columns:
            gdf["UF_NORM"] = gdf[c].astype(str).str.strip().str.upper()
            break
    if gdf.crs is None: gdf.set_crs(epsg=4326, inplace=True)
    else: gdf = gdf.to_crs(epsg=4326)
    
    ccolors = {}
    if colors_path and Path(colors_path).exists():
        dfc = pd.read_csv(colors_path)
        cols = {str(c).strip().lower(): c for c in dfc.columns}
        cid_col, col_col = cols.get("cluster_id"), cols.get("color_hex") or cols.get("color")
        if cid_col and col_col:
            for _, r in dfc.iterrows():
                try: ccolors[int(r[cid_col])] = str(r[col_col]).strip()
                except: continue
    return df, gdf, ccolors

# ----------------- Lógica de Blocos ----------------- #

def identify_synergy_blocks(df, states_gdf):
    import networkx as nx
    comp = df.groupby("cluster_id")["grupo_norm"].apply(lambda s: set(s.unique()))
    mixed_ids = {cid for cid, gset in comp.items() if len(gset) > 1}
    
    df_mixed = df[df["cluster_id"].isin(mixed_ids)].copy()
    gdf_pts = gpd.GeoDataFrame(df_mixed, geometry=gpd.points_from_xy(df_mixed.lon, df_mixed.lat), crs="EPSG:4326")
    joined = gpd.sjoin(gdf_pts, states_gdf, how="inner", predicate="intersects")
    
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

# ----------------- Builders ----------------- #

def build_map_files(
    df, states_gdf, ccolors, 
    out_prefix, out_dir, 
    scope_ufs=None, 
    mixed_ids_global=None,
    other_label="Outros",
    highlight_color="#ffcc00"
):
    is_zoom = (scope_ufs is not None)
    
    if is_zoom:
        radius_gdsun = 10
        radius_maxima = 12
        png_size_gdsun = 180
        png_size_maxima = 220
        line_weight = 3.5
        font_size_dist = "10px"
        marker_lw_mixed = 2.0 
        
        # OFFSET MAIOR PARA O "LEADER LINE" APARECER
        callout_offset = 0.12 
    else:
        radius_gdsun = 4
        radius_maxima = 5
        png_size_gdsun = 30
        png_size_maxima = 45
        line_weight = 1.5
        font_size_dist = "9px"
        marker_lw_mixed = 0.8
        callout_offset = 0.0

    # --- Filtragem ---
    if is_zoom:
        target_gdf = states_gdf[states_gdf["UF_NORM"].isin(scope_ufs)]
        gdf_all_pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326")
        pts_in_scope = gpd.sjoin(gdf_all_pts, target_gdf, how="inner", predicate="intersects")
        
        ids_touching = pts_in_scope["cluster_id"].unique()
        valid_ids = [cid for cid in ids_touching if cid in mixed_ids_global]
        
        df_draw = df[df["cluster_id"].isin(valid_ids)].copy()
        bounds = target_gdf.total_bounds
    else:
        target_gdf = states_gdf
        df_draw = df.copy()
        bounds = [-75, -35, -30, 5]

    if df_draw.empty and is_zoom:
        return

    comp_local = df_draw.groupby("cluster_id")["grupo_norm"].apply(lambda s: set(s.unique()))
    mixed_ids_local = {cid for cid, gset in comp_local.items() if len(gset) > 1}
    
    total_gdsun = (df_draw["grupo_norm"] == "gdsun").sum()
    total_other = len(df_draw) - total_gdsun
    count_mixed = len(mixed_ids_local)
    
    # ----------------- PNG ----------------- #
    fig, ax = plt.subplots(figsize=(12, 12))
    
    if is_zoom:
        target_gdf.plot(ax=ax, facecolor="#fdfdfd", edgecolor="#444", linewidth=1.2, alpha=1.0)
        ax.set_facecolor('white')
    else:
        states_gdf.plot(ax=ax, facecolor="white", edgecolor="#ddd", linewidth=0.5)
        df_glob_mixed = df[df["cluster_id"].isin(mixed_ids_global)]
        gdf_glob_mixed = gpd.GeoDataFrame(df_glob_mixed, geometry=gpd.points_from_xy(df_glob_mixed.lon, df_glob_mixed.lat), crs="EPSG:4326")
        states_with_mixed = gpd.sjoin(states_gdf, gdf_glob_mixed, how="inner", predicate="intersects")["UF_NORM"].unique()
        gdf_highlight = states_gdf[states_gdf["UF_NORM"].isin(states_with_mixed)]
        if not gdf_highlight.empty:
            gdf_highlight.plot(ax=ax, facecolor=highlight_color, edgecolor="#666", linewidth=0.8, alpha=0.9)

    gdf_plot = gpd.GeoDataFrame(df_draw, geometry=gpd.points_from_xy(df_draw.lon, df_draw.lat))
    gdf_plot["c"] = gdf_plot["cluster_id"].apply(lambda x: ccolors.get(int(x), _color_from_id(int(x))))
    
    # --- DESENHO PNG (POLÍGONO/LINHA) ---
    for cid, block in gdf_plot.groupby("cluster_id"):
        color = block.iloc[0]["c"]
        coords = block.geometry.apply(lambda g: (g.x, g.y)).tolist() # lon, lat
        coords_latlon = [(y, x) for x, y in coords]
        
        if len(coords) >= 2:
            if len(coords) == 2:
                ax.plot([coords[0][0], coords[1][0]], [coords[0][1], coords[1][1]], color=color, linestyle="--", linewidth=1.5 if is_zoom else 0.5, alpha=0.7)
            else:
                sorted_latlon = _sort_points_angularly(coords_latlon)
                sorted_xy = [(lo, la) for la, lo in sorted_latlon]
                sorted_xy.append(sorted_xy[0])
                xs, ys = zip(*sorted_xy)
                ax.plot(xs, ys, color=color, linestyle="--", linewidth=1.5 if is_zoom else 0.5, alpha=0.7)

    for _, r in gdf_plot.iterrows():
        marker = "o" if r["grupo_norm"] == "gdsun" else "^"
        size = png_size_gdsun if r["grupo_norm"] == "gdsun" else png_size_maxima
        is_mixed = r["cluster_id"] in mixed_ids_local
        edge_c = "black" if is_mixed else "#999"
        lw = marker_lw_mixed if is_mixed else 0.5
        z = 10 if is_mixed else 5
        ax.scatter(r.geometry.x, r.geometry.y, marker=marker, c=r["c"], edgecolor=edge_c, linewidth=lw, s=size, zorder=z)

    minx, miny, maxx, maxy = bounds
    dx, dy = (maxx-minx)*0.1, (maxy-miny)*0.1
    ax.set_xlim(minx-dx, maxx+dx)
    ax.set_ylim(miny-dy, maxy+dy)
    ax.set_axis_off()
    plt.tight_layout()
    png_path = out_dir / f"{out_prefix}.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", transparent=False, facecolor='white')
    plt.close(fig)
    print(f"  [PNG] Salvo: {png_path}")

    # ----------------- HTML ----------------- #
    
    minx, miny, maxx, maxy = bounds
    
    if is_zoom:
        m = folium.Map(location=[(miny+maxy)/2, (minx+maxx)/2], zoom_start=6, tiles="OpenStreetMap")
        
        try: state_geom = target_gdf.union_all()
        except AttributeError: state_geom = target_gdf.unary_union
            
        mask_geo = box(minx-5, miny-5, maxx+5, maxy+5)
        mask_poly = mask_geo.difference(state_geom)
        folium.GeoJson(mask_poly, style_function=lambda x: {"fillColor": "white", "color": "white", "weight": 0, "fillOpacity": 1}).add_to(m)
        folium.GeoJson(target_gdf.__geo_interface__, style_function=lambda x: {"fillColor": highlight_color, "color": "#333", "weight": 2, "fillOpacity": 0.4}, tooltip=folium.GeoJsonTooltip(fields=['UF_NORM'], aliases=['Estado:'])).add_to(m)
    else:
        m = folium.Map(location=[(miny+maxy)/2, (minx+maxx)/2], zoom_start=6, tiles=None)
        m.get_root().header.add_child(folium.Element('<style>.leaflet-container { background: #FFFFFF !important; }</style>'))
        folium.GeoJson(states_gdf.__geo_interface__, style_function=lambda x: {"fillColor": highlight_color if x['properties'].get('UF_NORM') in states_with_mixed else "white", "color": "#aaaaaa", "weight": 1, "fillOpacity": 0.9 if x['properties'].get('UF_NORM') in states_with_mixed else 1}).add_to(m)

    m.fit_bounds([[miny, minx], [maxy, maxx]])

    # --- DESENHO DOS CLUSTERS (POLYGON + CALLOUT) ---
    
    for cid, block in df_draw.groupby("cluster_id"):
        color = ccolors.get(int(cid), _color_from_id(int(cid)))
        is_m = (cid in mixed_ids_local)
        coords = list(zip(block["lat"], block["lon"]))
        
        # CASO 1: LINHA (2 pontos)
        if len(coords) == 2:
            p1, p2 = coords[0], coords[1]
            folium.PolyLine([p1, p2], color=color, weight=line_weight, opacity=0.9, dash_array='6,4').add_to(m)
            
            if is_zoom:
                dist_km = _haversine(p1[0], p1[1], p2[0], p2[1])
                # Callout Perpendicular
                pt_anchor, pt_label = _get_perpendicular_callout(p1, p2, offset_deg=callout_offset)
                
                # Leader Line (Cinza pontilhada)
                folium.PolyLine([pt_anchor, pt_label], color="#666", weight=1, dash_array='3,3', opacity=0.8).add_to(m)
                
                label_html = f"""
                <div style="font-size:{font_size_dist}; font-weight:bold; color:#000; background:#fff; 
                padding:1px 3px; border:1px solid #777; border-radius:3px; 
                width: max-content; white-space: nowrap; box-shadow:1px 1px 3px rgba(0,0,0,0.2);">
                    {dist_km:.1f} km
                </div>"""
                folium.Marker(location=pt_label, icon=DivIcon(html=label_html, icon_size=(80,20), icon_anchor=(40, 10))).add_to(m)

        # CASO 2: POLÍGONO (> 2 pontos)
        elif len(coords) > 2:
            cent_lat = sum(c[0] for c in coords) / len(coords)
            cent_lon = sum(c[1] for c in coords) / len(coords)
            centroid = (cent_lat, cent_lon)
            
            sorted_coords = _sort_points_angularly(coords)
            loop_coords = sorted_coords + [sorted_coords[0]]
            
            folium.PolyLine(loop_coords, color=color, weight=line_weight, opacity=0.9, dash_array='6,4').add_to(m)
            
            if is_zoom:
                for i in range(len(sorted_coords)):
                    p1 = sorted_coords[i]
                    p2 = sorted_coords[(i + 1) % len(sorted_coords)]
                    
                    dist_km = _haversine(p1[0], p1[1], p2[0], p2[1])
                    
                    # Callout Radial (Outward)
                    pt_anchor, pt_label = _get_outward_callout(p1, p2, centroid, offset_deg=callout_offset)
                    
                    # Leader Line
                    folium.PolyLine([pt_anchor, pt_label], color="#666", weight=1, dash_array='3,3', opacity=0.8).add_to(m)
                    
                    label_html = f"""
                    <div style="font-size:{font_size_dist}; font-weight:bold; color:#000; background:#fff; 
                    padding:1px 3px; border:1px solid #777; border-radius:3px; 
                    width: max-content; white-space: nowrap; box-shadow:1px 1px 3px rgba(0,0,0,0.2);">
                        {dist_km:.1f} km
                    </div>"""
                    folium.Marker(location=pt_label, icon=DivIcon(html=label_html, icon_size=(80,20), icon_anchor=(40, 10))).add_to(m)

        # Marcadores
        for _, r in block.iterrows():
            rad = radius_gdsun if r["grupo_norm"] == "gdsun" else radius_maxima
            str_c = "black" if is_m else "#666"
            wei = marker_lw_mixed if is_m else 1
            op = 1.0 if is_m else 0.7
            popup_html = f"""<div style="font-family:Arial; font-size:12px;"><b>{r['usina_id']}</b><br>{r['pot_kWp']:.0f} kWp</div>"""
            
            if r["grupo_norm"] == "gdsun":
                folium.CircleMarker([r["lat"], r["lon"]], radius=rad, color=str_c, weight=wei, fill=True, fill_color=color, fill_opacity=op, popup=popup_html).add_to(m)
            else:
                folium.features.RegularPolygonMarker([r["lat"], r["lon"]], number_of_sides=3, radius=rad, rotation=0, color=str_c, weight=wei, fill_color=color, fill_opacity=op, popup=popup_html).add_to(m)

    # ----------------- UI SLIDE-IN ----------------- #
    
    unique_id = uuid.uuid4().hex[:6]
    block_display_name = f"Sinergia {'-'.join(scope_ufs)}" if scope_ufs else "Sinergia"

    # 1. Tabela
    if is_zoom:
        rows_html = []
        df_tab = df_draw[df_draw["cluster_id"].isin(mixed_ids_local)].copy()
        if not df_tab.empty:
            clust_sum = df_tab.groupby("cluster_id")["pot_kWp"].sum()
            for cid in sorted(clust_sum.index):
                block = df_tab[df_tab["cluster_id"] == cid].sort_values("grupo_norm")
                c_hex = ccolors.get(int(cid), _color_from_id(int(cid)))
                txt_c = _get_text_color(c_hex)
                tot = clust_sum[cid]
                rows_html.append(f"<tr style='background:{c_hex}; color:{txt_c}; font-weight:bold;'><td colspan='4'>Cluster {cid} ({tot:.0f} kWp)</td></tr>")
                for r in block.to_dict('records'):
                    icon = _get_svg_icon("circle" if r["grupo_norm"] == "gdsun" else "triangle", color="#555")
                    rows_html.append(f"<tr><td>{icon}</td><td>{r['usina_id']}</td><td style='text-align:right'>{r['pot_kWp']:.0f}</td><td>{r['grupo']}</td></tr>")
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
                <div class="drawer-tab-r"><div style="writing-mode: vertical-rl; transform: rotate(180deg); font-weight:bold; font-size:12px;">{block_display_name}</div></div>
                <div class="drawer-content-r"><div style="background:#343a40; color:white; padding:10px;">{block_display_name}</div><table><tbody>{full_tbl}</tbody></table></div>
            </div>
            {{% endmacro %}}
            """
            macro_tbl = MacroElement()
            macro_tbl._template = Template(html_tbl)
            m.get_root().add_child(macro_tbl)

    # 2. Legenda
    dist_legend_item = "<div>📍 Distâncias (Callout)</div>" if is_zoom else ""
    leg_html = f"""
    {{% macro html(this, kwargs) %}}
    <style>
        .drawer-left {{ position: fixed; bottom: 80px; left: -220px; width: 220px; height: auto; transition: left 0.3s; z-index: 9999; font-family: 'Segoe UI', Arial; }}
        .drawer-left:hover {{ left: 0; }}
        .drawer-tab-l {{ position: absolute; right: -30px; top: 0; width: 30px; height: 80px; background: #f8f9fa; color: #333; border: 1px solid #ccc; border-left: none; border-radius: 0 5px 5px 0; display: flex; align-items: center; justify-content: center; cursor: pointer; box-shadow: 2px 2px 5px rgba(0,0,0,0.1); }}
        .drawer-content-l {{ background: white; border: 1px solid #ccc; padding: 15px; box-shadow: 4px 4px 12px rgba(0,0,0,0.15); border-radius: 0 4px 4px 0; }}
    </style>
    <div class="drawer-left">
        <div class="drawer-tab-l"><div style="writing-mode: vertical-rl; font-weight:bold; font-size:12px;">LEGENDA</div></div>
        <div class="drawer-content-l">
            <div style="font-weight:bold; margin-bottom:10px; border-bottom:1px solid #eee;">Legenda</div>
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:8px; font-size:12px;">{_get_svg_icon('circle', color='#333', size=16)} <span><b>GDSun</b> ({total_gdsun})</span></div>
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:12px; font-size:12px;">{_get_svg_icon('triangle', color='#333', size=16)} <span><b>{other_label}</b> ({total_other})</span></div>
            <div style="background:#f8f9fa; padding:8px; border-radius:4px; font-size:11px; color:#666;"><div>⚡ <b>{count_mixed}</b> Clusters Mistos</div>{dist_legend_item}</div>
        </div>
    </div>
    {{% endmacro %}}
    """
    macro_leg = MacroElement()
    macro_leg._template = Template(leg_html)
    m.get_root().add_child(macro_leg)
    
    html_path = out_dir / f"{out_prefix}.html"
    m.save(html_path)
    print(f"  [HTML] Salvo: {html_path}")

# ----------------- Main ----------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("assignment_csv")
    parser.add_argument("--states-geojson", required=True)
    parser.add_argument("--cluster-colors-csv")
    parser.add_argument("--other-group-label", default="Outros")
    parser.add_argument("--out-dir", default="out")
    args = parser.parse_args()
    
    base_path = Path(args.assignment_csv).parent
    out_path = base_path / args.out_dir
    if not out_path.exists(): out_path.mkdir(parents=True)
    
    print("Carregando dados...")
    df, gdf, ccolors = load_data(args.assignment_csv, args.states_geojson, args.cluster_colors_csv)
    print("Identificando blocos...")
    blocks, mixed_ids_global = identify_synergy_blocks(df, gdf)
    print(f"Blocos: {blocks}")
    
    print("\n>>> Gerando Brasil Overview (POLYGON+CALLOUT)...")
    build_map_files(df, gdf, ccolors, out_prefix="Brasil_Overview_Sinergias", out_dir=out_path, mixed_ids_global=mixed_ids_global, other_label=args.other_group_label)
    
    for block in blocks:
        block_name = "_".join(block)
        print(f"\n>>> Gerando Zoom: {block_name} (POLYGON+CALLOUT)...")
        build_map_files(df, gdf, ccolors, out_prefix=f"Zoom_{block_name}", out_dir=out_path, scope_ufs=block, mixed_ids_global=mixed_ids_global, other_label=args.other_group_label)
        
    print("\nConcluído!")

if __name__ == "__main__":
    main()