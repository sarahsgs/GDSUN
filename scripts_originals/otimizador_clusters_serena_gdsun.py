#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clusterizador de Usinas Solares (V3 - Cores Contextuais)
-----------------------------------------------------
Mudança V3:
 - Clusters Mistos: Cores Vibrantes (Saturação ~0.75).
 - Clusters Puros (Só GDSun ou Só Outros): Cores Pastéis (Saturação ~0.35).
"""

from __future__ import annotations
import argparse
import math
import os
import colorsys
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from itertools import combinations
import pandas as pd
import networkx as nx
from sklearn.neighbors import BallTree

# Folium é opcional (mapa)
try:
    import folium  # type: ignore
    from branca.element import MacroElement, Template
    _HAS_FOLIUM = True
except Exception:
    _HAS_FOLIUM = False

try:
    from folium.plugins import MeasureControl
    _HAS_MEASURE = True
except Exception:
    _HAS_MEASURE = False

R_EARTH_KM = 6371.0

# ----------------------------- Gerador de Cores Inteligente (V3) ----------------------------- #

def assign_colors_to_clusters(assignment_df: pd.DataFrame) -> Dict[int, str]:
    """
    Gera cores baseadas no TIPO do cluster:
    - Misto (GDSun + Outros): Cor Vibrante (Alta Saturação).
    - Puro (Só um grupo): Cor Pastel (Baixa Saturação).
    """
    if assignment_df.empty:
        return {}
    
    # Prepara dados
    df = assignment_df.copy()
    df["grupo_norm"] = df["grupo"].astype(str).str.strip().str.lower()
    
    color_map = {}
    
    # Obtém lista de clusters únicos
    unique_ids = sorted(df["cluster_id"].unique())
    
    # Golden Ratio para distribuir o Hue (Matiz) uniformemente
    golden_ratio_conjugate = 0.618033988749895
    h = random.random() 

    for cid in unique_ids:
        # Analisa composição do cluster
        block = df[df["cluster_id"] == cid]
        unique_groups = block["grupo_norm"].unique()
        
        # Lógica de Saturação (S) e Valor (V)
        if len(unique_groups) > 1:
            # MISTO -> Vibrante
            # Saturação 0.75 (Forte, mas não estourada)
            # Valor 0.90 (Brilhante)
            s = 0.75
            v = 0.90
        else:
            # PURO -> Pastel
            # Saturação 0.35 (Lavada/Suave)
            # Valor 0.95 (Bem claro)
            s = 0.35
            v = 0.95

        # Avança o Hue para garantir cor diferente da anterior
        h += golden_ratio_conjugate
        h %= 1.0
        
        # Converte HSV para Hex
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        hex_color = "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))
        
        color_map[cid] = hex_color
    
    return color_map

# ----------------------------- Utilidades Geográficas ----------------------------- #

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, lam1, phi2, lam2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = (math.sin(dphi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R_EARTH_KM * c

# ----------------------------- Pré-processamento ----------------------------- #

def load_table(path: str, sheet: Optional[str] = None, header_row: int = 0) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()

    def _read(header):
        if ext in (".csv", ".txt"):
            return pd.read_csv(path, header=header)
        elif ext in (".xlsx", ".xls"):
            return pd.read_excel(path, sheet_name=sheet if sheet else 0, header=header)
        else:
            raise ValueError(f"Formato não suportado: {ext}")

    try:
        df = _read(header_row)
    except Exception:
        df = None

    wanted = {"usina_id", "lat", "lon", "pot_kWp", "grupo"}
    if df is None or not wanted.intersection(set(map(str, df.columns))):
        best = None
        best_score = -1
        for h in range(0, 6):
            try:
                cand = _read(h).copy()
                cols_norm = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in cand.columns]
                score = sum(x in cols_norm for x in ["usina_id", "lat", "lon", "pot_kwp", "grupo"])
                if score > best_score:
                    best = cand
                    best_score = score
                    if score >= 4:
                        break
            except Exception:
                pass
        if best is not None:
            df = best
        else:
            df = _read(header_row)

    return df


def normalize_and_map_columns(df: pd.DataFrame) -> pd.DataFrame:
    def norm(s: str) -> str:
        s2 = str(s).strip().lower()
        s2 = s2.replace(" ", "_").replace("-", "_")
        return s2

    df = df.copy()
    df.columns = [norm(c) for c in df.columns]

    synonyms = {
        "usina": "usina_id", "usina_id": "usina_id", "id": "usina_id", "nome": "usina_id", "name": "usina_id",
        "lat": "lat", "latitude": "lat",
        "lon": "lon", "longitude": "lon",
        "pot_kwp": "pot_kWp", "potencia_kwp": "pot_kWp", "potência_kwp": "pot_kWp", "kwp": "pot_kWp",
        "grupo": "grupo", "owner": "grupo", "empresa": "grupo",
    }

    df.columns = [synonyms.get(c, c) for c in df.columns]

    if "grupo" not in df.columns:
        df["grupo"] = "NA"

    return df


def validate_columns(df: pd.DataFrame) -> None:
    required = {"usina_id", "lat", "lon", "pot_kWp"}
    missing = required - set(map(str, df.columns))
    if missing:
        raise ValueError(f"Faltam colunas obrigatórias: {sorted(missing)}")


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    for col in ["lat", "lon", "pot_kWp"]:
        if col in df2.columns and df2[col].dtype == object:
            df2[col] = (
                df2[col]
                .astype(str)
                .str.replace(",", ".", regex=False)
            )
            df2[col] = pd.to_numeric(df2[col], errors="coerce")

    keep_cols = [c for c in ["lat", "lon", "pot_kWp"] if c in df2.columns]
    if keep_cols:
        df2 = df2.dropna(subset=keep_cols).reset_index(drop=True)

    if "usina_id" in df2.columns:
        df2["usina_id"] = df2["usina_id"].astype(str)
    if "grupo" in df2.columns:
        df2["grupo"] = df2["grupo"].astype(str)
    else:
        df2["grupo"] = "NA"

    return df2


def aggregate_colocated(df: pd.DataFrame, tol_km: float) -> pd.DataFrame:
    if tol_km <= 0:
        return df.copy()

    coords_rad = np.radians(df[["lat", "lon"]].to_numpy())
    radius_rad = tol_km / R_EARTH_KM
    tree = BallTree(coords_rad, metric="haversine")
    neigh = tree.query_radius(coords_rad, r=radius_rad)

    G = nx.Graph()
    G.add_nodes_from(range(len(df)))
    for i, js in enumerate(neigh):
        for j in js:
            if i < j:
                G.add_edge(i, j)

    rows = []
    for comp in nx.connected_components(G):
        idxs = list(comp)
        block = df.iloc[idxs]
        rows.append(
            {
                "usina_id": "+".join(block["usina_id"].astype(str).tolist()),
                "lat": block["lat"].mean(),
                "lon": block["lon"].mean(),
                "pot_kWp": block["pot_kWp"].sum(),
                "grupo": block["grupo"].mode(dropna=False).iloc[0] if len(block) else "NA",
            }
        )
    return pd.DataFrame(rows)

# ----------------------------- Grafo de Proximidade ----------------------------- #

def build_radius_graph(df: pd.DataFrame, radius_km: float, border_tolerance_km: float = 0.05) -> nx.Graph:
    coords_rad = np.radians(df[["lat", "lon"]].to_numpy())
    tree = BallTree(coords_rad, metric="haversine")
    r_km = float(radius_km + abs(border_tolerance_km))
    r_rad = r_km / R_EARTH_KM

    neigh = tree.query_radius(coords_rad, r=r_rad, return_distance=True, sort_results=True)
    G = nx.Graph()
    G.add_nodes_from(range(len(df)))
    for i, (js, dists_rad) in enumerate(zip(*neigh)):
        for j, d_rad in zip(js, dists_rad):
            if i < j:
                G.add_edge(i, j, weight=float(d_rad * R_EARTH_KM))
    return G

# ----------------------------- Particionamento por Capacidade ----------------------------- #

def cut_mst_by_capacity(
    G_comp: nx.Graph,
    pot_series: pd.Series,
    cap_kwp: float,
    max_nodes: int,
    seed: Optional[int] = None,
) -> List[List[int]]:
    if seed is not None:
        np.random.seed(seed)

    mst = nx.minimum_spanning_tree(G_comp, weight="weight")
    if mst.number_of_nodes() == 0:
        return []

    root = max(mst.nodes, key=lambda n: (mst.degree[n], -n))

    parent: Dict[int, Optional[int]] = {root: None}
    children: Dict[int, List[int]] = {u: [] for u in mst.nodes}
    for u, v in nx.dfs_edges(mst, source=root):
        parent[v] = u
        children[u].append(v)

    post_order = list(nx.dfs_postorder_nodes(mst, source=root))
    subtree_kwp: Dict[int, float] = {u: float(pot_series.iloc[u]) for u in mst.nodes}
    subtree_sz: Dict[int, int] = {u: 1 for u in mst.nodes}
    cuts: List[Tuple[int, int]] = []

    for u in post_order:
        for v in children[u]:
            subtree_kwp[u] += subtree_kwp[v]
            subtree_sz[u] += subtree_sz[v]

    for u in post_order:
        kids = children[u]

        def edge_w(u_, v_):
            try:
                return float(G_comp[u_][v_]["weight"])
            except Exception:
                return float("inf")

        order = sorted(
            kids,
            key=lambda x: (edge_w(u, x), -subtree_kwp[x], -subtree_sz[x]),
        )

        keep_kwp = float(pot_series.iloc[u])
        keep_sz = 1
        keep_children: List[int] = []
        for v in order:
            cand_kwp = keep_kwp + subtree_kwp[v]
            cand_sz = keep_sz + subtree_sz[v]
            if cand_kwp <= cap_kwp and cand_sz <= max_nodes:
                keep_kwp = cand_kwp
                keep_sz = cand_sz
                keep_children.append(v)

        for v in kids:
            if v not in keep_children:
                cuts.append(tuple(sorted((u, v))))

    mst_cut = mst.copy()
    mst_cut.remove_edges_from(cuts)

    parts = [list(cc) for cc in nx.connected_components(mst_cut)]
    final_parts: List[List[int]] = []
    for p in parts:
        s_kwp = float(pot_series.iloc[p].sum())
        s_sz = int(len(p))
        if (s_kwp <= cap_kwp and s_sz <= max_nodes) or s_sz == 1:
            final_parts.append(p)
        else:
            subG = mst_cut.subgraph(p).copy()
            final_parts.extend(cut_mst_by_capacity(subG, pot_series, cap_kwp, max_nodes, seed=seed))

    return final_parts

# ----------------------------- Pós-merge (greedy) ----------------------------- #

def merge_clusters_greedily(
    assignment_df: pd.DataFrame,
    G: nx.Graph,
    cap_kwp: float,
    max_nodes: int,
    max_passes: int = 1000,
) -> pd.DataFrame:
    df = assignment_df.copy().reset_index(drop=True)

    if "node_idx" not in df.columns:
        raise RuntimeError("merge_clusters_greedily requer coluna 'node_idx' no assignment_df")

    def recompute_stats(df_):
        groups = df_.groupby("cluster_id", sort=False).groups
        clus2rows = {int(cid): set(idxs) for cid, idxs in groups.items()}
        clus_pot = {cid: float(df_.loc[list(rows), "pot_kWp"].sum()) for cid, rows in clus2rows.items()}
        clus_sz = {cid: int(len(rows)) for cid, rows in clus2rows.items()}
        node2clus = {int(df_.loc[i, "node_idx"]): int(df_.loc[i, "cluster_id"]) for i in range(len(df_))}
        return clus2rows, clus_pot, clus_sz, node2clus

    clus2rows, clus_pot, clus_sz, node2clus = recompute_stats(df)

    passes = 0
    merged_any = True
    while merged_any and passes < max_passes:
        merged_any = False
        passes += 1

        candidate_edges = []
        for u, v, data in G.edges(data=True):
            cu = node2clus.get(int(u))
            cv = node2clus.get(int(v))
            if cu is None or cv is None or cu == cv:
                continue
            pot_sum = clus_pot.get(cu, 0.0) + clus_pot.get(cv, 0.0)
            sz_sum = clus_sz.get(cu, 0) + clus_sz.get(cv, 0)
            if pot_sum <= cap_kwp and sz_sum <= max_nodes:
                w = float(data.get("weight", 1.0))
                candidate_edges.append((w, -pot_sum, cu, cv))

        if not candidate_edges:
            break

        candidate_edges.sort()
        for _, __, ca, cb in candidate_edges:
            if ca not in clus2rows or cb not in clus2rows or ca == cb:
                continue
            pot_sum = clus_pot[ca] + clus_pot[cb]
            sz_sum = clus_sz[ca] + clus_sz[cb]
            if pot_sum <= cap_kwp and sz_sum <= max_nodes:
                rows_cb = clus2rows[cb]
                df.loc[list(rows_cb), "cluster_id"] = ca

                clus2rows[ca] = clus2rows[ca] | rows_cb
                clus2rows.pop(cb, None)
                clus_pot[ca] = pot_sum
                clus_pot.pop(cb, None)
                clus_sz[ca] = sz_sum
                clus_sz.pop(cb, None)

                for r in rows_cb:
                    node2clus[int(df.loc[r, "node_idx"])] = ca

                merged_any = True
                break

    new_ids = {old: i for i, old in enumerate(sorted(df["cluster_id"].unique()), start=1)}
    df["cluster_id"] = df["cluster_id"].map(new_ids)
    return df

# ----------------------------- Saída em formato largo ----------------------------- #

def build_wide_cluster_table(assignment_df: pd.DataFrame, id_col: str = "usina_id", group_col: str = "grupo") -> pd.DataFrame:
    if assignment_df.empty:
        return pd.DataFrame(columns=["cluster_id", "n_usinas"])

    gby = assignment_df.groupby("cluster_id", sort=True)
    max_n = int(gby.size().max())
    rows = []
    for cid, g in gby:
        g = g[[id_col, group_col]].copy()
        g = g.sort_values([group_col, id_col], kind="mergesort").reset_index(drop=True)
        row: Dict[str, str] = {"cluster_id": cid, "n_usinas": len(g)}
        for i, (uid, grp) in enumerate(zip(g[id_col], g[group_col]), start=1):
            row[f"id_usina_{i}"] = str(uid)
            row[f"grupo_usina_{i}"] = str(grp)
        rows.append(row)

    wide = pd.DataFrame(rows)
    ordered_cols = ["cluster_id", "n_usinas"]
    for i in range(1, max_n + 1):
        if f"id_usina_{i}" not in wide.columns:
            wide[f"id_usina_{i}"] = ""
        if f"grupo_usina_{i}" not in wide.columns:
            wide[f"grupo_usina_{i}"] = ""
        ordered_cols += [f"id_usina_{i}", f"grupo_usina_{i}"]
    wide = wide[ordered_cols].sort_values(["n_usinas", "cluster_id"], ascending=[False, True])
    return wide

# ----------------------------- Pairwise distances ----------------------------- #

def compute_pairwise_distances(assignment_df: pd.DataFrame) -> pd.DataFrame:
    if assignment_df.empty:
        return pd.DataFrame(columns=["cluster_id", "usina_a", "usina_b", "dist_km"])

    rows = []
    tmp = assignment_df[["cluster_id", "usina_id", "lat", "lon"]].copy()
    tmp["lat"] = pd.to_numeric(tmp["lat"], errors="coerce")
    tmp["lon"] = pd.to_numeric(tmp["lon"], errors="coerce")
    tmp = tmp.dropna(subset=["lat", "lon"])

    for cid, block in tmp.groupby("cluster_id"):
        if len(block) < 2:
            continue
        points = list(block[["usina_id", "lat", "lon"]].itertuples(index=False, name=None))
        for (id1, lat1, lon1), (id2, lat2, lon2) in combinations(points, 2):
            d = haversine_km(float(lat1), float(lon1), float(lat2), float(lon2))
            rows.append({
                "cluster_id": cid,
                "usina_a": str(id1),
                "usina_b": str(id2),
                "dist_km": round(float(d), 3),
            })

    df_pairs = pd.DataFrame(rows)
    if not df_pairs.empty:
        df_pairs = df_pairs.sort_values(["cluster_id", "dist_km", "usina_a", "usina_b"]).reset_index(drop=True)
    return df_pairs

# ----------------------------- Pipeline Principal ----------------------------- #

def compute_clusters(
    df_in: pd.DataFrame,
    radius_km: float = 100.0,
    cap_kwp: float = 12_000.0,
    border_tolerance_km: float = 0.05,
    aggregate_colocated_km: float = 0.0,
    seed: Optional[int] = None,
    max_nodes: int = 3,
) -> Tuple[pd.DataFrame, pd.DataFrame, nx.Graph, pd.DataFrame]:
    df = df_in.copy().reset_index(drop=True)

    if aggregate_colocated_km > 0:
        df = aggregate_colocated(df, aggregate_colocated_km).reset_index(drop=True)

    df["node_idx"] = df.index
    df["excedente"] = df["pot_kWp"] > cap_kwp
    df["orig_idx"] = df.index

    G = build_radius_graph(df, radius_km=radius_km, border_tolerance_km=border_tolerance_km)
    components = [list(c) for c in nx.connected_components(G)]

    all_clusters: List[List[int]] = []
    pot_series = df["pot_kWp"]

    for comp in components:
        comp_pot = float(pot_series.iloc[comp].sum())
        comp_sz = int(len(comp))
        if comp_pot <= cap_kwp and comp_sz <= max_nodes:
            all_clusters.append(comp)
        else:
            H = G.subgraph(comp).copy()
            parts = cut_mst_by_capacity(H, pot_series, cap_kwp, max_nodes, seed=seed)
            all_clusters.extend(parts)

    final_clusters: List[List[int]] = []
    for cl in all_clusters:
        ex = [i for i in cl if bool(df.loc[i, "excedente"]) is True]
        non_ex = [i for i in cl if i not in ex]
        for i in ex:
            final_clusters.append([i])
        if non_ex:
            final_clusters.append(non_ex)

    rows_assign: List[Dict] = []
    for cid, idxs in enumerate(final_clusters, start=1):
        for i in idxs:
            row = df.iloc[i].to_dict()
            row["cluster_id"] = cid
            rows_assign.append(row)
    assignment_df = pd.DataFrame(rows_assign)

    sanitized_clusters: List[List[int]] = []
    for cid, block in assignment_df.groupby("cluster_id"):
        idxs = list(block["orig_idx"])
        pot = float(block["pot_kWp"].sum())
        sz = int(len(block))
        if (pot <= cap_kwp and sz <= max_nodes) or sz == 1:
            sanitized_clusters.append(idxs)
        else:
            subG = G.subgraph(idxs).copy()
            parts = cut_mst_by_capacity(subG, df["pot_kWp"], cap_kwp, max_nodes, seed=seed)
            sanitized_clusters.extend(parts)

    if len(sanitized_clusters) != assignment_df["cluster_id"].nunique():
        rows_assign2: List[Dict] = []
        for ncid, idxs in enumerate(sanitized_clusters, start=1):
            for i in idxs:
                row = df.iloc[i].to_dict()
                row["cluster_id"] = ncid
                rows_assign2.append(row)
        assignment_df = pd.DataFrame(rows_assign2)

    assignment_df = merge_clusters_greedily(assignment_df, G, cap_kwp, max_nodes)

    for aux in ["orig_idx", "node_idx"]:
        if aux in assignment_df.columns:
            assignment_df = assignment_df.drop(columns=[aux])
        if aux in df.columns:
            df = df.drop(columns=[aux])

    def centroid(vals: Iterable[float]) -> float:
        arr = np.array(list(vals), dtype=float)
        return float(arr.mean()) if len(arr) else float("nan")

    summary_rows = []
    for cid, block in assignment_df.groupby("cluster_id"):
        kwp_total = float(block["pot_kWp"].sum())
        n = int(len(block))
        mix_gdsun = float(100.0 * (block["grupo"].eq("GDSun").sum() / n)) if n else float("nan")
        lat_c = centroid(block["lat"])
        lon_c = centroid(block["lon"])
        summary_rows.append({
            "cluster_id": cid,
            "n_usinas": n,
            "pot_total_kWp": kwp_total,
            "lat_centroid": lat_c,
            "lon_centroid": lon_c,
            "mix_GDSun_pct": mix_gdsun,
        })
    summary_df = pd.DataFrame(summary_rows).sort_values(["pot_total_kWp"], ascending=False)
    wide_df = build_wide_cluster_table(assignment_df)

    return assignment_df, summary_df, G, wide_df

# ----------------------------- Mapa (Folium) ----------------------------- #

def save_map(
    assignment_df: pd.DataFrame,
    out_path_html: str,
    color_map: Dict[int, str],
    tiles: str = "OpenStreetMap",
    other_group: str = "Serena",
) -> None:
    if not _HAS_FOLIUM:
        raise RuntimeError("Folium não está instalado.")

    if assignment_df.empty:
        folium.Map(location=[-14.2, -51.9], zoom_start=4, tiles=tiles).save(out_path_html)
        return

    lat0 = float(assignment_df["lat"].mean())
    lon0 = float(assignment_df["lon"].mean())
    m = folium.Map(location=[lat0, lon0], zoom_start=5, tiles=tiles)

    if "_HAS_MEASURE" in globals() and _HAS_MEASURE:
        m.add_child(MeasureControl(position="topright", primary_length_unit="kilometers", secondary_length_unit="meters"))

    other_group_label = other_group

    for cid, block in assignment_df.groupby("cluster_id"):
        # Usa a cor pré-calculada
        color = color_map.get(int(cid), "#333333")
        cluster_size = len(block)
        cluster_kwp = float(block["pot_kWp"].sum())

        for _, r in block.iterrows():
            popup = folium.Popup(html=(
                f"<b>Cluster:</b> {cid} | <b>Usinas:</b> {cluster_size} | <b>kWp total:</b> {cluster_kwp:.0f}<br>"
                f"<b>Usina:</b> {r['usina_id']} | <b>Grupo:</b> {r.get('grupo', 'NA')} | <b>kWp:</b> {r['pot_kWp']:.0f}"
            ), max_width=320)
            loc = (float(r["lat"]), float(r["lon"]))
            grupo_raw = str(r.get("grupo", "NA")).strip()

            if grupo_raw.lower() == "gdsun":
                folium.CircleMarker(
                    location=loc, radius=7, color=color, fill=True, fill_opacity=0.9, popup=popup
                ).add_to(m)
            else:
                folium.features.RegularPolygonMarker(
                    location=loc, number_of_sides=3, rotation=0, radius=9, color=color, fill_color=color, fill_opacity=0.9, popup=popup
                ).add_to(m)

    total_clusters = int(assignment_df["cluster_id"].nunique())
    n_total_usinas = len(assignment_df)
    grp_norm = assignment_df["grupo"].astype(str).str.strip().str.lower()
    total_gdsun = int((grp_norm == "gdsun").sum())
    total_other = int(n_total_usinas - total_gdsun)

    comp_por_cluster = assignment_df.assign(grp_norm=grp_norm).groupby("cluster_id")["grp_norm"].apply(lambda s: set(s.unique()))
    clusters_so_gdsun = sum(1 for gset in comp_por_cluster if gset == {"gdsun"})
    clusters_so_other = sum(1 for gset in comp_por_cluster if "gdsun" not in gset)
    clusters_gdsun_other = sum(1 for gset in comp_por_cluster if ("gdsun" in gset and len(gset) >= 2))

    html_legend = f"""
    {{% macro html(this, kwargs) %}}
    <div id="cluster-legend" style="position:fixed;bottom:20px;left:20px;z-index:9999;background:#fff;padding:10px 12px;border:1px solid #aaa;border-radius:6px;font:12px Arial,sans-serif;min-width:260px;">
      <div style="font-weight:bold;margin-bottom:6px;">Legenda</div>
      <div style="display:flex;align-items:center;gap:6px;">
        <svg width="14" height="14"><circle cx="7" cy="7" r="5" stroke="black" stroke-width="1" fill="none" /></svg>
        <span>GDSun (círculo) — <b>{total_gdsun}</b> usinas</span>
      </div>
      <div style="display:flex;align-items:center;gap:6px;margin-top:4px;">
        <svg width="14" height="14"><polygon points="7,1 13,13 1,13" stroke="black" stroke-width="1" fill="none" /></svg>
        <span>{other_group_label} (triângulo) — <b>{total_other}</b> usinas</span>
      </div>
      <hr style="margin:8px 0;border:none;border-top:1px solid #ddd;" />
      <div style="margin-top:2px;color:#333;"><b>Total de clusters:</b> {total_clusters}</div>
      <div style="margin-top:4px;color:#333;">
        <div>— Só GDSun: <b>{clusters_so_gdsun}</b></div>
        <div>— Só {other_group_label}: <b>{clusters_so_other}</b></div>
        <div>— GDSun + {other_group_label}: <b>{clusters_gdsun_other}</b></div>
      </div>
    </div>
    {{% endmacro %}}
    """
    
    macro = MacroElement()
    macro._template = Template(html_legend)
    m.get_root().add_child(macro)
    
    m.save(out_path_html)

# ----------------------------- CLI ----------------------------- #

def main():
    ap = argparse.ArgumentParser(
        description="Clusterização de usinas por conectividade (<= raio km) e capacidade (<= cap kWp)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("input", help="Arquivo de entrada (CSV/XLSX)")
    ap.add_argument("--radius-km", type=float, default=100.0)
    ap.add_argument("--cap-kwp", type=float, default=12_000.0)
    ap.add_argument("--border-tolerance-km", type=float, default=0.05)
    ap.add_argument("--aggregate-colocated-km", type=float, default=0.0)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--header-row", default=0, type=int)
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--xlsx-out", default="clusters_report.xlsx")
    ap.add_argument("--max-nodes", type=int, default=3)
    ap.add_argument("--Tempo_energia", dest="other_group", default="Serena")

    args = ap.parse_args()

    in_path = args.input
    out_dir = args.output_dir or os.path.dirname(os.path.abspath(in_path)) or os.getcwd()
    os.makedirs(out_dir, exist_ok=True)

    df_raw = load_table(in_path, sheet=args.sheet, header_row=int(args.header_row))
    df_raw = normalize_and_map_columns(df_raw)
    validate_columns(df_raw)
    df = clean_df(df_raw)

    assignment_df, summary_df, G, wide_df = compute_clusters(
        df,
        radius_km=float(args.radius_km),
        cap_kwp=float(args.cap_kwp),
        border_tolerance_km=float(args.border_tolerance_km),
        aggregate_colocated_km=float(args.aggregate_colocated_km),
        seed=args.seed,
        max_nodes=int(args.max_nodes),
    )

    # Geração de Cores (NOVO FLUXO V3)
    color_map = assign_colors_to_clusters(assignment_df)
    
    cluster_colors_rows = [{"cluster_id": k, "color_hex": v} for k, v in color_map.items()]
    cluster_colors_df = pd.DataFrame(cluster_colors_rows)

    pairwise_df = compute_pairwise_distances(assignment_df)

    # Save
    assign_path = os.path.join(out_dir, "clusters_assignment.csv")
    summary_path = os.path.join(out_dir, "clusters_summary.csv")
    colors_path = os.path.join(out_dir, "clusters_colors.csv")

    assignment_df.to_csv(assign_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    cluster_colors_df.to_csv(colors_path, index=False)

    map_path = None
    if not args.no_map:
        map_path = os.path.join(out_dir, "clusters_map.html")
        try:
            save_map(assignment_df, map_path, color_map=color_map, other_group=args.other_group)
        except Exception as e:
            print(f"[AVISO] Falha ao gerar mapa: {e}")

    xlsx_path = os.path.join(out_dir, args.xlsx_out)
    try:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            assignment_df.to_excel(writer, index=False, sheet_name="assignment")
            summary_df.to_excel(writer, index=False, sheet_name="summary")
            wide_df.to_excel(writer, index=False, sheet_name="clusters_wide")
            pairwise_df.to_excel(writer, index=False, sheet_name="pairwise_distances")
    except Exception as e:
        print(f"[AVISO] Erro Excel: {e}")

    print("=== Clusterização concluída ===")
    print(f"Clusters: {assignment_df['cluster_id'].nunique()}")
    print(f"Cores geradas (Mistos=Vibrantes, Puros=Pastéis): {len(color_map)}")

if __name__ == "__main__":
    main()