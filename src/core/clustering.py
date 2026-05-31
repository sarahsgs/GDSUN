from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import colorsys
import math
import random

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


R_EARTH_KM = 6371.0


# ======================================================================================
#  Public API
# ======================================================================================


@dataclass
class ClusterParams:
    """
    Parâmetros de configuração do algoritmo de clusterização.

    - radius_km: raio máximo (em km) entre usinas para estarem conectadas no grafo.
    - cap_kwp: capacidade máxima (kWp) por cluster.
    - max_nodes: número máximo de usinas por cluster.
    - aggregate_colocated: se True, agrega usinas colocalizadas antes da clusterização.
    - colocated_tol_km: tolerância de distância (km) para considerar usinas colocalizadas.
    - border_tolerance_km: folga no raio para minimizar efeitos de borda numérica.
    - seed: semente opcional para operações pseudo-aleatórias.
    """

    radius_km: float = 100.0
    cap_kwp: float = 12_000.0
    max_nodes: int = 3
    aggregate_colocated: bool = False
    colocated_tol_km: float = 0.0
    border_tolerance_km: float = 0.05
    seed: Optional[int] = None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normaliza nomes de colunas e tipos basicos esperados pelo clusterizador.

    - strip() e lowercase nos nomes de colunas; espacos/hifens -> underscore
    - Mapeia sinonimos para: usina_id, lat, lon, pot_kwp, grupo
    - Detecta a coluna de potencia e CONVERTE MWp -> kWp (x1000) quando aplicavel
      (ex.: colunas 'mwp', 'mw', 'pot_mw'). Colunas em kWp ('kwp', 'pot_kwp')
      sao mantidas como estao.
    - Converte lat, lon e pot_kwp para numerico (virgula decimal aceita)
    - Se nao houver coluna de id, gera usina_id automaticamente (UFV_1, UFV_2, ...)

    Observacoes do que foi feito ficam em df.attrs["normalization_notes"].
    """
    if df is None or df.empty:
        raise ValueError(
            "A tabela de usinas esta vazia. "
            "Verifique se o arquivo de entrada foi carregado corretamente."
        )

    notes: list[str] = []

    def _norm(s: str) -> str:
        s2 = str(s).strip().lower()
        s2 = s2.replace(" ", "_").replace("-", "_")
        return s2

    df_norm = df.copy()
    df_norm.columns = [_norm(c) for c in df_norm.columns]

    # --- 1) Deteccao da coluna de POTENCIA (com unidade) --------------------
    # Prioridade: kWp explicito > mwp/mw. So entra em conversao quem for MW.
    def _is_kw(name: str) -> bool:
        return "kw" in name
    def _is_mw(name: str) -> bool:
        return ("mw" in name) and ("kw" not in name)

    power_col = None
    power_is_mw = False
    # 1a) procura coluna em kW
    for c in df_norm.columns:
        if _is_kw(c) and ("p" in c or "pot" in c or c == "kwp" or "kw" == c[-2:]):
            power_col = c
            power_is_mw = False
            break
    # 1b) senao, procura coluna em MW
    if power_col is None:
        for c in df_norm.columns:
            if _is_mw(c):
                power_col = c
                power_is_mw = True
                break
    if power_col is not None and power_col != "pot_kwp":
        df_norm = df_norm.rename(columns={power_col: "pot_kwp"})
        if power_is_mw:
            notes.append(
                f"Coluna de potencia '{power_col}' interpretada como MWp e "
                f"convertida para kWp (x1000)."
            )
        else:
            notes.append(f"Coluna de potencia '{power_col}' interpretada como kWp.")

    # --- 2) Sinonimos para id / lat / lon / grupo ---------------------------
    synonyms = {
        "usina": "usina_id",
        "usina_id": "usina_id",
        "id": "usina_id",
        "id_usina": "usina_id",
        "ufv": "usina_id",
        "ufv_id": "usina_id",
        "nome": "usina_id",
        "nome_usina": "usina_id",
        "name": "usina_id",
        "lat": "lat",
        "latitude": "lat",
        "y": "lat",
        "lon": "lon",
        "long": "lon",
        "lng": "lon",
        "longitude": "lon",
        "x": "lon",
        "grupo": "grupo",
        "group": "grupo",
        "owner": "grupo",
        "empresa": "grupo",
        "proprietario": "grupo",
    }
    df_norm.columns = [synonyms.get(c, c) for c in df_norm.columns]

    # Remove colunas duplicadas apos o mapeamento (mantem a primeira)
    df_norm = df_norm.loc[:, ~df_norm.columns.duplicated()]

    if "grupo" not in df_norm.columns:
        df_norm["grupo"] = "NA"

    # --- 3) Coercao numerica (aceita virgula decimal) -----------------------
    for col in ["lat", "lon", "pot_kwp"]:
        if col in df_norm.columns and df_norm[col].dtype == object:
            df_norm[col] = (
                df_norm[col].astype(str).str.replace(",", ".", regex=False)
            )
            df_norm[col] = pd.to_numeric(df_norm[col], errors="coerce")

    keep_cols = [c for c in ["lat", "lon", "pot_kwp"] if c in df_norm.columns]
    if keep_cols:
        before = len(df_norm)
        df_norm = df_norm.dropna(subset=keep_cols).reset_index(drop=True)
        dropped = before - len(df_norm)
        if dropped > 0:
            notes.append(
                f"{dropped} linha(s) descartada(s) por lat/lon/potencia ausente ou invalida."
            )

    # --- 4) Conversao de unidade MWp -> kWp (apos coercao numerica) ---------
    if "pot_kwp" in df_norm.columns and power_is_mw:
        df_norm["pot_kwp"] = df_norm["pot_kwp"] * 1000.0

    # --- 5) Id automatico se necessario ------------------------------------
    if "usina_id" not in df_norm.columns:
        df_norm["usina_id"] = [f"UFV_{i+1}" for i in range(len(df_norm))]
        notes.append("Nenhuma coluna de identificacao encontrada: ids gerados (UFV_1, UFV_2, ...).")

    df_norm["usina_id"] = df_norm["usina_id"].astype(str)
    df_norm["grupo"] = df_norm["grupo"].astype(str)

    df_norm.attrs["normalization_notes"] = notes
    return df_norm


def validate_portfolio(df: pd.DataFrame) -> None:
    """
    Valida se o DataFrame já normalizado possui colunas e dados mínimos.
    Deve ser chamada somente DEPOIS de normalize_columns().
    Colunas esperadas em lowercase: usina_id, lat, lon, pot_kwp.
    """
    if df is None or df.empty:
        raise ValueError(
            "Após o pré-processamento, nenhuma usina válida permaneceu na tabela. "
            "Verifique se há registros com latitude, longitude e potência preenchidos."
        )

    detected = sorted(str(c) for c in df.columns)
    required = {"lat", "lon", "pot_kwp"}  # usina_id e auto-gerado se faltar
    missing = required - set(detected)
    if missing:
        raise ValueError(
            f"Colunas obrigatórias faltando: {', '.join(sorted(missing))}. "
            f"[DEBUG] Colunas detectadas após normalização: {detected}"
        )

    numeric_subset = df[["lat", "lon", "pot_kwp"]].dropna()
    if numeric_subset.empty:
        raise ValueError(
            "Nenhuma linha possui latitude, longitude e potência válidos. "
            f"[DEBUG] Colunas detectadas: {detected}"
        )

    if (numeric_subset["pot_kwp"] < 0).any():
        raise ValueError(
            "Foram encontradas usinas com potência negativa."
        )


def run_clustering(df: pd.DataFrame, params: ClusterParams) -> Dict[str, pd.DataFrame]:
    """
    Executa o pipeline de clusterização a partir de um DataFrame em memória.

    Não lê nem grava arquivos: apenas retorna:
      - assignment_df: usinas com o ID de cluster atribuído.
      - summary_df: resumo por cluster (potência total, centróide, mix GDSun, etc.).
      - colors_df: tabela de cores hexadecimais por cluster_id.
    """

    df_norm = normalize_columns(df)
    validate_portfolio(df_norm)

    assignment_df, summary_df = _compute_clusters(
        df_norm,
        radius_km=float(params.radius_km),
        cap_kwp=float(params.cap_kwp),
        border_tolerance_km=float(params.border_tolerance_km),
        aggregate_colocated_km=float(params.colocated_tol_km)
        if params.aggregate_colocated
        else 0.0,
        seed=params.seed,
        max_nodes=int(params.max_nodes),
    )

    color_map = assign_colors_to_clusters(assignment_df)
    colors_df = pd.DataFrame(
        [{"cluster_id": cid, "color_hex": hex_color} for cid, hex_color in color_map.items()]
    ).sort_values("cluster_id")

    # Relatorio de distancias entre UFVs dentro de cada cluster (clusters.report)
    report_df = compute_pairwise_distances(assignment_df)

    notes = list(getattr(df_norm, "attrs", {}).get("normalization_notes", []))

    return {
        "assignment_df": assignment_df,
        "summary_df": summary_df,
        "colors_df": colors_df,
        "report_df": report_df,
        "notes": notes,
    }


# ======================================================================================
#  Lógica de clustering (adaptada do script original, sem I/O)
# ======================================================================================


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, lam1, phi2, lam2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = (math.sin(dphi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R_EARTH_KM * c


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
                "pot_kwp": block["pot_kwp"].sum(),
                "grupo": block["grupo"].mode(dropna=False).iloc[0] if len(block) else "NA",
            }
        )
    return pd.DataFrame(rows)


def build_radius_graph(
    df: pd.DataFrame,
    radius_km: float,
    border_tolerance_km: float = 0.05,
) -> nx.Graph:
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
        clus_pot = {cid: float(df_.loc[list(rows), "pot_kwp"].sum()) for cid, rows in clus2rows.items()}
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


def build_wide_cluster_table(
    assignment_df: pd.DataFrame,
    id_col: str = "usina_id",
    group_col: str = "grupo",
) -> pd.DataFrame:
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


def compute_pairwise_distances(assignment_df: pd.DataFrame) -> pd.DataFrame:
    if assignment_df.empty:
        return pd.DataFrame(columns=["cluster_id", "usina_a", "usina_b", "dist_km"])

    rows = []
    tmp = assignment_df[["cluster_id", "usina_id", "lat", "lon"]].copy()
    tmp["lat"] = pd.to_numeric(tmp["lat"], errors="coerce")
    tmp["lon"] = pd.to_numeric(tmp["lon"], errors="coerce")
    tmp = tmp.dropna(subset=["lat", "lon"])

    from itertools import combinations

    for cid, block in tmp.groupby("cluster_id"):
        if len(block) < 2:
            continue
        points = list(block[["usina_id", "lat", "lon"]].itertuples(index=False, name=None))
        for (id1, lat1, lon1), (id2, lat2, lon2) in combinations(points, 2):
            d = haversine_km(float(lat1), float(lon1), float(lat2), float(lon2))
            rows.append(
                {
                    "cluster_id": cid,
                    "usina_a": str(id1),
                    "usina_b": str(id2),
                    "dist_km": round(float(d), 3),
                }
            )

    df_pairs = pd.DataFrame(rows)
    if not df_pairs.empty:
        df_pairs = df_pairs.sort_values(
            ["cluster_id", "dist_km", "usina_a", "usina_b"]
        ).reset_index(drop=True)
    return df_pairs


def assign_colors_to_clusters(assignment_df: pd.DataFrame) -> Dict[int, str]:
    """
    Gera cores baseadas no TIPO do cluster:
    - Misto (GDSun + Outros): Cor Vibrante (Alta Saturação).
    - Puro (Só um grupo): Cor Pastel (Baixa Saturação).
    """
    if assignment_df.empty:
        return {}

    df = assignment_df.copy()
    df["grupo_norm"] = df["grupo"].astype(str).str.strip().str.lower()

    color_map: Dict[int, str] = {}

    unique_ids = sorted(df["cluster_id"].unique())

    golden_ratio_conjugate = 0.618033988749895
    h = random.random()

    for cid in unique_ids:
        block = df[df["cluster_id"] == cid]
        unique_groups = block["grupo_norm"].unique()

        if len(unique_groups) > 1:
            # MISTO -> Vibrante
            s = 0.75
            v = 0.90
        else:
            # PURO -> Pastel
            s = 0.35
            v = 0.95

        h += golden_ratio_conjugate
        h %= 1.0

        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        hex_color = "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))

        color_map[int(cid)] = hex_color

    return color_map


def _compute_clusters(
    df_in: pd.DataFrame,
    radius_km: float = 100.0,
    cap_kwp: float = 12_000.0,
    border_tolerance_km: float = 0.05,
    aggregate_colocated_km: float = 0.0,
    seed: Optional[int] = None,
    max_nodes: int = 3,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Versão interna da função de clusterização, adaptada do script original.

    Retorna apenas:
      - assignment_df
      - summary_df
    """

    df = df_in.copy().reset_index(drop=True)

    if aggregate_colocated_km > 0:
        df = aggregate_colocated(df, aggregate_colocated_km).reset_index(drop=True)

    df["node_idx"] = df.index
    df["excedente"] = df["pot_kwp"] > cap_kwp
    df["orig_idx"] = df.index

    G = build_radius_graph(df, radius_km=radius_km, border_tolerance_km=border_tolerance_km)
    components = [list(c) for c in nx.connected_components(G)]

    all_clusters: List[List[int]] = []
    pot_series = df["pot_kwp"]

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

    # Sanitização final dos clusters
    sanitized_clusters: List[List[int]] = []
    for cid, block in assignment_df.groupby("cluster_id"):
        idxs = list(block["orig_idx"])
        pot = float(block["pot_kwp"].sum())
        sz = int(len(block))
        if (pot <= cap_kwp and sz <= max_nodes) or sz == 1:
            sanitized_clusters.append(idxs)
        else:
            subG = G.subgraph(idxs).copy()
            parts = cut_mst_by_capacity(subG, df["pot_kwp"], cap_kwp, max_nodes, seed=seed)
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
        kwp_total = float(block["pot_kwp"].sum())
        n = int(len(block))
        mix_gdsun = float(
            100.0 * (block["grupo"].eq("GDSun").sum() / n)
        ) if n else float("nan")
        lat_c = centroid(block["lat"])
        lon_c = centroid(block["lon"])
        summary_rows.append(
            {
                "cluster_id": cid,
                "n_usinas": n,
                "pot_total_kWp": kwp_total,
                "lat_centroid": lat_c,
                "lon_centroid": lon_c,
                "mix_GDSun_pct": mix_gdsun,
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["pot_total_kWp"], ascending=False
    )

    return assignment_df, summary_df

