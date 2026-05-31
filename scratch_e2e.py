import os
import pandas as pd

from src.core.clustering import ClusterParams, run_clustering
from src.core.map_factory import MapParams, build_synergy_maps

# Dataset fake: pontos em SP e RJ (aproximados) para ter chance de cair em UFs válidas
df = pd.DataFrame({
    "usina_id": ["SP_GD_1", "SP_TGT_1", "RJ_GD_1", "RJ_TGT_1"],
    "lat": [-23.5505, -23.5610, -22.9068, -22.9150],
    "lon": [-46.6333, -46.6500, -43.1729, -43.2000],
    "pot_kWp": [500, 600, 700, 650],
    "group": ["GDSun", "Target", "GDSun", "Target"],
})

# 1) Clustering
cparams = ClusterParams(
    radius_km=80,         # grande o suficiente pra conectar pontos próximos
    cap_kwp=5000,
    max_nodes=50,
    aggregate_colocated=False,
    colocated_tol_km=0.1,
)

out = run_clustering(df, cparams)
assignment_df = out["assignment_df"]
colors_df = out["colors_df"]
summary_df = out["summary_df"]

print("ASSIGNMENT:")
print(assignment_df)
print("\nSUMMARY:")
print(summary_df)

# 2) Map Factory
out_dir = "outputs/test_run"
os.makedirs(out_dir, exist_ok=True)

mparams = MapParams(
    output_dir=out_dir,
    make_png=True,
    make_html=True,
    dpi=200,
    zoom_padding=0.10,
)

maps = build_synergy_maps(
    assignment_df=assignment_df,
    colors_df=colors_df,
    br_states_geojson_path="assets/br_states.geojson",
    params=mparams,
)

print("\nMAPS RESULT:")
print(maps)
print("\nDONE")
