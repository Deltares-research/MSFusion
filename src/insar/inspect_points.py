import pandas as pd

for s, p in [("dev", r"P:\11212716-011-et-ms-fusion\1.Deventer_railway_data\ps_model\points_features.parquet"),
             ("dro", r"P:\11212716-011-et-ms-fusion\2.Dronten_railway_data\ps_model\points_features.parquet")]:
    d = pd.read_parquet(p)
    print(s, d.shape)
    print("plain cols:", [c for c in d.columns if "|" not in c])
    print("n |nn:", sum(c.endswith("|nn") for c in d.columns), "n |kw:", sum(c.endswith("|kw") for c in d.columns))
    print(d.dataset.value_counts().to_dict())
    print(d[["trend", "accel", "coh", "cross", "link_d0"]].describe().loc[["count", "mean", "std", "min", "max"]])
