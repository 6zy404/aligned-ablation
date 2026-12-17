"""Optional extraction of per-seed annual returns from private 611-day archives."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def extract(folder):
    for pool, suffix in (("csi300", ""), ("csi800", "_csi800")):
        with np.load(folder/f"ens_compare{suffix}_preds.npz") as first, \
             np.load(folder/f"ens_si{suffix}_preds.npz") as second:
            for key in ("dates", "cut", "inst"):
                np.testing.assert_array_equal(first[key], second[key])
            dates, cut, y = pd.to_datetime(first["dates"]), first["cut"], first["labels"]
            if len(dates) != 611 or dates[0] != pd.Timestamp("2020-07-01"):
                raise ValueError("Expected 611-day input")
            for group, mat in (("base", first["base"]), ("real_si", second["real_si"])):
                for seed, pred in enumerate(mat):
                    for year in sorted(set(dates.year)):
                        excess = []
                        for t in np.flatnonzero(dates.year == year)[::5]:
                            a,b = cut[t:t+2]
                            day = y[a:b]
                            if np.isnan(day).all():
                                continue
                            mu = np.nanmean(day)
                            top = day[np.argsort(-pred[a:b])[:30]]
                            excess.append(np.where(np.isnan(top),mu,top).mean()-mu)
                        ann = float(np.prod(1+np.array(excess))) ** (252/5/len(excess)) - 1
                        yield pool, year, group, seed, ann


if __name__ == "__main__":
    frame = pd.DataFrame(extract(Path(sys.argv[1])), columns=["universe","year","group","seed","ann"])
    frame.to_csv(sys.argv[2], index=False)
