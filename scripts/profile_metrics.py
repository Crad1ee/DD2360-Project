"""Keep only the nine requested Nsight Compute counters for each of five launches."""
import csv
from pathlib import Path
from statistics import median
import sys


def load(path):
    with path.open() as handle:
        rows = list(csv.reader(line for line in handle if line.startswith('"')))
    if len(rows) != 7:
        raise ValueError(f"{path} should contain a header, units and five launches")
    return {col[0]: [float(v) for v in col[2:]] for col in zip(*rows) if col[0] in names}


directory = Path(sys.argv[1])
with Path("results/profile.csv").open() as handle:
    names = [row["metric"] for row in csv.DictReader(handle)]
v2, v4 = [load(directory / f"prof{v}.csv") for v in (2, 4)]
with (directory / "profile.csv").open("w", newline="") as handle:
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(["metric", *[f"v{v}_{i}" for v in (2, 4) for i in range(1, 6)],
                     "median_v2", "median_v4", "change_pct"])
    for name in names:
        a, b = median(v2[name]), median(v4[name])
        change = f"{100 * (b / a - 1):.3f}" if a else ""
        writer.writerow([name, *v2[name], *v4[name], a, b, change])
        print(name, a, b, change)
