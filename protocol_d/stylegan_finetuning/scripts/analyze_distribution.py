import csv
from bisect import bisect_right
from collections import Counter

with open("metadata/yaw_age.csv") as f:
    rows = list(csv.DictReader(f))

yaw_labels = ["0-15", "15-30", "30-45", "45-60", "60+"]
age_labels = ["0-12", "13-19", "20-39", "40-59", "60+"]

for source in ["ffhq", "lpff", "combined"]:

    subset = [
        r for r in rows
        if source == "combined" or r["source"] == source
    ]

    valid = [r for r in subset if r["status"] == "ok"]

    counts = Counter()

    for row in valid:
        yaw = abs(float(row["yaw"]))
        age = int(row["age"])

        yaw_bin = bisect_right([15, 30, 45, 60], yaw)
        age_bin = bisect_right([13, 20, 40, 60], age)

        counts[yaw_bin, age_bin] += 1

    print("\n" + "=" * 65)
    print("DATASET:", source.upper())
    print("Total:", len(subset))
    print("Fully labeled:", len(valid))
    print("Incomplete:", len(subset) - len(valid))

    print(f"\n{'Yaw/Age':>10}", end="")
    for age in age_labels:
        print(f"{age:>10}", end="")
    print(f"{'Total':>10}")

    for i, yaw in enumerate(yaw_labels):
        values = [counts[i, j] for j in range(5)]

        print(f"{yaw:>10}", end="")
        for value in values:
            print(f"{value:>10}", end="")
        print(f"{sum(values):>10}")

    print(f"{'Total':>10}", end="")
    for j in range(5):
        print(f"{sum(counts[i, j] for i in range(5)):>10}", end="")
    print(f"{len(valid):>10}")

    profiles = sum(
        counts[i, j]
        for i in [3, 4]
        for j in range(5)
    )

    if valid:
        print(f"\nLarge pose ratio: {100 * profiles / len(valid):.2f}%")
