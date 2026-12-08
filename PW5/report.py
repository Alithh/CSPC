import pandas as pd

df = pd.read_csv("results/events.csv")

lines = []
for _, r in df.iterrows():
    lines.append(
        f"{r['record']}: the earthquake happened at t0 = {r['t0_s']} s, "
        f"{r['R_km']} km from the station, "
        f"with PGV = {r['PGV_cms']} cm/s and magnitude M = {r['M']}."
    )

closer = df.loc[df["R_km"].idxmin(), "record"]
stronger = df.loc[df["M"].idxmax(), "record"]
lines.append(f"The closer earthquake was: {closer}")
lines.append(f"The stronger earthquake was: {stronger}")

with open("results/report.txt", "w") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))