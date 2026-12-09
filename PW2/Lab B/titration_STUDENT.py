import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt("titration.csv", delimiter=",", skiprows=1)
V, pH = data[:, 0], data[:, 1]

slope = np.gradient(pH, V)
V_eq = V[np.argmax(slope)]
print("Equivalence point (mL):", V_eq)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
a1.plot(V, pH); a1.axvline(V_eq, ls="--", color="k")
a1.set_xlabel("volume base (mL)"); a1.set_ylabel("pH"); a1.set_title("Titration curve")
a2.plot(V, slope); a2.axvline(V_eq, ls="--", color="k")
a2.set_xlabel("volume base (mL)"); a2.set_ylabel("dpH/dV"); a2.set_title("Slope")
fig.tight_layout(); fig.savefig("titration.png", dpi=150)