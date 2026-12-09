import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

# Part 2
data = np.loadtxt("freefall.csv", delimiter=",", skiprows=1)
t = data[:, 0]
y = data[:, 1]
v = np.gradient(y, t)
a = np.gradient(v, t)
print("Mean acceleration:", a.mean())

# Part 3
print("Std of acceleration:", a.std())

# Part 4
v_back = cumulative_trapezoid(a, t, initial=0) + v[0]
y_back = cumulative_trapezoid(v_back, t, initial=0) + y[0]
print("Largest position difference (m):", np.max(np.abs(y_back - y)))

# Part 5
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(8, 8))
ax1.plot(t, y); ax1.set_ylabel("y (m)")
ax2.plot(t, v); ax2.set_ylabel("v (m/s)")
ax3.plot(t, a); ax3.axhline(-9.81, ls="--", color="k", label="-9.81")
ax3.set_ylabel("a (m/s²)"); ax3.set_xlabel("time (s)"); ax3.legend()
fig.tight_layout()
fig.savefig("motion.png", dpi=150)