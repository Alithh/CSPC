import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

data = np.loadtxt("freefall.csv", delimiter=",", skiprows=1)
t = data[:, 0]
y = data[:, 1]
v = np.gradient(y, t)
a = np.gradient(v, t)
print("Mean acceleration:", a.mean())

print("Std of acceleration:", a.std())

v_back = cumulative_trapezoid(a, t, initial=0) + v[0]
y_back = cumulative_trapezoid(v_back, t, initial=0) + y[0]
print("Largest position difference (m):", np.max(np.abs(y_back - y)))

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(8, 8))
ax1.plot(t, y); ax1.set_ylabel("y (m)")
ax2.plot(t, v); ax2.set_ylabel("v (m/s)")
ax3.plot(t, a); ax3.axhline(-9.81, ls="--", color="k", label="-9.81")
ax3.set_ylabel("a (m/s²)"); ax3.set_xlabel("time (s)"); ax3.legend()
fig.tight_layout()
fig.savefig("motion.png", dpi=150)
# Bonus — 2D trajectory
tr = np.loadtxt("trajectory.csv", delimiter=",", skiprows=1)
tt, x2, y2 = tr[:, 0], tr[:, 1], tr[:, 2]
vx = np.gradient(x2, tt)
vy = np.gradient(y2, tt)
speed = np.sqrt(vx**2 + vy**2)

fig2, (b1, b2) = plt.subplots(1, 2, figsize=(11, 4))
b1.plot(x2, y2)
b1.set_xlabel("x (m)"); b1.set_ylabel("y (m)"); b1.set_title("Path")
b1.set_aspect("equal", adjustable="datalim")
b2.plot(tt, speed)
b2.set_xlabel("time (s)"); b2.set_ylabel("speed (m/s)"); b2.set_title("Speed")
fig2.tight_layout()
fig2.savefig("trajectory.png", dpi=150)
print("Mean speed:", speed.mean())