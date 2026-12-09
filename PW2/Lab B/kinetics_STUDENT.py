import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

data = np.loadtxt("kinetics.csv", delimiter=",", skiprows=1)
t, C = data[:, 0], data[:, 1]
C0 = C[0]

def total_error(k):
    k = np.atleast_1d(k)[0]
    return np.sum((C - C0*np.exp(-k*t))**2)

res = minimize(total_error, x0=0.5, method="SLSQP", bounds=[(0, 5)])
k_fit = res.x[0]
print("Fitted k:", k_fit)

tt = np.linspace(t.min(), t.max(), 300)
plt.plot(t, C, "o", label="data")
plt.plot(tt, C0*np.exp(-k_fit*tt), label=f"fit, k = {k_fit:.3f}")
plt.xlabel("time"); plt.ylabel("concentration"); plt.legend()
plt.tight_layout(); plt.savefig("kinetics.png", dpi=150)