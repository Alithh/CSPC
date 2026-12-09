import numpy as np
from scipy.optimize import newton, minimize

def grad_descent(df, x0, lr=0.01, steps=1000):
    x = x0
    for _ in range(steps):
        x = x - lr * df(x)
    return x

f   = lambda x: (x - 3)**2 + 1
df  = lambda x: 2*(x - 3)
d2f = lambda x: 2.0

print("=== 2A: f(x) = (x-3)^2 + 1, x0 = 0 ===")
print("Gradient descent:", grad_descent(df, 0.0))
print("Newton:          ", newton(df, 0.0, fprime=d2f))
print("SLSQP:           ", minimize(lambda v: f(v[0]), [0.0], method="SLSQP").x[0])

g   = lambda x: x**4 - 3*x**2 + x + 5
dg  = lambda x: 4*x**3 - 6*x + 1
d2g = lambda x: 12*x**2 - 6

for x0 in [0.0, 2.0]:
    print(f"\n=== 2B: g(x), x0 = {x0} ===")
    print("Gradient descent:", grad_descent(dg, x0))
    xn = newton(dg, x0, fprime=d2g)
    kind = "minimum" if d2g(xn) > 0 else "MAXIMUM"
    print(f"Newton:           {xn}  (g''={d2g(xn):.2f} -> {kind})")
    print("SLSQP:           ", minimize(lambda v: g(v[0]), [x0], method="SLSQP").x[0])