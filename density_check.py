"""free 情形：密度分布能否让杆脱离平面后底端向上跳起？

杆长 l=1，从底端 s=0 到顶端 s=l，线密度 rho(s)=1+beta*s/l。
计算：质心距底端 a、绕质心回转半径平方 k2、脱离角、脱离后底端竖直加速度。
"""
import numpy as np

g = 9.81
l = 1.0
s = np.linspace(0, l, 200001)


def calc(beta):
    rho = 1 + beta * s / l
    m = np.trapezoid(rho, s)
    a = np.trapezoid(s * rho, s) / m
    I_O = np.trapezoid(s**2 * rho, s)
    k2 = I_O / m - a**2
    ratio = k2 / a**2
    if ratio > 1 / 3 + 1e-9:
        return None
    ratio = min(ratio, 1 / 3)
    c = (1 + np.sqrt(1 - 3 * ratio)) / 3
    ay = -g * (1 + c) / (1 + 3 * c)
    return dict(a=a, ratio=ratio, c=c, angle=np.degrees(np.arccos(c)), ay=ay)


print(f"{'beta':>7} {'a/l':>8} {'k2/a2':>8} {'theta_det':>10} {'ay (m/s2)':>11} {'ay/g':>8}")
print("-" * 58)
for beta in [-0.9, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0]:
    r = calc(beta)
    if r is None:
        rho = 1 + beta * s / l
        m = np.trapezoid(rho, s)
        a = np.trapezoid(s * rho, s) / m
        k2 = np.trapezoid(s**2 * rho, s) / m - a**2
        print(f"{beta:>7.1f} {a:>8.4f} {k2/a**2:>8.4f} {'不脱离':>10} {'---':>11} {'---':>8}")
    else:
        print(
            f"{beta:>7.1f} {r['a']:>8.4f} {r['ratio']:>8.4f} "
            f"{r['angle']:>9.2f}° {r['ay']:>11.3f} {r['ay']/g:>8.4f}"
        )
