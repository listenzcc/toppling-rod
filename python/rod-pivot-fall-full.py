# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# --- 1. 物理参数 ---
g = 9.81
l = 1.0
m = 1.0
H = 0.5  # 平台离地高度 (m)

# 临界角度 (N=0) 的三角函数
cos_det = 0.6
sin_det = 0.8
theta_det = np.arccos(cos_det)  # ~53.13度

# --- 2. 阶段一：绕桌边定轴转动 ---


def equations(y, t, g, l):
    theta, theta_dot = y
    theta_ddot = (3 * g / (2 * l)) * np.sin(theta)
    return [theta_dot, theta_ddot]


theta_0 = np.radians(5.0)
y0 = [theta_0, 0.0]
t_stage1 = np.linspace(0, 1.8, 1000)

sol1 = odeint(equations, y0, t_stage1, args=(g, l))
theta1 = sol1[:, 0]
theta_dot1 = sol1[:, 1]

idx_detach = np.where(theta1 >= theta_det)[0][0]
t_detach = t_stage1[idx_detach]
omega_det = theta_dot1[idx_detach]

# 脱离瞬间质心坐标
x_cm_det = (l/2) * np.sin(theta_det)
y_cm_det = (l/2) * np.cos(theta_det)

# 脱离瞬间质心速度
v_x_cm_det = (l/2) * omega_det * np.sin(theta_det)
v_y_cm_det = -(l/2) * omega_det * np.cos(theta_det)

# --- 3. 阶段二：自由落体 + 匀速旋转 ---
dt = 0.001
t_free, x_cm_free, y_cm_free, theta_free = [], [], [], []

t_current = t_detach
theta_current = theta_det

while True:
    t_current += dt

    # 运动学方程
    x_cm = x_cm_det + v_x_cm_det * (t_current - t_detach)
    y_cm = y_cm_det + v_y_cm_det * \
        (t_current - t_detach) - 0.5 * g * (t_current - t_detach)**2
    theta_current = theta_det + omega_det * (t_current - t_detach)

    # 精确触地检测
    y1 = y_cm - (l/2) * np.cos(theta_current)
    y2 = y_cm + (l/2) * np.cos(theta_current)

    if y1 <= -H or y2 <= -H:
        t_current -= dt
        x_cm = x_cm_det + v_x_cm_det * (t_current - t_detach)
        y_cm = y_cm_det + v_y_cm_det * \
            (t_current - t_detach) - 0.5 * g * (t_current - t_detach)**2
        theta_current = theta_det + omega_det * (t_current - t_detach)
        break

    t_free.append(t_current)
    x_cm_free.append(x_cm)
    y_cm_free.append(y_cm)
    theta_free.append(theta_current)

# --- 4. 绘图 ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# 左图：轨迹图
ax1.set_aspect('equal')
ax1.set_xlim(-0.2, 1.8)
ax1.set_ylim(-H - 0.1, 1.1)
ax1.axhline(0, color='black', lw=2, label='Platform Edge (y=0)')
ax1.axhline(-H, color='brown', lw=4, label='Ground (y=-0.5m)')
ax1.plot(0, 0, 'ko', markersize=8, zorder=10, label='Fixed Pivot O')

# 阶段一 (蓝色)
frame1_idx = np.linspace(0, idx_detach, 8, dtype=int)
for i in frame1_idx:
    th = theta1[i]
    ax1.plot([0, l*np.sin(th)], [0, l*np.cos(th)],
             color='blue', alpha=0.3, lw=1.5)
    ax1.plot([(l/2)*np.sin(th)], [(l/2)*np.cos(th)], 'b.', markersize=3)

# 阶段二 (红色)
frame2_idx = np.linspace(0, len(t_free)-1, 15, dtype=int)
for i in frame2_idx:
    xc = x_cm_free[i]
    yc = y_cm_free[i]
    th = theta_free[i]

    # 关键优化：确保画杆的方向和真实旋转一致
    # 在角度超过 90 度时，sin 会变号，这里我们强制用绝对坐标画杆的两端
    x_end1 = xc + (l/2)*np.sin(th)
    y_end1 = yc + (l/2)*np.cos(th)
    x_end2 = xc - (l/2)*np.sin(th)
    y_end2 = yc - (l/2)*np.cos(th)

    ax1.plot([x_end1, x_end2], [y_end1, y_end2],
             color='red', alpha=0.5, lw=1.5)
    ax1.plot([xc], [yc], 'r.', markersize=3)

# 触地瞬间的杆
x1_last = x_cm_free[-1] + (l/2)*np.sin(theta_free[-1])
y1_last = y_cm_free[-1] + (l/2)*np.cos(theta_free[-1])
x2_last = x_cm_free[-1] - (l/2)*np.sin(theta_free[-1])
y2_last = y_cm_free[-1] - (l/2)*np.cos(theta_free[-1])

ax1.plot([x1_last, x2_last], [y1_last, y2_last],
         'darkred', lw=5, label='Touching Ground')
ax1.scatter([x1_last, x2_last], [y1_last, y2_last], color='black', zorder=10)

# 质心总轨迹
ax1.plot([(l/2)*np.sin(th) for th in theta1[:idx_detach]], [(l/2)*np.cos(th)
         for th in theta1[:idx_detach]], 'purple', linestyle=':', lw=1.5)
ax1.plot(x_cm_free, y_cm_free, 'purple',
         linestyle=':', lw=1.5, label='CM Trajectory')

ax1.set_title('Complete Trajectory: Pivot -> Free Fall -> Hit Ground')
ax1.set_xlabel('X (m)')
ax1.set_ylabel('Y (m)')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)

# 右图：质心位置 vs 时间
t_all = np.concatenate((t_stage1[:idx_detach], t_free))
y_cm_all = np.concatenate(((l/2)*np.cos(theta1[:idx_detach]), y_cm_free))
x_cm_all = np.concatenate(((l/2)*np.sin(theta1[:idx_detach]), x_cm_free))

ax2.plot(t_all, y_cm_all, 'b-', label='CM Height (y)')
ax2.plot(t_all, x_cm_all, 'g-', label='CM Horizontal (x)')

ax2.axhline(-H, color='brown', linestyle='--', label='Ground Level')
ax2.axvline(t_detach, color='r', linestyle='--', label='Detach Point')
ax2.axvline(t_current, color='purple', linestyle='--', label='Touch Ground')
ax2.scatter([t_current, t_current], [y_cm_all[-1],
            x_cm_all[-1]], color='black', zorder=5)

ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Position (m)')
ax2.set_title('CM Position vs Time')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()
# %%
