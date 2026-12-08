# %%
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import odeint

# --- 1. 物理参数 ---
g = 9.81
l = 1.0
m = 1.0

# 临界角度：N=0 的位置 theta = arccos(1/3) ~ 70.53度
theta_detach = np.arccos(1/3)

# --- 2. 微分方程与求解 ---


def equations(y, t, g, l):
    theta, theta_dot = y
    # 角加速度公式
    theta_ddot = (3 * g / (2 * l)) * np.sin(theta)
    return [theta_dot, theta_ddot]


# 修正点1：增大初始偏角到 5 度，让杆快速倒下
theta_0 = np.radians(5.0)
y0 = [theta_0, 0.0]

# 修正点2：延长模拟时间到 1.0 秒
t = np.linspace(0, 1.0, 1000)

sol = odeint(equations, y0, t, args=(g, l))
theta = sol[:, 0]
theta_dot = sol[:, 1]

# 计算支持力 N
N = (m * g / 4) * (3 * np.cos(theta) - 1)**2

# 找到分离点 (N=0, 即 theta >= theta_detach 的第一个点)
idx_detach_arr = np.where(theta >= theta_detach)[0]

if len(idx_detach_arr) > 0:
    idx_detach = idx_detach_arr[0]
    t_detach = t[idx_detach]
    print(
        f"分离发生在 t = {t_detach:.3f} 秒, 角度 = {np.degrees(theta[idx_detach]):.2f} 度")
else:
    t_detach = None
    print("在模拟时间内未达到分离点。")

# --- 3. 绘制静态图 (角度、支持力、水平位移) ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# 图1：角度变化
axes[0].plot(t, np.degrees(theta), color='blue')
if t_detach:
    axes[0].axvline(x=t_detach, color='r', linestyle='--',
                    label=f'Detach: {t_detach:.3f}s\nAngle: {np.degrees(theta_detach):.1f}°')
    axes[0].axhline(y=np.degrees(theta_detach),
                    color='r', linestyle=':', alpha=0.5)
axes[0].set_xlabel('Time (s)')
axes[0].set_ylabel('Angle \(\\theta\) (degrees)')
axes[0].set_title('Angle vs Time')
axes[0].legend()
axes[0].grid(True)

# 图2：支持力 N 的变化
axes[1].plot(t, N, color='purple')
if t_detach:
    axes[1].axvline(x=t_detach, color='r', linestyle='--')
    axes[1].scatter([t_detach], [0], color='red', zorder=5)
    axes[1].annotate(r'\(N = 0\)', xy=(t_detach, 0), xytext=(t_detach + 0.1, 1),
                     arrowprops=dict(facecolor='red', shrink=0.05))
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Normal Force \(N\) (N)')
axes[1].set_title('Normal Force at Contact Point')
axes[1].grid(True)

# 图3：接触点水平位置 x
# 质心水平不动，x_bottom = (l/2)*sin(theta)
x_bottom = (l / 2) * np.sin(theta)
axes[2].plot(t, x_bottom, color='green')
if t_detach:
    axes[2].axvline(x=t_detach, color='r', linestyle='--')
axes[2].set_xlabel('Time (s)')
axes[2].set_ylabel('Horizontal Position \(x\) (m)')
axes[2].set_title('Sliding of Contact Point')
axes[2].grid(True)

plt.tight_layout()
plt.show()

# --- 4. 绘制倒下的动画 ---
fig_anim, ax_anim = plt.subplots(figsize=(6, 6))
ax_anim.set_aspect('equal')
ax_anim.set_xlim(-0.6, 0.8)
ax_anim.set_ylim(-0.1, 1.2)
ax_anim.set_title('Rod Falling from Vertical (Free Fall)')
ax_anim.grid(True)
ax_anim.axhline(0, color='black', lw=2)  # 桌面

line, = ax_anim.plot([], [], 'o-', lw=4, markersize=6)  # 杆
cm_dot, = ax_anim.plot([], [], 'bo', markersize=8)  # 质心

# 动画更新函数


def update(frame):
    th = theta[frame]

    # 如果在分离之前
    if t[frame] <= t_detach:
        xc = 0
        yc = (l/2) * np.cos(th)
        line.set_color('blue')
    # 如果在分离之后 (模拟自由落体)
    else:
        dt = t[frame] - t_detach
        th_detach = theta[idx_detach]
        v_th_detach = theta_dot[idx_detach]  # 分离时的角速度

        # 分离时的质心速度和位置
        vc_y_detach = -(l/2) * v_th_detach * np.sin(th_detach)
        vc_x_detach = 0
        xc_detach = 0
        yc_detach = (l/2) * np.cos(th_detach)

        # 自由落体运动学
        th = th_detach + v_th_detach * dt  # 假设角速度不变(简化)
        xc = xc_detach + vc_x_detach * dt
        yc = yc_detach + vc_y_detach * dt - 0.5 * g * dt**2
        line.set_color('red')

    # 计算杆的两端坐标
    x1 = xc + (l/2) * np.sin(th)
    y1 = yc - (l/2) * np.cos(th)
    x2 = xc - (l/2) * np.sin(th)
    y2 = yc + (l/2) * np.cos(th)

    line.set_data([x1, x2], [y1, y2])
    cm_dot.set_data([xc], [yc])

    # 动态更新标题
    N_val = (m * g / 4) * (3 * np.cos(th) -
                           1)**2 if t[frame] <= t_detach else 0
    ax_anim.set_title(
        f'Time: {t[frame]:.2f}s | \\theta: {np.degrees(th):.1f}° | N: {N_val:.2f}N')

    return line, cm_dot


# 为了让动画流畅，我们跳帧渲染 (大约60帧)
frames_to_render = np.linspace(0, len(t)-1, 60).astype(int)
ani = animation.FuncAnimation(
    fig_anim, update, frames=frames_to_render, interval=50, blit=False)

plt.show()

# %%
