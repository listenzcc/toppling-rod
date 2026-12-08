"""导出 README 所需的 GIF 与 PNG。

做法：用 runpy 执行两个原始脚本，复用它们的物理计算与绘图对象，
然后把 matplotlib 的 figure / animation 保存成文件。原脚本不改动。
"""
import os
import runpy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "python")
OUT = os.path.join(ROOT, "assets")
os.makedirs(OUT, exist_ok=True)

# 原始脚本以 plt.show() 结束，Agg 后端下改成空操作即可拿到 figure 对象
plt.show = lambda *args, **kwargs: None


def load(filename):
    return runpy.run_path(os.path.join(SRC, filename))


print("== 渲染 rod-pivot-fall-free.py ==")
free = load("rod-pivot-fall-free.py")
free["fig"].savefig(
    os.path.join(OUT, "free_diagnostics.png"), dpi=150, bbox_inches="tight"
)
free["ani"].save(os.path.join(OUT, "free_fall.gif"), writer="pillow", fps=20)
print("  -> assets/free_diagnostics.png")
print("  -> assets/free_fall.gif")

print("== 渲染 rod-pivot-fall-full.py ==")
full = load("rod-pivot-fall-full.py")
full["fig"].savefig(
    os.path.join(OUT, "full_trajectory.png"), dpi=150, bbox_inches="tight"
)
print("  -> assets/full_trajectory.png")

print("完成。")
