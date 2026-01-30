# Taichi 拓扑优化代码说明文档

本项目使用 [Taichi 编程语言](https://www.taichi-lang.org/) 重新实现了经典的 88 行 MATLAB 拓扑优化代码（SIMP 方法）。

## 1. 算法背景：SIMP 方法

SIMP（Solid Isotropic Material with Penalization）方法是一种广泛应用于连续体拓扑优化的方法。其基本思想是将设计区域划分为有限个单元，每个单元的密度 $x_e$ 作为设计变量，取值范围在 $[0, 1]$ 之间。

为了得到清晰的“黑白”结构（即密度要么是 0 要么是 1），引入了惩罚因子 $p$（通常取 3.0）：
$$E(x_e) = E_{min} + x_e^p (E_0 - E_{min})$$
其中 $E_0$ 是材料的杨氏模量，$E_{min}$ 是为了避免刚度矩阵奇异而设置的一个极小值。

## 2. Taichi 实现特点

Taichi 是一种高性能并行编程语言，非常适合处理基于网格的数值计算任务。在本实现中，我们利用 Taichi 加速了以下部分：

- **刚度矩阵组装**：并行计算每个单元对全局刚度矩阵的贡献。
- **灵敏度分析**：并行计算目标函数（合规度）对每个单元密度的导数。
- **过滤（Filtering）**：使用卷积核进行并行滤波，以确保网格无关性并避免棋盘格现象。
- **OC 更新**：并行更新单元密度值。

为了保证稳健性，有限元方程的求解 ($KU=F$) 使用了 `scipy.sparse.linalg` 的稀疏矩阵求解器，而矩阵的组装过程则由 Taichi 加速。

## 3. 代码结构说明

- `init_KE()`: 初始化单单元刚度矩阵。
- `assemble_sK()`: 并行组装全局刚度矩阵的非零元素。
- `compute_ce_and_dc()`: 计算单元合规度和灵敏度。
- `apply_filter()`: 对灵敏度进行空间滤波。
- `update_x_oc_temp()` & `finalize_x()`: 实现优化准则（OC）法更新设计变量，利用 Taichi 的并行性能在二分法搜索拉格朗日乘子时快速计算总体积。
- `solve_fea()`: 调用 Scipy 求解线性系统。

## 4. 如何运行

### 安装依赖
运行该代码需要安装以下 Python 库：
```bash
pip install taichi numpy scipy matplotlib
```

### 运行程序
直接运行主脚本：
```bash
python3 topopt_taichi.py
```

程序运行结束后，会在当前目录下生成 `topology.png`，展示最终的优化结果（默认为 MBB 梁结构）。

## 5. 参数设置
你可以在代码开头修改以下参数来调整优化任务：
- `nelx`, `nely`: 网格分辨率。
- `volfrac`: 体积约束（目标体积占比）。
- `penal`: 惩罚因子。
- `rmin`: 过滤半径。
