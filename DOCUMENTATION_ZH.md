# Taichi 拓扑优化代码说明文档

本项目使用 [Taichi 编程语言](https://www.taichi-lang.org/) 重新实现了经典的 MATLAB 拓扑优化系列代码。

## 1. 算法背景：SIMP 方法

SIMP（Solid Isotropic Material with Penalization）方法是一种广泛应用于连续体拓扑优化的方法。其基本思想是将设计区域划分为有限个单元，每个单元的密度 $x_e$ 作为设计变量，取值范围在 $[0, 1]$ 之间。

为了得到清晰的“黑白”结构，引入了惩罚因子 $p$：
$$E(x_e) = E_{min} + x_e^p (E_0 - E_{min})$$

## 2. Taichi 实现特点

Taichi 是一种高性能并行编程语言，非常适合处理基于网格的数值计算。本项目实现了以下版本：

- **`topopt_taichi.py`**: 基于经典的 88 行代码实现，使用标准的密度/灵敏度过滤。
- **`topopt_taichi_pde.py`**: 基于 82 行代码实现，使用 **PDE 过滤** 方法。PDE 过滤通过求解一个亥姆霍兹方程来实现平滑，适合处理复杂的边界和大规模网格。
- **`topopt_taichi_heaviside.py`**: 基于 110 行代码实现，引入了 **Heaviside 投影** 算子。它可以产生更加清晰的边界（减少灰度区域），并包含 $\beta$ 连续化策略（Continuation Strategy）。
- **`topopt_taichi_99.py`**: 原始 99 行代码的 Taichi 改写版，保留了最初的算法逻辑。

## 3. 并行加速部分

在所有实现中，我们利用 Taichi 加速了以下计算密集型环节：
- **刚度矩阵组装**：并行组装全局刚度矩阵。
- **灵敏度分析**：并行计算合规度和导数。
- **空间滤波/投影**：利用并行内核执行卷积或 Heaviside 映射。
- **OC 更新**：在优化准则法的二分搜索过程中，并行计算当前体积。

线性方程组 ($KU=F$) 的求解依然借助 `scipy.sparse.linalg` 以确保数值稳定性。

## 4. 如何运行

### 安装依赖
```bash
pip install taichi numpy scipy matplotlib
```

### 运行程序
你可以运行任何一个脚本来查看优化过程：
```bash
python3 topopt_taichi.py
python3 topopt_taichi_pde.py
python3 topopt_taichi_heaviside.py
python3 topopt_taichi_99.py
```

优化结果将分别保存为 `topology.png`, `topology_pde.png`, `topology_heaviside.png` 和 `topology_99.png`。

## 5. 参数设置
代码中可调整的常见参数：
- `nelx`, `nely`: 网格尺寸。
- `volfrac`: 目标体积分数。
- `penal`: 惩罚因子。
- `rmin`: 过滤半径。
