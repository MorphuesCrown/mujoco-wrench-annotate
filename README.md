# MuJoCo 方块把玩 Demo — Wrench / GWS 标注

基于 [TaskDexGrasp](https://github.com/JYChen18/TaskDexGrasp)（论文 [arXiv:2309.13586](https://arxiv.org/abs/2309.13586)）中的 **PCF 接触模型** 与 **L∞ 意义下的 Grasp Wrench Space (GWS)** 边界估计，对 MuJoCo **Shadow Hand + 方块** 场景逐帧标注：

| 输出 | 含义 |
|------|------|
| `object_wrench` | 物体坐标系（质心）下，当前帧所有手–物接触力产生的 **6D 合力矩** \(\sum_i G_i f_i\) |
| `gws_boundary` | 同帧接触几何下，**可施加在物体上的 wrench 空间边界** 上的采样点 \(s_{W_g}(u_k)\) |

## 环境

```bash
cd ~/Projects/mujoco-wrench-annotate
pip install -r requirements.txt

# Shadow Hand + 方块官方资源
git clone https://github.com/google-deepmind/mujoco_menagerie.git ~/mujoco_menagerie
```

## 运行

```bash
# 默认查找 ~/mujoco_menagerie/shadow_hand/scene_right.xml
python annotate_mujoco_cube.py --output wrench_logs --steps 3000

# 指定模型、打开可视化、提高 GWS 采样密度
python annotate_mujoco_cube.py \
  --model ~/mujoco_menagerie/shadow_hand/scene_right.xml \
  --viewer --gws-samples 512 --mu 0.3

# 若自动检测 body 失败，可显式指定
python annotate_mujoco_cube.py \
  --object-body object \
  --hand-root-body rh_forearm
```

输出目录：

- `wrench_annotation.npz` — `time`, `object_wrench`, `gws_boundary`, `num_contacts`, …
- `object_wrench.csv` — 便于 Excel / pandas
- `meta.json` — 参数与字段说明

可视化：

```bash
python plot_wrench_log.py wrench_logs/wrench_annotation.npz
```

## 与论文 / TaskDexGrasp 的对应关系

- **接触力锥** \(F_i^{PCF}\)：库仑摩擦，摩擦系数 `--mu`（默认 0.2，与论文实验一致）。
- **Grasp 矩阵** \(G_i\)：式 (2)，法向 \(n_i\) 与切向 \(d_i,e_i\)，力矩臂为物体坐标系下相对质心位置（经 `normalize_contacts` 缩放，与 TaskDexGrasp `construct_grasp_matrix` 一致）。
- **GWS**：\(W_g = \boxplus_i W_i\)，支持映射 \(s_{W_g}(u)=\sum_i G_i s_{F_i}(G_i^T u)\)，实现见 `gws_estimator.py`（对应仓库 `TDGEnergy.GWS`）。
- **实际物体 wrench**：由 MuJoCo `mj_contactForce` 读取接触力，再经 \(G_i\) 映射求和（仿真真值，非 GWS 边界点）。

## 文件

- `annotate_mujoco_cube.py` — 主脚本
- `gws_estimator.py` — GWS 边界采样（NumPy，无 PyTorch 依赖）
- `contact_wrench.py` — MuJoCo 接触解析与物体 wrench 装配
- `plot_wrench_log.py` — 简单绘图
