# U-Pocket Recovery

移动机器人在狭窄的 U 型区域内前后挪位，转向指定出口，然后停稳。项目源自机器人在两张病床之间卡住的场景，重点是带着指令延迟和制动拖尾把方向转对。

## 真机与 RViz

在人工标定的虚拟墙 U 内手动启动后，机器人从背对出口的位置起步，挪位、转向并在 U 内停稳。双画面按原速播放，左侧是真机实拍，右侧是同一轮测试的 RViz 录屏。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="media/u-pocket-field-poster.png">
  <img src="media/u-pocket-field-preview.webp" alt="真机与 RViz 双画面，机器人转向出口并在虚拟墙 U 内停稳">
</picture>

<details>
<summary>播放完整版（可开启声音）</summary>

https://github.com/user-attachments/assets/8a67ac1d-eca4-424f-99f4-52dd22e4733e

</details>

[下载双画面对照（27 秒）](media/u-pocket-field-demo.mp4?raw=true) · [真机实拍](media/u-pocket-field-robot.mp4?raw=true) · [RViz 录屏](media/u-pocket-field-rviz.mp4?raw=true) · [录制清单](docs/recording-guide.md)

## 仿真案例

![四条 U 型区域仿真回放，显示左偏、右偏、背向和靠封闭端起步，均在 U 内对准出口并停稳](media/u-pocket-simulation.gif)

图中四条轨迹来自最终策略和运行时在合成 U 型场景中的闭环回放。青色轮廓是车身，青线是行驶轨迹，绿色虚线与箭头标出开口和朝外方向。动画以 3 倍速播放，表中是仿真耗时。

| 起步场景 | 起始朝向误差 | 停稳朝向误差 | 仿真耗时 |
| --- | ---: | ---: | ---: |
| 左偏起步 | 85.6° | 0.5° | 7.4 s |
| 右偏起步 | 86.9° | 1.0° | 7.4 s |
| 背对出口 | 174.2° | 1.9° | 15.4 s |
| 靠封闭端挪位 | 90.5° | 3.3° | 27.8 s |

## 模型怎样完成掉头

主 PPO 策略读取局部测距、出口朝向、实测运动和已入队的指令，提出前后速度和转速。当直接转向的空间不足时，挪位策略可以先腾出空间，再交回主策略完成转向。

速度请求有一拍（0.2 秒）的排队延迟，轮子在指令下发以后也需要时间响应。运行时从当前实测运动出发，预测整车执行候选动作以及制动拖尾时的扫掠范围，再检查墙面与开口的保护余量。这让车尾还有足够空间时就能减速或挪位。四个案例均在 U 内达到 **朝向误差 ≤ 5°、连续停稳 ≥ 1 秒**。

## 模型权重与推理

动图使用的两套 PPO 模型权重以 NumPy 数组发布。独立推理模块只依赖 NumPy。 [推理源码](u_pocket_model.py)

| 策略 | 权重 | 输入 | 输出 |
| --- | --- | --- | --- |
| 转向出口 | [primary.npz](models/primary.npz) | 158 维观测 | 归一化的前后速度与角速度建议 |
| 挪位 | [specialist.npz](models/specialist.npz) | 14 维几何及运动特征 | 25 个候选动作的分数 |

转向观测依次包含前一拍和当前的 72 维分箱测距、2 维目标朝向特征、2 维实测速度、2 维上一拍原始请求、6 维扫描特征，以及 2 维已入队速度。挪位观测由 U 内相对位姿、U 的宽度与深度、四向净空、实测速度和已入队速度组成。输入采用训练时的归一化与镜像坐标。

### 试跑单步推理

在仓库目录用 Python 3.10 创建环境。下面用合成的零向量检查输出接口。转向输出是策略建议，挪位输出是候选的排序分数，闭环执行还需要构造实际观测与筛选可执行动作。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```python
import numpy as np

from u_pocket_model import REPOSITION_ACTIONS, RecoveryModel

model = RecoveryModel()
proposal = model.turn(np.zeros(158, dtype=np.float32))
scores = model.reposition_scores(np.zeros(14, dtype=np.float32))

print("Normalized turn proposal:", proposal)
print("Reposition scores:", scores.shape)
print("Top-ranked v, w (m/s, rad/s):", REPOSITION_ACTIONS[int(scores.argmax())])
```

## 下一阶段

独立的二维演示环境将支持更换起始位置和朝向，现场生成一条新的轨迹。
