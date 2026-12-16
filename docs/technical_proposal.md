# 油酸囊泡内 DNA 纳米管三维重建、计数与长度测量技术方案

## 1. 项目背景与核心目标

在油酸囊泡（Oleic Acid Vesicle）包裹 DNA 纳米管的实验体系中，囊泡呈微米级三维球状腔体，内部多根 DNA 纳米管在三维受限空间内弯曲、交错甚至在二维投影面上高度重叠。仅凭单张二维荧光显微图像直接做二维分割，会导致以下系统性误差：

1. **投影粘连与计数漏检**：处于不同 $Z$ 深度但在 $XY$ 平面交叉的两根纳米管，在 2D 图像上表现为连通分支，易被误判或合并。
2. **离焦模糊漏检**：远离焦平面的纳米管区段信噪比下降、光斑展宽，传统二维阈值算法极易断裂。
3. **二维投影缩短效应（Foreshortening）**：沿 $Z$ 轴倾斜延伸的纳米管在二维图像上仅呈现水平投影长度 $\Delta L_{xy}$，导致长度测量严重偏小。

### 系统输入与输出定义
* **训练阶段**：利用物理与光学仿真生成配对数据 —— **模拟单帧 2D 显微照片（含离焦与噪声）** $\leftrightarrow$ **理想无模糊 3D Z-stack（中心线距离场 + 三维切向场 + 真实三维曲线标注）**。
* **推理阶段**：
  * **输入**：实验拍摄的单张 2D 显微照片 $I_{2\text{D}} \in \mathbb{R}^{1 \times H \times W}$。
  * **输出**：
    1. 重建的**无离焦模糊模拟 3D Z-stack** $V_{3\text{D}} \in \mathbb{R}^{D \times H \times W}$（保存为可在 Fiji / Napari 查看的 `.tif` 三维体数据）；
    2. 囊泡内 **DNA 纳米管总根数 $N$**；
    3. 每根纳米管的 **三维真实弧长 $\{L_1, L_2, \dots, L_N\}$（单位：$\mu\text{m}$）** 及三维坐标轨迹。

---

## 2. 光学物理关键前提：离焦深度线索与 $\pm z$ 对称性破缺

从单张 2D 照片恢复 3D Z-stack 的物理依据是 **Depth-from-Defocus（离焦测深）** 与 **结构先验**：不同轴向深度 $z$ 处的荧光分子经过显微镜三维点扩散函数 $\text{PSF}(x, y, z)$ 调制后，在相机靶面上形成不同扩散半径与艾里斑环状特征的光斑；同时球形囊泡边界和 DNA 纳米管连续刚性提供了几何约束。

> [!IMPORTANT]
> **焦平面位置规范（消除上下半球镜像歧义）**
> 标准宽场荧光显微镜的 $\text{PSF}(x, y, +z) \approx \text{PSF}(x, y, -z)$ 具有轴向对称性。若拍摄时焦平面置于囊泡球心（赤道面），上半球 $+z$ 与下半球 $-z$ 具有完全相同的离焦扩散特征，会导致网络在训练时产生上下翻转的多解平均（输出沿 $Z$ 轴对称模糊）。
>
> **解决方案**：在模拟数据生成与真实实验拍摄时，统一将**焦平面锚定在囊泡底部（或顶部边缘）**，使整个囊泡体积单侧处于 $z \ge 0$ 区间，从物理上彻底消除 $\pm z$ 符号歧义。

---

## 3. 整体技术流水线

```mermaid
flowchart LR
    subgraph Sim["阶段一：物理与光学仿真 (Sim-to-Real)"]
        A["球形囊泡限域 + WLC 蠕虫状链\n生成 3D 纳米管连续曲线"] --> B["体素化理想 Ground Truth\n(3D 中心线距离图 + 3D 切向场)"]
        A --> C["3D PSF 光学卷积 + 焦平面切片\n+ 泊松/高斯相机噪声"]
    end

    subgraph Net["阶段二：2D-to-3D 深度重建网络"]
        C -->|"模拟/真实 2D 照片\n(1, H, W)"| D["2D 多尺度编码器\n(ResNet / ConvNeXt)"]
        D --> E["Channel-to-Depth\n特征升维桥"]
        E --> F["3D Res-UNet 解码器"]
        F --> G1["输出头 1：无模糊 3D Z-stack\n(中心线距离热度图)"]
        F --> G2["输出头 2：3D 单位切向向量场\n(dx, dy, dz)"]
        F --> G3["输出头 3：3D 囊泡腔体掩码"]
    end

    subgraph Post["阶段三：三维解交叉追踪与测长"]
        G1 --> H["3D 骨架体素提取"]
        G2 --> I["刚性弯曲能量最小化\n交叉点分支配对连接"]
        H --> I
        I --> J["3D B-Spline 样条拟合\n输出根数 N 与三维弧长 L"]
    end
```

---

## 4. 模拟数据引擎设计（`src/vesicle_dna/simulation/`）

为了让纯模拟训练的模型能迁移到真实显微照片，模拟引擎拆分为三个物理模块：

### 4.1 球形限域蠕虫状链几何模型（`geometry.py`）
1. **油酸囊泡腔体**：随机采样球体半径 $R \sim \mathcal{U}(R_{\min}, R_{\max})$，球心置于三维网格中心。
2. **DNA 纳米管曲线（Worm-Like Chain, WLC）**：
   * DNA 纳米管属于半柔性聚合物，具有较大的持续长度 $L_p$（通常为数微米）。
   * 以步长 $\Delta s$（如 $0.05\,\mu\text{m}$）递推三维切向单位向量 $\mathbf{u}_{k+1}$：相邻步长夹角偏转方差满足 $\langle \theta^2 \rangle = \frac{2\Delta s}{L_p}$。
   * **球壁软排斥/弹性限域**：当生长端点接近囊泡内壁（$|\mathbf{r} - \mathbf{r}_0| > R - \delta$）时，将切向向量向球面切平面光滑投影，模拟纳米管贴壁弯曲盘绕的真实形态。
3. **精确真值生成**：
   * 直接由离散生成点积分得到真值弧长 $L_{\text{true}}$ 与真值根数 $N_{\text{true}}$。
   * 在三维体素网格 $(D, H, W)$ 上计算每个体素到最近纳米管曲线的距离 $d(\mathbf{x})$，生成高斯软中心线图：
     $$S_{\text{gt}}(\mathbf{x}) = \exp\left(-\frac{d(\mathbf{x})^2}{2\sigma_r^2}\right)$$
     该三维体即为**无离焦模糊的理想 3D Z-stack 真值**。
   * 同时记录最近曲线点处的三维单位切向量 $\mathbf{t}_{\text{gt}}(\mathbf{x}) \in \mathbb{R}^3$。

### 4.2 三维显微光学成像模型（`optics.py`）
1. 根据物镜数值孔径 $\text{NA}$、荧光发射波长 $\lambda$、介质折射率 $n$ 以及体素尺寸 $(\Delta z, \Delta y, \Delta x)$，使用 **Gibson-Lanni 模型**（或轴向展宽与球差修正的三维高斯-艾里近似 PSF）生成三维点扩散函数核 $K_{\text{PSF}}(z, y, x)$。
2. 将理想荧光体与 $K_{\text{PSF}}$ 进行三维快速傅里叶卷积（3D FFT Convolution），得到真实光学模糊 Z-stack：
   $$V_{\text{optical}} = V_{\text{clean}} *_{3\text{D}} K_{\text{PSF}}$$
3. 在锚定的焦平面索引 $z_{\text{focus}}$ 处抽取二维切片 $I_{\text{clean}} = V_{\text{optical}}[z_{\text{focus}}, :, :]$。

### 4.3 背景与混合相机噪声模型（`noise.py`）
叠加油酸囊泡微弱自发荧光/散射背景 $B(y, x)$，并模拟光子散粒噪声（Poisson）与 sCMOS/CCD 读出噪声（Gaussian）：
$$I_{2\text{D}}(y, x) = \text{Poisson}\Big(N_{\text{photon}} \cdot \big(I_{\text{clean}}(y, x) + B(y, x)\big)\Big) + \mathcal{N}(0, \sigma_{\text{read}}^2) + I_{\text{offset}}$$
输入网络前统一做百分位归一化（如 `[1%, 99.8%]` 归一化），消除曝光强度绝对值差异，提升真实图像泛化能力。

---

## 5. 神经网络架构与损失函数（`src/vesicle_dna/models/`）

### 5.1 Asymmetric 2D-to-3D U-Net（`unet_2d_to_3d.py`）
网络采用**非对称 2D 编码 - 3D 解码**设计，兼顾大感受野离焦特征提取与三维空间连续性：

1. **2D Multi-Scale Encoder**：
   * 4 层残差或 ConvNeXt 下采样块，通道数依次为 `[32, 64, 128, 256]`。
   * 底层大感受野特征用于捕捉远离焦平面的大直径弥散光环与囊泡整体轮廓；浅层高分辨率特征保留焦平面附近锐利的纳米管细节。
2. **Multi-Scale Channel-to-Depth Bridge（多尺度跳跃升维桥）**：
   * 在每一层跳跃连接（Skip Connection）及 Bottleneck 处，通过 $1 \times 1$ 二维卷积将二维特征通道数映射为 $C_{3\text{D}} \times D_l$，随后 Reshape 为三维特征张量 $(B, C_{3\text{D}}, D_l, H_l, W_l)$。
   * 相比仅在最深层 Bottleneck 升维，**多尺度跳跃升维**能避免浅层焦面纳米管的 $XY$ 亚像素定位精度在多次下采样中丢失。
3. **3D Res-UNet Decoder**：
   * 使用 $3 \times 3 \times 3$ 三维卷积与三维上采样逐级恢复至目标体分辨率 $(D, H, W)$（例如 $64 \times 256 \times 256$）。
4. **多任务输出头**：
   * `Head 1`（1 通道 + Sigmoid）：**理想无模糊 3D Z-stack $\hat{S}$**（中心线热度图，可直接导出为模拟 Z-stack 供可视化与骨架提取）。
   * `Head 2`（3 通道 + $L_2$ Normalize）：**三维单位切向场 $\hat{\mathbf{t}} = (\hat{t}_z, \hat{t}_y, \hat{t}_x)$**。
   * `Head 3`（1 通道 + Sigmoid，可选）：**囊泡三维球体掩码 $\hat{M}_{\text{vesicle}}$**。

### 5.2 复合损失函数（`losses.py`）

总损失函数由四部分加权组成：
$$\mathcal{L} = \lambda_{\text{center}}\mathcal{L}_{\text{center}} + \lambda_{\text{dice}}\mathcal{L}_{\text{dice}} + \lambda_{\text{tan}}\mathcal{L}_{\text{tan}} + \lambda_{\text{ves}}\mathcal{L}_{\text{ves}}$$

1. **前景加权中心线回归损失 $\mathcal{L}_{\text{center}}$**：
   由于纳米管在三维囊泡体积内占比极稀疏（通常 $< 2\%$），普通 MSE 会导致模型倾向输出全黑背景。采用前景加权 Smooth-L1 / Focal MSE：
   $$\mathcal{L}_{\text{center}} = \frac{1}{|\Omega|} \sum_{\mathbf{x} \in \Omega} \big(1 + \alpha S_{\text{gt}}(\mathbf{x})\big) \cdot \|\hat{S}(\mathbf{x}) - S_{\text{gt}}(\mathbf{x})\|_1$$
2. **三维结构软 Dice 损失 $\mathcal{L}_{\text{dice}}$**：保证细长纳米管在三维空间不断裂。
3. **无向切向场余弦损失 $\mathcal{L}_{\text{tan}}$（关键细节）**：
   DNA 纳米管在荧光图像中无头尾极性（切向量 $\mathbf{t}$ 与 $-\mathbf{t}$ 代表同一条轴线方向），因此必须对内积取绝对值（或平方），仅在纳米管前景体素集合 $\Omega_{\text{fg}} = \{\mathbf{x} \mid S_{\text{gt}}(\mathbf{x}) > 0.3\}$ 上计算：
   $$\mathcal{L}_{\text{tan}} = \frac{1}{|\Omega_{\text{fg}}|} \sum_{\mathbf{x} \in \Omega_{\text{fg}}} \Big(1 - \big|\hat{\mathbf{t}}(\mathbf{x}) \cdot \mathbf{t}_{\text{gt}}(\mathbf{x})\big|\Big)$$
4. **囊泡掩码损失 $\mathcal{L}_{\text{ves}}$**：3D Binary Cross-Entropy + Dice，抑制囊泡外部伪影。

---

## 6. 三维解交叉计数与弧长测量算法（`src/vesicle_dna/postprocess/`）

在获得重建的无模糊 3D Z-stack $\hat{S}$ 与切向场 $\hat{\mathbf{t}}$ 后，通过几何图算法精确输出计数与长度：

1. **三维中心线骨架提取（`skeleton_3d.py`）**：
   * 对 $\hat{S} > \tau$ 进行三维形态学细化（3D Thinning / Skeletonization），构建骨架拓扑图 $G = (V, E)$。
   * 将拓扑图在交叉节点（度数 $\deg(v) \ge 3$）处打断为若干无分叉的平滑三维弧段 $\{C_1, C_2, \dots, C_m\}$。
2. **基于刚性先验的交叉点分支重连**：
   * 在每个交叉点附近，提取各待连接弧段端点的三维切向向量（融合骨架局部走向与网络预测切向场 $\hat{\mathbf{t}}$）。
   * 由于 DNA 纳米管持续长度大、不会发生折角突变，计算端点配对的**弯曲转向代价**（方向余弦夹角 + 轴向距离惩罚），利用二分图最小权匹配（Hungarian Algorithm）将属于同一根纳米管的弧段跨交叉点缝合，并合并极短毛刺噪声。
3. **三维 B-样条拟合与连续弧长积分（`measurement.py`）**：
   * 对每条独立重连后的三维点序列，考虑各向异性体素物理尺寸 $(\Delta z, \Delta y, \Delta x)$ 转换至物理微米坐标系 $(z_i, y_i, x_i)\;[\mu\text{m}]$。
   * 使用三次平滑 B-样条（Cubic Smoothing B-Spline, `scipy.interpolate.splprep`）拟合连续参数曲线 $\mathbf{r}(u), u \in [0, 1]$，消除离散体素网格造成的“锯齿阶梯测长偏大”问题。
   * **最终纳米管计数**：有效样条曲线总数 $N$（过滤小于最小物理长度阈值如 $0.5\,\mu\text{m}$ 的噪点）。
   * **单根三维真实长度**：高斯-勒让德数值积分计算三维弧长
     $$L_k = \int_0^1 \left\|\frac{d\mathbf{r}_k(u)}{du}\right\|_2 du$$

---

## 7. 评估指标体系

在模拟测试集与真实标定数据（如实测双通道/共聚焦真实 Z-stack 对照组）上使用四类指标评估：

| 评估维度 | 指标名称 | 物理意义 |
| :--- | :--- | :--- |
| **3D Z-stack 重建质量** | 3D Soft-Dice / Centerline F1（容差 $0.25\,\mu\text{m}$） | 重建模拟 Z-stack 中纳米管三维空间位置的准确度 |
| **计数准确度** | MAE（平均绝对计数误差）、Exact Match Rate | 单个囊泡内纳米管根数误差 $|\hat{N} - N_{\text{true}}|$ |
| **单根长度测量精度** | 匹配纳米管相对长度误差 $\frac{|\hat{L}_k - L_{k,\text{true}}|}{L_{k,\text{true}}}$ | 验证三维倾斜校正与样条测长精度（目标 $< 5\%\text{--}8\%$） |
| **总长度守恒精度** | 囊泡内纳米管总长相对误差 $\frac{|\sum \hat{L} - \sum L_{\text{true}}|}{\sum L_{\text{true}}}$ | 即使极端粘连下的总体包裹量定量可靠性 |

---

## 8. 分阶段开发实施路线

1. **Milestone 1：物理与光学仿真闭环**
   * 实现 `geometry.py`、`optics.py`、`noise.py` 与 `scripts/generate_dataset.py`。
   * 在 `notebooks/` 中将生成的模拟 2D 照片与真实显微镜拍摄的油酸囊泡 DNA 纳米管照片对比，校准 **PSF 离焦扩散速度、像素尺寸、背景与信噪比分布**。
2. **Milestone 2：2D-to-3D 重建网络训练与验证**
   * 实现 `unet_2d_to_3d.py`、`losses.py` 与在线动态仿真 `zstack_dataset.py`。
   * 完成训练脚本 `scripts/train.py`，实现输入单张 2D 图输出 `.tif` 格式三维无模糊 Z-stack。
3. **Milestone 3：三维骨架解交叉与样条测长**
   * 实现 `skeleton_3d.py` 与 `measurement.py`，并在已知解析长度（三维直线、圆弧、螺旋线）上跑通 `tests/test_measurement.py` 单元测试。
4. **Milestone 4：真实实验图像推理与微调（Domain Adaptation）**
   * 通过 `scripts/predict.py` 批量处理实验显微图像，输出三维 Z-stack `.tif` 与囊泡统计报表 `.csv`；必要时引入少量真实共聚焦 Z-stack 进行微调。
