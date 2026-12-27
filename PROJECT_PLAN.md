# DLCV Final Project Master Plan: GeoSparse-3DGS

> **项目定位**：Deep Learning for Computer Vision (DLCV) 期末大作业（占课程总成绩 20%）  
> **选题来源**：Option 1 — *3D Gaussian Splatting for Scene Reconstruction*（免交 Proposal，直接对齐 PDF 第 1–2 页）  
> **团队与时间**：2 人团队 · 2026-12-25 开工 → 2026-12-27 晚交付（共 3 天极限冲刺）  
> **算力策略**：租用云端 Linux 单卡 GPU（优先 RTX 4090 24GB，如 AutoDL / 恒源云 / 矩池云 / RunPod；本机为 Windows + RTX 4060 Laptop 8GB，用于文档、轻量本地查看、自拍数据处理与演示录制）

---

## 1. 课题定义与科学问题

### 拟定题目
**GeoSparse-3DGS: Depth- and Geometry-Regularized 3D Gaussian Splatting for Sparse-View Scene Reconstruction**

### 科学问题（Scientific Question）
标准 3D Gaussian Splatting (Kerbl et al., 2023) 依赖密集多视角输入（50–200+ 张图像）。在现实采集常见的**稀疏视角（Sparse Views，如 6 / 9 / 12 张图）**条件下，仅靠 RGB 光度损失优化 3D 高斯是严重欠约束的，会导致严重的训练视角过拟合、新视角几何坍塌以及大量悬浮在相机前方的**浮游伪影（Floaters）**。

**我们要验证的核心假设**：
1. **H1（尺度不变深度先验）**：冻结的开源单目深度基础模型（Depth Anything V2）的相对深度先验存在未知全局尺度与偏移；朴素 L1 深度损失会破坏 3D 一致性，而**尺度不变的皮尔逊相关性损失（Global + Patch-wise Pearson Correlation Loss）**可以显著稳定稀疏视角几何重建。
2. **H2（边缘感知平滑）**：在渲染深度图上施加**图像梯度加权的边缘感知平滑损失（Edge-Aware Depth Smoothness）**，能消除无纹理表面空洞与深度锯齿，同时保持物体边界锐利。
3. **H3（浮游伪影抑制与先验退火）**：结合**不透明度二值熵正则 / 尺度各向异性约束**以及**深度先验权重退火调度（Annealing）**，不仅能进一步抑制新视角浮游物、防止不完美的单目深度在后期污染真实多视角纹理细节，还能减少冗余高斯数量并提升实时渲染 FPS。

---

## 2. 技术路线与核心方法

### 技术栈（专为 3 天极速闭环设计）
- **3DGS 框架**：`gsplat`（Nerfstudio 维护的纯 PyTorch / CUDA 高速后端，`render_mode="RGB+ED"` 单行原生输出可微 RGB + Expected Depth 图，单场景 RTX 4090 仅需 2–4 分钟）
- **深度先验**：HuggingFace `depth-anything/Depth-Anything-V2-Small-hf`（或 Base，零训练、单场景推理耗时 < 5 秒）
- **自采数据位姿解算**：COLMAP（Linux 云端或本机提前抽帧运行，一次解算全部帧位姿后拆分稀疏训练帧与测试帧）

### 总损失函数
$$\mathcal{L} = \mathcal{L}_{\text{rgb}} + \lambda_{\text{depth}}(t)\,\mathcal{L}_{\text{depth}} + \lambda_{\text{smooth}}\,\mathcal{L}_{\text{smooth}} + \lambda_{\text{reg}}\,\mathcal{L}_{\text{reg}}$$

1. **光度损失 $\mathcal{L}_{\text{rgb}}$**：原版 3DGS 的 $(1 - \lambda)\mathcal{L}_1 + \lambda\mathcal{L}_{\text{D-SSIM}}$（$\lambda = 0.2$）。
2. **尺度不变深度相关性损失 $\mathcal{L}_{\text{depth}}$**：全局 + 随机局部 Patch 皮尔逊相关损失 $1 - \text{Corr}(D_{\text{pred}}, D_{\text{mono}})$，其中 $\lambda_{\text{depth}}(t)$ 随训练步数退火衰减（前中期锁几何、后期保纹理）。
3. **边缘感知深度平滑损失 $\mathcal{L}_{\text{smooth}}$**：$\sum |\nabla D_{\text{pred}}| \cdot \exp(-\gamma |\nabla I_{\text{gt}}|)$。
4. **浮游物抑制正则 $\mathcal{L}_{\text{reg}}$**：软二值不透明度熵（促使 $\alpha \to \{0, 1\}$，剔除半透明雾团）+ 极端细长高斯尺度各向异性惩罚。

---

## 3. 数据集规划（公开基准 + 自采 New Data）

### 3.1 公开基准数据集（Existing Datasets）
1. **LLFF 真实多视角场景**（选 3 个经典场景：`fern`、`horns`、`room`，共约 200 MB）——稀疏视角 3DGS 论文标准基准。
2. **NeRF Synthetic 合成场景**（选 2 个精细几何场景：`lego`、`chair`，共约 100 MB）——精确真值位姿，含复杂遮挡与细结构。

### 3.2 自采额外数据（New Data，对应课程第 6 节与 Topic 10 分）
- 手机录制 **2–3 段真实场景环绕视频**（每段 30 秒，固定曝光/对焦、光线均匀、背景纹理丰富、无行人走动，例如：丰富物件书桌、校园雕塑/建筑局部、室内角落）。
- 用 `ffmpeg` 均匀抽取 ~50 帧 → 运行 COLMAP 得到全部 50 帧的统一相机位姿与初始点云 → **严格拆分**：固定抽取 **10 帧（稀疏）训练**，留出 **15 帧未见视角做定量测试**，其余用于 Dense Upper Bound 对比。

---

## 4. 实验与消融矩阵（对标 2 人组高实验要求）

### 核心评估指标
- **画质指标**：PSNR (↑)、SSIM (↑)、LPIPS (↓)
- **效率指标**：最终高斯球数量 `#Gaussians` (↓)、显存占用 VRAM、实时渲染帧率 `FPS` (↑)

### 实验清单
- **Exp 1 — 主实验（不同稀疏度）**：在 **6 视角 / 9 视角 / 12 视角**（+ 全视角 Dense 3DGS 上限）下对比 `Vanilla 3DGS` vs `GeoSparse-3DGS`。
- **Exp 2 — 严格模块消融（固定 9 视角）**：
  1. `B0`: Vanilla 3DGS（基线）
  2. `B1`: + Naive L1 Depth Loss（验证忽略尺度偏移会恶化结果）
  3. `A1`: + Scale-Invariant Pearson Depth Loss（验证核心深度先验收益）
  4. `A2`: + Edge-Aware Smoothness Loss（验证表面平滑与边缘保持）
  5. `Ours (Full)`: + Floater Opacity/Scale Reg + Depth Annealing（完整模型）
- **Exp 3 — 自采 New Data 实测**：2–3 个真实自拍场景在稀疏视角下的定量对比 + 360° 环绕对比视频渲染。
- **Exp 4 — 定性与局限性分析（Failure Cases）**：四列对比图（GT / Vanilla RGB+Depth / Ours RGB+Depth / 误差热力图）；重点分析透明反光表面深度先验失效、完全未观测背面空洞、极低视角下 COLMAP 漂移等局限。

---

## 5. 课程评分红线与交付物核对表

参考原始文档 [DLCV Project Overview.pdf](file:///c:/Users/mh/Desktop/CV_Project/DLCV%20Project%20Overview.pdf)：
- [ ] **报告（Report /100）**：**CVPR 格式，正文严格约 5 页（不含参考文献，过长扣分！）**。必备章节：Abstract、Introduction & Related Work、Methodology、Experimental Results & Discussion（含 Limitations）、Conclusion、**Individual Contributions（缺席直接扣分！）**、References。
- [ ] **演示视频（Video /100）**：**4–4.5 分钟（严禁超 5 分钟）**，**两名成员必须都演讲且时间均衡**；附提交 PPT/Slides PDF。
- [ ] **代码（Code /100）**：可一键运行复现（Executable /10）、代码风格统一（Code Style /10）、注释清晰充分（Comments /10）、清晰说明算法与创新（Algorithm /70）。
- [ ] **数据（New Data /10）**：清晰描述自采数据采集过程、特殊预处理（抽帧、COLMAP 位姿、稀疏/测试划分）及实验结果。

---

## 6. 两人 × 3 天作战排期（2026-12-25 至 2026-12-27）

| 时间 | 成员 A（云端算法与实验） | 成员 B（自采数据、评测脚本与论文） |
| :--- | :--- | :--- |
| **12/25 上午** | 选定云平台租 RTX 4090，配通 `gsplat` + `Depth Anything V2` 环境，下载 LLFF/NeRF 子集并跑通 Vanilla 3DGS | 手机拍摄 2–3 段自采场景视频，抽帧并跑通 COLMAP 位姿解算，完成稀疏训练/测试划分 |
| **12/25 下午–晚** | 实现 `GeoSparse-3DGS` 全部 3 个模块与退火调度；在 `lego` (9-view) 跑通冒烟验证并确认涨点 | 搭建 Overleaf CVPR 模板；编写自动化评测与可视化脚本（四列对比图、深度伪彩图、360° MP4 对比渲染） |
| **12/26 白天** | 一键批量跑完公开 5 场景 + 自采场景的全部主实验与 5 组消融实验，导出全部表格与渲染图 | 同步写完 Intro、Related Work、Methodology（画清晰架构图）与 Dataset 章节 |
| **12/26 晚** | 整理失败案例与效率指标（#Gaussians / FPS），冻结全部实验数据 | 汇总全部高清图表与对比视频，产出 Results & Discussion 初稿 |
| **12/27 上午** | 共同精修 5 页 CVPR 论文（含 Abstract、Conclusion、Limitations、**Individual Contributions**） | 同左，严格核查页数与图表标注（Captions） |
| **12/27 下午–晚** | 清理代码仓库、补齐注释与一键复现 README，干净环境验证可运行 | 制作 8–10 页 PPT，两人合录 4–4.5 分钟演示视频并打包提交 |
