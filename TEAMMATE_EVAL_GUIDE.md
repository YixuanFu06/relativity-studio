# Relativity Studio — 全量重测与交付指南（新版基准，覆盖历史评测数据）

> **致队友与执行 Agent 的核心指令（必读）：**
> 1. **必须先拉取 `main` 分支最新代码**，再清理旧输出并从头重测**全部内容（含自动化指标、图集、离线序列视频以及人工交互录屏 `interactive_demo.mp4`）**，最终结果直接**覆盖**之前的评测目录。
>    - 本轮相对上次（`c7a973a`）的关键更新：
>      - Kerr 远距弱场入口跳步优化（消除远距 `FP32` 噪点）与 Kerr 方位角基底代数化修复（消除远距靠近坐标轴时的左侧畸变瓣）；
>      - Morris-Thorne 虫洞远距弱场步长缩放与解析渐近出射角修复（消除 `185M` 外天球接缝断层）；
>      - 正式引入两张 4K HDR 星空贴图（`assets/universe_a.hdr` 与 `assets/universe_b.hdr`）；
>      - 交互默认参数调整：`Celestial Grid = 0.05`、`FOV = 90°`、`Rotation Speed = 3.0x`。
> 2. **全部基准测试、数值验证、图像/HDR 导出与视频序列，必须严格使用 Desktop 桌面端可执行程序（`relativity_studio` / `relativity_studio.exe`）运行！严禁使用网页版（`web/index.html`）跑分或出图。**
> 3. **硬件与环境要求：**
>    - 使用 **NVIDIA GeForce RTX 5060 Laptop GPU**，**务必插电 + 切换高性能电源模式 + 关闭 V-Sync**。
>    - 若在 **WSL2 / WSLg** 中运行，需确认输出分辨率严格为 `960x540` 与 `1920x1080`，严禁因 2x DPI 缩放导致误测成 `3840x2160`（脚本已内置分辨率审计）。

---

## 一、第一步：拉取最新 `main` 代码并清理旧数据

```bash
git fetch origin
git checkout main
git pull origin main
git log -1 --oneline
git status
```
确认 `git status` 干净且包含最新提交（含 `FOV=90°`、`Rotation Speed=3.0x` 与前述物理修复）。

> **覆盖旧数据提示：** 为避免旧图表、旧序列帧或旧视频混入本轮交付物，执行评测前建议先清空 `exports/`（以及你本地保存旧评测的 `Project_final_eval/`），确保所有文件均为本轮最新代码全新生成：
> ```bash
> rm -rf exports/*
> ```

---

## 二、第二步：一键全自动重测（基准数据、图表、M1–M5 检验与离线视频）

仓库已内置全自动评测脚本 [scripts/run_final_eval.py](scripts/run_final_eval.py)，可直接一次性重新生成全部基准数据、消融 CSV、论文图表、HTML 报告、1080p 静帧与两个离线 MP4 视频序列：

```bash
# 最终交付画质（推荐：每段离线序列 120 帧 / 32 SPP @ 1280x720）
python3 scripts/run_final_eval.py --seq-frames 120 --seq-spp 32
```

> Windows PowerShell 同样可直接运行 `python scripts\run_final_eval.py --seq-frames 120 --seq-spp 32`。

该脚本会自动完成并审计以下全部项目（如需分步排查，可参见 `scripts/run_final_eval.py` 中的等价命令）：
1. **Desktop Release 编译 + 可选 CUDA 编译核验**（`build_cuda.sh`）。
2. **CPU 软渲染 (`llvmpipe`) vs RTX 5060 GPU `--smoke-test` 加速比对比**（输出 `exports/smoke_test.png`, `smoke_test.hdr` 与 `logs/smoke_*.log`）。
3. **Desktop `--verify`（M1–M5 全量数值回归与性能消融）**：
   - **M1**：相机 Orbit / Free-Flight 6-DOF、HDR 星空与 ACES 色调映射、离线多帧累积收敛性、1080p/540p 帧率基准；
   - **M2**：Schwarzschild 光子球 / 临界碰撞参数数值精度、RK4 vs Cash-Karp 求解器对比（`m2_solver_comparison.csv`）、Wormhole 喉道阈值与双侧 4K HDR 天球（已使用新的 `assets/universe_b.hdr`）连通图；
   - **M3**：Kerr `a=0` 退化、`a=0.99` 守恒量残差（`m3_kerr_invariants.csv`）、D 形阴影不对称性、$g^4$ 相对论多普勒聚束、512-LUT vs 32-bin CIE 1931 光谱、运动观察者相对论光行差；
   - **M4**：3D 体积盘薄盘极限收敛、光学厚自遮挡、**4 阶段 1080p 加速消融**（`m4_ablation.csv`，已纳入 Kerr 入口 `leapfrogToStrongField` 优化）、Keplerian 旋转与 Occupancy Grid 长时一致性、质量标度不变性；
   - **M5**：ACES 高光对比与物理 Bloom 耗时（`m5_bloom_perf.csv`）、序列预览拼接图（`m5_sequence_contact_sheet.png`）。
4. **图表与自包含交互 HTML 报告**：`fig1_solver_ablation.{png,svg}`、`fig2_accel_ablation_1080p.{png,svg}`、`fig3_metrics_showcase_collage.png`、`fig4_diagnostics_collage.png`、`exports/index.html`、`exports/final_eval_bundle/EVAL_SUMMARY.md`。
5. **1080p Showcase 静帧与 720p 离线视频序列**：
   - `exports/showcase_kerr_1080p.png`、`exports/showcase_kerr_1080p.hdr`
   - `exports/demo_kerr.mp4`、`exports/demo_wormhole.mp4`

---

## 三、第三步：手动重录 1080p 实时交互视频（重要：隐藏 UI 界面！）

由于上次录屏时左侧 ImGui 面板长期展开，**几乎遮挡了画面左侧 1/3 的空间（直接挡住一部分旋转吸积盘与强引力透镜星空）**，本轮必须重录一份干净的 `exports/interactive_demo.mp4`（**1920x1080、30–60 秒、关闭 V-Sync**）：

### 录屏核心规范（务必严格遵守）
1. **全程默认按 `F1` 隐藏 UI 界面！**
   - 启动桌面端 `./build/relativity_studio`（Windows 为 `.\build\Release\relativity_studio.exe`），先调整窗口为 `1920x1080`、取消勾选 `V-Sync`、确认参数（`FOV=90°`、`Rotation Speed=3.0x`、`Celestial Grid=0.05`），然后**立刻按 `F1` 折叠/隐藏全部 UI** 再开始正式演示。
2. **仅在需要调节参数或切换模式时短按 `F1` 调出 UI，改完立刻再按 `F1` 隐藏：**
   - **第 1 段（纯享实时渲染开场，约 8–10 秒，UI 保持隐藏）**：展示默认 Kerr 黑洞 + 3D 体积旋转吸积盘（`3.0x` 明显动态光流）+ 新 `universe_a.hdr` 4K 星空 + `0.05` 淡网格；使用鼠标左键平滑拖拽旋转、滚轮拉近/拉远（含 `>22M` 远距观察以展示无畸变）、`WASD` 轻微漫游，全程无任何面板遮挡。
   - **第 2 段（实时调参展示，约 8–12 秒）**：按 `F1` 展开 UI（或仅展开所需子栏），在 **Balanced (0.75x)** 或 **Ultra (1.0x)** 下依次拖动 `Spin (a/M)`（如拖到 `0.99` 看 D 形阴影边界）、`Disk Density` / `Peak Temp`，**调完关键步骤后可再次按 `F1` 隐藏 UI 观察 2–3 秒纯画面效果**。
   - **第 3 段（诊断视图切换，约 6–8 秒）**：通过 UI 将 `Diagnostic View` 切换为 `Step-count Heatmap`、`g-Factor Redshift Map`，**建议切换后按 `F1` 隐藏 UI 展示整屏可视化图 2 秒**，再切回 `Beauty`。
   - **第 4 段（Morris-Thorne 虫洞双宇宙穿越，约 8–10 秒）**：切换 `Metric` 为 `Morris-Thorne Wormhole`，**按 `F1` 隐藏 UI**，拖拽绕喉道旋转与拉远拉近（展示 `universe_a.hdr` 与 `universe_b.hdr` 双侧 4K 星空连通且远距离无断层）。
   - 若担心无法确认实时帧率，**只需要在片头/调参展开 UI 时让左上角 `FPS / GPU ms` 清晰出镜几秒即可**，其余观赏/运镜阶段全程按 `F1` 保持全屏无遮挡。

---

## 四、异常排查硬门槛（任一不通过必须重测）

1. **禁止软件渲染冒充 GPU**：`EVAL_SUMMARY.md` 与 `verify.log` 中 `GPU:` 行必须为独立显卡（RTX 5060），不能出现 `llvmpipe` / `SwiftShader`。
2. **严防 DPI 缩放导致分辨率翻倍**：`[BENCH]` 日志分辨率必须严格为 `960x540` 与 `1920x1080`，不能出现 `3840x2160`。
3. **M2 自适应步长耗时单调性校验**：`CashKarp_tol3e-5` 不应出现步数更高但耗时显著低于 `tol2e-4` 的严重倒挂；如出现倒挂或 `--smoke-test > 30 ms`，请插电+高性能模式+关闭后台高负载后重测。
4. **`fig4_diagnostics_collage.png` 不允许出现 `[Missing]` 占位空框**。
5. **检查 `interactive_demo.mp4`**：回放确认主要运镜演示段落 UI 已通过 `F1` 隐藏，未长期遮挡左侧 1/3 画面。

---

## 五、打包回传清单（直接覆盖旧包）

> **注意：不要将 `exports/` 下的视频与大量图片 commit 到 git 仓库。**

全部重测完成后，删除旧评测包并打包回传以下全新生成的内容：
1. `exports/final_eval_bundle/`（含最新 `EVAL_SUMMARY.md`、`env_info.json`、`logs/`、`data/`、`figures/`）
2. `exports/smoke_test.png`, `exports/smoke_test.hdr`, `exports/showcase_kerr_1080p.png`, `exports/showcase_kerr_1080p.hdr`
3. `exports/verify_m1/` .. `exports/verify_m5/` 与 `exports/verify_all/`
4. `exports/index.html`
5. `exports/demo_kerr.mp4`, `exports/demo_wormhole.mp4`, `exports/interactive_demo.mp4`（已隐藏 UI 版）
