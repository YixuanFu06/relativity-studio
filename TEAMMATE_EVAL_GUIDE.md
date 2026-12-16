# Relativity Studio — 最终全量评测与交付指南（Desktop 桌面版基准）

> **致队友与执行 Agent 的核心指令（必读）：**
> 1. **必须先拉取 `dev` 分支最新 commit** 再进行编译与评测（本轮修复了桌面端与网页端的 3D 体积吸积盘密度/透射率对齐、旋转条纹稳定性、Bloom 参数调优、临界碰撞参数光子环锯齿、以及新增全自动序列导出 CLI 接口）。
> 2. **全部基准测试、数值验证、图像导出、HDR 导出与离线视频序列，必须严格使用 Desktop 桌面端可执行程序（`relativity_studio` / `relativity_studio.exe`）运行！绝对禁止使用网页版（`web/index.html`）跑分或出图。**
>    - `web/index.html` 仅是用于轻量级课堂预览/对照的 JS/WebGL2 原型，不包含 M1–M5 数值回归套件、CIE 1931 黑体直接光谱积分、`.hdr` 导出、离线多帧序列累积与硬件 `GL_TIMESTAMP` Kernel 计时。
> 3. **硬件与环境要求（规避前两轮测试失误）：**
>    - 使用 **NVIDIA GeForce RTX 5060 Laptop GPU**，**务必插电 + Windows/系统切换至高性能电源模式 + 关闭 V-Sync**。
>    - 若在 **WSL2 / WSLg** 中运行，需确认输出分辨率严格为 `960x540` 与 `1920x1080`，严禁因 WSLg 2x DPI 缩放导致误测成 `3840x2160`（自动化脚本已内置分辨率审计拦截）。

---

## 一、第一步：拉取最新代码并一键执行全自动评测

### 1. 拉取 `dev` 最新提交
```bash
git fetch origin
git checkout dev
git pull origin dev
git log -1 --oneline
git status
```
确认工作区干净且位于最新的 `dev` 提交之后再继续。

### 2. 一键全自动运行（强烈推荐）
仓库已内置全自动评测脚本 [scripts/run_final_eval.py](scripts/run_final_eval.py) 与新的 CLI 接口（`--export-sequences`），可以一次性完成**桌面端 Release 编译、CUDA 编译核验、CPU vs GPU 加速比对比、M1–M5 全套数值验证、论文图表与嵌入式 HTML 报告生成、1080p Showcase 静态 PNG/HDR 导出、720p Kerr/Wormhole 离线视频序列渲染与 MP4 编码、以及日志/分辨率/指标自动审计**：

```bash
# 标准全流程（推荐用于快速核验，序列默认 90 帧 / 16 SPP @ 1280x720）
python3 scripts/run_final_eval.py

# 最终高画质交付版本（120 帧 / 32 SPP @ 1280x720，耗时稍长但画质最纯净）
python3 scripts/run_final_eval.py --seq-frames 120 --seq-spp 32
```

> **Windows Native PowerShell 同样适用：** 使用 `python scripts\run_final_eval.py` 即可（仅会跳过 Linux 专用的 `LIBGL_ALWAYS_SOFTWARE=1` 软渲染对照与 `build_cuda.sh` bash 检查）。

### 3. 自动化脚本覆盖内容与分步等价命令（供参考/排查）
若需要单独重跑某一环节，可使用以下命令（注意：**全部调用桌面端可执行文件**）：

1. **桌面端编译 + 可选 CUDA 编译检查**
   ```bash
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --config Release --parallel
   # 仅在 Linux/WSL + nvcc 存在时核验 relativity_cuda.cu 可正常编译（非主基准后端）：
   bash scripts/build_cuda.sh
   ```
2. **CPU 软渲染 (`llvmpipe`) vs GPU `--smoke-test` 硬件加速对比（Linux/WSL）**
   ```bash
   LIBGL_ALWAYS_SOFTWARE=1 ./build/relativity_studio --smoke-test
   ./build/relativity_studio --smoke-test
   ```
   - 核查 GPU 名称确认为 `RTX 5060`（而非 `llvmpipe` / `Microsoft Basic Render Driver`），且 GPU 单帧调度耗时正常（插电高性能模式下通常 `< 15 ms`，绝不能因电池节能拖慢至 `> 30 ms`）。
3. **Desktop `--verify`（M1–M5 全量数值验证与消融测速）**
   ```bash
   ./build/relativity_studio --verify | tee exports/final_eval_bundle/logs/verify.log
   ```
4. **图表与嵌入式 HTML 报告生成**
   ```bash
   python3 scripts/generate_report_figures.py
   python3 scripts/generate_html_report.py --embed
   ```
5. **全自动离线高画质序列与 1080p Showcase Stills 导出（无需手动点 GUI）**
   ```bash
   ./build/relativity_studio --export-sequences --seq-preset all --seq-frames 120 --seq-spp 32 --seq-width 1280 --seq-height 720
   ffmpeg -y -framerate 30 -i exports/seq_kerr/frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 exports/demo_kerr.mp4
   ffmpeg -y -framerate 30 -i exports/seq_wormhole/frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 exports/demo_wormhole.mp4
   ```

---

## 二、异常排查硬门槛（避免历史评测坑）

`run_final_eval.py` 会在结尾生成 `exports/final_eval_bundle/EVAL_SUMMARY.md` 并执行自动体检，以下任一项不通过均视为**数据无效，必须排查并重测**：

1. **禁止软件渲染冒充 GPU：** 日志 `GPU:` 行必须为真实独立显卡（NVIDIA GeForce RTX 5060），不能为 `llvmpipe` / `SwiftShader`。
2. **严防 WSLg 2x DPI 分辨率翻倍：** 日志 `[BENCH]` 行中的分辨率必须严格是 `960x540` 与 `1920x1080`。如果出现 `3840x2160`，说明窗口/DPI 缩放异常导致 4K 渲染，必须排查重测。
3. **M2 自适应步长耗时单调性校验：** 检查 `exports/verify_m2/m2_solver_comparison.csv`，`CashKarp_tol3e-5` 的平均步数高于 `CashKarp_tol2e-4`，正常稳定 GPU 计时下其 `KernelMs` 不应出现明显的倒挂（即步数少却显著更慢）；如出现倒挂或 `--smoke-test > 30 ms`，请关闭 WSLg 后台重负载、确保笔记本插电并处于最高性能模式后重测。
4. **`fig4_diagnostics_collage.png` 不允许出现 `[Missing]` 占位空框：** 必须完整包含 M4 Stage 1/3 热力图与 M3 `m3_kerr_a099_gfactor.png`、`m3_aberration_beta09.png` 共 4 张非空子图。

---

## 三、完整评分标准与交付物验收清单（对齐 Grading Sheet）

### A. 自动化生成的核心文件与数值门槛

| 模块 / 对应评分项 | 交付产物路径（均位于 `exports/` 下） | 数值与视觉验收标准 |
| :--- | :--- | :--- |
| **硬件基准与烟雾测试** | `smoke_test.png`, `smoke_test.hdr`<br>`final_eval_bundle/logs/smoke_gpu.log`<br>`final_eval_bundle/logs/smoke_cpu.log` | RTX 5060 GPU 与 `llvmpipe` CPU 同口径对比；验证 HDR `maxRadiance > 1.0` 及百倍级硬件加速比；确认 `env_info.json` 含最新 `dev` commit。 |
| **M1: 相机、HDR 天球与离线累积**<br>*(Basic: 6-DOF, HDR Skybox, ACES, Offline Accum)* | `verify_m1/m1_linear_clamped.png`<br>`verify_m1/m1_aces_filmic.png`<br>`verify_m1/m1_1spp.png`, `m1_16spp.png`, `m1_64spp.png`<br>`showcase_kerr_1080p.png`, `showcase_kerr_1080p.hdr` | 1. Orbit `W`/滚轮缩放与 Free-Flight 6-DOF 均有效；<br>2. ACES 相比线性截断保留明显高光细节；<br>3. 离线累积收敛：`RMS(1->16) > RMS(16->64)`；<br>4. 报告 1080p Kernel (ms) 与端到端 Viewport FPS。 |
| **M2: 时空度规与自适应求解器**<br>*(Basic Schwarzschild RK4 + 2pt Cash-Karp + 2pt Wormhole)* | `verify_m2/m2_schwarzschild_beauty.png`<br>`verify_m2/m2_wormhole_beauty.png`<br>`verify_m2/m2_schwarzschild_heatmap_rk4.png`<br>`verify_m2/m2_schwarzschild_heatmap_rkf45.png`<br>`verify_m2/m2_solver_comparison.csv` | 1. 施瓦西光子球 $r_{\text{ph}}=3M$ 与临界碰撞参数 $b_c=3\sqrt{3}M$ 理论吻合；<br>2. 零测地线约束残差受控，虫洞喉道半径 $b_0$ 处穿越/反射双侧天球清晰连通；<br>3. Cash-Karp 相比同精度定步长 RK4 显著减少平均步数，热力图清晰体现“近视界加密、弱场稀疏”。 |
| **M3: Kerr、辐射传输、光谱与光行差**<br>*(3pt Kerr + 3pt $g^4$ + 2pt Spectral + 2pt Aberration)* | `verify_m3/m3_kerr_a099_beauty.png`<br>`verify_m3/m3_kerr_a099_gfactor.png`<br>`verify_m3/m3_spectral_swatch.png`<br>`verify_m3/m3_aberration_beta09.png`<br>`verify_m3/m3_kerr_invariants.csv` | 1. Kerr $a=0$ 退化测试与 Schwarzschild 一致（`PSNR >= 40 dB`）；<br>2. CPU 参考积分器守恒量漂移 `< 1e-4`；<br>3. $a/M=0.99$ 呈现明显 D 形非对称阴影及顺行多普勒增亮；<br>4. 光谱 LUT 与连续 CIE 1931 积分一致（`PSNR >= 45 dB`）；<br>5. $\beta=0.9c$ 前向聚光（Headlight）与频移符合狭义相对论公式。 |
| **M4: 3D 体积吸积盘与加速消融**<br>*(2pt Volumetric + 2pt Leapfrog/OccGrid + 动态旋转)* | `verify_m4/m4_kerr_vol_beauty.png`<br>`verify_m4/m4_vol_optically_thin.png`<br>`verify_m4/m4_vol_optically_thick.png`<br>`verify_m4/m4_ablation_heatmap_stage1.png`<br>`verify_m4/m4_ablation_heatmap_stage3.png`<br>`verify_m4/m4_ablation.csv` | 1. $H \to 0$ 收敛于解析薄盘；光学厚自遮挡明显；<br>2. 4 阶段消融（Baseline -> +EarlyTerm -> +Leapfrog -> +OccGrid）平均步数严格单调下降；<br>3. Stage 3 1080p 无损检验 `PSNR >= 40 dB`（目标 `>= 45 dB`），加速比达标且实时 1080p 满足流畅基准；<br>4. 动态旋转在长时演化下与 Occupancy Grid 保持一致性（`PSNR >= 40 dB`）且质量标度不变（`PSNR >= 45 dB`）。 |
| **M5: HDR/Bloom 与离线视频序列**<br>*(Basic ACES + 2pt Bloom + 离线序列模式)* | `verify_m5/m5_bloom_triptych.png`<br>`verify_m5/m5_aces_bloom.png`<br>`verify_m5/m5_bloom_perf.csv`<br>`verify_m5/m5_sequence_contact_sheet.png`<br>`demo_kerr.mp4`, `demo_wormhole.mp4` | 1. Triptych 显示 ACES 高光防截断及 Bloom 光子环泛光，同时阴影核心保持暗黑（`< 0.10`）；<br>2. 1080p Bloom GPU 额外耗时 `< 15.0 ms`；<br>3. `demo_kerr.mp4`（90–120 帧, 16–32 SPP, 1280x720）呈现连续旋转 3D 体积吸积盘与光晕；`demo_wormhole.mp4` 呈现流畅虫洞穿越。 |
| **报告图表与交互汇总页** | `verify_all/fig1_solver_ablation.{png,svg}`<br>`verify_all/fig2_accel_ablation_1080p.{png,svg}`<br>`verify_all/fig3_metrics_showcase_collage.png`<br>`verify_all/fig4_diagnostics_collage.png`<br>`index.html`<br>`final_eval_bundle/EVAL_SUMMARY.md` | 4 张报告图全部完整无空缺、无 `[Missing]`；自包含 HTML 可离线在浏览器打开展示全部图表与指标。 |

---

### B. 唯一需要人工操作的项目：1080p 实时交互录屏 (`exports/interactive_demo.mp4`)

由于需要验证交互手感和 ImGui 控件无卡顿实时响应，请手动启动**桌面端程序**录制一段 **1920x1080、30–60 秒、关闭 V-Sync** 的实机操作视频（使用 OBS / Xbox Game Bar / 屏幕录制工具保存为 `exports/interactive_demo.mp4`）：

1. 启动桌面端主程序：
   ```bash
   ./build/relativity_studio
   ```
   （Windows 为 `.\build\Release\relativity_studio.exe`）
2. 将窗口调整为 `1920x1080`（可展开 `Export, Offline Accum & Verification` 点击 `1920x1080` 按钮，并确认 `V-Sync` 未勾选）。
3. 录屏内容建议涵盖（全程观察左上角 `FPS` 与 `GPU ms` 指标，确认在 RTX 5060 实时档下满足 `>= 30 FPS`）：
   - 展示默认启动的 **Kerr 3D 体积旋转吸积盘 + Bloom 光子环**，鼠标左键轨道拖拽旋转、滚轮缩放、WASD 飞行；
   - 在 **Balanced (0.75x)** 或 **Ultra (1.0x)** 下实时拖动 `Black Hole Mass`、`Spin (a/M)`、`Peak Temp`、`Disk Density`，展示无卡顿实时响应与旋转光流；
   - 切换 `Diagnostic View`：`Beauty` -> `Step-count Heatmap` -> `g-Factor Redshift Map` -> `Beauty`；
   - 切换 `Metric` 至 `Morris-Thorne Wormhole`，拖拽观察虫洞喉道双侧宇宙连通；
   - 按 `F1` 隐藏 UI 展示纯净全屏实时渲染。

---

## 四、打包与回传说明

> **注意：不要把 `exports/` 下的大量图片/视频二进制 commit 到 git 仓库（`.gitignore` 已忽略 `exports/` 和 `*.mp4`）。**

评测完成后，请打包回传以下目录与文件（如果某几项过大，可分别打包 `verify` + `bundle` 与视频文件）：
1. `exports/final_eval_bundle/`（含 `EVAL_SUMMARY.md`、`env_info.json`、`logs/`、`data/`、`figures/`）
2. `exports/smoke_test.png`, `exports/smoke_test.hdr`, `exports/showcase_kerr_1080p.png`, `exports/showcase_kerr_1080p.hdr`
3. `exports/verify_m1/` .. `exports/verify_m5/` 与 `exports/verify_all/`
4. `exports/index.html`
5. `exports/demo_kerr.mp4`, `exports/demo_wormhole.mp4`, `exports/interactive_demo.mp4`
