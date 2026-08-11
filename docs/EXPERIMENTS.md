# YOLO26n / VisDrone 端侧部署实验记录

从训练好的 `.pt` 出发,逐级转换到 ONNX 和 TensorRT,每一级都测精度、延迟、体积、内存。

**当前进度:** 编译优化链路(ONNX / TensorRT FP32)已完成且**精度零损失**;INT8 PTQ 已完成,见 §4.6。

---

## 1. 实验环境

| 项 | 值 |
|---|---|
| GPU | GTX 1080 Ti(Pascal,**sm_61**,11 GB) |
| CPU | Intel Core i7-7800X @ 3.50 GHz |
| 驱动 | 560.94 |
| Python | 3.8.19 |
| PyTorch | 2.3.1 + cu118 |
| ultralytics | 8.4.102(源码 checkout) |
| onnx / onnxruntime-gpu | 1.17.0 / **1.18.1** |
| TensorRT | **8.6.1** |

两处版本被硬件锁死,不是随便选的:

- **TensorRT 只能用 8.6.x。** TRT 10/11 已放弃 sm_61,建引擎时直接报 `Unsupported SM: 0x601`([NVIDIA/TensorRT#3826](https://github.com/NVIDIA/TensorRT/issues/3826))。而 NVIDIA 的 wheel 源上没有任何 8.x 的 Windows 包,只能走官方 ZIP。
- **onnxruntime-gpu 只能用 1.18.1。** 1.19+ 编译时链的是 CUDA 12,本机是 CUDA 11.8。装错不会报错,会**静默回退到 CPU** —— 延迟数据全废且看不出来。

---

## 2. 模型与数据

**模型:** YOLO26n,VisDrone 训练 30 epoch,imgsz 640。

| | 参数量 | GFLOPs |
|---|---|---|
| 未融合 | 2,570,000 | 6.1 |
| **融合后**(Conv+BN 合并) | **2,376,786** | **5.2** |

> 表里报的是**融合后**的数字。`val()` 和 ONNX 导出都会自动做融合,所以这才是实际推理的规模。报未融合数字会虚高 8%。

**数据:** VisDrone val,548 张图,10 个类别。

---

## 3. 测量方法(先读这节,否则下面的表不可比)

### 3.1 `rect=False` 必须两边都锁死

`model.val()` 默认 `rect=True`(`engine/model.py:616`),即把每个 batch 缩放到一个**贴合的矩形**(约 640×384),留白很少。但 `engine/validator.py:214` 对**任何静态形状的导出模型强制 `rect=False`**,即把每张图填充到完整的 640×640。

两边的**预处理几何完全不同**,mAP 自然对不上。第一次做对比时就是这样得到 0.2639(PyTorch)vs 0.2656(ONNX)的假差异,并且很容易被误读成「导出掉点了」。

**本文所有数据统一 `rect=False`。基准 mAP50 因此从 0.2639 修正为 0.2656。**

> 这条值得单独记:`dynamic=False` 不只是「对量化友好」,它会**连带改变预处理**。拿一个 `rect=True` 的基准去比,会把预处理差异错误地算到导出头上。

### 3.2 batch=1

端侧推理就是 batch=1。batch=16 会摊薄框架开销,让 PyTorch 显得比实际部署时快得多(见 4.2 的对比)。

### 3.3 端到端延迟,不只报推理

量化只压缩推理那一项。只报推理会高估加速比。所有表都给 preprocess / inference / postprocess 三项和总和。

### 3.4 每次都确认后端真的换了

日志头必须出现对应的行,否则数据无效:

| 后端 | 日志特征 |
|---|---|
| PyTorch | `torch-2.3.1 <device>` + `YOLO26n summary (fused)` |
| ONNX | `Loading ....onnx for ONNX Runtime inference` + `Using ONNX Runtime <ver> with <Provider>` |
| TensorRT | `Loading ....engine for TensorRT inference` + `Loaded engine size` |

**这条是有教训的:** 曾经因为 `val_visdrone.py` 里误写成 `YOLO(WEIGHTS)`(模块常量)而不是 `YOLO(weights)`(函数参数),两次「ONNX」验证实际都加载了 `best.pt`。mAP 完全一致,因为它本来就是同一个模型跑了两遍。**指标吻合不能证明后端切换成功,只有日志能。**

### 3.5 延迟必须背靠背测,而且要用 `profile_engine.py`

**这条是补记的,而且推翻过一次结论。** 4.2 表里的数字是各配置分开测的,中间隔了十几个小时。后来发现这样的数据不可比:

| 同一个 INT8 引擎 | 测得的 inference |
|---|---|
| 单独跑(15:33) | 6.92 ms |
| 三个引擎背靠背跑(15:41,排第 3) | 4.07 ms |
| `profile_engine.py`,预热 20 次 + 200 次平均 | **3.39 ms** |

同一个文件,三个数,最大差 2 倍。原因是 **GTX 1080 Ti 空载时是 734 MHz,满频 1949 MHz**,而一次 548 张的验证只跑 12 秒——冷启动时 GPU 根本没升到满频,前半程都在低频上测。

三条纪律:

1. **要比较的配置必须在同一次会话里连续测完**,不能隔天补测。
2. **顺序用回文设计(A-B-C-C-B-A)**,正反各一次取均值,抵消残余漂移。
3. **纯引擎延迟用 `profile_engine.py`,不要用 `val_visdrone.py`。** 后者混入了数据加载、CPU 预处理和逐图同步,测的是流水线不是引擎。两个都要报,但不能混为一谈。

两次独立回文测量的全部采样(ms),这就是本文档所有延迟数字的来源:

| 引擎 | 第一次会话 | 第二次会话 | 均值 |
|---|---|---|---|
| FP32 | 4.376 / 4.032 | 4.112 / 3.930 | **4.11** |
| INT8 MinMax | 3.516 / 3.536 | 3.819 / 3.246 | **3.53** |
| INT8 Entropy | — | 3.541 / 3.389 | **3.47** |
| INT8(Sigmoid 未修复) | 4.174 / 4.348 | — | **4.26** |

**同一个引擎的单次采样最大差到 3.819 vs 3.246(17.6%)**,而 FP32 与 INT8 的真实差距只有 14.2%。**噪声比信号还大** —— 任何小于 20% 的差异,不做多次采样就不能声称。这也是为什么 4.6 的结论只敢建立在「INT8 层占比 8%→81.6%」这种结构量上,而不是单次延迟读数上:**结构量没有噪声。**

---

## 4. 结果

### 4.1 精度 —— 三个后端完全一致

| 模型 | 后端 | mAP50 | mAP50-95 |
|---|---|---|---|
| `best.pt` | PyTorch fp32 | 0.2656 | 0.1464 |
| `.onnx` | onnxruntime-CUDA fp32 | 0.2656 | 0.1464 |
| `.engine` | **TensorRT fp32** | **0.2656** | **0.1464** |
| `.engine` | TensorRT fp16(见 4.4) | 0.2656 | 0.1464 |

逐类别 mAP50-95 也**十个全部对上**:

| 类别 | mAP50-95 | 类别 | mAP50-95 |
|---|---|---|---|
| pedestrian | 0.1234 | tricycle | 0.0773 |
| people | 0.0770 | awning-tricycle | 0.0469 |
| bicycle | 0.0195 | bus | 0.2160 |
| car | 0.4407 | motor | 0.1137 |
| van | 0.1917 | truck | 0.1577 |

**结论:PyTorch → ONNX → TensorRT FP32 这条链路精度零损失。** 后续 INT8 掉的每一分都可以明确归因到量化本身。

> 单图数值对齐另测过:`check_onnx_parity.py`,12/12 张通过,最大残差 **6.10e-05**。这个值正好是 640 像素坐标量级下的 **1 个 float32 ULP**,即已达到浮点可表示的极限。

### 4.2 延迟(ms/img,548 张平均,全部 `rect=False`)

| 后端 | batch | preprocess | **inference** | postprocess | **端到端** |
|---|---|---|---|---|---|
| PyTorch GPU | 16 | 2.10 | 5.19 | 0.80 | 8.09 |
| PyTorch GPU | 1 | 1.77 | **14.45** | 0.50 | **16.72** |
| onnxruntime-CUDA | 1 | 1.81 | **9.72** | 0.67 | **12.20** |
| **TensorRT FP32** | 1 | 1.63 | **4.99** | 0.58 | **7.21** |
| TensorRT FP16 | 1 | 1.85 | 4.98 | 0.58 | 7.41 |
| onnxruntime-CPU | 1 | 8.96 | 64.01 | 0.29 | 73.26 |

> FP16 那一行的端到端 7.41 vs 7.21 **不是引擎差异**,0.2 ms 全在 preprocess(1.85 vs 1.63)这个 CPU 侧抖动上。推理项 4.98 vs 4.99 才是引擎的真实表现。**报延迟必须说明是哪一项变了**,否则会把 CPU 噪声记成引擎收益。

**三个值得记下的观察:**

**① batch=1 才是端侧的真实条件,而 PyTorch 在这里最吃亏。**
PyTorch 从 batch16 到 batch1,推理从 5.19 涨到 14.45 ms(2.8 倍)。因为它每次前向都要走一遍 Python 逐算子派发,这个固定开销在 batch=16 时被 16 张图摊薄,在 batch=1 时全部暴露。onnxruntime 和 TensorRT 跑的是预编译好的融合图,循环里没有 Python。

**② TensorRT 在最不利条件下赢过 PyTorch 最有利条件。**
TRT 的 batch=1(4.99 ms)快于 PyTorch 的 batch=16(5.19 ms)。**而且精度完全一致** —— 这 2.9 倍加速一分精度都没花。来源是编译,不是量化:

- **算子融合** —— Conv→BN→激活原本三次显存往返,融合后一次读一次写。显存带宽是主要瓶颈。
- **Kernel 自动选型** —— 同一个卷积有几十种实现,TensorRT 在这张卡上实测一遍取最快。这是构建耗时 158.8 s 的原因,也是 `.engine` 不能跨架构复用的原因。
- **内存复用规划** —— 日志 `assign 12 blocks to 307 nodes`:307 个节点只用了 12 块显存。

**③ 预处理和后处理几乎不随后端变化,它们是端到端的地板。**
preprocess 在四个 GPU 配置下是 1.63 / 1.77 / 1.81 / 2.10,postprocess 是 0.50~0.80。这两段是 CPU 上的 letterbox、归一化、格式转换,推理引擎碰不到。

按 Amdahl 定律外推:若 INT8 把推理压到 2.5 ms,端到端 = 1.63 + 2.5 + 0.58 = **4.71 ms**,推理快一倍但端到端只快 35%,而且**预处理会变成最大的单项**。再往下要做的是把预处理搬上 GPU,不是继续压模型。

> **postprocess 只有 0.5~0.8 ms**,这是 YOLO26 `end2end: True`(图内无 NMS)的实测收益。传统 NMS 后处理通常要几毫秒,且延迟随目标数量抖动 —— 在密集小目标的 VisDrone 上尤其明显。

### 4.3 体积

| 产物 | 字节 | MB(十进制) | MiB | 说明 |
|---|---|---|---|---|
| `best.pt` | 5,405,538 | 5.41 | 5.16 | 权重**已是 fp16**(见下) |
| `.onnx` fp32 | 9,765,030 | 9.77 | 9.31 | 导出时转回 fp32 |
| `.engine` fp32 | 13,733,125 | 13.73 | 13.10 | 比 ONNX **更大** |

**两个必须解释清楚的反直觉点:**

**① `best.pt` 只有 5.41 MB,但它不是 fp32 基准。**
ultralytics 的 `strip_optimizer` 保存时调了 `.half()`,checkpoint 里 594 个张量全是 fp16。但 PyTorch 推理时仍然按 fp32 跑。**所以「fp32 基准 10 MB」这种说法是错的**,报体积必须说明测的是哪个产物。

验证:`2,376,786 参数 × 2 字节 = 4.75 MB`,加上非权重的元数据,与 5.41 MB 吻合。fp32 则是 `× 4 = 9.5 MB`,与 ONNX 的 9.77 MB 吻合。

**这条链子完整走一遍是:**

| 阶段 | 精度 | 代码位置 | 是否有损 |
|---|---|---|---|
| 训练 | **FP32 主权重** | `amp: true` 只让前向/反向用 FP16 计算 | — |
| 保存 | FP32 → **FP16** | `utils/torch_utils.py:810` `x["model"].half()` | **有损** |
| `best.pt` 落盘 | FP16 | 5,405,538 字节 | — |
| 加载 | FP16 → **FP32** | `nn/tasks.py:1827` `candidate.float()` | 无损 |
| 推理 / 导出 | FP32 | `engine/exporter.py:781` 再次 `model.float()` | — |

AMP 训练**不会**产出 FP16 权重:权重更新是 `w -= lr * grad`,量级常在 1e-7,而 FP16 只有约 3 位有效数字,`0.15 - 0.0000001` 在 FP16 里仍等于 `0.15` —— 更新会被整个舍入掉,模型学不动。所以 AMP 必须保留 FP32 主权重,只在计算时降精度。

回转到 FP32 是**精确无损**的(FP16 的 1+5+10 位完全塞得进 FP32 的 1+8+23 位),但它**恢复不了保存时丢掉的信息**——如同 JPEG 转存为 PNG,格式无损,内容已经压过。

**因此本文的「FP32 基准」准确说是「FP16 权重加宽到 FP32 后运行」。** 三个后端测的都是同一个模型,0.2656 完全一致,内部一致性不受影响;但后续 INT8 的掉点是**从 FP16 权重起算**的,不是从真正的 FP32 训练输出起算。要拿到严格的 FP32 基准,需要在 `strip_optimizer` 之前取权重,或保存时跳过 `.half()`。

**② FP32 引擎比它的源 ONNX 还大 40%。**
`.engine` 里除了权重,还存了为这张卡选定的 kernel 实现、内存分配计划、融合结果。所以体积那一列**不能只写「量化后变小了」**,得写成 `ONNX fp32 9.77 → engine fp32 13.73 → engine int8 待测` 并解释中间这一跳。

> 单位口径:ultralytics 日志里的 "9.3 MB" / "13.1 MB" 用的是 **MiB**(÷1048576),本表的 MB 列是十进制(÷10⁶)。同一个文件,两套单位差 4.9%,对比表里必须统一。

### 4.4 FP16 实测:在 Pascal 上买不到任何东西,而 TensorRT 自己否决了它

| | FP32 | FP16 | 差异 |
|---|---|---|---|
| 推理 | 4.99 ms | 4.98 ms | 无(噪声内) |
| mAP50 / mAP50-95 | 0.2656 / 0.1464 | 0.2656 / 0.1464 | **零**(10 个类别全部相同到小数点后 4 位) |
| 引擎字节数 | 13,733,125 | 13,729,859 | **−3,266 B(万分之二)** |
| 图节点数 | 307 | 297 | −10 |
| Device Persistent Memory | 929,280 | 716,800 | −212,480 |
| **构建耗时** | 158.8 s | **267.8 s** | **+109 s(+69%)** |

**权重根本没被转成 FP16 —— 文件大小是决定性证据。** 若 2,376,786 个参数每个少 2 字节,引擎应缩小约 4.7 MB;实测只小了 3,266 字节,那是图结构的差异(少 10 个节点),不是权重。

原因在 `engine.py:407` 的语义:

```python
config.set_flag(trt.BuilderFlag.FP16)
```

`set_flag` 是「**允许**使用 FP16」,不是「必须使用」。TensorRT 对每一层把 FP32 和 FP16 两种 kernel 各计时一遍,取快的那个。GP102 的 FP16 吞吐是 FP32 的 1/64,于是几乎每层都判定 FP32 更快。**多出的 109 秒,花在测量并否决 FP16 方案上。**

> 结论要说准:不是「FP16 更慢」,而是「**FP16 不会被采用**」。慢是执行阶段的结果,这里在选型阶段就被否决了。TensorRT 没有因为传了参数就建出一个慢 60 倍的引擎。

**构建日志里的第三种 FP16 损失模式:**

```
- 77 weights are affected by this issue: Detected subnormal FP16 values.
```

| 损失模式 | 触发条件 | 后果 |
|---|---|---|
| 精度不足 | 始终存在 | 相对误差 ≤ 2⁻¹¹ = 0.0488% |
| 上溢 | 权重 > 65504 | 变成 `inf`,`trainer.py:689` 专门用 `nan_to_num_` 防这个 |
| **下溢(本次触发)** | 权重 < 2⁻¹⁴ ≈ 6.10e-5 | 落入非规格化区,有效位数骤降,部分硬件直接冲刷为 0 |

**这 77 个权重是 INT8 掉点的头号嫌疑人。** 以某层范围 `[-2, 2]`、量化步长 0.0157 计,一个 6e-5 的权重会被**直接量化成 0**,那条连接彻底消失。FP16 只是让它变得不精确,INT8 会让它不存在。

**结论:** 在 GTX 1080 Ti(Pascal sm_61)上实测 FP16 引擎无任何加速,TensorRT 的逐层 kernel 选型主动放弃了 FP16 路径,代价是构建时间增加 69%。同一模型在 Turing 及以后的架构(有 Tensor Core)上结论相反。**量化方案必须按目标硬件实测选择,不能照搬教程。**

### 4.5 内存(仅 TensorRT 可测)

构建期日志:

| 项 | 字节 |
|---|---|
| Total Activation Memory | 17,856,000(17.86 MB) |
| Total Device Persistent Memory | 929,280 |
| Total Scratch Memory | 1,008,128 |

运行期(反序列化 + 创建 context):

```
Loaded engine size: 13 MiB
engine deserialization:      GPU +12 MiB
IExecutionContext creation:  GPU +18 MiB
                             ─────────────
                             GPU 30 MiB
```

**决定模型能不能塞进端侧设备的是峰值内存 = 权重 + 激活 + 工作区,不是模型文件大小。** PyTorch 不会告诉你这三个数,TensorRT 会 —— 这本身就是工具链成熟度的差别。

### 4.6 INT8 —— ultralytics 的一行匹配把整个量化废掉了

这是本项目**信息量最大的一个结果**,过程完整记在 5.7。

按 ultralytics 默认路径导出的 INT8 引擎,和 FP32 一样快,等于白做。改一个匹配条件之后,同样的校准 scale(直接复用缓存,**唯一变量就是这个条件**)得到 −18.6% 的加速。

| | FP32 | INT8(ultralytics 原版) | **INT8(修复后)** |
|---|---|---|---|
| 跑 INT8 的层 | — | 28 / 350(**8.0%**) | **200 / 245(81.6%)** |
| Reformat 格式转换层 | — | 114(32.6%) | **9(3.7%)** |
| **纯 GPU 推理**(`profile_engine.py`,回文均值) | 4.11 ms | 4.26 ms | **3.53 ms(−14.2%)** |
| 端到端(`val_visdrone.py`) | 7.52 ms | 7.38 ms | **6.39 ms** |
| 引擎大小 | 13,733,125 | 10,772,611 | **5,700,000 左右** |
| Activation Memory | 17,856,000 | 17,331,200 | **7,667,200** |
| Device Persistent Memory | 929,280 | 1,612,800 | 2,172,416 |
| **mAP50** | 0.2656 | 0.2641 | **0.2437** |
| **mAP50-95** | 0.1464 | 0.1455 | **0.1300** |

**① 原版 INT8 的「几乎不掉点」不是成绩,是症状。**
0.2656 → 0.2641 只掉 0.56%,是因为 92% 的网络压根没被量化。逐类别看还有涨有跌(`awning-tricycle` 0.0469→0.0478 涨,`bus` 0.2160→0.2108 跌),是随机数值扰动的特征,不是系统性精度损失。修复后真正量化了 81.6%,mAP50 立刻掉 **8.2%** —— **这才是量化的真实代价。**

**② 3.39 ms 的去向(`profile_engine.py` 逐层实测):**

```
INT8       2.635 ms  (77.8%)   197 层
FP32       0.700 ms  (20.7%)    39 层   ← 天花板在这里
Reformat   0.053 ms  ( 1.6%)     9 层
```

即使 INT8 部分快到 0,也只能到 0.75 ms。**20.7% 的 FP32 残留(attention 的 MatMul/Softmax、上采样、end2end 头)就是这条路的上限。**

**③ Pascal 的 DP4A 只有 1.1–2.7 倍,不是账面的 4 倍。** 同一个卷积在两个引擎里的实测:

| 层 | FP32 | INT8 | 倍数 |
|---|---|---|---|
| `/model.0/conv/Conv` | 0.1159 | 0.0430 | **2.70×** |
| `/model.7/conv/Conv` | 0.0622 | 0.0329 | 1.89× |
| `/model.5/conv/Conv` | 0.0634 | 0.0375 | 1.69× |
| `/model.19/cv1/conv/Conv` | 0.0854 | 0.0629 | 1.36× |
| `/model.20/conv/Conv` | 0.0415 | 0.0370 | 1.12× |

1080 Ti 账面 44 TOPS INT8 / 11.3 TFLOPS FP32 ≈ 4×,实测远达不到。Pascal 的 DP4A 是「顺带支持」,Turing 之后才有 INT8 Tensor Core。**账面算力和实际加速比之间隔着 kernel 实现质量和张量形状。**

**④ 意外发现:量化之后 end2end 检测头反而慢了近一倍。**

```
FP32 引擎:  0.1066 ms   {ForeignNode[/model.23/Reshape_3.../model.23/Concat_6]}
INT8 引擎:  0.2016 ms   ← 同一节点,1.89 倍
```

它现在是整张图**最贵的单层**,占 3.39 ms 的 6%。这一段是 Myelin 编译的 TopK/Gather/Tile 索引逻辑,输入变成量化过的张量之后融合质量下降。主干省下的时间被头部吃回去一部分 —— 这也是 `end2end: True` 那个「省掉 NMS」设计的隐藏账单。

**⑤ 熵校准实测:精度掉一半,是负面结果。**

`engine.py:347` 默认 `MINMAX_CALIBRATION`,只在 DLA 时用 `ENTROPY_CALIBRATION_2`。按常识「MinMax 被离群值拉宽范围,该换熵校准」试了一次,结果相反(校准缓存已删除重算,日志确认 `TRT-8601-EntropyCalibration2`,`keeping 1 Sigmoid layers in FP32` 仍生效):

| | FP32 | **INT8 MinMax** | INT8 Entropy |
|---|---|---|---|
| mAP50 | 0.2656 | **0.2437**(−8.2%) | 0.1350(**−49.2%**) |
| mAP50-95 | 0.1464 | **0.1300**(−11.2%) | 0.0642(−56.1%) |
| 跑 INT8 的层 | — | **200 / 245(81.6%)** | 174 / 261(66.7%) |
| Reformat | — | **9(3.7%)** | 23(8.8%) |
| FP32 卷积残留 | — | **14** | 27 |
| 逐层耗时(回文均值) | 4.02 ms | **3.53 ms** | 3.47 ms |
| 构建耗时 | 158.8 s | 458 s | 599.9 s |

**延迟两者相同(3.53 vs 3.47,在噪声内),所以熵校准在这里纯亏。**

原因:MinMax 取激活值完整范围,熵校准主动**裁掉分布尾部**,用少数离群值换主分布的分辨率。对分类网络通常成立;**但检测网络的尾部往往就是信号** —— 高置信响应、大尺度框坐标回归值都在尾巴上。VisDrone 又是密集小目标,分布本就偏斜。裁掉尾部还有二阶效应:量化范围变窄后更多层的 INT8 收益不划算,TensorRT 把它们退回 FP32(INT8 层 200→174,FP32 耗时 0.68→1.14 ms)。

> **NVIDIA 官方文档推荐 CNN 用 `IInt8EntropyCalibrator2`,MinMax 只推荐给 NLP。实测在这个模型上官方推荐输掉了一半精度。** 厂商建议是统计意义上的,你的模型不是统计量 —— 这正是自建测量台的理由。
>
> ultralytics 在**校准算法**上的默认是对的,错的只是 5.7 那行 Sigmoid 匹配。两个结论都是量出来的,不是读代码读出来的。

切换算法用 `python export_engine.py int8 entropy`。**注意 `engine.py:382` 的校准缓存路径只由 ONNX 文件名决定,不含算法名** —— 换算法不删缓存的话,日志照样打印「熵校准」,实际读的是旧 scale,且无任何报错。`export_engine.py` 的 `use_cache_for()` 因此按算法分开存放缓存。

**⑥ 首层 / 检测头输出卷积保持 FP32 实测:也是负面结果。**

量化的通用做法是把首层(直接吃原始像素)和末层(直接吐框坐标和类别分数)留在高精度。用 `export_engine.py int8 minmax ends` 钉住 `/model.0/conv/conv` + 6 个 `one2one_cv{2,3}.{0,1,2}.2/conv`,日志 `keeping 8 layers in FP32` 确认 7 个卷积全部生效:

| | FP32 | **INT8 `none`** | INT8 `ends` |
|---|---|---|---|
| mAP50 | 0.2656 | **0.2437** | 0.2450(**+0.0013**) |
| mAP50-95 | 0.1464 | **0.1300** | 0.1320(+0.0020) |
| 跑 INT8 的层 | — | **200 / 245(81.6%)** | 186 / 257(72.4%) |
| Reformat | — | **9(3.7%)** | 21(8.2%) |
| 逐层耗时(同一轮回文) | 4.38 ms | **3.81 ms** | 3.93 ms(**+3%**) |
| 引擎大小 | 13,733,125 | **5,702,755** | 5,879,051 |

**mAP50 只涨 0.53%,代价是延迟 +3%、多 12 个格式转换层 —— 不划算,不采用。**

关键在于**它生效了但没用**,这比「没生效」的信息量大得多:说明那 8.2% 的损失**分散在整个网络**,不集中在首末层。YOLO26n 是 nano,通道数本来就少,每层都没有冗余可牺牲 —— 这与大模型量化「掉点集中在少数敏感层、保护几层就能捞回来」的经验**正好相反**。模型规模决定了量化损失的分布形态,不能照搬结论。

**⑦ 剩下 45 个 FP32 层的构成是合理的:**

```
CaskConvolution          14   检测头里的卷积
CaskGemmMatrixMultiply    4   attention 的矩阵乘
CaskSoftMaxV2             2   attention 的 Softmax(本就不可量化)
Resize                    2   上采样
Myelin                    1   end2end 头
NoOp / Reformat / 其他   22
```

对比原版那 322 个 FP32 层 —— 绝大多数是被 5.7 那行匹配**误伤的普通卷积**。

---

## 5. 踩过的坑

按遇到的顺序,每个都是「报错说的和真正的原因不是一回事」。

### 5.1 `import onnx` 报 `WinError 1114`

conda 环境根目录带了 msvcp140/vcruntime140 **14.29**(VS2019),在 DLL 搜索顺序上排在 System32 的 **14.44** 前面,而 onnx 1.17.0 是 VS2022 编译的。

**当时的第一个猜测(libprotobuf.dll 冲突)是错的。** 直接解析 `.pyd` 的导入表,发现它只依赖 CRT / msvcp140 / vcruntime140 / python38.dll,才定位到真因。

修法 `crt_fix.py`:按绝对路径预加载 System32 的新版 CRT。Windows 按**文件名**索引已加载模块,且 CRT 向后兼容,所以后续所有隐式导入都会命中新版。

> **教训:先看依赖表再下结论,别猜着换版本试。**

### 5.2 `import tensorrt` 报 `Could not find nvinfer.dll`

为了不污染系统 PATH,原本只用了 `os.add_dll_directory()`。但 `tensorrt/__init__.py:81` 有个**自己手写的 `find_lib()`,直接遍历 `os.environ["PATH"]` 字符串**,根本不走 Windows 的 DLL 搜索机制,在加载器介入之前就抛异常了。

修法 `trt_env.py`:两个都做 —— `add_dll_directory`(让 `tensorrt.pyd` 和 `nvinfer.dll` 自己的依赖能解析)+ 前插 `os.environ["PATH"]`(喂给那个手写函数)。**`os.environ` 的修改随进程消失,和改系统环境变量是两回事。**

### 5.3 元素级对比误判 ONNX 导出失败

首次数值比对得到 `max|A-B| = 301.7`,看起来导出严重错误。实际是第 94、95 行的置信度近乎相等(0.104111 vs 0.104110),PyTorch 的 `topk` 和 onnxruntime 的 `TopK` **打破平局的规则不同**,把两行换了个位置。

**以 TopK / NMS 结尾的模型没有稳定的行序,元素级 diff 是错误的度量。** 改成先按最近邻配对再比较(`matched_max_diff()`),残差立刻降到 6.10e-05。

### 5.4 容差必须随数值量级缩放

残差 3.05e-05 / 6.10e-05 **恰好是 256~512 / 512~1024 量级下的 1 个 float32 ULP**。对 640 像素的坐标,1e-4 约等于 1.5 ULP。比这更严的阈值,无论导出质量多好都不可能达到。

### 5.5 ultralytics 会在运行中途自动 pip 装包

`check_requirements()` 找的是名字**字面等于** `onnxruntime` 的包,不认 `onnxruntime-gpu`,于是在验证跑到一半时尝试联网安装。它只是因为一个 cp932 解码错误才失败 —— **如果装成功了,两个包共存会直接破坏环境**。

修法:脚本里设 `YOLO_AUTOINSTALL=false`。

### 5.6 环境事实

- **本机没有 CUDA Toolkit**,Windows 版 torch 静态链接了 CUDA,`torch/lib` 里有 cuDNN 但**没有** `cudart64_110.dll` / `cublas64_11.dll`,而 nvinfer.dll 两个都要。
  用 NVIDIA 的 redist 压缩包补(cudart 3 MB + cublas 421 MB),而不是装 3.2 GB 的完整 Toolkit。cuDNN 复用 torch 自带的 8.7(TRT 8.6 官方配 8.9,但能加载),再省 704 MB。**总计 1.75 GB,而非常规做法的 5.2 GB。**
- **非交互 ssh 会话不继承代理**,pip 需要显式 `http_proxy=http://127.0.0.1:7890`。本机 pip 本身是好的。
- 远程执行 Python 打印中文要设 `PYTHONIOENCODING=utf-8`,否则 cp932 报错。

### 5.7 ultralytics 的 Sigmoid 匹配写宽了,把整个 INT8 量化废掉

**本项目最有价值的一个坑。** 结果见 4.6。

`utils/export/engine.py:392` 原本是:

```python
if layer.type == trt.LayerType.ACTIVATION and "sigmoid" in layer.name.lower():
    layer.precision = trt.float32          # 钉死在 FP32
```

意图(见代码注释和 [ultralytics#24668](https://github.com/ultralytics/ultralytics/issues/24668))是保护**检测头输出置信度的那一个** Sigmoid,不让它被压进 256 档。这个意图完全正确。

**但 yolo26n 的 ONNX 图里有 88 个 Sigmoid 节点,这个匹配命中了全部 88 个。**

原因是 ultralytics `Conv` 模块的激活函数是 **SiLU**,而 `SiLU(x) = x · sigmoid(x)`,导出成 ONNX 就是一对 `Sigmoid` + `Mul` 节点,名字形如 `.../act/Sigmoid`:

```
Sigmoid 节点总数: 88
  以 /act/Sigmoid 结尾(SiLU 激活): 87
  真正的置信度 Sigmoid:            1     /model.23/Sigmoid
```

**该钉 1 个,实际钉了 88 个。** 而 SiLU 紧跟在几乎每一个卷积后面,再配合下面几行设的 `OBEY_PRECISION_CONSTRAINTS`(把「建议」变成「必须」),等于在**每个卷积后面强制砌了一堵 FP32 的墙**。TensorRT 连不出任何一片连续的 INT8 区域:

| | 修复前 | 修复后 |
|---|---|---|
| pin 到 FP32 的层 | 88 | **1** |
| 跑 INT8 的层 | 28 / 350 | **200 / 245** |
| Reformat | 114 | **9** |
| 推理 | 4.26 ms | **3.39 ms** |

修法(本地已改,注释里记了原因):

```python
if (
    layer.type == trt.LayerType.ACTIVATION
    and "sigmoid" in layer.name.lower()
    and "/act/" not in layer.name.lower()      # 排除 SiLU 的 sigmoid
):
```

> **教训一:按名字匹配算子是脆的。** 名字是导出器生成的,不是语义。同一个 `Sigmoid` 算子,可能是激活函数,也可能是概率输出 —— 名字里的 `/act/` 才是区分依据,而这个约定没有任何东西保证。
>
> **教训二:量化「几乎不掉点」时,先怀疑量化没生效,而不是庆祝。** 如果不去数 INT8 层占比,只看 mAP 掉了 0.56%,会得出「量化很成功」的完全相反的结论。
>
> **教训三:验证要落到物理量。** 确认改动生效不是靠读代码,是靠把 ONNX 解析成 TRT 网络、实际数匹配了几层(88 → 1),再用 `inspect_engine.py` 数引擎里 INT8 层占比(8.0% → 81.6%)。

---

## 6. 脚本

| 文件 | 用途 |
|---|---|
| `val_visdrone.py` | 统一评测台。`.pt` / `.onnx` / `.engine` 都跑同样三段输出(配置 / 精度 / 延迟),不可比的配置一眼能看出来 |
| `export_onnx.py` | 导 ONNX,opset 作为参数 |
| `check_onnx_parity.py` | 单图数值对齐,行序无关 |
| `export_engine.py` | 建 TensorRT 引擎(fp32 / fp16 / int8) |
| `inspect_engine.py` | 数引擎里**每层跑什么精度** + Reformat 占比。回答「量化到底生效了没有」 |
| `profile_engine.py` | 逐层实测耗时,并按 INT8 / FP32 / Reformat 归类。回答「时间花在哪」 |
| `setup_tensorrt.py` | 下载解压 TensorRT + CUDA redist,断点续传 |
| `crt_fix.py` / `trt_env.py` | 两个 DLL 加载修复,见 5.1 / 5.2 |

`inspect_engine.py` 需要引擎以 `ProfilingVerbosity.DETAILED` 构建 —— `engine.py:312` 只在 INT8 分支设了这个,所以 FP32/FP16 引擎读不到逐层精度(`profile_engine.py` 仍能报耗时,只是全落在「其他」桶里)。

复现:

```bash
python val_visdrone.py                                        # PyTorch GPU b16
python val_visdrone.py runs/detect/yolo26n_e30/weights/best.pt 0 1
python val_visdrone.py export/yolo26n_visdrone_opset_default.onnx 0
python val_visdrone.py export/yolo26n_visdrone_fp32.engine 0 1

python export_engine.py int8                                  # 建 INT8(复用校准缓存则跳过校准)
python inspect_engine.py export/yolo26n_visdrone_int8_f0.08.engine
python profile_engine.py export/yolo26n_visdrone_int8_f0.08.engine 200
```

**延迟对比必须一次跑完,并按 3.5 的回文顺序:**

```bash
for e in fp32 int8_f0.08 int8_f0.08 fp32; do
  python profile_engine.py export/yolo26n_visdrone_$e.engine 200
done
```

---

## 7. 待办

- [x] **INT8 PTQ** —— 见 4.6 / 5.7。修复 Sigmoid 匹配后 −18.6% 推理耗时,代价 mAP50 −8.2%
- [x] **熵校准** —— 试过了,**负面结果**:mAP50 0.2437 → 0.1350,延迟无变化。见 4.6 ⑤。MinMax 保留
- [x] **首层 / 检测头输出卷积保持 FP32** —— 试过了,**负面结果**:mAP50 +0.0013,延迟 +3%。见 4.6 ⑥
- [ ] **把 8.2% 的掉点继续往回捞** —— 三条路试了两条(熵校准、首末层),都不行。剩下:
  - 扩大校准集(`fraction` 0.08 → 0.3,约 1900 张)。最省事,但 4.6 ⑥ 已证明损失是分散的,期望值不高
  - 逐层敏感度分析:一次只让一层退回 FP32,测 mAP,排出「哪些层最不能量化」。245 层 × 每次重建,工作量极大;**当前判断是不做** —— 投入产出比过低,而 4.6 ⑥ 已经间接回答了「损失是否集中」这个问题
  - **结论:INT8 就以 −8.2% mAP / −14.2% 延迟 / −58.5% 体积 收尾**,时间转投路线图 NCNN → Android
- [ ] 4.2 那张延迟表用 3.5 的方法重测一遍 —— 现有数字是分开测的,**只有 4.6 的 INT8 三行是合格的**
- [ ] PyTorch CPU batch=1 在 `rect=False` 下补测(现有的 140.5 ms 是 `rect=True` 时测的,**不能**拿来和 onnxruntime-CPU 的 73.26 ms 比)
- [ ] opset 12 导出并复验(NCNN / RKNN 需要更低的 opset)
- [ ] onnxslim 图简化(卡在 sympy 1.13.1 与 torch 2.3.1 的兼容性判断上)
- [ ] NCNN INT8 → Android 端上机
- [ ] RKNN INT8 → RK3588

### 关于「显式量化(QDQ)」这条路

查过了,**在这个组合下走不通,记录原因免得重复调研**:

`onnxruntime.quantization` 的 `QDQRegistry` 只支持 18 种算子,**其中没有 `Sigmoid`、`Mul`、`Add`、`Concat`**(这些只在 `QOperator` 格式的 `QLinearOpsRegistry` 里)。而 yolo26n 有 88 个 Sigmoid + 93 个 Mul,全是 SiLU 激活。

也就是说:**走 ORT 的 QDQ 路线反而无法量化 SiLU**,只能在卷积前后插 Q/DQ,精度边界会比隐式量化更多。隐式量化 + 修好 Sigmoid 匹配(5.7)在这里是更优解。

QDQ 真正该用的场景是需要**按算子精确控制**量化边界时(例如目标平台某个算子必须留浮点),配合 NVIDIA ModelOpt 而非 ORT。

### 校准集的坑(已在 `export_engine.py` 里规避)

`exporter.py:933` 读校准图用的是 `data[self.args.split or "val"]`,而 `default.yaml:52` 是 `split: val` —— **官方默认拿验证集做 INT8 校准**。

量化参数是照着这批图的激活值分布定的。如果这批图就是后面测 mAP 的图,**报出来的掉点会系统性偏小**,真实部署到没见过的数据上会更差。

`export_engine.py` 显式设 `split="train"`,用训练集校准、验证集评测。
