# YOLO26n × VisDrone —— TensorRT INT8 量化部署实录

把一个训练好的 YOLO26n 逐级转换到 ONNX 和 TensorRT,每一级都测**精度 / 延迟 / 体积 / 显存**,并解释每个数字为什么是这样。

**核心结果**(GTX 1080 Ti,Pascal sm_61,batch=1,640×640):

| | FP32 | INT8(ultralytics 原版) | **INT8(本仓库修复后)** |
|---|---|---|---|
| 跑 INT8 的层 | — | 28 / 350(8.0%) | **200 / 245(81.6%)** |
| Reformat 层 | — | 114(32.6%) | **9(3.7%)** |
| 纯 GPU 推理 | 4.11 ms | 4.26 ms | **3.53 ms(−14.2%)** |
| 引擎大小 | 13,733,125 B | 10,772,611 B | **5,702,755 B(−58.5%)** |
| Activation Memory | 17,856,000 B | 17,331,200 B | **7,667,200 B(−57.1%)** |
| mAP50 | 0.2656 | 0.2641 | **0.2437(−8.2%)** |

> 三列共用同一份校准缓存,**唯一变量是一行匹配条件**。

---

## 这个仓库真正想说的一件事

首次导出的 INT8 引擎和 FP32 一样快,等于白做。逐层核查后定位到 ultralytics 的一个上游缺陷:

它把层名里含 `"sigmoid"` 的层全部钉死 FP32,本意是保护检测头那**一个**置信度 Sigmoid。但 ultralytics 的 `Conv` 用 **SiLU = x·sigmoid(x)**,导出后每个卷积后面都跟一个 `.../act/Sigmoid` —— 于是**本该钉 1 层,实际钉了全部 88 层**。配合 `OBEY_PRECISION_CONSTRAINTS`,等于在每个卷积后插了一道强制 FP32 墙,TensorRT 找不到任何连续可量化区间。

修复就是给匹配条件加一个排除:

```python
is_score_sigmoid = (
    layer.type == trt.LayerType.ACTIVATION and "sigmoid" in name and "/act/" not in name
)
```

完整改动见 [`patches/ultralytics-int8-silu-fix.patch`](patches/ultralytics-int8-silu-fix.patch)。

**最该记住的推论:** 原版「只掉 0.56% mAP」不是成绩,是**症状** —— 92% 的网络压根没被量化。
**精度几乎不掉的时候,要先怀疑量化没发生。**

---

## 怎么知道「量化到底有没有发生」

不能只看 mAP 和秒表。本仓库用两个脚本做审计:

| 脚本 | 回答的问题 |
|---|---|
| [`inspect_engine.py`](inspect_engine.py) | 每层实际跑什么精度、Reformat 占比多少 → **量化生效了没有** |
| [`profile_engine.py`](profile_engine.py) | 逐层实测耗时,按 INT8 / FP32 / Reformat 归类 → **时间花在哪** |

这两个数字是**结构量**,没有测量噪声。所有结论优先建立在它们之上,延迟只作旁证。

---

## 已经排除的路(附原因)

| 尝试 | 结果 | 原因 |
|---|---|---|
| **熵校准** `ENTROPY_CALIBRATION_2` | ❌ mAP50 0.2437 → **0.1350** | 熵校准主动裁掉分布尾部,但**检测网络的尾部就是信号**(高置信响应、大尺度框回归)。NVIDIA 官方推荐 CNN 用熵校准,此处实测输掉一半精度 |
| **首末层保持 FP32** | ❌ mAP50 +0.0013,延迟 **+3%** | **生效了但没用** → 说明 8.2% 的损失**分散在整个网络**。nano 模型每层都没冗余,与大模型量化经验相反。这条也顺带否掉了「逐层敏感度分析」 |
| **QDQ 显式量化**(onnxruntime) | ❌ 走不通 | ORT 的 `QDQRegistry` 只支持 18 种算子,**不含 Sigmoid/Mul/Add/Concat**,而 yolo26n 有 88 Sigmoid + 93 Mul 全是 SiLU。按算子控制应该用 NVIDIA ModelOpt |
| **FP16** | ❌ 在 Pascal 上无收益 | 引擎只小了 3,266 字节(0.02%),**权重根本没转**。`BuilderFlag.FP16` 是**许可**不是**强制**,TRT 逐层比较后全选了 FP32 kernel。GP102 的 FP16 吞吐仅 FP32 的 1/64,这个选择是理性的 —— 同一份代码在 H100 上则会选中 FP16 |

---

## 测量纪律

同一个 INT8 引擎,曾经测出 **6.92 / 4.07 / 3.39 ms** 三个数,只因为测法不同。

根因:1080 Ti 空载 **734 MHz**、boost **1949 MHz**,而一次 548 张的 val 只跑约 12 秒 —— 冷启动测的是**升频过程**,不是模型。

现在的规矩:

1. 要对比的配置**同一次会话背靠背跑完**
2. 用**回文顺序 A-B-C-C-B-A** 取均值,抵消线性漂移
3. 引擎延迟用 `profile_engine.py`(纯 GPU),流水线延迟用 `val_visdrone.py`,**两者绝不混用**
4. 热机后重复测量离散度仍有 8–17% → **小于约 10% 的差异,没有重复测量就不能声称**

---

## 复现步骤

本仓库的脚本设计为**放在 ultralytics 源码 checkout 的根目录**运行(它们 import `ultralytics`,并相互 import)。

```bash
# 1. 取 ultralytics 源码,切到本仓库验证过的那个 commit
git clone https://github.com/ultralytics/ultralytics.git && cd ultralytics
git checkout $(cut -d' ' -f1 ../patches/UPSTREAM_COMMIT.txt)

# 2. 打上 INT8 修复
git apply ../patches/ultralytics-int8-silu-fix.patch

# 3. 把本仓库的脚本复制到根目录
cp ../*.py ../run_train.bat .

# 4. 装 TensorRT(Pascal 只能用 8.6.x,NVIDIA 的 pip 源没有 Windows wheel,需走官方 ZIP)
python setup_tensorrt.py
```

然后:

```bash
python train_visdrone.py                      # 训练基线
python export_onnx.py                         # 导 ONNX(opset 作参数)
python check_onnx_parity.py                   # 单图数值对齐(行序无关)
python export_engine.py int8 minmax none 0.08 # 精度 / 校准算法 / FP32保护预设 / 校准集比例
python inspect_engine.py <engine>             # 逐层精度审计
python profile_engine.py <engine>             # 逐层耗时
python val_visdrone.py <.pt|.onnx|.engine>    # 统一评测台,三种格式同样的输出
```

### 脚本一览

| 文件 | 用途 |
|---|---|
| `train_visdrone.py` / `run_train.bat` | 训练 |
| `val_visdrone.py` | **统一评测台**,`.pt` / `.onnx` / `.engine` 都跑同样三段输出 |
| `export_onnx.py` | 导 ONNX |
| `check_onnx_parity.py` | 单图数值对齐,**行序无关**(TopK 会换行序,元素级比对会误判) |
| `export_engine.py` | 建引擎,四个参数控制精度 / 校准算法 / 保护层 / 校准集比例 |
| `inspect_engine.py` | 逐层精度 + Reformat 占比 |
| `profile_engine.py` | 逐层耗时归类 |
| `setup_tensorrt.py` | 下载解压 TensorRT + CUDA redist,支持断点续传 |
| `crt_fix.py` / `trt_env.py` | 两个 DLL 加载修复,原因见各自 docstring |
| `c2f_v2.py` | 剪枝用的 split-free C2f/C3k2 改写,**位级等价** |
| `prune_probe.py` | 结构化剪枝探针,产出损伤曲线 |
| `prune_finetune.py` | 剪枝后微调 —— **未验证,见下** |
| `_diag_*.py` / `_inspect_*.py` | 排查过程中写的只读诊断脚本,保留作记录 |

---

## 两个隐藏坑

1. **校准缓存的路径只由 ONNX 文件名决定,不含算法名。** 换算法不删缓存,日志照样打印新算法名,实际读的是旧 scale,**且无任何报错**。`export_engine.py` 已按算法分开存放。
2. **ultralytics 默认拿验证集做 INT8 校准。** 校准图 = 测试图会让掉点系统性偏小。`export_engine.py` 已显式设 `split="train"`。

---

## 结构化剪枝(未完成)

`c2f_v2.py` + `prune_probe.py` 打通了 torch-pruning 在 YOLO26 上的依赖图,过程中解决了 5 个坑,并定位到一个值得单独说的陷阱:

> 剪完通道不重校准 BN,5% 剪枝直接报 **mAP 0.0000、P/R 全零**,看起来像「剪枝毁了模型」——但那是假的。识别指纹是置信度上限 **4.5e-05 ≈ sigmoid(−9.46)**,恰好是 `Detect.bias_init()` 的初始化偏置,说明分类头退回先验、收到的特征已无意义,**不是容量不足**。用**训练集** 800 张重校准 BN 后,同一配置回到 0.0939。

损伤曲线(微调前,已重校准):

| ratio | params | MACs | mAP50 |
|---|---|---|---|
| 0.00 | −0.0% | −0.0% | 0.2656 |
| 0.05 | −10.2% | −13.5% | 0.0939 |
| 0.15 | −25.6% | −30.0% | 0.0089 |
| 0.30 | −45.8% | −50.9% | 0.0005 |

**微调没有跑完,所以「剪枝是否可行」在本仓库里没有答案。** `prune_finetune.py` 未经验证,不要当作结论使用。

> 口径提醒:请求 30% 实际掉 46% 参数 —— 相邻层输入输出同时变窄,按 (1−r)² 缩放。表里报的是实测值。

---

## 完整实验记录

[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) —— 环境锁定原因、测量方法、全部结果表、踩过的坑。建议阅读顺序:**§3 测量方法 → §4.6 INT8 → §5.7**。

## License

本仓库的脚本 import 并修改 [ultralytics](https://github.com/ultralytics/ultralytics),后者为 **AGPL-3.0**,因此本仓库同样以 AGPL-3.0 发布。`patches/` 下的补丁是对 ultralytics 源码的修改,版权归原作者所有。
