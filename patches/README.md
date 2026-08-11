# patches

## `ultralytics-int8-silu-fix.patch`

针对 `ultralytics/utils/export/engine.py`,三处改动,均带 `# LOCAL` 注释:

1. **INT8 量化静默失效的修复(主要改动)** —— Sigmoid 匹配加 `/act/` 排除。
   原逻辑意在保护检测头那一个置信度 Sigmoid,但 SiLU = `x * sigmoid(x)` 让 88 个卷积激活全部误命中,
   在每个卷积后插入强制 FP32 层,使 TensorRT 无连续可量化区间。
2. **校准算法可切换** —— `TRT_CALIB_ALGO=entropy` 切到 `ENTROPY_CALIBRATION_2`,便于同图对比两种算法。
3. **保护层可扩展 + 日志措辞修正** —— `TRT_FP32_LAYERS` 追加逗号分隔的层名子串;
   原日志把 count 说成「Sigmoid 层数」,改动后不再准确。

### 基于的上游 commit

见 `UPSTREAM_COMMIT.txt`。应用方式:

```bash
git checkout $(cut -d' ' -f1 UPSTREAM_COMMIT.txt)
git apply ultralytics-int8-silu-fix.patch
```

上游相关 issue:<https://github.com/ultralytics/ultralytics/issues/24668>
