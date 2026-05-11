# 生态算子开源精度标准

## 误差指标

当前该标准主要用来衡量生态贡献中的计算类算子是否达标，采用平均相对误差和最大相对误差指标来判断，计算公式如下：

1. 平均相对误差（Mean Relative Error，MERE）：采样点中相对误差的平均值。

$$
\text{MERE} = \text{avg}(\frac{\text{abs}(actual - golden)}{\text{abs}(golden) +\text{1e-7}})
$$

计算相对误差的时候引入小值1e-7 以避免golden出现除0风险。

2. 最大相对误差（Max Relative Error, MARE）：采样点中相对误差的最大值。

$$
\text{MARE} = \text{max}(\frac{\text{abs}(actual - golden)}{\text{abs}(golden) +\text{1e-7}})
$$

## 通过标准

**单标杆比对**：与更高精度的实现的单一精度标杆（CPU、GPU或者昇腾小算子拼接）直接比较。

| 数据类型 | FLOAT16 | BFLOAT16 | FLOAT32 | HiFLOAT32 | FLOAT8 E4M3 | FLOAT8 E5M2 |
|---------|---------|----------|---------|-----------|-------------|-------------|
| **通过阈值 (Threshold)** | 2⁻¹⁰ | 2⁻⁷ | 2⁻¹³ | 2⁻¹¹ | 2⁻³ | 2⁻² |

**通过标准**：当平均相对误差 MERE < Threshold，最大相对误差 MARE < 10 * Threshold 判断为通过。

## 迁移场景特殊考虑

### 950 新增数据类型

| 数据类型 | Threshold | 说明 |
|---------|-----------|------|
| FP8 E4M3FN | 2⁻³ | 950 新增，L2 迁移时常见 |
| FP8 E5M2 | 2⁻² | 950 新增，L2 迁移时常见 |
| HiFloat8 | 2⁻³ | 950 新增，L2 迁移时常见 |
| INT8 | 0 | 量化类型，要求精确匹配（反量化后对比） |

### 跨架构精度对比

迁移验证时，950 NPU 输出应与 CPU 参考实现（PyTorch float32 计算）对比。如有 910b 基线数据，应额外进行 950 vs 910b 对比，确保迁移未引入精度退化。

### L2 MicroAPI 重写后的精度验证

L2 重写涉及 CastTrait 替换原 Cast+RoundMode，需特别关注：
- SatMode 选择是否正确（量化 SAT，反量化 NO_SAT）
- 三步量化中间类型是否正确（FP32→INT16→FP16→INT8）
- 溢出模式控制（GetCtrlSpr/SetCtrlSpr）是否正确保存/恢复

### L3 SIMT 优化后的精度验证

L3 涉及多线程并行，需特别关注：
- 多线程写同一地址是否使用 AtomicAdd
- SIMT 线程间数据竞争是否导致结果不确定
- 多次运行结果是否一致（确定性验证）
