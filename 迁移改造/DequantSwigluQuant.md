# DequantSwigluQuant 迁移改造分析

## 1. 算子基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | DequantSwigluQuant |
| 所在仓库 | ops-nn |
| 仓库路径 | quant/dequant_swiglu_quant |
| 芯片支持 | ascend910b ✓ / ascend910_93 ✓ / ascend950 ✓ |
| 迁移类型 | **深度迁移**（950 有独立配置、大量扩展数据类型、独立 kernel） |
| 算子类型 | **Vector 量化融合算子** |
| 计算单元 | AIV（Vector Core） |
| 数据通路 | GM↔UB |
| 量化类型 | INT8 量化（反量化+SwiGLU+量化融合） |

## 2. _def.cpp 配置层改动

### 2.1 910b/910_93 配置

```cpp
this->AICore().AddConfig("ascend910b");   // 默认配置
this->AICore().AddConfig("ascend910_93"); // 默认配置
```

数据类型组合（6 组）：
- x: BF16/FP16/INT32/INT32/INT32/INT32
- bias: FLOAT/FLOAT/FLOAT16/BF16/FLOAT/INT32
- y: INT8（全部）

### 2.2 950 配置

```cpp
OpAICoreConfig config_950;
// x: 76 种数据类型组合！包含大量 INT32/FP16/BF16 变体
// weight_scale: 76 种 FLOAT
// bias: 76 种（INT32/FP16/BF16/FLOAT 混合）
// y: 76 种 INT8
// quant_scale: 76 种 FLOAT
// quant_offset: 76 种 FLOAT
// group_index: 76 种 INT64
this->AICore().AddConfig("ascend950", config_950);
```

**关键特征**：950 配置有**大量扩展数据类型组合**（76 组 vs 910b 的 6 组），这是 950 迁移最显著的差异。

## 3. Kernel 代码层改动

### 3.1 文件结构对比

| 文件 | 910b/910_93 | 950 |
|------|------------|-----|
| 入口文件 | `dequant_swiglu_quant.cpp` | `dequant_swiglu_quant_apt.cpp` |
| 实现头文件 | `dequant_swiglu_quant.h` 等（根目录，hpp 格式） | `arch35/dequant_swiglu_quant.h` 等（.h 格式） |

### 3.2 910b 实现头文件（hpp 模板）

```
dequant_swiglu_quant_dynamic_base.hpp
dequant_swiglu_quant_dynamic_bf16.hpp
dequant_swiglu_quant_dynamic_bias_float.hpp
dequant_swiglu_quant_dynamic_bias_int32.hpp
dequant_swiglu_quant_dynamic_performance.hpp
dequant_swiglu_quant_static_base.hpp
dequant_swiglu_quant_static_bf16.hpp
dequant_swiglu_quant_static_bias_float.hpp
dequant_swiglu_quant_static_bias_int32.hpp
```

### 3.3 950 arch35/ 实现头文件

```
arch35/dequant_swiglu_quant.h
arch35/dequant_swiglu_quant_common.h
arch35/dequant_swiglu_quant_dynamic_not_full.h
arch35/dequant_swiglu_quant_dynamic_not_full_vf.h
arch35/dequant_swiglu_quant_nlast.h
arch35/dequant_swiglu_quant_static.h
arch35/dequant_swiglu_quant_static_not_full.h
```

### 3.4 入口文件关键差异

**950（dequant_swiglu_quant_apt.cpp）**：
```cpp
// 条件编译选择头文件
#if ASC_DEVKIT_MAJOR >= 9
    #include "basic_api/kernel_vec_intf.h"
#else
    #include "kernel_operator.h"
#endif
#include "arch35/dequant_swiglu_quant.h"
// ... 其他 arch35/ 头文件

// 大量 Tiling Key 定义（bias 类型细分）
#define ACTDIM_FALSE_X_FALSE_BIAS_TRUE_ACT_TRUE_QUANT_TRUE_GROUPINDEX_TRUE  1111   // bias = int32
#define ACTDIM_FALSE_X_FALSE_BIAS_FP32_ACT_TRUE_QUANT_TRUE_GROUPINDEX_TRUE  2111   // bias = float32
#define ACTDIM_FALSE_X_FALSE_BIAS_FP16_ACT_TRUE_QUANT_TRUE_GROUPINDEX_TRUE  3111   // bias = float16
#define ACTDIM_FALSE_X_FALSE_BIAS_BF16_ACT_TRUE_QUANT_TRUE_GROUPINDEX_TRUE  4111   // bias = bfloat16
// ... 更多组合
```

**关键发现**：950 的 Tiling Key 体系完全重新设计，通过首位数字区分 bias 类型（1=int32, 2=fp32, 3=fp16, 4=bf16），支持更多 bias 数据类型组合。

## 4. 迁移改造总结

| 改动维度 | 具体内容 | 复杂度 |
|---------|---------|--------|
| _def.cpp | 新增 config_950，76 组数据类型 | **高** |
| Kernel 入口 | 创建 _apt.cpp，全新 Tiling Key 体系 | **高** |
| Kernel 实现 | 创建 arch35/ 目录，7 个新实现头文件 | **高** |
| Tiling | 全新 Tiling 结构和算法 | **高** |
| 编译配置 | CMakeLists.txt 添加 950 选项 | 低 |
| 数据类型 | 大量扩展（76 组 vs 6 组） | **高** |

## 5. 注意事项

1. **数据类型爆炸**：950 配置有 76 组数据类型组合，是 910b 的 12.7 倍，主要因为 950 支持更多 bias 类型和量化模式
2. **ASC_DEVKIT_MAJOR 条件编译**：950 入口使用 `ASC_DEVKIT_MAJOR >= 9` 选择不同的 kernel 头文件，需确认编译环境版本
3. **实现文件格式变更**：910b 使用 `.hpp` 模板文件，950 使用 `.h` 头文件，编程风格不同
4. **Bias 类型细分**：950 将 bias 类型细分为 int32/fp32/fp16/bf16 四种，Tiling Key 通过首位数字区分
5. **dynamic_not_full_vf.h**：950 新增了 VF（Vector Function）优化路径，利用 RegBase 的 Vector 计算能力
