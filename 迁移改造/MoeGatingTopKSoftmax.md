# MoeGatingTopKSoftmax 迁移改造分析

## 1. 算子基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | MoeGatingTopKSoftmax |
| 所在仓库 | ops-transformer |
| 仓库路径 | moe/moe_gating_top_k_softmax |
| 芯片支持 | ascend910b ✓ / ascend910_93 ✓ / ascend950 ✓ |
| 迁移类型 | **深度迁移**（950 有独立配置、独立 kernel 入口、全新 RegBase 实现） |
| 算子类型 | **Vector 算子** |
| 计算单元 | AIV（Vector Core） |
| 数据通路 | GM↔UB |
| 量化类型 | 无量化 |

## 2. _def.cpp 配置层改动

### 2.1 910b/910_93 配置

```cpp
this->AICore().AddConfig("ascend910b");   // 默认配置
this->AICore().AddConfig("ascend910_93"); // 默认配置
```

910b/910_93 使用默认配置，无额外参数。

### 2.2 950 配置

```cpp
OpAICoreConfig regbaseCfg;
regbaseCfg.DynamicCompileStaticFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .ExtendCfgInfo("opFile.value", "moe_gating_top_k_softmax_apt");
this->AICore().AddConfig("ascend950", regbaseCfg);
```

## 3. Kernel 代码层改动

### 3.1 文件结构对比

| 文件 | 910b/910_93 | 950 |
|------|------------|-----|
| 入口文件 | `moe_gating_top_k_softmax.cpp` | `moe_gating_top_k_softmax_apt.cpp` |
| 实现头文件 | `moe_gating_top_k_softmax_e_k_fullload.h` 等 | `arch35/moe_gating_top_k_softmax_fullload_generalized_regbase.h` |
| Tiling 定义 | 内嵌 | `arch35/moe_gating_top_k_softmax_tiling_def.h` |

### 3.2 入口文件关键差异

**910b（moe_gating_top_k_softmax.cpp）**：
```cpp
#include "kernel_operator.h"
// 条件编译区分 310p 和 220x
#if __NPU_ARCH__ == 2002
    // 310p 路径
    #include "moe_gating_top_k_softmax_310p.h"
#else
    // 220x 路径
    #include "moe_gating_top_k_softmax_e_k_fullload.h"
    #include "moe_gating_top_k_softmax_k_fullload.h"
    #include "moe_gating_top_k_softmax_perf.h"
#endif
```

**950（moe_gating_top_k_softmax_apt.cpp）**：
```cpp
#include "kernel_operator.h"
#include "arch35/moe_gating_top_k_softmax_tiling_def.h"
#include "arch35/moe_gating_top_k_softmax_fullload_generalized_regbase.h"

// 使用全新的 RegBase Tiling 结构
REGISTER_TILING_DEFAULT(MoeGatingTopKSoftmaxRegbaseTilingData);
GET_TILING_DATA_WITH_STRUCT(MoeGatingTopKSoftmaxRegbaseTilingData, tilingData, tiling);

// 使用通用化 Fullload 实现
MoeGatingTopKSoftmaxFullloadGenerlized<DTYPE_X, bool_finished, bool_needPad> op;
```

### 3.3 核心差异

| 维度 | 910b | 950 |
|------|------|-----|
| Tiling 结构 | `MoeGatingTopKSoftmaxEKFullLoadTilingData` / `MoeGatingTopKSoftmaxKFullLoadTilingData` | `MoeGatingTopKSoftmaxRegbaseTilingData` |
| Tiling Key | 多种（E-K FullLoad / K FullLoad / Perf） | 统一 4 种（100000/100001/100010/100011） |
| 实现类 | `MoeGatingTopKSoftmaxEKFullLoad` / `MoeGatingTopKSoftmaxKFullLoad` | `MoeGatingTopKSoftmaxFullloadGenerlized`（通用化） |
| Tiling 获取 | `GET_TILING_DATA` | `REGISTER_TILING_DEFAULT` + `GET_TILING_DATA_WITH_STRUCT` |

**关键发现**：950 的实现是**全新设计**的通用化版本，不是简单移植。Tiling 结构、Tiling Key、实现类全部重新设计。

### 3.4 arch35/ 独有文件

| 文件 | 说明 |
|------|------|
| `moe_gating_top_k_softmax_fullload_generalized_regbase.h` | 通用化 Fullload RegBase 实现 |
| `moe_gating_top_k_softmax_tiling_def.h` | RegBase 专用 Tiling 结构定义 |

## 4. 迁移改造总结

| 改动维度 | 具体内容 | 复杂度 |
|---------|---------|--------|
| _def.cpp | 新增 regbaseCfg + opFile.value | 低 |
| Kernel 入口 | 创建 _apt.cpp，全新 Tiling 结构和实现 | **高** |
| Kernel 实现 | 全新通用化 RegBase 实现 | **高** |
| Tiling | 全新 RegbaseTilingData 结构 | **高** |
| 编译配置 | CMakeLists.txt 添加 950 选项 | 低 |
| 数据类型 | 无扩展（FP16/FLOAT/BF16） | 无 |

## 5. 注意事项

1. **Tiling 结构不兼容**：950 使用全新的 `MoeGatingTopKSoftmaxRegbaseTilingData`，Tiling 算法需完全重写
2. **通用化设计**：950 实现通过模板参数 `bool_finished` 和 `bool_needPad` 统一了 910b 的多种实现变体，代码更简洁
3. **`REGISTER_TILING_DEFAULT` 宏**：950 使用了新的 Tiling 注册机制，需确认编译环境支持
4. **`if (g_coreType == AIC) return;`**：950 入口仍保留了此判断，说明该算子在 950 上仍以 AIV 核为主执行
5. **排序能力增强**：950 的 MrgSort 单次排序能力翻倍，TopK 实现可能受益
