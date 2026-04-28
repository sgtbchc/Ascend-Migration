# GroupNormSwish 迁移改造分析

## 1. 算子基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | GroupNormSwish |
| 所在仓库 | ops-nn |
| 仓库路径 | norm/group_norm_swish |
| 芯片支持 | ascend910b ✓ / ascend910_93 ✓ / ascend950 ✓ |
| 迁移类型 | **已迁移**（950 已有独立配置和 kernel） |
| 算子类型 | **Vector 算子** |
| 计算单元 | AIV（Vector Core） |
| 数据通路 | GM↔UB |
| 量化类型 | 无量化 |

## 2. _def.cpp 配置层改动

### 2.1 910b/910_93 配置（MemBase）

```cpp
OpAICoreConfig aicore_config;
aicore_config.DynamicCompileStaticFlag(true)
    .DynamicFormatFlag(false)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .NeedCheckSupportFlag(false);
// 数据类型: FP16/FP32/BF16/FP16/BF16（5组）
// opFile: 默认（group_norm_swish）
this->AICore().AddConfig("ascend910b", aicore_config);
this->AICore().AddConfig("ascend910_93", aicore_config);
```

### 2.2 950 配置（RegBase）

```cpp
OpAICoreConfig config_950;
config_950.DynamicCompileStaticFlag(true)
    .DynamicFormatFlag(false)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .NeedCheckSupportFlag(false)
    .ExtendCfgInfo("opFile.value", "group_norm_swish_apt");  // 关键：指向 _apt 入口
// 数据类型: 与 910b 相同（FP16/FP32/BF16/FP16/BF16）
this->AICore().AddConfig("ascend950", config_950);
```

**改动要点**：
- 新增独立 `OpAICoreConfig config_950`
- 设置 `opFile.value = "group_norm_swish_apt"` 指向 RegBase kernel 入口
- 数据类型组合与 910b 完全一致，无扩展

## 3. Kernel 代码层改动

### 3.1 文件结构对比

| 文件 | 910b/910_93 | 950 |
|------|------------|-----|
| 入口文件 | `group_norm_swish.cpp` | `group_norm_swish_apt.cpp` |
| 实现头文件 | `group_norm_swish_base.h` 等（根目录） | `arch35/group_norm_swish_base.h` 等 |
| 头文件数量 | 9 个 | 9 个（arch35/ 下同名） |

### 3.2 入口文件差异

**910b（group_norm_swish.cpp）**：
```cpp
#include "group_norm_swish_hw1_b16.h"       // 根目录头文件
#include "group_norm_swish_hw1_b32.h"
// ... 其他根目录头文件
// 无 KERNEL_TASK_TYPE_DEFAULT
// 无 g_coreType 判断
```

**950（group_norm_swish_apt.cpp）**：
```cpp
#include "arch35/group_norm_swish_hw1_b16.h"  // arch35/ 目录头文件
#include "arch35/group_norm_swish_hw1_b32.h"
// ... 其他 arch35/ 头文件
// 无 KERNEL_TASK_TYPE_DEFAULT
// 无 g_coreType 判断
```

**关键发现**：GroupNormSwish 的 `.cpp` 和 `_apt.cpp` 入口逻辑**完全一致**，仅 `#include` 路径不同。说明该算子的 arch35/ 实现是对根目录实现的 RegBase 适配副本。

### 3.3 arch35/ 实现头文件

arch35/ 目录下有 9 个头文件，与根目录同名：
- `group_norm_swish_base.h` - 基类
- `group_norm_swish_hw1_b16.h` / `_b32.h` - HW=1 场景
- `group_norm_swish_small_b16.h` / `_b32.h` - 小规模场景
- `group_norm_swish_norm_b16.h` / `_b32.h` - 常规场景
- `group_norm_swish_large_b16.h` / `_b32.h` - 大规模场景

## 4. Tiling 层改动

该算子 910b 和 950 共享相同的 Tiling 数据结构和 Tiling Key 体系（111/112/113/114/121/122/123/124 等），无需 `IsRegbaseSocVersion()` 判断。

## 5. 迁移改造总结

| 改动维度 | 具体内容 | 复杂度 |
|---------|---------|--------|
| _def.cpp | 新增 config_950 + opFile.value | 低 |
| Kernel 入口 | 创建 _apt.cpp，修改 include 路径 | 低 |
| Kernel 实现 | 创建 arch35/ 目录，适配 RegBase API | 中 |
| Tiling | 无改动 | 无 |
| 编译配置 | 需检查 CMakeLists.txt 950 编译选项 | 低 |
| 数据类型 | 无扩展 | 无 |

## 6. 注意事项

1. GroupNormSwish 是纯 Vector 算子（GroupNorm + Swish 激活），不涉及 Cube 计算和数据通路变更
2. arch35/ 实现需要适配 RegBase 架构的 Vector 计算模式（Register-based vs Memory-based）
3. 需关注 Subnormal 浮点数处理：如果 arch35/ 实现中使用了 `Ln`/`Exp`/`Sqrt`/`Rsqrt`/`Div` 等 API，需配置 Subnormal 模式
4. UB 空间分配：950 上需预留 SIMT_UB_SIZE_BYTE（40KB），Tiling 中计算 UB 可用空间时需扣除
