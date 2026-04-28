# MoeInitRouting 迁移改造分析

## 1. 算子基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | MoeInitRouting |
| 所在仓库 | ops-transformer |
| 仓库路径 | moe/moe_init_routing |
| 芯片支持 | ascend910b ✓ / ascend910_93 ✓ / ascend950 ✓ |
| 迁移类型 | **深度迁移**（950 有独立配置、独立 kernel 入口、SIMT 优化） |
| 算子类型 | **Vector+SIMT 融合算子** |
| 计算单元 | AIV + SIMT（SrcToDst 部分） |
| 数据通路 | GM↔UB（排序部分）/ GM 直访（SIMT SrcToDst 部分） |
| 量化类型 | 无量化 |

## 2. _def.cpp 配置层改动

### 2.1 910b/910_93 配置（MemBase）

```cpp
OpAICoreConfig membaseCfg;
membaseCfg.DynamicCompileStaticFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .ExtendCfgInfo("opFile.value", "moe_init_routing");  // 指向 MemBase kernel
this->AICore().AddConfig("ascend910b", membaseCfg);
this->AICore().AddConfig("ascend910_93", membaseCfg);
```

### 2.2 950 配置（RegBase）

```cpp
OpAICoreConfig regbaseCfg;
regbaseCfg.DynamicCompileStaticFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .ExtendCfgInfo("opFile.value", "moe_init_routing_apt");  // 指向 RegBase kernel
this->AICore().AddConfig("ascend950", regbaseCfg);
```

**改动要点**：
- 明确区分 `membaseCfg` 和 `regbaseCfg`
- opFile 分别指向 `moe_init_routing` 和 `moe_init_routing_apt`
- 数据类型组合相同（FP16/BF16/FLOAT）

## 3. Kernel 代码层改动

### 3.1 文件结构对比

| 文件 | 910b/910_93 | 950 |
|------|------------|-----|
| 入口文件 | `moe_init_routing.cpp` | `moe_init_routing_apt.cpp` |
| 公共头文件 | `moe_common.h` 等（根目录） | `arch35/moe_common.h` 等 |
| 排序实现 | `moe_sort_one_core.h` / `moe_sort_multi_core.h` | `arch35/moe_sort_one_core.h` / `arch35/moe_sort_multi_core.h` |
| SrcToDst 实现 | `moe_src_to_dst_op.h` | `arch35/moe_src_to_dst_op.h` + **`arch35/moe_src_to_dst_simt_op.h`** |

### 3.2 入口文件关键差异

**910b（moe_init_routing.cpp）**：
```cpp
#include "moe_gather_out.h"              // 根目录
#include "moe_src_to_dst_op.h"           // 根目录
// 无 SIMT 头文件

KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);  // AIV 混合模式
if (g_coreType == AIC) { return; }       // AIC 核直接返回

// SrcToDst 使用传统 Vector 模式
TPipe srcToDstPipe;
MoeSrcToDstOp srcToDstOp;
srcToDstOp.Init(expandedRowIdx, userWS, t, &srcToDstPipe);
srcToDstOp.Process();
```

**950（moe_init_routing_apt.cpp）**：
```cpp
#include "arch35/moe_gather_out.h"       // arch35/ 目录
#include "arch35/moe_src_to_dst_op.h"    // arch35/ 目录
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/moe_src_to_dst_simt_op.h"  // SIMT 专用！
#endif

// 无 KERNEL_TASK_TYPE_DEFAULT
// 无 g_coreType 判断（但保留了 if (g_coreType == AIC) return;）

// SrcToDst 使用 SIMT 模式（3510 专用）
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    MoeSrcToDstSimtOp srcToDstSimtOp;
    srcToDstSimtOp.Init(expandedRowIdx, userWS, t);
    srcToDstSimtOp.Process();
#else
    TPipe srcToDstPipe;
    MoeSrcToDstOp srcToDstOp;
    srcToDstOp.Init(expandedRowIdx, userWS, t, &srcToDstPipe);
    srcToDstOp.Process();
#endif
```

### 3.3 SIMT 优化详解

**这是 950 迁移的核心亮点**：

- `MoeSrcToDstSimtOp` 是 3510 架构专用的 SIMT 实现
- 使用 `__NPU_ARCH__ == 3510` 编译时宏进行条件编译
- SIMT 模式下无需 `TPipe`（SIMT 有自己的线程同步机制）
- 排序部分（MoeSortOneCore/MoeSortMultiCore）仍使用传统 Vector 模式

### 3.4 arch35/ 独有文件

| 文件 | 说明 |
|------|------|
| `arch35/moe_src_to_dst_simt_op.h` | **950 独有**，SIMT 编程模式的 SrcToDst 实现 |
| `arch35/moe_common.h` | RegBase 适配的公共工具 |
| `arch35/moe_gather_out_small_activate_row.h` | 小激活行场景的 Gather 优化 |

## 4. Tiling 层改动

MoeInitRouting 的 Tiling 中使用了 `IsRegbaseSocVersion()` 判断：

```cpp
if (IsRegbaseSocVersion(context)) {
    aicoreParams_.ubSize = ubSizePlatForm - SIMT_UB_SIZE_BYTE;  // 预留 SIMT 空间
    // 排序粒度调整
    tiling.mrgSortListMaxElement = 2048;  // 950 排序能力增强
} else {
    aicoreParams_.ubSize = ubSizePlatForm;
    tiling.mrgSortListMaxElement = 1024;
}
```

## 5. 迁移改造总结

| 改动维度 | 具体内容 | 复杂度 |
|---------|---------|--------|
| _def.cpp | 新增 regbaseCfg + opFile.value | 低 |
| Kernel 入口 | 创建 _apt.cpp，修改 include 路径 | 中 |
| Kernel 实现 | 创建 arch35/ 目录，新增 SIMT 实现 | **高** |
| Tiling | IsRegbaseSocVersion() 判断 + UB 预留 + 排序粒度调整 | 中 |
| 编译配置 | CMakeLists.txt 添加 950 选项 | 低 |
| 数据类型 | 无扩展 | 无 |

## 6. 注意事项

1. **SIMT 编程是 950 的核心优化点**：`MoeSrcToDstSimtOp` 利用 SIMT 多线程并行处理 SrcToDst 映射，性能优于传统 Vector 模式
2. **条件编译 `__NPU_ARCH__`**：在 `_apt.cpp` 中使用编译时宏区分 3510 和其他 RegBase 架构（如 5102），确保代码可扩展
3. **排序粒度翻倍**：950 的 MrgSort 单次排序能力从 1024 提升到 2048，Tiling 需相应调整
4. **UB 空间预留**：950 上 SIMT DCache 复用 UB，需预留 40KB
5. **`KERNEL_TYPE_MIX_AIV_1_0` 移除**：_apt.cpp 中不再设置混合模式，但仍保留了 `if (g_coreType == AIC) return;` 判断
