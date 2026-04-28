# CANN 算子开发与迁移经验指南

## 一、CANN 算子代码结构总览

### 1.1 标准算子目录结构

一个典型的 CANN Level2 算子目录结构如下：

```
算子名/
├── CMakeLists.txt                    # 顶层构建脚本
├── op_host/                          # Host 侧代码（CPU 端执行）
│   ├── CMakeLists.txt                # Host 构建脚本（含架构编译选项）
│   ├── 算子名_def.cpp               # 【核心】算子定义与芯片配置注册
│   ├── 算子名_tiling.h              # Tiling 数据结构定义
│   ├── 算子名_tiling.cpp            # Tiling 算法实现
│   ├── 算子名_infershape.cpp        # 输出 Shape 推导
│   └── config/                       # 各架构的编译配置
│       ├── ascend910b/
│       │   ├── 算子名_simplified_key.ini
│       │   └── 算子名_binary.json
│       ├── ascend910_93/
│       │   ├── 算子名_simplified_key.ini
│       │   └── 算子名_binary.json
│       └── ascend950/
│           ├── 算子名_simplified_key.ini
│           └── 算子名_binary.json
├── op_kernel/                        # Kernel 侧代码（NPU 端执行）
│   ├── 算子名.cpp                   # MemBase 架构 kernel 入口（910b/910_93）
│   ├── 算子名_apt.cpp               # RegBase 架构 kernel 入口（950）
│   ├── 算子名_xxx.h                 # MemBase 架构 kernel 实现头文件
│   └── arch35/                       # RegBase 架构 kernel 实现头文件
│       └── 算子名_xxx.h
├── docs/                             # 算子 API 文档
├── examples/                         # 使用示例
└── tests/                            # 单元测试
```

### 1.2 关键文件职责

| 文件                | 职责                                                  | 执行位置       |
| ----------------- | --------------------------------------------------- | ---------- |
| `_def.cpp`        | 算子定义：输入/输出/属性声明、数据类型映射、芯片架构配置、opFile 映射             | Host（编译时）  |
| `_tiling.h`       | Tiling 数据结构定义（分块参数、核数、循环次数等）                        | Host       |
| `_tiling.cpp`     | Tiling 算法：根据输入 Shape 和芯片平台计算分块策略                    | Host（运行时）  |
| `_infershape.cpp` | 根据输入 Shape 推导输出 Shape                               | Host       |
| `算子名.cpp`         | MemBase 架构的 kernel 入口，包含 `__global__ __aicore__` 函数 | NPU AICore |
| `算子名_apt.cpp`     | RegBase 架构的 kernel 入口，include arch35/ 下的头文件         | NPU AICore |
| `config/`         | 各架构的 binary 编译配置（simplified\_key、binary json）       | 编译系统       |

***

## 二、芯片架构体系

### 2.1 三大目标芯片

| 芯片型号              | NPU 架构代号              | 架构分类    | 核心特点                   |
| ----------------- | --------------------- | ------- | ---------------------- |
| **ascend910b**    | DAV\_C220             | MemBase | AIC + AIV 混合向量计算模式     |
| **ascend910\_93** | DAV\_C220（升级版）        | MemBase | 与 910b 同架构，增强算力        |
| **ascend950**     | DAV\_3510 / DAV\_5102 | RegBase | SIMT 标量计算模式，新增量化数据类型支持 |

### 2.2 MemBase vs RegBase 架构差异

| 维度           | MemBase（910b/910\_93）            | RegBase（950）                                   |
| ------------ | -------------------------------- | ---------------------------------------------- |
| NPU 架构代号     | DAV\_C220                        | DAV\_3510 / DAV\_5102                          |
| 计算模式         | Vector Core（AIV）+ AI Core（AIC）混合 | SIMT 标量计算 + Vector 协同                          |
| Kernel 任务类型  | `KERNEL_TYPE_MIX_AIV_1_0`（混合模式）  | 默认（纯 AICore 模式）                                |
| Kernel 入口文件  | `算子名.cpp`                        | `算子名_apt.cpp`                                  |
| Kernel 实现头文件 | `op_kernel/` 根目录                 | `op_kernel/arch35/` 目录                         |
| opFile 配置    | `"算子名"`                          | `"算子名_apt"`                                    |
| UB 可用空间      | 全部 UB                            | UB - SIMT\_UB\_SIZE\_BYTE（预留 SIMT 空间）          |
| 排序能力         | 单次排序 1024 元素                     | 单次排序 2048 元素（David 架构增强）                       |
| 量化数据类型       | 基础（FP16/BF16/FP32/INT8）          | 扩展（+INT4/HIFLOAT8/FLOAT8\_E5M2/FLOAT8\_E4M3FN） |
| 编译选项         | 标准                               | 额外 `-cce-aicore-dcci-before-kernel-end=false`  |

### 2.3 架构判断方法

#### 编译时判断（宏）

```cpp
// NPU 架构宏，编译时由编译器注入
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    // RegBase 架构（ascend950）专用代码
#endif

#if defined(__DAV_C220__)
    // MemBase 架构（ascend910b/910_93）专用代码
#endif
```

#### 运行时判断（Tiling 阶段）

```cpp
// 通过 IsRegbaseSocVersion() 判断当前运行芯片是否为 RegBase 架构
// 定义位置：common/src/tiling_base/tiling_util.cpp
#include "tiling_base/tiling_util.h"

if (Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_)) {
    // RegBase 架构（ascend950）的 Tiling 策略
    aicoreParams_.ubSize = ubSizePlatForm - SIMT_UB_SIZE_BYTE;
    mrgSortListMaxElement = 2048;
} else {
    // MemBase 架构（ascend910b/910_93）的 Tiling 策略
    aicoreParams_.ubSize = ubSizePlatForm;
    mrgSortListMaxElement = 1024;
}
```

`IsRegbaseSocVersion` 的实现原理：

```cpp
// common/src/tiling_base/tiling_util.cpp
static bool IsRegbaseSocVersion(NpuArch npuArch)
{
    const static std::set<NpuArch> regbaseArch = {NpuArch::DAV_3510, NpuArch::DAV_5102};
    return regbaseArch.find(npuArch) != regbaseArch.end();
}
```

***

## 三、`_def.cpp` 算子定义文件详解

### 3.1 核心作用

`_def.cpp` 是算子的**注册入口**，定义了：

1. 算子的输入/输出/属性
2. 各芯片架构的数据类型支持
3. 各芯片架构的编译配置（opFile、动态Shape标志等）
4. **通过** **`opFile.value`** **决定编译系统使用哪个 kernel 入口文件**

### 3.2 芯片配置注册模式

#### 模式一：所有架构共享同一配置（简单情况）

```cpp
// 所有架构使用相同的默认配置
this->AICore().AddConfig("ascend910b");
this->AICore().AddConfig("ascend910_93");
this->AICore().AddConfig("ascend950");
```

适用场景：算子逻辑简单，不同架构无需差异化实现。

#### 模式二：MemBase 和 RegBase 分别配置（常见情况）

```cpp
// MemBase 架构配置（910b/910_93）
OpAICoreConfig membaseCfg;
membaseCfg.DynamicCompileStaticFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .ExtendCfgInfo("opFile.value", "算子名");          // ← 指向 算子名.cpp
this->AICore().AddConfig("ascend910b", membaseCfg);
this->AICore().AddConfig("ascend910_93", membaseCfg);

// RegBase 架构配置（950）
OpAICoreConfig regbaseCfg;
regbaseCfg.DynamicCompileStaticFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .ExtendCfgInfo("opFile.value", "算子名_apt");       // ← 指向 算子名_apt.cpp
this->AICore().AddConfig("ascend950", regbaseCfg);
```

#### 模式三：三种架构各自独立配置（复杂情况）

```cpp
// 910b 独立配置
OpAICoreConfig config_910b;
// ... 910b 特有配置
this->AICore().AddConfig("ascend910b", config_910b);

// 910_93 独立配置
OpAICoreConfig config_910_93;
// ... 910_93 特有配置
this->AICore().AddConfig("ascend910_93", config_910_93);

// 950 独立配置
OpAICoreConfig config_950;
config_950.ExtendCfgInfo("opFile.value", "算子名_apt");
// ... 950 特有配置（通常包含更多数据类型）
this->AICore().AddConfig("ascend950", config_950);
```

### 3.3 `opFile.value` 的关键作用

`opFile.value` 是连接 `_def.cpp` 和 kernel 实现的**桥梁**：

```
_def.cpp                          op_kernel/
┌─────────────────────┐          ┌──────────────────────────┐
│ ascend910b:          │          │ 算子名.cpp               │
│   opFile = "算子名"  │────────→ │   #include "xxx.h"       │  ← MemBase 实现
│                      │          │                          │
│ ascend950:           │          │ 算子名_apt.cpp           │
│   opFile = "算子名_apt"│───────→│   #include "arch35/xxx.h"│  ← RegBase 实现
└─────────────────────┘          └──────────────────────────┘
```

**命名规则**：

- MemBase 的 opFile 通常为算子名本身（如 `moe_init_routing`）
- RegBase 的 opFile 通常加 `_apt` 后缀（如 `moe_init_routing_apt`）
- `_apt` 含义：APT = AscendC Programming Template，RegBase 架构的编程模板

### 3.4 常见配置标志说明

| 标志                                                     | 含义              | 建议         |
| ------------------------------------------------------ | --------------- | ---------- |
| `DynamicCompileStaticFlag(true)`                       | 支持动态编译静态化       | 推荐开启       |
| `DynamicFormatFlag(true)`                              | 支持动态格式          | 按需开启       |
| `DynamicRankSupportFlag(true)`                         | 支持动态维度数         | 推荐开启       |
| `DynamicShapeSupportFlag(true)`                        | 支持动态 Shape      | 推荐开启       |
| `NeedCheckSupportFlag(false)`                          | 不需要检查是否支持       | 通常设为 false |
| `PrecisionReduceFlag(true)`                            | 允许精度降低          | 按需开启       |
| `ExtendCfgInfo("opFile.value", "xxx")`                 | 指定 kernel 入口文件名 | **关键配置**   |
| `ExtendCfgInfo("aclnnSupport.value", "support_aclnn")` | 声明支持 ACLNN API  | 按需开启       |

### 3.5 如何判断算子是否支持某芯片

**直接判断法**：在 `_def.cpp` 中搜索 `AddConfig("ascendXXX")`：

- 存在 `AddConfig("ascend950")` → 支持 ascend950
- 不存在 → 不支持

**间接判断法**：检查 `op_kernel/` 目录：

- 存在 `算子名_apt.cpp` 和 `arch35/` 目录 → 大概率支持 ascend950
- 不存在 → 大概率不支持 ascend950

***

## 四、Kernel 架构适配机制

### 4.1 四层架构区分体系

```
┌──────────────────────────────────────────────────────────────┐
│ 第1层：_def.cpp 的 AddConfig("ascendXXX")                    │
│ → 决定算子支持哪些芯片                                        │
│ → 通过 opFile.value 决定编译哪个 kernel 入口                  │
├──────────────────────────────────────────────────────────────┤
│ 第2层：kernel 入口文件的 #include 路径选择                     │
│ → 算子名.cpp     → #include "xxx.h"        (MemBase 实现)    │
│ → 算子名_apt.cpp → #include "arch35/xxx.h" (RegBase 实现)    │
├──────────────────────────────────────────────────────────────┤
│ 第3层：kernel 代码中的 __NPU_ARCH__ 宏条件编译                 │
│ → #if (__NPU_ARCH__ == 3510) 针对特定架构微调                 │
│ → 如选择 MoeSrcToDstSimtOp vs MoeSrcToDstOp                 │
├──────────────────────────────────────────────────────────────┤
│ 第4层：tiling 中的 IsRegbaseSocVersion() 运行时判断            │
│ → 调整 UB 大小、排序参数、分块策略等                           │
└──────────────────────────────────────────────────────────────┘
```

### 4.2 各层详解

#### 第1层：`_def.cpp` 配置层

这是最顶层的架构区分，决定了：

- 算子声明支持哪些芯片
- 每种芯片使用哪个 kernel 入口文件
- 每种芯片支持的数据类型组合

```cpp
// 示例：MoeInitRouting 的 _def.cpp
OpAICoreConfig membaseCfg;
membaseCfg.ExtendCfgInfo("opFile.value", "moe_init_routing");
this->AICore().AddConfig("ascend910b", membaseCfg);     // 910b → moe_init_routing.cpp
this->AICore().AddConfig("ascend910_93", membaseCfg);   // 910_93 → moe_init_routing.cpp

OpAICoreConfig regbaseCfg;
regbaseCfg.ExtendCfgInfo("opFile.value", "moe_init_routing_apt");
this->AICore().AddConfig("ascend950", regbaseCfg);      // 950 → moe_init_routing_apt.cpp
```

#### 第2层：Kernel 入口文件层

两个入口文件的核心区别在于 **include 路径不同**：

```cpp
// moe_init_routing.cpp（MemBase，910b/910_93）
#include "moe_gather_out.h"           // 根目录
#include "moe_sort_base.h"            // 根目录
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);  // AIV 混合模式

// moe_init_routing_apt.cpp（RegBase，950）
#include "arch35/moe_gather_out.h"    // arch35 目录
#include "arch35/moe_sort_base.h"     // arch35 目录
// 无 KERNEL_TASK_TYPE_DEFAULT，使用默认 AICore 模式
```

#### 第3层：条件编译层

在 kernel 实现内部，通过 `__NPU_ARCH__` 宏进行更细粒度的区分：

```cpp
// moe_init_routing_apt.cpp 中的条件编译
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    // DAV_3510 架构专用：使用 SIMT 标量计算路径
    MoeSrcToDstSimtOp srcToDstSimtOp;
    srcToDstSimtOp.Init(expandedRowIdx, userWS, t);
    srcToDstSimtOp.Process();
#else
    // 其他 RegBase 架构：使用传统 Vector 计算路径
    TPipe srcToDstPipe;
    MoeSrcToDstOp srcToDstOp;
    srcToDstOp.Init(expandedRowIdx, userWS, t, &srcToDstPipe);
    srcToDstOp.Process();
#endif
```

#### 第4层：Tiling 运行时适配层

Tiling 阶段通过 `IsRegbaseSocVersion()` 检测当前芯片，调整分块策略：

```cpp
// moe_init_routing_tiling.cpp
ge::graphStatus MoeInitRountingTilingBase::GetPlatformInfo()
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    aivNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    aicoreParams_.ubSize = ubSizePlatForm;

    if (Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_)) {
        // RegBase 架构：预留 SIMT 空间，增大排序粒度
        aicoreParams_.ubSize = ubSizePlatForm - SIMT_UB_SIZE_BYTE;
        mrgSortListMaxElement = 2048;
    }
}
```

### 4.3 arch35 目录的含义

**arch35 = AscendC 架构版本 35 系列**，对应 RegBase 架构（DAV\_3510 / DAV\_5102）。

目录结构对比：

```
op_kernel/
├── 算子名.cpp              ← MemBase 入口（910b/910_93）
├── 算子名_apt.cpp          ← RegBase 入口（950）
├── 算子名_base.h           ← MemBase 实现
├── 算子名_small_b16.h      ← MemBase 实现
├── ...
└── arch35/                  ← RegBase 专用实现目录
    ├── 算子名_base.h       ← RegBase 实现（同名但内容不同）
    ├── 算子名_small_b16.h  ← RegBase 实现
    └── ...
```

**为什么根目录和 arch35 下有同名文件？**

- 同名文件是**不同架构的优化版本**，接口一致但内部实现不同
- MemBase 版本针对 Vector Core 优化，使用 AIV 混合计算模式
- RegBase 版本针对 SIMT 模式优化，调整了内存布局、数据对齐、计算路径等

### 4.4 不支持 ascend950 的算子特征

通过对比分析，不支持 ascend950 的算子有以下特征：

| 特征                                    | 支持 950 | 不支持 950 |
| ------------------------------------- | ------ | ------- |
| `_def.cpp` 中 `AddConfig("ascend950")` | ✓ 存在   | ✗ 不存在   |
| `op_kernel/算子名_apt.cpp`               | ✓ 存在   | ✗ 不存在   |
| `op_kernel/arch35/` 目录                | ✓ 存在   | ✗ 不存在   |
| `opFile.value` 含 `_apt` 后缀            | ✓ 存在   | ✗ 不存在   |

**实例对比**：

```
支持 ascend950 的算子（如 MoeInitRouting）：
op_kernel/
├── moe_init_routing.cpp          ← MemBase 入口
├── moe_init_routing_apt.cpp      ← RegBase 入口 ✓
├── moe_common.h                  ← MemBase 实现
└── arch35/                        ← RegBase 实现 ✓
    └── moe_common.h

不支持 ascend950 的算子（如 MoeFinalizeRouting）：
op_kernel/
├── moe_finalize_routing.cpp      ← 仅有 MemBase 入口
├── moe_finalize_routing_common.h
├── moe_finalize_routing_fp.h
└── （无 _apt.cpp，无 arch35/ 目录）✗
```

***

## 五、算子迁移指南：从 910b 迁移到 950

### 5.1 迁移检查清单

将一个仅支持 910b/910\_93 的算子迁移到支持 950，需要完成以下步骤：

#### Step 1：在 `_def.cpp` 中添加 950 配置

```cpp
// 在已有的 AddConfig("ascend910b") 和 AddConfig("ascend910_93") 之后添加：

// 方案A：950 使用与 910b 相同的配置（简单场景，算子无架构差异）
this->AICore().AddConfig("ascend950");

// 方案B：950 使用独立配置（常见场景）
OpAICoreConfig regbaseCfg;
regbaseCfg.DynamicCompileStaticFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .ExtendCfgInfo("opFile.value", "算子名_apt");   // ← 关键：指向 _apt.cpp
this->AICore().AddConfig("ascend950", regbaseCfg);
```

#### Step 2：创建 `_apt.cpp` kernel 入口文件

```cpp
// 文件：op_kernel/算子名_apt.cpp
// 基于 算子名.cpp 修改，主要改动：
// 1. 将 #include "xxx.h" 改为 #include "arch35/xxx.h"
// 2. 移除 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)
// 3. 添加 __NPU_ARCH__ 条件编译（如需要）

#include "arch35/算子名_base.h"
// ... 其他 arch35/ 下的头文件

using namespace AscendC;
extern "C" __global__ __aicore__ void 算子名(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // kernel 实现
}
```

#### Step 3：创建 `arch35/` 目录下的 kernel 实现文件

- 将根目录下的 `.h` 文件复制到 `arch35/` 目录
- 根据 RegBase 架构特点进行适配修改：
  - 移除 AIV 相关的代码路径
  - 调整 UB 空间计算（预留 SIMT 空间）
  - 使用 `__NPU_ARCH__` 宏进行条件编译
  - 适配 950 新增的数据类型（如 INT4/HIFLOAT8/FLOAT8\_E5M2/FLOAT8\_E4M3FN）

#### Step 4：适配 Tiling 逻辑

```cpp
// 在 tiling.cpp 的 GetPlatformInfo() 中添加架构判断
if (Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_)) {
    // RegBase 架构的 Tiling 策略
    aicoreParams_.ubSize = ubSizePlatForm - SIMT_UB_SIZE_BYTE;  // 预留 SIMT 空间
    // ... 其他 RegBase 特有调整
}
```

#### Step 5：添加 950 的编译配置

在 `op_host/CMakeLists.txt` 中添加 950 的编译选项：

```cmake
if(CONDITION_UNIT STREQUAL "ascend950")
    add_ops_compile_options(
        OP_NAME 算子名
        OPTIONS --cce-auto-sync=on
        -Wno-deprecated-declarations
        -Werror
        -mllvm
        -cce-aicore-dcci-before-kernel-end=false   # 950 特有选项
    )
else()
    add_ops_compile_options(
        OP_NAME 算子名
        OPTIONS --cce-auto-sync=on
        -Wno-deprecated-declarations
        -Werror
    )
endif()
```

在 `op_host/config/ascend950/` 目录下添加配置文件：

- `算子名_simplified_key.ini`
- `算子名_binary.json`

#### Step 6：添加 950 的数据类型支持（可选）

950 支持更多量化数据类型，可在 `_def.cpp` 的 950 配置中扩展：

```cpp
// 950 配置中可添加的数据类型
config_950.Input("k_cache")
    .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8,
               ge::DT_HIFLOAT8, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN})
```

### 5.2 迁移常见问题

#### Q1：910b 和 950 的 kernel 能否共用同一份代码？

**可以，但需要条件编译**。如果架构差异较小，可以在同一份 `.cpp` 中用 `__NPU_ARCH__` 宏区分：

```cpp
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    // 950 专用路径
#else
    // 910b/910_93 路径
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#endif
```

但如果差异较大（如排序算法、内存布局完全不同），建议使用 `_apt.cpp` + `arch35/` 的分离模式。

#### Q2：为什么 950 的 kernel 不使用 `KERNEL_TYPE_MIX_AIV_1_0`？

因为 950（RegBase 架构）使用 SIMT 标量计算模式，不依赖 AIV（Vector Core）混合计算。MemBase 架构的 910b/910\_93 使用 AIC + AIV 混合模式来加速向量运算。

#### Q3：`SIMT_UB_SIZE_BYTE` 是什么？

RegBase 架构预留了一部分 UB（Unified Buffer）空间给 SIMT 引擎使用，因此 Tiling 计算可用 UB 时需要减去这部分：

```cpp
constexpr int64_t SIMT_UB_SIZE_BYTE = 40960;  // 40KB 预留给 SIMT
aicoreParams_.ubSize = ubSizePlatForm - SIMT_UB_SIZE_BYTE;
```

#### Q4：如何快速判断一个算子是否已支持 950？

```bash
# 方法1：检查 _def.cpp 中是否有 AddConfig("ascend950")
grep -r "AddConfig.*ascend950" 算子目录/op_host/

# 方法2：检查是否有 _apt.cpp 和 arch35/ 目录
ls 算子目录/op_kernel/*_apt.cpp
ls 算子目录/op_kernel/arch35/

# 方法3：检查 opFile.value 是否有 _apt 后缀
grep -r "opFile.*_apt" 算子目录/op_host/
```

***

## 六、算子分析工作流

### 6.1 分析一个算子的标准流程

```
1. 定位算子目录
   └→ 在 ops-transformer/ops-nn/ops-math/ops-cv 中搜索算子名

2. 读取 _def.cpp
   └→ 确认支持的芯片架构（AddConfig）
   └→ 确认 opFile.value（kernel 入口文件映射）
   └→ 确认支持的数据类型
   └→ 确认动态Shape/动态Rank等特性标志

3. 分析 kernel 目录结构
   └→ 是否有 _apt.cpp → 判断是否支持 950
   └→ 是否有 arch35/ 目录 → 判断是否有 RegBase 专用实现
   └→ 对比根目录和 arch35/ 下的同名文件差异

4. 分析 tiling 逻辑
   └→ 是否有 IsRegbaseSocVersion() 判断 → 架构差异化 Tiling
   └→ TilingKey 的含义和分支
   └→ UB/L1 空间分配策略

5. 分析 CMakeLists.txt
   └→ 950 是否有特殊编译选项
   └→ 编译依赖关系
```

### 6.2 Benchmark 算子名与仓中算子名的映射技巧

Benchmark 中的算子名（CamelCase）与仓中目录名（snake\_case）的映射规则：

| Benchmark 命名模式 | 仓中命名模式       | 示例                                                     |
| -------------- | ------------ | ------------------------------------------------------ |
| CamelCase      | snake\_case  | `GroupNormSwish` → `group_norm_swish`                  |
| 含 Backward 后缀  | 加 `_grad` 后缀 | `...Backward` → `..._grad`                             |
| 含 Fused 前缀     | 可能省略         | `FusedAddRmsnorm` → `add_rms_norm`                     |
| 含 With/And 连接词 | 用下划线替代       | `RopeWithQkNormAndKvCache` → `qkv_rms_norm_rope_cache` |
| 含 NPU 前缀       | 省略 NPU       | `NPURotaryMul` → `rotary_position_embedding`           |

### 6.3 关键参考文件

| 文件                                         | 用途                                           |
| ------------------------------------------ | -------------------------------------------- |
| `ops-transformer/cmake/level2_ops_list`    | 所有 Level2 算子的 ACLNN API 头文件列表，是算子映射的权威参考     |
| `common/src/tiling_base/tiling_util.cpp`   | `IsRegbaseSocVersion()` 的实现，定义了 RegBase 架构集合 |
| `common/include/tiling_base/tiling_util.h` | Tiling 工具函数声明                                |

***

## 七、CANN 开源仓库组织

### 7.1 四大算子仓库

| 仓库                  | 定位                 | 典型算子类别                                                      |
| ------------------- | ------------------ | ----------------------------------------------------------- |
| **ops-transformer** | Transformer 模型专用算子 | MoE 路由、RoPE 位置编码、Attention 融合、MHC 多头选择                      |
| **ops-nn**          | 神经网络基础算子           | Norm（LayerNorm/RMSNorm/GroupNorm）、Quant 量化、Index 操作、VFusion |
| **ops-math**        | 数学运算算子             | FFT、随机数、三角函数                                                |
| **ops-cv**          | 计算机视觉算子            | 卷积、池化、图像处理                                                  |

### 7.2 其他相关仓库

| 仓库                       | 说明                           |
| ------------------------ | ---------------------------- |
| ascend-transformer-boost | Transformer 推理加速库，包含更高级的融合算子 |
| cann                     | CANN 主仓库，包含编译框架和运行时          |
| ascendc-kernelgen-data   | 算子 Benchmark 数据和测试用例         |

### 7.3 开源地址

- GitCode: <https://gitcode.com/cann>
- AtomGit: <https://atomgit.com/cann>

***

## 八、附录：精确匹配算子芯片支持情况速查表

| 算子                     | ascend910b | ascend910\_93 | ascend950 | \_apt.cpp | arch35/ |
| ---------------------- | :--------: | :-----------: | :-------: | :-------: | :-----: |
| GroupNormSwish         |      ✓     |       ✓       |     ✓     |     ✓     |    ✓    |
| MoeComputeExpertTokens |      ✓     |       ✓       |     ✓     |     -     |    -    |
| MoeInitRouting         |      ✓     |       ✓       |     ✓     |     ✓     |    ✓    |
| MoeFinalizeRouting     |      ✓     |       ✓       |     ✗     |     ✗     |    ✗    |
| MoeGatingTopKSoftmax   |      ✓     |       ✓       |     ✓     |     ✓     |    -    |
| SwigluQuant            |      ✓     |       ✓       |     ✓     |     -     |    -    |
| DequantSwigluQuant     |      ✓     |       ✓       |     ✓     |     ✓     |    -    |
| KvRmsnormRopeCache     |      ✓     |       ✓       |     ✓     |     ✓     |    -    |
| InterleaveRope         |      ✓     |       ✓       |     ✗     |     ✗     |    ✗    |

> 注：`_apt.cpp` 和 `arch35/` 列中 "-" 表示该算子 950 配置使用默认 opFile（与 910b 相同的 kernel 入口），未使用独立的 RegBase 实现文件。这种情况下 950 和 910b 共享同一份 kernel 代码。

***

## 九、220x → 351x 算子迁移实战经验

> 本章综合了 `asc-devkit` 官方迁移文档、CANN 开源算子仓库实际代码对比、以及 `skill.md` 中索引的迁移指导，系统整理 910b/910\_93（220x 架构）迁移到 950（351x 架构）的完整改动清单。

### 9.1 架构变更全景

#### 9.1.1 核心架构差异

| 维度             | 220x（910b/910\_93）      | 351x（950）                                                                 |
| -------------- | ----------------------- | ------------------------------------------------------------------------- |
| NPU 架构代号       | DAV\_C220               | DAV\_3510 / DAV\_5102                                                     |
| Vector Core 架构 | **MemBase**（基于 UB 内存操作） | **Regbase**（基于 Register 寄存器操作）                                            |
| 编程模式           | SIMD 编程                 | SIMD + **SIMT** 编程 + SIMD/SIMT 混合编程                                       |
| AIC:AIV 核比     | 1:1                     | 1:2（AIV 核数翻倍）                                                             |
| UB 容量          | 基础容量                    | **容量提升**                                                                  |
| 新增存储           | -                       | **SSBuffer**（AIC/AIV 核间通信）、**SIMD Register File**（中间结果无需回写 UB）            |
| SIMT 硬件        | -                       | SIMT DCache（128KB，复用 UB）、Warp Scheduler（4个/AIV）、SIMT Register File（128KB） |

#### 9.1.2 数据通路变更（关键！）

```
220x 数据通路:
  GM ←→ UB ←→ L1 ←→ L0A/L0B ←→ L0C → GM
  GM → L0A/L0B（直通，已删除）
  L1 → GM（直通，已删除）

351x 数据通路:
  GM ←→ UB ←→ L1 ←→ L0A/L0B ←→ L0C → GM
  UB → L1（新增！）
  L0C → UB（新增！）
  GM → L0A/L0B（已删除，需拆分为 GM→L1→L0A/L0B）
  L1 → GM（已删除，需通过 Mmad+Fixpipe 绕行）
  ND-DMA 指令（新增，支持更灵活的多维搬运）
```

**删除的通路及替代方案**：

| 删除的通路           | 影响的 API             | 替代方案                                                     |
| --------------- | ------------------- | -------------------------------------------------------- |
| L1 Buffer → GM  | DataCopy/DumpTensor | 纯 Cube 场景：分配单位矩阵，Mmad 输出到 L0C，Fixpipe 到 GM；融合场景：L1→UB→GM |
| GM → L0A Buffer | LoadData            | 拆分为两步：GM → L1 Buffer → L0A Buffer                        |
| GM → L0B Buffer | LoadData            | 拆分为两步：GM → L1 Buffer → L0B Buffer                        |

**新增的通路**：

| 新增的通路           | 影响的 API         | 优势                         |
| --------------- | --------------- | -------------------------- |
| UB → L1 Buffer  | DataCopy        | 无需 UB→GM→L1 绕行，减少一次 GM 访问  |
| L0C Buffer → UB | Fixpipe         | 无需 L0C→GM→UB 绕行，减少一次 GM 访问 |
| ND-DMA 指令       | DataCopy（ISASI） | 支持更灵活的多维 Stride 搬运         |

### 9.2 API 替换与适配

#### 9.2.1 矢量计算 API 适配

**Subnormal 浮点数处理（重要！）**

351x 架构**默认不支持 Subnormal**（次正规浮点数），Subnormal 数在计算中被视为 0。涉及以下 API：

| API                             | 适配方式                            |
| ------------------------------- | ------------------------------- |
| `Ln` / `Exp` / `Sqrt` / `Rsqrt` | 通过 `XxxConfig` 结构体的 `algo` 参数配置 |
| `Div` / `Reciprocal`            | 同上                              |

```cpp
// 220x 写法（默认支持 Subnormal）
AscendC::Ln(dstLocal, srcLocal, count);

// 351x 写法（需显式配置 Subnormal 模式）
constexpr AscendC::LnConfig CONFIG = {
    AscendC::LnAlgo::PRECISION_1ULP_FTZ_FALSE  // 支持 Subnormal
};
AscendC::Ln<T, CONFIG>(dstLocal, srcLocal, count);

// 如果不需要 Subnormal 精度，使用默认配置即可（性能更好）
// constexpr AscendC::LnConfig CONFIG = { AscendC::LnAlgo::INTRINSIC };
```

**高维切分模式性能变化**

351x 的 Regbase 架构中，Vector Core 从 MemBase 切换到 Regbase，基础 API 高维切分模式部分场景**性能降低**。原因：Regbase 架构中掩码值从特殊掩码寄存器读取改为转化为 MaskReg 传入 Vector 计算单元。

**建议**：对性能敏感的算子，在 351x 上优先使用 SIMT 编程模式或高阶 API。

#### 9.2.2 数据搬运 API 适配

**DataCopy：L1→GM 通路删除**

```cpp
// 220x 写法（直接从 L1 搬运到 GM）
AscendC::DataCopy(gmTensor, l1Tensor, dataCopyParams);  // L1 → GM

// 351x 替代方案1：纯 Cube 场景（通过 Mmad+Fixpipe 绕行）
// Step1: 分配单位矩阵 B 到 L1
// Step2: LoadData A 从 L1 到 L0A，LoadData B 从 L1 到 L0B
// Step3: Mmad(A, B) → L0C
// Step4: Fixpipe L0C → GM

// 351x 替代方案2：Vector+Cube 融合场景
// L1 → UB → GM（利用新增的 L0C→UB 或 UB→L1 通路）
```

**LoadData：GM→L0A/L0B 通路删除**

```cpp
// 220x 写法（直接从 GM 加载到 L0A）
AscendC::LoadData(l0aTensor, gmTensor, loadDataParams);  // GM → L0A

// 351x 写法（拆分为两步）
// Step1: GM → L1
AscendC::DataCopy(l1Tensor, gmTensor, nd2nzParams);
// Step2: L1 → L0A
AscendC::LoadData(l0aTensor, l1Tensor, loadDataParams);
```

**SetLoadDataBoundary：不再支持**

```cpp
// 220x 写法（设置 L1 边界值实现循环读取）
AscendC::SetLoadDataBoundary(boundaryValue);

// 351x 替代方案：手动拆分多条 LoadData 指令，手动绕回
// 多次调用 LoadData，每次设置不同的目的地址偏移
AscendC::LoadData(a2, leftMatrix, loadData3dParamsPro);
AscendC::LocalTensor<T> a3 = a2[256];
AscendC::LoadData(a3, leftMatrix, loadData3dParamsPro);
AscendC::LocalTensor<T> a4 = a2[512];
AscendC::LoadData(a4, leftMatrix, loadData3dParamsPro);
```

**InitConstValue：不支持初始化 L0A/L0B**

```cpp
// 220x 写法
AscendC::InitConstValue(l0aTensor, size, 0);  // 初始化 L0A

// 351x：不支持直接初始化 L0A/L0B 上的 LocalTensor
// 替代方案：在 L1 或 UB 上初始化后搬运到 L0A/L0B
```

#### 9.2.3 矩阵计算 API 适配

**L0A 分形变更：ZZ → NZ**

| 矩阵     | 220x 分形  | 351x 分形      |
| ------ | -------- | ------------ |
| A（L0A） | ZZ（内行外行） | **NZ**（内行外列） |
| B（L0B） | ZN（内列外行） | ZN（不变）       |
| C（L0C） | NZ（内行外列） | NZ（不变）       |

```cpp
// 220x 写法（L1→L0A 时做 Nz2Zz 分形转换）
for (int i = 0; i < mBlocks; ++i) {
    AscendC::LoadData2DParams loadDataParams;
    loadDataParams.repeatTimes = kBlocks;
    loadDataParams.srcStride = mBlocks;
    loadDataParams.ifTranspose = false;
    AscendC::LoadData(a2Local[dstOffset], a1Local[srcOffset], loadDataParams);
    srcOffset += 16 * 16;
    dstOffset += k * 16;
}

// 351x 写法（L1→L0A 不需要分形转换，参数需修改）
AscendC::LoadData2DParams loadDataParams;
loadDataParams.repeatTimes = m * k / 512;  // 小z矩阵的个数
loadDataParams.srcStride = 1;              // 小z矩阵之间的间隔
loadDataParams.dstGap = 0;
loadDataParams.ifTranspose = false;
AscendC::LoadData(a2Local, a1Local, loadDataParams);
```

**int4b\_t 数据类型不支持**

```cpp
// 220x 写法（直接使用 int4b_t 进行 Cube 计算）
AscendC::Mmad(cLocal, aInt4Local, bInt4Local, mmadParams);

// 351x 替代方案：先 Cast 为 int8_t 再计算
// Step1: Vector Core 上 int4b_t → half → int8_t
AscendC::Cast<half, AscendC::int4b_t>(tmpTensor, int4SrcLocal, AscendC::RoundMode::CAST_NONE, count * 2);
AscendC::Cast<int8_t, half>(dstLocal, tmpTensor, AscendC::RoundMode::CAST_CEIL, count * 2);
// Step2: 使用 int8_t 进行 Mmad 计算
AscendC::Mmad(cLocal, aInt8Local, bInt8Local, mmadParams);
```

**4:2 结构化稀疏不支持**

```cpp
// 220x 写法
AscendC::LoadDataWithSparse(l0bTensor, l1Tensor, sparseParams);
AscendC::MmadWithSparse(cLocal, aLocal, bLocal, mmadParams);

// 351x 替代方案：使用稠密矩阵计算
AscendC::LoadData(l0bTensor, l1Tensor, loadDataParams);  // 不调用 LoadDataWithSparse
AscendC::Mmad(cLocal, aLocal, bLocal, mmadParams);       // 使用 Mmad 替代 MmadWithSparse
```

#### 9.2.4 高阶 API 兼容性

**高阶 API 总体兼容 220x**，部分 API 在 351x 上有扩展：

| API 类别                            | 兼容性       | 351x 扩展                           |
| --------------------------------- | --------- | --------------------------------- |
| 数学计算（Sin/Cos/Log 等）               | ✓ 兼容      | 部分扩展算法配置（高精度/高性能选择）               |
| 激活函数（SoftMax/Gelu/Silu 等）         | ✓ 兼容      | -                                 |
| 归一化（LayerNorm/RmsNorm 等）          | ✓ 兼容      | 部分扩展 bfloat16\_t、求方差等             |
| 量化（AscendQuant/Dequant/AntiQuant） | ✓ 兼容      | 扩展 FP8/HiFloat8/FP4 量化类型          |
| 归约（Sum/Mean 等）                    | ✓ 兼容      | 部分扩展 int32/int64 类型               |
| Matmul                            | ✓ 兼容      | 新增 FP8/HiFloat8/BF16 Bias 等数据类型组合 |
| 卷积类高阶 API                         | ✗ **不支持** | 351x 不支持卷积计算类高阶 API               |

**Matmul 数据类型变更**：

| 变更类型   | 数据类型组合                                              | 说明                        |
| ------ | --------------------------------------------------- | ------------------------- |
| **删除** | int4b\_t × int4b\_t → int32\_t                      | 351x 不支持，需 Cast 为 int8\_t |
| **新增** | fp8\_e4m3fn\_t / fp8\_e5m2\_t × 同 → half/bf16/float | 351x 新增 FP8 矩阵乘           |
| **新增** | hifloat8\_t × hifloat8\_t → half/bf16/float         | 351x 新增 HiFloat8 矩阵乘      |
| **新增** | half/bf16/float × 同 + bf16 bias                     | 351x 新增 BF16 Bias 支持      |

### 9.3 Workspace 分配变更

#### 9.3.1 UB 空间分配差异

```cpp
// Tiling 阶段获取 UB 大小
auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
uint64_t ubSizePlatForm;
ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);

// 220x（910b/910_93）：UB 全部可用
aicoreParams_.ubSize = ubSizePlatForm;

// 351x（950）：需预留 SIMT DCache 空间
if (Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_)) {
    aicoreParams_.ubSize = ubSizePlatForm - SIMT_UB_SIZE_BYTE;  // 预留 40KB 给 SIMT
}
```

**关键常量**：

```cpp
constexpr int64_t SIMT_UB_SIZE_BYTE = 40960;  // 40KB，SIMT DCache 复用 UB
```

#### 9.3.2 UB Bank 结构变更

| 维度               | 220x             | 351x             |
| ---------------- | ---------------- | ---------------- |
| Bank Group 数     | 16               | 8                |
| 每 Group 的 Bank 数 | 3                | 2                |
| 每 Bank 大小        | 4KB              | **16KB**         |
| 总 UB 容量          | 16×3×4KB = 192KB | 8×2×16KB = 256KB |

**影响**：如果算子代码中有手动计算 UB 偏移来避免 bank 冲突的逻辑，需要根据新的 bank 结构重新调整。

#### 9.3.3 L1 Buffer 边界值删除

351x 删除了 L1 Buffer 的边界值设定寄存器，`SetLoadDataBoundary` 接口不再支持。如果 220x 代码中使用了 L1 边界值实现循环读取，需要改为手动拆分多条 LoadData 指令。

### 9.4 Kernel 编程模式变更

#### 9.4.1 SIMD → SIMT 编程模式

351x 架构新增 SIMT（Single Instruction Multiple Thread）编程模式，这是与 220x 最大的编程范式差异。

**SIMD 编程（220x 兼容）**：

```cpp
// 传统 SIMD kernel 入口
extern "C" __global__ __aicore__ void kernel_name(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 单线程控制整个 AICore
    // 数据从 UB 加载，Vector 计算，结果写回 UB
}
```

**SIMT 编程（351x 新增）**：

```cpp
// SIMT kernel 入口
__global__ void kernel_name(float* x, float* y, float* z, uint64_t total_length)
{
    // 多线程并行，每个线程有独立寄存器和栈
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_length) return;
    z[idx] = x[idx] + y[idx];
}

// Host 侧调用
kernel_name<<<numBlocks, threadsPerBlock, dynUBufSize, stream>>>(args...);
```

**SIMT 内存层级**：

| 内存类型     | 线程作用域         | 生命周期 | 物理位置        |
| -------- | ------------- | ---- | ----------- |
| 全局内存（GM） | Grid（所有线程）    | 应用程序 | Device      |
| 共享内存（UB） | Block（线程块内共享） | 核函数  | Vector Core |
| 寄存器      | Thread（线程私有）  | 核函数  | Vector Core |
| 栈        | Thread（线程私有）  | 核函数  | Device      |

**SIMT Register File**：总容量 128KB，每个 Thread 可用寄存器数与 Thread 数量相关：

- 1\~256 条 Thread：127 个 Register
- 257\~512 条 Thread：64 个 Register
- 513\~1024 条 Thread：32 个 Register
- 1025\~2048 条 Thread：16 个 Register

#### 9.4.2 KERNEL\_TASK\_TYPE 变更

```cpp
// 220x（910b/910_93）kernel 入口：使用 AIV 混合模式
extern "C" __global__ __aicore__ void moe_init_routing(...)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);  // AIC + AIV 混合
    if (g_coreType == AIC) { return; }  // AIC 核直接返回，只在 AIV 核执行
    // ...
}

// 351x（950）kernel 入口：使用默认 AICore 模式
extern "C" __global__ __aicore__ void moe_init_routing(...)
{
    // 无 KERNEL_TASK_TYPE_DEFAULT，使用默认模式
    // 无 g_coreType 判断
    // ...
}
```

#### 9.4.3 条件编译适配

```cpp
// 在 _apt.cpp 中使用 __NPU_ARCH__ 宏进行架构判断
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    // DAV_3510 架构专用路径（如使用 SIMT 标量计算）
    MoeSrcToDstSimtOp srcToDstSimtOp;
    srcToDstSimtOp.Init(expandedRowIdx, userWS, t);
    srcToDstSimtOp.Process();
#else
    // 其他 RegBase 架构路径（使用传统 Vector 计算）
    TPipe srcToDstPipe;
    MoeSrcToDstOp srcToDstOp;
    srcToDstOp.Init(expandedRowIdx, userWS, t, &srcToDstPipe);
    srcToDstOp.Process();
#endif
```

### 9.5 编译配置变更

#### 9.5.1 CMakeLists.txt 编译选项

```cmake
# op_host/CMakeLists.txt
set(CONDITION_UNIT ${ASCEND_COMPUTE_UNIT})

if(CONDITION_UNIT STREQUAL "ascend950")
    add_ops_compile_options(
        OP_NAME 算子名
        OPTIONS --cce-auto-sync=on
        -Wno-deprecated-declarations
        -Werror
        -mllvm
        -cce-aicore-dcci-before-kernel-end=false   # 950 特有！
    )
else()
    add_ops_compile_options(
        OP_NAME 算子名
        OPTIONS --cce-auto-sync=on
        -Wno-deprecated-declarations
        -Werror
    )
endif()
```

**950 特有编译选项**：`-cce-aicore-dcci-before-kernel-end=false`，用于控制 DCCI（Data Cache Clean Invalidate）指令的插入时机。

#### 9.5.2 NPU 架构版本号

```cmake
# 编译命令行或 CMakeLists.txt 中指定 NPU 架构
# 220x
--npu-arch=dav-c220

# 351x
--npu-arch=dav-3510
```

### 9.6 同步机制变更

#### 9.6.1 新增 Mutex 能力

351x 新增 Mutex 用于核内异步流水指令之间的同步，功能类似 CPU 中的锁机制。

```cpp
// 351x 新增：Mutex 锁机制
AscendC::Mutex mutex;
mutex.Lock();     // 锁定指定流水
// ... 临界区操作
mutex.Unlock();   // 释放流水
```

#### 9.6.2 新增核间同步控制模式

```cpp
// 351x 新增：AIV0 与 AIV1 可单独触发 AIC 等待
AscendC::CrossCoreSetFlag<AscendC::HardEvent::AIV_AIC>(EVENT_ID0);   // AIV 触发 AIC 等待
AscendC::CrossCoreWaitFlag<AscendC::HardEvent::AIV_AIC>(EVENT_ID0);  // AIC 等待 AIV
```

### 9.7 迁移检查清单（完整版）

将一个 220x 算子迁移到 351x，按以下清单逐项检查：

#### A. \_def.cpp 配置层

- [ ] 添加 `AddConfig("ascend950", regbaseCfg)`
- [ ] 设置 `opFile.value` 为 `"算子名_apt"`（如需独立 kernel）
- [ ] 添加 950 支持的数据类型（FP8/HiFloat8/INT4 等）
- [ ] 检查是否需要独立的 `OpAICoreConfig` 配置

#### B. Kernel 代码层

- [ ] 创建 `算子名_apt.cpp` 入口文件
- [ ] 将 `#include "xxx.h"` 改为 `#include "arch35/xxx.h"`
- [ ] 移除 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)`
- [ ] 移除 `if (g_coreType == AIC) { return; }` 判断
- [ ] 检查 DataCopy 是否使用了 L1→GM 通路（需替换）
- [ ] 检查 LoadData 是否使用了 GM→L0A/L0B 通路（需拆分）
- [ ] 检查是否使用了 `SetLoadDataBoundary`（需替换为手动拆分）
- [ ] 检查是否使用了 `InitConstValue` 初始化 L0A/L0B（需替换）
- [ ] 检查 L0A 分形是否为 ZZ 格式（需改为 NZ）
- [ ] 检查是否使用了 int4b\_t 进行 Cube 计算（需 Cast 为 int8\_t）
- [ ] 检查是否使用了 4:2 稀疏矩阵（需改为稠密计算）
- [ ] 检查矢量计算 API 是否需要配置 Subnormal 模式
- [ ] 考虑是否使用 SIMT 编程模式优化性能
- [ ] 创建 `arch35/` 目录下的实现头文件

#### C. Tiling 层

- [ ] 添加 `IsRegbaseSocVersion()` 判断
- [ ] 调整 UB 可用空间（减去 SIMT\_UB\_SIZE\_BYTE）
- [ ] 调整排序/计算粒度参数（如 mrgSortListMaxElement 从 1024 改为 2048）
- [ ] 检查 UB bank 冲突避免逻辑是否需要适配新 bank 结构

#### D. 编译配置层

- [ ] 在 `op_host/CMakeLists.txt` 中添加 950 编译选项
- [ ] 添加 `-cce-aicore-dcci-before-kernel-end=false` 选项
- [ ] 创建 `op_host/config/ascend950/` 目录及配置文件
- [ ] 设置 `--npu-arch=dav-3510`

#### E. 数据类型扩展（可选）

- [ ] 考虑添加 FP8（fp8\_e4m3fn\_t / fp8\_e5m2\_t）支持
- [ ] 考虑添加 HiFloat8（hifloat8\_t）支持
- [ ] 考虑添加 INT4（int4b\_t → int8\_t Cast 路径）支持
- [ ] 考虑添加 BF16 Bias 的 Matmul 支持

### 9.8 参考文档索引

| 文档             | 路径                                                                   | 核心内容                                |
| -------------- | -------------------------------------------------------------------- | ----------------------------------- |
| 兼容性说明          | `asc-devkit/docs/guide/兼容性迁移指南/兼容性说明.md`                             | API 兼容策略总览                          |
| 220x→351x 架构变更 | `asc-devkit/docs/guide/兼容性迁移指南/351x架构迁移指导/220x到351x架构变更.md`          | 搬运/计算/存储/同步变更详表                     |
| 基础 API 迁移指导    | `asc-devkit/docs/guide/兼容性迁移指南/351x架构迁移指导/220x迁移351x指导/基础API迁移指导.md` | Subnormal/DataCopy/LoadData/Mmad 适配 |
| 高阶 API 迁移指导    | `asc-devkit/docs/guide/兼容性迁移指南/351x架构迁移指导/220x迁移351x指导/高阶API迁移指导.md` | Matmul/量化/归一化 API 兼容性               |
| 算子编译迁移指导       | `asc-devkit/docs/guide/兼容性迁移指南/351x架构迁移指导/220x迁移351x指导/算子编译迁移指导.md`  | 编译配置和 AddConfig 适配                  |
| NPU 架构版本 351x  | `asc-devkit/docs/guide/编程指南/硬件实现/架构规格/NPU架构版本351x.md`                | 351x 硬件架构详述                         |
| SIMT 编程模型      | `asc-devkit/docs/guide/编程指南/编程模型/AI-Core-SIMT编程/`                    | SIMT 核函数/内存/同步/线程                   |
| 如何选择 API       | `asc-devkit/docs/asc_how_to_choose_api.md`                           | 基础 API vs 高阶 API vs C API 选型        |

