# SwigluQuant 迁移改造分析

## 1. 算子基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | SwiGluQuant |
| 所在仓库 | ops-nn |
| 仓库路径 | quant/swi_glu_quant |
| 芯片支持 | ascend910b ✓ / ascend910_93 ✓ / ascend950 ✓ |
| 迁移类型 | **中等迁移**（950 有独立 kernel 入口，但 _def.cpp 共享配置） |
| 算子类型 | **Vector 量化算子** |
| 计算单元 | AIV（Vector Core） |
| 数据通路 | GM↔UB |
| 量化类型 | INT8/INT4 量化 |

## 2. _def.cpp 配置层改动

### 2.1 三芯片共享同一配置

```cpp
this->AICore().AddConfig("ascend910b");
this->AICore().AddConfig("ascend910_93");
this->AICore().AddConfig("ascend950");  // 直接复用！
```

**关键特征**：950 直接复用 910b 的默认配置，无独立 `OpAICoreConfig`，无 `opFile.value` 设置。但 kernel 目录下有 `_apt.cpp` 和 `arch35/`。

**这意味着**：950 的 opFile 默认为 `"swi_glu_quant"`，编译系统会根据 `--npu-arch` 自动选择编译 `_apt.cpp` 还是 `.cpp`。

## 3. Kernel 代码层改动

### 3.1 文件结构对比

| 文件 | 910b/910_93 | 950 |
|------|------------|-----|
| 入口文件 | `swi_glu_quant.cpp` | `swi_glu_quant_apt.cpp` |
| 实现头文件 | `swi_glu_quant.h` / `swi_glu_quant_base.h` / `swi_glu_quant_static.h` | `arch35/swi_glu_quant.h` / `arch35/swi_glu_quant_base.h` / `arch35/swi_glu_quant_static.h` |

### 3.2 入口文件关键差异

**910b（swi_glu_quant.cpp）**：
```cpp
#include "swi_glu_quant.h"
#include "swi_glu_quant_static.h"

// BF16 条件编译保护
#if (!(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))) && (ORIG_DTYPE_X == DT_BF16)
    // BF16 路径
#elif ORIG_DTYPE_X == DT_FLOAT16
    // FP16 路径
#elif ORIG_DTYPE_X == DT_FLOAT
    // FP32 路径
#endif
```

**950（swi_glu_quant_apt.cpp）**：
```cpp
#include "arch35/swi_glu_quant.h"
#include "arch35/swi_glu_quant_static.h"

// BF16 无条件编译保护（950 原生支持 BF16）
#if ORIG_DTYPE_X == DT_BF16
    // BF16 路径
#elif ORIG_DTYPE_X == DT_FLOAT16
    // FP16 路径
#endif

// 新增 KERNEL_TASK_TYPE_DEFAULT
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);  // 纯 AIV 模式
```

### 3.3 核心差异

| 维度 | 910b | 950 |
|------|------|-----|
| BF16 支持 | 条件编译保护（排除 3003/3113 架构） | 直接支持，无保护 |
| FP32 支持 | 支持 | **不支持**（_apt.cpp 中无 FP32 路径） |
| KERNEL_TASK_TYPE | 无 | `KERNEL_TYPE_AIV_ONLY` |
| INT4 输出 | 支持（DT_INT4） | 支持（DT_INT4） |

## 4. 迁移改造总结

| 改动维度 | 具体内容 | 复杂度 |
|---------|---------|--------|
| _def.cpp | 无改动（共享配置） | 无 |
| Kernel 入口 | 创建 _apt.cpp，修改 include 路径 | 低 |
| Kernel 实现 | 创建 arch35/ 目录，适配 RegBase | 中 |
| Tiling | 无改动 | 无 |
| 编译配置 | 需检查 CMakeLists.txt | 低 |
| 数据类型 | 950 不支持 FP32 输入路径 | 需确认 |

## 5. 注意事项

1. **INT4 量化输出**：950 的 Cube 单元不支持 int4b_t，但 SwiGluQuant 的 INT4 输出是量化结果（非 Cube 计算），在 Vector Core 上通过 Cast 实现，950 可正常支持
2. **FP32 路径缺失**：950 的 _apt.cpp 中没有 FP32 输入路径，如果业务需要 FP32 输入，需补充
3. **KERNEL_TYPE_AIV_ONLY**：950 使用纯 AIV 模式，与 910b 的默认模式不同
4. **BF16 原生支持**：950 移除了 BF16 的条件编译保护，简化了代码
5. **Subnormal**：SwiGluQuant 涉及 Swish 激活（Sigmoid × x），如果使用 Exp 计算，需配置 Subnormal 模式
