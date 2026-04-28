# KvRmsnormRopeCache 迁移改造分析

## 1. 算子基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | KvRmsNormRopeCache |
| 所在仓库 | ops-transformer |
| 仓库路径 | posembedding/kv_rms_norm_rope_cache |
| 芯片支持 | ascend910b ✓ / ascend910_93 ✓ / ascend950 ✓ |
| 迁移类型 | **深度迁移**（950 有独立配置、大量扩展数据类型、独立 kernel、溢出模式控制） |
| 算子类型 | **Vector+量化融合算子** |
| 计算单元 | AIV（Vector Core，Register-based MicroAPI） |
| 数据通路 | GM↔UB↔L1 |
| 量化类型 | FP8/HiFloat8/INT8 量化 |

## 2. _def.cpp 配置层改动

### 2.1 910b/910_93 配置

```cpp
// 默认配置，数据类型组合较少
// kv: FP16/BF16（8 组）
// k_cache: FP16/BF16/INT8（8 组）
// ckv_cache: FP16/BF16/INT8（8 组）
```

### 2.2 950 配置

```cpp
// 独立配置，大量扩展数据类型
// 使用静态 vector 定义数据类型组合
static const std::vector<ge::DataType> kCacheDataTypeRegbase = {
    ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8, ge::DT_INT8,
    ge::DT_FLOAT16, ge::DT_BF16,
    ge::DT_HIFLOAT8,      ge::DT_FLOAT16, ge::DT_HIFLOAT8,      ge::DT_HIFLOAT8,
    ge::DT_BF16, ge::DT_HIFLOAT8,
    ge::DT_FLOAT8_E5M2,   ge::DT_FLOAT16, ge::DT_FLOAT8_E5M2,   ge::DT_FLOAT8_E5M2,
    ge::DT_BF16, ge::DT_FLOAT8_E5M2,
    ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT16, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN,
    ge::DT_BF16, ge::DT_FLOAT8_E4M3FN
};
```

**关键特征**：950 新增了 **HiFloat8**、**FP8_E5M2**、**FP8_E4M3FN** 三种量化数据类型用于 k_cache 和 ckv_cache，这是 950 量化能力增强的核心体现。

## 3. Kernel 代码层改动

### 3.1 文件结构对比

| 文件 | 910b/910_93 | 950 |
|------|------------|-----|
| 入口文件 | `kv_rms_norm_rope_cache.cpp` | `kv_rms_norm_rope_cache_apt.cpp` |
| 实现头文件 | `kv_rms_norm_rope_cache_b16_mtp.h` 等（10+ 个） | `arch35/kv_rms_norm_rope_cache_regbase_full_load.h` 等（4 个） |
| 平台定义 | `platform.h` | `arch35/platform.h` |

### 3.2 入口文件关键差异

**910b（kv_rms_norm_rope_cache.cpp）**：
```cpp
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
// 10+ 个实现头文件
// 多种 Tiling Key（1000/1001/1010/1011/2000/2001/3000/3001/3010/4000/4001/5000/5001 等）
// 使用 GET_TILING_DATA_WITH_STRUCT
```

**950（kv_rms_norm_rope_cache_apt.cpp）**：
```cpp
#include "arch35/kv_rms_norm_rope_cache_regbase_full_load.h"
#include "arch35/kv_rms_norm_rope_cache_regbase_recompute.h"

// 溢出模式控制（950 独有！）
#define GLOBAL_OVERFLOW_MODE_CTRL 60
#if (__NPU_ARCH__ == 3510)
    int64_t globalOriOverflowMode = AscendC::GetCtrlSpr<GLOBAL_OVERFLOW_MODE_CTRL, GLOBAL_OVERFLOW_MODE_CTRL>();
#endif
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<GLOBAL_OVERFLOW_MODE_CTRL, GLOBAL_OVERFLOW_MODE_CTRL>(0);
#endif

// 仅 2 种 Tiling Key
if (TILING_KEY_IS(10000)) {
    KvRmsNormRopeCacheRegbaseFullLoad<DTYPE_KV, DTYPE_K_CACHE, DTYPE_CKV_CACHE> op;
} else if (TILING_KEY_IS(20000)) {
    KvRmsNormRopeCacheRegbaseRecompute<DTYPE_KV, DTYPE_K_CACHE, DTYPE_CKV_CACHE> op;
}

// 恢复溢出模式
#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<GLOBAL_OVERFLOW_MODE_CTRL, GLOBAL_OVERFLOW_MODE_CTRL>(globalOriOverflowMode);
#endif
```

### 3.3 核心差异

| 维度 | 910b | 950 |
|------|------|-----|
| 实现策略 | 多种分块策略（MTP/PA/B1SD/BLK_NZ/BNSD 等） | 2 种策略（FullLoad/Recompute） |
| Tiling Key | 15+ 种 | 2 种（10000/20000） |
| 溢出模式控制 | 无 | `GetCtrlSpr`/`SetCtrlSpr`（3510 独有） |
| KERNEL_TASK_TYPE | 无 | `KERNEL_TYPE_AIV_ONLY` |
| 量化数据类型 | INT8 | INT8 + **HiFloat8** + **FP8_E5M2** + **FP8_E4M3FN** |
| 模板参数 | 单模板参数 | 三模板参数（DTYPE_KV, DTYPE_K_CACHE, DTYPE_CKV_CACHE） |

### 3.4 溢出模式控制详解

```cpp
// 950 独有的溢出模式控制
#define GLOBAL_OVERFLOW_MODE_CTRL 60

// 保存原始溢出模式
int64_t globalOriOverflowMode = AscendC::GetCtrlSpr<60, 60>();

// 设置溢出模式为 0（关闭溢出检测）
AscendC::SetCtrlSpr<60, 60>(0);

// ... 执行计算 ...

// 恢复原始溢出模式
AscendC::SetCtrlSpr<60, 60>(globalOriOverflowMode);
```

这是 950 特有的硬件控制接口，用于控制浮点计算溢出时的硬件行为。

## 4. 迁移改造总结

| 改动维度 | 具体内容 | 复杂度 |
|---------|---------|--------|
| _def.cpp | 新增 config_950，扩展量化数据类型 | **高** |
| Kernel 入口 | 创建 _apt.cpp，溢出模式控制 | 中 |
| Kernel 实现 | 创建 arch35/ 目录，全新 RegBase 实现 | **高** |
| Tiling | 全新 Tiling 结构（2 种策略 vs 15+ 种） | **高** |
| 编译配置 | CMakeLists.txt 添加 950 选项 | 低 |
| 数据类型 | 新增 HiFloat8/FP8_E5M2/FP8_E4M3FN | **高** |

## 5. 注意事项

1. **溢出模式控制是 950 独有需求**：`GetCtrlSpr`/`SetCtrlSpr` 是 3510 架构特有的 SPR（Special Purpose Register）控制接口，用于关闭浮点溢出检测以提升性能
2. **量化数据类型扩展**：950 新增 HiFloat8/FP8_E5M2/FP8_E4M3FN 三种量化类型，这是 950 量化推理能力的核心增强
3. **实现策略简化**：950 从 15+ 种分块策略简化为 2 种（FullLoad/Recompute），代码更简洁但需确保性能不退化
4. **三模板参数**：950 使用 `DTYPE_KV, DTYPE_K_CACHE, DTYPE_CKV_CACHE` 三个模板参数，支持 KV 和 Cache 使用不同数据类型
5. **Subnormal**：RMSNorm 涉及 `Rsqrt` 计算，950 上需配置 Subnormal 模式
