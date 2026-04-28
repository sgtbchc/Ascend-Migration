# MoeComputeExpertTokens 迁移改造分析

## 1. 算子基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | MoeComputeExpertTokens |
| 所在仓库 | ops-transformer |
| 仓库路径 | moe/moe_compute_expert_tokens |
| 芯片支持 | ascend910b ✓ / ascend910_93 ✓ / ascend950 ✓ |
| 迁移类型 | **零改动迁移**（950 与 910b 共享同一份配置和 kernel） |
| 算子类型 | **Vector 算子** |
| 计算单元 | AIV（Vector Core） |
| 数据通路 | GM↔UB |
| 量化类型 | 无量化 |

## 2. _def.cpp 配置层改动

### 2.1 三芯片共享同一配置

```cpp
OpAICoreConfig aicore_config;
aicore_config.DynamicCompileStaticFlag(true)
    .DynamicFormatFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .NeedCheckSupportFlag(false)
    .PrecisionReduceFlag(true)
    .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");

this->AICore().AddConfig("ascend910b", aicore_config);
this->AICore().AddConfig("ascend910_93", aicore_config);
this->AICore().AddConfig("ascend950", aicore_config);  // 直接复用！
```

**关键特征**：950 直接复用 910b 的 `aicore_config`，无独立配置，无 `opFile.value` 设置。

## 3. Kernel 代码层改动

### 3.1 文件结构

```
op_kernel/
├── moe_compute_expert_tokens.cpp          # 唯一入口（910b/910_93/950 共用）
├── moe_compute_expert_tokens_int32_l.h    # 大规模实现
├── moe_compute_expert_tokens_int32_m.h    # 中规模实现
└── moe_compute_expert_tokens_int32_ss.h   # 小规模实现
```

**无 `_apt.cpp`**，**无 `arch35/` 目录**。

### 3.2 Kernel 入口分析

```cpp
extern "C" __global__ __aicore__ void moe_compute_expert_tokens(...)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);  // AIV 混合模式
    // ...
}
```

该算子使用了 `KERNEL_TYPE_MIX_AIV_1_0`，但在 950 上仍可运行，说明 950 的编译系统对这种模式有兼容处理。

## 4. 迁移改造总结

| 改动维度 | 具体内容 | 复杂度 |
|---------|---------|--------|
| _def.cpp | 无改动（直接复用 910b 配置） | 无 |
| Kernel 入口 | 无改动（共享同一份 .cpp） | 无 |
| Kernel 实现 | 无 arch35/ 目录 | 无 |
| Tiling | 无改动 | 无 |
| 编译配置 | 无改动 | 无 |
| 数据类型 | 无扩展（仅 INT32） | 无 |

## 5. 注意事项

1. 这是**最简单的迁移类型**：950 完全复用 910b 的配置和 kernel，零代码改动
2. 该算子仅处理 INT32 数据类型（sorted_experts → total_rows_before_expert），不涉及浮点计算，因此不存在 Subnormal 问题
3. 使用 `KERNEL_TYPE_MIX_AIV_1_0` 在 950 上运行时，编译器会自动处理 AIC/AIV 核的调度差异
4. 如果未来需要性能优化，可考虑为 950 创建独立的 `_apt.cpp` 和 `arch35/` 实现，利用 SIMT 编程模式
