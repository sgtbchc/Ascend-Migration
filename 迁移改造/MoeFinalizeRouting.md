# MoeFinalizeRouting 迁移改造分析

## 1. 算子基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | MoeFinalizeRouting |
| 所在仓库 | ops-transformer |
| 仓库路径 | moe/moe_finalize_routing |
| 芯片支持 | ascend910b ✓ / ascend910_93 ✓ / ascend950 ✗ |
| 迁移类型 | **待迁移**（950 尚未支持，需新增配置和 kernel） |
| 算子类型 | **Vector 融合算子** |
| 计算单元 | AIV（Vector Core） |
| 数据通路 | GM↔UB |
| 量化类型 | 无量化 |

## 2. _def.cpp 配置层现状

### 2.1 910b/910_93 配置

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
// 无 ascend950 配置！
```

## 3. Kernel 代码层现状

### 3.1 文件结构

```
op_kernel/
├── moe_finalize_routing.cpp              # 唯一入口
├── moe_finalize_routing_common.h         # 公共定义
├── moe_finalize_routing_bf16.h           # BF16 实现
├── moe_finalize_routing_bf16_all_bias.h  # BF16 全 Bias 实现
├── moe_finalize_routing_bf16_cuth.h      # BF16 CutH 实现
├── moe_finalize_routing_bf16_cuth_k2.h   # BF16 CutH K=2
├── moe_finalize_routing_bf16_cuth_k4.h   # BF16 CutH K=4
├── moe_finalize_routing_bf16_cutk.h      # BF16 CutK 实现
├── moe_finalize_routing_fp.h             # FP 实现
├── moe_finalize_routing_fp_cuth.h        # FP CutH 实现
├── moe_finalize_routing_fp_cuth_k2.h     # FP CutH K=2
├── moe_finalize_routing_fp_cuth_k2_optimized.h  # FP CutH K=2 优化版
├── moe_finalize_routing_fp_cuth_k4.h     # FP CutH K=4
├── moe_finalize_routing_fp_cutk.h        # FP CutK 实现
├── moe_finalize_routing_fp_db.h          # FP Double Bias
└── moe_finalize_routing_fp_db_all_bias.h # FP Double Bias 全 Bias
```

**无 `_apt.cpp`**，**无 `arch35/` 目录**。

### 3.2 Kernel 入口分析

```cpp
extern "C" __global__ __aicore__ void moe_finalize_routing(...)
{
    // 无 KERNEL_TASK_TYPE_DEFAULT
    GM_ADDR userWS = GetUserWorkspace(workspace);
    // ... Tiling Key 分发到各种实现
}
```

该算子**未使用** `KERNEL_TYPE_MIX_AIV_1_0`，也没有 `g_coreType` 判断。

### 3.3 BF16 条件编译

```cpp
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    MoeFinalizeRouting::MoeFinalizeRoutingBf16CutK<bfloat16_t> op;
    // ...
#endif
```

已有针对特定架构的 BF16 条件编译保护，说明该算子对架构差异有一定感知。

## 4. 迁移改造方案

### 4.1 _def.cpp 改动

```cpp
// 需新增 950 配置
OpAICoreConfig regbaseCfg;
regbaseCfg.DynamicCompileStaticFlag(true)
    .DynamicFormatFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .NeedCheckSupportFlag(false)
    .PrecisionReduceFlag(true)
    .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
    .ExtendCfgInfo("opFile.value", "moe_finalize_routing_apt");
this->AICore().AddConfig("ascend950", regbaseCfg);
```

### 4.2 Kernel 改动

需创建：
1. `moe_finalize_routing_apt.cpp` - RegBase kernel 入口
2. `arch35/` 目录 - RegBase 适配的实现头文件

### 4.3 关键技术挑战

| 挑战 | 说明 | 难度 |
|------|------|------|
| 多实现变体 | 该算子有 16 个实现头文件（FP/BF16 × CutK/CutH/CutH_K2/CutH_K4/DB/AllBias），每个都需要 RegBase 适配 | **高** |
| 数据通路 | MoeFinalizeRouting 涉及 expanded_x × scales + bias 的融合计算，可能使用 DataCopy L1→GM 通路 | 中 |
| Subnormal | 如果使用 Div/Exp 等浮点 API，需配置 Subnormal 模式 | 低 |
| BF16 支持 | 950 支持 BF16，但需确认 arch35/ 实现中 BF16 路径正确 | 低 |

## 5. 迁移改造总结

| 改动维度 | 具体内容 | 复杂度 |
|---------|---------|--------|
| _def.cpp | 新增 config_950 + opFile.value | 低 |
| Kernel 入口 | 创建 _apt.cpp，修改 include 路径 | 中 |
| Kernel 实现 | 创建 arch35/ 目录，适配 16 个实现头文件 | **高** |
| Tiling | 需添加 IsRegbaseSocVersion() 判断 | 中 |
| 编译配置 | CMakeLists.txt 添加 950 选项 | 低 |
| 数据类型 | 可考虑扩展 FP8/HiFloat8 量化类型 | 可选 |

## 6. 注意事项

1. **实现变体多**：16 个头文件需要逐一适配 RegBase，工作量较大，建议优先适配最常用的 CutK 和 CutH 变体
2. **BF16 条件编译**：现有代码已有 `__NPU_ARCH__ == 3003` 的保护，950 迁移时需确保 BF16 路径在 3510 上可用
3. **融合计算**：MoeFinalizeRouting 的核心是 `expanded_x * scales + bias + skip` 融合，需确认 950 上 Vector 计算的精度和性能
4. **参考 MoeInitRouting**：同属 MoE 模块，可参考 MoeInitRouting 的 SIMT 优化经验
