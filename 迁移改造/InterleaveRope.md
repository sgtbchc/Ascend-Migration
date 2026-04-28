# InterleaveRope 迁移改造分析

## 1. 算子基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | InterleaveRope |
| 所在仓库 | ops-transformer |
| 仓库路径 | posembedding/interleave_rope |
| 芯片支持 | ascend910b ✓ / ascend910_93 ✓ / ascend950 ✗ |
| 迁移类型 | **待迁移**（950 尚未支持，需新增配置和 kernel） |
| 算子类型 | **Vector 算子** |
| 计算单元 | AIV（Vector Core） |
| 数据通路 | GM↔UB |
| 量化类型 | 无量化 |

## 2. _def.cpp 配置层现状

### 2.1 910b/910_93 配置

```cpp
this->AICore().AddConfig("ascend910b");   // 默认配置
this->AICore().AddConfig("ascend910_93"); // 默认配置
// 无 ascend950 配置！
```

数据类型：x/cos/sin/y 均为 FP16/BF16。

## 3. Kernel 代码层现状

### 3.1 文件结构

```
op_kernel/
├── interleave_rope.cpp                    # 唯一入口
├── interleave_rope_b11d.h                 # B11D 实现
├── interleave_rope_b1sd.h                 # B1SD 实现
├── interleave_rope_fixed_bnsd_b11d.h      # Fixed BNSD B11D 实现
└── interleave_rope_split_s.h              # Split S 实现
```

**无 `_apt.cpp`**，**无 `arch35/` 目录**。

### 3.2 Kernel 入口分析

```cpp
extern "C" __global__ __aicore__ void interleave_rope(...)
{
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    // 4 种 Tiling Key
    if (TILING_KEY_IS(1000)) { /* FixedBNSD */ }
    else if (TILING_KEY_IS(2000)) { /* B11D */ }
    else if (TILING_KEY_IS(3000)) { /* B1SD */ }
    else if (TILING_KEY_IS(4000)) { /* SplitS */ }
}
```

该算子**未使用** `KERNEL_TYPE_MIX_AIV_1_0`，是纯 Vector 计算算子。

### 3.3 算子计算逻辑

InterleaveRope 的核心计算：
```
y_even = x_even * cos - x_odd * sin
y_odd  = x_even * sin + x_odd * cos
```
即旋转位置编码（RoPE）的交错实现，纯 Vector 乘加操作。

## 4. 迁移改造方案

### 4.1 _def.cpp 改动

```cpp
OpAICoreConfig regbaseCfg;
regbaseCfg.DynamicCompileStaticFlag(true)
    .DynamicRankSupportFlag(true)
    .DynamicShapeSupportFlag(true)
    .ExtendCfgInfo("opFile.value", "interleave_rope_apt");
this->AICore().AddConfig("ascend950", regbaseCfg);
```

### 4.2 Kernel 改动

需创建：
1. `interleave_rope_apt.cpp` - RegBase kernel 入口
2. `arch35/` 目录 - RegBase 适配的实现头文件

### 4.3 关键技术挑战

| 挑战 | 说明 | 难度 |
|------|------|------|
| 实现变体 | 4 个实现头文件需逐一适配 | 中 |
| 数据通路 | 纯 Vector 算子，无数据通路变更 | 低 |
| Subnormal | 涉及乘法，Subnormal 影响较小 | 低 |
| SIMT 优化 | 可考虑使用 SIMT 模式优化 RoPE 计算 | 可选 |

## 5. 迁移改造总结

| 改动维度 | 具体内容 | 复杂度 |
|---------|---------|--------|
| _def.cpp | 新增 config_950 + opFile.value | 低 |
| Kernel 入口 | 创建 _apt.cpp，修改 include 路径 | 低 |
| Kernel 实现 | 创建 arch35/ 目录，适配 4 个实现头文件 | 中 |
| Tiling | 需添加 IsRegbaseSocVersion() 判断 | 低 |
| 编译配置 | CMakeLists.txt 添加 950 选项 | 低 |
| 数据类型 | 可考虑扩展 FP8 类型 | 可选 |

## 6. 注意事项

1. **纯 Vector 算子**：InterleaveRope 不涉及 Cube 计算和数据通路变更，迁移难度相对较低
2. **参考 KvRmsnormRopeCache**：同属 posembedding 模块，KvRmsnormRopeCache 已完成 950 迁移，可参考其 arch35/ 实现模式
3. **SIMT 优化潜力**：RoPE 的交错乘加计算天然适合 SIMT 多线程并行，可考虑创建 `interleave_rope_simt_op.h`
4. **溢出模式控制**：参考 KvRmsnormRopeCache，950 上可能需要 `GetCtrlSpr`/`SetCtrlSpr` 控制溢出模式
5. **BF16 支持**：950 原生支持 BF16，无需条件编译保护
