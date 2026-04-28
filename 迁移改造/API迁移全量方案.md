# 220x → 351x API 迁移全量方案

---

## 一、迁移共性提取

### 1.1 架构差异全景

| 维度 | 220x（MemBase，910b/910_93） | 351x（RegBase，950） | 影响范围 |
|------|---------------------------|---------------------|---------|
| Vector Core 架构 | MemBase（数据在 UB 内存中流转） | RegBase（数据可直接在寄存器中操作） | 全部 Vector 算子 |
| 编程模式 | 仅 SIMD | SIMD + SIMT + SIMD/SIMT 混合 | Scatter/Gather 类算子 |
| UB 容量 | 128KB（910b）/ 192KB（910_93） | 256KB | Tiling 计算 |
| UB 结构 | 16 bank group × 3 bank × 4KB | 8 bank group × 2 bank × 16KB | bank 冲突优化 |
| SIMT DCache | 无 | 复用 UB 空间，需预留 40KB | Tiling UB 分配 |
| L1→GM 通路 | ✓ 支持 | ✗ 删除 | Cube 算子 |
| GM→L0A/L0B 通路 | ✓ 支持 | ✗ 删除 | Cube 算子 |
| UB→L1 通路 | ✗ 不支持 | ✓ 新增 | Vector+Cube 融合算子 |
| L0C→UB 通路 | ✗ 不支持 | ✓ 新增 | Cube 算子 |
| Subnormal 支持 | ✓ 硬件支持 | ✗ 默认不支持（需软仿） | Exp/Ln/Sqrt/Div 等 |
| int4b_t Cube 计算 | ✓ 支持 | ✗ 不支持 | 量化矩阵乘 |
| 4:2 稀疏 | ✓ 支持 | ✗ 不支持 | 稀疏矩阵乘 |
| L0A 分形格式 | ZZ | NZ | 矩阵乘 L0A 切分 |
| SetLoadDataBoundary | ✓ 支持 | ✗ 删除 | L1 循环读取 |
| 新数据类型 | - | fp8_e4m3fn_t, fp8_e5m2_t, hifloat8_t | 量化算子 |
| 溢出模式控制 | - | GetCtrlSpr/SetCtrlSpr（SPR 寄存器） | 数值敏感算子 |

### 1.2 API 兼容性分层

| API 层级 | 兼容策略 | 迁移工作量 |
|---------|---------|----------|
| **高阶 API** | 全架构兼容，部分扩展新数据类型 | 低（仅配置变更） |
| **基础 API（可兼容）** | 跨架构兼容 | 低 |
| **基础 API（ISASI）** | 不保证跨架构兼容（LoadData/Mmad 等 Cube 侧接口） | 高（需重写） |
| **MicroAPI** | 351x 新增，Register-based 编程 | 高（全新接口） |
| **SIMT API** | 351x 新增，多线程编程 | 高（全新接口） |
| **框架 API** | 跨架构兼容 | 无 |

### 1.3 迁移共性模式

从 9 个精确匹配算子的实际迁移代码中，提取出 **5 种共性迁移模式**：

| 模式 | 特征 | 适用算子 | 迁移工作量 |
|------|------|---------|----------|
| **P0: 零改动** | 950 与 910b 共享同一份配置和 kernel | MoeComputeExpertTokens | 无 |
| **P1: 同构复制** | arch35/ 代码与根目录代码逻辑完全一致，仅 include 路径不同 | GroupNormSwish, SwigluQuant | 极低 |
| **P2: 配置扩展** | 950 新增数据类型/量化类型，kernel 逻辑基本不变 | DequantSwigluQuant, MoeGatingTopKSoftmax | 中 |
| **P3: SIMT 优化** | 950 利用 SIMT 多线程替代传统 Scatter/Gather | MoeInitRouting | 中高 |
| **P4: Register-based 重写** | 950 利用 MicroAPI 重写核心计算路径 | KvRmsnormRopeCache | 高 |
| **P5: 待迁移** | 950 尚未支持，需从零实现 | MoeFinalizeRouting, InterleaveRope | 高 |

---

## 二、全量迁移方案

### 2.1 _def.cpp 配置层迁移

**共性规则**：所有 950 适配的算子均需在 `_def.cpp` 中通过 `AddConfig` 注册 950 配置。

#### 迁移模式 A：共享配置（零改动/同构复制）

```cpp
// MoeComputeExpertTokens — 950 与 910b 完全共享
this->AICore().AddConfig("ascend910b");
this->AICore().AddConfig("ascend910_93");
this->AICore().AddConfig("ascend950");
```

#### 迁移模式 B：独立配置 + opFile 切换

```cpp
// MoeInitRouting — 950 使用独立 opFile
auto &config910b = this->AICore().AddConfig("ascend910b");
config910b.SetOpFile("moe_init_routing");

auto &config950 = this->AICore().AddConfig("ascend950");
config950.SetOpFile("moe_init_routing_apt");
```

#### 迁移模式 C：独立配置 + 扩展数据类型

```cpp
// KvRmsnormRopeCache — 950 扩展 FP8/HiFloat8/INT8 量化类型
auto &config950 = this->AICore().AddConfig("ascend950");
config950.SetOpFile("kv_rms_norm_rope_cache_apt");
// 950 新增 76 种数据类型组合（vs 910b 的 6 种）
```

### 2.2 Kernel 入口层迁移

**共性规则**：950 的 kernel 入口文件命名为 `xxx_apt.cpp`，通过 `#include` 引入 arch35/ 目录下的实现头文件。

#### 迁移模式 A：直接复用根目录实现

```cpp
// GroupNormSwish — arch35/ 与根目录代码完全一致
// moe_init_routing_apt.cpp 实际上只是 include 路径不同
#include "arch35/group_norm_swish_base.h"
```

#### 迁移模式 B：编译时宏切换（SIMT 优化）

```cpp
// MoeInitRouting — 950 使用 SIMT 替代传统 Scatter
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/moe_src_to_dst_simt_op.h"  // SIMT 版本
#endif
#include "arch35/moe_src_to_dst_op.h"        // Memory-based 版本

// 在 kernel 入口中切换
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

#### 迁移模式 C：溢出模式控制 + Register-based 重写

```cpp
// KvRmsnormRopeCache — 950 使用 MicroAPI + 溢出模式控制
#define GLOBAL_OVERFLOW_MODE_CTRL 60

#if (__NPU_ARCH__ == 3510)
    int64_t globalOriOverflowMode = AscendC::GetCtrlSpr<GLOBAL_OVERFLOW_MODE_CTRL, GLOBAL_OVERFLOW_MODE_CTRL>();
#endif

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<GLOBAL_OVERFLOW_MODE_CTRL, GLOBAL_OVERFLOW_MODE_CTRL>(0);
#endif

    // ... 核心计算（使用 MicroAPI Register-based 实现）...

#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<GLOBAL_OVERFLOW_MODE_CTRL, GLOBAL_OVERFLOW_MODE_CTRL>(globalOriOverflowMode);
#endif
```

### 2.3 Tiling 层迁移

**共性规则**：950 的 Tiling 必须处理两个关键差异——UB 容量变化和 SIMT UB 预留。

#### 迁移模式 A：UB 容量 + SIMT 预留

```cpp
// MoeInitRouting — 唯一完全合规的算子
const static int64_t SIMT_UB_SIZE_BYTE = 40960;

uint64_t ubSizePlatForm;
ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
aicoreParams_.ubSize = ubSizePlatForm;
if (Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_)) {
    aicoreParams_.ubSize = ubSizePlatForm - SIMT_UB_SIZE_BYTE;
}
```

#### 迁移模式 B：架构判断 + Tiling Key 分流

```cpp
// MoeGatingTopKSoftmax — 950 使用全新 Tiling Key 体系
if (!Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_)) {
    return false;  // 非 RegBase 平台不使用此 Tiling 路径
}
// 950 使用 TILING_KEY_IS(10000) / TILING_KEY_IS(20000) 等新 Key
```

#### 迁移模式 C：自定义预留常量（需确认合规性）

```cpp
// DequantSwigluQuant — 使用 UB_REVERSE = 1024（仅 1KB，远小于 40KB）
constexpr int64_t UB_REVERSE = 1024;
int64_t ubAvailable = ubSize_ - UB_REVERSE - 1 * BLOCK_SIZE;

// KvRmsnormRopeCache — 使用 UB_RESERVED_BYTE = 1024（仅 1KB，远小于 40KB）
static constexpr int64_t UB_RESERVED_BYTE = 1024;
int64_t ubFlexible_ = ubSize_ - UB_RESERVED_BYTE - ...;
```

**⚠️ 风险提示**：`UB_REVERSE` 和 `UB_RESERVED_BYTE` 均为 1024（1KB），远小于 `SIMT_UB_SIZE_BYTE = 40960`（40KB）。如果 950 平台上 SIMT DCache 确实复用 UB 空间，这两个算子存在 UB 越界风险。

### 2.4 Kernel 实现层迁移

#### 2.4.1 Memory-based 模式（传统 AscendC，P0-P2 算子）

**核心特征**：使用 `TPipe` + `TQue` + `TBuf` + `LocalTensor` + `DataCopy` + `SetFlag/WaitFlag`

**实际代码案例：MoeSrcToDstOp（arch35/ 版本）**

```cpp
class MoeSrcToDstOp {
private:
    TPipe* pipe;
    TQue<QuePosition::VECIN, 1> copyInQueue;
    TQue<QuePosition::VECOUT, 1> copyOutQueue;
    TBuf<TPosition::VECCALC> assistBuffer;
    GlobalTensor<int32_t> expandDstToSrcRowGm;
    event_t eventIdMte2ToS_;

    __aicore__ inline void CopyIn(int64_t progress) {
        LocalTensor<int32_t> inLocal = copyInQueue.AllocTensor<int32_t>();
        event_t eventIdSToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
        SetFlag<HardEvent::S_MTE2>(eventIdSToMte2);
        WaitFlag<HardEvent::S_MTE2>(eventIdSToMte2);
        DataCopy(inLocal, expandDstToSrcRowGm[progress * perLoopRows], Align(currentLoopRows, sizeof(int32_t)));
        SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS_);
        copyInQueue.EnQue<int32_t>(inLocal);
    }

    __aicore__ inline void Compute(int64_t progress) {
        LocalTensor<int32_t> outLocal = copyOutQueue.AllocTensor<int32_t>();
        LocalTensor<int32_t> assistTensor = assistBuffer.Get<int32_t>(ASSIST_NUM);
        int64_t loops = Ceil(currentLoopRows, ASSIST_INDEX_NUM);
        for (int64_t i = 0; i < loops; i++) {
            Adds(outLocal[i * ASSIST_NUM], assistTensor,
                 static_cast<int32_t>(this->perLoopRows * progress + i * ASSIST_INDEX_NUM), ASSIST_NUM);
        }
        copyOutQueue.EnQue<int32_t>(outLocal);
    }

    __aicore__ inline void CopyOut() {
        LocalTensor<int32_t> inLocal = copyInQueue.DeQue<int32_t>();
        LocalTensor<int32_t> outLocal = copyOutQueue.DeQue<int32_t>();
        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = sizeof(int32_t);
        uint32_t outOffset;
        WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS_);
        for (int64_t idx = 0; idx < currentLoopRows; idx++) {
            outOffset = inLocal.GetValue(idx);
            event_t eventIdSToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
            SetFlag<HardEvent::S_MTE3>(eventIdSToMte3);
            WaitFlag<HardEvent::S_MTE3>(eventIdSToMte3);
            DataCopyPad(expandSrcToDstRowGm[outOffset], outLocal[idx * INT32_ONE_BLOCK_NUM], intriParams);
        }
        copyInQueue.FreeTensor(inLocal);
        copyOutQueue.FreeTensor(outLocal);
    }
};
```

**220x → 351x Memory-based 迁移要点**：
1. `TPipe`/`TQue`/`TBuf` 接口完全兼容，无需修改
2. `DataCopy`/`DataCopyPad` 接口完全兼容
3. `SetFlag/WaitFlag` 事件同步机制完全兼容
4. `Adds`/`Mul`/`Cast` 等基础计算 API 完全兼容
5. **唯一需关注**：UB 容量变化影响 Tiling 中的 `pipe->InitBuffer` 分配

#### 2.4.2 SIMT 模式（P3 算子）

**核心特征**：使用 `__simt_vf__` + `LAUNCH_BOUND` + `Simt::GetThreadIdx/GetThreadNum` + `Simt::VF_CALL`

**实际代码案例：MoeSrcToDstSimtOp**

```cpp
#define THREAD_NUM 2048

class MoeSrcToDstSimtOp {
public:
    __aicore__ inline void Init(GM_ADDR expandedRowIdx, GM_ADDR expandDstToSrcRow,
        const MoeInitRoutingTilingData *tilingData);
    __aicore__ inline void Process();

private:
    __gm__ int32_t *expandDstToSrcRowGm_;
    __gm__ int32_t *expandedRowIdxGm_;
    int64_t coreRows_;
    int32_t threadNum_;
};

// SIMT 核函数 — 注意 __simt_vf__ 和 LAUNCH_BOUND 标记
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void ComputeSimt(
    int64_t coreRows, int64_t startIndex,
    __gm__ int32_t* expandDstToSrcRowGm,
    __gm__ int32_t* expandedRowIdxGm)
{
    // 每个线程独立处理不同索引，无需同步
    for (int32_t index = static_cast<int32_t>(Simt::GetThreadIdx());
         index < static_cast<int32_t>(coreRows);
         index += static_cast<int32_t>(Simt::GetThreadNum())) {
        int32_t srcIndex = index + startIndex;
        int32_t dstIndex = expandDstToSrcRowGm[srcIndex];
        expandedRowIdxGm[dstIndex] = srcIndex;
    }
}

__aicore__ inline void MoeSrcToDstSimtOp::Process()
{
    if (this->blockIdx_ < this->srcToDstTilingData_->needCoreNum) {
        int32_t startIndex = this->blockIdx_ * this->perCoreRows_;
        // 通过 Simt::VF_CALL 启动 SIMT 计算
        Simt::VF_CALL<ComputeSimt>(
            Simt::Dim3{static_cast<uint32_t>(this->threadNum_), 1, 1},
            this->coreRows_, startIndex,
            expandDstToSrcRowGm_, expandedRowIdxGm_);
    }
}
```

**SIMT vs Memory-based 对比**：

| 维度 | Memory-based（MoeSrcToDstOp） | SIMT（MoeSrcToDstSimtOp） |
|------|------|------|
| 数据搬运 | GM→UB→计算→UB→GM（4 步） | GM 直读直写（1 步） |
| 流水线 | TPipe + TQue + CopyIn/Compute/CopyOut | 无流水线 |
| 同步机制 | SetFlag/WaitFlag 事件同步 | 线程级并行，无需同步 |
| UB 占用 | 需要 copyInQueue + copyOutQueue + assistBuffer | **零 UB 占用** |
| 代码量 | ~160 行 | ~86 行 |
| 适用场景 | 通用 Vector 计算 | Scatter/Gather 等简单索引操作 |

**SIMT 迁移要点**：
1. SIMT 函数必须标记 `__simt_vf__` 和 `LAUNCH_BOUND`
2. 通过 `Simt::VF_CALL` 启动，指定线程维度 `Simt::Dim3{threadNum, 1, 1}`
3. SIMT 函数内直接访问 `__gm__` 指针，无需 UB 中转
4. 线程数上限 2048，需根据数据量动态调整
5. **SIMT DCache 复用 UB**，Tiling 必须预留 40KB

#### 2.4.3 Register-based 模式（P4 算子）

**核心特征**：使用 `RegTensor` + `MaskReg` + `CreateMask/UpdateMask` + `MicroAPI::Cast` + `LoadDist/StoreDist` + `LocalMemBar` + `__VEC_SCOPE__`

**实际代码案例：KvRmsNormRopeCacheRegbase**

```cpp
// ===== MicroAPI 命名空间引入 =====
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::UpdateMask;
using AscendC::MicroAPI::LocalMemBar;
using AscendC::MicroAPI::MemType;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::CastTrait;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskMergeMode;

// ===== 寄存器向量长度（由平台决定）=====
constexpr static uint32_t VL_FP32 =
    static_cast<int64_t>(platform::GetVRegSize()) / sizeof(float);

// ===== CastTrait 配置（替代传统 RoundMode）=====
constexpr static AscendC::MicroAPI::CastTrait CAST_B16_TO_B32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN
};

constexpr AscendC::MicroAPI::CastTrait CAST_FP32_TO_FP16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT
};

// FP8 量化 CastTrait（351x 新增数据类型）
constexpr AscendC::MicroAPI::CastTrait CAST_FP32_TO_FLOAT8 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::SAT,        // 饱和模式
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT
};

// HiFloat8 量化 CastTrait
constexpr AscendC::MicroAPI::CastTrait CAST_FP32_TO_HIFLOAT8 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,     // 非饱和模式
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND
};

// ===== 通用 Load 函数（支持 half/bfloat16_t/float 自动推导）=====
template <typename T>
__aicore__ inline void LoadTensorForDtypeT(
    __local_mem__ T* input, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        DataCopy<half, LoadDist::DIST_UNPACK_B16>(xFp16, ((__local_mem__ half*)(input) + offset));
        Cast<float, half, CAST_B16_TO_B32>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBf16, ((__local_mem__ bfloat16_t*)(input) + offset));
        Cast<float, bfloat16_t, CAST_B16_TO_B32>(dst, xBf16, preg);
    } else {
        DataCopy(dst, ((__local_mem__ float*)(input) + offset));
    }
}

// ===== 通用 Store 函数（支持多种输出数据类型）=====
template <typename T>
__aicore__ inline void StoreTensorForDtypeTOut(
    __local_mem__ T* dst, RegTensor<float>& src, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<T, StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        RegTensor<T> xFp16;
        Cast<T, float, CAST_FP32_TO_FP16>(xFp16, src, preg);
        DataCopy<T, StoreDist::DIST_PACK_B32>(dst + offset, xFp16, preg);
    }
}

// ===== 非对齐 Store（支持 int8/hifloat8/fp8_e5m2/fp8_e4m3fn 等量化类型）=====
template <typename T>
__aicore__ inline void StoreUnAlignOneTensor(
    __local_mem__ T*& output, MicroAPI::RegTensor<float>& src,
    MicroAPI::UnalignReg& uValue, MicroAPI::MaskReg& preg,
    uint32_t postUpdateStride)
{
    if constexpr (IsSameType<T, int8_t>::value) {
        // FP32 → INT16 → FP16 → INT8 三步量化
        AscendC::MicroAPI::RegTensor<half> tmpHalf;
        AscendC::MicroAPI::RegTensor<int16_t> tmpInt16;
        AscendC::MicroAPI::RegTensor<int8_t> quantInt8;
        AscendC::MicroAPI::Cast<int16_t, float, CAST_FP32_TO_INT16>(tmpInt16, src, preg);
        AscendC::MicroAPI::Cast<half, int16_t, CAST_INT16_TO_FP16>(tmpHalf, tmpInt16, preg);
        AscendC::MicroAPI::Cast<int8_t, half, CAST_FP16_TO_INT8>(quantInt8, tmpHalf, preg);
        Pack((MicroAPI::RegTensor<uint16_t>&)tmpInt16, (MicroAPI::RegTensor<uint32_t>&)quantInt8);
        Pack((MicroAPI::RegTensor<uint8_t>&)quantInt8, (MicroAPI::RegTensor<uint16_t>&)tmpInt16);
        DataCopyUnAlign(output, quantInt8, uValue, postUpdateStride);
    } else if constexpr (IsSameType<T, hifloat8_t>::value) {
        // FP32 → HiFloat8 直接量化
        AscendC::MicroAPI::RegTensor<hifloat8_t> quantHifloat8;
        AscendC::MicroAPI::Cast<hifloat8_t, float, CAST_FP32_TO_HIFLOAT8>(quantHifloat8, src, preg);
        Pack(...);  // 两级 Pack 压缩
        DataCopyUnAlign(output, quantHifloat8, uValue, postUpdateStride);
    } else if constexpr (IsSameType<T, fp8_e5m2_t>::value) {
        // FP32 → FP8_E5M2 直接量化
        AscendC::MicroAPI::RegTensor<fp8_e5m2_t> quantFloat8E5m2;
        AscendC::MicroAPI::Cast<fp8_e5m2_t, float, CAST_FP32_TO_FLOAT8>(quantFloat8E5m2, src, preg);
        Pack(...);
        DataCopyUnAlign(output, quantFloat8E5m2, uValue, postUpdateStride);
    }
    // ... fp8_e4m3fn_t 同理
}

// ===== 核心计算：RMSNorm（Register-based 实现）=====
__aicore__ inline void RmsNormPostWithMul(
    const LocalTensor<float>& dstTensor, const LocalTensor<T_KV>& xTensor,
    const LocalTensor<T_KV>& grammaTensor,
    const int64_t aSize, const int64_t rSize, const int64_t stride)
{
    __local_mem__ float* dst = (__local_mem__ float*)dstTensor.GetPhyAddr();
    __local_mem__ T_KV* x = (__local_mem__ T_KV*)xTensor.GetPhyAddr();
    __local_mem__ T_KV* gamma = (__local_mem__ T_KV*)grammaTensor.GetPhyAddr();

    __VEC_SCOPE__
    {
        uint32_t count = static_cast<uint32_t>(rSize);
        RegTensor<float> reg0, reg1, reg2, reg3, reg4, reg5, reg6, reg7;
        MaskReg pMask = UpdateMask<float>(count);
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();

        for (uint16_t i = 0; i < loopTimes; ++i) {
            // 1. Load x[i] → reg0（自动 half/bf16→fp32 转换）
            LoadTensorForDtypeT<T_KV>(x, reg0, pMask, i * stride);
            // 2. Load gamma → reg1
            LoadTensorForDtypeT<T_KV>(gamma, reg1, pMask, 0);
            // 3. reg2 = x * x
            MicroAPI::Mul(reg2, reg0, reg0, pMask);
            // 4. reg2 = ReduceSum(reg2)
            ReduceSum(reg2, reg2, pMask);
            // 5. reg3 = reg2 * reciprocal + epsilon
            MicroAPI::Muls(reg3, reg2, reciprocal, pFull);
            MicroAPI::Adds(reg4, reg3, epsilon, pFull);
            // 6. reg5 = sqrt(reg4)
            MicroAPI::Sqrt(reg5, reg4, pFull);
            // 7. reg6 = x / sqrt(x*x + eps)
            MicroAPI::Div(reg6, reg0, reg5, pMask);
            // 8. reg7 = gamma * (x / sqrt(x*x + eps))
            MicroAPI::Mul(reg7, reg1, reg6, pMask);
            // 9. Store reg7 → dst[i]
            StoreTensorForDtypeTOut<float>(dst, reg7, pMask, i * stride);
        }
    }
}
```

**Register-based vs Memory-based 核心差异对照表**：

| 操作 | Memory-based（220x） | Register-based（351x） |
|------|------|------|
| 数据声明 | `LocalTensor<float> xLocal` | `RegTensor<float> reg0` |
| GM→UB 加载 | `DataCopy(xLocal, xGm, count)` | `DataCopy<LoadDist::DIST_UNPACK_B16>(reg0, addr)` |
| 类型转换 | `Cast<float, half>(dst, src, RoundMode::CAST_RINT, count)` | `Cast<float, half, CAST_B16_TO_B32>(dst, src, maskReg)` |
| 向量计算 | `Mul(dstLocal, src1Local, src2Local, count)` | `MicroAPI::Mul(regDst, regSrc1, regSrc2, maskReg)` |
| 标量计算 | `Muls(dstLocal, srcLocal, scalar, count)` | `MicroAPI::Muls(regDst, regSrc, scalar, maskFull)` |
| 归约 | `ReduceSumCustom(dst, src, work, count)` | `ReduceSum(regDst, regSrc, maskReg)` |
| UB→GM 存储 | `DataCopy(yGm, yLocal, count)` | `DataCopy<StoreDist::DIST_NORM>(addr, reg, maskReg)` |
| 非对齐存储 | `DataCopyPad(yGm, yLocal, padParams)` | `DataCopyUnAlign(addr, reg, unalignReg, stride)` |
| 掩码 | 隐式（通过 count 参数） | 显式 `MaskReg` + `CreateMask/UpdateMask` |
| 内存屏障 | `SetFlag<HardEvent::MTE2_V>` / `WaitFlag` | `LocalMemBar<MemType::UB>` |
| 计算域 | 默认 | `__VEC_SCOPE__ { ... }` |
| 量化 Pack | 不需要 | `Pack((RegTensor<uint16_t>&)dst, (RegTensor<uint32_t>&)src)` |

### 2.5 Subnormal 处理迁移

**351x 默认不支持 Subnormal**，涉及 Exp/Ln/Sqrt/Rsqrt/Div/Reciprocal 等 API。

```cpp
// 220x：默认支持 Subnormal
AscendC::Ln(dstLocal, srcLocal, count);

// 351x：需通过 Config 配置 Subnormal 模式
constexpr AscendC::LnConfig CONFIG = {
    AscendC::LnAlgo::PRECISION_1ULP_FTZ_FALSE  // 支持 Subnormal
};
AscendC::Ln<T, CONFIG>(dstLocal, srcLocal, count);

// 或使用高性能模式（Subnormal 视为 0）
constexpr AscendC::LnConfig CONFIG_FAST = {
    AscendC::LnAlgo::INTRINSIC  // 默认值，Subnormal → 0
};
AscendC::Ln<T, CONFIG_FAST>(dstLocal, srcLocal, count);
```

### 2.6 溢出模式控制迁移

**351x 新增 SPR 寄存器溢出模式控制**，KvRmsnormRopeCache 是唯一使用此特性的算子。

```cpp
// 351x 溢出模式控制模式
#define GLOBAL_OVERFLOW_MODE_CTRL 60

// 保存原始溢出模式
int64_t globalOriOverflowMode = AscendC::GetCtrlSpr<GLOBAL_OVERFLOW_MODE_CTRL, GLOBAL_OVERFLOW_MODE_CTRL>();

// 设置为 0（关闭溢出检测，提升性能）
AscendC::SetCtrlSpr<GLOBAL_OVERFLOW_MODE_CTRL, GLOBAL_OVERFLOW_MODE_CTRL>(0);

// ... 核心计算 ...

// 恢复原始溢出模式
AscendC::SetCtrlSpr<GLOBAL_OVERFLOW_MODE_CTRL, GLOBAL_OVERFLOW_MODE_CTRL>(globalOriOverflowMode);
```

**适用场景**：RMSNorm/Softmax 等数值范围可控的算子，关闭溢出检测可提升性能。

---

## 三、各算子迁移路径与代码案例索引

| 算子 | 迁移模式 | 关键迁移点 | 代码案例位置 |
|------|---------|----------|------------|
| GroupNormSwish | P1 同构复制 | arch35/ 代码与根目录一致，仅 include 路径不同 | [arch35/group_norm_swish_base.h](file:///root/Documents/trae_projects/test/ops-nn/norm/group_norm_swish/op_kernel/arch35/group_norm_swish_base.h) |
| MoeComputeExpertTokens | P0 零改动 | 950 与 910b 共享配置和 kernel | 无需修改 |
| MoeInitRouting | P3 SIMT 优化 | `__NPU_ARCH__` 宏切换 SIMT/Memory-based | [moe_init_routing_apt.cpp](file:///root/Documents/trae_projects/test/ops-transformer/moe/moe_init_routing/op_kernel/moe_init_routing_apt.cpp) |
| MoeFinalizeRouting | P5 待迁移 | 需新增 950 配置 + arch35/ kernel | - |
| MoeGatingTopKSoftmax | P2 配置扩展 | 全新 Tiling Key 体系 + RegBase Tiling | [moe_gating_top_k_softmax_tiling_arch35.cpp](file:///root/Documents/trae_projects/test/ops-transformer/moe/moe_gating_top_k_softmax/op_host/moe_gating_top_k_softmax_tiling_arch35.cpp) |
| SwigluQuant | P1 同构复制 | arch35/ 仅移除 BF16 FP32 路径 | [swi_glu_quant_apt.cpp](file:///root/Documents/trae_projects/test/ops-nn/quant/swi_glu_quant/op_kernel/swi_glu_quant_apt.cpp) |
| DequantSwigluQuant | P2 配置扩展 | 76 种数据类型组合 + UB_REVERSE 预留 | [dequant_swiglu_quant_tiling_arch35.cpp](file:///root/Documents/trae_projects/test/ops-nn/quant/dequant_swiglu_quant/op_host/dequant_swiglu_quant_tiling_arch35.cpp) |
| KvRmsnormRopeCache | P4 Register-based | MicroAPI 重写 + 溢出模式控制 + FP8/HiFloat8 量化 | [kv_rms_norm_rope_cache_regbase_base.h](file:///root/Documents/trae_projects/test/ops-transformer/posembedding/kv_rms_norm_rope_cache/op_kernel/arch35/kv_rms_norm_rope_cache_regbase_base.h) |
| InterleaveRope | P5 待迁移 | 纯 Vector 算子，迁移复杂度最低 | - |

---

## 四、UB 空间分配全量整改方案

### 4.1 当前合规状态

| 算子 | UB 预留常量 | 预留值 | 合规性 | 风险 |
|------|-----------|-------|--------|------|
| MoeInitRouting | `SIMT_UB_SIZE_BYTE` | 40960 (40KB) | ✓ 合规 | - |
| MoeInitRoutingV2 | `SIMT_UB_SIZE_BYTE` | 40960 (40KB) | ✓ 合规 | - |
| MoeInitRoutingQuantV2 | `SIMT_UB_SIZE_BYTE` | 40960 (40KB) | ✓ 合规 | - |
| MoeTokenPermuteWithRoutingMap | `SIMT_UB_SIZE_BYTE` | 40960 (40KB) | ✓ 合规 | - |
| DequantSwigluQuant | `UB_REVERSE` | 1024 (1KB) | ✗ 不合规 | UB 越界风险高 |
| KvRmsnormRopeCache | `UB_RESERVED_BYTE` | 1024 (1KB) | ✗ 不合规 | UB 越界风险高 |
| QkvRmsnormRopeCache | `UB_RESERVED_BYTES` | 1024 (1KB) | ✗ 不合规 | UB 越界风险高 |
| GatherPaKvCache | `UB_REVERSE` | 1024 (1KB) | ✗ 不合规 | UB 越界风险高 |
| GroupNormSwish | 无 | 0 | ✗ 不合规 | 中等风险 |
| MoeGatingTopKSoftmax | 无 | 0 | ✗ 不合规 | 高风险 |
| SwigluQuant | 无 | 0 | ✗ 不合规 | 中等风险 |
| MoeComputeExpertTokens | 无 | 0 | △ 待评估 | 低风险（零改动） |
| MoeFinalizeRouting | 无 | 0 | △ 待迁移 | - |
| InterleaveRope | 无 | 0 | △ 待迁移 | - |

### 4.2 统一整改模板

```cpp
// ===== 标准整改模板（适用于所有算子 Tiling）=====
const static int64_t SIMT_UB_SIZE_BYTE = 40960;

uint64_t ubSizePlatForm;
ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);

if (Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_)) {
    aicoreParams_.ubSize = ubSizePlatForm - SIMT_UB_SIZE_BYTE;
} else {
    aicoreParams_.ubSize = ubSizePlatForm;
}
```

### 4.3 整改优先级

| 优先级 | 算子 | 整改动作 |
|--------|------|---------|
| **P0 立即** | MoeGatingTopKSoftmax | 已有 IsRegbaseSocVersion 判断，仅需添加 SIMT_UB_SIZE_BYTE 预留 |
| **P0 立即** | GroupNormSwish | 需添加 IsRegbaseSocVersion 判断 + SIMT_UB_SIZE_BYTE 预留 |
| **P0 立即** | SwigluQuant | 需添加 IsRegbaseSocVersion 判断 + SIMT_UB_SIZE_BYTE 预留 |
| **P1 确认** | DequantSwigluQuant | 将 UB_REVERSE(1KB) 替换为 SIMT_UB_SIZE_BYTE(40KB) |
| **P1 确认** | KvRmsnormRopeCache | 将 UB_RESERVED_BYTE(1KB) 替换为 SIMT_UB_SIZE_BYTE(40KB) |
| **P2 迁移时** | MoeFinalizeRouting | 在 950 迁移实现中一并添加 |
| **P2 迁移时** | InterleaveRope | 在 950 迁移实现中一并添加 |
| **P3 评估** | MoeComputeExpertTokens | 评估 KERNEL_TYPE_MIX_AIV_1_0 是否自动处理 |

---

## 五、迁移检查清单

### 5.1 _def.cpp 层

- [ ] `AddConfig("ascend950")` 是否已注册
- [ ] 950 的 `opFile` 是否正确设置（`xxx_apt`）
- [ ] 950 的数据类型是否已扩展（FP8/HiFloat8/INT8）
- [ ] 950 的 `dynamicFormat`/`dynamicShape`/`dynamicRank` 是否配置

### 5.2 Kernel 入口层

- [ ] `xxx_apt.cpp` 是否已创建
- [ ] `#include` 路径是否指向 arch35/ 目录
- [ ] `__NPU_ARCH__` 宏条件编译是否正确
- [ ] `KERNEL_TYPE_AIV_ONLY` / `KERNEL_TYPE_MIX_AIV_1_0` 是否设置
- [ ] 溢出模式控制是否需要（GetCtrlSpr/SetCtrlSpr）

### 5.3 Tiling 层

- [ ] `IsRegbaseSocVersion()` 判断是否添加
- [ ] `SIMT_UB_SIZE_BYTE = 40960` 预留是否正确
- [ ] Tiling Key 是否为 950 分配独立 Key
- [ ] UB 可用空间计算是否扣除预留

### 5.4 Kernel 实现层

- [ ] arch35/ 目录是否已创建
- [ ] Memory-based → Register-based 是否需要重写
- [ ] SIMT 优化是否适用（Scatter/Gather 场景）
- [ ] Subnormal 处理是否需要 Config 配置
- [ ] 新数据类型（FP8/HiFloat8）量化路径是否实现
- [ ] bank 冲突是否需要重新优化（UB 结构变化）

### 5.5 验证层

- [ ] 950 平台编译是否通过
- [ ] 单算子功能测试是否通过
- [ ] 精度对比是否达标（与 910b 对比）
- [ ] 性能对比是否达标（不低于 910b 的 90%）
- [ ] UB 越界检测是否通过
