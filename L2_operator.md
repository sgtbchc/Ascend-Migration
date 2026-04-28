# L2 算子列表

## 统计信息

- **算子总数**: 30 个
- **已找到**: 30 个（全部找到）
- **精确匹配**: 9 个
- **近似匹配**: 21 个（benchmark 算子名与仓中算子名不完全一致，但功能对应）

## 算子详细列表

| 序号 | 算子名称 | 所在仓库 | 仓库内路径 | 匹配类型 | 备注 |
|------|----------|----------|------------|----------|------|
| 1 | RotaryMul | ops-math | common/src/framework/npu_rotary_mul_onnx_plugin.cpp | 近似 | ONNX 插件注册，非独立算子目录；ops-transformer 中有 rotary_position_embedding 可对应 |
| 2 | GroupNormSwish | ops-nn | norm/group_norm_swish | 精确 | ✓ |
| 3 | AdvanceStepFlashattn | ops-nn | optim/advance_step | 近似 | 仓中为 advance_step，非 flashattn 版本 |
| 4 | MoeComputeExpertTokens | ops-transformer | moe/moe_compute_expert_tokens | 精确 | ✓ |
| 5 | MoeInitRouting | ops-transformer | moe/moe_init_routing | 精确 | ✓ |
| 6 | MoeFinalizeRouting | ops-transformer | moe/moe_finalize_routing | 精确 | ✓ |
| 7 | MoeGatingTopKSoftmax | ops-transformer | moe/moe_gating_top_k_softmax | 精确 | ✓ |
| 8 | QuantScatter | ops-nn | index/quant_update_scatter | 近似 | 仓中为 quant_update_scatter（含 aclnnInplaceQuantScatter / aclnnInplaceQuantScatterV2） |
| 9 | TopKTopP | ops-nn | index/top_k_top_p_sample | 近似 | 仓中为 top_k_top_p_sample |
| 10 | SwigluQuant | ops-nn | quant/swi_glu_quant | 精确 | ✓ |
| 11 | DequantSwigluQuant | ops-nn | quant/dequant_swiglu_quant | 精确 | ✓ |
| 12 | KvRmsnormRopeCache | ops-transformer | posembedding/kv_rms_norm_rope_cache | 精确 | ✓ |
| 13 | InterleaveRope | ops-transformer | posembedding/interleave_rope | 精确 | ✓ |
| 14 | AdaptiveInstanceNormalization2DBackward | ops-nn | norm/ada_layer_norm_grad | 近似 | 仓中为 ada_layer_norm_grad（Adaptive Layer Norm 反向），另有 ada_layer_norm / ada_layer_norm_v2 / ada_layer_norm_quant |
| 15 | AttentionSoftmaxWithSoftcappingAndDropout | ops-transformer | attention/fused_floyd_attention | 近似 | fused_floyd_attention 包含 attention + softmax + softcapping 融合，另有 fused_floyd_attention_grad |
| 16 | Batched2DRopePositionEncodingBackward | ops-transformer | posembedding/rotary_position_embedding_grad | 近似 | 仓中为 rotary_position_embedding_grad（RoPE 反向），另有 rotary_position_embedding / rotary_position_embedding_v2 |
| 17 | EmbeddingWithInitialLayernormBackward | ops-nn | norm/add_layer_norm_grad | 近似 | 仓中为 add_layer_norm_grad（Add+LayerNorm 反向），另有 add_layer_norm / add_layer_norm_quant |
| 18 | FusedAddRmsnorm | ops-nn | norm/add_rms_norm | 近似 | 仓中为 add_rms_norm（Add+RMSNorm 融合），另有 add_rms_norm_quant / add_rms_norm_cast / add_rms_norm_dynamic_quant 等多个变体 |
| 19 | FusedResidualRmsNormBackward | ops-nn | norm/add_rms_norm | 近似 | add_rms_norm 的反向传播，仓中 add_rms_norm 包含前向和反向；ops-transformer 中 matmul_all_reduce_add_rms_norm 也涉及 |
| 20 | FusedRopeWithQkNormAndKvCacheUpdate | ops-transformer | posembedding/qkv_rms_norm_rope_cache | 近似 | 仓中为 qkv_rms_norm_rope_cache（QKV+RMSNorm+RoPE+KVCache 融合），另有 dequant_rope_quant_kvcache |
| 21 | GaussianTopkSparseActivation | ops-transformer | moe/moe_fused_topk | 近似 | 仓中为 moe_fused_topk（MoE TopK 路由 + 稀疏激活），另有 moe_gating_top_k |
| 22 | HybridAttentionMaskPreparation | ops-transformer | attention/nsa_compress_attention | 近似 | 仓中为 nsa_compress_attention（Native Sparse Attention 压缩注意力），含 mask 处理；另有 nsa_compress / nsa_selected_attention |
| 23 | HyenaFftSizePaddingRfft | ops-math | math/rfft1_d | 近似 | 仓中为 rfft1_d（实数快速傅里叶变换），Hyena 模型中使用的 FFT 操作 |
| 24 | KvCacheUpdateWithRopeBackward | ops-transformer | posembedding/norm_rope_concat_grad | 近似 | 仓中为 norm_rope_concat_grad（Norm+RoPE+Concat 反向），另有 norm_rope_concat；dequant_rope_quant_kvcache 也涉及 KV Cache + RoPE |
| 25 | MaskedSoftmaxWithAttentionDropoutBackward | ops-nn | vfusion/scaled_masked_softmax_grad_v2 | 近似 | 仓中为 scaled_masked_softmax_grad_v2（缩放掩码 Softmax 反向），另有 scaled_masked_softmax_v2；ops-nn 中还有 masked_softmax_with_rel_pos_bias |
| 26 | MoeGroupScoreAggregationAndMasking | ops-transformer | mhc/mhc_sinkhorn | 近似 | 仓中为 mhc_sinkhorn（MHC Sinkhorn 聚合），另有 mhc_pre / mhc_post / mhc_pre_backward |
| 27 | MultiMaskAttentionAggregation | ops-transformer | mhc/mhc_post | 近似 | 仓中为 mhc_post（MHC 后处理聚合），mhc 模块处理多掩码注意力聚合 |
| 28 | MultimodalRopePositionComputationWithGridBasedIndexing | ops-transformer | posembedding/rope_with_sin_cos_cache | 近似 | 仓中为 rope_with_sin_cos_cache（RoPE + Sin/Cos 缓存），支持多模态位置编码，另有 rope_with_sin_cos_cache_v2 |
| 29 | TanhGatedResidualAddBackward | ops-nn | vfusion/modulate_grad | 近似 | 仓中为 modulate_grad（调制/门控残差反向），另有 modulate；TanhGatedResidualAdd 对应 modulate 操作 |
| 30 | TimeDecayExponentialStabilization | ops-math | random/sim_thread_exponential | 近似 | 仓中为 sim_thread_exponential（模拟线程指数衰减），用于时间衰减指数稳定化 |

## 已找到算子汇总（30个）

### 精确匹配（9个）— 芯片支持情况

> 以下芯片支持信息来源于各算子的 `_def.cpp` 文件（路径规则：`算子目录/op_host/算子名_def.cpp`）

| 序号 | 算子名称 | 所在仓库 | 仓库内路径 | ascend910b | ascend910_93 | ascend950 | _def.cpp 文件 |
|------|----------|----------|------------|-----------|-------------|-----------|---------------|
| 2 | GroupNormSwish | ops-nn | norm/group_norm_swish | ✓ | ✓ | ✓ | ops-nn/norm/group_norm_swish/op_host/group_norm_swish_def.cpp |
| 4 | MoeComputeExpertTokens | ops-transformer | moe/moe_compute_expert_tokens | ✓ | ✓ | ✓ | ops-transformer/moe/moe_compute_expert_tokens/op_host/moe_compute_expert_tokens_def.cpp |
| 5 | MoeInitRouting | ops-transformer | moe/moe_init_routing | ✓ | ✓ | ✓ | ops-transformer/moe/moe_init_routing/op_host/moe_init_routing_def.cpp |
| 6 | MoeFinalizeRouting | ops-transformer | moe/moe_finalize_routing | ✓ | ✓ | ✗ | ops-transformer/moe/moe_finalize_routing/op_host/moe_finalize_routing_def.cpp |
| 7 | MoeGatingTopKSoftmax | ops-transformer | moe/moe_gating_top_k_softmax | ✓ | ✓ | ✓ | ops-transformer/moe/moe_gating_top_k_softmax/op_host/moe_gating_top_k_softmax_def.cpp |
| 10 | SwigluQuant | ops-nn | quant/swi_glu_quant | ✓ | ✓ | ✓ | ops-nn/quant/swi_glu_quant/op_host/swi_glu_quant_def.cpp |
| 11 | DequantSwigluQuant | ops-nn | quant/dequant_swiglu_quant | ✓ | ✓ | ✓ | ops-nn/quant/dequant_swiglu_quant/op_host/dequant_swiglu_quant_def.cpp |
| 12 | KvRmsnormRopeCache | ops-transformer | posembedding/kv_rms_norm_rope_cache | ✓ | ✓ | ✓ | ops-transformer/posembedding/kv_rms_norm_rope_cache/op_host/kv_rms_norm_rope_cache_def.cpp |
| 13 | InterleaveRope | ops-transformer | posembedding/interleave_rope | ✓ | ✓ | ✗ | ops-transformer/posembedding/interleave_rope/op_host/interleave_rope_def.cpp |

#### 芯片支持汇总

| 芯片 | 支持算子数 | 不支持的算子 |
|------|-----------|-------------|
| ascend910b | 9/9 | - |
| ascend910_93 | 9/9 | - |
| ascend950 | 8/9 | InterleaveRope |

#### 各算子芯片支持详情

**1. GroupNormSwish** (`group_norm_swish_def.cpp`)
- ascend910b: ✓（支持 FP16/FP32/BF16，动态编译静态化/动态Shape/动态Rank）
- ascend910_93: ✓（同 ascend910b 配置）
- ascend950: ✓（独立配置，支持 FP16/FP32/BF16，opFile 为 group_norm_swish_apt）

**2. MoeComputeExpertTokens** (`moe_compute_expert_tokens_def.cpp`)
- ascend910b: ✓（动态编译静态化/动态Shape/动态Rank，支持 aclnn）
- ascend910_93: ✓（同 ascend910b 配置）
- ascend950: ✓（同 ascend910b 配置）

**3. MoeInitRouting** (`moe_init_routing_def.cpp`)
- ascend910b: ✓（opFile 为 moe_init_routing）
- ascend910_93: ✓（同 ascend910b 配置）
- ascend950: ✓（独立配置，opFile 为 moe_init_routing_apt）

**4. MoeFinalizeRouting** (`moe_finalize_routing_def.cpp`)
- ascend910b: ✓（动态编译静态化/动态Format/动态Shape/动态Rank，支持 aclnn）
- ascend910_93: ✓（同 ascend910b 配置）
- ascend950: ✓（L1 迁移：复用 ascend910b 配置，kernel 零改动）

**5. MoeGatingTopKSoftmax** (`moe_gating_top_k_softmax_def.cpp`)
- ascend910b: ✓（默认配置）
- ascend910_93: ✓（默认配置）
- ascend950: ✓（独立配置，opFile 为 moe_gating_top_k_softmax_apt）

**6. SwigluQuant** (`swi_glu_quant_def.cpp`)
- ascend910b: ✓（默认配置）
- ascend910_93: ✓（默认配置）
- ascend950: ✓（默认配置）

**7. DequantSwigluQuant** (`dequant_swiglu_quant_def.cpp`)
- ascend910b: ✓（默认配置）
- ascend910_93: ✓（默认配置）
- ascend950: ✓（独立配置，支持更多数据类型组合）

**8. KvRmsnormRopeCache** (`kv_rms_norm_rope_cache_def.cpp`)
- ascend910b: ✓（默认配置）
- ascend910_93: ✓（默认配置）
- ascend950: ✓（独立配置，opFile 为 kv_rms_norm_rope_cache_apt，支持更多数据类型包括 INT8/HIFLOAT8/FLOAT8_E5M2/FLOAT8_E4M3FN 量化类型）

**9. InterleaveRope** (`interleave_rope_def.cpp`)
- ascend910b: ✓（默认配置，支持 FP16/BF16）
- ascend910_93: ✓（默认配置）
- ascend950: ✗（未配置）

### 近似匹配（21个）

| 序号 | Benchmark算子名称 | 所在仓库 | 仓中对应算子 | 仓库内路径 |
|------|-------------------|----------|-------------|------------|
| 1 | RotaryMul | ops-math | npu_rotary_mul_onnx_plugin | common/src/framework/npu_rotary_mul_onnx_plugin.cpp |
| 3 | AdvanceStepFlashattn | ops-nn | advance_step | optim/advance_step |
| 8 | QuantScatter | ops-nn | quant_update_scatter | index/quant_update_scatter |
| 9 | TopKTopP | ops-nn | top_k_top_p_sample | index/top_k_top_p_sample |
| 14 | AdaptiveInstanceNormalization2DBackward | ops-nn | ada_layer_norm_grad | norm/ada_layer_norm_grad |
| 15 | AttentionSoftmaxWithSoftcappingAndDropout | ops-transformer | fused_floyd_attention | attention/fused_floyd_attention |
| 16 | Batched2DRopePositionEncodingBackward | ops-transformer | rotary_position_embedding_grad | posembedding/rotary_position_embedding_grad |
| 17 | EmbeddingWithInitialLayernormBackward | ops-nn | add_layer_norm_grad | norm/add_layer_norm_grad |
| 18 | FusedAddRmsnorm | ops-nn | add_rms_norm | norm/add_rms_norm |
| 19 | FusedResidualRmsNormBackward | ops-nn | add_rms_norm | norm/add_rms_norm |
| 20 | FusedRopeWithQkNormAndKvCacheUpdate | ops-transformer | qkv_rms_norm_rope_cache | posembedding/qkv_rms_norm_rope_cache |
| 21 | GaussianTopkSparseActivation | ops-transformer | moe_fused_topk | moe/moe_fused_topk |
| 22 | HybridAttentionMaskPreparation | ops-transformer | nsa_compress_attention | attention/nsa_compress_attention |
| 23 | HyenaFftSizePaddingRfft | ops-math | rfft1_d | math/rfft1_d |
| 24 | KvCacheUpdateWithRopeBackward | ops-transformer | norm_rope_concat_grad | posembedding/norm_rope_concat_grad |
| 25 | MaskedSoftmaxWithAttentionDropoutBackward | ops-nn | scaled_masked_softmax_grad_v2 | vfusion/scaled_masked_softmax_grad_v2 |
| 26 | MoeGroupScoreAggregationAndMasking | ops-transformer | mhc_sinkhorn | mhc/mhc_sinkhorn |
| 27 | MultiMaskAttentionAggregation | ops-transformer | mhc_post | mhc/mhc_post |
| 28 | MultimodalRopePositionComputationWithGridBasedIndexing | ops-transformer | rope_with_sin_cos_cache | posembedding/rope_with_sin_cos_cache |
| 29 | TanhGatedResidualAddBackward | ops-nn | modulate_grad | vfusion/modulate_grad |
| 30 | TimeDecayExponentialStabilization | ops-math | sim_thread_exponential | random/sim_thread_exponential |

## 按仓库分布

| 仓库 | 算子数量 | 算子列表 |
|------|----------|----------|
| ops-nn | 12 | GroupNormSwish, AdvanceStepFlashattn, QuantScatter, TopKTopP, SwigluQuant, DequantSwigluQuant, AdaptiveInstanceNormalization2DBackward, EmbeddingWithInitialLayernormBackward, FusedAddRmsnorm, FusedResidualRmsNormBackward, MaskedSoftmaxWithAttentionDropoutBackward, TanhGatedResidualAddBackward |
| ops-transformer | 15 | MoeComputeExpertTokens, MoeInitRouting, MoeFinalizeRouting, MoeGatingTopKSoftmax, KvRmsnormRopeCache, InterleaveRope, AttentionSoftmaxWithSoftcappingAndDropout, Batched2DRopePositionEncodingBackward, FusedRopeWithQkNormAndKvCacheUpdate, GaussianTopkSparseActivation, HybridAttentionMaskPreparation, KvCacheUpdateWithRopeBackward, MoeGroupScoreAggregationAndMasking, MultiMaskAttentionAggregation, MultimodalRopePositionComputationWithGridBasedIndexing |
| ops-math | 3 | RotaryMul, HyenaFftSizePaddingRfft, TimeDecayExponentialStabilization |
| ops-cv | 0 | - |

## 说明

- 每个算子包含两个文件：`.json` 配置文件和 `.py` 实现文件
- Benchmark 目录位置: `/root/Documents/trae_projects/test/ascendc-kernelgen-data/npu_benchmark/level2/`
- 本地四个仓库: ops-transformer、ops-nn、ops-math、ops-cv
- **精确匹配**: Benchmark 算子名与仓中算子目录名完全对应
- **近似匹配**: Benchmark 算子名与仓中算子名不完全一致，但功能对应。原因包括：
  - Benchmark 使用 CamelCase 命名，仓中使用 snake_case
  - Benchmark 算子名更具体（如包含 Backward、WithXxx 等后缀），仓中算子名更简洁
  - Benchmark 算子可能是仓中算子的特定变体或组合
- 关键参考文件: `ops-transformer/cmake/level2_ops_list` 包含所有 Level2 算子的 ACLNN API 头文件列表
- CANN 开源组织地址: https://gitcode.com/cann / https://atomgit.com/cann
