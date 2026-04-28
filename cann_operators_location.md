# 昇腾 CANN 算子开源位置汇总

> 所有算子均来自 GitCode 上的 CANN 开源仓库，仓库列表：
>
> - [cann/ops-math](https://gitcode.com/cann/ops-math) — 数学类计算基础算子库
> - [cann/ops-nn](https://gitcode.com/cann/ops-nn) — 神经网络计算高阶算子库
> - [cann/ops-cv](https://gitcode.com/cann/ops-cv) — 图像处理算子库
> - [cann/ops-transformer](https://gitcode.com/cann/ops-transformer) — Transformer 类大模型算子库

***

## 总览表

|  序号 |          算子名称          |                  ACLNN API                 |   所在仓库   |                 仓库内路径                 | ascend910b | ascend910\_93 | ascend950 | \_def.cpp 路径                                                                                                                   |
| :-: | :--------------------: | :----------------------------------------: | :------: | :-----------------------------------: | :--------: | :-----------: | :-------: | :----------------------------------------------------------------------------------------------------------------------------- |
|  1  |          GELU          |                  aclnnGelu                 |  ops-nn  |            activation/gelu            |      ✓     |       ✓       |     ✓     | [gelu\_def.cpp](./ops-nn/activation/gelu/op_host/gelu_def.cpp)                                                                 |
|  2  |         SwiGLU         |                 aclnnSwiGlu                |  ops-nn  |          activation/swi\_glu          |      ✓     |       ✓       |     ✓     | [swi\_glu\_def.cpp](./ops-nn/activation/swi_glu/op_host/swi_glu_def.cpp)                                                       |
|  3  |           Add          |                  aclnnAdd                  | ops-math |                math/add               |      ✓     |       ✓       |     ✓     | [add\_def.cpp](./ops-math/math/add/op_host/add_def.cpp)                                                                        |
|  4  |           Abs          |                  aclnnAbs                  | ops-math |                math/abs               |      ✓     |       ✓       |     ✓     | [abs\_def.cpp](./ops-math/math/abs/op_host/abs_def.cpp)                                                                        |
|  5  |         Cumsum         |                 aclnnCumsum                | ops-math |              math/cumsum              |      ✓     |       ✓       |     ✓     | [cumsum\_def.cpp](./ops-math/math/cumsum/op_host/cumsum_def.cpp)                                                               |
|  6  |          Histc         |                 aclnnHistc                 | ops-math |           math/histogram\_v2          |      ✓     |       ✓       |     ✓     | [histogram\_v2\_def.cpp](./ops-math/math/histogram_v2/op_host/histogram_v2_def.cpp)                                            |
|  7  |           Sum          |               aclnnReduceSum               | ops-math |            math/reduce\_sum           |      ✓     |       ✓       |     ✓     | [reduce\_sum\_def.cpp](./ops-math/math/reduce_sum/op_host/reduce_sum_def.cpp)                                                  |
|  8  |          Sort          |          aclnnSort / aclnnArgsort          | ops-math |               math/sort               |      ✓     |       ✓       |     ✓     | [sort\_def.cpp](./ops-math/math/sort/op_host/sort_def.cpp)                                                                     |
|  9  |          TopK          |                  aclnnTopk                 | ops-math |            math/top\_k\_v2            |      ✓     |       ✓       |     ✓     | [top\_k\_v2\_def.cpp](./ops-math/math/top_k_v2/op_host/top_k_v2_def.cpp)                                                       |
|  10 |        LayerNorm       |               aclnnLayerNorm               |  ops-nn  |          norm/layer\_norm\_v4         |      ✓     |       ✓       |     ✓     | [layer\_norm\_v4\_def.cpp](./ops-nn/norm/layer_norm_v4/op_host/layer_norm_v4_def.cpp)                                          |
|  11 |        GroupNorm       |               aclnnGroupNorm               |  ops-nn  |          norm/group\_norm\_v2         |      ✓     |       ✓       |     ✓     | [group\_norm\_v2\_def.cpp](./ops-nn/norm/group_norm_v2/op_host/group_norm_v2_def.cpp)                                          |
|  12 |         Permute        |                aclnnPermute                | ops-math |          conversion/transpose         |      ✓     |       ✓       |     ✓     | [transpose\_def.cpp](./ops-math/conversion/transpose/op_host/transpose_def.cpp)                                                |
|  13 |           Cat          |                  aclnnCat                  | ops-math |           conversion/concat           |      ✗     |       ✗       |     ✓     | [concat\_def.cpp](./ops-math/conversion/concat/op_host/concat_def.cpp)                                                         |
|  14 |          Split         |    aclnnSplitTensor / aclnnSplitWithSize   | ops-math |          conversion/split\_v          |      ✓     |       ✓       |     ✓     | [split\_v\_def.cpp](./ops-math/conversion/split_v/op_host/split_v_def.cpp)                                                     |
|  15 |           Pad          | aclnnConstantPadNd / aclnnReplicationPad\* | ops-math |           conversion/pad\_v3          |      ✓     |       ✓       |     ✓     | [pad\_v3\_def.cpp](./ops-math/conversion/pad_v3/op_host/pad_v3_def.cpp)                                                        |
|  16 |         Repeat         |                 aclnnRepeat                | ops-math |               math/tile               |      ✓     |       ✓       |     ✓     | [tile\_def.cpp](./ops-math/math/tile/op_host/tile_def.cpp)                                                                     |
|  17 |          AdamW         |               aclnnApplyAdamW              |  ops-nn  |          optim/apply\_adam\_w         |      ✓     |       ✓       |     ✓     | [apply\_adam\_w\_def.cpp](./ops-nn/optim/apply_adam_w/op_host/apply_adam_w_def.cpp)                                            |
|  18 |          Index         |                 aclnnIndex                 |  ops-nn  |              index/index              |      ✓     |       ✓       |     ✓     | [index\_def.cpp](./ops-nn/index/index/op_host/index_def.cpp)                                                                   |
|  19 |        IndexPut        |              aclnnIndexPutImpl             |  ops-nn  |          index/index\_put\_v2         |      ✓     |       ✓       |     ✗     | [index\_put\_v2\_def.cpp](./ops-nn/index/index_put_v2/op_host/index_put_v2_def.cpp)                                            |
|  20 |         Gather         |        aclnnGatherV2 / aclnnGatherV3       |  ops-nn  |            index/gather\_v2           |      ✓     |       ✓       |     ✓     | [gather\_v2\_def.cpp](./ops-nn/index/gather_v2/op_host/gather_v2_def.cpp)                                                      |
|  21 |         Scatter        |             aclnnScatterUpdate             |  ops-nn  |             index/scatter             |      ✓     |       ✗       |     ✓     | [scatter\_def.cpp](./ops-nn/index/scatter/op_host/scatter_def.cpp)                                                             |
|  22 |         Nonzero        |        aclnnNonzero / aclnnNonzeroV2       |  ops-nn  |            index/non\_zero            |      ✓     |       ✓       |     ✓     | [non\_zero\_def.cpp](./ops-nn/index/non_zero/op_host/non_zero_def.cpp)                                                         |
|  23 |    RepeatInterleave    |            aclnnRepeatInterleave           |  ops-nn  |        index/repeat\_interleave       |      ✓     |       ✓       |     ✓     | [repeat\_interleave\_def.cpp](./ops-nn/index/repeat_interleave/op_host/repeat_interleave_def.cpp)                              |
|  24 | EmbeddingDenseBackward |         aclnnEmbeddingDenseBackward        |  ops-nn  |      index/embedding\_dense\_grad     |      ✓     |       ✗       |     ✓     | [embedding\_dense\_grad\_def.cpp](./ops-nn/index/embedding_dense_grad/op_host/embedding_dense_grad_def.cpp)                    |
|  25 |         NLLLoss        |                aclnnNLLLoss                |  ops-nn  |             loss/nll\_loss            |      ✓     |       ✓       |     ✓     | [nll\_loss\_def.cpp](./ops-nn/loss/nll_loss/op_host/nll_loss_def.cpp)                                                          |
|  26 |        AvgPool3d       |               aclnnAvgPool3d               |  ops-nn  |         pooling/avg\_pool3\_d         |      ✓     |       ✓       |     ✓     | [avg\_pool3\_d\_def.cpp](./ops-nn/pooling/avg_pool3_d/op_host/avg_pool3_d_def.cpp)                                             |
|  27 |        MaxPool3d       |          aclnnMaxPool3dWithArgmax          |  ops-nn  | pooling/max\_pool3d\_with\_argmax\_v2 |      ✓     |       ✓       |     ✓     | [max\_pool3d\_with\_argmax\_v2\_def.cpp](./ops-nn/pooling/max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_def.cpp) |
|  28 |       Interpolate      |                 aclnnResize                |  ops-cv  |       image/resize\_bilinear\_v2      |      ✓     |       ✓       |     ✓     | [resize\_bilinear\_v2\_def.cpp](./ops-cv/image/resize_bilinear_v2/op_host/resize_bilinear_v2_def.cpp)                          |
|  29 |      DynamicQuant      |              aclnnDynamicQuant             |  ops-nn  |          quant/dynamic\_quant         |      ✓     |       ✓       |     ✓     | [dynamic\_quant\_def.cpp](./ops-nn/quant/dynamic_quant/op_host/dynamic_quant_def.cpp)                                          |
|  30 |           NMS          |           aclnnNonMaxSuppression           |  ops-cv  |  objdetect/non\_max\_suppression\_v6  |      ✗     |       ✗       |     ✗     | 无 \_def.cpp（AICPU 算子）                                                                                                          |
|  31 |           IOU          |                  aclnnIou                  |  ops-cv  |           objdetect/iou\_v2           |      ✓     |       ✓       |     ✓     | [iou\_v2\_def.cpp](./ops-cv/objdetect/iou_v2/op_host/iou_v2_def.cpp)                                                           |

> **说明**：✓ / ✗ 依据各算子文档中"产品支持情况"表格，映射关系：Atlas A2 训练/推理系列 → ascend910b，Atlas A3 训练/推理系列 → ascend910\_93，Ascend 950PR/950DT → ascend950。`_def.cpp` 中的 `AddConfig` 仅声明需要特化 tiling 的平台，不代表全部支持范围。

***

## 各算子详细说明

**1. GELU**

- 仓库：`cann/ops-nn`
- 路径：`activation/gelu`
- API：`aclnnGelu` / `aclnnGeluGrad`
- 文档：`activation/gelu/docs/aclnnGelu.md`
- \_def.cpp：[gelu\_def.cpp](./ops-nn/activation/gelu/op_host/gelu_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**2. SwiGLU**

- 仓库：`cann/ops-nn`
- 路径：`activation/swi_glu`
- API：`aclnnSwiGlu`
- 文档：`activation/swi_glu/docs/aclnnSwiGlu.md`
- \_def.cpp：[swi\_glu\_def.cpp](./ops-nn/activation/swi_glu/op_host/swi_glu_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**3. Add**

- 仓库：`cann/ops-math`
- 路径：`math/add`
- API：`aclnnAdd` / `aclnnInplaceAdd` / `aclnnAddV3`
- 文档：`math/add/docs/aclnnAdd&aclnnInplaceAdd.md`
- \_def.cpp：[add\_def.cpp](./ops-math/math/add/op_host/add_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**4. Abs**

- 仓库：`cann/ops-math`
- 路径：`math/abs`
- API：`aclnnAbs`
- 文档：`math/abs/docs/aclnnAbs.md`
- \_def.cpp：[abs\_def.cpp](./ops-math/math/abs/op_host/abs_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**5. Cumsum**

- 仓库：`cann/ops-math`
- 路径：`math/cumsum`
- API：`aclnnCumsum` / `aclnnCumsumV2`
- 文档：`math/cumsum/docs/aclnnCumsum.md`
- \_def.cpp：[cumsum\_def.cpp](./ops-math/math/cumsum/op_host/cumsum_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**6. Histc**

- 仓库：`cann/ops-math`
- 路径：`math/histogram_v2`
- API：`aclnnHistc`
- 文档：`math/histogram_v2/docs/aclnnHistc.md`
- \_def.cpp：[histogram\_v2\_def.cpp](./ops-math/math/histogram_v2/op_host/histogram_v2_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**7. Sum**

- 仓库：`cann/ops-math`
- 路径：`math/reduce_sum`
- API：`aclnnReduceSum`
- 文档：`math/reduce_sum/docs/aclnnReduceSum.md`
- \_def.cpp：[reduce\_sum\_def.cpp](./ops-math/math/reduce_sum/op_host/reduce_sum_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**8. Sort**

- 仓库：`cann/ops-math`
- 路径：`math/sort`
- API：`aclnnSort` / `aclnnArgsort`
- 文档：`math/sort/docs/aclnnSort.md`
- \_def.cpp：[sort\_def.cpp](./ops-math/math/sort/op_host/sort_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**9. TopK**

- 仓库：`cann/ops-math`
- 路径：`math/top_k_v2`（注意：`math/topk` 为旧版本，无 `_def.cpp`）
- API：`aclnnTopk`
- 文档：`math/topk/docs/aclnnTopk.md`
- \_def.cpp：[top\_k\_v2\_def.cpp](./ops-math/math/top_k_v2/op_host/top_k_v2_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**10. LayerNorm**

- 仓库：`cann/ops-nn`
- 路径：`norm/layer_norm_v4`（最新版本，含 aclnnLayerNorm 接口）
- API：`aclnnLayerNorm` / `aclnnFastLayerNorm`
- 文档：`norm/layer_norm_v4/docs/aclnnLayerNorm&aclnnLayerNormWithImplMode.md`
- \_def.cpp：[layer\_norm\_v4\_def.cpp](./ops-nn/norm/layer_norm_v4/op_host/layer_norm_v4_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**11. GroupNorm**

- 仓库：`cann/ops-nn`
- 路径：`norm/group_norm_v2`（注意：`norm/group_norm` 为旧版本，无 `_def.cpp`）
- API：`aclnnGroupNorm`
- 文档：`norm/group_norm/docs/aclnnGroupNorm.md`
- \_def.cpp：[group\_norm\_v2\_def.cpp](./ops-nn/norm/group_norm_v2/op_host/group_norm_v2_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**12. Permute**

- 仓库：`cann/ops-math`
- 路径：`conversion/transpose`
- API：`aclnnPermute`
- 文档：`conversion/transpose/docs/aclnnPermute.md`
- \_def.cpp：[transpose\_def.cpp](./ops-math/conversion/transpose/op_host/transpose_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**13. Cat**

- 仓库：`cann/ops-math`
- 路径：`conversion/concat`
- API：`aclnnCat`
- \_def.cpp：[concat\_def.cpp](./ops-math/conversion/concat/op_host/concat_def.cpp)
- 文档支持平台：910b ✗, 910\_93 ✗, 950 ✓

**14. Split**

- 仓库：`cann/ops-math`
- 路径：`conversion/split_v`
- API：`aclnnSplitTensor` / `aclnnSplitWithSize`
- 文档：`conversion/split_v/docs/aclnnSplitTensor.md`
- \_def.cpp：[split\_v\_def.cpp](./ops-math/conversion/split_v/op_host/split_v_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**15. Pad**

- 仓库：`cann/ops-math`
- 路径：`conversion/pad_v3`
- API：`aclnnConstantPadNd` / `aclnnReplicationPad1d` / `aclnnReplicationPad2d` / `aclnnReplicationPad3d`
- 文档：`conversion/pad_v3/docs/aclnnConstantPadNd.md`
- \_def.cpp：[pad\_v3\_def.cpp](./ops-math/conversion/pad_v3/op_host/pad_v3_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**16. Repeat**

- 仓库：`cann/ops-math`
- 路径：`math/tile`
- API：`aclnnRepeat`
- 文档：`math/tile/docs/aclnnRepeat.md`
- \_def.cpp：[tile\_def.cpp](./ops-math/math/tile/op_host/tile_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**17. AdamW**

- 仓库：`cann/ops-nn`
- 路径：`optim/apply_adam_w`
- API：`aclnnApplyAdamW`
- 文档：`optim/apply_adam_w/docs/aclnnApplyAdamW.md`
- \_def.cpp：[apply\_adam\_w\_def.cpp](./ops-nn/optim/apply_adam_w/op_host/apply_adam_w_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**18. Index**

- 仓库：`cann/ops-nn`
- 路径：`index/index`
- API：`aclnnIndex`
- 文档：`index/index/docs/aclnnIndex.md`
- \_def.cpp：[index\_def.cpp](./ops-nn/index/index/op_host/index_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**19. IndexPut**

- 仓库：`cann/ops-nn`
- 路径：`index/index_put_v2`
- API：`aclnnIndexPutImpl`
- 文档：`index/index_put_v2/docs/aclnnIndexPutImpl.md`
- \_def.cpp：[index\_put\_v2\_def.cpp](./ops-nn/index/index_put_v2/op_host/index_put_v2_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✗

**20. Gather**

- 仓库：`cann/ops-nn`
- 路径：`index/gather_v2`
- API：`aclnnGatherV2` / `aclnnGatherV3`
- \_def.cpp：[gather\_v2\_def.cpp](./ops-nn/index/gather_v2/op_host/gather_v2_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**21. Scatter**

- 仓库：`cann/ops-nn`
- 路径：`index/scatter`
- API：`aclnnScatterUpdate`（对应 `aclnnInplaceScatterUpdate`）
- 文档：`index/scatter/docs/aclnnInplaceScatterUpdate.md`
- \_def.cpp：[scatter\_def.cpp](./ops-nn/index/scatter/op_host/scatter_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✗, 950 ✓

**22. Nonzero**

- 仓库：`cann/ops-nn`
- 路径：`index/non_zero`
- API：`aclnnNonzero` / `aclnnNonzeroV2`
- 文档：`index/non_zero/docs/aclnnNonzero.md`
- \_def.cpp：[non\_zero\_def.cpp](./ops-nn/index/non_zero/op_host/non_zero_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**23. RepeatInterleave**

- 仓库：`cann/ops-nn`
- 路径：`index/repeat_interleave`
- API：`aclnnRepeatInterleave` / `aclnnRepeatInterleaveWithDim` / `aclnnRepeatInterleaveInt` / `aclnnRepeatInterleaveIntWithDim` / `aclnnRepeatInterleaveTensor`
- 文档：`index/repeat_interleave/docs/aclnnRepeatInterleave.md`
- \_def.cpp：[repeat\_interleave\_def.cpp](./ops-nn/index/repeat_interleave/op_host/repeat_interleave_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**24. EmbeddingDenseBackward**

- 仓库：`cann/ops-nn`
- 路径：`index/embedding_dense_grad`
- API：`aclnnEmbeddingDenseBackward`
- 文档：`index/embedding_dense_grad/docs/aclnnEmbeddingDenseBackward.md`
- \_def.cpp：[embedding\_dense\_grad\_def.cpp](./ops-nn/index/embedding_dense_grad/op_host/embedding_dense_grad_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✗, 950 ✓

**25. NLLLoss**

- 仓库：`cann/ops-nn`
- 路径：`loss/nll_loss`
- API：`aclnnNLLLoss` / `aclnnNLLLoss2d`
- 文档：`loss/nll_loss/docs/aclnnNLLLoss.md`
- \_def.cpp：[nll\_loss\_def.cpp](./ops-nn/loss/nll_loss/op_host/nll_loss_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**26. AvgPool3d**

- 仓库：`cann/ops-nn`
- 路径：`pooling/avg_pool3_d`
- API：`aclnnAvgPool3d` / `aclnnAvgPool2d`
- 文档：`pooling/avg_pool3_d/docs/aclnnAvgPool3d.md`
- \_def.cpp：[avg\_pool3\_d\_def.cpp](./ops-nn/pooling/avg_pool3_d/op_host/avg_pool3_d_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**27. MaxPool3d**

- 仓库：`cann/ops-nn`
- 路径：`pooling/max_pool3d_with_argmax_v2`
- API：`aclnnMaxPool3dWithArgmax` / `aclnnMaxPool2dWithIndices`
- 文档：`pooling/max_pool3d_with_argmax_v2/docs/aclnnMaxPool3dWithArgmax.md`
- \_def.cpp：[max\_pool3d\_with\_argmax\_v2\_def.cpp](./ops-nn/pooling/max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**28. Interpolate**

- 仓库：`cann/ops-cv`
- 路径：`image/resize_bilinear_v2`（双线性插值）
- API：`aclnnResize`
- 文档：`image/resize_bilinear_v2/docs/aclnnResize.md`
- \_def.cpp：[resize\_bilinear\_v2\_def.cpp](./ops-cv/image/resize_bilinear_v2/op_host/resize_bilinear_v2_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓
- 注：CANN 中 Interpolate 功能由多个 resize/upsample 算子实现，包括：
  - `image/resize_bilinear_v2` — 双线性插值
  - `image/resize_bicubic_v2` — 双三次插值
  - `image/resize_nearest_neighbor_v2` — 最近邻插值
  - `image/resize_linear` — 线性插值
  - `image/upsample_nearest` — 最近邻上采样
  - `image/upsample_bilinear2d` — 双线性上采样
  - `image/upsample_bicubic2d` — 双三次上采样

**29. DynamicQuant**

- 仓库：`cann/ops-nn`
- 路径：`quant/dynamic_quant`
- API：`aclnnDynamicQuant` / `aclnnDynamicQuantV3`
- 文档：`quant/dynamic_quant/docs/aclnnDynamicQuant.md`
- \_def.cpp：[dynamic\_quant\_def.cpp](./ops-nn/quant/dynamic_quant/op_host/dynamic_quant_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

**30. NMS**

- 仓库：`cann/ops-cv`
- 路径：`objdetect/non_max_suppression_v6`
- API：`aclnnNonMaxSuppression`
- 文档：`objdetect/non_max_suppression_v6/docs/aclnnNonMaxSuppression.md`
- \_def.cpp：**无**（该算子使用 `OP_TYPE_REGISTER` + `ADD_TO_LAUNCHER_LIST_AICORE` 模式，无传统 `_def.cpp` 文件）
- 文档声明支持：仅 Atlas 推理系列产品，不支持 ascend910b / ascend910\_93 / ascend950
- 关键源码：[non\_max\_suppression\_v6.cpp](./ops-cv/objdetect/non_max_suppression_v6/op_host/op_api/non_max_suppression_v6.cpp)

**31. IOU**

- 仓库：`cann/ops-cv`
- 路径：`objdetect/iou_v2`
- API：`aclnnIou`
- 文档：`objdetect/iou_v2/docs/aclnnIou.md`
- \_def.cpp：[iou\_v2\_def.cpp](./ops-cv/objdetect/iou_v2/op_host/iou_v2_def.cpp)
- 文档支持平台：910b ✓, 910\_93 ✓, 950 ✓

***

## 三平台支持情况汇总

### 同时支持 ascend910b + ascend910\_93 + ascend950 的算子（23 个）

|        算子        |                                                            \_def.cpp                                                           |
| :--------------: | :----------------------------------------------------------------------------------------------------------------------------: |
|       GELU       |                                 [gelu\_def.cpp](./ops-nn/activation/gelu/op_host/gelu_def.cpp)                                 |
|      SwiGLU      |                            [swi\_glu\_def.cpp](./ops-nn/activation/swi_glu/op_host/swi_glu_def.cpp)                            |
|        Add       |                                     [add\_def.cpp](./ops-math/math/add/op_host/add_def.cpp)                                    |
|        Abs       |                                     [abs\_def.cpp](./ops-math/math/abs/op_host/abs_def.cpp)                                    |
|      Cumsum      |                                [cumsum\_def.cpp](./ops-math/math/cumsum/op_host/cumsum_def.cpp)                                |
|       Histc      |                       [histogram\_v2\_def.cpp](./ops-math/math/histogram_v2/op_host/histogram_v2_def.cpp)                      |
|        Sum       |                          [reduce\_sum\_def.cpp](./ops-math/math/reduce_sum/op_host/reduce_sum_def.cpp)                         |
|       Sort       |                                   [sort\_def.cpp](./ops-math/math/sort/op_host/sort_def.cpp)                                   |
|       TopK       |                            [top\_k\_v2\_def.cpp](./ops-math/math/top_k_v2/op_host/top_k_v2_def.cpp)                            |
|     LayerNorm    |                      [layer\_norm\_v4\_def.cpp](./ops-nn/norm/layer_norm_v4/op_host/layer_norm_v4_def.cpp)                     |
|     GroupNorm    |                      [group\_norm\_v2\_def.cpp](./ops-nn/norm/group_norm_v2/op_host/group_norm_v2_def.cpp)                     |
|      Permute     |                         [transpose\_def.cpp](./ops-math/conversion/transpose/op_host/transpose_def.cpp)                        |
|       Split      |                           [split\_v\_def.cpp](./ops-math/conversion/split_v/op_host/split_v_def.cpp)                           |
|        Pad       |                             [pad\_v3\_def.cpp](./ops-math/conversion/pad_v3/op_host/pad_v3_def.cpp)                            |
|      Repeat      |                                   [tile\_def.cpp](./ops-math/math/tile/op_host/tile_def.cpp)                                   |
|       AdamW      |                       [apply\_adam\_w\_def.cpp](./ops-nn/optim/apply_adam_w/op_host/apply_adam_w_def.cpp)                      |
|       Index      |                                  [index\_def.cpp](./ops-nn/index/index/op_host/index_def.cpp)                                  |
|      Gather      |                            [gather\_v2\_def.cpp](./ops-nn/index/gather_v2/op_host/gather_v2_def.cpp)                           |
|      Nonzero     |                             [non\_zero\_def.cpp](./ops-nn/index/non_zero/op_host/non_zero_def.cpp)                             |
| RepeatInterleave |                [repeat\_interleave\_def.cpp](./ops-nn/index/repeat_interleave/op_host/repeat_interleave_def.cpp)               |
|      NLLLoss     |                              [nll\_loss\_def.cpp](./ops-nn/loss/nll_loss/op_host/nll_loss_def.cpp)                             |
|     AvgPool3d    |                       [avg\_pool3\_d\_def.cpp](./ops-nn/pooling/avg_pool3_d/op_host/avg_pool3_d_def.cpp)                       |
|     MaxPool3d    | [max\_pool3d\_with\_argmax\_v2\_def.cpp](./ops-nn/pooling/max_pool3d_with_argmax_v2/op_host/max_pool3d_with_argmax_v2_def.cpp) |
|    Interpolate   |              [resize\_bilinear\_v2\_def.cpp](./ops-cv/image/resize_bilinear_v2/op_host/resize_bilinear_v2_def.cpp)             |
|   DynamicQuant   |                      [dynamic\_quant\_def.cpp](./ops-nn/quant/dynamic_quant/op_host/dynamic_quant_def.cpp)                     |
|        IOU       |                              [iou\_v2\_def.cpp](./ops-cv/objdetect/iou_v2/op_host/iou_v2_def.cpp)                              |

### 部分平台不支持的算子（6 个）

|           算子           | ascend910b | ascend910\_93 | ascend950 |                                                  \_def.cpp                                                  |
| :--------------------: | :--------: | :-----------: | :-------: | :---------------------------------------------------------------------------------------------------------: |
|           Cat          |      ✗     |       ✗       |     ✓     |                    [concat\_def.cpp](./ops-math/conversion/concat/op_host/concat_def.cpp)                   |
|        IndexPut        |      ✓     |       ✓       |     ✗     |             [index\_put\_v2\_def.cpp](./ops-nn/index/index_put_v2/op_host/index_put_v2_def.cpp)             |
|         Scatter        |      ✓     |       ✗       |     ✓     |                      [scatter\_def.cpp](./ops-nn/index/scatter/op_host/scatter_def.cpp)                     |
| EmbeddingDenseBackward |      ✓     |       ✗       |     ✓     | [embedding\_dense\_grad\_def.cpp](./ops-nn/index/embedding_dense_grad/op_host/embedding_dense_grad_def.cpp) |

### 三平台均不支持的算子（1 个）

|  算子 |                       说明                      |
| :-: | :-------------------------------------------: |
| NMS | 无 `_def.cpp`，使用 AICPU 模式，文档声明仅支持 Atlas 推理系列产品 |

