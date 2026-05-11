# aclnn 接口调用指南

## 概述

aclnn（Ascend Computing Language Neural Network）是 CANN 平台的标准算子调用接口。在 A5 迁移的精度验证阶段，**必须**通过 aclnn 接口调用算子，不使用 `torch.ops.npu.xxx` 或 `ascend_kernel` 等内部调用方式。

## aclnn 调用模式

### 两段式调用

aclnn 接口采用统一的两段式调用模式：

1. **aclnnXxxGetWorkspaceSize**：计算工作空间大小，确定执行资源
2. **aclnnXxxExecute**：执行算子计算

```c
// C 层面
aclnnStatus aclnnXxxGetWorkspaceSize(
    aclTensorList *x, ...,      // 输入
    aclTensor *out,             // 输出
    uint64_t *workspaceSize     // 工作空间大小（输出）
);

aclnnStatus aclnnXxxExecute(
    void *workspace,            // 工作空间地址
    uint64_t workspaceSize,     // 工作空间大小
    aclOpExecutor *executor,    // 执行器
    aclTensorList *x, ...,      // 输入
    aclTensor *out              // 输出
);
```

### Python 层调用

在 Python 层面，通过 `torch_npu` 的封装调用：

```python
import torch
import torch_npu

# 方式 1：torch_npu.aclnn 封装（推荐）
# 算子名使用 PascalCase
output = torch_npu.aclnn.AclnnAcosh(x)

# 方式 2：torch.ops.aclnn 注册接口
output = torch.ops.aclnn.acosh(x)

# 方式 3：显式两段式调用（需要更底层控制时）
workspace_size = torch_npu.aclnn.AclnnAcoshGetWorkspaceSize(x, output)
torch_npu.aclnn.AclnnAcoshExecute(workspace, workspace_size, x, output)
```

## 从 `torch.ops.npu.xxx` 迁移到 aclnn

### 命名转换规则

| 原调用 | aclnn 调用 | 规则 |
|--------|-----------|------|
| `torch.ops.npu.acosh(x)` | `torch.ops.aclnn.AclnnAcosh(x)` | 前缀 `Aclnn` + PascalCase |
| `torch.ops.npu.rms_norm(x, gamma, epsilon)` | `torch.ops.aclnn.AclnnRmsNorm(x, gamma, epsilon)` | 同上 |
| `torch.ops.npu.fast_gelu(x)` | `torch.ops.aclnn.AclnnFastGelu(x)` | 同上 |

### 参数传递差异

| 差异点 | torch.ops.npu | aclnn |
|--------|--------------|-------|
| 输出 tensor | 自动创建 | 部分接口需显式传入 |
| workspace | 框架管理 | 框架管理（Python 层） |
| 数据类型 | 自动推导 | 自动推导 |
| 设备 | 自动推导 | 自动推导 |

### 常见问题

1. **算子无 aclnn Python 封装**：需通过 C 扩展注册，或使用 op_adapter 框架
2. **算子名不匹配**：aclnn 接口名可能与原算子名不同，需查阅 `aclnn_<op_name>.h` 头文件
3. **输出 shape 未知**：部分算子需先调用 GetWorkspaceSize 确定输出 shape

## 精度测试中的 aclnn 调用模板

```python
def aclnn_call(x, **kwargs):
    """通过 aclnn 接口调用算子"""
    # Step 1: 确定输出 shape 和 dtype
    output_shape = x.shape  # 大多数 elementwise 算子输出 shape 与输入相同
    output_dtype = x.dtype

    # Step 2: 分配输出 tensor
    output = torch.zeros(output_shape, dtype=output_dtype, device=x.device)

    # Step 3: 调用 aclnn 接口
    # 替换为实际算子的 aclnn 接口名
    torch.ops.aclnn.<AclnnOpName>(x, output, **kwargs)

    return output
```

## 验证 aclnn 接口可用性

```python
import torch_npu

# 检查特定算子的 aclnn 接口是否可用
def check_aclnn_available(op_name):
    try:
        getattr(torch.ops.aclnn, op_name)
        return True
    except AttributeError:
        return False

# 示例
if check_aclnn_available("AclnnAcosh"):
    print("aclnn AclnnAcosh is available")
else:
    print("aclnn AclnnAcosh is NOT available, need C extension registration")
```
