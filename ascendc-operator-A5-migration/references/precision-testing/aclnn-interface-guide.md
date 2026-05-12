# aclnn 接口调用指南

## 概述

aclnn（Ascend Computing Language Neural Network）是 CANN 平台的标准算子调用接口。在 A5 迁移的精度验证阶段，**必须**通过 aclnn 接口调用算子，不使用 `import ascend_kernel` 等直接加载 `.so` 的方式。

**核心认知**：Python 层面**不存在** `torch.ops.aclnn.*` 命名空间。aclnn 接口在 C++ 层面通过 `EXEC_NPU_CMD(aclnnXxx, ...)` 宏封装，Python 层面通过 `torch.ops.npu.<op_name>(...)` 或 `torch.ops.ascend_kernel.<op_name>(...)` 调用。

## 调用链路全景

```
Python 层:  torch.ops.npu.<op_name>(x, ...)
    ↓ (PyTorch C++ Extension 注册)
C++ 层:     EXEC_NPU_CMD(aclnnXxx, x, ..., result)
    ↓ (宏展开)
C 层:       aclnnXxxGetWorkspaceSize(...)  →  计算工作空间大小
            aclnnXxxExecute(...)            →  执行算子计算
```

## C 层面两段式调用（仅供理解）

aclnn 接口在 C 层面采用统一的两段式调用模式：

1. **aclnnXxxGetWorkspaceSize**：计算工作空间大小，确定执行资源
2. **aclnnXxxExecute**：执行算子计算

```c
// C 层面（仅供理解，Python 测试不需要直接调用）
aclnnStatus aclnnXxxGetWorkspaceSize(
    aclTensor *x, ...,           // 输入
    aclTensor *out,              // 输出
    uint64_t *workspaceSize      // 工作空间大小（输出）
);

aclnnStatus aclnnXxxExecute(
    void *workspace,             // 工作空间地址
    uint64_t workspaceSize,      // 工作空间大小
    aclOpExecutor *executor,     // 执行器
    aclTensor *x, ...,           // 输入
    aclTensor *out               // 输出
);
```

## C++ 层面 EXEC_NPU_CMD 封装

C++ 层面通过 `EXEC_NPU_CMD` 宏封装两段式调用，定义在 `csrc/utils/torch_aclnn_helper.h`：

```cpp
// 宏定义核心逻辑（简化版）
#define EXEC_NPU_CMD(aclnn_api, ...)                                          \
    do {                                                                      \
        auto getWorkspaceSizeFuncAddr = GetOpApiFuncAddr(#aclnn_api "GetWorkspaceSize"); \
        auto opApiFuncAddr = GetOpApiFuncAddr(#aclnn_api);                    \
        auto converted_params = ConvertTypes(__VA_ARGS__, ...);               \
        auto workspace_status = call(getWorkspaceSizeFunc, converted_params); \
        /* ... workspace 分配 ... */                                          \
        auto acl_call = [...]() -> int {                                      \
            OpApiFunc opApiFunc = reinterpret_cast<OpApiFunc>(opApiFuncAddr); \
            return opApiFunc(workspace_addr, workspace_size, executor, acl_stream); \
        };                                                                    \
        at_npu::native::OpCommand cmd;                                        \
        cmd.Name(#aclnn_api);                                                 \
        cmd.SetCustomHandler(acl_call);                                       \
        cmd.Run();                                                            \
    } while (false)
```

**⚠️ 重要：aclnn L2 接口是多路径调度器，不是简单的 1:1 映射**

aclnn L2 接口（如 `aclnnGather`）内部通常包含多路径调度逻辑，根据芯片型号（SOC version）和输入特征（shape、dtype、contiguity 等）动态选择不同的 L0 底层算子。**不能假设 aclnn 接口名与底层 L0 算子名一一对应。**

典型示例（`aclnnGather`）：
```
aclnnGatherGetWorkspaceSize(...)
  → CalGather() 调度逻辑
    ├─ 910B/910_93 + 满足条件 → l0op::GatherElementsV2
    ├─ 950 (RegBase)           → l0op::GatherElements (gather_elements_apt 内核)
    ├─ MOE 场景                → l0op::GatherV2
    └─ 其他                    → l0op::GatherElements (AiCore/AiCPU)
```

**MUST 通过阅读 `op_host/op_api/aclnn_*.cpp` 源码确认 950 上的实际调度路径。**

**实际使用示例**（来自 `csrc/aclnn/avg_pool3d.cpp`）：

```cpp
EXEC_NPU_CMD(aclnnAvgPool3d, self, kernel_size, stride, padding,
              ceil_mode, count_include_pad, divisor_override, result);
```

## Python 层调用方式

### 方式 1：torch.ops.npu 命名空间（推荐，CANN 标准方式）

算子通过 C++ Extension 注册到 `torch.ops.npu` 命名空间后，Python 层直接调用：

```python
import torch
import torch_npu

# 单输入算子
output = torch.ops.npu.acosh(x)

# 多输入 + 属性参数
output = torch.ops.npu.rms_norm(x, gamma, epsilon=1e-6)

# 多输出算子（返回 tuple）
output1, output2 = torch.ops.npu.some_op(x, y)
```

**注册方式**：算子通过 `csrc/aclnn/<op_name>.cpp` 中的 `TORCH_LIBRARY` 宏注册：

```cpp
TORCH_LIBRARY(ascend_kernel, m) {
    m.def("avg_pool3d(Tensor self, ...)", &avg_pool3d);
}
```

注册后 Python 层可通过 `torch.ops.ascend_kernel.<op_name>(...)` 或 `torch.ops.npu.<op_name>(...)` 调用。

### 方式 2：ascend_kernel 包导入（项目开发阶段）

在算子项目开发阶段，通过 `import ascend_kernel` 加载自定义算子：

```python
try:
    import ascend_kernel
except ImportError:
    import os, glob
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir
    for _ in range(5):
        if os.path.exists(os.path.join(project_root, "build.sh")):
            break
        project_root = os.path.dirname(project_root)
    lib_pattern = os.path.join(project_root, "python/ascend_kernel/ascend_kernel/lib/*.so")
    lib_files = glob.glob(lib_pattern)
    if lib_files:
        torch.ops.load_library(lib_files[0])
    else:
        raise ImportError("Could not find ascend_kernel library")
```

**注意**：此方式仅用于开发阶段，生产环境应使用方式 1。

### 方式 3：op_adapter 框架封装

部分算子通过 op_adapter 框架注册，调用方式与方式 1 相同。

## 如何确认算子的 Python 调用方式

### 方法 1：查看算子安装后的注册信息

```python
import torch
import torch_npu

# 列出 npu 命名空间下的算子
npu_ops = [op for op in dir(torch.ops.npu) if not op.startswith('_')]
print(f"Available npu ops: {len(npu_ops)}")

# 列出 ascend_kernel 命名空间下的算子
if hasattr(torch.ops, 'ascend_kernel'):
    ak_ops = [op for op in dir(torch.ops.ascend_kernel) if not op.startswith('_')]
    print(f"Available ascend_kernel ops: {len(ak_ops)}")

# 检查特定算子是否可用
def check_op_available(namespace, op_name):
    try:
        ns = getattr(torch.ops, namespace)
        getattr(ns, op_name)
        return True
    except AttributeError:
        return False

print(check_op_available("npu", "acosh"))
print(check_op_available("ascend_kernel", "acosh"))
```

### 方法 2：查看算子包的 aclnn 头文件

```bash
# 在 CANN 安装目录中查找 aclnn 头文件
find ${ASCEND_HOME_PATH} -name "aclnn_*.h" | grep <op_name>

# 查看头文件中的接口定义（确认 C 层面的接口名）
cat ${ASCEND_HOME_PATH}/include/aclnn_<op_name>.h
```

### 方法 3：查看算子的 _def.cpp 中的 ACLNNTYPE

```python
# 从算子的 _def.cpp 中提取 ACLNNTYPE
# 例如：ACLNNTYPE aclnn_acosh
# → C++ 层 EXEC_NPU_CMD(aclnnAcosh, ...)
# → Python 层 torch.ops.npu.acosh(x)
```

### 方法 4：查看 csrc/aclnn/ 目录下的 C++ 封装

```bash
# 查看算子的 C++ 封装文件
ls csrc/aclnn/<op_name>.cpp

# 查看注册方式
grep "TORCH_LIBRARY\|m.def" csrc/aclnn/<op_name>.cpp
```

## 从 `import ascend_kernel` 迁移到 `torch.ops.npu`

### 迁移对照表

| 原调用方式 | 迁移后调用方式 | 说明 |
|-----------|--------------|------|
| `import ascend_kernel; torch.ops.ascend_kernel.<op>(x)` | `torch.ops.npu.<op>(x)` | 生产环境推荐 |
| `torch.ops.load_library("xxx.so"); torch.ops.ascend_kernel.<op>(x)` | `torch.ops.npu.<op>(x)` | 移除手动加载 |
| `torch.ops.npu.<op>(x)` | `torch.ops.npu.<op>(x)` | 已是标准方式，无需修改 |

### 迁移步骤

1. **确认算子已安装到 CANN 环境**：运行 `./custom_opp_<target>_run.sh install`
2. **移除 `import ascend_kernel` 和 `torch.ops.load_library` 代码**
3. **替换命名空间**：将 `torch.ops.ascend_kernel.` 替换为 `torch.ops.npu.`
4. **验证参数签名**：确认参数列表与 C++ 封装一致
5. **运行验证**：执行替换后的测试，确认输出一致

### 常见问题

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| `AttributeError: module 'torch.ops.npu' has no attribute 'xxx'` | 算子未注册到 npu 命名空间 | 检查算子包是否正确安装，运行 `./custom_opp_run.sh install` |
| `RuntimeError: aclnn execute failed` | 输入参数不匹配 | 检查输入 dtype/shape/设备是否正确 |
| `ImportError: Could not find ascend_kernel library` | 开发阶段 .so 未编译 | 先编译算子项目，或切换到 `torch.ops.npu` 方式 |
| 算子包安装后仍找不到 | 环境变量未更新 | `source ${CANN_PATH}/set_env.sh` 后重试 |

## NPU 调用方式选择决策树

```
算子是否有 PyTorch 原生同名接口？
  ├─ 是（如 torch.gather, torch.acosh, torch.sigmoid, torch.nn.functional.gelu 等）
  │   → 直接使用 PyTorch 原生接口（torch_npu 自动分发到 NPU）
  │   → 示例: torch.gather(x, dim, index)  # 自动走 aclnnGather
  └─ 否
      ├─ 算子是否注册到 torch.ops.npu 命名空间？
      │   ├─ 是 → torch.ops.npu.<op_name>(...)
      │   │       → 示例: torch.ops.npu.fast_gelu(x)  # 走 aclnnFastGelu
      │   └─ 否 → 需先完成算子注册
      └─ 开发阶段可用 torch.ops.ascend_kernel.<op_name>(...)
              → 示例: torch.ops.ascend_kernel.my_custom_op(x)
```

### 常见算子的 PyTorch 原生接口映射

| 算子 | PyTorch 原生接口 | 说明 |
|------|-----------------|------|
| gather_elements_v2 | `torch.gather(x, dim, index)` | 语义完全对齐 |
| acosh | `torch.acosh(x)` | 直接映射 |
| sigmoid | `torch.sigmoid(x)` | 直接映射 |
| gelu | `torch.nn.functional.gelu(x)` | 直接映射 |
| rms_norm | 无原生接口 | 需用 `torch.ops.npu.rms_norm(x, gamma, epsilon)` |
| fast_gelu | 无原生接口 | 需用 `torch.ops.npu.fast_gelu(x)` |

### 如何确认算子的调用方式

```python
import torch
import torch_npu

# 方法 1：尝试 PyTorch 原生接口
try:
    result = torch.gather(x, dim, index)
    print("torch.gather works on NPU")
except Exception as e:
    print(f"torch.gather failed: {e}")

# 方法 2：检查 torch.ops.npu 命名空间
try:
    getattr(torch.ops.npu, "fast_gelu")
    print("torch.ops.npu.fast_gelu is available")
except AttributeError:
    print("torch.ops.npu.fast_gelu is NOT available")
```

## 数据生成规范

**核心原则**：所有测试数据**必须在 CPU 上生成，再通过 `.to(device)` 搬运到 NPU**。

### 原因

部分 PyTorch 函数在 NPU 上不可用或行为异常：
- `torch.arange`：NPU 上可能触发 `aclnnArange` 失败
- `torch.randint`：NPU 上可能触发 `aclnnRandom` 失败
- `torch.full`：部分 dtype 在 NPU 上不支持

### 正确做法

```python
# ✅ 正确：CPU 生成 → .to(device) 搬运
def _make_random(shape, dtype, device):
    x = torch.rand(shape, dtype=torch.float32) * (HIGH - LOW) + LOW
    return x.to(dtype=dtype, device=device)

def _make_arange(shape, dtype, device):
    x = torch.arange(1, int(np.prod(shape)) + 1, dtype=torch.float32).reshape(shape)
    return x.to(dtype=dtype, device=device)

def _make_constant(shape, value, dtype, device):
    x = torch.full(shape, float(value), dtype=torch.float32)
    return x.to(dtype=dtype, device=device)

def _make_index(shape, max_val, device):
    idx = torch.randint(0, max_val, shape, dtype=torch.int64)
    return idx.to(device=device)
```

### 错误做法

```python
# ❌ 错误：直接在 NPU 上生成
x = torch.arange(1, 129, dtype=torch.float32, device="npu:0")  # 可能失败
x = torch.rand(shape, dtype=torch.float32, device="npu:0")      # 部分场景失败
```

## 精度测试中的调用模板

### 单输入算子

```python
def npu_call(x, **kwargs):
    return torch.ops.npu.<op_name>(x, **kwargs)

def cpu_reference(x, dtype, **kwargs):
    return torch.<pytorch_op>(x.cpu().float(), **kwargs).to(dtype)
```

### 多输入算子

```python
def npu_call(x, y, **kwargs):
    return torch.ops.npu.<op_name>(x, y, **kwargs)

def cpu_reference(x, y, dtype, **kwargs):
    return torch.<pytorch_op>(x.cpu().float(), y.cpu().float(), **kwargs).to(dtype)
```

### 多输出算子

```python
def npu_call(x, **kwargs):
    result = torch.ops.npu.<op_name>(x, **kwargs)
    return result  # tuple of tensors

def cpu_reference(x, dtype, **kwargs):
    result = torch.<pytorch_op>(x.cpu().float(), **kwargs)
    if isinstance(result, tuple):
        return tuple(r.to(dtype) for r in result)
    return result.to(dtype)
```

### 开发阶段（ascend_kernel 方式）

```python
try:
    import ascend_kernel
except ImportError:
    import os, glob
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = script_dir
    for _ in range(5):
        if os.path.exists(os.path.join(project_root, "build.sh")):
            break
        project_root = os.path.dirname(project_root)
    lib_pattern = os.path.join(project_root, "python/ascend_kernel/ascend_kernel/lib/*.so")
    lib_files = glob.glob(lib_pattern)
    if lib_files:
        torch.ops.load_library(lib_files[0])
    else:
        raise ImportError("Could not find ascend_kernel library")

def npu_call(x, **kwargs):
    return torch.ops.ascend_kernel.<op_name>(x, **kwargs)
```
