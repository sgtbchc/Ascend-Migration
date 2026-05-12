# 自定义算子 PyTorch 绑定构建指南

## 概述

CANN OPP 格式安装的自定义算子包（`vendors/` 目录结构）**不会**自动注册到 `torch.ops.npu` 命名空间。需要额外构建一个 PyTorch C++ Extension（`.so`），通过 `TORCH_LIBRARY` 宏将算子的 aclnn 接口注册到 PyTorch，才能在 Python 中通过 `torch.ops.<namespace>.<op_name>(...)` 调用。

## 适用场景

- 算子已编译为 CANN OPP 包并安装（`vendors/<vendor_name>/` 结构）
- 算子有 `op_api/lib/libcust_opapi.so`（包含 aclnn 两段式接口符号）
- 算子**未**注册到 `torch.ops.npu`（即 `torch_npu` 内置绑定中不包含该算子）
- 需要通过 Python 调用算子进行精度测试

## 技术难点与解决方案

### 难点 1：CANN OPP 包不等于 PyTorch 可调用

**现象**：算子已通过 `cann-ops-nn-custom_linux-aarch64.run` 安装到 `vendors/` 目录，但 Python 中 `torch.ops.npu.<op_name>` 不存在。

**根因**：CANN OPP 包只注册算子到 CANN 运行时（tiling + kernel binary），不包含 PyTorch C++ Extension 绑定层。`torch.ops.npu` 中的算子来自 `torch_npu` 包的内置 C++ 封装。

**解决方案**：构建独立的 PyTorch C++ Extension `.so`，通过 `TORCH_LIBRARY` + `TORCH_LIBRARY_IMPL(PrivateUse1)` 注册算子。

### 难点 2：aclnn C API 的正确调用

**现象**：编译时 `aclTensor` 类型未定义、`ACL_BF16` 未定义、`aclCreateTensor` 参数不匹配。

**根因**：
- `aclTensor` 定义在 `<aclnn/acl_meta.h>` 而非 `<acl/acl.h>`
- `ACL_BF16` 定义在 `<acl/acl_base_rt.h>` 而非 `<acl/acl_base.h>`
- `aclCreateTensor` 的签名是 `(viewDims, viewDimsNum, dataType, stride, offset, format, storageDims, storageDimsNum, tensorData)`

**解决方案**：
```cpp
#include <acl/acl.h>          // ACL_FLOAT, ACL_FLOAT16, ACL_INT8 等
#include <aclnn/acl_meta.h>   // aclTensor, aclCreateTensor, aclDestroyTensor
// ACL_BF16 = 27 定义在 acl_base_rt.h（通过 acl.h 间接包含）
```

### 难点 3：运行时链接 libcust_opapi.so

**现象**：编译通过但运行时 `OSError: libcust_opapi.so: cannot open shared object file`。

**根因**：`.so` 依赖 `libcust_opapi.so`（包含 aclnn 符号），但运行时动态链接器找不到它。

**解决方案**（三选一，推荐方案 1）：

1. **`LD_LIBRARY_PATH`**（最可靠）：运行时设置环境变量
   ```bash
   export LD_LIBRARY_PATH=/path/to/vendors/<vendor>/op_api/lib:$LD_LIBRARY_PATH
   ```

2. **CMake RPATH**：编译时嵌入 rpath（asc-devkit 的 ASC 编译器可能不传递 rpath，不一定生效）

3. **拷贝到系统 lib 路径**：将 `libcust_opapi.so` 拷贝到 `/usr/local/lib` 或 CANN 的 `lib64/`

### 难点 4：环境变量 ASCEND_CUSTOM_OPP_PATH

**现象**：aclnn 调用返回错误码（非 0），算子执行失败。

**根因**：CANN 运行时需要通过 `ASCEND_CUSTOM_OPP_PATH` 找到算子的 tiling 和 kernel binary。

**解决方案**：
```bash
export ASCEND_CUSTOM_OPP_PATH=/path/to/vendors
# 指向 vendors 目录的父目录或 vendors 目录本身
```

## 完整流程

### Step 1：从算子源码提取接口信息

**必须读取的文件**：

| 文件 | 提取内容 |
|------|---------|
| `op_host/op_api/aclnn_<op_name>.h` | aclnn C 接口签名（函数名、参数类型、参数顺序） |
| `op_host/op_api/aclnn_<op_name>.cpp` | 参数校验逻辑（dtype 约束、shape 约束、属性默认值） |
| `op_host/op_api/<op_name>.h` | L0 接口签名（输出 shape 和 dtype 推导） |
| `op_host/op_api/<op_name>.cpp` | 输出 tensor 的 AllocTensor 逻辑（确认输出 dtype/shape） |
| `op_host/config/ascend950/<op_name>_binary.json` | 算子注册信息（opInterface 名、输入输出定义） |

**关键提取项**：

1. **aclnn 函数名**：如 `aclnnGroupNormSiluQuantGetWorkspaceSize` / `aclnnGroupNormSiluQuant`
2. **输入参数**：每个参数的 `const aclTensor*` / `int64_t` / `double` / `bool` 类型
3. **输出参数**：`aclTensor*` 指针（非 const），数量和含义
4. **属性参数**：`int64_t` / `double` / `bool` 类型的算子属性
5. **输出 dtype 推导**：从 L0 的 `AllocTensor` 确认输出 dtype（可能与输入不同，如量化输出 int8）
6. **输出 shape 推导**：从 L0 的 `AllocTensor` 确认输出 shape

### Step 2：创建 PyTorch 绑定文件

#### 2.1 目录结构

```
<op_name>/pytorch/
├── CMakeLists.txt              ← 编译配置
├── <op_name>.asc               ← PyTorch 绑定（aclnn 调用 + TORCH_LIBRARY 注册）
├── test_<op_name>.py           ← Python 验证脚本
└── build/                      ← 构建产物（自动生成）
    └── libcustom_ops.so
```

#### 2.2 `.asc` 文件模板

```cpp
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include <acl/acl.h>
#include <aclnn/acl_meta.h>

#include <vector>
#include <tuple>

extern "C" {
typedef int32_t aclnnStatus;
typedef struct aclOpExecutor aclOpExecutor;

// 从 op_host/op_api/aclnn_<op_name>.h 提取的接口声明
aclnnStatus aclnn<OpName>GetWorkspaceSize(
    const aclTensor* <param1>, const aclTensor* <param2>, ...,
    <int64_t/double/bool> <attr1>, ...,
    aclTensor* <out1>, aclTensor* <out2>, ...,
    uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnn<OpName>(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
}

namespace custom_ops {

static aclDataType dtype_to_acl(at::ScalarType dtype) {
    switch (dtype) {
        case at::kFloat: return ACL_FLOAT;
        case at::kHalf: return ACL_FLOAT16;
        case at::kBFloat16: return ACL_BF16;  // ACL_BF16 = 27
        case at::kChar: return ACL_INT8;
        case at::kByte: return ACL_UINT8;
        case at::kInt: return ACL_INT32;
        case at::kLong: return ACL_INT64;
        default: TORCH_CHECK(false, "Unsupported dtype");
    }
    return ACL_FLOAT;
}

static aclTensor* make_acl_tensor(const at::Tensor& t) {
    auto sizes = t.sizes().vec();
    auto strides = t.strides().vec();
    aclDataType acl_dtype = dtype_to_acl(t.scalar_type());
    // aclCreateTensor 签名：(viewDims, viewDimsNum, dataType, stride, offset, format, storageDims, storageDimsNum, tensorData)
    return aclCreateTensor(
        sizes.data(), sizes.size(), acl_dtype, strides.data(),
        0, ACL_FORMAT_ND, sizes.data(), sizes.size(),
        t.data_ptr());
}

static void destroy_acl_tensor(aclTensor* t) {
    if (t) aclDestroyTensor(t);
}

// Python 调用函数 — 根据算子接口适配
std::tuple<at::Tensor, ...> <op_name>(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& gamma_opt,
    ...其他输入,
    int64_t num_groups,
    double eps,
    bool activate_silu)
{
    // 1. 参数校验
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dimensions");
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "x must be on NPU");

    // 2. contiguous 化
    at::Tensor x_contiguous = x.contiguous();
    ...

    // 3. 分配输出 tensor（根据 L0 AllocTensor 逻辑确定 dtype/shape）
    at::Tensor out = at::empty(x.sizes(), x.options().dtype(at::kChar));  // 量化输出 int8
    at::Tensor mean_out = at::empty({N, num_groups}, x.options());
    ...

    // 4. 转换为 aclTensor
    aclTensor* acl_x = make_acl_tensor(x_contiguous);
    aclTensor* acl_out = make_acl_tensor(out);
    ...

    // 5. 两段式调用
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus ret = aclnn<OpName>GetWorkspaceSize(
        acl_x, ..., num_groups, eps, activate_silu,
        acl_out, ..., &workspace_size, &executor);

    TORCH_CHECK(ret == 0, "aclnn<OpName>GetWorkspaceSize failed, ret=", ret);

    auto stream = c10_npu::getCurrentNPUStream().stream(false);

    if (workspace_size > 0) {
        at::Tensor workspace = at::empty(
            {static_cast<int64_t>((workspace_size + 7) / 8)},
            x.options().dtype(at::kLong));
        ret = aclnn<OpName>(workspace.data_ptr(), workspace_size, executor, stream);
    } else {
        ret = aclnn<OpName>(nullptr, 0, executor, stream);
    }

    TORCH_CHECK(ret == 0, "aclnn<OpName> failed, ret=", ret);

    // 6. 清理 aclTensor
    destroy_acl_tensor(acl_x);
    destroy_acl_tensor(acl_out);
    ...

    return std::make_tuple(out, mean_out, ...);
}

} // namespace custom_ops

// 注册到 PyTorch
TORCH_LIBRARY(custom_ops, m) {
    m.def("<op_name>(Tensor x, Tensor? gamma, Tensor? beta, Tensor quant_scale, int num_groups, float eps=1e-5, bool activate_silu=True) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(custom_ops, PrivateUse1, m) {
    m.impl("<op_name>", TORCH_FN(custom_ops::<op_name>));
}
```

#### 2.3 CMakeLists.txt 模板

```cmake
cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(<op_name>_pytorch LANGUAGES ASC CXX)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
)
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_NPU_PATH
)
set(TORCH_NPU_INCLUDE_DIRS ${TORCH_NPU_PATH}/include)

# CANN 头文件路径（包含 aclnn/acl_meta.h 等）
set(CANN_INCLUDE_DIRS
    ${ASC_HOME}/aarch64-linux/include
    ${ASC_HOME}/aarch64-linux/include/aclnn
    ${ASC_HOME}/aarch64-linux/include/acl
)

# 自定义算子包路径（包含 libcust_opapi.so）
set(CUST_OPP_PATH "<vendors_path>/<vendor_name>")
set(CUST_OPP_LIB_DIR "${CUST_OPP_PATH}/op_api/lib")

add_library(custom_ops SHARED
    <op_name>.asc
)

target_include_directories(custom_ops PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIRS}
    ${CANN_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_host/op_api
)

target_link_libraries(custom_ops PRIVATE
    torch_npu
    Python3::Python
    ${TORCH_LIBRARIES}
    ${CUST_OPP_LIB_DIR}/libcust_opapi.so
)

target_link_directories(custom_ops PRIVATE
    ${TORCH_NPU_PATH}/lib
    ${ASC_HOME}/aarch64-linux/lib64
    ${CUST_OPP_LIB_DIR}
)

target_compile_options(custom_ops PRIVATE
    ${TORCH_CXX_FLAGS}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
```

#### 2.4 Python 验证脚本模板

```python
#!/usr/bin/env python3
import os
os.environ['ASCEND_CUSTOM_OPP_PATH'] = '<vendors_path>'

import torch
import torch_npu

torch.ops.load_library(os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "libcustom_ops.so"))

# 调用算子
out, mean_out, rstd_out = torch.ops.custom_ops.<op_name>(
    x, gamma, beta, quant_scale,
    num_groups=8, eps=1e-5, activate_silu=True
)
```

### Step 3：构建

```bash
# 环境配置
source <cann_path>/set_env.sh
conda activate <env_name>

# 设置运行时库搜索路径
export LD_LIBRARY_PATH=<vendors_path>/<vendor_name>/op_api/lib:$LD_LIBRARY_PATH

# 构建
cd <op_name>/pytorch
rm -rf build && mkdir -p build && cd build
cmake .. && make -j$(nproc)
```

### Step 4：验证构建产物

| 检查项 | 命令 | 预期结果 |
|--------|------|---------|
| `.so` 文件存在 | `ls build/libcustom_ops.so` | 文件存在 |
| aclnn 符号已链接 | `nm -D build/libcustom_ops.so \| grep aclnn` | 显示 `U aclnn<OpName>GetWorkspaceSize` |
| 依赖库可找到 | `ldd build/libcustom_ops.so \| grep cust_opapi` | 显示 `libcust_opapi.so => /path/to/...` |
| Python 可加载 | `python3 -c "import torch; torch.ops.load_library('build/libcustom_ops.so'); print('OK')"` | 输出 `OK` |
| 算子可调用 | 运行验证脚本 | 输出正确的 shape/dtype |

### Step 5：在精度测试中集成

精度测试脚本中使用 `torch.ops.custom_ops.<op_name>(...)` 替代 `torch.ops.npu.<op_name>(...)`：

```python
import os
os.environ['ASCEND_CUSTOM_OPP_PATH'] = '<vendors_path>'

import torch
import torch_npu

# 加载自定义算子绑定
torch.ops.load_library("<path_to>/libcustom_ops.so")

# 精度测试中调用
def npu_call(x, gamma, beta, quant_scale, num_groups, eps, activate_silu):
    out, mean_out, rstd_out = torch.ops.custom_ops.<op_name>(
        x, gamma, beta, quant_scale,
        num_groups=num_groups, eps=eps, activate_silu=activate_silu
    )
    return out  # 或返回全部输出

def cpu_reference(x, gamma, beta, quant_scale, num_groups, eps, activate_silu):
    # 手写 CPU 参考实现
    ...
```

## 常见编译/运行错误速查

| 错误 | 根因 | 修复 |
|------|------|------|
| `unknown type name 'aclTensor'` | 未包含 `<aclnn/acl_meta.h>` | 添加 `#include <aclnn/acl_meta.h>` |
| `use of undeclared identifier 'ACL_BFLOAT16'` | `ACL_BF16` 在旧头文件中不存在 | 使用 `ACL_BF16 = 27`（定义在 `acl_base_rt.h`，通过 `acl.h` 间接包含） |
| `no matching function for call to 'aclCreateTensor'` | 参数顺序错误 | 签名：`(viewDims, viewDimsNum, dataType, stride, offset, format, storageDims, storageDimsNum, tensorData)` |
| `no member named 'is_npu' in 'at::Tensor'` | `is_npu()` 不是 PyTorch 标准 API | 改用 `x.device().type() == c10::DeviceType::PrivateUse1` |
| `undefined symbol: aclnnXxxGetWorkspaceSize` | 未链接 `libcust_opapi.so` | CMakeLists.txt 中添加 `target_link_libraries(... libcust_opapi.so)` |
| `libcust_opapi.so: cannot open shared object file` | 运行时找不到库 | `export LD_LIBRARY_PATH=<op_api/lib>:$LD_LIBRARY_PATH` |
| `aclnnXxxGetWorkspaceSize failed, ret=XXX` | CANN 运行时找不到算子 tiling/kernel | `export ASCEND_CUSTOM_OPP_PATH=<vendors_path>` |
