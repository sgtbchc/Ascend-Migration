本文档需要结合 `asc-devkit` 使用，请将本文档与 `asc-devkit` 放置在同级目录下。目录结构如下：

```text
当前目录
├── skill.md
└── asc-devkit/
    └── docs/
```

# 220x -> 351x 迁移语义文档索引

这里聚焦 `220x -> 351x` 的迁移语义、兼容边界和相关开发流程文档，便于先解决版本迁移问题，再按需深入开发实现。

## 1. 迁移总览 / 兼容性说明

适合先看整体兼容策略、架构变化和 API 迁移要求。

- [兼容性说明](./asc-devkit/docs/guide/兼容性迁移指南/兼容性说明.md)
- [220x到351x架构变更](./asc-devkit/docs/guide/兼容性迁移指南/351x架构迁移指导/220x到351x架构变更.md)
- [基础API迁移指导](./asc-devkit/docs/guide/兼容性迁移指南/351x架构迁移指导/220x迁移351x指导/基础API迁移指导.md)
- [高阶API迁移指导](./asc-devkit/docs/guide/兼容性迁移指南/351x架构迁移指导/220x迁移351x指导/高阶API迁移指导.md)
- [算子编译迁移指导](./asc-devkit/docs/guide/兼容性迁移指南/351x架构迁移指导/220x迁移351x指导/算子编译迁移指导.md)

## 2. 220x 侧硬件与约束背景

适合补充 220x 架构本身的硬件背景，帮助理解迁移差异来源。

- [NPU架构版本220x](./asc-devkit/docs/guide/编程指南/硬件实现/架构规格/NPU架构版本220x.md)
- [NPU架构版本220x](./asc-devkit/docs/guide/编程指南/硬件实现/硬件约束/NPU架构版本220x.md)
- [避免bank冲突（NPU架构版本220x）](./asc-devkit/docs/guide/算子实践参考/SIMD算子性能优化/内存访问/避免Unified%20Buffer的bank冲突/避免bank冲突（NPU架构版本220x）.md)

## 3. API 选型 / 语义边界

适合确认“应该选哪类 API”以及不同 API 的语义边界。

- [如何选择 API](./asc-devkit/docs/asc_how_to_choose_api.md)
- [基础 API 贡献说明](./asc-devkit/docs/asc_basic_api_contributing.md)
- [高阶 API 贡献说明](./asc-devkit/docs/asc_adv_api_contributing.md)
- [C API 贡献说明](./asc-devkit/docs/asc_c_api_contributing.md)
- [C++类库API - 基础API概述](./asc-devkit/docs/guide/编程指南/C++类库API/基础API/概述.md)
- [C++类库API - 高阶API概述](./asc-devkit/docs/guide/编程指南/C++类库API/高阶API/概述.md)
- [C++类库API - 编程接口概述](./asc-devkit/docs/guide/编程指南/C++类库API/编程接口概述.md)

