---
name: qlib-assistant
description: A skill to help with Qlib quantitative investment platform operations
---

# Qlib Assistant Skill

一个帮助用户使用Qlib量化投资平台的Claude技能。

## 功能

这个技能提供了一系列命令来帮助用户高效使用Qlib平台：

- 初始化Qlib环境
- 管理证券数据获取
- 管理实验和记录器
- 访问特征数据

## 命令

### `/qlib-init`

初始化Qlib环境

**用法**：
```
/qlib-init --provider-uri ~/.qlib/qlib_data/cn_data --region cn
```

**参数**：
- `provider-uri`: 数据提供者的URI
- `region`: 区域设置

### `/qlib-get-data`

获取Qlib金融数据

**用法**：
```
/qlib-get-data --market csi300 --start-date 2020-01-01 --end-date 2021-01-01
```

**参数**：
- `market`: 市场标识符 (如 csi300, csi500)
- `start-date`: 开始日期 (YYYY-MM-DD格式)
- `end-date`: 结束日期 (YYYY-MM-DD格式)

### `/qlib-start-exp`

启动Qlib实验

**用法**：
```
/qlib-start-exp --name my_experiment
```

**参数**：
- `name`: 实验名称

## 依赖

此技能需要安装Qlib。如果系统中未检测到Qlib，技能将尝试自动安装。