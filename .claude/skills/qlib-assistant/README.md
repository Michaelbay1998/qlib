# Qlib Assistant Skill

这是一个帮助用户使用Qlib量化投资平台的Claude技能。

## 功能

这个技能提供了一系列命令来帮助用户高效使用Qlib平台：

- `qlib-init`: 初始化Qlib环境
- `qlib-get-data`: 从Qlib获取金融数据
- `qlib-start-exp`: 启动Qlib实验

## 使用方法

在Claude会话中，您可以使用以下命令：

```
/qlib-init --provider-uri ~/.qlib/qlib_data/cn_data --region cn
/qlib-get-data --market csi300 --start-date 2020-01-01 --end-date 2021-01-01
/qlib-start-exp --name my_experiment
```

## 依赖

此技能需要安装Qlib。如果系统中未检测到Qlib，技能将尝试自动安装。