#!/usr/bin/env python
"""
使用skill-seekers将Qlib文档转换为Claude技能
"""
import os
import json
from pathlib import Path

def convert_qlib_docs_to_skill():
    """
    使用skill-seekers库将Qlib文档转换为Claude技能
    """
    try:
        from skill_seekers.core import SkillSeeker

        # 定义输入和输出路径
        input_file = "tools/qlib_full_skill.md"
        output_dir = ".claude/skills/qlib_assistant"

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)

        print(f"正在使用skill-seekers转换 {input_file}...")

        # 初始化SkillSeeker
        seeker = SkillSeeker(
            source=input_file,
            skill_name="qlib-assistant",
            description="A skill to help with Qlib quantitative investment platform operations"
        )

        # 生成技能
        skill_result = seeker.generate_skill()

        # 保存结果
        with open(os.path.join(output_dir, "skill.json"), 'w', encoding='utf-8') as f:
            json.dump(skill_result, f, indent=2, ensure_ascii=False)

        print(f"技能已成功生成并保存到 {output_dir}/skill.json")

        # 同时保存技能的Python实现
        skill_code = '''
import subprocess
import sys

def install_qlib_if_missing():
    """检查并安装Qlib（如果尚未安装）"""
    try:
        import qlib
        return True
    except ImportError:
        print("Qlib未安装，正在尝试安装...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "pyqlib"])
            import qlib
            print("Qlib已成功安装！")
            return True
        except Exception as e:
            print(f"安装Qlib失败: {e}")
            return False

def run_qlib_command(command, **kwargs):
    """执行Qlib相关命令"""
    if not install_qlib_if_missing():
        print("无法使用Qlib功能，因为安装失败或导入错误。")
        return

    try:
        import qlib
        from qlib.workflow import R
        from qlib.data import D

        if command == "init":
            provider_uri = kwargs.get("provider_uri", "~/.qlib/qlib_data/cn_data")
            region = kwargs.get("region", "cn")
            qlib.init(provider_uri=provider_uri, region=region)
            print(f"✓ Qlib已初始化: provider_uri={provider_uri}, region={region}")

        elif command == "get_instruments":
            market = kwargs.get("market", "csi300")
            instruments = D.instruments(market)
            print(f"✓ 获取到 {len(instruments)} 只证券")
            return instruments

        elif command == "get_features":
            instruments = kwargs.get("instruments")
            fields = kwargs.get("fields", ["$close"])
            start_time = kwargs.get("start_time", "2020-01-01")
            end_time = kwargs.get("end_time", "2021-01-01")
            if instruments:
                features = D.features(instruments, fields, start_time=start_time, end_time=end_time)
                print(f"✓ 获取到特征数据，形状: {features.shape}")
                return features

        elif command == "start_experiment":
            experiment_name = kwargs.get("experiment_name", "default_exp")
            with R.start(experiment_name=experiment_name):
                print(f"✓ 开始实验: {experiment_name}")

        elif command == "log_params":
            params = kwargs.get("params", {})
            R.log_params(**params)
            print(f"✓ 记录参数: {params}")

        elif command == "log_metrics":
            metrics = kwargs.get("metrics", {})
            R.log_metrics(**metrics)
            print(f"✓ 记录指标: {metrics}")

    except Exception as e:
        print(f"执行Qlib命令时发生错误: {e}")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Qlib Assistant Skill")
    parser.add_argument("operation", help="操作类型")
    parser.add_argument("--provider-uri", help="数据提供者URI")
    parser.add_argument("--region", help="区域")
    parser.add_argument("--market", help="市场")
    parser.add_argument("--experiment-name", help="实验名称")
    parser.add_argument("--start-time", help="开始时间")
    parser.add_argument("--end-time", help="结束时间")

    args = parser.parse_args()

    kwargs = {}
    if args.provider_uri: kwargs["provider_uri"] = args.provider_uri
    if args.region: kwargs["region"] = args.region
    if args.market: kwargs["market"] = args.market
    if args.experiment_name: kwargs["experiment_name"] = args.experiment_name
    if args.start_time: kwargs["start_time"] = args.start_time
    if args.end_time: kwargs["end_time"] = args.end_time

    run_qlib_command(args.operation, **kwargs)

if __name__ == "__main__":
    main()
        '''

        with open(os.path.join(output_dir, "skill.py"), 'w', encoding='utf-8') as f:
            f.write(skill_code)

        # 创建README
        readme_content = """# Qlib Assistant Skill

这是一个帮助用户使用Qlib量化投资平台的Claude技能。

## 功能

这个技能提供了一系列命令来帮助用户高效使用Qlib平台：

- 初始化Qlib环境
- 管理证券数据获取
- 管理实验和记录器
- 访问特征数据

## 使用方法

在Claude会话中使用时，这个技能将帮助您：
- 生成正确的Qlib代码
- 解释Qlib的概念和组件
- 协助调试Qlib相关的问题
- 提供最佳实践建议
"""

        with open(os.path.join(output_dir, "README.md"), 'w', encoding='utf-8') as f:
            f.write(readme_content)

        print("技能包已完全生成！")

    except ImportError:
        print("未找到skill-seekers库，请先安装: pip install skill-seekers")
    except Exception as e:
        print(f"转换过程中发生错误: {e}")

if __name__ == "__main__":
    convert_qlib_docs_to_skill()