
import tushare as ts
import pandas as pd
from datetime import datetime, timedelta
import time
import re
import numpy as np
import os


def convert_symbol_regex(symbol):
    """使用正则表达式转换股票代码格式"""
    if pd.isna(symbol) or not isinstance(symbol, str):
        return symbol

    # 匹配模式：数字代码 + 点号 + 市场代码
    pattern = r'^(\d{6})\.([A-Z]{2})$'
    match = re.match(pattern, symbol)

    if match:
        code, market = match.groups()
        return f"{market}{code}"
    else:
        return symbol



def get_daily_data_with_adj_vwap(ts_code, start_date=None, end_date=None,
                                 adj='qfq', retry_count=3, delay=0.5):
    """
    获取日行情数据，包含复权因子和VWAP

    Parameters
    ----------
    ts_code : str
        股票代码，格式：'000001.SZ' 或 '600000.SH'
    start_date : str, optional
        开始日期，格式：'20230101' 或 '2023-01-01'
    end_date : str, optional
        结束日期，格式：'20231231' 或 '2023-12-31'
    adj : str, default 'qfq'
        复权类型：None不复权，'qfq'前复权，'hfq'后复权
    retry_count : int, default 3
        请求失败时的重试次数
    delay : float, default 0.5
        重试间隔时间（秒）

    Returns
    -------
    pandas.DataFrame
        包含以下字段的DataFrame：
        ts_code, trade_date, open, high, low, close, pre_close,
        change, pct_chg, vol, amount, vwap, adj_factor
    """

    # 初始化Tushare
    try:
        pro = ts.pro_api()
    except Exception as e:
        print("请先设置Tushare token: ts.set_token('your_token')")
        return None

    # 处理日期参数
    if end_date is None:
        end_date = datetime.now().strftime('%Y%m%d')
    if start_date is None:
        # 默认取过去3年数据，确保有足够数据计算复权因子
        start_date = (datetime.now() - timedelta(days=3 * 365)).strftime('%Y%m%d')

    # 统一日期格式
    start_date = start_date.replace('-', '')
    end_date = end_date.replace('-', '')

    # 验证股票代码格式
    if '.' not in ts_code and len(ts_code) == 6:
        if ts_code.startswith(('6', '5')):
            ts_code = f"{ts_code}.SH"
        else:
            ts_code = f"{ts_code}.SZ"
        print(f"自动补全股票代码为: {ts_code}")

    # 带重试机制的请求
    for attempt in range(retry_count):
        try:
            # 1. 获取行情数据，同时获取复权因子
            df = ts.pro_bar(
                ts_code=ts_code,
                start_date=start_date,
                end_date=end_date,
                asset='E',
                adj=adj,  # 使用用户指定的复权类型
                adjfactor=True,  # 关键参数：返回复权因子
                factors=['tor', 'vr']  # 可选：同时获取换手率和量比
            )

            # 检查是否返回有效数据
            if df is not None and not df.empty:
                # 按交易日期排序
                df['ts_code'] = df['ts_code'].apply(convert_symbol_regex)
                df['trade_date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d').dt.strftime('%Y-%m-%d')
                df = df.sort_values('trade_date')
                df = df.reset_index(drop=True)

                # 2. 计算VWAP（成交量加权平均价）
                # VWAP = 成交金额 / 成交量
                # 注意：amount单位是千元，vol单位是手，需要统一单位
                # 1手 = 100股，1千元 = 1000元
                df['vwap'] = (df['amount'] * 1000) / (df['vol'] * 100 + 1e-12)  # 加小值避免除零
                df['vwap'] = df['vwap'].round(3)  # 保留3位小数
                df['adjclose'] = df['close'] * df['adj_factor']
                df['adjclose'] = df['adjclose'].round(2)

                # 3. 如果请求的是复权数据，VWAP也需要相应复权
                if adj in ['qfq', 'hfq'] and 'adj_factor' in df.columns:
                    # 对于前复权，需要调整VWAP以保持与价格的一致性
                    # 这里采用与价格相同的复权逻辑
                    latest_adj = df['adj_factor'].iloc[-1] if adj == 'qfq' else 1
                    if adj == 'qfq':
                        df['vwap'] = df['vwap'] * df['adj_factor'] / latest_adj
                    else:  # hfq
                        df['vwap'] = df['vwap'] * df['adj_factor']

                #df['ts_code'] = df['ts_code'].apply(convert_symbol_regex)

                print(f"成功获取 {ts_code} 的数据: {len(df)} 条记录")
                print(f"字段列表: {df.columns.tolist()}")
                return df
            else:
                print(f"第{attempt + 1}次尝试：未获取到数据")

        except Exception as e:
            print(f"第{attempt + 1}次尝试失败: {str(e)}")

        if attempt < retry_count - 1:
            time.sleep(delay)

    print(f"所有重试均失败，未能获取 {ts_code} 的数据")
    return None


def get_daily_data_with_separate_adj(ts_code, start_date=None, end_date=None,
                                     adj='qfq', retry_count=3, delay=0.5):
    """
    备选方案：分别获取行情数据和复权因子，然后合并

    此方法可以更灵活地处理复权因子，但需要更高积分权限
    """

    pro = ts.pro_api()

    # 获取行情数据（不复权）
    df_price = ts.pro_bar(
        ts_code=ts_code,
        start_date=start_date,
        end_date=end_date,
        asset='E',
        adj=None,  # 先获取不复权数据
        retry_count=retry_count
    )

    if df_price is None or df_price.empty:
        print("未能获取行情数据")
        return None

    # 获取复权因子（需要2000+积分）
    try:
        df_adj = pro.adj_factor(
            ts_code=ts_code,
            start_date=start_date,
            end_date=end_date
        )
    except Exception as e:
        print(f"获取复权因子失败: {str(e)}")
        print("请确认是否有足够积分访问adj_factor接口")
        df_adj = None

    if df_adj is not None and not df_adj.empty:
        # 合并数据
        df = pd.merge(df_price, df_adj[['trade_date', 'adj_factor']],
                      on='trade_date', how='left')

        # 前向填充复权因子（非交易日可能缺失）
        df['adj_factor'] = df['adj_factor'].fillna(method='ffill')

        # 计算VWAP
        df['vwap'] = (df['amount'] * 1000) / (df['vol'] * 100 + 1e-12)
        df['vwap'] = df['vwap'].round(3)
        df['adjclose'] = df['close'] * df['adj_factor']
        # 根据adj参数对价格和VWAP进行复权
        if adj == 'qfq':
            latest_adj = df['adj_factor'].iloc[-1]
            for col in ['open', 'high', 'low', 'close', 'vwap']:
                df[col] = df[col] * df['adj_factor'] / latest_adj
        elif adj == 'hfq':
            for col in ['open', 'high', 'low', 'close', 'vwap']:
                df[col] = df[col] * df['adj_factor']

        # 重新计算change和pct_chg
        df['pre_close'] = df['close'].shift(1)
        df['change'] = df['close'] - df['pre_close']
        df['pct_chg'] = (df['change'] / df['pre_close'] * 100).round(3)
    else:
        # 如果没有复权因子，只计算VWAP
        df = df_price.copy()
        df['vwap'] = (df['amount'] * 1000) / (df['vol'] * 100 + 1e-12)
        df['vwap'] = df['vwap'].round(3)
        df['adj_factor'] = 1.0

    df = df.sort_values('trade_date').reset_index(drop=True)

    return df


def save_for_qlib(df, output_path=None):
    """
    将获取的数据保存为Qlib可以导入的CSV格式

    Parameters
    ----------
    df : pandas.DataFrame
        包含行情数据的DataFrame
    output_path : str, optional
        输出文件路径，如果为None则返回DataFrame
    """
    # Qlib需要的字段格式
    qlib_df = df[['ts_code', 'trade_date', 'open', 'high', 'low', 'close','adj_factor',
                  'vol', 'amount', 'vwap', 'pct_chg', 'adjclose']].copy()


    # 重命名列以匹配Qlib格式
    qlib_df.columns = ['symbol', 'date', 'open', 'high', 'low', 'close','factor',
                       'volume', 'amount', 'vwap', 'change', 'adjclose']
    #qlib_df['adjclose'] = 0
    qlib_df = qlib_df[['symbol', 'date', 'close', 'high', 'low', 'open', 'adjclose', 'factor',
                       'volume', 'amount', 'vwap', 'change']]
    qlib_df['amount'] = pd.to_numeric(qlib_df['amount'], errors='coerce')
    # 确保日期格式为YYYYMMDD
    qlib_df['date'] = qlib_df['date'].astype(str)
    qlib_df['change'] = qlib_df['change'] / 100
    qlib_df['change'] = qlib_df['change'].round(6)
    qlib_df['vwap'] = qlib_df['vwap'].round(4)
    qlib_df['amount'] = qlib_df['amount'].round(2)

    # 按股票代码和日期排序
    qlib_df = qlib_df.sort_values(['symbol', 'date'])

    if output_path:
        qlib_df.to_csv(output_path, index=False, encoding='utf_8')
        print(f"数据已保存到: {output_path}")
    else:
        return qlib_df




def quick_fix(csv_dir):
    """快速修复CSV文件"""

    for file in os.listdir(csv_dir):
        if not file.endswith('.csv'):
            continue

        file_path = os.path.join(csv_dir, file)
        print(file_path)
        # 读取CSV，指定编码
        df = pd.read_csv(file_path, encoding='utf-8')

        # 确保所有字段名是小写
        df.columns = [col.lower() for col in df.columns]

        # 确保amount是数值类型
        if 'amount' in df.columns:
            df['amount'] = pd.to_numeric(df['amount'], errors='coerce')

        # 保存回CSV，使用utf-8编码
        df.to_csv(file_path, index=False, encoding='utf-8')
        print(f"已修复: {file}")

def main():
    # 首先设置token
    # ts.set_token('your_token_here')
    ts.set_token('1a628c7ae42838a6d749db6e691aa372c38e104bec0b0676249458c4')
    # 方法1：直接通过pro_bar获取（推荐，如果积分足够）
    stk_code = '300059.SZ'
    df = get_daily_data_with_adj_vwap(
        ts_code=stk_code,
        #start_date='2000-01-01',
        #end_date='2026-03-06',
        start_date='2026-03-06',
        end_date='2026-06-20',
        adj='qfq'  # 前复权
    )
    stk_code_qlib = convert_symbol_regex(stk_code)
    if df is not None:
        print("\n数据预览（包含VWAP和复权因子）:")
        print(df[['trade_date', 'open', 'close', 'vwap', 'adj_factor']].head(10))

        # 保存为Qlib格式
        save_for_qlib(df, f'csv_stock\\{stk_code_qlib}.csv')

        # 验证VWAP计算的合理性
        df['vwap_check'] = df['amount'] * 1000 / (df['vol'] * 100)
        print(f"\nVWAP计算验证（差异应接近0）:")
        print((df['vwap'] - df['vwap_check']).describe())

# 使用示例
if __name__ == "__main__":
    main()
    #quick_fix("csv_stock\\")



'''def get_daily_data(ts_code, start_date=None, end_date=None,
                   asset='E', adj=None, freq='D', retry_count=3, delay=0.5):
    """
    调用Tushare pro_bar接口获取日行情数据

    Parameters
    ----------
    ts_code : str
        股票代码，格式：'000001.SZ' 或 '600000.SH'
    start_date : str, optional
        开始日期，格式：'20230101' 或 '2023-01-01'
        如果为None，则默认取当前日期往前推1年
    end_date : str, optional
        结束日期，格式：'20231231' 或 '2023-12-31'
        如果为None，则默认取当前日期
    asset : str, default 'E'
        资产类型：E股票 I指数 C数字货币 FT期货
    adj : str, optional
        复权类型：None不复权，'qfq'前复权，'hfq'后复权
    freq : str, default 'D'
        数据频率：D日线 W周线 M月线
    retry_count : int, default 3
        请求失败时的重试次数
    delay : float, default 0.5
        重试间隔时间（秒）

    Returns
    -------
    pandas.DataFrame
        包含以下字段的DataFrame：
        ts_code, trade_date, open, high, low, close, pre_close,
        change, pct_chg, vol, amount
    """
    ts.set_token('1a628c7ae42838a6d749db6e691aa372c38e104bec0b0676249458c4')
    # 初始化Tushare（需要先设置token）
    try:
        pro = ts.pro_api()
    except Exception as e:
        print("请先设置Tushare token: ts.set_token('your_token')")
        return None

    # 处理日期参数
    if end_date is None:
        end_date = datetime.now().strftime('%Y%m%d')
    if start_date is None:
        start_date = (datetime.now() - timedelta(days=365)).strftime('%Y%m%d')

    # 统一日期格式为YYYYMMDD
    start_date = start_date.replace('-', '')
    end_date = end_date.replace('-', '')

    # 验证日期格式
    try:
        datetime.strptime(start_date, '%Y%m%d')
        datetime.strptime(end_date, '%Y%m%d')
    except ValueError:
        print("日期格式错误，请使用YYYYMMDD或YYYY-MM-DD格式")
        return None

    # 验证股票代码格式
    if '.' not in ts_code and len(ts_code) == 6:
        # 自动补全后缀
        if ts_code.startswith('6'):
            ts_code = f"{ts_code}.SH"
        else:
            ts_code = f"{ts_code}.SZ"
        print(f"自动补全股票代码为: {ts_code}")

    # 带重试机制的请求
    for attempt in range(retry_count):
        try:
            # 调用pro_bar接口
            df = ts.pro_bar(
                ts_code=ts_code,
                start_date=start_date,
                end_date=end_date,
                asset=asset,
                adj=adj,
                freq=freq
            )

            # 检查是否返回有效数据
            if df is not None and not df.empty:
                # 按交易日期排序
                df = df.sort_values('trade_date')
                df = df.reset_index(drop=True)

                print(f"成功获取 {ts_code} 的数据: {len(df)} 条记录")
                return df
            else:
                print(f"第{attempt + 1}次尝试：未获取到数据")

        except Exception as e:
            print(f"第{attempt + 1}次尝试失败: {str(e)}")

        # 最后一次尝试失败后不再等待
        if attempt < retry_count - 1:
            time.sleep(delay)

    print(f"所有重试均失败，未能获取 {ts_code} 的数据")
    return None


def get_multi_stocks_daily(ts_code_list, start_date=None, end_date=None, **kwargs):
    """
    批量获取多只股票的日行情数据

    Parameters
    ----------
    ts_code_list : list
        股票代码列表
    start_date, end_date : str, optional
        起始和结束日期
    **kwargs :
        其他传递给get_daily_data的参数

    Returns
    -------
    dict
        以股票代码为键，DataFrame为值的字典
    """
    result = {}

    for ts_code in ts_code_list:
        print(f"\n正在获取 {ts_code} 的数据...")
        df = get_daily_data(ts_code, start_date, end_date, **kwargs)
        if df is not None:
            result[ts_code] = df
        # 添加适当延迟避免请求过于频繁
        time.sleep(0.5)

    return result


def combine_multi_stocks(result_dict):
    """
    将多只股票的数据合并成一个DataFrame，添加symbol列区分股票

    Parameters
    ----------
    result_dict : dict
        get_multi_stocks_daily返回的字典

    Returns
    -------
    pandas.DataFrame
        合并后的DataFrame，包含symbol列
    """
    dfs = []
    for ts_code, df in result_dict.items():
        df = df.copy()
        df['symbol'] = ts_code
        dfs.append(df)

    if dfs:
        combined_df = pd.concat(dfs, ignore_index=True)
        # 按股票代码和交易日期排序
        combined_df = combined_df.sort_values(['symbol', 'trade_date'])
        return combined_df
    else:
        return pd.DataFrame()




# 使用示例
if __name__ == "__main__":
    # 首先设置token（需要先在tushare.pro注册获取）
    # ts.set_token('your_token_here')

    # 示例1：获取单只股票数据
    df = get_daily_data(
        ts_code='000001.SZ',
        start_date='2026-02-01',
        end_date='2026-05-20',
        adj='qfq'  # 使用前复权
    )

    if df is not None:
        print("\n数据预览:")
        print(df.head())
        print(df.tail())
        print("\n数据统计:")
        print(df[['close', 'vol', 'amount']].describe())

    # 示例2：批量获取多只股票
    stocks = ['000001.SZ', '600000.SH', '000002.SZ']
    result = get_multi_stocks_daily(
        stocks,
        start_date='2023-01-01',
        end_date='2023-12-31'
    )

    # 合并多只股票数据
    combined = combine_multi_stocks(result)
    if not combined.empty:
        print(f"\n合并后的数据共 {len(combined)} 条记录")
        print("\n各股票数据量:")
        print(combined['symbol'].value_counts())
    '''