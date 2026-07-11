import qlib
from pathlib import Path
from qlib.data import D
import matplotlib.pyplot as plt

from pprint import pprint
import pandas as pd


MARKET = "csi300"
BENCHMARK = "SH000300"
EXP_NAME = "tutorial_exp"

qlib.init()
print(qlib.__version__)
# 获取项目根目录
project_root = Path(__file__).parent
provider_uri = project_root / "qlib\qlib_data\cn_data"
print(f"provider_uri:{provider_uri}")
print(D.calendar(start_time='2025-01-01', end_time='2026-12-26', freq='day')[-2:])

df = D.features(
    ["SZ300059"],
    ["$open", "$high", "$low", "$close", "$factor"],
    start_time="2025-01-01",
    end_time="2025-12-31",
)

import plotly.graph_objects as go
import plotly.io as pio

#pio.renderers.default = "notebook"
'''fig = go.Figure(
    data=[
        go.Candlestick(
            x=df.index.get_level_values("datetime"),
            open=df["$open"],
            high=df["$high"],
            low=df["$low"],
            close=df["$close"],
        )
    ]
)
fig.show()

'''
'''
fig = go.Figure(
    data=[
        go.Candlestick(
            x=df.index.get_level_values("datetime"),
            open=df["$open"] / df["$factor"],
            high=df["$high"] / df["$factor"],
            low=df["$low"] / df["$factor"],
            close=df["$close"] / df["$factor"],
        )
    ]
)
fig.show()
'''

# dynamic universe
'''universe = D.list_instruments(D.instruments("csi300"), start_time="2010-01-01", end_time="2025-12-31")
pprint(universe)
print(len(universe))
'''

'''df = D.features(D.instruments("csi300"), ["$close"], start_time="2010-01-01", end_time="2025-12-31")
df.groupby("datetime").size().plot()
'''

instruments = ["sh600036"]
'''data = D.features(
    instruments,
    ["P($$roewa_q)"],
    start_time="2024-01-01",
    end_time="2025-07-19",
    freq="day",
)
print(data.tail(15))

data = D.features(
    ["sh600036"],
    ["(EMA($close, 12) - EMA($close, 26))/$close - EMA((EMA($close, 12) - EMA($close, 26))/$close, 9)/$close"],
)
print(data)
'''

from qlib.data.dataset.loader import QlibDataLoader
qdl = QlibDataLoader(config=(["$close / Ref($close, 10)"], ["RET10"]))
#qdl.load(instruments=["sh600036"], start_time="20250101", end_time="20251231")

df = qdl.load(instruments=["sh600036"], start_time="20250101", end_time="20251231")
df.isna().sum()
df.plot(kind="hist")
plt.show()

from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.processor import ZScoreNorm, Fillna
# NOTE: normally, the training & validation time range will be  `fit_start_time` ， `fit_end_time`
# however，all the components are decomposed, so the training & validation time range is unknown when preprocessing.
dh = DataHandlerLP(
    instruments=["sh600036"],
    start_time="20230101",
    end_time="20251231",
    infer_processors=[
        ZScoreNorm(fit_start_time="20230101", fit_end_time="20251231"),
        Fillna(),
    ],
    data_loader=qdl,
)

df = dh.fetch()
df.isna().sum()
df.plot(kind="hist")
plt.show()

from qlib.data.dataset import DatasetH, TSDatasetH
ds = DatasetH(dh, segments={"train": ("20180101", "20191231"), "valid": ("20190101", "20191231")})
ds.prepare("train")
ds.prepare("valid")

ds = TSDatasetH(
    step_len=10,
    handler=dh,
    segments={"train": ("20180101", "20181231"), "valid": ("20190101", "20191231")},
)
train_sampler = ds.prepare("train")
#train_sampler
#train_sampler[0]  # Retrieving the first example
#train_sampler["2018-01-08", "sh600519"]  # get the time series by <'timestamp', 'instrument_id'> index

handler_kwargs = {
    "start_time": "2008-01-01",
    "end_time": "2020-08-01",
    "fit_start_time": "2008-01-01",
    "fit_end_time": "2014-12-31",
    "instruments": MARKET,
}
handler_conf = {
    "class": "Alpha158",
    "module_path": "qlib.contrib.data.handler",
    "kwargs": handler_kwargs,
}
pprint(handler_conf)

handler_kwargs = {
    "start_time" : "2008-01-01" ,
    "end_time" : "2020-08-01" ,
    "fit_start_time" : "2008-01-01" ,
    "fit_end_time" : "2014-12-31" ,
    "instruments": MARKET,
}
handler_conf = {
    "class": "Alpha158",
    "module_path": "qlib.contrib.data.handler",
    "kwargs": handler_kwargs,
}
print(handler_conf)

from qlib.utils import init_instance_by_config
from qlib.contrib.data.handler import Alpha158

hd = init_instance_by_config(handler_conf)

hd = Alpha158(**handler_kwargs)

df = hd.fetch()
print(df)
print(hd.data_loader)
print(hd.data_loader.fields)

