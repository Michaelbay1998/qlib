"""
MyAlpha101 — WorldQuant 101 Alpha 因子的 Qlib 表达式引擎实现

设计理念：
- 完全模仿 qlib Alpha158 的架构：所有因子表达式由 qlib 表达式引擎在数据后端原生计算
- 使用 QlibDataLoader（不需要自定义 DataLoader），与 Alpha158 走完全相同的处理链路
- 兼容 qlib 所有 processor：ProcessInf、ZScoreNorm、Fillna、CSZScoreNorm 等
- 支持可配置 pred_days（预测周期）

关键映射（WorldQuant 操作 → qlib 表达式）：
    rank(x)              → Rank(x, 5)
    correlation(x,y,d)   → Corr(x, y, d)
    covariance(x,y,d)    → Cov(x, y, d)
    delta(x,d)           → (x - Ref(x, d))
    delay(x,d)           → Ref(x, d)
    ts_rank(x,d)         → Rank(x, d)
    ts_max/min(x,d)      → Max/Min(x, d)
    ts_argmax/min(x,d)   → IdxMax/IdxMin(x, d)
    sma(x,d)             → Mean(x, d)
    stddev(x,d)          → Std(x, d)
    decay_linear(x,d)    → WMA(x, d)
    sign/log/abs(x)      → Sign/Log/Abs(x)
    signed_power(x,a)    → Sign(x)*Power(Abs(x), a)
    scale(x)             → x/(Mean(Abs(x),20)+1e-12)
"""

from typing import Tuple, List, Optional
from qlib.data.dataset.loader import QlibDataLoader
from qlib.contrib.data.handler import check_transform_proc, _DEFAULT_LEARN_PROCESSORS
from qlib.data.dataset.handler import DataHandlerLP


# ── 基础原子表达式 ───────────────────────────────
CLOSE = "$close"
OPEN = "$open"
HIGH = "$high"
LOW = "$low"
VWAP = "$vwap"
VOLUME = "$volume"
RETURNS = "($close/Ref($close,1)-1)"

# 全市场 adv 序列
ADV5 = "Mean($volume, 5)"
ADV10 = "Mean($volume, 10)"
ADV15 = "Mean($volume, 15)"
ADV20 = "Mean($volume, 20)"
ADV30 = "Mean($volume, 30)"
ADV40 = "Mean($volume, 40)"
ADV50 = "Mean($volume, 50)"
ADV60 = "Mean($volume, 60)"
ADV120 = "Mean($volume, 120)"
ADV180 = "Mean($volume, 180)"


# ── 操作符工厂 ───────────────────────────────────
def Rank(x, w=5):
    return "Rank({},{})".format(x, w)


def TsRank(x, d):
    return "Rank({},{})".format(x, d)


def Delta(x, d):
    return "({}-Ref({},{}))".format(x, x, d)


def Delay(x, d):
    return "Ref({},{})".format(x, d)


def Sign(x):
    return "Sign({})".format(x)


def Abs(x):
    return "Abs({})".format(x)


def Log(x):
    return "Log({}+1e-12)".format(x)


def TsMax(x, d):
    return "Max({},{})".format(x, d)


def TsMin(x, d):
    return "Min({},{})".format(x, d)


def TsArgMax(x, d):
    return "IdxMax({},{})".format(x, d)


def TsArgMin(x, d):
    return "IdxMin({},{})".format(x, d)


def Sum(x, d):
    return "Sum({},{})".format(x, d)


def SMA(x, d):
    return "Mean({},{})".format(x, d)


def Std(x, d):
    return "Std({},{})".format(x, d)


def Corr(x, y, d):
    return "Corr({},{},{})".format(x, y, d)


def Cov(x, y, d):
    return "Cov({},{},{})".format(x, y, d)


def DecayLinear(x, d):
    return "WMA({},{})".format(x, d)


def SignedPower(x, a):
    return "(Sign({})*Power(Abs({}),{}))".format(x, x, a)


def Scale(x):
    return "({}/(Mean(Abs({}),20)+1e-12))".format(x, x)


def Sqrt(x):
    return "Power({},0.5)".format(x)


def IfElse(cond, a, b):
    return "If({},{},{})".format(cond, a, b)


def Add(*xs):
    return "(" + "+".join(xs) + ")"


def Sub(a, b):
    return "({}-{})".format(a, b)


def Mul(*xs):
    return "(" + "*".join(xs) + ")"


def Div(a, b):
    return "({}/(({})+1e-12))".format(a, b)


def Neg(x):
    return "(-1*{})".format(x)


def Lt(a, b):
    return "({}<{})".format(a, b)


def Gt(a, b):
    return "({}>{})".format(a, b)


def Power(x, p):
    return "Power({},{})".format(x, p)


def Greater(a, b):
    return "Greater({},{})".format(a, b)


def Less(a, b):
    return "Less({},{})".format(a, b)


# ============================================================
# Alpha101 表达式定义
# ============================================================

def get_alpha101_expressions() -> Tuple[List[str], List[str]]:
    """返回 WorldQuant 101 Alpha 的 qlib 表达式列表（已移植 82 个）。"""
    fields: List[str] = []
    names: List[str] = []

    R = RETURNS
    DC1 = Delta(CLOSE, 1)

    # ── Alpha#001 ──
    inner = IfElse(Lt(R, "0"), Std(R, 20), CLOSE)
    a001 = Sub(Rank(TsArgMax(SignedPower(inner, 2.0), 5), 5), "0.5")
    fields.append(a001); names.append("ALPHA001")

    # ── Alpha#002 ──
    a002 = Neg(Corr(Rank(Delta(Log(VOLUME), 2)), Rank(Div(Sub(CLOSE, OPEN), OPEN)), 6))
    fields.append(a002); names.append("ALPHA002")

    # ── Alpha#003 ──
    a003 = Neg(Corr(Rank(OPEN), Rank(VOLUME), 10))
    fields.append(a003); names.append("ALPHA003")

    # ── Alpha#004 ──
    a004 = Neg(TsRank(Rank(LOW), 9))
    fields.append(a004); names.append("ALPHA004")

    # ── Alpha#005 ──
    inner_a = Sub(OPEN, Div(Sum(VWAP, 10), "10"))
    inner_b = Abs(Rank(Sub(CLOSE, VWAP)))
    a005 = Mul(Rank(inner_a), Neg(inner_b))
    fields.append(a005); names.append("ALPHA005")

    # ── Alpha#006 ──
    a006 = Neg(Corr(OPEN, VOLUME, 10))
    fields.append(a006); names.append("ALPHA006")

    # ── Alpha#007 ──
    branch = Mul(Neg(TsRank(Abs(Delta(CLOSE, 7)), 60)), Sign(Delta(CLOSE, 7)))
    a007 = IfElse(Lt(ADV20, VOLUME), branch, "-1")
    fields.append(a007); names.append("ALPHA007")

    # ── Alpha#008 ──
    so5 = Sum(OPEN, 5)
    sr5 = Sum(R, 5)
    prod = Mul(so5, sr5)
    a008 = Neg(Rank(Sub(prod, Delay(prod, 10))))
    fields.append(a008); names.append("ALPHA008")

    # ── Alpha#009 ──
    inner9 = IfElse(Lt(TsMax(DC1, 5), "0"), DC1, Neg(DC1))
    a009 = IfElse(Lt("0", TsMin(DC1, 5)), DC1, inner9)
    fields.append(a009); names.append("ALPHA009")

    # ── Alpha#010 ──
    inner10 = IfElse(Lt(TsMax(DC1, 4), "0"), DC1, Neg(DC1))
    a010 = Rank(IfElse(Lt("0", TsMin(DC1, 4)), DC1, inner10))
    fields.append(a010); names.append("ALPHA010")

    # ── Alpha#011 ──
    vc = Sub(VWAP, CLOSE)
    a011 = Mul(Add(Rank(TsMax(vc, 3)), Rank(TsMin(vc, 3))), Rank(Delta(VOLUME, 3)))
    fields.append(a011); names.append("ALPHA011")

    # ── Alpha#012 ──
    a012 = Mul(Sign(Delta(VOLUME, 1)), Neg(DC1))
    fields.append(a012); names.append("ALPHA012")

    # ── Alpha#013 ──
    a013 = Neg(Rank(Cov(Rank(CLOSE), Rank(VOLUME), 5)))
    fields.append(a013); names.append("ALPHA013")

    # ── Alpha#014 ──
    a014 = Mul(Neg(Rank(Delta(R, 3))), Corr(OPEN, VOLUME, 10))
    fields.append(a014); names.append("ALPHA014")

    # ── Alpha#015 ──
    a015 = Neg(Sum(Rank(Corr(Rank(HIGH), Rank(VOLUME), 3)), 3))
    fields.append(a015); names.append("ALPHA015")

    # ── Alpha#016 ──
    a016 = Neg(Rank(Cov(Rank(HIGH), Rank(VOLUME), 5)))
    fields.append(a016); names.append("ALPHA016")

    # ── Alpha#017 ──
    a017 = Mul(
        Neg(Rank(TsRank(CLOSE, 10))),
        Rank(Delta(Delta(CLOSE, 1), 1)),
        Rank(TsRank(Div(VOLUME, ADV20), 5)),
    )
    fields.append(a017); names.append("ALPHA017")

    # ── Alpha#018 ──
    a018 = Neg(Rank(Add(
        Std(Abs(Sub(CLOSE, OPEN)), 5),
        Sub(CLOSE, OPEN),
        Corr(CLOSE, OPEN, 10),
    )))
    fields.append(a018); names.append("ALPHA018")

    # ── Alpha#019 ──
    sign_term = Sign(Add(Sub(CLOSE, Delay(CLOSE, 7)), Delta(CLOSE, 7)))
    rank_term = Rank(Add("1", Sum(R, 250)))
    a019 = Mul(Neg(sign_term), Add("1", rank_term))
    fields.append(a019); names.append("ALPHA019")

    # ── Alpha#020 ──
    a020 = Mul(
        Neg(Rank(Sub(OPEN, Delay(HIGH, 1)))),
        Rank(Sub(OPEN, Delay(CLOSE, 1))),
        Rank(Sub(OPEN, Delay(LOW, 1))),
    )
    fields.append(a020); names.append("ALPHA020")

    # ── Alpha#021 ──
    cond21 = Lt(Add(SMA(CLOSE, 8), Std(CLOSE, 8)), SMA(CLOSE, 2))
    a021 = IfElse(cond21, "-1", "1")
    fields.append(a021); names.append("ALPHA021")

    # ── Alpha#022 ──
    a022 = Mul(Neg(Delta(Corr(HIGH, VOLUME, 5), 5)), Rank(Std(CLOSE, 20)))
    fields.append(a022); names.append("ALPHA022")

    # ── Alpha#023 ──
    cond23 = Lt(Div(Sum(HIGH, 20), "20"), HIGH)
    a023 = IfElse(cond23, Neg(Delta(HIGH, 2)), "0")
    fields.append(a023); names.append("ALPHA023")

    # ── Alpha#024 ──
    cond24 = "({}/({}+1e-12))<=0.05".format(Delta(SMA(CLOSE, 100), 100), Delay(CLOSE, 100))
    a024 = IfElse(cond24, Neg(Sub(CLOSE, TsMin(CLOSE, 100))), Neg(Delta(CLOSE, 3)))
    fields.append(a024); names.append("ALPHA024")

    # ── Alpha#025 ──
    a025 = Rank(Mul(Neg(R), ADV20, VWAP, Sub(HIGH, CLOSE)))
    fields.append(a025); names.append("ALPHA025")

    # ── Alpha#026 ──
    a026 = Neg(TsMax(Corr(TsRank(VOLUME, 5), TsRank(HIGH, 5), 5), 3))
    fields.append(a026); names.append("ALPHA026")

    # ── Alpha#027 ──
    inner27 = Div(SMA(Corr(Rank(VOLUME), Rank(VWAP), 6), 2), "2")
    a027 = IfElse(Lt("0.5", Rank(inner27)), "-1", "1")
    fields.append(a027); names.append("ALPHA027")

    # ── Alpha#028 ──
    hl_mid = Div(Add(HIGH, LOW), "2")
    a028 = Scale(Sub(Add(Corr(ADV20, LOW, 5), hl_mid), CLOSE))
    fields.append(a028); names.append("ALPHA028")

    # ── Alpha#029 ──
    inner29a = Neg(Rank(Delta(Sub(CLOSE, "1"), 5)))
    inner29b = Rank(Rank(inner29a))
    a029 = Add(
        TsMin(Rank(Rank(Scale(Log(Sum(inner29b, 2))))), 5),
        TsRank(Delay(Neg(R), 6), 5),
    )
    fields.append(a029); names.append("ALPHA029")

    # ── Alpha#030 ──
    sign_sum = Add(Sign(DC1), Sign(Delay(DC1, 1)), Sign(Delay(DC1, 2)))
    a030 = Mul(Sub("1", Rank(sign_sum)), Div(Sum(VOLUME, 5), Sum(VOLUME, 20)))
    fields.append(a030); names.append("ALPHA030")

    # ── Alpha#031 ──
    p1_31 = Rank(Rank(Rank(DecayLinear(Neg(Rank(Rank(Delta(CLOSE, 10)))), 10))))
    p2_31 = Rank(Neg(Delta(CLOSE, 3)))
    p3_31 = Sign(Scale(Corr(ADV20, LOW, 12)))
    a031 = Add(p1_31, p2_31, p3_31)
    fields.append(a031); names.append("ALPHA031")

    # ── Alpha#032 ──
    t1_32 = Scale(Sub(Div(Sum(CLOSE, 7), "7"), CLOSE))
    t2_32 = Mul("20", Scale(Corr(VWAP, Delay(CLOSE, 5), 230)))
    a032 = Add(t1_32, t2_32)
    fields.append(a032); names.append("ALPHA032")

    # ── Alpha#033 ──
    a033 = Rank("(-1+{})".format(Div(OPEN, CLOSE)))
    fields.append(a033); names.append("ALPHA033")

    # ── Alpha#034 ──
    a034 = Rank("(2-{}-{})".format(
        Rank(Div(Std(R, 2), Std(R, 5))),
        Rank(Delta(CLOSE, 1)),
    ))
    fields.append(a034); names.append("ALPHA034")

    # ── Alpha#035 ──
    a035 = Mul(
        TsRank(VOLUME, 32),
        Sub("1", TsRank("({}+{}-{})".format(CLOSE, HIGH, LOW), 16)),
        Sub("1", TsRank(R, 32)),
    )
    fields.append(a035); names.append("ALPHA035")

    # ── Alpha#036 ──
    t1 = Mul("2.21", Rank(Corr(Sub(CLOSE, OPEN), Delay(VOLUME, 1), 15)))
    t2 = Mul("0.7", Rank(Sub(OPEN, CLOSE)))
    t3 = Mul("0.73", Rank(TsRank(Delay(Neg(R), 6), 5)))
    t4 = Rank(Abs(Corr(VWAP, ADV20, 6)))
    t5_inner = Mul(Sub(Div(SMA(CLOSE, 200), "200"), OPEN), Sub(CLOSE, OPEN))
    t5 = Mul("0.6", Rank(t5_inner))
    a036 = Add(t1, t2, t3, t4, t5)
    fields.append(a036); names.append("ALPHA036")

    # ── Alpha#037 ──
    a037 = Add(Rank(Corr(Delay(Sub(OPEN, CLOSE), 1), CLOSE, 200)), Rank(Sub(OPEN, CLOSE)))
    fields.append(a037); names.append("ALPHA037")

    # ── Alpha#038 ──
    a038 = Mul(Neg(Rank(TsRank(OPEN, 10))), Rank(Div(CLOSE, OPEN)))
    fields.append(a038); names.append("ALPHA038")

    # ── Alpha#039 ──
    inner39 = Mul(Delta(CLOSE, 7), Sub("1", Rank(DecayLinear(Div(VOLUME, ADV20), 9))))
    a039 = Mul(Neg(Rank(inner39)), Add("1", Rank(Sum(R, 250))))
    fields.append(a039); names.append("ALPHA039")

    # ── Alpha#040 ──
    a040 = Mul(Neg(Rank(Std(HIGH, 10))), Corr(HIGH, VOLUME, 10))
    fields.append(a040); names.append("ALPHA040")

    # ── Alpha#041 ──
    a041 = Sub(Sqrt(Mul(HIGH, LOW)), VWAP)
    fields.append(a041); names.append("ALPHA041")

    # ── Alpha#042 ──
    a042 = Div(Rank(Sub(VWAP, CLOSE)), Rank(Add(VWAP, CLOSE)))
    fields.append(a042); names.append("ALPHA042")

    # ── Alpha#043 ──
    a043 = Mul(TsRank(Div(VOLUME, ADV20), 20), TsRank(Neg(Delta(CLOSE, 7)), 8))
    fields.append(a043); names.append("ALPHA043")

    # ── Alpha#044 ──
    a044 = Neg(Corr(HIGH, Rank(VOLUME), 5))
    fields.append(a044); names.append("ALPHA044")

    # ── Alpha#045 ──
    a045 = Neg(Mul(
        Rank(SMA(Delay(CLOSE, 5), 20)),
        Corr(CLOSE, VOLUME, 2),
        Rank(Corr(Sum(CLOSE, 5), Sum(CLOSE, 20), 2)),
    ))
    fields.append(a045); names.append("ALPHA045")

    # ── Alpha#046 ──
    inner46 = Sub(
        Div(Sub(Delay(CLOSE, 20), Delay(CLOSE, 10)), "10"),
        Div(Sub(Delay(CLOSE, 10), CLOSE), "10"),
    )
    a046_inner = IfElse(Lt(inner46, "0"), "1", Neg(Delta(CLOSE, 1)))
    a046 = IfElse(Lt("0.25", inner46), "-1", a046_inner)
    fields.append(a046); names.append("ALPHA046")

    # ── Alpha#047 ──
    p1_47 = Mul(Rank(Div("1", CLOSE)), VOLUME)
    p1_47 = Div(p1_47, ADV20)
    p2_47 = Div(Mul(HIGH, Rank(Sub(HIGH, CLOSE))), Div(Sum(HIGH, 5), "5"))
    a047 = Sub(Mul(p1_47, p2_47), Rank(Sub(VWAP, Delay(VWAP, 5))))
    fields.append(a047); names.append("ALPHA047")

    # ── Alpha#049 ──
    a049 = IfElse(Lt(inner46, "-0.1"), "1", Neg(Delta(CLOSE, 1)))
    fields.append(a049); names.append("ALPHA049")

    # ── Alpha#050 ──
    a050 = Neg(TsMax(Rank(Corr(Rank(VOLUME), Rank(VWAP), 5)), 5))
    fields.append(a050); names.append("ALPHA050")

    # ── Alpha#051 ──
    a051 = IfElse(Lt(inner46, "-0.05"), "1", Neg(Delta(CLOSE, 1)))
    fields.append(a051); names.append("ALPHA051")

    # ── Alpha#052 ──
    a052 = Mul(
        Neg(Delta(TsMin(LOW, 5), 5)),
        Rank(Div(Sub(Sum(R, 240), Sum(R, 20)), "220")),
        TsRank(VOLUME, 5),
    )
    fields.append(a052); names.append("ALPHA052")

    # ── Alpha#053 ──
    inner53 = Div(
        Sub(Sub(CLOSE, LOW), Sub(HIGH, CLOSE)),
        "{}+1e-4".format(Sub(CLOSE, LOW)),
    )
    a053 = Neg(Delta(inner53, 9))
    fields.append(a053); names.append("ALPHA053")

    # ── Alpha#054 ──
    num54 = Mul(Sub(LOW, CLOSE), Power(OPEN, 5))
    den54 = Mul("({}-1e-4)".format(Sub(LOW, HIGH)), Power(CLOSE, 5))
    a054 = Neg(Div(num54, den54))
    fields.append(a054); names.append("ALPHA054")

    # ── Alpha#055 ──
    pos55 = Div(
        Sub(CLOSE, TsMin(LOW, 12)),
        Sub(TsMax(HIGH, 12), TsMin(LOW, 12)),
    )
    a055 = Neg(Corr(Rank(pos55), Rank(VOLUME), 6))
    fields.append(a055); names.append("ALPHA055")

    # ── Alpha#057 ──
    a057 = Neg(Div(Sub(CLOSE, VWAP), DecayLinear(Rank(TsArgMax(CLOSE, 30)), 2)))
    fields.append(a057); names.append("ALPHA057")

    # ── Alpha#060 ──
    inner60 = Mul(
        Div(
            Sub(Sub(CLOSE, LOW), Sub(HIGH, CLOSE)),
            Sub(HIGH, LOW),
        ),
        VOLUME,
    )
    a060 = Neg(Sub(Mul("2", Scale(Rank(inner60))), Scale(Rank(TsArgMax(CLOSE, 10)))))
    fields.append(a060); names.append("ALPHA060")

    # ── Alpha#061 ──
    cond61 = Lt(Rank(Sub(VWAP, TsMin(VWAP, 16))), Rank(Corr(VWAP, ADV180, 18)))
    a061 = IfElse(cond61, "1", "-1")
    fields.append(a061); names.append("ALPHA061")

    # ── Alpha#062 ──
    sub_hl = Div(Add(HIGH, LOW), "2")
    inner62 = Lt(Add(Rank(OPEN), Rank(OPEN)), Add(Rank(sub_hl), Rank(HIGH)))
    cond62 = Lt(Rank(Corr(VWAP, SMA(ADV20, 22), 10)), Rank(inner62))
    a062 = IfElse(cond62, "-1", "1")
    fields.append(a062); names.append("ALPHA062")

    # ── Alpha#064 ──
    mix_low = "({}*0.178404+{}*0.821596)".format(OPEN, LOW)
    mix_hl = "({}*0.178404+{}*0.821596)".format(sub_hl, VWAP)
    cond64 = Lt(Rank(Corr(SMA(mix_low, 13), SMA(ADV120, 13), 17)), Rank(Delta(mix_hl, 4)))
    a064 = IfElse(cond64, "-1", "1")
    fields.append(a064); names.append("ALPHA064")

    # ── Alpha#065 ──
    mix65 = "({}*0.00817+{}*0.99183)".format(OPEN, VWAP)
    cond65 = Lt(Rank(Corr(mix65, SMA(ADV60, 9), 6)), Rank(Sub(OPEN, TsMin(OPEN, 14))))
    a065 = IfElse(cond65, "-1", "1")
    fields.append(a065); names.append("ALPHA065")

    # ── Alpha#066 ──
    inner66 = Div(Sub(LOW, VWAP), Sub(OPEN, sub_hl))
    a066 = Neg(Add(
        Rank(DecayLinear(Delta(VWAP, 4), 7)),
        TsRank(DecayLinear(inner66, 11), 7),
    ))
    fields.append(a066); names.append("ALPHA066")

    # ── Alpha#068 ──
    mix68 = "({}*0.518371+{}*0.481629)".format(CLOSE, LOW)
    cond68 = Lt(TsRank(Corr(Rank(HIGH), Rank(ADV15), 9), 14), Rank(Delta(mix68, 1)))
    a068 = IfElse(cond68, "-1", "1")
    fields.append(a068); names.append("ALPHA068")

    # ── Alpha#071 ──
    p1_71 = TsRank(DecayLinear(Corr(TsRank(CLOSE, 3), TsRank(ADV180, 12), 18), 4), 16)
    p2_71 = TsRank(DecayLinear(Power(Rank("(({}+{})-(2*{}))".format(LOW, OPEN, VWAP)), 2), 16), 4)
    a071 = Greater(p1_71, p2_71)
    fields.append(a071); names.append("ALPHA071")

    # ── Alpha#072 ──
    num72 = Rank(DecayLinear(Corr(sub_hl, ADV40, 9), 10))
    den72 = Rank(DecayLinear(Corr(TsRank(VWAP, 4), TsRank(VOLUME, 19), 7), 3))
    a072 = Div(num72, den72)
    fields.append(a072); names.append("ALPHA072")

    # ── Alpha#073 ──
    mix73 = "({}*0.147155+{}*0.852845)".format(OPEN, LOW)
    p1_73 = Rank(DecayLinear(Delta(VWAP, 5), 3))
    inner_73 = Neg(Div(Delta(mix73, 2), mix73))
    p2_73 = TsRank(DecayLinear(inner_73, 3), 17)
    a073 = Neg(Greater(p1_73, p2_73))
    fields.append(a073); names.append("ALPHA073")

    # ── Alpha#074 ──
    mix74 = "({}*0.0262+{}*0.9738)".format(HIGH, VWAP)
    cond74 = Lt(Rank(Corr(CLOSE, SMA(ADV30, 37), 15)), Rank(Corr(Rank(mix74), Rank(VOLUME), 11)))
    a074 = IfElse(cond74, "-1", "1")
    fields.append(a074); names.append("ALPHA074")

    # ── Alpha#075 ──
    cond75 = Lt(Rank(Corr(VWAP, VOLUME, 4)), Rank(Corr(Rank(LOW), Rank(ADV50), 12)))
    a075 = IfElse(cond75, "1", "0")
    fields.append(a075); names.append("ALPHA075")

    # ── Alpha#077 ──
    p1_77 = Rank(DecayLinear("({}+{}-{}-{})".format(sub_hl, HIGH, VWAP, HIGH), 20))
    p2_77 = Rank(DecayLinear(Corr(sub_hl, ADV40, 3), 6))
    a077 = Less(p1_77, p2_77)
    fields.append(a077); names.append("ALPHA077")

    # ── Alpha#078 ──
    mix78 = "({}*0.352233+{}*0.647767)".format(LOW, VWAP)
    a078 = Power(
        Rank(Corr(Sum(mix78, 20), Sum(ADV40, 20), 7)),
        Rank(Corr(Rank(VWAP), Rank(VOLUME), 6)),
    )
    fields.append(a078); names.append("ALPHA078")

    # ── Alpha#081 ──
    inner81 = Power(Rank(Corr(VWAP, Sum(ADV10, 50), 8)), 4)
    cond81 = Lt(Rank(Log(Sum(Rank(inner81), 15))), Rank(Corr(Rank(VWAP), Rank(VOLUME), 5)))
    a081 = IfElse(cond81, "-1", "1")
    fields.append(a081); names.append("ALPHA081")

    # ── Alpha#083 ──
    hl_ratio = Div(Sub(HIGH, LOW), SMA(CLOSE, 5))
    a083 = Div(
        Mul(Rank(Delay(hl_ratio, 2)), Rank(Rank(VOLUME))),
        Div(hl_ratio, Sub(VWAP, CLOSE)),
    )
    fields.append(a083); names.append("ALPHA083")

    # ── Alpha#084 ──
    base84 = TsRank(Sub(VWAP, TsMax(VWAP, 15)), 21)
    a084 = "(Sign({})*Power(Abs({}),{}))".format(base84, base84, Delta(CLOSE, 5))
    fields.append(a084); names.append("ALPHA084")

    # ── Alpha#085 ──
    mix85 = "({}*0.876703+{}*0.123297)".format(HIGH, CLOSE)
    a085 = Power(
        Rank(Corr(mix85, ADV30, 10)),
        Rank(Corr(TsRank(sub_hl, 4), TsRank(VOLUME, 10), 7)),
    )
    fields.append(a085); names.append("ALPHA085")

    # ── Alpha#086 ──
    cond86 = Lt(TsRank(Corr(CLOSE, SMA(ADV20, 15), 6), 20), Rank("({}+{}-{}-{})".format(OPEN, CLOSE, VWAP, OPEN)))
    a086 = IfElse(cond86, "-1", "1")
    fields.append(a086); names.append("ALPHA086")

    # ── Alpha#088 ──
    diff88 = "(({}+{})-({}+{}))".format(Rank(OPEN), Rank(LOW), Rank(HIGH), Rank(CLOSE))
    p1_88 = Rank(DecayLinear(diff88, 8))
    p2_88 = TsRank(DecayLinear(Corr(TsRank(CLOSE, 8), TsRank(ADV60, 21), 8), 7), 3)
    a088 = Less(p1_88, p2_88)
    fields.append(a088); names.append("ALPHA088")

    # ── Alpha#092 ──
    cond92 = "(({}+{})<({}+{}))".format(sub_hl, CLOSE, LOW, OPEN)
    p1_92 = TsRank(DecayLinear(IfElse(cond92, "1", "0"), 15), 19)
    p2_92 = TsRank(DecayLinear(Corr(Rank(LOW), Rank(ADV30), 8), 7), 7)
    a092 = Less(p1_92, p2_92)
    fields.append(a092); names.append("ALPHA092")

    # ── Alpha#094 ──
    base94 = Rank(Sub(VWAP, TsMin(VWAP, 12)))
    exp94 = TsRank(Corr(TsRank(VWAP, 20), TsRank(ADV60, 4), 18), 3)
    a094 = Neg(Power(base94, exp94))
    fields.append(a094); names.append("ALPHA094")

    # ── Alpha#095 ──
    cond95 = Lt(
        Rank(Sub(OPEN, TsMin(OPEN, 12))),
        TsRank(Power(Rank(Corr(Sum(sub_hl, 19), Sum(ADV40, 19), 13)), 5), 12),
    )
    a095 = IfElse(cond95, "1", "0")
    fields.append(a095); names.append("ALPHA095")

    # ── Alpha#096 ──
    p1_96 = TsRank(DecayLinear(Corr(Rank(VWAP), Rank(VOLUME), 4), 4), 8)
    inner96 = TsArgMax(Corr(TsRank(CLOSE, 7), TsRank(ADV60, 4), 4), 13)
    p2_96 = TsRank(DecayLinear(inner96, 14), 13)
    a096 = Neg(Greater(p1_96, p2_96))
    fields.append(a096); names.append("ALPHA096")

    # ── Alpha#098 ──
    p1_98 = Rank(DecayLinear(Corr(VWAP, Sum(ADV5, 26), 5), 7))
    p2_98 = Rank(DecayLinear(
        TsRank(TsArgMin(Corr(Rank(OPEN), Rank(ADV15), 21), 9), 7), 8
    ))
    a098 = Sub(p1_98, p2_98)
    fields.append(a098); names.append("ALPHA098")

    # ── Alpha#099 ──
    cond99 = Lt(Rank(Corr(Sum(sub_hl, 20), Sum(ADV60, 20), 9)), Rank(Corr(LOW, VOLUME, 6)))
    a099 = IfElse(cond99, "-1", "1")
    fields.append(a099); names.append("ALPHA099")

    # ── Alpha#101 ──
    a101 = "(({}-{})/(({}-{})+0.001))".format(CLOSE, OPEN, HIGH, LOW)
    fields.append(a101); names.append("ALPHA101")

    return fields, names


# ============================================================
# Alpha101DL — DataLoader
# ============================================================

class Alpha101DL(QlibDataLoader):
    """WorldQuant 101 Alpha 因子的 qlib DataLoader（表达式引擎实现）"""

    def __init__(self, config=None, **kwargs):
        _config = {"feature": self.get_feature_config()}
        if config is not None:
            _config.update(config)
        super().__init__(config=_config, **kwargs)

    @staticmethod
    def get_feature_config() -> Tuple[List[str], List[str]]:
        return get_alpha101_expressions()


# ============================================================
# MyAlpha101 — DataHandlerLP
# ============================================================

class MyAlpha101(DataHandlerLP):
    """
    WorldQuant 101 Alpha 因子的 qlib DataHandler。

    架构与 qlib.contrib.data.handler.Alpha158 完全一致：
    - 使用 QlibDataLoader（不是自定义 DataLoader）
    - 因子表达式由 qlib 表达式引擎在数据后端原生计算（向量化、并行）
    - 走标准 infer_processors / learn_processors 管道
    - 支持 pred_days 配置预测周期
    """

    def __init__(
        self,
        instruments="csi500",
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        freq: str = "day",
        infer_processors: Optional[List] = None,
        learn_processors: Optional[List] = None,
        fit_start_time: Optional[str] = None,
        fit_end_time: Optional[str] = None,
        process_type: str = DataHandlerLP.PTYPE_A,
        filter_pipe=None,
        inst_processors=None,
        pred_days: int = 1,
        **kwargs,
    ):
        if infer_processors is None:
            # 默认推断处理：清理 inf/NaN，所有模型都需要
            infer_processors = [
                {"class": "ProcessInf", "kwargs": {}},
                {"class": "Fillna", "kwargs": {}},
            ]
        if learn_processors is None:
            learn_processors = _DEFAULT_LEARN_PROCESSORS

        infer_processors = check_transform_proc(infer_processors, fit_start_time, fit_end_time)
        learn_processors = check_transform_proc(learn_processors, fit_start_time, fit_end_time)

        self.pred_days = pred_days

        data_loader = {
            "class": "QlibDataLoader",
            "kwargs": {
                "config": {
                    "feature": self.get_feature_config(),
                    "label": kwargs.pop("label", self.get_label_config()),
                },
                "filter_pipe": filter_pipe,
                "freq": freq,
                "inst_processors": inst_processors,
            },
        }

        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            data_loader=data_loader,
            infer_processors=infer_processors,
            learn_processors=learn_processors,
            process_type=process_type,
            **kwargs,
        )

    def get_feature_config(self) -> Tuple[List[str], List[str]]:
        return Alpha101DL.get_feature_config()

    def get_label_config(self) -> Tuple[List[str], List[str]]:
        n = self.pred_days
        return ["Ref($close, -{})/Ref($close, -1) - 1".format(n + 1)], ["LABEL0"]
