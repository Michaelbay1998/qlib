#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SQLite 数据库表复制工具 — 单文件 Web 应用
============================================
功能：
  - Web 界面输入源/目的数据库路径、表名
  - 支持下拉选择源库中的表
  - 覆盖模式 / 增量模式
  - 大表分段拷贝（rowid 分页，O(1) 每批），SSE 实时推送进度
  - 显示拷贝结果（记录数、耗时）

启动方式：
  python copytable.py
  然后浏览器打开 http://127.0.0.1:5000

依赖：flask（纯 Python，无系统级依赖）
"""

import sqlite3
import os
import time
import json
from flask import Flask, request, jsonify, Response, render_template_string

# ── 常量 ───────────────────────────────────────────
DEFAULT_SOURCE_DB = r"C:\sqlite\test.db"
DEFAULT_DEST_DB   = r"C:\sqlite\qlib.db"
DEFAULT_CHUNK     = 50000          # 每批行数（大表推荐值）
MIN_CHUNK         = 1000
MAX_CHUNK         = 200000

app = Flask(__name__)


# ── 输入验证（安全边界） ──────────────────────────
def validate_table_name(name: str) -> str:
    """
    验证并清洗表名。SQLite 支持 Unicode（含中文），我们始终用双引号包裹，
    因此安全边界只需阻止双引号本身（防止标识符逃逸）。
    """
    name = name.strip()
    if not name:
        raise ValueError("表名不能为空")
    if '"' in name:
        raise ValueError(f"表名不能包含双引号: '{name}'")
    if len(name) > 128:
        raise ValueError("表名过长（最大 128 字符）")
    if name[0].isdecimal():
        raise ValueError(f"表名不能以数字开头: '{name}'")
    return name


def validate_db_path(path: str) -> str:
    """验证并规范化数据库路径。"""
    path = path.strip()
    if not path:
        raise ValueError("数据库路径不能为空")
    normalized = os.path.normpath(path)
    if normalized in ('.', '..', '/'):
        raise ValueError(f"无效的数据库路径: {path}")
    return normalized


# ── HTML 模板（内嵌） ──────────────────────────────
# 模板变量 DEFAULT_SOURCE_DB / DEFAULT_DEST_DB / DEFAULT_CHUNK
# 均为硬编码常量，不由用户输入控制，不存在 SSTI 风险。
INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SQLite 表复制工具</title>
<style>
  :root { --bg: #f5f6fa; --card: #fff; --accent: #4a6cf7; --text: #2d3436;
          --border: #e0e3eb; --ok: #00b894; --warn: #fdcb6e; --err: #e17055;
          --radius: 8px; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
         background: var(--bg); color: var(--text); min-height: 100vh;
         display: flex; justify-content: center; padding: 24px; }
  .container { max-width: 680px; width: 100%; }
  h1 { font-size: 1.5rem; font-weight: 600; margin-bottom: 20px;
       display: flex; align-items: center; gap: 10px; }
  h1 .icon { font-size: 1.6rem; }
  .card { background: var(--card); border-radius: var(--radius);
          box-shadow: 0 1px 4px rgba(0,0,0,.06); padding: 20px 24px; margin-bottom: 16px; }
  .card-title { font-weight: 600; font-size: .9rem; color: #636e72;
                margin-bottom: 12px; text-transform: uppercase; letter-spacing: .5px; }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .field { flex: 1; min-width: 200px; margin-bottom: 12px; }
  .field label { display: block; font-size: .8rem; font-weight: 500;
                 color: #636e72; margin-bottom: 4px; }
  .field input, .field select {
    width: 100%; padding: 9px 12px; border: 1px solid var(--border);
    border-radius: 6px; font-size: .9rem; font-family: "Cascadia Code", "Fira Code", monospace;
    background: #fafbfc; transition: border-color .2s; }
  .field input:focus, .field select:focus {
    outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(74,108,247,.12); }
  .btn { padding: 9px 20px; border: none; border-radius: 6px; font-size: .85rem;
         font-weight: 500; cursor: pointer; transition: all .2s; display: inline-flex;
         align-items: center; gap: 6px; }
  .btn-primary { background: var(--accent); color: #fff; }
  .btn-primary:hover { background: #3b5de7; }
  .btn-primary:disabled { background: #b2c2f7; cursor: not-allowed; }
  .btn-secondary { background: #e9ecef; color: #495057; }
  .btn-secondary:hover { background: #dee2e6; }
  .btn-sm { padding: 5px 12px; font-size: .78rem; }
  .radio-group { display: flex; gap: 16px; margin-bottom: 12px; }
  .radio-group label { display: flex; align-items: center; gap: 6px;
                       font-size: .88rem; cursor: pointer; }
  .radio-group input[type="radio"] { accent-color: var(--accent); }
  .progress-section { display: none; }
  .progress-section.active { display: block; }
  .progress-bar-wrap { background: #e9ecef; border-radius: 20px; height: 12px;
                       overflow: hidden; margin: 8px 0 6px; }
  .progress-bar-fill { background: linear-gradient(90deg, var(--accent), #6c5ce7);
                       height: 100%; width: 0%; border-radius: 20px;
                       transition: width .15s ease; }
  .progress-text { font-size: .82rem; color: #636e72; }
  .result { padding: 10px 14px; border-radius: 6px; font-size: .85rem; margin-top: 8px; }
  .result.ok { background: #d4fceb; color: #006c4b; }
  .result.err { background: #ffe2db; color: #a4341e; }
  .hint { font-size: .75rem; color: #999; margin-top: 2px; }
  hr { border: none; border-top: 1px solid var(--border); margin: 14px 0; }
</style>
</head>
<body>
<div class="container">
  <h1><span class="icon">🗄️</span> SQLite 表复制工具</h1>

  <div class="card">
    <div class="card-title">📂 数据库路径</div>
    <div class="row">
      <div class="field">
        <label>源数据库（从哪拷）</label>
        <input id="srcDb" type="text" value="{{ default_src }}" placeholder="源数据库路径">
      </div>
    </div>
    <div class="row">
      <div class="field">
        <label>目的数据库（拷到哪）</label>
        <input id="dstDb" type="text" value="{{ default_dst }}" placeholder="目的数据库路径">
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">📋 表配置</div>
    <div class="row">
      <div class="field" style="flex:2">
        <label>源表名</label>
        <div class="row" style="flex-wrap:nowrap; gap:6px;">
          <input id="srcTable" type="text" placeholder="输入表名 或 下拉选择" style="flex:1">
          <button class="btn btn-secondary btn-sm" id="btnLoadTables" title="从源库加载表列表">🔄 加载</button>
        </div>
        <div class="hint">可手动输入，或点击"加载"从源库获取表列表</div>
      </div>
      <div class="field" style="flex:1; min-width: 140px;">
        <label>目的表名 <span class="hint">（默认同源）</span></label>
        <input id="dstTable" type="text" placeholder="留空 = 同源表名">
      </div>
    </div>
    <hr>
    <div class="row">
      <div class="field" style="flex:0 0 auto;">
        <label>源表行数</label>
        <span id="lbSrcCount" style="font-size:.85rem;color:#888;">—</span>
      </div>
      <div class="field" style="flex:0 0 auto;">
        <label>目的表行数</label>
        <span id="lbDstCount" style="font-size:.85rem;color:#888;">—</span>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">⚙️ 拷贝模式</div>
    <div class="radio-group">
      <label><input type="radio" name="mode" value="overwrite" checked> 覆盖 — 先清空/重建目的表，全量导入</label>
      <label><input type="radio" name="mode" value="incremental"> 增量 — 仅插入目的表中不存在的记录</label>
    </div>
    <div class="field">
      <label>每批行数（分段大小）</label>
      <input id="chunkSize" type="number" value="{{ chunk_size }}" min="1000" max="200000" step="1000">
      <div class="hint">大表建议 20000~100000，避免内存溢出同时保持速度</div>
    </div>
  </div>

  <button id="btnCopy" class="btn btn-primary" style="width:100%; justify-content:center; padding:12px;">
    ▶ 开始拷贝
  </button>

  <div class="card progress-section" id="progressCard">
    <div class="card-title">📊 拷贝进度</div>
    <div class="progress-bar-wrap"><div class="progress-bar-fill" id="progressBar"></div></div>
    <div class="progress-text" id="progressText">准备中...</div>
    <div id="resultBox"></div>
  </div>
</div>

<script>
const $ = (s) => document.querySelector(s);

$('#btnLoadTables').addEventListener('click', async () => {
  const srcDb = $('#srcDb').value.trim();
  if (!srcDb) { alert('请先填写源数据库路径'); return; }
  const btn = $('#btnLoadTables');
  btn.textContent = '⏳ 加载中...'; btn.disabled = true;
  try {
    const resp = await fetch('/api/tables?db_path=' + encodeURIComponent(srcDb));
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '请求失败');
    if (data.tables.length === 0) { alert('该数据库中未找到用户表'); return; }
    showTablePicker(data.tables);
  } catch (e) { alert('加载表列表失败: ' + e.message); }
  finally { btn.textContent = '🔄 加载'; btn.disabled = false; }
});

function showTablePicker(tables) {
  let dl = $('#tableDataList');
  if (!dl) { dl = document.createElement('datalist'); dl.id = 'tableDataList'; document.body.appendChild(dl); }
  dl.innerHTML = tables.map(t => `<option value="${t}">`).join('');
  $('#srcTable').setAttribute('list', 'tableDataList');
  if (tables.length === 1) $('#srcTable').value = tables[0];
  fetchRowCounts();
}

let rowCountTimer = null;
['#srcTable', '#dstTable', '#srcDb', '#dstDb'].forEach(sel => {
  $(sel).addEventListener('input', () => {
    clearTimeout(rowCountTimer);
    rowCountTimer = setTimeout(fetchRowCounts, 600);
  });
});

async function fetchRowCounts() {
  const srcDb = $('#srcDb').value.trim();
  const dstDb = $('#dstDb').value.trim();
  const srcTable = $('#srcTable').value.trim();
  const dstTable = $('#dstTable').value.trim() || srcTable;
  if (srcDb && srcTable) {
    try {
      const r = await fetch(`/api/table_info?db_path=${encodeURIComponent(srcDb)}&table=${encodeURIComponent(srcTable)}`);
      const d = await r.json();
      $('#lbSrcCount').textContent = r.ok ? `${d.row_count.toLocaleString()} 行 · ${d.column_count} 列` : '—';
    } catch { $('#lbSrcCount').textContent = '—'; }
  }
  if (dstDb && dstTable) {
    try {
      const r = await fetch(`/api/table_info?db_path=${encodeURIComponent(dstDb)}&table=${encodeURIComponent(dstTable)}`);
      const d = await r.json();
      $('#lbDstCount').textContent = r.ok ? `${d.row_count.toLocaleString()} 行` : '（不存在）';
    } catch { $('#lbDstCount').textContent = '—'; }
  }
}

$('#btnCopy').addEventListener('click', () => {
  const srcDb = $('#srcDb').value.trim();
  const dstDb = $('#dstDb').value.trim();
  const srcTable = $('#srcTable').value.trim();
  let dstTable = $('#dstTable').value.trim();
  const mode = document.querySelector('input[name="mode"]:checked').value;
  const chunkSize = parseInt($('#chunkSize').value) || {{ chunk_size }};

  if (!srcDb || !dstDb || !srcTable) { alert('请填写源数据库、目的数据库和源表名'); return; }
  if (!dstTable) dstTable = srcTable;

  if (mode === 'overwrite') {
    if (!confirm(`⚠️ 覆盖模式：将删除目的库中的表 "${dstTable}"（如存在），然后重新创建并全量导入。\n\n确定继续？`)) return;
  }

  const progressCard = $('#progressCard');
  progressCard.classList.add('active');
  $('#progressBar').style.width = '0%';
  $('#progressText').textContent = '连接数据库...';
  $('#resultBox').innerHTML = '';
  $('#btnCopy').disabled = true;

  const params = new URLSearchParams({
    src_db: srcDb, dst_db: dstDb,
    src_table: srcTable, dst_table: dstTable,
    mode: mode, chunk_size: chunkSize
  });

  const evtSource = new EventSource('/api/copy?' + params.toString());

  evtSource.addEventListener('progress', (e) => {
    const d = JSON.parse(e.data);
    $('#progressBar').style.width = d.pct + '%';
    if (d.scanned !== undefined && d.inserted !== undefined) {
      // 区分已扫描行数和已实际插入行数
      if (d.scanned === d.inserted) {
        // 覆盖模式：每行都插入
        $('#progressText').textContent =
          `已拷贝: ${d.inserted.toLocaleString()} / ~${d.total.toLocaleString()} 条 (${d.pct}%)`;
      } else {
        // 增量模式：扫描行数 != 插入行数
        $('#progressText').textContent =
          `已扫描 ${d.scanned.toLocaleString()} / ~${d.total.toLocaleString()} 行，` +
          `已插入 ${d.inserted.toLocaleString()} 条 (${d.pct}%)`;
      }
    } else if (d.total) {
      $('#progressText').textContent =
        `已拷贝: ${d.copied.toLocaleString()} / ~${d.total.toLocaleString()} 条 (${d.pct}%)`;
    } else {
      $('#progressText').textContent = `已拷贝: ${d.copied.toLocaleString()} 条`;
    }
  });

  evtSource.addEventListener('phase', (e) => {
    const d = JSON.parse(e.data);
    $('#progressText').textContent = d.msg;
  });

  evtSource.addEventListener('result', (e) => {
    const d = JSON.parse(e.data);
    if (d.success) {
      let msg = `✅ 拷贝完成！共 ${d.total_copied.toLocaleString()} 条记录，耗时 ${d.elapsed}s`;
      if (d.skipped !== undefined && d.skipped > 0) msg += `，跳过 ${d.skipped.toLocaleString()} 条（已存在）`;
      $('#resultBox').innerHTML = `<div class="result ok">${msg}</div>`;
      fetchRowCounts();
    } else {
      $('#resultBox').innerHTML = `<div class="result err">❌ 拷贝失败: ${d.error}</div>`;
    }
    $('#btnCopy').disabled = false;
    evtSource.close();
  });

  evtSource.addEventListener('error', (e) => {
    if (e.target.readyState === EventSource.CLOSED) return;
    $('#resultBox').innerHTML = '<div class="result err">❌ 连接中断，请检查数据库文件路径是否正确</div>';
    $('#btnCopy').disabled = false;
    evtSource.close();
  });
});
</script>
</body>
</html>"""


# ═══════════════════════════════════════════════════════════════
#  数据库工具函数
# ═══════════════════════════════════════════════════════════════

def open_readonly(db_path: str) -> sqlite3.Connection:
    """以只读模式打开 SQLite 数据库。"""
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def open_readwrite(db_path: str) -> sqlite3.Connection:
    """
    以读写模式打开 SQLite 数据库，自动创建父目录，
    并设置大表拷贝所需的性能参数。
    """
    dirpath = os.path.dirname(db_path)
    if dirpath and not os.path.exists(dirpath):
        os.makedirs(dirpath, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    # 性能优化
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-64000")       # 64 MB
    conn.execute("PRAGMA busy_timeout=30000")       # 30s 锁等待
    conn.execute("PRAGMA mmap_size=268435456")      # 256 MB
    return conn


def get_user_tables(db_path: str) -> list[str]:
    """获取数据库中所有用户表名（排除 sqlite_ 系统表）。"""
    conn = open_readonly(db_path)
    try:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        return [row["name"] for row in cur.fetchall()]
    finally:
        conn.close()


def get_table_info(db_path: str, table_name: str) -> dict | None:
    """
    获取表信息：行数（精确计数，仅用于信息展示）、列数、主键。
    注意：COUNT(*) 对大表可能较慢，仅在前端请求预览时调用。
    """
    conn = open_readonly(db_path)
    try:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,)
        )
        if not cur.fetchone():
            return None
        row_count = conn.execute(
            f'SELECT COUNT(*) AS n FROM "{table_name}"'
        ).fetchone()["n"]
        cols = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
        column_names = [c["name"] for c in cols]
        pk_columns = [c["name"] for c in cols if c["pk"] > 0]
        return {
            "row_count": row_count,
            "column_count": len(column_names),
            "columns": column_names,
            "pk_columns": pk_columns,
        }
    finally:
        conn.close()


# ═══════════════════════════════════════════════════════════════
#  大表拷贝引擎（rowid 分页 + 批量键比对）
# ═══════════════════════════════════════════════════════════════

def _max_rowid(conn: sqlite3.Connection, table: str) -> int:
    """获取最大 rowid — O(1)，走 B-tree 根节点直读。"""
    row = conn.execute(f'SELECT MAX(rowid) FROM "{table}"').fetchone()
    return row[0] if row[0] else 0


def _get_table_structure(conn: sqlite3.Connection, table: str) -> tuple:
    """返回 (columns_list, column_names, pk_columns)。"""
    cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    if not cols:
        raise ValueError(f"表 '{table}' 不存在")
    names = [c["name"] for c in cols]
    pks = [c["name"] for c in cols if c["pk"] > 0]
    return cols, names, pks


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    """检查表是否存在。"""
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)
    )
    return cur.fetchone() is not None


def _create_dest_table(src_conn: sqlite3.Connection, dst_conn: sqlite3.Connection,
                       src_table: str, dst_table: str, src_cols: list) -> None:
    """
    在目的库创建与源表结构相同的表，并复制所有索引和触发器。
    - 主键 / UNIQUE 约束随 CREATE TABLE 自动建立
    - 普通索引（CREATE INDEX）从 sqlite_master 读出后重建
    - 触发器同步复制
    - 跳过 sqlite_autoindex_* 系统自动索引（已由约束覆盖）
    """
    # 1. 创建表
    row = src_conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (src_table,)
    ).fetchone()
    if row and row["sql"]:
        create_sql = row["sql"].replace(f'"{src_table}"', f'"{dst_table}"', 1)
    else:
        col_defs = ", ".join(
            f'"{c["name"]}" {c["type"]}'
            + (" PRIMARY KEY" if c["pk"] else "")
            + (" NOT NULL" if c["notnull"] else "")
            for c in src_cols
        )
        create_sql = f'CREATE TABLE "{dst_table}" ({col_defs})'
    dst_conn.execute(create_sql)

    # 2. 复制用户创建的索引（排除系统自动索引）
    index_rows = src_conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='index' "
        "AND tbl_name=? AND sql IS NOT NULL "
        "AND name NOT LIKE 'sqlite_autoindex%'",
        (src_table,)
    ).fetchall()
    for ir in index_rows:
        # 替换索引 SQL 中的表名为目的表名
        idx_sql = ir["sql"].replace(f'"{src_table}"', f'"{dst_table}"', 1)
        dst_conn.execute(idx_sql)

    # 3. 复制触发器
    trigger_rows = src_conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='trigger' "
        "AND tbl_name=? AND sql IS NOT NULL",
        (src_table,)
    ).fetchall()
    for tr in trigger_rows:
        trg_sql = tr["sql"].replace(f'"{src_table}"', f'"{dst_table}"', 1)
        dst_conn.execute(trg_sql)

    dst_conn.commit()


def _get_common_columns(src_conn: sqlite3.Connection, dst_conn: sqlite3.Connection,
                        src_table: str, dst_table: str) -> list[str]:
    """返回两表名称和类型均相同的列名列表。"""
    src_cols = {
        r["name"]: r["type"]
        for r in src_conn.execute(f'PRAGMA table_info("{src_table}")').fetchall()
    }
    dst_cols = {
        r["name"]: r["type"]
        for r in dst_conn.execute(f'PRAGMA table_info("{dst_table}")').fetchall()
    }
    return [n for n, t in src_cols.items() if n in dst_cols and dst_cols[n] == t]


# ── SSE 事件格式化 ─────────────────────────────────
def _sse_event(event_type: str, data: dict) -> str:
    """将事件类型和数据格式化为 SSE 字符串。"""
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ── 全量拷贝（rowid 分页） ──────────────────────────

def _full_copy_rowid(src_conn: sqlite3.Connection, dst_conn: sqlite3.Connection,
                     src_table: str, insert_sql: str, chunk_size: int,
                     exact_total: int = 0):
    """
    生成器：用 rowid 分页读取源表，每批 yield 进度事件。
    exact_total 为精确行数（COUNT(*)），0 表示用 MAX(rowid) 估算。
    迭代结束后通过 .return_value 获取拷贝总行数。
    """
    est_total = exact_total if exact_total > 0 else _max_rowid(src_conn, src_table)
    last_rowid = 0
    copied = 0

    while True:
        rows = src_conn.execute(
            f'SELECT rowid, * FROM "{src_table}" '
            f'WHERE rowid > ? ORDER BY rowid LIMIT ?',
            (last_rowid, chunk_size)
        ).fetchall()
        if not rows:
            break

        # rowid 是 SELECT 的第一列（索引 0）
        last_rowid = rows[-1][0]
        values = [tuple(r)[1:] for r in rows]   # 去掉 rowid 列
        dst_conn.executemany(insert_sql, values)
        dst_conn.commit()
        copied += len(rows)

        pct = min(round(last_rowid / est_total * 100), 99) if est_total else 0
        yield _sse_event("progress", {
            "pct": pct, "scanned": copied, "inserted": copied, "total": est_total
        })

    return copied


# ── 增量拷贝：键值集合比对 ──────────────────────────

def _ensure_index(conn: sqlite3.Connection, table: str, columns: list[str]) -> None:
    """
    确保目的表的指定列上有索引（增量去重的关键性能依赖）。
    主键已有隐式索引，无需重复创建。
    """
    pk_cols = [
        r["name"] for r in conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        if r["pk"] > 0
    ]
    # 如果去重列恰好就是主键，已有索引
    if set(columns) == set(pk_cols) and len(columns) == len(pk_cols):
        return

    # 检查是否已有覆盖这些列的索引
    col_set = set(columns)
    for idx in conn.execute(f'PRAGMA index_list("{table}")').fetchall():
        idx_cols = [
            r["name"]
            for r in conn.execute(f'PRAGMA index_info("{idx["name"]}")').fetchall()
        ]
        if set(idx_cols) == col_set:
            return  # 已有合适索引

    # 创建临时索引加速去重
    cols_quoted = ", ".join(f'"{c}"' for c in columns)
    conn.execute(
        f'CREATE INDEX IF NOT EXISTS "_tmp_inc_idx" ON "{table}" ({cols_quoted})'
    )
    conn.commit()


def _read_keys(conn: sqlite3.Connection, table: str,
               key_columns: list[str], chunk_size: int, label: str) -> set:
    """
    分页只读键列（不读全行），构建去重集合。
    对 400 万行整数主键约需 2-4 秒，内存约 35MB。
    """
    keys = set()
    last_rowid = 0
    cols = ", ".join(f'"{c}"' for c in key_columns)

    while True:
        rows = conn.execute(
            f'SELECT rowid, {cols} FROM "{table}" '
            f'WHERE rowid > ? ORDER BY rowid LIMIT ?',
            (last_rowid, chunk_size)
        ).fetchall()
        if not rows:
            break
        last_rowid = rows[-1][0]

        if len(key_columns) == 1:
            for r in rows:
                keys.add(r[1])          # r[0]=rowid, r[1]=key value
        else:
            for r in rows:
                keys.add(tuple(r[1:]))  # composite key

    return keys


def _incremental_copy_rowid(src_conn: sqlite3.Connection,
                            dst_conn: sqlite3.Connection,
                            src_table: str, dst_table: str,
                            src_col_names: list[str],
                            key_columns: list[str],
                            insert_sql: str, chunk_size: int,
                            dst_db_path: str, exact_total: int = 0):
    """
    生成器：先扫目的表键列（轻量），再分批扫源表全行比对插入。
    exact_total 为精确行数（COUNT(*)），0 表示降级用 MAX(rowid)。
    每批 yield 进度事件；迭代结束后通过 .return_value 获取 (copied, skipped)。
    """
    est_total = exact_total if exact_total > 0 else _max_rowid(src_conn, src_table)

    # ── 阶段 A：读取目的表键值（可能需数秒，发消息让前端知晓） ──
    yield _sse_event("phase", {"msg": "正在读取目的表键值..."})
    dst_keys = _read_keys(dst_conn, dst_table, key_columns, chunk_size,
                          "目的表键值")
    # (阶段A在 _read_keys 中静默完成，无 SSE 输出)

    # ── 阶段 B：读取源表键值并即时过滤 ──
    # 不先把所有源键读入内存，而是边读源表全行边比对目的键集合
    last_rowid = 0
    copied = 0
    skipped = 0
    total_processed = 0

    yield _sse_event("progress", {
        "pct": 0, "scanned": 0, "inserted": 0, "total": est_total
    })

    while True:
        rows = src_conn.execute(
            f'SELECT rowid, * FROM "{src_table}" '
            f'WHERE rowid > ? ORDER BY rowid LIMIT ?',
            (last_rowid, chunk_size)
        ).fetchall()
        if not rows:
            break

        last_rowid = rows[-1][0]
        total_processed += len(rows)

        # 过滤：键在目的表中已存在 → 跳过
        if len(key_columns) == 1:
            new_rows = [r for r in rows if r[key_columns[0]] not in dst_keys]
        else:
            new_rows = [r for r in rows
                        if tuple(r[c] for c in key_columns) not in dst_keys]

        skipped += len(rows) - len(new_rows)

        if new_rows:
            values = [tuple(r)[1:] for r in new_rows]  # 去掉 rowid 列
            dst_conn.executemany(insert_sql, values)
            dst_conn.commit()
            copied += len(new_rows)

        pct = min(round(last_rowid / est_total * 100), 99) if est_total else 0
        yield _sse_event("progress", {
            "pct": pct, "scanned": total_processed, "inserted": copied, "total": est_total
        })

    return copied, skipped


# ═══════════════════════════════════════════════════════════════
#  SSE 拷贝生成器（路由调用入口）
# ═══════════════════════════════════════════════════════════════

def copy_table_generator(src_db: str, dst_db: str, src_table: str,
                         dst_table: str, mode: str, chunk_size: int):
    """
    生成器：yield SSE 事件字符串。
    事件类型:
      event: phase    → {"msg": "..."}
      event: progress → {"pct": N, "copied": N, "total": N}
      event: result   → {"success": bool, ...}
    """
    started = time.time()
    src_conn = dst_conn = None

    def emit(event_type: str, data: dict) -> str:
        return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    try:
        # ── 阶段 1: 打开连接 ──
        yield emit("phase", {"msg": "正在连接源数据库..."})
        src_conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
        src_conn.row_factory = sqlite3.Row

        yield emit("phase", {"msg": "正在连接目的数据库..."})
        dst_conn = open_readwrite(dst_db)

        # ── 阶段 2: 获取源表结构 ──
        yield emit("phase", {"msg": f"正在读取源表 '{src_table}' 结构..."})
        src_cols, src_col_names, src_pk = _get_table_structure(src_conn, src_table)

        # ── 阶段 3: 判断目的表状态 ──
        dst_exists = _table_exists(dst_conn, dst_table)

        # ── 阶段 4: 构建 INSERT SQL ──
        placeholders = ", ".join("?" for _ in src_col_names)
        col_quoted = ", ".join(f'"{c}"' for c in src_col_names)
        insert_sql = f'INSERT INTO "{dst_table}" ({col_quoted}) VALUES ({placeholders})'

        # ── 阶段 5: 执行拷贝 ──
        if mode == "overwrite" or not dst_exists:
            if dst_exists:
                yield emit("phase", {"msg": f"覆盖模式：删除已有表 '{dst_table}'..."})
                dst_conn.execute(f'DROP TABLE "{dst_table}"')

            yield emit("phase", {"msg": "创建目的表结构..."})
            _create_dest_table(src_conn, dst_conn, src_table, dst_table, src_cols)

            # 精确统计行数（覆盖模式每行都要拷，用户需要准确的进度分母）
            yield emit("phase", {"msg": "正在统计源表行数..."})
            exact_total = src_conn.execute(
                f'SELECT COUNT(*) FROM "{src_table}"'
            ).fetchone()[0]
            yield emit("phase", {
                "msg": f"源表共 {exact_total:,} 行，{len(src_col_names)} 列，全量拷贝中（每批 {chunk_size:,} 行）..."
            })
            copied = yield from _full_copy_rowid(
                src_conn, dst_conn, src_table, insert_sql, chunk_size, exact_total
            )

            elapsed = round(time.time() - started, 1)
            yield emit("result", {
                "success": True, "total_copied": copied, "elapsed": elapsed
            })

        else:
            # 增量模式
            dst_cols = dst_conn.execute(
                f'PRAGMA table_info("{dst_table}")'
            ).fetchall()
            dst_pk = [c["name"] for c in dst_cols if c["pk"] > 0]
            common = _get_common_columns(src_conn, dst_conn, src_table, dst_table)

            if not common:
                raise ValueError("源表和目的表没有共同列，无法增量拷贝")

            # 确定去重键：优先主键，其次共同列
            if src_pk and all(p in common for p in src_pk):
                key_columns = src_pk
                key_desc = f"主键: {', '.join(src_pk)}"
            else:
                key_columns = common
                key_desc = f"共同列 ({len(common)} 列)"

            yield emit("phase", {
                "msg": f"增量模式 — 去重依据: {key_desc} | 每批 {chunk_size:,} 行..."
            })

            # 精确统计源表行数（作为扫描进度分母）
            yield emit("phase", {"msg": "正在统计源表行数..."})
            src_exact = src_conn.execute(
                f'SELECT COUNT(*) FROM "{src_table}"'
            ).fetchone()[0]

            copied, skipped = yield from _incremental_copy_rowid(
                src_conn, dst_conn, src_table, dst_table,
                src_col_names, key_columns, insert_sql, chunk_size,
                dst_db, src_exact
            )

            elapsed = round(time.time() - started, 1)
            yield emit("result", {
                "success": True,
                "total_copied": copied,
                "skipped": skipped,
                "elapsed": elapsed,
            })

    except Exception as e:
        elapsed = round(time.time() - started, 1)
        yield emit("result", {"success": False, "error": str(e), "elapsed": elapsed})
    finally:
        if src_conn:
            src_conn.close()
        if dst_conn:
            dst_conn.close()


# ═══════════════════════════════════════════════════════════════
#  Flask 路由
# ═══════════════════════════════════════════════════════════════

@app.route("/")
def index():
    """返回主页面。模板变量均为硬编码常量，无 SSTI 风险。"""
    return render_template_string(
        INDEX_HTML,
        default_src=DEFAULT_SOURCE_DB,
        default_dst=DEFAULT_DEST_DB,
        chunk_size=DEFAULT_CHUNK,
    )


@app.route("/api/tables")
def api_tables():
    """返回源数据库中所有用户表名。"""
    db_path = request.args.get("db_path", "").strip()
    if not db_path:
        return jsonify({"error": "缺少 db_path 参数"}), 400
    try:
        db_path = validate_db_path(db_path)
        tables = get_user_tables(db_path)
        return jsonify({"tables": tables})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except sqlite3.Error as e:
        return jsonify({"error": f"SQLite 错误: {e}"}), 500


@app.route("/api/table_info")
def api_table_info():
    """返回单个表的基本信息（行数、列数、主键等）。"""
    db_path = request.args.get("db_path", "").strip()
    table = request.args.get("table", "").strip()
    if not db_path or not table:
        return jsonify({"error": "缺少参数"}), 400
    try:
        db_path = validate_db_path(db_path)
        table = validate_table_name(table)
        info = get_table_info(db_path, table)
        if info is None:
            return jsonify({"error": f"表 '{table}' 不存在"}), 404
        return jsonify(info)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except sqlite3.Error as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/copy")
def api_copy():
    """SSE 端点：执行表拷贝并流式推送进度。"""
    src_db = request.args.get("src_db", "").strip()
    dst_db = request.args.get("dst_db", "").strip()
    src_table = request.args.get("src_table", "").strip()
    dst_table = request.args.get("dst_table", "").strip() or src_table
    mode = request.args.get("mode", "overwrite").strip()

    # chunk_size 服务端强制边界
    try:
        chunk_size = int(request.args.get("chunk_size", DEFAULT_CHUNK))
        chunk_size = max(MIN_CHUNK, min(MAX_CHUNK, chunk_size))
    except ValueError:
        chunk_size = DEFAULT_CHUNK

    if not all([src_db, dst_db, src_table]):
        def _err():
            yield f"event: result\ndata: {json.dumps({'success': False, 'error': '缺少必要参数'})}\n\n"
        return Response(_err(), mimetype="text/event-stream")

    # 输入验证
    try:
        src_db = validate_db_path(src_db)
        dst_db = validate_db_path(dst_db)
        src_table = validate_table_name(src_table)
        dst_table = validate_table_name(dst_table)
        if mode not in ("overwrite", "incremental"):
            raise ValueError(f"无效的拷贝模式: {mode}")
    except ValueError as e:
        def _err():
            yield f"event: result\ndata: {json.dumps({'success': False, 'error': str(e)})}\n\n"
        return Response(_err(), mimetype="text/event-stream")

    return Response(
        copy_table_generator(src_db, dst_db, src_table, dst_table, mode, chunk_size),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ── 入口 ──────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  SQLite 表复制工具  v2.0 (rowid 分页引擎)")
    print("  浏览器打开: http://127.0.0.1:5000")
    print("  按 Ctrl+C 停止服务器")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
