"""
EconScope 阶段 0：初始化本地指标数据库，并拉取 CPI 入库。

做三件事：
1. 在 DuckDB 中建三张表：indicator（指标元数据）、observation（观测值）、definition_break（口径断点）
2. 写入 CPI 相关指标的元数据
3. 用 AkShare 拉取 CPI，按"有变化才写入新版本"的规则入库

运行：
    python scripts/init_db.py                 # 默认写入 data/econscope.duckdb
    python scripts/init_db.py --db other.duckdb
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import duckdb
import pandas as pd

log = logging.getLogger("init_db")

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "econscope.duckdb"

# ---------------------------------------------------------------------------
# 1. 表结构
# ---------------------------------------------------------------------------
# 用 IF NOT EXISTS，脚本重复运行不会报错（幂等）。
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS indicator (
    indicator_id   VARCHAR PRIMARY KEY,  -- 一个 ID 只对应一个精确定义
    name_zh        VARCHAR NOT NULL,
    category       VARCHAR NOT NULL,     -- growth / inflation / money_credit / property_labor / equity / external
    source_org     VARCHAR NOT NULL,     -- 发布机构
    source_api     VARCHAR NOT NULL,     -- 取数方式：AkShare 函数名 + 列名，或 FRED 序列代码
    frequency      VARCHAR NOT NULL,     -- D / M / Q / event
    unit           VARCHAR NOT NULL,
    measure        VARCHAR NOT NULL,     -- level / yoy / mom
    accumulation   VARCHAR NOT NULL,     -- period / ytd / stock
    seasonal_adj   BOOLEAN NOT NULL,
    price_basis    VARCHAR,              -- nominal / real，不适用为 NULL
    cycle_role     VARCHAR,              -- leading / coincident / lagging / policy
    is_derived     BOOLEAN NOT NULL DEFAULT FALSE,
    formula        VARCHAR
);

CREATE TABLE IF NOT EXISTS observation (
    indicator_id   VARCHAR NOT NULL REFERENCES indicator(indicator_id),
    period_end     DATE NOT NULL,        -- 数据描述的时期（月度取月末）
    release_date   DATE NOT NULL,        -- 这个版本的数值从哪天起可见
    value          DOUBLE NOT NULL,
    fetched_at     TIMESTAMP NOT NULL,
    note           VARCHAR,
    PRIMARY KEY (indicator_id, period_end, release_date)
);

CREATE TABLE IF NOT EXISTS definition_break (
    indicator_id   VARCHAR NOT NULL REFERENCES indicator(indicator_id),
    effective_date DATE NOT NULL,
    description    VARCHAR NOT NULL,
    PRIMARY KEY (indicator_id, effective_date)
);
"""

# ---------------------------------------------------------------------------
# 2. CPI 元数据
# ---------------------------------------------------------------------------
# AkShare 的 macro_china_cpi() 一次返回多列，我们拆成三个指标，
# 因为同比、环比、累计是三个不同的定义（坑 1 和坑 6）。
CPI_SOURCE = "akshare.macro_china_cpi (东方财富数据中心)"

CPI_INDICATORS: list[dict] = [
    {
        "indicator_id": "cn_cpi_yoy",
        "name_zh": "中国居民消费价格指数（CPI）当月同比",
        "column": "全国-同比增长",
        "measure": "yoy",
        "accumulation": "period",
    },
    {
        "indicator_id": "cn_cpi_mom",
        "name_zh": "中国居民消费价格指数（CPI）当月环比",
        "column": "全国-环比增长",
        "measure": "mom",
        "accumulation": "period",
    },
    {
        "indicator_id": "cn_cpi_ytd_yoy",
        "name_zh": "中国居民消费价格指数（CPI）年初至今累计同比",
        "column": "全国-累计",
        "measure": "yoy",
        "accumulation": "ytd",
    },
]


def indicator_rows() -> list[tuple]:
    """把 CPI_INDICATORS 转成 indicator 表的行。共用的属性在这里统一填写。"""
    rows = []
    for spec in CPI_INDICATORS:
        rows.append(
            (
                spec["indicator_id"],
                spec["name_zh"],
                "inflation",
                "国家统计局",
                f"{CPI_SOURCE} :: {spec['column']}",
                "M",
                "%",
                spec["measure"],
                spec["accumulation"],
                False,  # 国家统计局 CPI 不做季调
                "nominal",
                "lagging",
                False,
                None,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 3. 抓取：失败重试 + 指数退避
# ---------------------------------------------------------------------------
def fetch_with_retry(
    fetch: Callable[[], pd.DataFrame], retries: int = 3, base_delay: float = 2.0
) -> pd.DataFrame:
    """AkShare 底层是网页抓取，偶尔会失败。失败后等待 2s、4s、8s 再试。"""
    for attempt in range(1, retries + 1):
        try:
            return fetch()
        except Exception as exc:  # 抓取可能抛出各种网络异常
            if attempt == retries:
                raise
            delay = base_delay * 2 ** (attempt - 1)
            log.warning("fetch failed (attempt %d/%d): %s; retry in %.0fs", attempt, retries, exc, delay)
            time.sleep(delay)
    raise RuntimeError("unreachable")


def fetch_cpi_from_akshare() -> pd.DataFrame:
    import akshare as ak  # 延迟导入：测试时不需要装 akshare

    return ak.macro_china_cpi()


# ---------------------------------------------------------------------------
# 4. 清洗：把 "2025年11月份" 变成月末日期
# ---------------------------------------------------------------------------
_MONTH_RE = re.compile(r"(\d{4})年(\d{1,2})月")


def parse_month_end(text: str) -> date:
    m = _MONTH_RE.search(str(text))
    if not m:
        raise ValueError(f"unrecognized month label: {text!r}")
    month_start = pd.Timestamp(year=int(m.group(1)), month=int(m.group(2)), day=1)
    return (month_start + pd.offsets.MonthEnd(0)).date()


def to_long(raw: pd.DataFrame) -> pd.DataFrame:
    """宽表（一行一个月、多列）→ 长表（一行一个指标一个月），对应 observation 表的形状。"""
    frames = []
    for spec in CPI_INDICATORS:
        part = pd.DataFrame(
            {
                "indicator_id": spec["indicator_id"],
                "period_end": raw["月份"].map(parse_month_end),
                "value": pd.to_numeric(raw[spec["column"]], errors="coerce"),
            }
        )
        frames.append(part)
    long_df = pd.concat(frames, ignore_index=True)
    # 缺失值不入库：没有数字就不输出（原则 2）
    return long_df.dropna(subset=["value"])


# ---------------------------------------------------------------------------
# 5. 入库：只有新数据或数值变化（修订）时才写入新版本
# ---------------------------------------------------------------------------
def upsert_observations(con: duckdb.DuckDBPyConnection, long_df: pd.DataFrame, today: date) -> int:
    """
    东方财富接口不返回发布日，所以 release_date 用抓取日期代替，并写进 note。
    如果每次运行都无条件插入，同一个数值每天会多一行"假版本"；
    所以先和库里最新版本比较，只有新时期或数值变化时才插入。返回插入的行数。
    """
    con.register("incoming", long_df)
    inserted = con.execute(
        """
        INSERT INTO observation
        SELECT i.indicator_id, i.period_end, ?::DATE, i.value, ?::TIMESTAMP,
               'release_date is fetch date (source has no release date)'
        FROM incoming i
        LEFT JOIN (
            -- 每个 (指标, 时期) 取最新版本
            SELECT indicator_id, period_end, value
            FROM observation
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY indicator_id, period_end ORDER BY release_date DESC
            ) = 1
        ) latest
          ON latest.indicator_id = i.indicator_id AND latest.period_end = i.period_end
        WHERE latest.value IS NULL OR latest.value <> i.value
        -- 同一天重复运行：主键冲突的行直接跳过
        ON CONFLICT DO NOTHING
        """,
        [today, datetime.now()],
    ).fetchone()
    con.unregister("incoming")
    return inserted[0] if inserted else 0


# ---------------------------------------------------------------------------
# 6. 主流程
# ---------------------------------------------------------------------------
def init_db(
    db_path: Path,
    fetch: Callable[[], pd.DataFrame] = fetch_cpi_from_akshare,
    today: date | None = None,
) -> int:
    today = today or date.today()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # 这是同步任务，需要写权限；以后的 MCP Server 会用 read_only=True 打开
    with duckdb.connect(str(db_path)) as con:
        con.execute(SCHEMA_SQL)
        con.executemany(
            "INSERT OR REPLACE INTO indicator VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            indicator_rows(),
        )
        raw = fetch_with_retry(fetch)
        long_df = to_long(raw)
        n = upsert_observations(con, long_df, today)
        log.info("fetched %d rows, inserted %d new versions into %s", len(long_df), n, db_path)
        return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize EconScope DuckDB and load CPI.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    init_db(args.db)

    # 打印最近 6 个月，方便肉眼核对
    with duckdb.connect(str(args.db), read_only=True) as con:
        print(
            con.sql(
                """
                SELECT o.period_end, i.name_zh, o.value, i.unit, i.source_org
                FROM observation o JOIN indicator i USING (indicator_id)
                WHERE o.indicator_id = 'cn_cpi_yoy'
                ORDER BY o.period_end DESC LIMIT 6
                """
            )
        )


if __name__ == "__main__":
    main()
