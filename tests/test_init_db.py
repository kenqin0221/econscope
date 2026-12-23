"""init_db.py 的离线测试：用假数据代替 AkShare，不需要联网。

运行：pytest -q
"""

import sys
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import init_db  # noqa: E402


def fake_cpi(yoy_nov: float = 0.7) -> pd.DataFrame:
    """形状和 ak.macro_china_cpi() 一致的假数据（只保留用到的列）。"""
    return pd.DataFrame(
        {
            "月份": ["2025年11月份", "2025年10月份", "2025年09月份"],
            "全国-同比增长": [yoy_nov, 0.2, -0.3],
            "全国-环比增长": [-0.1, 0.2, 0.1],
            "全国-累计": [0.0, -0.1, -0.1],
        }
    )


def count(db: Path) -> int:
    with duckdb.connect(str(db), read_only=True) as con:
        return con.execute("SELECT COUNT(*) FROM observation").fetchone()[0]


def test_parse_month_end():
    assert init_db.parse_month_end("2025年11月份") == date(2025, 11, 30)
    assert init_db.parse_month_end("2024年02月份") == date(2024, 2, 29)
    with pytest.raises(ValueError):
        init_db.parse_month_end("2025-11")


def test_first_load_inserts_three_indicators(tmp_path):
    db = tmp_path / "t.duckdb"
    n = init_db.init_db(db, fetch=fake_cpi, today=date(2025, 12, 10))
    assert n == 9  # 3 个月 × 3 个指标
    with duckdb.connect(str(db), read_only=True) as con:
        meta = con.execute(
            "SELECT accumulation FROM indicator WHERE indicator_id = 'cn_cpi_ytd_yoy'"
        ).fetchone()
        assert meta == ("ytd",)


def test_rerun_without_change_is_idempotent(tmp_path):
    db = tmp_path / "t.duckdb"
    init_db.init_db(db, fetch=fake_cpi, today=date(2025, 12, 10))
    # 同一天、第二天各重跑一次，数值没变 → 不应产生新行
    assert init_db.init_db(db, fetch=fake_cpi, today=date(2025, 12, 10)) == 0
    assert init_db.init_db(db, fetch=fake_cpi, today=date(2025, 12, 11)) == 0
    assert count(db) == 9


def test_revision_creates_new_version(tmp_path):
    db = tmp_path / "t.duckdb"
    init_db.init_db(db, fetch=fake_cpi, today=date(2025, 12, 10))
    # 11 月同比从 0.7 修订为 0.8 → 只新增 1 行，旧版本保留
    n = init_db.init_db(db, fetch=lambda: fake_cpi(0.8), today=date(2025, 12, 20))
    assert n == 1
    with duckdb.connect(str(db), read_only=True) as con:
        versions = con.execute(
            """SELECT release_date, value FROM observation
               WHERE indicator_id = 'cn_cpi_yoy' AND period_end = DATE '2025-11-30'
               ORDER BY release_date"""
        ).fetchall()
    assert versions == [(date(2025, 12, 10), 0.7), (date(2025, 12, 20), 0.8)]


def test_missing_values_are_dropped(tmp_path):
    db = tmp_path / "t.duckdb"
    df = fake_cpi()
    df.loc[0, "全国-环比增长"] = None
    n = init_db.init_db(db, fetch=lambda: df, today=date(2025, 12, 10))
    assert n == 8


def test_retry_then_succeed(monkeypatch):
    monkeypatch.setattr(init_db.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("boom")
        return fake_cpi()

    assert len(init_db.fetch_with_retry(flaky)) == 3
    assert calls["n"] == 3
