"""DataGuide Time Series (Company) export -> long prices / industry files."""
import datetime as dt

import openpyxl
import pandas as pd

from factorgcl.data.dataguide import convert_dataguide
from factorgcl.data.prepare import normalise_market

ITEMS = [("S100300", "Local/Shares", "수정주가"), ("S100310", "Local/Shares", "수정시가"),
         ("S100320", "Local/Shares", "수정고가"), ("S100330", "Local/Shares", "수정저가"),
         ("S100950", "Shares", "수정거래량"), ("S101200", "Local", "거래대금"),
         ("S102100", "Local", "시가총액"), ("R100100", "Type", "시장구분"), ("X1", "Type", "업종")]


def make_export(path):
    dates = [dt.datetime(2024, 1, d) for d in (2, 3, 4, 5)]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["     Refresh     ", "Last Update : 2026-12-14 16:39:57"])
    ws.append([0])
    ws.append(["Time Series (Company)"])
    ws.append(["Frequency", "D", "Ascending", 0])
    ws.append(["Period(From)", 20240102, "Korean", 0])
    ws.append([])
    ws.append(["Code", "Name", "Item Code", "Unit", "Base Date", None, *dates])
    data = {
        # listed from the 2nd date (first close empty), moves KQ -> KS, reclassified on the 4th date
        "A000020": [[None, 100, 101, 102], [None, 99, 100, 101], [None, 102, 103, 104], [None, 98, 99, 100],
                    [None, 10, 0, 12], [None, 1000, 0, 1224], [None, 1e9, 1e9, 1e9],
                    ["EX", "KQ", "KQ", "KS"], ["제약", "제약", "제약", "바이오"]],
        # delisted before the period: no prices at all
        "A000030": [[None] * 4] * 7 + [["EX"] * 4, [None] * 4],
    }
    for code, rows in data.items():
        for (ic, unit, name), vals in zip(ITEMS, rows):
            ws.append([code, f"종목{code}", ic, unit, None, name, *vals])
    wb.save(path)


def test_convert_dataguide(tmp_path):
    src = tmp_path / "export.xlsx"
    make_export(src)
    stats = convert_dataguide(src, tmp_path / "prices.parquet", {"업종": tmp_path / "industry.csv"}, log=lambda m: None)
    df = pd.read_parquet(tmp_path / "prices.parquet")
    assert stats["stocks"] == 2 and stats["stocks_with_prices"] == 1
    assert len(df) == 3 and set(df["code"]) == {"A000020"}             # empty-close days dropped
    assert df["market"].tolist() == ["KQ", "KQ", "KS"]
    assert df.loc[df["date"] == "2024-01-04", "volume"].item() == 0       # halted day kept
    assert {"open", "high", "low", "close", "volume", "value", "mktcap"} <= set(df.columns)
    ind = pd.read_csv(tmp_path / "industry.csv")
    assert ind["industry"].tolist() == ["제약", "바이오"]                    # change points only
    assert stats["industry_files"]["업종"]["changes"] == 1


def test_industry_only_sheet_with_gaps(tmp_path):
    dates = [dt.datetime(2024, 1, d) for d in (2, 3, 4, 5, 8)]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "prices"
    ws.append(["Code"])
    ws2 = wb.create_sheet("Sheet2")
    ws2.append(["Code", "Name", "Item Code", "Unit", "Base Date", None, *dates])
    ws2.append(["A000020", "x", "R200300", "Txt", None, "WICS업종명(소)", None, "제약", "제약", None, None])
    ws2.append(["A000030", "y", "R200300", "Txt", None, "WICS업종명(소)", "은행", "은행", "은행", "은행", "은행"])
    wb.save(tmp_path / "e.xlsx")
    out = tmp_path / "ind.csv"
    stats = convert_dataguide(tmp_path / "e.xlsx", None, {"WICS업종명(소)": out}, sheet="Sheet2", log=lambda m: None)
    ind = pd.read_csv(out, dtype={"industry": str}, keep_default_na=False)
    a = ind[ind["code"] == "A000020"]
    assert a["industry"].tolist() == ["제약", ""]                          # listed 3rd, gap from 5th
    assert len(ind[ind["code"] == "A000030"]) == 1
    assert not (tmp_path / "prices.parquet").exists()
    assert stats["industry_files"]["WICS업종명(소)"]["classes"] == 2
    assert normalise_market(pd.Series(["KS", "KQ", "KN", "K-OTC", "EX"])).tolist() == \
        ["KOSPI", "KOSDAQ", "OTHER", "OTHER", "OTHER"]
