"""
一次性抓取申万行业分类,缓存到本地 CSV。
只需在有网络时跑一次,之后 industry_graph.py 只读缓存,不再联网。

用法:
    python fetch_industry.py
产出:
    industry_raw.csv       原始分类表(含计入日期,可做时点对齐)
    industry_sw1_names.csv 申万一级代码-名称对照表
"""
import sys
import pandas as pd

OUT_RAW = "industry_raw.csv"
OUT_L1 = "industry_sw1_names.csv"


def main():
    try:
        import akshare as ak
    except ImportError:
        print("请先安装: pip install akshare")
        sys.exit(1)

    # ---------- 1. 个股行业分类变动历史(带计入日期) ----------
    print("正在下载申万行业分类历史 ...")
    try:
        df = ak.stock_industry_clf_hist_sw()
    except Exception as e:
        print(f"下载失败: {e}")
        print("这个接口是从 swsresearch.com 拉 xls,可能被墙或改版。")
        print("备用方案:手动下载下面这个文件,另存为 industry_raw.csv")
        print("  https://www.swsresearch.com/swindex/pdf/SwClass2021/StockClassifyUse_stock.xls")
        sys.exit(1)

    print(f"\n拿到 {len(df)} 行。实际列名如下(重要,下一步要用):")
    for c in df.columns:
        print(f"    {c:20s}  例: {df[c].iloc[0]}")

    df.to_csv(OUT_RAW, index=False, encoding="utf-8-sig")
    print(f"\n已保存 -> {OUT_RAW}")

    # ---------- 2. 申万一级代码-名称对照 ----------
    try:
        l1 = ak.sw_index_first_info()
        l1.to_csv(OUT_L1, index=False, encoding="utf-8-sig")
        print(f"已保存 -> {OUT_L1}  (共 {len(l1)} 个一级行业)")
    except Exception as e:
        print(f"一级行业名称表下载失败(不影响主流程): {e}")

    # ---------- 3. 体检 ----------
    print("\n=== 体检 ===")
    sym_col = _guess(df, ["symbol", "股票代码"])
    if sym_col:
        print(f"覆盖股票数: {df[sym_col].nunique()}")
    date_col = _guess(df, ["start_date", "计入日期"])
    if date_col:
        print(f"计入日期范围: {df[date_col].min()} ~ {df[date_col].max()}")
        # 一只股票出现多次 = 历史上换过行业
        if sym_col:
            multi = df.groupby(sym_col).size()
            n_changed = (multi > 1).sum()
            print(f"历史上变更过行业分类的股票: {n_changed} 只 "
                  f"({n_changed / len(multi) * 100:.1f}%)")
            print("  -> 这个数字如果不小,说明时点对齐是必要的,不能用当前分类回溯")


def _guess(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


if __name__ == "__main__":
    main()
