import importlib
import json
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import momentum as mm

# ---------------------------------------------------------
# 1. 페이지 설정 및 시장별 종목 저장소(JSON) 관리
# ---------------------------------------------------------
st.set_page_config(
    page_title="한·미·ETF 포트폴리오 추세추종 & 모멘텀 대시보드",
    page_icon="📈",
    layout="wide"
)

KR_PORTFOLIO_FILE = "portfolio_stocks_kr.json"
US_PORTFOLIO_FILE = "portfolio_stocks_us.json"
ETF_PORTFOLIO_FILE = "portfolio_stocks_etf.json"

DEFAULT_US_STOCKS = {
    "MCD": ("맥도날드", "외식/소비재"),
    "LMT": ("록히드마틴", "항공/방산"),
    "WELL": ("웰타워", "헬스케어 리츠"),
    "PG": ("P&G", "필수소비재"),
    "ABBV": ("애브비", "제약/바이오"),
    "MCK": ("맥케슨", "헬스케어 유통"),
    "HD": ("홈디포", "주택/리테일"),
    "AMGN": ("암젠", "제약/바이오"),
    "MA": ("마스터카드", "결제/금융"),
    "V": ("비자", "결제/금융"),
    "LLY": ("일라이릴리", "제약/바이오"),
    "BRK-B": ("버크셔해서웨이 B", "지주/금융"),
    "GWW": ("W.W.그레인저", "산업재 유통"),
    "WM": ("웨이스트매니지먼트", "환경/폐기물"),
    "MRK": ("머크", "제약/바이오"),
    "GILD": ("길리어드사이언스", "제약/바이오"),
    "CAH": ("카디널헬스", "헬스케어 유통"),
    "KO": ("코카콜라", "음료/필수소비재"),
    "WMT": ("월마트", "유통/리테일"),
    "CB": ("처브", "손해보험"),
    "LIN": ("린데", "산업가스/소재"),
    "PGR": ("프로그레시브", "손해보험"),
    "PEP": ("펩시코", "음료/필수소비재"),
    "EMR": ("에머슨일렉트릭", "산업자동화"),
    "DE": ("디어", "농기계/중장비"),
    "XOM": ("엑슨모빌", "에너지/정유"),
    "PM": ("필립모리스", "담배/소비재"),
    "TRV": ("트래블러스", "손해보험"),
    "AAPL": ("애플", "IT/스마트기기"),
    "JNJ": ("존슨앤드존슨", "헬스케어"),
    "CVX": ("셰브론", "에너지/정유"),
    "MSFT": ("마이크로소프트", "소프트웨어/클라우드"),
    "MET": ("메트라이프", "생명/금융"),
    "JPM": ("JP모건체이스", "투자은행/금융"),
}

DEFAULT_ETF_STOCKS = {
    "069500.KS": ("KODEX 200", "국내지수"),
    "114800.KS": ("KODEX 인버스", "국내인버스"),
    "396500.KS": ("TIGER 반도체TOP10", "반도체"),
    "487240.KS": ("KODEX AI전력핵심설비", "전력인프라"),
    "449450.KS": ("PLUS K방산", "방산"),
    "0008T0.KS": ("SOL 화장품TOP3플러스", "뷰티"),
    "364970.KS": ("TIGER 바이오TOP10", "바이오"),
    "133690.KS": ("TIGER 미국나스닥100", "미국기술주"),
    "360750.KS": ("TIGER 미국S&P500", "미국지수"),
    "381180.KS": ("TIGER 미국필라델피아반도체나스닥", "미국반도체"),
    "409810.KS": ("KODEX 미국나스닥100선물인버스(H)", "미국인버스"),
}


def load_market_stocks(filepath, fallback_dict):
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and len(data) > 0:
                return {k: tuple(v) for k, v in data.items()}
        except Exception:
            pass
    save_market_stocks(filepath, fallback_dict)
    return dict(fallback_dict)


def save_market_stocks(filepath, stock_dict):
    serializable = {k: list(v) for k, v in stock_dict.items()}
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)


def normalize_kr_ticker(raw_code, market_suffix):
    code = raw_code.strip().upper()
    if len(code) == 6 and not (code.endswith(".KS") or code.endswith(".KQ")):
        return f"{code}{market_suffix}"
    return code


def normalize_us_ticker(raw_code):
    val = raw_code.strip().upper()
    return "BRK-B" if val == "BRK.B" else val


if "kr_stocks" not in st.session_state:
    legacy_file = "portfolio_stocks.json"
    init_kr = (
        load_market_stocks(legacy_file, mm.stock_info)
        if os.path.exists(legacy_file) and not os.path.exists(KR_PORTFOLIO_FILE)
        else load_market_stocks(KR_PORTFOLIO_FILE, mm.stock_info)
    )
    st.session_state.kr_stocks = init_kr
    save_market_stocks(KR_PORTFOLIO_FILE, st.session_state.kr_stocks)

if "us_stocks" not in st.session_state:
    st.session_state.us_stocks = load_market_stocks(US_PORTFOLIO_FILE, DEFAULT_US_STOCKS)

if "etf_stocks" not in st.session_state:
    st.session_state.etf_stocks = load_market_stocks(ETF_PORTFOLIO_FILE, DEFAULT_ETF_STOCKS)


# ---------------------------------------------------------
# 2. 데이터 수집 및 momentum.py 계산 함수 호출 (캐싱 적용)
# ---------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner="환율(USD/KRW) 데이터를 불러오는 중입니다...")
def fetch_usd_krw():
    try:
        fx_df = yf.download("KRW=X", period="5d", interval="1d", progress=False)
        if not fx_df.empty:
            val = fx_df["Close"].dropna().iloc[-1]
            if isinstance(val, pd.Series):
                val = val.iloc[0]
            if pd.notna(val) and float(val) > 500:
                return float(val)
    except Exception:
        pass
    return 1400.0


@st.cache_data(ttl=1800, show_spinner="주가 데이터를 불러와 추세추종 지표를 계산하는 중입니다...")
def load_market_data(market_code, stock_items_tuple):
    stock_dict = dict(stock_items_tuple)
    if not stock_dict:
        return pd.DataFrame(), pd.DataFrame()

    orig_info = dict(mm.stock_info)
    orig_tickers = list(mm.tickers)
    orig_names = dict(mm.name_mapping)
    orig_sectors = dict(mm.sector_mapping)

    try:
        mm.stock_info = dict(stock_dict)
        mm.tickers = list(stock_dict.keys())
        if market_code in ("KR", "ETF"):
            mm.name_mapping = {k: f"{v[0]}({k.split('.')[0]})" for k, v in stock_dict.items()}
            benchmark = "^KS11"
        else:
            mm.name_mapping = {k: f"{k} ({v[0]})" for k, v in stock_dict.items()}
            benchmark = "^GSPC"
        mm.sector_mapping = {k: v[1] for k, v in stock_dict.items()}

        tickers = mm.tickers
        daily_raw = yf.download(tickers, period="2y", interval="1d", progress=False)
        close_daily = daily_raw["Close"]
        volume_daily = daily_raw["Volume"]

        if isinstance(close_daily, pd.Series):
            close_daily = close_daily.to_frame(name=tickers[0])
        if isinstance(volume_daily, pd.Series):
            volume_daily = volume_daily.to_frame(name=tickers[0])

        if isinstance(close_daily.columns, pd.MultiIndex):
            close_daily = close_daily.droplevel(0, axis=1)
        if isinstance(volume_daily.columns, pd.MultiIndex):
            volume_daily = volume_daily.droplevel(0, axis=1)

        close_daily = close_daily.reindex(columns=tickers).ffill().bfill()
        volume_daily = volume_daily.reindex(columns=tickers).ffill().bfill()

        beta_tickers = list(dict.fromkeys(tickers + [benchmark]))
        monthly_raw = yf.download(beta_tickers, period="5y", interval="1mo", progress=False)
        close_monthly = monthly_raw["Close"]

        if isinstance(close_monthly, pd.Series):
            close_monthly = close_monthly.to_frame(name=beta_tickers[0])
        if isinstance(close_monthly.columns, pd.MultiIndex):
            close_monthly = close_monthly.droplevel(0, axis=1)

        close_monthly = close_monthly.reindex(columns=beta_tickers).ffill().bfill()

        if market_code == "US" and "^GSPC" in close_monthly.columns:
            close_monthly = close_monthly.copy()
            close_monthly["^KS11"] = close_monthly["^GSPC"]

        df_result = mm.compute_indicators(close_daily, volume_daily, close_monthly)
        df_result["종목명"] = [mm.name_mapping.get(t, t) for t in df_result.index]
        df_result["종목순수명"] = [stock_dict[t][0] for t in df_result.index]
        df_result["티커"] = df_result.index

        df_result = df_result.sort_values(
            by=["Total_Score", "Triple_Score", "6M_ROC"],
            ascending=[False, True, False]
        )
        return df_result, close_daily
    finally:
        mm.stock_info = orig_info
        mm.tickers = orig_tickers
        mm.name_mapping = orig_names
        mm.sector_mapping = orig_sectors


@st.cache_data(ttl=900, show_spinner="포트폴리오 종목 관련 주요 뉴스를 수집하는 중입니다...")
def fetch_stock_news(search_term, display_label, market_code="KR", max_items=6):
    if market_code == "US":
        query = f"{search_term} stock OR earnings OR guidance OR dividend"
    elif market_code == "ETF":
        query = f"{search_term} ETF OR 주가 OR 수익률 OR 전망"
    else:
        query = f"{search_term} 주가 OR 실적 OR 수주 OR 계약"
    encoded_q = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded_q}&hl=ko&gl=KR&ceid=KR:ko"

    items = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        for item in root.findall(".//item")[:max_items]:
            title_el = item.find("title")
            link_el = item.find("link")
            pub_el = item.find("pubDate")
            source_el = item.find("source")

            raw_title = title_el.text.strip() if title_el is not None and title_el.text else ""
            source_name = source_el.text.strip() if source_el is not None and source_el.text else ""
            if not source_name and " - " in raw_title:
                parts = raw_title.rsplit(" - ", 1)
                raw_title, source_name = parts[0].strip(), parts[1].strip()

            items.append({
                "종목": display_label,
                "제목": raw_title,
                "언론사": source_name or "뉴스",
                "발행일시": pub_el.text.strip() if pub_el is not None and pub_el.text else "",
                "링크": link_el.text.strip() if link_el is not None and link_el.text else ""
            })
    except Exception:
        pass
    return items


# ---------------------------------------------------------
# 3. 사이드바: 국내·미국·ETF 종목 추가/삭제 + 투자원금 설정
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ 포트폴리오 설정")
    if st.button("🔄 최신 주가·환율·뉴스 새로고침", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()

    # --- 국내 종목 추가/제거 ---
    with st.expander("🇰🇷 국내 종목 추가하기", expanded=False):
        with st.form("add_kr_form", clear_on_submit=True):
            raw_code = st.text_input("종목코드 (6자리 코드 또는 티커)", placeholder="예: 005930 또는 005930.KS")
            market_type = st.selectbox("시장 구분 (6자리 코드 입력 시)", [".KS (코스피)", ".KQ (코스닥)"])
            stock_name = st.text_input("종목명", placeholder="예: 삼성전자")
            sector_name = st.text_input("섹터", placeholder="예: 반도체")
            submitted = st.form_submit_button("국내 포트폴리오에 추가", use_container_width=True)

            if submitted:
                suffix = ".KS" if market_type.startswith(".KS") else ".KQ"
                ticker_key = normalize_kr_ticker(raw_code, suffix)
                if not ticker_key or not stock_name.strip():
                    st.error("종목코드와 종목명을 모두 입력해 주세요.")
                elif ticker_key in st.session_state.kr_stocks:
                    st.warning(f"{ticker_key}는 이미 등록된 종목입니다.")
                else:
                    test_df = yf.download(ticker_key, period="5d", progress=False)
                    if test_df.empty:
                        st.error(f"'{ticker_key}' 데이터를 찾을 수 없습니다. 코드와 코스피/코스닥 구분을 확인해 주세요.")
                    else:
                        st.session_state.kr_stocks[ticker_key] = (
                            stock_name.strip(),
                            sector_name.strip() if sector_name.strip() else "기타"
                        )
                        save_market_stocks(KR_PORTFOLIO_FILE, st.session_state.kr_stocks)
                        st.cache_data.clear()
                        st.success(f"{stock_name.strip()}({ticker_key}) 추가 완료!")
                        st.rerun()

    with st.expander("🗑️ 국내 종목 제거하기", expanded=False):
        kr_items = st.session_state.kr_stocks
        kr_options_map = {f"{v[0]} ({k})": k for k, v in kr_items.items()}
        kr_selected_remove = st.multiselect("제거할 국내 종목 선택", options=list(kr_options_map.keys()))
        col_del1, col_del2 = st.columns(2)
        with col_del1:
            if st.button("국내 선택 삭제", use_container_width=True, disabled=(len(kr_selected_remove) == 0)):
                if len(kr_items) - len(kr_selected_remove) < 1:
                    st.error("최소 1개 이상의 종목은 남겨두어야 합니다.")
                else:
                    for label in kr_selected_remove:
                        del st.session_state.kr_stocks[kr_options_map[label]]
                    save_market_stocks(KR_PORTFOLIO_FILE, st.session_state.kr_stocks)
                    st.cache_data.clear()
                    st.rerun()
        with col_del2:
            if st.button("국내 초기 복원", use_container_width=True):
                importlib.reload(mm)
                st.session_state.kr_stocks = dict(mm.stock_info)
                save_market_stocks(KR_PORTFOLIO_FILE, st.session_state.kr_stocks)
                st.cache_data.clear()
                st.rerun()

    # --- 미국 종목 추가/제거 ---
    with st.expander("🇺🇸 미국 종목 추가하기", expanded=False):
        with st.form("add_us_form", clear_on_submit=True):
            us_code = st.text_input("미국 티커", placeholder="예: NVDA, COST, BRK-B")
            us_name = st.text_input("한글 종목명", placeholder="예: 엔비디아")
            us_sector = st.text_input("섹터", placeholder="예: AI/반도체")
            us_submitted = st.form_submit_button("미국 포트폴리오에 추가", use_container_width=True)

            if us_submitted:
                ticker_key = normalize_us_ticker(us_code)
                if not ticker_key or not us_name.strip():
                    st.error("미국 티커와 종목명을 모두 입력해 주세요.")
                elif ticker_key in st.session_state.us_stocks:
                    st.warning(f"{ticker_key}는 이미 등록된 종목입니다.")
                else:
                    test_df = yf.download(ticker_key, period="5d", progress=False)
                    if test_df.empty:
                        st.error(f"'{ticker_key}' 데이터를 찾을 수 없습니다. 미국 티커를 확인해 주세요.")
                    else:
                        st.session_state.us_stocks[ticker_key] = (
                            us_name.strip(),
                            us_sector.strip() if us_sector.strip() else "기타"
                        )
                        save_market_stocks(US_PORTFOLIO_FILE, st.session_state.us_stocks)
                        st.cache_data.clear()
                        st.success(f"{ticker_key}({us_name.strip()}) 추가 완료!")
                        st.rerun()

    with st.expander("🗑️ 미국 종목 제거하기", expanded=False):
        us_items = st.session_state.us_stocks
        us_options_map = {f"{k} - {v[0]}": k for k, v in us_items.items()}
        us_selected_remove = st.multiselect("제거할 미국 종목 선택", options=list(us_options_map.keys()))
        col_udel1, col_udel2 = st.columns(2)
        with col_udel1:
            if st.button("미국 선택 삭제", use_container_width=True, disabled=(len(us_selected_remove) == 0)):
                if len(us_items) - len(us_selected_remove) < 1:
                    st.error("최소 1개 이상의 종목은 남겨두어야 합니다.")
                else:
                    for label in us_selected_remove:
                        del st.session_state.us_stocks[us_options_map[label]]
                    save_market_stocks(US_PORTFOLIO_FILE, st.session_state.us_stocks)
                    st.cache_data.clear()
                    st.rerun()
        with col_udel2:
            if st.button("미국 초기 복원", use_container_width=True):
                st.session_state.us_stocks = dict(DEFAULT_US_STOCKS)
                save_market_stocks(US_PORTFOLIO_FILE, st.session_state.us_stocks)
                st.cache_data.clear()
                st.rerun()

    # --- ETF 종목 추가/제거 ---
    with st.expander("📊 ETF 종목 추가하기", expanded=False):
        with st.form("add_etf_form", clear_on_submit=True):
            etf_code = st.text_input("ETF 코드 (6자리 코드 또는 티커)", placeholder="예: 069500 또는 0008T0.KS")
            etf_market_type = st.selectbox("시장 구분 (6자리 코드 입력 시)", [".KS (코스피)", ".KQ (코스닥)"], key="etf_mkt")
            etf_name = st.text_input("ETF명", placeholder="예: KODEX 200")
            etf_sector = st.text_input("섹터/테마", placeholder="예: 국내지수, 반도체")
            etf_submitted = st.form_submit_button("ETF 포트폴리오에 추가", use_container_width=True)

            if etf_submitted:
                suffix = ".KS" if etf_market_type.startswith(".KS") else ".KQ"
                ticker_key = normalize_kr_ticker(etf_code, suffix)
                if not ticker_key or not etf_name.strip():
                    st.error("ETF 코드와 ETF명을 모두 입력해 주세요.")
                elif ticker_key in st.session_state.etf_stocks:
                    st.warning(f"{ticker_key}는 이미 등록된 ETF입니다.")
                else:
                    test_df = yf.download(ticker_key, period="5d", progress=False)
                    if test_df.empty:
                        st.error(f"'{ticker_key}' 데이터를 찾을 수 없습니다. 코드와 시장 구분을 확인해 주세요.")
                    else:
                        st.session_state.etf_stocks[ticker_key] = (
                            etf_name.strip(),
                            etf_sector.strip() if etf_sector.strip() else "기타"
                        )
                        save_market_stocks(ETF_PORTFOLIO_FILE, st.session_state.etf_stocks)
                        st.cache_data.clear()
                        st.success(f"{etf_name.strip()}({ticker_key}) 추가 완료!")
                        st.rerun()

    with st.expander("🗑️ ETF 종목 제거하기", expanded=False):
        etf_items = st.session_state.etf_stocks
        etf_options_map = {f"{v[0]} ({k})": k for k, v in etf_items.items()}
        etf_selected_remove = st.multiselect("제거할 ETF 종목 선택", options=list(etf_options_map.keys()))
        col_edel1, col_edel2 = st.columns(2)
        with col_edel1:
            if st.button("ETF 선택 삭제", use_container_width=True, disabled=(len(etf_selected_remove) == 0)):
                if len(etf_items) - len(etf_selected_remove) < 1:
                    st.error("최소 1개 이상의 종목은 남겨두어야 합니다.")
                else:
                    for label in etf_selected_remove:
                        del st.session_state.etf_stocks[etf_options_map[label]]
                    save_market_stocks(ETF_PORTFOLIO_FILE, st.session_state.etf_stocks)
                    st.cache_data.clear()
                    st.rerun()
        with col_edel2:
            if st.button("ETF 초기 복원", use_container_width=True):
                st.session_state.etf_stocks = dict(DEFAULT_ETF_STOCKS)
                save_market_stocks(ETF_PORTFOLIO_FILE, st.session_state.etf_stocks)
                st.cache_data.clear()
                st.rerun()

    st.caption(
        f"등록 종목: 국내 **{len(st.session_state.kr_stocks)}개** / "
        f"미국 **{len(st.session_state.us_stocks)}개** / "
        f"ETF **{len(st.session_state.etf_stocks)}개**"
    )

    st.divider()
    kr_total_capital = st.number_input(
        "🇰🇷 국내 투자원금 (원)",
        min_value=1_000_000,
        max_value=10_000_000_000,
        value=50_000_000,
        step=1_000_000,
        format="%d"
    )
    us_total_capital_krw = st.number_input(
        "🇺🇸 미국 투자원금 (원화 기준)",
        min_value=1_000_000,
        max_value=10_000_000_000,
        value=50_000_000,
        step=1_000_000,
        format="%d"
    )
    etf_total_capital = st.number_input(
        "📊 ETF 투자원금 (원)",
        min_value=1_000_000,
        max_value=10_000_000_000,
        value=50_000_000,
        step=1_000_000,
        format="%d"
    )
    st.info("각 탭에서 종목을 추가·제거하면 ROC 순위와 5% 단위 목표 투자비중이 자동으로 재계산됩니다.")

    st.divider()
    st.markdown("**점수 배점 기준 (100점 만점)**")
    st.markdown("- **주봉 (60점)**: MACD(25) + OBV(20) + RSI(15)")
    st.markdown("- **일봉 (40점)**: MACD(15) + OBV(15) + RSI(10)")


# ---------------------------------------------------------
# 4. 시장별 대시보드 화면 렌더링 함수
# ---------------------------------------------------------
def highlight_signal(val):
    if "강력 매수" in str(val):
        return "background-color: #ffdce0; color: #b30000; font-weight: bold;"
    elif "매수" in str(val):
        return "background-color: #fff3cd; color: #856404; font-weight: bold;"
    elif "매도" in str(val):
        return "background-color: #d1ecf1; color: #0c5460; font-weight: bold;"
    return "background-color: #f8f9fa; color: #495057;"


def render_market_dashboard(df, close_daily, market_code, capital_krw, usd_krw):
    if df.empty:
        st.warning("표시할 종목이 없습니다. 사이드바에서 종목을 추가해 주세요.")
        return

    is_krw = market_code in ("KR", "ETF")
    df = df.copy()

    if is_krw:
        df["배분금액(원)"] = (capital_krw * (df["투자비중"] / 100.0)).round(0).astype(int)
        df["목표수량(주)"] = np.floor(df["배분금액(원)"] / df["Current"]).astype(int)
        df["실투자금액(원)"] = (df["목표수량(주)"] * df["Current"]).round(0).astype(int)
    else:
        capital_usd = capital_krw / usd_krw if usd_krw > 0 else 0.0
        df["배분금액($)"] = (capital_usd * (df["투자비중"] / 100.0)).round(2)
        df["목표수량(주)"] = np.floor(df["배분금액($)"] / df["Current"]).astype(int)
        df["실투자금액($)"] = (df["목표수량(주)"] * df["Current"]).round(2)
        df["실투자금액(원)"] = (df["실투자금액($)"] * usd_krw).round(0).astype(int)

    # --- 상단 KPI 요약 카드 (4칸) ---
    strong_buy_cnt = int((df["매매_신호"] == "강력 매수 (STRONG BUY)").sum())
    buy_cnt = int((df["매매_신호"] == "매수 (BUY)").sum())
    sell_cnt = int((df["매매_신호"] == "매도 (SELL)").sum())
    avg_score = df["Total_Score"].mean()
    total_weight = int(df["투자비중"].sum())
    top_stock = df.iloc[0]["종목명"]
    top_score = int(df.iloc[0]["Total_Score"])

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("강력 매수 / 매수 종목", f"{strong_buy_cnt}개 / {buy_cnt}개", f"매도 신호: {sell_cnt}개", delta_color="off")
    kpi2.metric("포트폴리오 평균 총점", f"{avg_score:.1f} 점", f"분석 종목: {len(df)}개", delta_color="off")
    kpi3.metric("총 편입 비중 합계", f"{total_weight} %", f"현금 유보: {100 - total_weight}%", delta_color="off")
    kpi4.metric("최고 점수 1위 종목", top_stock, f"총점 {top_score}점")

    st.divider()

    # --- 메인 시각화 영역 (좌: 주봉+일봉 누적 막대 / 우: 목표 비중 도넛) ---
    col_left, col_right = st.columns([1.3, 1.0])

    with col_left:
        st.subheader("1️⃣ 종목별 추세추종 점수 구조 (주봉 60 + 일봉 40)")
        plot_df = df.iloc[::-1]

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            y=plot_df["종목명"],
            x=plot_df["Weekly_Score"],
            name="주봉점수 (60점)",
            orientation="h",
            marker_color="#1f77b4",
            text=plot_df["Weekly_Score"],
            textposition="inside"
        ))
        fig_bar.add_trace(go.Bar(
            y=plot_df["종목명"],
            x=plot_df["Daily_Score"],
            name="일봉점수 (40점)",
            orientation="h",
            marker_color="#6baed6",
            text=plot_df["Daily_Score"],
            textposition="inside"
        ))

        for _, row in plot_df.iterrows():
            fig_bar.add_annotation(
                x=row["Total_Score"] + 2,
                y=row["종목명"],
                text=f"<b>{int(row['Total_Score'])}점</b> ({row['매매_신호'].split(' ')[0]})",
                showarrow=False,
                xanchor="left",
                font=dict(size=11)
            )

        chart_height = max(400, min(980, len(df) * 28))
        fig_bar.update_layout(
            barmode="stack",
            xaxis=dict(title="점수 (만점 100점)", range=[0, 124]),
            yaxis=dict(title=""),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=10, r=20, t=30, b=20),
            height=chart_height
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.subheader("2️⃣ 목표 포트폴리오 투자비중 (%)")
        weight_df = df[df["투자비중"] > 0][["종목명", "투자비중", "매매_신호"]].copy()
        cash_weight = max(0, 100 - int(weight_df["투자비중"].sum()))
        if cash_weight > 0:
            weight_df = pd.concat([
                weight_df,
                pd.DataFrame([{"종목명": "현금 (유보)", "투자비중": cash_weight, "매매_신호": "현금"}])
            ], ignore_index=True)

        fig_pie = px.pie(
            weight_df,
            names="종목명",
            values="투자비중",
            hole=0.45,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig_pie.update_traces(
            textinfo="label+percent",
            textposition="inside",
            insidetextorientation="radial"
        )
        fig_pie.update_layout(
            showlegend=False,
            margin=dict(l=10, r=10, t=30, b=20),
            height=420
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # --- 중단 시각화: ROC 순위총합 vs 추세총점 4분면 + 기간별 ROC ---
    col_mid1, col_mid2 = st.columns([1.2, 1.0])

    with col_mid1:
        st.subheader("3️⃣ 모멘텀 순위총합 vs 추세총점 매트릭스")
        st.caption("왼쪽 위로 갈수록 [ROC 순위 상위 + 추세 점수 최상위] 핵심 주도주입니다.")

        signal_color_map = {
            "강력 매수 (STRONG BUY)": "#d62728",
            "매수 (BUY)": "#ff7f0e",
            "관망 (HOLD)": "#7f7f7f",
            "매도 (SELL)": "#1f77b4"
        }

        fig_scatter = px.scatter(
            df,
            x="Triple_Score",
            y="Total_Score",
            size="투자비중",
            color="매매_신호",
            text="종목명" if is_krw else "티커",
            color_discrete_map=signal_color_map,
            hover_data=["종목명", "1M_ROC", "3M_ROC", "6M_ROC", "투자비중"],
            labels={
                "Triple_Score": "ROC 순위총합 (1M+3M+6M, 낮을수록 상위)",
                "Total_Score": "추세추종 총점 (100점)",
                "매매_신호": "매매 신호"
            }
        )
        fig_scatter.update_traces(
            textposition="top center",
            marker=dict(sizemin=10, line=dict(width=1, color="DarkSlateGrey"))
        )
        fig_scatter.add_hline(y=80, line_dash="dash", line_color="red", annotation_text="강력매수(80점)")
        fig_scatter.add_hline(y=65, line_dash="dot", line_color="orange", annotation_text="매수(65점)")
        fig_scatter.update_layout(
            yaxis=dict(range=[-5, 112]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=10, r=20, t=30, b=20),
            height=400
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_mid2:
        st.subheader("4️⃣ 기간별 ROC 수익률 비교 (상위 12종목)")
        st.caption("단기·중기·장기 모멘텀 탄력을 종합 점수 상위 종목 기준으로 비교합니다.")

        roc_top_df = df.head(12)
        x_col = "종목명" if is_krw else "티커"
        roc_melted = roc_top_df[[x_col, "1M_ROC", "3M_ROC", "6M_ROC"]].melt(
            id_vars=x_col,
            var_name="기간",
            value_name="수익률(%)"
        )
        roc_melted["기간"] = roc_melted["기간"].replace({
            "1M_ROC": "1개월 ROC",
            "3M_ROC": "3개월 ROC",
            "6M_ROC": "6개월 ROC"
        })

        fig_roc = px.bar(
            roc_melted,
            x=x_col,
            y="수익률(%)",
            color="기간",
            barmode="group",
            color_discrete_sequence=["#a1d99b", "#41ab5d", "#006d2c"]
        )
        fig_roc.add_hline(y=0, line_color="black", line_width=1)
        fig_roc.update_layout(
            xaxis=dict(title=""),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=10, r=10, t=30, b=20),
            height=400
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    st.divider()

    # --- 하단 상세 테이블 ---
    st.subheader("📋 종합 순위 및 실전 포트폴리오 배분표")

    if is_krw:
        display_df = pd.DataFrame({
            "순위": range(1, len(df) + 1),
            "종목명": df["종목명"].values,
            "섹터": df["Sector"].values,
            "현재가(원)": df["Current"].round(0).astype(int).values,
            "주봉점수(60)": df["Weekly_Score"].astype(int).values,
            "일봉점수(40)": df["Daily_Score"].astype(int).values,
            "총점(100)": df["Total_Score"].astype(int).values,
            "매수·매도 신호": df["매매_신호"].values,
            "순위총합(1M+3M+6M)": df["Triple_Score"].astype(int).values,
            "투자비중(%)": df["투자비중"].astype(int).values,
            "목표수량(주)": df["목표수량(주)"].values,
            "실투자금액(원)": df["실투자금액(원)"].values,
        })
        fmt_dict = {
            "현재가(원)": "{:,}",
            "실투자금액(원)": "{:,}",
            "목표수량(주)": "{:,}",
            "투자비중(%)": "{}%"
        }
    else:
        display_df = pd.DataFrame({
            "순위": range(1, len(df) + 1),
            "종목명": df["종목명"].values,
            "섹터": df["Sector"].values,
            "현재가($)": df["Current"].round(2).values,
            "주봉점수(60)": df["Weekly_Score"].astype(int).values,
            "일봉점수(40)": df["Daily_Score"].astype(int).values,
            "총점(100)": df["Total_Score"].astype(int).values,
            "매수·매도 신호": df["매매_신호"].values,
            "순위총합(1M+3M+6M)": df["Triple_Score"].astype(int).values,
            "투자비중(%)": df["투자비중"].astype(int).values,
            "목표수량(주)": df["목표수량(주)"].values,
            "실투자금액($)": df["실투자금액($)"].values,
            "원화환산(원)": df["실투자금액(원)"].values,
        })
        fmt_dict = {
            "현재가($)": "${:,.2f}",
            "실투자금액($)": "${:,.2f}",
            "원화환산(원)": "{:,}",
            "목표수량(주)": "{:,}",
            "투자비중(%)": "{}%"
        }

    styled_table = (
        display_df.style
        .map(highlight_signal, subset=["매수·매도 신호"])
        .format(fmt_dict)
    )
    st.dataframe(styled_table, use_container_width=True, hide_index=True)

    # --- 개별 종목 상세 차트 & 세부 지표 드릴다운 ---
    st.divider()
    st.subheader("🔍 개별 종목 상세 주가 추이 및 세부 지표 확인")

    selected_stock = st.selectbox(
        "상세 확인할 종목을 선택하세요:",
        df["종목명"].tolist(),
        key=f"detail_select_{market_code}"
    )
    sel_row = df[df["종목명"] == selected_stock].iloc[0]
    sel_ticker = sel_row["티커"]

    c1, c2 = st.columns([1.6, 1.0])

    with c1:
        price_series = close_daily[sel_ticker].dropna().tail(180)
        ma20 = price_series.rolling(20).mean()
        ma60 = price_series.rolling(60).mean()

        fig_price = go.Figure()
        fig_price.add_trace(go.Scatter(x=price_series.index, y=price_series, name="종가", line=dict(color="#111111", width=2)))
        fig_price.add_trace(go.Scatter(x=ma20.index, y=ma20, name="20일 이평선", line=dict(color="#ff7f0e", width=1.5)))
        fig_price.add_trace(go.Scatter(x=ma60.index, y=ma60, name="60일 이평선", line=dict(color="#1f77b4", width=1.5)))
        fig_price.update_layout(
            title=f"{selected_stock} 최근 180거래일 종가 및 이동평균선",
            xaxis_title="날짜",
            yaxis_title="주가 (원)" if is_krw else "주가 ($)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=10, r=10, t=50, b=20),
            height=360
        )
        st.plotly_chart(fig_price, use_container_width=True)

    with c2:
        benchmark_label = "KOSPI" if is_krw else "S&P 500"
        st.markdown(f"#### 📌 {selected_stock} 세부 기술적 상태")
        detail_items = pd.DataFrame({
            "지표 항목": [
                f"5Y 베타 ({benchmark_label} 대비)",
                "1M / 3M / 6M ROC (%)",
                "주봉 MACD 상태 (25점)",
                "주봉 OBV 상태 (20점)",
                "주봉 RSI 상태 (15점)",
                "일봉 MACD 상태 (15점)",
                "일봉 OBV 상태 (15점)",
                "일봉 RSI 상태 (10점)"
            ],
            "현재 상태": [
                f"{sel_row['Beta']:.2f}" if pd.notna(sel_row["Beta"]) else "N/A",
                f"{sel_row['1M_ROC']:.1f}% / {sel_row['3M_ROC']:.1f}% / {sel_row['6M_ROC']:.1f}%",
                sel_row["Weekly_MACD_상태"],
                sel_row["Weekly_OBV_상태"],
                f"{sel_row['Weekly_RSI_상태']} ({sel_row['Weekly_RSI']:.1f})",
                sel_row["MACD_상태"],
                sel_row["Daily_OBV_상태"],
                f"{sel_row['Daily_RSI_상태']} ({sel_row['Daily_RSI']:.1f})"
            ]
        })
        st.table(detail_items)

    # --- 포트폴리오 주요 뉴스 피드 ---
    st.divider()
    st.subheader("📰 포트폴리오 주요 뉴스 (주가·실적·이슈)")
    st.caption("실적, 수주, 계약, 주가 변동 관련 최신 뉴스를 종목별로 확인할 수 있습니다. (15분 캐싱)")

    news_selected_stock = st.selectbox(
        "뉴스를 조회할 종목 선택:",
        df["종목명"].tolist(),
        index=df["종목명"].tolist().index(selected_stock),
        key=f"news_select_{market_code}"
    )
    news_sel_row = df[df["종목명"] == news_selected_stock].iloc[0]

    news_tab1, news_tab2 = st.tabs([
        f"선택 종목 뉴스 ({news_selected_stock})",
        "포트폴리오 전체 주요 뉴스"
    ])

    with news_tab1:
        q_term = news_sel_row["종목순수명"] if is_krw else f"{news_sel_row['티커']} {news_sel_row['종목순수명']}"
        sel_news = fetch_stock_news(q_term, news_selected_stock, market_code=market_code, max_items=6)
        if not sel_news:
            st.info(f"{news_selected_stock} 관련 최근 뉴스를 불러오지 못했거나 검색 결과가 없습니다.")
        else:
            for n in sel_news:
                st.markdown(f"- **[{n['제목']}]({n['링크']})** — *{n['언론사']}* ({n['발행일시']})")

    with news_tab2:
        filter_mode = st.radio(
            "뉴스 필터 기준",
            ["투자비중 > 0 편입 종목", "포트폴리오 전체 종목"],
            horizontal=True,
            key=f"news_filter_{market_code}"
        )
        target_rows = df[df["투자비중"] > 0] if filter_mode.startswith("투자비중") else df
        if target_rows.empty:
            target_rows = df.head(8)
        else:
            target_rows = target_rows.head(10)

        all_news = []
        for _, r in target_rows.iterrows():
            q_item = r["종목순수명"] if is_krw else f"{r['티커']} {r['종목순수명']}"
            stock_items = fetch_stock_news(q_item, r["종목명"], market_code=market_code, max_items=2)
            all_news.extend(stock_items)

        if not all_news:
            st.info("표시할 뉴스가 없습니다. 네트워크 연결이나 새로고침 버튼을 확인해 주세요.")
        else:
            for n in all_news:
                st.markdown(f"- **`{n['종목']}`** [{n['제목']}]({n['링크']}) — *{n['언론사']}* ({n['발행일시']})")


# ---------------------------------------------------------
# 5. 메인 화면: 상단 탭으로 🇰🇷 국내 / 🇺🇸 미국 / 📊 ETF 전환
# ---------------------------------------------------------
usd_krw = fetch_usd_krw()

st.title("📈 포트폴리오 추세추종 종합 점수 & 매매 신호 대시보드")
st.caption(
    f"상단 탭에서 **국내 주식**, **미국 주식**, **ETF**를 전환해 조회할 수 있습니다. "
    f"| 기준 환율: **1 USD = {usd_krw:,.2f}원**"
)

df_kr, close_kr = load_market_data("KR", tuple(st.session_state.kr_stocks.items()))
df_us, close_us = load_market_data("US", tuple(st.session_state.us_stocks.items()))
df_etf, close_etf = load_market_data("ETF", tuple(st.session_state.etf_stocks.items()))

tab_kr, tab_us, tab_etf = st.tabs([
    f"🇰🇷 국내 주식 ({len(df_kr)}개)",
    f"🇺🇸 미국 주식 ({len(df_us)}개)",
    f"📊 ETF ({len(df_etf)}개)"
])

with tab_kr:
    render_market_dashboard(df_kr, close_kr, "KR", kr_total_capital, usd_krw)

with tab_us:
    render_market_dashboard(df_us, close_us, "US", us_total_capital_krw, usd_krw)

with tab_etf:
    render_market_dashboard(df_etf, close_etf, "ETF", etf_total_capital, usd_krw)