import pandas as pd
import yfinance as yf
import numpy as np

# 1. 분석 대상 종목 정의 (종목 추가/삭제 시 이 딕셔너리만 수정)
stock_info = {
    '236200.KQ': ('슈프리마', '보안/바이오인식'),
    '012750.KS': ('에스원', '물리보안/건물관리'),
    '161890.KS': ('한국콜마', '화장품/ODM'),
    '218410.KQ': ('RFHIC', 'RF/방산·통신'),
    '082920.KQ': ('비츠로셀', '특수전지/방산'),
    '086790.KS': ('하나금융지주', '금융지주/은행'),
    '005830.KS': ('DB손해보험', '손해보험'),
    '000810.KS': ('삼성화재', '손해보험'),
}

tickers = list(stock_info.keys())
name_mapping = {k: f"{v[0]}({k.split('.')[0]})" for k, v in stock_info.items()}
sector_mapping = {k: v[1] for k, v in stock_info.items()}

# 2. 추세추종 지표별 배점 설정 (합계 100점: 주봉 60점 + 일봉 40점)
SCORE_WEIGHTS = {
    'Weekly_MACD_상태': 25,
    'Weekly_OBV_상태':  20,
    'Weekly_RSI_상태':  15,
    'MACD_상태':        15,
    'Daily_OBV_상태':   15,
    'Daily_RSI_상태':   10,
}

# 3. 출력 항목 레지스트리
# - 추후 출력 항목을 추가/제거할 때는 아래 SECTION_X_COLUMNS 리스트만 수정하면 됩니다.
METRIC_REGISTRY = {
    'Beta':             {'label': '5Y 베타',            'decimals': 2},
    'Rank_1M':          {'label': '1M 순위',            'decimals': 0},
    'Rank_3M':          {'label': '3M 순위',            'decimals': 0},
    'Rank_6M':          {'label': '6M 순위',            'decimals': 0},
    'Dual_Score':       {'label': '합산점수(3M+6M)',    'decimals': 0},
    'Triple_Score':     {'label': '순위총합(1M+3M+6M)', 'decimals': 0},
    '1M_ROC':           {'label': '1M ROC (%)',         'decimals': 2},
    '3M_ROC':           {'label': '3M ROC (%)',         'decimals': 2},
    '6M_ROC':           {'label': '6M ROC (%)',         'decimals': 2},
    'MACD_상태':        {'label': '일봉 MACD 상태',     'decimals': None},
    'Daily_OBV_상태':   {'label': '일봉 OBV 상태',      'decimals': None},
    'Daily_RSI':        {'label': '일봉 RSI 값',        'decimals': 2},
    'Daily_RSI_상태':   {'label': '일봉 RSI 상태',      'decimals': None},
    'Weekly_MACD_상태': {'label': '주봉 MACD 상태',     'decimals': None},
    'Weekly_RSI':       {'label': '주봉 RSI 값',        'decimals': 2},
    'Weekly_RSI_상태':  {'label': '주봉 RSI 상태',      'decimals': None},
    'Weekly_OBV_상태':  {'label': '주봉 OBV 상태',      'decimals': None},
    '3M_SMA_상태':      {'label': '3개월 SMA 상태',     'decimals': None},
    '6M_SMA_상태':      {'label': '6개월 SMA 상태',     'decimals': None},
    'Weekly_Score':     {'label': '주봉점수(60)',       'decimals': 0},
    'Daily_Score':      {'label': '일봉점수(40)',       'decimals': 0},
    'Total_Score':      {'label': '총점(100)',          'decimals': 0},
    '매매_신호':        {'label': '매수·매도 신호',     'decimals': None},
    '투자비중':         {'label': '투자비중 (%)',       'decimals': 0},
}

# 각 섹션별 출력 컬럼 설정 (자유롭게 항목 추가/삭제/순서 변경 가능)
SECTION_3_COLUMNS = [
    'Beta',
    'Rank_3M',
    'Rank_6M',
    'Dual_Score',
    'Triple_Score',
    '3M_ROC',
    '6M_ROC',
]

SECTION_4_COLUMNS = [
    'MACD_상태',
    'Daily_OBV_상태',
    'Daily_RSI',
    'Daily_RSI_상태',
]

SECTION_5_COLUMNS = [
    'Weekly_MACD_상태',
    'Weekly_RSI',
    'Weekly_RSI_상태',
    'Weekly_OBV_상태',
]

SECTION_6_COLUMNS = [
    'Weekly_Score',
    'Daily_Score',
    'Total_Score',
    '매매_신호',
    'Triple_Score',
    '투자비중',
]


def add_rank_to_index(df):
    """테이블의 행 이름(종목명) 왼쪽에 1부터 시작하는 순위를 번호 형태로 붙여주는 함수"""
    df = df.copy()
    ranked_index = [f"{i + 1}. {name_mapping.get(ticker, ticker)}" for i, ticker in enumerate(df.index)]
    df.index = ranked_index
    return df


def calc_rsi_and_signal(close_df, period=14, signal_span=9):
    """Wilder 방식 RSI 및 시그널 라인(EMA) 계산"""
    delta = close_df.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi_signal = rsi.ewm(span=signal_span, adjust=False).mean()
    return rsi.iloc[-1], rsi_signal.iloc[-1]


def calc_obv_and_signal(close_df, volume_df, signal_span=9):
    """OBV 및 시그널 라인(EMA) 계산"""
    direction = np.sign(close_df.diff()).fillna(0)
    obv = (direction * volume_df.fillna(0)).cumsum()
    obv_signal = obv.ewm(span=signal_span, adjust=False).mean()
    return obv.iloc[-1], obv_signal.iloc[-1]


def calc_macd_and_signal(close_df, fast=12, slow=26, signal=9):
    """MACD 라인 및 시그널 라인(EMA) 계산"""
    ema_fast = close_df.ewm(span=fast, adjust=False).mean()
    ema_slow = close_df.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line.iloc[-1], signal_line.iloc[-1]


def format_cross_status(line_val, signal_val):
    """시그널 대비 위치/크로스 상태 문자열 반환"""
    if pd.isna(line_val) or pd.isna(signal_val):
        return "데이터 부족"
    return "위 (골든크로스/강세)" if line_val > signal_val else "아래 (데드크로스/약세)"


def is_golden(status_val):
    """골든크로스(상승/강세) 여부 판별"""
    return isinstance(status_val, str) and status_val.startswith("위")


def evaluate_signal(row):
    """종목 수와 무관하게 독립적인 추세추종 매수·매도 신호 판정"""
    score = row['Total_Score']
    w_macd_ok = is_golden(row['Weekly_MACD_상태'])
    w_obv_ok = is_golden(row['Weekly_OBV_상태'])

    # 1. 주봉 핵심 추세(MACD, OBV) 동시 이탈 또는 총점 40점 이하 -> 매도
    if score <= 40 or (not w_macd_ok and not w_obv_ok):
        return "매도 (SELL)"
    # 2. 총점 80점 이상 -> 강력 매수
    if score >= 80:
        return "강력 매수 (STRONG BUY)"
    # 3. 총점 65점 이상 + 주봉 MACD 또는 OBV 중 최소 1개 골든크로스 -> 매수
    if score >= 65 and (w_macd_ok or w_obv_ok):
        return "매수 (BUY)"
    # 4. 45~75점 사이 완충 구간 -> 관망/유지
    return "관망 (HOLD)"


def calculate_score_weights(df, max_cap=25.0, step=5.0):
    """주봉+일봉 총점(Total_Score)만으로 5% 단위(step=5.0) 투자비중(%) 계산"""
    raw_weights = {}
    for ticker, row in df.iterrows():
        score = row['Total_Score']
        signal = row['매매_신호']

        # 매도 신호이거나 총점 50점 미만은 편입 제외 (0%)
        if signal == "매도 (SELL)" or score < 50:
            raw_weights[ticker] = 0.0
        elif score >= 90:       # 강력 매수 핵심 구간: 가중치 2.5배
            raw_weights[ticker] = score * 2.5
        elif score >= 70:       # 매수 구간: 가중치 2.0배
            raw_weights[ticker] = score * 2.0
        else:                   # 관망(50~69점) 정찰병 구간: 가중치 1.5배
            raw_weights[ticker] = score * 1.5

    # 1. 연속 비중 계산 및 단일 종목 상한(max_cap) 적용
    continuous = {ticker: 0.0 for ticker in df.index}
    active = {k: v for k, v in raw_weights.items() if v > 0}
    remaining_pct = 100.0

    while active:
        total_raw = sum(active.values())
        over_capped = []
        for k, v in active.items():
            w = (v / total_raw) * remaining_pct
            if w > max_cap:
                continuous[k] = max_cap
                over_capped.append(k)
        if not over_capped:
            for k, v in active.items():
                continuous[k] = (v / total_raw) * remaining_pct
            break
        remaining_pct -= sum(continuous[k] for k in over_capped)
        for k in over_capped:
            del active[k]

    # 2. step(5%) 단위 슬롯 수로 변환 후 합계 100%(20슬롯) 보정
    total_units = int(round(100.0 / step))
    max_units = int(round(max_cap / step))

    units = {}
    remainders = {}
    for ticker, w in continuous.items():
        if raw_weights[ticker] <= 0:
            units[ticker] = 0
            remainders[ticker] = -1.0
        else:
            exact_units = w / step
            base_u = int(np.floor(exact_units))
            units[ticker] = min(base_u, max_units)
            remainders[ticker] = exact_units - base_u

    diff_units = total_units - sum(units.values())

    # 잔여 슬롯(+5% 단위)을 소수점 이하 잔여치가 큰 종목 순으로 배분
    if diff_units > 0:
        candidates = sorted(
            [t for t in df.index if raw_weights[t] > 0],
            key=lambda t: (remainders[t], raw_weights[t]),
            reverse=True
        )
        while diff_units > 0 and candidates:
            progressed = False
            for t in candidates:
                if units[t] < max_units:
                    units[t] += 1
                    diff_units -= 1
                    progressed = True
                    if diff_units == 0:
                        break
            if not progressed:
                break

    # 초과 슬롯(-5% 단위)이 생겼을 경우 비중이 큰 종목부터 축소
    elif diff_units < 0:
        candidates = sorted(
            [t for t in df.index if units[t] > 0],
            key=lambda t: (units[t], remainders[t]),
            reverse=True
        )
        need_remove = abs(diff_units)
        while need_remove > 0 and candidates:
            progressed = False
            for t in candidates:
                if units[t] > 0:
                    units[t] -= 1
                    need_remove -= 1
                    progressed = True
                    if need_remove == 0:
                        break
            if not progressed:
                break

    return pd.Series({t: int(round(units[t] * step)) for t in df.index})


def format_table_by_keys(df, col_keys):
    """METRIC_REGISTRY 기준으로 컬럼명 및 소수점 자리수를 일괄 적용"""
    valid_keys = [k for k in col_keys if k in METRIC_REGISTRY and k in df.columns]
    out = df[valid_keys].copy()

    for key in valid_keys:
        decimals = METRIC_REGISTRY[key].get('decimals')
        if decimals is not None and pd.api.types.is_numeric_dtype(out[key]):
            if decimals == 0:
                out[key] = out[key].round(0).astype('Int64')
            else:
                out[key] = out[key].round(decimals)

    out.columns = [METRIC_REGISTRY[k]['label'] for k in valid_keys]
    return add_rank_to_index(out)


def compute_indicators(close_daily, volume_daily, close_monthly):
    """각종 모멘텀·추세·수급 지표 및 점수·매매신호·투자비중 계산"""
    benchmark = '^KS11'

    # 5년 월간 수익률 기준 베타 계산
    monthly_returns = close_monthly.pct_change().dropna()
    betas = {}
    if benchmark in monthly_returns.columns:
        market_returns = monthly_returns[benchmark]
        for ticker in tickers:
            if ticker in monthly_returns.columns and ticker != benchmark:
                valid_pair = pd.concat([monthly_returns[ticker], market_returns], axis=1).dropna()
                if len(valid_pair) > 1:
                    cov = np.cov(valid_pair.iloc[:, 0], valid_pair.iloc[:, 1])[0][1]
                    market_var = np.var(valid_pair.iloc[:, 1])
                    betas[ticker] = cov / market_var if market_var != 0 else np.nan
                else:
                    betas[ticker] = np.nan
            else:
                betas[ticker] = np.nan
    else:
        betas = {ticker: np.nan for ticker in tickers}

    # 기간별 ROC (1M, 3M, 6M)
    lookback_1m = min(21, len(close_daily) - 1)
    lookback_3m = min(63, len(close_daily) - 1)
    lookback_6m = min(126, len(close_daily) - 1)

    current_prices = close_daily.iloc[-1]
    roc_1m = ((current_prices - close_daily.iloc[-lookback_1m]) / close_daily.iloc[-lookback_1m]) * 100
    roc_3m = ((current_prices - close_daily.iloc[-lookback_3m]) / close_daily.iloc[-lookback_3m]) * 100
    roc_6m = ((current_prices - close_daily.iloc[-lookback_6m]) / close_daily.iloc[-lookback_6m]) * 100

    # 월봉 기준 3개월, 6개월 SMA
    monthly_end = close_daily.resample('ME').last()
    sma_3m = monthly_end.rolling(window=3).mean().iloc[-1]
    sma_6m = monthly_end.rolling(window=6).mean().iloc[-1]

    # 일봉 MACD / OBV / RSI
    d_macd, d_macd_sig = calc_macd_and_signal(close_daily)
    d_obv, d_obv_sig = calc_obv_and_signal(close_daily, volume_daily)
    d_rsi, d_rsi_sig = calc_rsi_and_signal(close_daily, period=14, signal_span=9)

    # 주봉 데이터 리샘플링 및 주봉 MACD / OBV / RSI
    close_weekly = close_daily.resample('W-FRI').last().dropna(how='all').ffill().bfill()
    volume_weekly = volume_daily.resample('W-FRI').sum().dropna(how='all').fillna(0)
    w_macd, w_macd_sig = calc_macd_and_signal(close_weekly)
    w_obv, w_obv_sig = calc_obv_and_signal(close_weekly, volume_weekly)
    w_rsi, w_rsi_sig = calc_rsi_and_signal(close_weekly, period=14, signal_span=9)

    df = pd.DataFrame({
        'Current': current_prices,
        '1M_ROC': roc_1m,
        '3M_ROC': roc_3m,
        '6M_ROC': roc_6m,
        'SMA_3M': sma_3m,
        'SMA_6M': sma_6m,
        'Beta': pd.Series(betas),
        'Daily_RSI': d_rsi,
        'Weekly_RSI': w_rsi,
        'MACD_상태': [format_cross_status(d_macd.get(t), d_macd_sig.get(t)) for t in tickers],
        'Daily_OBV_상태': [format_cross_status(d_obv.get(t), d_obv_sig.get(t)) for t in tickers],
        'Daily_RSI_상태': [format_cross_status(d_rsi.get(t), d_rsi_sig.get(t)) for t in tickers],
        'Weekly_MACD_상태': [format_cross_status(w_macd.get(t), w_macd_sig.get(t)) for t in tickers],
        'Weekly_OBV_상태': [format_cross_status(w_obv.get(t), w_obv_sig.get(t)) for t in tickers],
        'Weekly_RSI_상태': [format_cross_status(w_rsi.get(t), w_rsi_sig.get(t)) for t in tickers],
    }, index=tickers)

    df_filtered = df[
        df['1M_ROC'].notnull() & df['3M_ROC'].notnull() & df['6M_ROC'].notnull() &
        ~df['1M_ROC'].isin([np.inf, -np.inf]) &
        ~df['3M_ROC'].isin([np.inf, -np.inf]) &
        ~df['6M_ROC'].isin([np.inf, -np.inf])
    ].copy()

    df_filtered['Sector'] = [sector_mapping.get(t, '기타') for t in df_filtered.index]
    df_filtered['Rank_1M'] = df_filtered['1M_ROC'].rank(ascending=False, method='min').astype(int)
    df_filtered['Rank_3M'] = df_filtered['3M_ROC'].rank(ascending=False, method='min').astype(int)
    df_filtered['Rank_6M'] = df_filtered['6M_ROC'].rank(ascending=False, method='min').astype(int)
    df_filtered['Dual_Score'] = df_filtered['Rank_3M'] + df_filtered['Rank_6M']
    df_filtered['Triple_Score'] = df_filtered['Rank_1M'] + df_filtered['Rank_3M'] + df_filtered['Rank_6M']

    df_filtered['3M_SMA_상태'] = np.where(
        df_filtered['Current'] > df_filtered['SMA_3M'], "위 (상승세)", "아래 (하락세)"
    )
    df_filtered['6M_SMA_상태'] = np.where(
        df_filtered['Current'] > df_filtered['SMA_6M'], "위 (상승세)", "아래 (하락세)"
    )

    # 주봉(60점) + 일봉(40점) 추세추종 점수 계산
    weekly_keys = ['Weekly_MACD_상태', 'Weekly_OBV_상태', 'Weekly_RSI_상태']
    daily_keys = ['MACD_상태', 'Daily_OBV_상태', 'Daily_RSI_상태']

    df_filtered['Weekly_Score'] = sum(
        df_filtered[k].apply(is_golden).astype(int) * SCORE_WEIGHTS[k] for k in weekly_keys
    )
    df_filtered['Daily_Score'] = sum(
        df_filtered[k].apply(is_golden).astype(int) * SCORE_WEIGHTS[k] for k in daily_keys
    )
    df_filtered['Total_Score'] = df_filtered['Weekly_Score'] + df_filtered['Daily_Score']

    # 독립 매수·매도 신호 부여
    df_filtered['매매_신호'] = df_filtered.apply(evaluate_signal, axis=1)

    # 주봉+일봉 총점(Total_Score) 기반 5% 단위 투자비중(%) 계산
    df_filtered['투자비중'] = calculate_score_weights(df_filtered, max_cap=25.0, step=5.0)

    return df_filtered


def main():
    total_count = len(tickers)
    print(f">>> 총 {total_count}개 지정 국내 종목의 주가/거래량 데이터 및 지표를 계산 중입니다...")

    # 1. 일봉 데이터 (Close, Volume)
    daily_raw = yf.download(tickers, period='2y', interval='1d', progress=False)
    close_daily = daily_raw['Close']
    volume_daily = daily_raw['Volume']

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

    # 2. 베타 산출용 5년 월봉 데이터 (KOSPI ^KS11 포함)
    benchmark = '^KS11'
    beta_tickers = list(dict.fromkeys(tickers + [benchmark]))
    monthly_raw = yf.download(beta_tickers, period='5y', interval='1mo', progress=False)
    close_monthly = monthly_raw['Close']

    if isinstance(close_monthly, pd.Series):
        close_monthly = close_monthly.to_frame(name=beta_tickers[0])
    if isinstance(close_monthly.columns, pd.MultiIndex):
        close_monthly = close_monthly.droplevel(0, axis=1)

    close_monthly = close_monthly.reindex(columns=beta_tickers).ffill().bfill()

    df_filtered = compute_indicators(close_daily, volume_daily, close_monthly)
    n_all = len(df_filtered)

    pd.set_option('display.unicode.east_asian_width', True)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', max(50, n_all + 10))
    pd.set_option('display.width', 1200)

    common_cols = [
        'Beta', '1M_ROC', '3M_ROC', '6M_ROC',
        'Rank_1M', 'Rank_3M', 'Rank_6M',
        'MACD_상태', '3M_SMA_상태', '6M_SMA_상태'
    ]

    # 1M+3M+6M 합산 순위 정렬 기준 데이터프레임 (전체 대상 종목 포함)
    top_triple = df_filtered.sort_values(by=['Triple_Score', '6M_ROC'], ascending=[True, False]).head(n_all)

    print("\n" + "=" * 145)
    print(f" [1] 3개월 ROC 기준 상위 종목 순위 (총 {n_all}개)")
    print("=" * 145)
    top_3m = df_filtered.sort_values(by='3M_ROC', ascending=False).head(n_all)
    print(format_table_by_keys(top_3m, common_cols))

    print("\n" + "=" * 145)
    print(f" [2] 6개월 ROC 기준 상위 종목 순위 (총 {n_all}개)")
    print("=" * 145)
    top_6m = df_filtered.sort_values(by='6M_ROC', ascending=False).head(n_all)
    print(format_table_by_keys(top_6m, common_cols))

    print("\n" + "=" * 145)
    print(f" [3] 듀얼 모멘텀 (1M+3M+6M) 합산 순위 (총 {n_all}개)")
    print("=" * 145)
    print(format_table_by_keys(top_triple, SECTION_3_COLUMNS))

    print("\n" + "=" * 145)
    print(f" [4] 1M+3M+6M 합산 순위 (일봉) (총 {n_all}개)")
    print("=" * 145)
    print(format_table_by_keys(top_triple, SECTION_4_COLUMNS))

    print("\n" + "=" * 145)
    print(f" [5] 1M+3M+6M 합산 순위 (주봉) (총 {n_all}개)")
    print("=" * 145)
    print(format_table_by_keys(top_triple, SECTION_5_COLUMNS))

    print("\n" + "=" * 145)
    print(f" [6] 추세추종 종합 점수(100점) 및 매수·매도 신호 순위 (총 {n_all}개)")
    print("=" * 145)
    top_scored = df_filtered.sort_values(
        by=['Total_Score', 'Triple_Score', '6M_ROC'],
        ascending=[False, True, False]
    ).head(n_all)
    print(format_table_by_keys(top_scored, SECTION_6_COLUMNS))
    print("=" * 145)

    # [7] 섹터별 종목 순위 출력
    print("\n" + "=" * 145)
    print(" [7] 섹터별 종목 순위 (순위총합 기준)")
    print("=" * 145)
    sector_cols = [
        'Beta', 'Rank_1M', 'Rank_3M', 'Rank_6M', 'Triple_Score',
        '1M_ROC', '3M_ROC', '6M_ROC', 'Total_Score', '매매_신호'
    ]
    for sector in sorted(df_filtered['Sector'].dropna().unique()):
        sector_df = df_filtered[df_filtered['Sector'] == sector].sort_values(
            by=['Triple_Score', '6M_ROC'], ascending=[True, False]
        )
        print(f"\n▶ [{sector}] 섹터 순위 (총 {len(sector_df)}개 종목)")
        print("-" * 145)
        print(format_table_by_keys(sector_df, sector_cols))
    print("=" * 145)


if __name__ == "__main__":
    main()
    input("\n[완료] 프로그램을 종료하려면 Enter 키를 누르세요...")