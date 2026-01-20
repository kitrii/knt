import requests
import pandas as pd
import apimoex
from loguru import logger
import matplotlib.pyplot as plt
from pathlib import Path
import plotly.graph_objects as go
import ta

class MOEXDataPipeline:
    def __init__(
            self,
            security: str,
            engine: str = "stock",
            market: str = "shares",
            board: str = "TQBR",
            interval: int = 24,
            start: str = "2015-01-01",
            end: str = "2025-01-01",
            data_dir: str = "data"
    ):
        self.security = security
        self.engine = engine
        self.market = market
        self.board = board
        self.interval = interval
        self.start = start
        self.end = end

        self.session = requests.Session()
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

    # =============================
    # 1. Загрузка данных
    # =============================
    def load_candles(self) -> pd.DataFrame:
        logger.info(f"Loading candles for {self.security}")

        data = apimoex.get_market_candles(
            self.session,
            security=self.security,
            interval=self.interval,
            start=self.start,
            end=self.end,
            engine=self.engine,
            market=self.market
        )

        df = pd.DataFrame(data)
        if df.empty:
            raise ValueError("No data received from MOEX")

        df["begin"] = pd.to_datetime(df["begin"])
        df.set_index("begin", inplace=True)

        return df

    # =============================
    # 2. Очистка данных
    # =============================
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning data")

        df = df.copy()

        # сортировка и дубликаты
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="first")]

        # приведение типов
        numeric_cols = ["open", "high", "low", "close", "volume", "value"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # пропуски
        df[["open", "high", "low", "close"]] = df[
            ["open", "high", "low", "close"]
        ].ffill()

        df["volume"] = df["volume"].fillna(0)
        df["value"] = df["value"].fillna(0)

        # базовая валидация OHLC
        df = df[df["high"] >= df["low"]]
        df = df[df["close"] > 0]

        return df

    # =============================
    # 3. Сохранение
    # =============================
    def save_data(self, df: pd.DataFrame):
        excel_path = self.data_dir / f"{self.security}_daily.xlsx"
        json_path = self.data_dir / f"{self.security}_daily.json"

        logger.info(f"Saving data to {excel_path}")
        df.to_excel(excel_path)

        logger.info(f"Saving data to {json_path}")
        df.to_json(json_path, orient="records", date_format="iso")

    # =============================
    # 4. Визуализация
    # =============================
    def plot_price(self, df: pd.DataFrame):
        logger.info("Plotting and saving price chart")

        plots_dir = self.data_dir / "plots"
        plots_dir.mkdir(exist_ok=True)

        fig, ax1 = plt.subplots(figsize=(14, 7))

        # Цена
        ax1.plot(df.index, df["close"], label="Close price", color="blue")
        ax1.set_xlabel("Date")
        ax1.set_ylabel("Price", color="blue")
        ax1.tick_params(axis="y", labelcolor="blue")
        ax1.grid(True)

        # Объём
        ax2 = ax1.twinx()
        ax2.bar(
            df.index,
            df["volume"],
            alpha=0.3,
            label="Volume",
            color="gray"
        )
        ax2.set_ylabel("Volume", color="gray")
        ax2.tick_params(axis="y", labelcolor="gray")

        # Заголовок
        plt.title(f"{self.security} — Price & Volume")

        # Легенда
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

        plt.tight_layout()

        # Сохранение
        file_path = plots_dir / f"{self.security}_price_volume.png"
        plt.savefig(file_path, dpi=150)
        logger.info(f"Plot saved to {file_path}")

        plt.show()

    # =============================
    # 4b. Интерактивная визуализация
    # =============================
    def plot_interactive(self, df: pd.DataFrame):
        from pathlib import Path

        plots_dir = self.data_dir / "plots"
        plots_dir.mkdir(exist_ok=True)

        fig = go.Figure()

        # Цена
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["close"],
                mode="lines",
                name="Close price",
                line=dict(width=2),
                hovertemplate=(
                    "<b>Date:</b> %{x|%d-%m-%Y}<br>"  # <--- полный день-месяц-год
                    "<b>Close:</b> %{y:.2f}<extra></extra>"
                )
            )
        )

        # Объём
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["volume"],
                name="Volume",
                yaxis="y2",
                opacity=0.3,
                hovertemplate=(
                    "<b>Date:</b> %{x|%d-%m-%Y}<br>"  # <--- полный день-месяц-год
                    "<b>Volume:</b> %{y}<extra></extra>"
                )
            )
        )

        fig.update_layout(
            title=f"{self.security} — Price & Volume (Interactive)",
            xaxis=dict(title="Date"),
            yaxis=dict(title="Price", side="left", showgrid=True),
            yaxis2=dict(title="Volume", overlaying="y", side="right", showgrid=False),
            legend=dict(x=0.01, y=0.99),
            hovermode="x unified",
            template="plotly_white",
            height=600
        )

        # Сохранение
        file_path = plots_dir / f"{self.security}_interactive.html"
        fig.write_html(file_path)
        fig.show()

        return file_path

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:

        """
        Рассчитывает основные технические индикаторы и добавляет их в DataFrame.
        Возвращает новый DataFrame с индикаторами.
        """
        df = df.copy()

        # -------------------
        # 1. Трендовые
        # -------------------
        df['SMA_20'] = ta.trend.sma_indicator(df['close'], window=20)
        df['SMA_50'] = ta.trend.sma_indicator(df['close'], window=50)

        df['EMA_20'] = ta.trend.ema_indicator(df['close'], window=20)
        df['EMA_50'] = ta.trend.ema_indicator(df['close'], window=50)

        df['WMA_20'] = ta.trend.wma_indicator(df['close'], window=20)

        macd = ta.trend.MACD(df['close'])
        df['MACD'] = macd.macd()
        df['MACD_signal'] = macd.macd_signal()
        df['MACD_diff'] = macd.macd_diff()

        df['ADX_14'] = ta.trend.adx(df['high'], df['low'], df['close'], window=14)
        # df['Parabolic_SAR'] = ta.trend.psar(df['high'], df['low'], df['close'])

        # df['HMA_20'] = ta.trend.hull_moving_average(df['close'], window=20)
        from finta import TA
        df['HMA_20'] = TA.HMA(df, 20)

        ichimoku = ta.trend.IchimokuIndicator(df['high'], df['low'], window1=9, window2=26, window3=52)
        df['Ichimoku_a'] = ichimoku.ichimoku_a()
        df['Ichimoku_b'] = ichimoku.ichimoku_b()
        df['Ichimoku_base'] = ichimoku.ichimoku_base_line()
        df['Ichimoku_conversion'] = ichimoku.ichimoku_conversion_line()

        # -------------------
        # 2. Осцилляторы
        # -------------------
        df['RSI_14'] = ta.momentum.rsi(df['close'], window=14)
        stoch = ta.momentum.StochasticOscillator(df['high'], df['low'], df['close'], window=14, smooth_window=3)
        df['Stoch_K'] = stoch.stoch()
        df['Stoch_D'] = stoch.stoch_signal()

        df['CCI_20'] = ta.trend.cci(df['high'], df['low'], df['close'], window=20)
        df['Momentum_10'] = ta.momentum.roc(df['close'], window=10)
        df['UltimateOsc_7_14_28'] = ta.momentum.ultimate_oscillator(df['high'], df['low'], df['close'], window1=7,
                                                                    window2=14, window3=28)

        # -------------------
        # 3. Волатильность
        # -------------------
        bb = ta.volatility.BollingerBands(df['close'], window=20, window_dev=2)
        df['BB_High'] = bb.bollinger_hband()
        df['BB_Low'] = bb.bollinger_lband()
        df['BB_Mid'] = bb.bollinger_mavg()

        df['ATR_14'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=14)
        df['Donchian_High'] = ta.volatility.DonchianChannel(df['high'], df['low'], df['close'],
                                                            window=20).donchian_channel_hband()
        df['Donchian_Low'] = ta.volatility.DonchianChannel(df['high'], df['low'], df['close'],
                                                           window=20).donchian_channel_lband()

        # -------------------
        # 4. Объёмные
        # -------------------
        df['OBV'] = ta.volume.on_balance_volume(df['close'], df['volume'])
        df['CMF_20'] = ta.volume.chaikin_money_flow(df['high'], df['low'], df['close'], df['volume'], window=20)
        df['ADL'] = ta.volume.acc_dist_index(df['high'], df['low'], df['close'], df['volume'])
        df['ForceIndex_13'] = ta.volume.force_index(df['close'], df['volume'], window=13)

        # -------------------
        # 5. Сила и развороты
        # -------------------
        df['TRIX_15'] = ta.trend.trix(df['close'], window=15)
        df['ROC_10'] = ta.momentum.roc(df['close'], window=10)
        # df['Aroon_25_up'] = ta.trend.aroon_up(df['close'], window=25)
        # df['Aroon_25_down'] = ta.trend.aroon_down(df['close'], window=25)
        df['MFI_14'] = ta.volume.money_flow_index(df['high'], df['low'], df['close'], df['volume'], window=14)

        # -------------------
        # Очистка NaN (опционально)
        # -------------------
        df.fillna(method='ffill', inplace=True)
        df.fillna(method='bfill', inplace=True)

        return df

    def plot_indicators_interactive(self, df: pd.DataFrame):
        """
        Строит интерактивный график Plotly с ценой, SMA, EMA, HMA, MACD, RSI и Bollinger Bands.
        Сохраняет график в HTML в папке data/plots и открывает в браузере.
        """
        plots_dir = self.data_dir / "plots"
        plots_dir.mkdir(exist_ok=True)

        fig = go.Figure()

        # -------- Цена закрытия --------
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["close"],
                mode="lines",
                name="Close",
                line=dict(color="blue", width=2),
                hovertemplate="<b>Date:</b> %{x|%d-%m-%Y}<br><b>Close:</b> %{y:.2f}<extra></extra>"
            )
        )

        # -------- SMA, EMA, HMA --------
        for col, color in zip(["SMA_20", "EMA_20", "HMA_20"], ["orange", "green", "purple"]):
            if col in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=df[col],
                        mode="lines",
                        name=col,
                        line=dict(width=1.5, dash="dot", color=color),
                        hovertemplate=f"<b>Date:</b> %{{x|%d-%m-%Y}}<br><b>{col}:</b> %{{y:.2f}}<extra></extra>"
                    )
                )

        # -------- Bollinger Bands --------
        for col, color in zip(["BB_High", "BB_Low"], ["red", "red"]):
            if col in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=df[col],
                        mode="lines",
                        name=col,
                        line=dict(width=1, dash="dash", color=color),
                        hovertemplate=f"<b>Date:</b> %{{x|%d-%m-%Y}}<br><b>{col}:</b> %{{y:.2f}}<extra></extra>"
                    )
                )

        # -------- MACD --------
        if "MACD" in df.columns and "MACD_signal" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["MACD"],
                    mode="lines",
                    name="MACD",
                    line=dict(color="black", width=1.5),
                    yaxis="y2",
                    hovertemplate="<b>Date:</b> %{x|%d-%m-%Y}<br><b>MACD:</b> %{y:.2f}<extra></extra>"
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["MACD_signal"],
                    mode="lines",
                    name="MACD_signal",
                    line=dict(color="gray", width=1.5, dash="dot"),
                    yaxis="y2",
                    hovertemplate="<b>Date:</b> %{x|%d-%m-%Y}<br><b>MACD_signal:</b> %{y:.2f}<extra></extra>"
                )
            )

        # -------- RSI --------
        if "RSI_14" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["RSI_14"],
                    mode="lines",
                    name="RSI_14",
                    line=dict(color="magenta", width=1.5),
                    yaxis="y3",
                    hovertemplate="<b>Date:</b> %{x|%d-%m-%Y}<br><b>RSI:</b> %{y:.2f}<extra></extra>"
                )
            )

        # -------- Layout --------
        fig.update_layout(
            title=f"{self.security} — Price + Indicators",
            xaxis=dict(title="Date"),
            yaxis=dict(title="Price", side="left"),
            yaxis2=dict(title="MACD", overlaying="y", side="right", showgrid=False, position=0.95),
            yaxis3=dict(title="RSI", overlaying="y", side="right", position=1.0, showgrid=False),
            legend=dict(x=0.01, y=0.99),
            hovermode="x unified",
            template="plotly_white",
            height=700
        )

        # -------- Сохранение --------
        file_path = plots_dir / f"{self.security}_indicators.html"
        fig.write_html(file_path)
        fig.show()

        return file_path


    def plot_trading_interactive(self, df: pd.DataFrame):
        """
        Построение расширенного интерактивного графика для анализа трендов и сигналов.
        Включает: Цена + объём, SMA, EMA, HMA, Bollinger Bands, MACD с гистограммой, RSI.
        Сохраняется в HTML.
        """
        plots_dir = self.data_dir / "plots"
        plots_dir.mkdir(exist_ok=True)

        fig = go.Figure()

        # -------- Цена закрытия --------
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["close"],
                mode="lines",
                name="Close",
                line=dict(color="blue", width=2),
                hovertemplate="<b>Date:</b> %{x|%d-%m-%Y}<br><b>Close:</b> %{y:.2f}<extra></extra>"
            )
        )

        # -------- SMA, EMA, HMA --------
        for col, color in zip(["SMA_20", "EMA_20", "HMA_20"], ["orange", "green", "purple"]):
            if col in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=df[col],
                        mode="lines",
                        name=col,
                        line=dict(width=1.5, dash="dot", color=color),
                        hovertemplate=f"<b>Date:</b> %{{x|%d-%m-%Y}}<br><b>{col}:</b> %{{y:.2f}}<extra></extra>"
                    )
                )

        # -------- Bollinger Bands --------
        for col, color in zip(["BB_High", "BB_Low", "BB_Mid"], ["red", "red", "gray"]):
            if col in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df.index,
                        y=df[col],
                        mode="lines",
                        name=col,
                        line=dict(width=1, dash="dash", color=color),
                        hovertemplate=f"<b>Date:</b> %{{x|%d-%m-%Y}}<br><b>{col}:</b> %{{y:.2f}}<extra></extra>"
                    )
                )

        # -------- Объём (Volume) --------
        if "volume" in df.columns:
            fig.add_trace(
                go.Bar(
                    x=df.index,
                    y=df["volume"],
                    name="Volume",
                    yaxis="y2",
                    opacity=0.3,
                    hovertemplate="<b>Date:</b> %{x|%d-%m-%Y}<br><b>Volume:</b> %{y}<extra></extra>"
                )
            )

        # -------- MACD + сигнальная линия + гистограмма --------
        if all(col in df.columns for col in ["MACD", "MACD_signal", "MACD_diff"]):
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["MACD"],
                    mode="lines",
                    name="MACD",
                    line=dict(color="black", width=1.5),
                    yaxis="y3",
                    hovertemplate="<b>Date:</b> %{x|%d-%m-%Y}<br><b>MACD:</b> %{y:.2f}<extra></extra>"
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["MACD_signal"],
                    mode="lines",
                    name="MACD_signal",
                    line=dict(color="gray", width=1.5, dash="dot"),
                    yaxis="y3",
                    hovertemplate="<b>Date:</b> %{x|%d-%m-%Y}<br><b>MACD_signal:</b> %{y:.2f}<extra></extra>"
                )
            )
            fig.add_trace(
                go.Bar(
                    x=df.index,
                    y=df["MACD_diff"],
                    name="MACD_hist",
                    yaxis="y3",
                    opacity=0.5,
                    hovertemplate="<b>Date:</b> %{x|%d-%m-%Y}<br><b>MACD_hist:</b> %{y:.2f}<extra></extra>"
                )
            )

        # -------- RSI --------
        if "RSI_14" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["RSI_14"],
                    mode="lines",
                    name="RSI_14",
                    line=dict(color="magenta", width=1.5),
                    yaxis="y4",
                    hovertemplate="<b>Date:</b> %{x|%d-%m-%Y}<br><b>RSI:</b> %{y:.2f}<extra></extra>"
                )
            )

        # -------- Layout --------
        fig.update_layout(
            title=f"{self.security} — Trading Indicators",
            xaxis=dict(title="Date"),
            yaxis=dict(title="Price", side="left"),
            yaxis2=dict(title="Volume", overlaying="y", side="right", showgrid=False, position=0.95),
            yaxis3=dict(title="MACD", overlaying="y", side="right", showgrid=False, position=0.90),
            yaxis4=dict(title="RSI", overlaying="y", side="right", showgrid=False, position=0.85),
            legend=dict(x=0.01, y=0.99),
            hovermode="x unified",
            template="plotly_white",
            height=800
        )

        # -------- Сохранение --------
        file_path = plots_dir / f"{self.security}_trading_interactive.html"
        fig.write_html(file_path)
        fig.show()

        return file_path

    # =============================
    # 5. Полный pipeline
    # =============================
    def run(self):
        df_raw = self.load_candles()
        df_clean = self.clean_data(df_raw)
        self.save_data(df_clean)
        # self.plot_price(df_clean)
        html_path = self.plot_interactive(df_clean)

        return df_clean, html_path
