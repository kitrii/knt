import requests
import pandas as pd
import apimoex
from loguru import logger
from typing import Optional


class MOEXLoader:
    def __init__(
            self,
            engine: str = "stock",
            market: str = "shares",
            board: str = "TQBR"
    ):
        self.engine = engine
        self.market = market
        self.board = board
        self.session = requests.Session()

    # ==============================
    # 1. Список доступных инструментов
    # ==============================
    def get_securities(self) -> pd.DataFrame:
        logger.info("Loading securities list")
        data = apimoex.get_securities(
            self.session,
            engine=self.engine,
            market=self.market
        )
        return pd.DataFrame(data)

    # ==============================
    # 2. Доступные даты свечей
    # ==============================
    def get_candle_borders(self, security: str) -> dict:
        logger.info(f"Loading candle borders for {security}")
        return apimoex.get_market_candle_borders(
            self.session,
            security=security,
            engine=self.engine,
            market=self.market
        )

    # ==============================
    # 3. Свечи OHLCV
    # ==============================
    def get_candles(
        self,
        security: str,
        interval: int = 24,
        start: Optional[str] = None,
        end: Optional[str] = None
    ) -> pd.DataFrame:
        logger.info(
            f"Loading candles: {security}, interval={interval}, "
            f"from={start}, to={end}"
        )

        data = apimoex.get_market_candles(
            self.session,
            security=security,
            interval=interval,
            start=start,
            end=end,
            engine=self.engine,
            market=self.market
        )

        df = pd.DataFrame(data)
        if df.empty:
            return df

        df["begin"] = pd.to_datetime(df["begin"])
        df.set_index("begin", inplace=True)

        return df

    # ==============================
    # 4. Исторические рыночные данные
    # ==============================
    def get_market_history(
        self,
        security: str,
        start: Optional[str] = None,
        end: Optional[str] = None
    ) -> pd.DataFrame:
        logger.info(f"Loading market history for {security}")

        data = apimoex.get_board_history(
            self.session,
            security=security,
            board=self.board,
            engine=self.engine,
            market=self.market,
            start=start,
            end=end
        )

        df = pd.DataFrame(data)
        if df.empty:
            return df

        df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])
        df.set_index("TRADEDATE", inplace=True)

        return df

    # ==============================
    # 5. Всё сразу (максимум данных)
    # ==============================
    def get_all_data(
            self,
            security: str,
            interval: int = 24,
            start: Optional[str] = None,
            end: Optional[str] = None
    ) -> dict:
        logger.info(f"Loading ALL data for {security}")

        return {
            "candles": self.get_candles(security, interval, start, end),
            "history": self.get_market_history(security, start, end),
            "borders": self.get_candle_borders(security),
        }
