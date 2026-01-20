from src.data.moex_pipeline import MOEXDataPipeline
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

from tensorflow.keras.callbacks import Callback
from tqdm import tqdm
from tensorflow.keras.callbacks import EarlyStopping
import plotly.graph_objects as go


class TQDMProgressCallback(Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"Эпоха {epoch+1}: loss={logs['loss']:.5f}, val_loss={logs['val_loss']:.5f}")

class LSTMForecastModel:
    def __init__(self, name, N_FORECAST=5, LOOKBACK=60, END_DATE="2026-01-01"):
        self.NAME = name
        self.N_FORECAST = N_FORECAST
        self.LOOKBACK = LOOKBACK
        self.END_DATE = END_DATE
        self.START_DATE = None
        self.calculate_start_date()

        # Атрибуты, которые будут созданы позже
        self.df_ind = None
        self.features = None
        self.scaler = None
        self.scaled_data = None
        self.X = None
        self.y = None
        self.model = None

    def calculate_start_date(self):
        end_date_dt = datetime.strptime(self.END_DATE, "%Y-%m-%d")
        start_date_dt = end_date_dt - timedelta(days=self.LOOKBACK*2)  # запас для последовательностей
        self.START_DATE = start_date_dt.strftime("%Y-%m-%d")

    def download_data(self):
        # Загружаем и подготавливаем данные
        pipeline = MOEXDataPipeline(
            security=self.NAME,
            start=self.START_DATE,
            end=self.END_DATE
        )
        df = pipeline.load_candles()
        df = pipeline.clean_data(df)
        self.df_ind = pipeline.calculate_indicators(df)

        # Выбираем признаки
        desired_features = ['close', 'RSI_14', 'EMA_20', 'EMA_50', 'MACD', 'ADX_14', 'BB_High', 'BB_Low', 'OBV']
        self.features = [f for f in desired_features if f in self.df_ind.columns]
        print("Используемые признаки для модели:", self.features)
        self.scaler = MinMaxScaler()
        self.scaled_data = self.scaler.fit_transform(self.df_ind[self.features])

        # Формируем последовательности
        X, y = [], []
        for i in range(self.LOOKBACK, len(self.scaled_data) - self.N_FORECAST + 1):
            X.append(self.scaled_data[i - self.LOOKBACK:i])
            y.append(self.scaled_data[i:i + self.N_FORECAST, 0])  # прогнозируем Close
        self.X = np.array(X)
        self.y = np.array(y)
        print(self.df_ind.columns.tolist())

    def make_model(self):
        self.model = Sequential()
        self.model.add(LSTM(64, input_shape=(self.LOOKBACK, self.X.shape[2]), return_sequences=False))
        self.model.add(Dropout(0.2))
        self.model.add(Dense(self.N_FORECAST))
        self.model.compile(optimizer='adam', loss='mse')

    def learn_model(self, epochs=50, batch_size=32):
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=10,  # ждать 10 эпох улучшения
            restore_best_weights=True
        )

        if self.model is None:
            raise ValueError("Сначала создайте модель методом make_model()")
        # В методе learn_model
        self.model.fit(
            self.X,
            self.y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            verbose=0,  # скрываем стандартный прогресс
            callbacks=[TQDMProgressCallback(), early_stop]
        )


    def predict(self):
        if self.model is None:
            raise ValueError("Сначала обучите модель методом learn_model()")
        last_sequence = self.scaled_data[-self.LOOKBACK:]
        predicted_scaled = self.model.predict(last_sequence.reshape(1, self.LOOKBACK, self.X.shape[2]))
        predicted = self.scaler.inverse_transform(
            np.concatenate([predicted_scaled.T, np.zeros((self.N_FORECAST, len(self.features) - 1))], axis=1)
        )[:, 0]
        print(f"Прогноз цены {self.NAME} на следующие {self.N_FORECAST} дней:", predicted)
        return predicted

    def plot_forecast(self, forecast=None):
        """
        Рисует график исторических данных и прогноза модели с возможностью прокрутки и масштабирования.

        forecast: массив прогнозных цен, размер N_FORECAST
        """
        if self.df_ind is None:
            raise ValueError("Сначала загрузите данные методом download_data()")

        # Берём даты
        if 'date' in self.df_ind.columns:
            dates = pd.to_datetime(self.df_ind['date'])
        else:
            dates = pd.to_datetime(self.df_ind.index)

        close_prices = self.df_ind['close'].values

        fig = go.Figure()

        # --- История ---
        fig.add_trace(go.Scatter(
            x=dates,
            y=close_prices,
            mode='lines',
            name='Исторические данные',
            line=dict(color='gray')
        ))

        # --- Прогноз ---
        if forecast is not None:
            last_date = dates[-1]
            forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=len(forecast), freq='D')
            fig.add_trace(go.Scatter(
                x=forecast_dates,
                y=forecast,
                mode='lines+markers',
                name='Прогноз модели',
                line=dict(color='purple', width=3),
                marker=dict(size=6)
            ))

        # --- Добавляем возможность прокрутки ---
        fig.update_layout(
            title=f"Прогноз цены {self.NAME} на {self.N_FORECAST} дней",
            xaxis_title="Дата",
            yaxis_title="Цена Close",
            template="plotly_white",
            legend=dict(x=0.02, y=0.98),
            xaxis=dict(
                rangeslider=dict(visible=True),  # полоска прокрутки внизу
                type="date"
            )
        )

        fig.show()
