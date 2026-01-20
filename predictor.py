from src.data.model import LSTMForecastModel

# if __name__ == "__main__":
#     from src.data.moex_pipeline import MOEXDataPipeline
#
#     pipeline = MOEXDataPipeline(
#         security="SBER",
#         start="2022-03-01",
#         end="2026-01-01"
#     )
#
#     df = pipeline.load_candles()
#     df = pipeline.clean_data(df)
#     df_ind = pipeline.calculate_indicators(df)
#
#     # html_path = pipeline.plot_indicators_interactive(df_ind)
#     html_path = pipeline.plot_trading_interactive(df_ind)
#     print("Interactive indicators saved to:", html_path)
#     print(df.head())


if __name__ == "__main__":
    aksios = ["OZON", "YDEX"]
    for aksio in aksios:
        # Создаём объект модели
        lstm_model = LSTMForecastModel(name=aksio, N_FORECAST=60, LOOKBACK=720, END_DATE="2026-01-01")
        # Подтягиваем и готовим данные
        lstm_model.download_data()
        # Создаём LSTM модель
        lstm_model.make_model()
        # Обучаем
        lstm_model.learn_model(epochs=200, batch_size=32)
        # Делаем прогноз
        forecast = lstm_model.predict()

        lstm_model.plot_forecast(forecast)

