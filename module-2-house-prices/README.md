# Модуль 2. Предобработка данных и регрессия (House Prices)

Отчёт по практическому заданию: предсказание цены продажи дома по датасету House Prices
(Advanced Regression Techniques, Ames Housing). В train 1460 объектов, в test 1459.

Студент: Канищев Егор И., группа АСОиУбз-23-1
Преподаватель: Михайлова О. В.
Отчёт: notebook.ipynb, 14 разделов

## Результаты

Отложенная выборка 20% от train (292 объекта), цель в логарифмической шкале.

| Модель | RMSE (log) | MAE (log) | R2 (log) | R2 в долларах | RMSE, $ | MAE, $ | MAPE, % | Время, с |
|---|---|---|---|---|---|---|---|---|
| Linear Regression | 0.1332 | 0.0922 | 0.8947 | 0.9084 | 22 497 | 15 710 | 9.43 | 0.035 |
| Ridge (alpha = 316.2) | 0.1242 | 0.0864 | 0.9085 | 0.9178 | 21 304 | 14 937 | 8.99 | 0.215 |
| Lasso (alpha = 0.003162) | 0.1137 | 0.0799 | 0.9233 | 0.9321 | 19 361 | 13 699 | 8.22 | 6.676 |
| ElasticNet (alpha = 0.01, rho = 0.3) | 0.1139 | 0.0800 | 0.9230 | 0.9317 | 19 429 | 13 735 | 8.24 | 20.237 |
| Random Forest (300 деревьев) | 0.1409 | 0.0902 | 0.8822 | 0.9131 | 21 908 | 15 091 | 9.58 | 0.336 |

Лучшая модель — Lasso: R2 = 0.9233 в логарифмической шкале (порог задания 0.85 перекрыт),
RMSE около $19 361, MAPE 8.2%. Lasso обнулил 157 из 256 признаков, значимыми остались 99.

Воспроизводимость: random_state = 42, StandardScaler обучается только на train-части,
гиперпараметры подбираются GridSearchCV с KFold(5) внутри train.

## Графики

| Файл | Что показывает |
|---|---|
| 01_target_distribution.png | Распределение SalePrice до и после log1p, QQ-plot |
| 02_correlation_heatmap.png | Корреляции топ-15 числовых признаков с целевой |
| 03_missing_values.png | Пропуски по 19 столбцам |
| 04_overallqual_boxplot.png | Цена и площадь по уровням OverallQual |
| 05_grlivarea_outliers.png | GrLivArea против SalePrice, выбросы по IQR и по предметной области |
| 06_cv_comparison.png | Сравнение моделей по кросс-валидации |
| 07_predictions_scatter.png | Предсказание против факта (доллары и лог-шкала) |
| 08_residuals.png | Анализ остатков, четыре панели |
| 09_coefficients.png | Топ-10 коэффициентов Lasso |
| 10_feature_selection.png | Сколько признаков оставляет каждая форма регуляризации |

## Как воспользоваться моделью

```python
import json, joblib, numpy as np, pandas as pd, requests
from io import BytesIO

BASE_URL = ("https://raw.githubusercontent.com/KanishchevEI/ml-course-kanishchev/"
            "main/module-2-house-prices")

model  = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl", timeout=10).content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl", timeout=10).content))
feats  = requests.get(f"{BASE_URL}/models/feature_cols.json", timeout=10).json()

def predict_price(house):
    row = {c: 0.0 for c in feats}
    row.update({k: float(v) for k, v in house.items() if k in row})
    X = pd.DataFrame([row], columns=feats)
    return float(np.expm1(model.predict(scaler.transform(X))[0]))

print(predict_price({'OverallQual': 8, 'GrLivArea': 2200}))
```

Полная версия функции, которая заполняет недостающие признаки медианами train,
находится в разделе 9 ноутбука.

## Структура

```
module-2-house-prices/
├── README.md
├── notebook.ipynb                 отчёт, 14 разделов, выполнен
├── requirements.txt
├── data/
│   ├── train.csv                  1460 x 81
│   ├── test.csv                   1459 x 80
│   ├── data_description.txt       официальное описание признаков с Kaggle
│   └── house_prices_info.md       описание датасета
├── models/
│   ├── best_model.pkl             Lasso, лучшая модель
│   ├── lr_model.pkl               LinearRegression
│   ├── ridge_model.pkl            Ridge
│   ├── lasso_model.pkl            Lasso
│   ├── enet_model.pkl             ElasticNet
│   ├── rf_model.pkl               RandomForestRegressor, 300 деревьев
│   ├── scaler.pkl                 StandardScaler
│   ├── preprocessor.pkl           scaler, признаки, медианы, словари кодирования
│   ├── feature_cols.json          256 признаков в порядке обучения
│   └── metrics.json               метрики, время, гиперпараметры, версии библиотек
└── examples/                      10 графиков
```

## Как воспроизвести

```bash
cd module-2-house-prices
python -m pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace notebook.ipynb
```

Повторный запуск пересоздаёт описание данных, все файлы в models/ и графики в examples/.
Полный прогон занимает около минуты, основное время уходит на GridSearchCV для ElasticNet
(25 комбинаций на 5 фолдов).

## Откуда данные

Kaggle требует авторизации, поэтому файлы взяты с публичного зеркала
(репозиторий ajhetherington/kaggle_housing) — это те же файлы соревнования. Проверено:
train 1460 x 81, test 1459 x 80, столбцы SalePrice, GrLivArea и OverallQual на месте,
асимметрия SalePrice 1.88, что совпадает с ожидаемой по методичке.

## Ключевые решения

1. Пропуски разделены на три группы по смыслу: 15 категориальных, где NaN означает отсутствие
   объекта (заполнены значением None), 9 числовых, где NaN означает нулевую площадь,
   LotFrontage заполнен медианой по району, остатки — модой или медианой train.
2. Целевая переменная прологарифмирована через log1p: асимметрия снизилась с 1.88 до 0.12.
3. Из выбросов удалены только две предметные аномалии (площадь больше 4000 кв. футов при цене
   ниже $300 тыс.); 31 выброс по правилу IQR оставлен осознанно.
4. Добавлено 15 признаков, из них OverallQual_TotalSF оказался самым важным в модели,
   а TotalSF объединил три коррелированных столбца площади, которые Lasso затем обнулил.
5. Кодирование: 21 порядковый признак закодирован вручную по шкале качества, 23 номинальных —
   one-hot; итого 256 признаков из 79 исходных.
6. Регуляризация работает: Lasso и ElasticNet (R2 0.923) заметно лучше обычной линейной
   регрессии (0.895).

## Источники

Список из 11 источников приведён в разделе 13 ноутбука (Geron, McKinney, ISLR,
статья De Cock 2011, документация scikit-learn и pandas, статьи Tibshirani 1996
и Zou & Hastie 2005).
