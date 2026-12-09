# Описание датасета House Prices — Advanced Regression Techniques

**Источник:** https://www.kaggle.com/c/house-prices-advanced-regression-techniques  
**Зеркало, с которого взяты файлы:** https://github.com/ajhetherington/kaggle_housing  
**Оригинальный источник данных:** Ames Housing Dataset (D. De Cock, 2011)

## Структура

- train.csv: **1460** строк x **81** столбцов
- test.csv: **1459** строк x **80** столбцов
- Признаков: 79 (+ `Id` + целевая `SalePrice`)
- Числовых столбцов: 38 (включая `Id` и `SalePrice`; признаков из них — 36)
- Столбцов с пропусками (train): 19
- Тип задачи: регрессия
- Целевая переменная: `SalePrice` (цена продажи, доллары США)

## Статистика целевой переменной

| Статистика | Значение |
|---|---|
| Среднее | $180,921.20 |
| Медиана | $163,000.00 |
| Стандартное отклонение | $79,442.50 |
| Минимум | $34,900.00 |
| Максимум | $755,000.00 |
| Асимметрия (skew) | 1.8829 |
| Эксцесс (kurtosis) | 6.5363 |
| Асимметрия после np.log1p | 0.1213 |

## Пропуски по столбцам

| Столбец | Пропусков | Доля, % | Тип данных |
|---|---|---|---|
| `PoolQC` | 1453 | 99.52 | str |
| `MiscFeature` | 1406 | 96.30 | str |
| `Alley` | 1369 | 93.77 | str |
| `Fence` | 1179 | 80.75 | str |
| `MasVnrType` | 872 | 59.73 | str |
| `FireplaceQu` | 690 | 47.26 | str |
| `LotFrontage` | 259 | 17.74 | float64 |
| `GarageType` | 81 | 5.55 | str |
| `GarageYrBlt` | 81 | 5.55 | float64 |
| `GarageFinish` | 81 | 5.55 | str |
| `GarageQual` | 81 | 5.55 | str |
| `GarageCond` | 81 | 5.55 | str |
| `BsmtExposure` | 38 | 2.60 | str |
| `BsmtFinType2` | 38 | 2.60 | str |
| `BsmtQual` | 37 | 2.53 | str |
| `BsmtCond` | 37 | 2.53 | str |
| `BsmtFinType1` | 37 | 2.53 | str |
| `MasVnrArea` | 8 | 0.55 | float64 |
| `Electrical` | 1 | 0.07 | str |

## Ключевые признаки

| Столбец | Описание |
|---|---|
| `OverallQual` | Общее качество отделки и материалов, 1–10 |
| `GrLivArea` | Жилая площадь над землёй, кв. футов |
| `TotalBsmtSF` | Площадь подвала, кв. футов |
| `Neighborhood` | Район в пределах Ames |
| `YearBuilt` / `YearRemodAdd` | Год постройки / год ремонта |
| `GarageCars` / `GarageArea` | Гараж: машины / площадь |
| `PoolQC` | Качество бассейна; NaN = бассейна нет |

Полное описание всех 79 признаков: `data/data_description.txt` (официальный файл Kaggle).