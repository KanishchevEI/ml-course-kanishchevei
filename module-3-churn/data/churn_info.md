# Датасет Telco Customer Churn — описание

**Источник:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
**Зеркало загрузки:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
**Файл:** `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Структура
- Строк: 7043
- Столбцов: 21 (customerID + 19 признаков + целевая `Churn`)
- Числовых признаков: 4 (SeniorCitizen, tenure, MonthlyCharges, TotalCharges)
- Категориальных признаков: 15 (16, если считать SeniorCitizen категориальным)
- Пропусков: 11 — только TotalCharges (0,16 %)

## Распределение классов
- No (остался): 5174 (73.46 %)
- Yes (ушёл): 1869 (26.54 %)

## Столбцы
| Столбец | Тип | Пропуски | Уникальных |
|---------|-----|----------|------------|
| `customerID` | str | 0 | 7043 |
| `gender` | str | 0 | 2 |
| `SeniorCitizen` | int64 | 0 | 2 |
| `Partner` | str | 0 | 2 |
| `Dependents` | str | 0 | 2 |
| `tenure` | int64 | 0 | 73 |
| `PhoneService` | str | 0 | 2 |
| `MultipleLines` | str | 0 | 3 |
| `InternetService` | str | 0 | 3 |
| `OnlineSecurity` | str | 0 | 3 |
| `OnlineBackup` | str | 0 | 3 |
| `DeviceProtection` | str | 0 | 3 |
| `TechSupport` | str | 0 | 3 |
| `StreamingTV` | str | 0 | 3 |
| `StreamingMovies` | str | 0 | 3 |
| `Contract` | str | 0 | 3 |
| `PaperlessBilling` | str | 0 | 2 |
| `PaymentMethod` | str | 0 | 4 |
| `MonthlyCharges` | float64 | 0 | 1585 |
| `TotalCharges` | str | 11 | 6531 |
| `Churn` | str | 0 | 2 |

## Единицы измерения
- `tenure` — число месяцев с компанией;
- `MonthlyCharges` — ежемесячная плата, доллары США;
- `TotalCharges` — суммарные начисления за всё время, доллары США.
