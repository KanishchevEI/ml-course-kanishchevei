# Модуль 3. Ансамблевые методы (Customer Churn)

Отчёт по практическому заданию: прогнозирование оттока клиентов телеком-компании
ансамблевыми методами (Random Forest, XGBoost, LightGBM, CatBoost) с подбором
гиперпараметров через Optuna и интерпретацией через SHAP.

Студент: Канищев Егор И., группа АСОиУбз-23-1
Преподаватель: Михайлова О. В.

## Данные

| Параметр | Значение |
|----------|----------|
| Датасет | Telco Customer Churn (IBM Sample Data Sets) |
| Файл | data/WA_Fn-UseC_-Telco-Customer-Churn.csv |
| Источник | Kaggle, датасет blastchar/telco-customer-churn |
| Размер | 7043 строки, 21 столбец (19 признаков, customerID и Churn) |
| Классы | No — 5174 (73.46%), Yes — 1869 (26.54%) |
| Пропуски | 11 в TotalCharges (0.16%), заполнены медианой |

Kaggle требует авторизации, поэтому файл скачан с публичного зеркала IBM на GitHub;
размерность и состав столбцов проверены (customerID, tenure, MonthlyCharges, Churn на месте).
Подробное описание — в data/churn_info.md.

## Результаты

Отложенная выборка 1409 объектов (20%), порог 0.5, random_state=42.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | Время, с |
|--------|----------|-----------|--------|-----|---------|----------|
| Random Forest | 0.7615 | 0.5356 | 0.7647 | 0.6300 | 0.8393 | 0.41 |
| XGBoost | 0.7615 | 0.5386 | 0.7086 | 0.6120 | 0.8267 | 0.25 |
| LightGBM | 0.7601 | 0.5344 | 0.7487 | 0.6236 | 0.8379 | 0.11 |
| CatBoost | 0.7551 | 0.5289 | 0.7086 | 0.6057 | 0.8330 | 0.84 |
| LightGBM после Optuna | 0.7438 | 0.5111 | 0.7995 | 0.6236 | 0.8460 | 0.06 |

Optuna: 30 триалов TPE, 5-фолдовая кросс-валидация на train, 18 секунд; лучший CV ROC-AUC
0.8488, прирост на тесте +0.0081 относительно базового LightGBM. Лучшая модель — LightGBM
после Optuna, ROC-AUC 0.8460 (требование 0.82 выполнено).

Лучшие параметры: n_estimators=250, num_leaves=100, max_depth=3, learning_rate=0.0228,
subsample=0.532, colsample_bytree=0.745, min_child_samples=25, reg_alpha=0.1161,
reg_lambda=0.2501.

## Выводы

1. Среди базовых моделей лучшим оказался Random Forest (AUC 0.8393, F1 0.6300): на этом
   наборе bagging не уступает бустингу. LightGBM выбран для тюнинга из-за скорости и после
   Optuna обошёл Random Forest по AUC (0.8460).
2. Главные предикторы оттока по SHAP: Contract, tenure, MonthlyCharges, OnlineSecurity,
   TechSupport.
3. Помесячный контракт даёт 42.7% оттока против 11.3% у годового и 2.8% у двухлетнего.
4. Первые шесть месяцев — зона риска: 52.9% оттока против 19.5% у остальных клиентов.
5. Fiber optic — 41.9% оттока, DSL — 19.0%, без интернета — 7.4%.
6. Без TechSupport уходит 41.6% клиентов, с ним — 15.2%; для OnlineSecurity аналогично
   41.8% против 14.6%.

## Структура

```
module-3-churn/
├── README.md
├── notebook.ipynb             отчёт, 14 разделов, выполнен целиком
├── requirements.txt
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── churn_info.md
├── models/
│   ├── best_model.pkl         LightGBM после Optuna
│   ├── rf_model.pkl, xgb_model.pkl, lgbm_model.pkl, cat_model.pkl
│   ├── scaler.pkl, label_encoders.pkl
│   ├── feature_cols.json      23 признака в порядке обучения
│   └── metrics.json           метрики, время, параметры Optuna, статистика для выводов
└── examples/                  16 графиков
    ├── eda_01_target.png … eda_07_missing.png    7 графиков разведочного анализа
    ├── confusion_matrix.png, roc_curves.png
    ├── feature_importance.png
    ├── optuna_history.png, roc_baseline_vs_optuna.png
    └── shap_summary.png, shap_bar.png, shap_waterfall.png, shap_dependence.png
```

## Запуск

```bash
cd module-3-churn
python -m pip install -r requirements.txt
python -m nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбук выполняется целиком примерно за 45 секунд, из них Optuna занимает около 20 секунд.

## Загрузка модели из репозитория

В разделе 12 ноутбук загружает модель по прямой ссылке на файл в репозитории GitHub
(raw.githubusercontent.com/KanishchevEI/ml-course-kanishchev/main/module-3-churn/models).
Затем проверяется, что предсказания загруженной модели совпадают с локальной через assert.
