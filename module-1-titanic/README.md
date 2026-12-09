# Модуль 1. Titanic: EDA и бинарная классификация

Отчёт по практическому заданию: полный цикл ML-проекта на датасете Titanic — от разведочного
анализа и обработки пропусков до обучения моделей, интерпретации и функции предсказания.

Студент: Канищев Егор И., группа АСОиУбз-23-1
Дисциплина: машинное обучение и ИИ, модуль 1
Дисциплина ведётся: Михайлова О. В.
Датасет: Titanic — Machine Learning from Disaster (Kaggle)
Отчёт: notebook.ipynb, 14 разделов

## Результаты

Метрики на отложенной выборке: 20% от train, 179 пассажиров, random_state=42, stratify по классу.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |
|--------|----------|-----------|--------|-----|---------|
| Logistic Regression | 0.8045 | 0.7833 | 0.6812 | 0.7287 | 0.8486 |
| Decision Tree | 0.7821 | 0.7419 | 0.6667 | 0.7023 | 0.8132 |

Время обучения: 0.0041 с у логистической регрессии и 0.0023 с у дерева. Обе модели превысили
целевой порог ROC-AUC 0.80, лучшая по AUC — логистическая регрессия.

## Что сделано

Разведочный анализ: структура данных, пропуски, распределения, корреляции и выживаемость
по группам; 11 графиков сохранены в examples/.

Пропуски: возраст заполнен медианой по сочетанию класса билета и пола, порт посадки — модой,
столбец Cabin удалён, единственный пропуск в Fare в тестовой части заполнен медианой train.

Признаки: добавлены Family_Size (SibSp + Parch + 1), Is_Alone и Age_Group; пол закодирован
LabelEncoder, порт посадки — one-hot.

Модели: логистическая регрессия со StandardScaler и решающее дерево с max_depth=5. Для обеих
посчитаны accuracy, precision, recall, F1, ROC-AUC, матрицы ошибок и ROC-кривые.

Реализована функция predict_passenger() с шестью демонстрационными примерами. Модели,
scaler и список признаков сохранены в models/, туда же записаны метрики.

## Структура

```text
module-1-titanic/
├── README.md
├── notebook.ipynb              отчёт, 14 разделов
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── titanic_info.md         описание датасета
├── models/
│   ├── lr_model.pkl
│   ├── dt_model.pkl
│   ├── scaler.pkl
│   ├── le_sex.pkl
│   ├── feature_cols.json
│   └── metrics.json
├── examples/                   11 графиков
└── requirements.txt
```

## Как воспользоваться моделью

```python
import json
import joblib
import pandas as pd

model = joblib.load('models/lr_model.pkl')
scaler = joblib.load('models/scaler.pkl')
le_sex = joblib.load('models/le_sex.pkl')
feature_cols = json.load(open('models/feature_cols.json', encoding='utf-8'))

row = pd.DataFrame([{'Pclass': 1, 'Sex_Encoded': int(le_sex.transform(['female'])[0]),
                     'Age': 25, 'SibSp': 1, 'Parch': 0, 'Fare': 100.0,
                     'Family_Size': 2, 'Is_Alone': 0,
                     'Embarked_Q': 0, 'Embarked_S': 0}])[feature_cols]
print(model.predict(scaler.transform(row))[0],
      model.predict_proba(scaler.transform(row))[0, 1])
```

## Запуск ноутбука

```bash
cd module-1-titanic
python -m nbconvert --to notebook --execute --inplace notebook.ipynb
```

Ноутбук рассчитан на запуск из папки модуля: пути к данным относительные.

## Графики

| Файл | Содержание |
|---|---|
| 01_target_distribution.png | Распределение целевой переменной |
| 02_age_distribution.png | Возраст с разделением по выживаемости |
| 03_age_by_class.png | Boxplot возраста по классу и выживаемости |
| 04_correlation_heatmap.png | Корреляционная матрица |
| 05_survival_rates.png | Выживаемость по полу, классу и порту |
| 06_missing_values.png | Доля пропусков по столбцам |
| eda_plots.png | Сводная панель 2x3 |
| 07_lr_coefficients.png | Коэффициенты логистической регрессии |
| 08_dt_importance.png | Важность признаков дерева |
| confusion_matrices.png | Матрицы ошибок обеих моделей |
| roc_curves.png | ROC-кривые обеих моделей |

## Примечания

Модели обучены с random_state=42; метрики воспроизводятся при тех же версиях библиотек,
версии зафиксированы в models/metrics.json.
