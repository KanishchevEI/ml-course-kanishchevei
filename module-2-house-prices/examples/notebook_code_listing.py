# module-2-house-prices — полный код ноутбука (Jupytext, разделители # %%).
# Модуль 2: предобработка данных и регрессия на датасете House Prices.
# Автор: Канищев Егор И., группа АСОиУбз-23-1.
# Файл сгенерирован автоматически из notebook.ipynb.

# %%
# %%
# ============================================================
# ШАГ 1. ИМПОРТ БИБЛИОТЕК И НАСТРОЙКА ОКРУЖЕНИЯ
# ============================================================

import io              # работа с файлами в явной кодировке utf-8
import os              # создание папок models/, examples/
import json            # сохранение метаданных (feature_cols.json, metrics.json)
import time            # замер времени обучения моделей
import warnings        # отключаем шум предупреждений в отчёте

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# --- Модели и инструменты scikit-learn ---
from sklearn.model_selection import (train_test_split, KFold, cross_validate,
                                     GridSearchCV)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import joblib          # сохранение/загрузка моделей (лучше pickle для sklearn)
import sklearn

# --- Настройки отображения ---
%matplotlib inline
pd.set_option('display.max_columns', 120)
pd.set_option('display.width', 200)
plt.rcParams['figure.dpi'] = 110
plt.rcParams['axes.grid'] = True
sns.set_theme(style='whitegrid', palette='viridis')

# Единая точка воспроизводимости: все random_state берём отсюда
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
warnings.filterwarnings('ignore')   # в учебном отчёте шум не нужен

# Рабочие папки модуля
os.makedirs('models', exist_ok=True)
os.makedirs('examples', exist_ok=True)

import sys
import scipy

print('=== ВЕРСИИ БИБЛИОТЕК ===')
print(f'python        : {sys.version.split()[0]}')
print(f'pandas        : {pd.__version__}')
print(f'numpy         : {np.__version__}')
print(f'scikit-learn  : {sklearn.__version__}')
print(f'matplotlib    : {matplotlib.__version__}')
print(f'seaborn       : {sns.__version__}')
print(f'joblib        : {joblib.__version__}')
print(f'scipy         : {scipy.__version__}')
print(f'RANDOM_STATE  : {RANDOM_STATE}')

# --- читаемость графиков: крупные подписи, запас по краям ---
plt.rcParams.update({
    'figure.dpi': 120,
    'savefig.dpi': 160,
    'savefig.bbox': 'tight',
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
})

# %%
# %%
# ============================================================
# 4.1. ЗАГРУЗКА ДАННЫХ И ПЕРВИЧНЫЙ ОСМОТР
# ============================================================

# Читаем оба CSV: пути относительные, ноутбук лежит в module-2-house-prices/
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

# Обязательная проверка размерности из задания: (1460, 81) и (1459, 80)
print('=== РАЗМЕРНОСТЬ ДАТАСЕТА ===')
print(f'train.csv: {train_df.shape[0]} строк x {train_df.shape[1]} столбцов')
print(f'test.csv : {test_df.shape[0]} строк x {test_df.shape[1]} столбцов')

# Проверяем наличие целевой переменной и двух ключевых признаков
required = ['SalePrice', 'GrLivArea', 'OverallQual']
print('\n=== ПРОВЕРКА ОБЯЗАТЕЛЬНЫХ СТОЛБЦОВ ===')
for col in required:
    flag = 'есть' if col in train_df.columns else 'НЕТ'
    print(f'  {col:<12} в train: {flag}, в test: {"есть" if col in test_df.columns else "НЕТ"}')

# Столбец SalePrice обязан быть только в train (иначе это утечка целевой)
assert 'SalePrice' in train_df.columns, 'В train нет целевой переменной!'
assert 'SalePrice' not in test_df.columns, 'В test есть SalePrice — проверьте файлы!'
print('\nВсе проверки пройдены: структура файлов соответствует соревнованию Kaggle.')

# %%
# %%
# ============================================================
# 4.2. СТРУКТУРА: ПЕРВЫЕ СТРОКИ, ТИПЫ, СТАТИСТИКА
# ============================================================

# Первые 5 строк — визуальный контроль структуры таблицы
print('=== ПЕРВЫЕ 5 СТРОК TRAIN ===')
display(train_df.head())

# info(): типы данных и число непустых значений (сразу видно, где пропуски)
print('\n=== ТИПЫ ДАННЫХ (df.info) ===')
train_df.info()

# Сколько столбцов каждого типа — полезно для планирования кодирования
print('\n=== РАСПРЕДЕЛЕНИЕ СТОЛБЦОВ ПО ТИПАМ ===')
print(train_df.dtypes.value_counts().to_string())

# Статистика по ключевым числовым признакам (ищем выбросы: max >> 75%)
print('\n=== СТАТИСТИКА КЛЮЧЕВЫХ ЧИСЛОВЫХ ПРИЗНАКОВ ===')
key_cols = ['SalePrice', 'GrLivArea', 'TotalBsmtSF', 'LotArea',
            'OverallQual', 'YearBuilt', 'GarageCars', 'TotRmsAbvGrd']
display(train_df[key_cols].describe().T.round(2))

# %%
# %%
# ============================================================
# 4.3. СТАТИСТИКА ЦЕЛЕВОЙ ПЕРЕМЕННОЙ И ПРОПУСКОВ
# ============================================================

# Считаем статистики целевой переменной — они нужны для раздела «Описание данных»
sp = train_df['SalePrice']
target_stats = {
    'mean':   float(sp.mean()),
    'median': float(sp.median()),
    'std':    float(sp.std()),
    'min':    float(sp.min()),
    'max':    float(sp.max()),
    'skew':   float(sp.skew()),
    'kurt':   float(sp.kurtosis()),
}
print('=== СТАТИСТИКА SalePrice ===')
for k, v in target_stats.items():
    print(f'  {k:<7}: {v:>14,.2f}')

# Асимметрия после log1p — проверяем, что преобразование действительно помогает
skew_log = float(np.log1p(sp).skew())
print(f'\n  skew после np.log1p: {skew_log:.4f}  (было {target_stats["skew"]:.4f})')

# Пропуски: считаем количество и долю по каждому столбцу train
missing = train_df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
missing_pct = (missing / len(train_df) * 100).round(2)

# Таблица «столбец — сколько пропусков — доля в процентах»
missing_tbl = pd.DataFrame({
    'Пропусков, шт': missing,
    'Доля, %': missing_pct,
    'Тип данных': train_df[missing.index].dtypes.astype(str),
})
print(f'\n=== ПРОПУСКИ: {len(missing_tbl)} СТОЛБЦОВ ИЗ {train_df.shape[1]} ===')
display(missing_tbl)

# Проверяем, что в test пропуски есть в тех же столбцах (важно для общей предобработки)
missing_test = set(test_df.columns[test_df.isnull().any()])
print(f'Столбцов с пропусками в test: {len(missing_test)}')
print(f'Столбцы, где пропуски только в test: {sorted(missing_test - set(missing_tbl.index))}')

# %%
# %%
# ============================================================
# 4.4. ФОРМИРУЕМ ФАЙЛ ОПИСАНИЯ ДАТАСЕТА data/house_prices_info.md
# ============================================================

# Собираем markdown-файл из фактически посчитанных значений (а не из «примерных»)
n_num = len(train_df.select_dtypes(include=[np.number]).columns)

lines = []
lines.append('# Описание датасета House Prices — Advanced Regression Techniques\n')
lines.append('**Источник:** https://www.kaggle.com/c/house-prices-advanced-regression-techniques  ')
lines.append('**Зеркало, с которого взяты файлы:** '
             'https://github.com/ajhetherington/kaggle_housing  ')
lines.append('**Оригинальный источник данных:** Ames Housing Dataset (D. De Cock, 2011)\n')
lines.append('## Структура\n')
lines.append(f'- train.csv: **{train_df.shape[0]}** строк x **{train_df.shape[1]}** столбцов')
lines.append(f'- test.csv: **{test_df.shape[0]}** строк x **{test_df.shape[1]}** столбцов')
lines.append('- Признаков: 79 (+ `Id` + целевая `SalePrice`)')
lines.append(f'- Числовых столбцов: {n_num} (включая `Id` и `SalePrice`; признаков из них — {n_num - 2})')
lines.append(f'- Столбцов с пропусками (train): {len(train_df.columns[train_df.isnull().any()])}')
lines.append('- Тип задачи: регрессия')
lines.append('- Целевая переменная: `SalePrice` (цена продажи, доллары США)\n')
lines.append('## Статистика целевой переменной\n')
lines.append('| Статистика | Значение |')
lines.append('|---|---|')
lines.append(f'| Среднее | ${target_stats["mean"]:,.2f} |')
lines.append(f'| Медиана | ${target_stats["median"]:,.2f} |')
lines.append(f'| Стандартное отклонение | ${target_stats["std"]:,.2f} |')
lines.append(f'| Минимум | ${target_stats["min"]:,.2f} |')
lines.append(f'| Максимум | ${target_stats["max"]:,.2f} |')
lines.append(f'| Асимметрия (skew) | {target_stats["skew"]:.4f} |')
lines.append(f'| Эксцесс (kurtosis) | {target_stats["kurt"]:.4f} |')
lines.append(f'| Асимметрия после np.log1p | {skew_log:.4f} |\n')
lines.append('## Пропуски по столбцам\n')
lines.append('| Столбец | Пропусков | Доля, % | Тип данных |')
lines.append('|---|---|---|---|')
for col, cnt in missing.items():
    lines.append(f'| `{col}` | {int(cnt)} | {missing_pct[col]:.2f} | {train_df[col].dtype} |')
lines.append('')
lines.append('## Ключевые признаки\n')
lines.append('| Столбец | Описание |')
lines.append('|---|---|')
lines.append('| `OverallQual` | Общее качество отделки и материалов, 1–10 |')
lines.append('| `GrLivArea` | Жилая площадь над землёй, кв. футов |')
lines.append('| `TotalBsmtSF` | Площадь подвала, кв. футов |')
lines.append('| `Neighborhood` | Район в пределах Ames |')
lines.append('| `YearBuilt` / `YearRemodAdd` | Год постройки / год ремонта |')
lines.append('| `GarageCars` / `GarageArea` | Гараж: машины / площадь |')
lines.append('| `PoolQC` | Качество бассейна; NaN = бассейна нет |')
lines.append('')
lines.append('Полное описание всех 79 признаков: `data/data_description.txt` (официальный файл Kaggle).')

# Пишем файл в кодировке utf-8, чтобы кириллица не сломалась
with io.open('data/house_prices_info.md', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))

print('Создан файл data/house_prices_info.md')
print(f'Размер: {os.path.getsize("data/house_prices_info.md")} байт')

# %%
# %%
# ============================================================
# 5.1. ГРАФИК 1: РАСПРЕДЕЛЕНИЕ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))

# --- Панель 1: исходный SalePrice, скошен вправо ---
sns.histplot(train_df['SalePrice'], kde=True, bins=50, color='#4c72b0', ax=axes[0])
axes[0].axvline(train_df['SalePrice'].mean(), color='red', ls='--', lw=1.4,
                label=f'среднее = ${train_df["SalePrice"].mean():,.0f}')
axes[0].axvline(train_df['SalePrice'].median(), color='green', ls='--', lw=1.4,
                label=f'медиана = ${train_df["SalePrice"].median():,.0f}')
axes[0].set_title(f'SalePrice: skew = {train_df["SalePrice"].skew():.2f}')
axes[0].set_xlabel('Цена продажи, $')
axes[0].set_ylabel('Количество домов')
axes[0].legend(fontsize=8)

# --- Панель 2: после np.log1p — распределение почти нормальное ---
sp_log_eda = np.log1p(train_df['SalePrice'])
sns.histplot(sp_log_eda, kde=True, bins=50, color='#55a868', ax=axes[1])
axes[1].set_title(f'log1p(SalePrice): skew = {sp_log_eda.skew():.2f}')
axes[1].set_xlabel('log(1 + цена)')
axes[1].set_ylabel('Количество домов')

# --- Панель 3: QQ-plot — проверка нормальности после логарифмирования ---
stats.probplot(sp_log_eda, dist='norm', plot=axes[2])
axes[2].get_lines()[0].set_markerfacecolor('#55a868')
axes[2].get_lines()[0].set_markersize(3)
axes[2].set_title('QQ-plot log1p(SalePrice)')
axes[2].set_xlabel('Теоретические квантили')
axes[2].set_ylabel('Наблюдаемые квантили')

fig.suptitle('Рисунок 1 — Распределение целевой переменной до и после логарифмирования',
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('examples/01_target_distribution.png', dpi=160, bbox_inches='tight')
plt.show()

# Числовая проверка: асимметрия до и после
print(f'skew(SalePrice)        = {train_df["SalePrice"].skew():.4f}')
print(f'skew(log1p(SalePrice)) = {sp_log_eda.skew():.4f}')

# %%
# %%
# ============================================================
# 5.2. ГРАФИК 2: КОРРЕЛЯЦИИ ЧИСЛОВЫХ ПРИЗНАКОВ С ЦЕЛЕВОЙ
# ============================================================

# Берём только числовые столбцы — корреляция Пирсона определена только для них
num_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
corr_matrix = train_df[num_cols].corr()

# Отбираем 15 признаков с максимальной |корреляцией| с SalePrice
top_corr = (corr_matrix['SalePrice'].drop('SalePrice').abs()
            .sort_values(ascending=False).head(15).index.tolist())

plt.figure(figsize=(12, 10))
sns.heatmap(train_df[top_corr + ['SalePrice']].corr(),
            annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True,
            linewidths=.5, cbar_kws={'shrink': .75}, annot_kws={'size': 8})
plt.title('Рисунок 2 — Корреляционная матрица: топ-15 числовых признаков и SalePrice')
plt.tight_layout()
plt.savefig('examples/02_correlation_heatmap.png', dpi=160, bbox_inches='tight')
plt.show()

# Табличный вывод топ-10 корреляций для текста отчёта
corr_target = corr_matrix['SalePrice'].drop('SalePrice').sort_values(ascending=False)
print('=== ТОП-10 ПОЛОЖИТЕЛЬНЫХ КОРРЕЛЯЦИЙ С SalePrice ===')
display(corr_target.head(10).round(3))
print('=== ТОП-5 ОТРИЦАТЕЛЬНЫХ КОРРЕЛЯЦИЙ С SalePrice ===')
display(corr_target.tail(5).round(3))

# %%
# %%
# ============================================================
# 5.3. ГРАФИК 3: КАРТА ПРОПУСКОВ + КЛАССИФИКАЦИЯ ПО ТИПАМ
# ============================================================

# Сортируем по доле пропусков: сверху — самые «дырявые» столбцы
mp = (train_df.isnull().mean() * 100).sort_values(ascending=False)
mp = mp[mp > 0]

plt.figure(figsize=(13, 5.5))
bars = plt.bar(range(len(mp)), mp.values, color='#c44e52')
plt.xticks(range(len(mp)), mp.index, rotation=90, fontsize=8)
plt.axhline(50, color='black', ls='--', lw=1, label='порог 50% (кандидат на удаление)')
plt.axhline(5, color='orange', ls=':', lw=1, label='порог 5%')
plt.ylabel('Доля пропусков, %')
plt.xlabel('Столбец')
plt.title('Рисунок 3 — Пропуски по столбцам train (19 столбцов)')
plt.legend()
plt.tight_layout()
plt.savefig('examples/03_missing_values.png', dpi=160, bbox_inches='tight')
plt.show()

# ------------------------------------------------------------
# Классифицируем пропуски по СМЫСЛУ — от этого зависит стратегия
# ------------------------------------------------------------

# Группа 1: NaN означает «объекта нет» (нет бассейна, гаража, подвала, забора)
SEMANTIC_NONE_CAT = ['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
                     'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
                     'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
                     'BsmtFinType2', 'MasVnrType']

# Группа 2: NaN означает «площадь/количество = 0»
SEMANTIC_ZERO_NUM = ['MasVnrArea', 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF',
                     'TotalBsmtSF', 'BsmtFullBath', 'BsmtHalfBath',
                     'GarageCars', 'GarageArea']

# Группа 3: случайные пропуски, зависящие от района (MAR)
GROUP_FILL = ['LotFrontage']

print('=== КЛАССИФИКАЦИЯ ПРОПУСКОВ ===')
print(f'1. Смысловые «нет объекта» (заполним "None"): {len(SEMANTIC_NONE_CAT)} столбцов')
print(f'2. Отсутствие объекта -> 0 (заполним нулём):   {len(SEMANTIC_ZERO_NUM)} столбцов')
print(f'3. Зависит от района -> медиана по группам:    {GROUP_FILL}')
print('4. Остальные (1-2 пропуска) -> мода/медиана train')

# Проверяем, что в группе 1 действительно почти все значения пропущены —
# то есть NaN тут не «потеря», а «отсутствие объекта»
print('\n=== ПРОВЕРКА ДОЛИ ПРОПУСКОВ В ГРУППЕ 1 ===')
for col in SEMANTIC_NONE_CAT[:8]:
    pct = train_df[col].isnull().mean() * 100
    print(f'  {col:<14} пропусков {pct:5.1f}%')

# %%
# %%
# ============================================================
# 5.4. ГРАФИК 4: BOXPLOT — ЦЕНА И ПЛОЩАДЬ ПО КАЧЕСТВУ
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(17, 5.2))

# --- Панель 1: как распределена цена внутри каждого уровня OverallQual ---
sns.boxplot(data=train_df, x='OverallQual', y='SalePrice', hue='OverallQual',
            legend=False, palette='viridis', ax=axes[0])
axes[0].set_title('SalePrice по OverallQual')
axes[0].set_xlabel('OverallQual — общее качество (1–10)')
axes[0].set_ylabel('Цена продажи, $')

# --- Панель 2: как распределена жилая площадь внутри каждого уровня ---
sns.boxplot(data=train_df, x='OverallQual', y='GrLivArea', hue='OverallQual',
            legend=False, palette='magma', ax=axes[1])
axes[1].set_title('GrLivArea по OverallQual')
axes[1].set_xlabel('OverallQual — общее качество (1–10)')
axes[1].set_ylabel('Жилая площадь, кв. футов')

fig.suptitle('Рисунок 4 — Распределение цены и площади по уровням качества',
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('examples/04_overallqual_boxplot.png', dpi=160, bbox_inches='tight')
plt.show()

# Медианная цена по каждому уровню качества — числовая иллюстрация монотонности
med_by_qual = train_df.groupby('OverallQual')['SalePrice'].median()
print('=== МЕДИАННАЯ ЦЕНА ПО УРОВНЮ КАЧЕСТВА ===')
for q, v in med_by_qual.items():
    print(f'  OverallQual={q:>2}: медиана ${v:>10,.0f}')

# %%
# %%
# ============================================================
# 5.5. ГРАФИК 5: GrLivArea vs SalePrice + ПОИСК ВЫБРОСОВ
# ============================================================

# --- Границы выбросов по правилу IQR (1.5 * межквартильный размах) ---
q1 = train_df['GrLivArea'].quantile(0.25)
q3 = train_df['GrLivArea'].quantile(0.75)
iqr = q3 - q1
lower_iqr = q1 - 1.5 * iqr
upper_iqr = q3 + 1.5 * iqr

# Маска выбросов по IQR и маска «доменных» выбросов (знание предметной области)
mask_iqr = (train_df['GrLivArea'] < lower_iqr) | (train_df['GrLivArea'] > upper_iqr)
mask_domain = (train_df['GrLivArea'] > 4000) & (train_df['SalePrice'] < 300000)

fig, axes = plt.subplots(1, 2, figsize=(17, 5.2))

# --- Панель 1: всё облако точек, выбросы по IQR подсвечены ---
axes[0].scatter(train_df['GrLivArea'], train_df['SalePrice'],
                s=16, alpha=.55, color='#4c72b0', label='обычные дома')
axes[0].scatter(train_df.loc[mask_iqr, 'GrLivArea'], train_df.loc[mask_iqr, 'SalePrice'],
                s=28, color='#e67e22', label=f'IQR-выбросы ({int(mask_iqr.sum())})')
axes[0].axvline(upper_iqr, color='red', ls='--', lw=1.2,
                label=f'верхняя граница IQR = {upper_iqr:.0f}')
axes[0].set_xlabel('GrLivArea, кв. футов')
axes[0].set_ylabel('SalePrice, $')
axes[0].set_title('Жилая площадь vs цена: выбросы по IQR')
axes[0].legend(fontsize=8)

# --- Панель 2: «аномальные» дома — большие, но дешёвые ---
axes[1].scatter(train_df['GrLivArea'], train_df['SalePrice'],
                s=16, alpha=.55, color='#4c72b0', label='обычные дома')
axes[1].scatter(train_df.loc[mask_domain, 'GrLivArea'], train_df.loc[mask_domain, 'SalePrice'],
                s=110, color='#c0392b', marker='X', label=f'доменные выбросы ({int(mask_domain.sum())})')
axes[1].axvline(4000, color='black', ls=':', lw=1, label='GrLivArea = 4000')
axes[1].axhline(300000, color='black', ls=':', lw=1, label='SalePrice = $300 000')
axes[1].set_xlabel('GrLivArea, кв. футов')
axes[1].set_ylabel('SalePrice, $')
axes[1].set_title('Доменные выбросы: GrLivArea > 4000 и цена < $300k')
axes[1].legend(fontsize=8)

fig.suptitle('Рисунок 5 — Диаграмма рассеяния GrLivArea vs SalePrice',
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('examples/05_grlivarea_outliers.png', dpi=160, bbox_inches='tight')
plt.show()

print(f'IQR: Q1={q1:.0f}, Q3={q3:.0f}, IQR={iqr:.0f}')
print(f'Границы IQR: [{lower_iqr:.0f}; {upper_iqr:.0f}]')
print(f'Выбросов по IQR: {int(mask_iqr.sum())} ({mask_iqr.mean()*100:.1f}%)')
print(f'Доменых выбросов (GrLivArea>4000 & SalePrice<300k): {int(mask_domain.sum())}')
print('\nСами аномальные объекты:')
display(train_df.loc[mask_domain, ['Id', 'GrLivArea', 'OverallQual', 'SalePrice']])

# %%
# %%
# ============================================================
# 5.6. ОБРАБОТКА ПРОПУСКОВ (3 УРОВНЯ)
# ============================================================

# Работаем с копиями, чтобы исходные train_df/test_df остались неизменными
train = train_df.copy()
test = test_df.copy()

# --- Уровень 1: смысловые пропуски -> строка "None" (объекта нет) ---
for col in SEMANTIC_NONE_CAT:
    if col in train.columns:
        train[col] = train[col].fillna('None')
    if col in test.columns:
        test[col] = test[col].fillna('None')

# --- Уровень 2: отсутствие объекта -> 0 (площадь/количество) ---
for col in SEMANTIC_ZERO_NUM:
    train[col] = train[col].fillna(0)
    test[col] = test[col].fillna(0)

# --- Уровень 3: LotFrontage -> медиана по району (MAR-механизм) ---
# Медианы считаем ТОЛЬКО по train и переносим на test (иначе утечка данных)
neigh_median = train.groupby('Neighborhood')['LotFrontage'].median()
train['LotFrontage'] = train['LotFrontage'].fillna(train['Neighborhood'].map(neigh_median))
test['LotFrontage'] = test['LotFrontage'].fillna(test['Neighborhood'].map(neigh_median))
# Fallback: если в каком-то районе медианы нет — общая медиана train
lot_median_all = train['LotFrontage'].median()
train['LotFrontage'] = train['LotFrontage'].fillna(lot_median_all)
test['LotFrontage'] = test['LotFrontage'].fillna(lot_median_all)

# --- Уровень 4: GarageYrBlt — год постройки гаража при отсутствии = год дома ---
for frame in (train, test):
    frame['GarageYrBlt'] = frame['GarageYrBlt'].fillna(frame['YearBuilt'])

# --- Уровень 5: остатки (1-4 пропуска) -> мода для строк, медиана для чисел ---
# ВАЖНО: в pandas 3 строковые столбцы имеют dtype 'str', а не 'object',
# поэтому тип проверяем через is_numeric_dtype, а не сравнением со строкой.
for col in train.columns:
    if train[col].isnull().any():
        if pd.api.types.is_numeric_dtype(train[col]):
            train[col] = train[col].fillna(train[col].median())
        else:
            train[col] = train[col].fillna(train[col].mode()[0])

for col in test.columns:
    if test[col].isnull().any():
        if pd.api.types.is_numeric_dtype(train[col]):
            fill_value = train[col].median()
        else:
            fill_value = train[col].mode()[0]
        test[col] = test[col].fillna(fill_value)
        print(f'  test: {col} <- {fill_value}')

# --- Контроль: пропусков быть не должно ни в train, ни в test ---
print(f'\nОсталось пропусков в train: {int(train.isnull().sum().sum())}')
print(f'Осталось пропусков в test : {int(test.isnull().sum().sum())}')
assert train.isnull().sum().sum() == 0, 'В train остались пропуски!'
assert test.isnull().sum().sum() == 0, 'В test остались пропуски!'
print('Все пропуски обработаны, стратегии обоснованы в markdown выше.')

# %%
# %%
# ============================================================
# 5.7. ОБРАБОТКА ВЫБРОСОВ
# ============================================================

n_before = len(train)

# Доменные выбросы: очень большие дома по подозрительно низкой цене.
# Такие объекты известны в этом соревновании (частичные продажи / ошибки).
domain_mask = (train['GrLivArea'] > 4000) & (train['SalePrice'] < 300000)
removed_rows = train.loc[domain_mask, ['Id', 'GrLivArea', 'SalePrice']].copy()

# Удаляем их из обучающей выборки
train = train[~domain_mask].reset_index(drop=True)

n_after = len(train)
print(f'Строк до удаления выбросов: {n_before}')
print(f'Удалено доменных выбросов  : {int(domain_mask.sum())}')
print(f'Строк после удаления       : {n_after}')
print('\nУдалённые объекты:')
display(removed_rows)

# IQR-выбросы НЕ удаляем, но фиксируем их количество (нужно для выводов)
mask_iqr = (train['GrLivArea'] < lower_iqr) | (train['GrLivArea'] > upper_iqr)
print(f'IQR-выбросов осталось в данных: {int(mask_iqr.sum())} '
      f'({mask_iqr.mean()*100:.2f}%) — оставлены сознательно (дорогие большие дома)')

# Восстанавливаем маску по исходному индексу (после reset_index индексы сдвинулись)
train['SalePrice_log'] = np.log1p(train['SalePrice'])
print(f'\nЦелевая переменная в лог-шкале: mean={train["SalePrice_log"].mean():.4f}, '
      f'std={train["SalePrice_log"].std():.4f}')

# %%
# %%
# ============================================================
# 5.8. FEATURE ENGINEERING
# ============================================================

# Объединяем train и test в один DataFrame, чтобы признаки и one-hot-колонки
# получились ОДИНАКОВЫМИ. Целевую переменную и Id убираем.
n_train_final = len(train)          # запомним, где заканчивается train
all_df = pd.concat(
    [train.drop(columns=['SalePrice', 'SalePrice_log']), test],
    axis=0, ignore_index=True, sort=False
)

# --- 1. Агрегаты площадей ---
# Общая площадь дома: подвал + 1-й этаж + 2-й этаж
all_df['TotalSF'] = all_df['TotalBsmtSF'] + all_df['1stFlrSF'] + all_df['2ndFlrSF']
# Общее число ванных: половина ванной считается за 0.5
all_df['TotalBath'] = (all_df['FullBath'] + 0.5 * all_df['HalfBath'] +
                       all_df['BsmtFullBath'] + 0.5 * all_df['BsmtHalfBath'])
# Суммарная площадь всех крылец/террас
porch_cols = ['OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch']
all_df['TotalPorch'] = all_df[porch_cols].sum(axis=1)
# Общая площадь участка под застройку (дом + гараж + подъезд)
all_df['TotalArea'] = all_df['LotArea'] + all_df['GrLivArea']

# --- 2. Возрастные признаки ---
# Возраст дома на момент продажи и возраст последнего ремонта
all_df['HouseAge'] = all_df['YrSold'] - all_df['YearBuilt']
all_df['RemodAge'] = all_df['YrSold'] - all_df['YearRemodAdd']
# Флаг: дом когда-либо ремонтировался/перестраивался
all_df['IsRemodeled'] = (all_df['YearRemodAdd'] != all_df['YearBuilt']).astype(int)

# --- 3. Бинарные флаги «есть объект» ---
all_df['HasPool'] = (all_df['PoolArea'] > 0).astype(int)
all_df['HasGarage'] = (all_df['GarageArea'] > 0).astype(int)
all_df['Has2ndFloor'] = (all_df['2ndFlrSF'] > 0).astype(int)
all_df['HasFireplace'] = (all_df['Fireplaces'] > 0).astype(int)
all_df['HasBsmt'] = (all_df['TotalBsmtSF'] > 0).astype(int)

# --- 4. Взаимодействия ---
# Цена зависит не от площади самой по себе, а от «площадь x качество»
all_df['OverallQual_TotalSF'] = all_df['OverallQual'] * all_df['TotalSF']
# Качество, взвешенное площадью жилья
all_df['Qual_LivArea'] = all_df['OverallQual'] * all_df['GrLivArea']
# Возраст с учётом ремонта: если дом ремонтировали, он «моложе»
all_df['EffectiveAge'] = all_df['YrSold'] - np.maximum(all_df['YearBuilt'],
                                                       all_df['YearRemodAdd'])

# Список добавленных признаков — пригодится для интерпретации
engineered = ['TotalSF', 'TotalBath', 'TotalPorch', 'TotalArea', 'HouseAge',
              'RemodAge', 'IsRemodeled', 'HasPool', 'HasGarage', 'Has2ndFloor',
              'HasFireplace', 'HasBsmt', 'OverallQual_TotalSF', 'Qual_LivArea',
              'EffectiveAge']

print(f'Создано новых признаков: {len(engineered)}')
print('  ' + ', '.join(engineered))
print(f'\nРазмер объединённой таблицы: {all_df.shape}')
print(f'Пропусков после Feature Engineering: {int(all_df.isnull().sum().sum())}')

# %%
# %%
# ============================================================
# 5.9. КОДИРОВАНИЕ: ПОРЯДКОВЫЕ (Label) И НОМИНАЛЬНЫЕ (One-Hot)
# ============================================================

# --- 5.9.1. Порядковые признаки: ручной маппинг по возрастанию качества ---
# Порядок задаём сами: 0 = отсутствует, 5 = отличное качество
QUAL_MAP = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}

# Столбцы, где значения — шкала Ex > Gd > TA > Fa > Po > None
QUALITY_COLS = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC',
                'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond', 'PoolQC']

# Остальные порядковые признаки со своими шкалами
ORDINAL_MAPS = {
    'BsmtExposure': {'None': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4},
    'BsmtFinType1': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
    'BsmtFinType2': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
    'GarageFinish': {'None': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3},
    'Functional': {'Sal': 1, 'Sev': 2, 'Maj2': 3, 'Maj1': 4, 'Mod': 5,
                   'Min2': 6, 'Min1': 7, 'Typ': 8},
    'LandSlope': {'Sev': 0, 'Mod': 1, 'Gtl': 2},
    'LotShape': {'IR3': 0, 'IR2': 1, 'IR1': 2, 'Reg': 3},
    'PavedDrive': {'N': 0, 'P': 1, 'Y': 2},
    'CentralAir': {'N': 0, 'Y': 1},
    'Street': {'Grvl': 0, 'Pave': 1},
    'Utilities': {'ELO': 1, 'NoSeWa': 2, 'NoSewr': 3, 'AllPub': 4},
}

# Применяем шкалу качества ко всем QUALITY_COLS
for col in QUALITY_COLS:
    all_df[col] = all_df[col].map(QUAL_MAP).fillna(0).astype(int)

# Применяем индивидуальные шкалы
for col, mapping in ORDINAL_MAPS.items():
    all_df[col] = all_df[col].map(mapping).fillna(0).astype(int)

print(f'Закодировано порядковых признаков: {len(QUALITY_COLS) + len(ORDINAL_MAPS)}')
print('Пример: ExterQual ->', sorted(all_df["ExterQual"].unique()))

# --- 5.9.2. Номинальные признаки: One-Hot Encoding ---
# MSSubClass — числовой код типа дома, но по смыслу это категория -> в строку
all_df['MSSubClass'] = all_df['MSSubClass'].astype(str)

NOMINAL_COLS = ['MSSubClass', 'MSZoning', 'Alley', 'LandContour', 'LotConfig',
                'Neighborhood', 'Condition1', 'Condition2', 'BldgType', 'HouseStyle',
                'RoofStyle', 'RoofMatl', 'Exterior1st', 'Exterior2nd', 'MasVnrType',
                'Foundation', 'Heating', 'GarageType', 'SaleType', 'SaleCondition',
                'Electrical', 'Fence', 'MiscFeature']

n_before_dummies = all_df.shape[1]
# dtype=np.float64 — чтобы признаки сразу были числами (в pandas 3 bool по умолчанию)
all_df = pd.get_dummies(all_df, columns=NOMINAL_COLS, dtype=np.float64)
n_after_dummies = all_df.shape[1]

print(f'\nСтолбцов до One-Hot: {n_before_dummies}')
print(f'Столбцов после One-Hot: {n_after_dummies} '
      f'(добавилось {n_after_dummies - n_before_dummies} dummy-колонок)')

# Убираем Id — это идентификатор, а не признак (иначе модель выучит «номер дома»)
all_df = all_df.drop(columns=['Id'])

# Проверяем, что модель получит только числа и никаких бесконечностей
feature_cols = all_df.columns.tolist()
non_numeric = [c for c in all_df.columns
               if not pd.api.types.is_numeric_dtype(all_df[c])]
print(f'\nИтоговое число признаков: {len(feature_cols)}')
print(f'Нечисловых столбцов осталось: {len(non_numeric)} {non_numeric[:5]}')
print(f'Бесконечных значений: {int((~np.isfinite(all_df.to_numpy(dtype=float))).sum())}')
assert not non_numeric, f'Остались нечисловые столбцы: {non_numeric}'

# %%
# %%
# ============================================================
# 5.10. ФИНАЛЬНЫЕ МАТРИЦЫ X, y И СОХРАНЕНИЕ СПИСКА ПРИЗНАКОВ
# ============================================================

# Разделяем объединённую таблицу обратно на train и test
X_all = all_df.iloc[:n_train_final].reset_index(drop=True)
X_kaggle_test = all_df.iloc[n_train_final:].reset_index(drop=True)

# Целевая переменная: в лог-шкале (для обучения) и в долларах (для метрик)
y_log = np.log1p(train['SalePrice'].values)
y_real = train['SalePrice'].values

print('=== ИТОГОВЫЕ РАЗМЕРНОСТИ ===')
print(f'X_all        : {X_all.shape}')
print(f'X_kaggle_test: {X_kaggle_test.shape}')
print(f'y_log        : {y_log.shape}, mean={y_log.mean():.4f}, std={y_log.std():.4f}')

# Проверки на согласованность, без которых дальнейшее бессмысленно
assert X_all.shape[1] == X_kaggle_test.shape[1] == len(feature_cols)
assert len(X_all) == len(y_log)
assert np.isfinite(X_all.to_numpy(dtype=float)).all()
print('\nПроверки пройдены: матрицы согласованы, NaN и inf отсутствуют.')

# Сохраняем список признаков в правильном порядке — он нужен функции predict_price
with io.open('models/feature_cols.json', 'w', encoding='utf-8') as f:
    json.dump(feature_cols, f, ensure_ascii=False, indent=2)
print(f'models/feature_cols.json сохранён ({len(feature_cols)} признаков)')

# %%
# %%
# ============================================================
# 6.3. РАЗДЕЛЕНИЕ НА TRAIN / HOLD-OUT И МАСШТАБИРОВАНИЕ
# ============================================================

# 80/20: hold-out не используется ни для подбора, ни для обучения
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_log, test_size=0.2, random_state=RANDOM_STATE, shuffle=True
)

print(f'Обучающая часть : {X_train.shape[0]} объектов x {X_train.shape[1]} признаков')
print(f'Отложенная часть: {X_val.shape[0]} объектов')

# StandardScaler: fit ТОЛЬКО на train-части (иначе утечка статистик теста)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc = scaler.transform(X_val)

print(f'\nДо масштабирования : mean={X_train.to_numpy().mean():.2f}, '
      f'std={X_train.to_numpy().std():.2f}')
print(f'После              : mean={X_train_sc.mean():.6f}, std={X_train_sc.std():.6f}')

# Внутренняя кросс-валидация для подбора гиперпараметров
inner_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print(f'\nВнутренняя CV: KFold(n_splits=5, shuffle=True, random_state={RANDOM_STATE})')

# %%
# %%
# ============================================================
# 6.4. ОБУЧЕНИЕ МОДЕЛЕЙ С ЗАМЕРОМ ВРЕМЕНИ
# ============================================================

models = {}       # обученные модели
times = {}        # время обучения, сек
search_info = {}  # лучшие гиперпараметры

# --- 6.4.1. Linear Regression (базовая, без регуляризации) ---
t0 = time.perf_counter()
lr_model = LinearRegression()
lr_model.fit(X_train_sc, y_train)
times['linear_regression'] = time.perf_counter() - t0
models['linear_regression'] = lr_model
print(f'LinearRegression обучен за {times["linear_regression"]:.4f} с')

# --- 6.4.2. Ridge (L2): подбираем alpha по CV-RMSE ---
ridge_grid = GridSearchCV(
    Ridge(random_state=RANDOM_STATE),
    param_grid={'alpha': np.logspace(-2, 3, 11)},
    scoring='neg_root_mean_squared_error', cv=inner_cv, n_jobs=1,
)
t0 = time.perf_counter()
ridge_grid.fit(X_train_sc, y_train)
times['ridge'] = time.perf_counter() - t0
models['ridge'] = ridge_grid.best_estimator_
search_info['ridge'] = ridge_grid.best_params_
print(f'Ridge: лучший alpha={ridge_grid.best_params_["alpha"]:.4g}, '
      f'CV-RMSE={-ridge_grid.best_score_:.5f}, время {times["ridge"]:.3f} с')

# --- 6.4.3. Lasso (L1): обнуляет часть весов ---
lasso_grid = GridSearchCV(
    Lasso(max_iter=20000, random_state=RANDOM_STATE),
    param_grid={'alpha': np.logspace(-5, -1, 9)},
    scoring='neg_root_mean_squared_error', cv=inner_cv, n_jobs=1,
)
t0 = time.perf_counter()
lasso_grid.fit(X_train_sc, y_train)
times['lasso'] = time.perf_counter() - t0
models['lasso'] = lasso_grid.best_estimator_
search_info['lasso'] = lasso_grid.best_params_
n_zero = int((lasso_grid.best_estimator_.coef_ == 0).sum())
print(f'Lasso: лучший alpha={lasso_grid.best_params_["alpha"]:.4g}, '
      f'CV-RMSE={-lasso_grid.best_score_:.5f}, обнулено {n_zero} признаков, '
      f'время {times["lasso"]:.3f} с')

# --- 6.4.4. ElasticNet: alpha + l1_ratio ---
enet_grid = GridSearchCV(
    ElasticNet(max_iter=20000, random_state=RANDOM_STATE),
    param_grid={'alpha': np.logspace(-4, -2, 5),
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]},
    scoring='neg_root_mean_squared_error', cv=inner_cv, n_jobs=1,
)
t0 = time.perf_counter()
enet_grid.fit(X_train_sc, y_train)
times['elasticnet'] = time.perf_counter() - t0
models['elasticnet'] = enet_grid.best_estimator_
search_info['elasticnet'] = enet_grid.best_params_
print(f'ElasticNet: лучшие {enet_grid.best_params_}, '
      f'CV-RMSE={-enet_grid.best_score_:.5f}, время {times["elasticnet"]:.3f} с')

# --- 6.4.5. RandomForest (бонус: нелинейная модель для контроля) ---
rf_model = RandomForestRegressor(
    n_estimators=300, max_features='sqrt', min_samples_leaf=1,
    random_state=RANDOM_STATE, n_jobs=-1
)
t0 = time.perf_counter()
rf_model.fit(X_train_sc, y_train)
times['random_forest'] = time.perf_counter() - t0
models['random_forest'] = rf_model
print(f'RandomForest (300 деревьев) обучен за {times["random_forest"]:.3f} с')

print('\nВсе 5 моделей обучены.')

# %%
# %%
# ============================================================
# 6.5. СРАВНЕНИЕ МОДЕЛЕЙ ПО КРОСС-ВАЛИДАЦИИ (KFold, 5 фолдов)
# ============================================================

# Один прогон cross_validate считает 3 метрики по 5 фолдам для каждой модели
scoring = {'r2': 'r2',
           'rmse': 'neg_root_mean_squared_error',
           'mae': 'neg_mean_absolute_error'}

cv_rows = []
cv_raw = {}
for name, model in models.items():
    res = cross_validate(model, X_train_sc, y_train, cv=inner_cv,
                         scoring=scoring, n_jobs=1)
    cv_raw[name] = res
    cv_rows.append({
        'Модель': name,
        'CV R² (mean)': res['test_r2'].mean(),
        'CV R² (std)': res['test_r2'].std(),
        'CV RMSE (log)': -res['test_rmse'].mean(),
        'CV MAE (log)': -res['test_mae'].mean(),
        'CV время, с': res['fit_time'].sum(),
    })

cv_df = pd.DataFrame(cv_rows).sort_values('CV R² (mean)', ascending=False)
cv_df = cv_df.reset_index(drop=True)
print('=== КРОСС-ВАЛИДАЦИЯ (5 фолдов на обучающей части) ===')
display(cv_df.round(4))

# Человекочитаемые названия моделей для подписей на графиках
MODEL_TITLES = {
    'linear_regression': 'LinearRegression',
    'ridge': 'Ridge',
    'lasso': 'Lasso',
    'elasticnet': 'ElasticNet',
    'random_forest': 'RandomForest',
}

# --- Визуализация сравнения: R² и RMSE по фолдам ---
fig, axes = plt.subplots(1, 2, figsize=(16, 4.8))

order = cv_df['Модель'].tolist()
order_labels = [MODEL_TITLES[n] for n in order]
palette = sns.color_palette('viridis', len(order)).as_hex()

axes[0].bar(order_labels, cv_df['CV R² (mean)'], yerr=cv_df['CV R² (std)'],
            color=palette, capsize=5, edgecolor='black', linewidth=.6)
axes[0].set_ylabel('CV R² (среднее по 5 фолдам)')
axes[0].set_title('R² по кросс-валидации: чем выше, тем лучше')
axes[0].tick_params(axis='x', rotation=15)
axes[0].set_ylim(min(0.7, cv_df['CV R² (mean)'].min() - 0.05), 1.0)
for i, v in enumerate(cv_df['CV R² (mean)']):
    axes[0].text(i, v + 0.004, f'{v:.4f}', ha='center', fontsize=9)

axes[1].bar(order_labels, cv_df['CV RMSE (log)'], yerr=[cv_raw[n]['test_rmse'].std() for n in order],
            color=palette, capsize=5, edgecolor='black', linewidth=.6)
axes[1].set_ylabel('CV RMSE в лог-шкале')
axes[1].set_title('RMSE по кросс-валидации: чем ниже, тем лучше')
axes[1].tick_params(axis='x', rotation=15)
for i, v in enumerate(cv_df['CV RMSE (log)']):
    axes[1].text(i, v + 0.002, f'{v:.4f}', ha='center', fontsize=9)

fig.suptitle('Рисунок 6 — Сравнение моделей по кросс-валидации', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('examples/06_cv_comparison.png', dpi=160, bbox_inches='tight')
plt.show()

# %%
# %%
# ============================================================
# 7.1. РАСЧЁТ МЕТРИК ДЛЯ ВСЕХ МОДЕЛЕЙ
# ============================================================

def evaluate_model(model, X_scaled, y_true_log, name):
    '''Считает RMSE/MAE/R² в лог-шкале и в долларах для одной модели.'''
    # Предсказание в лог-пространстве (там, где обучалась модель)
    y_pred_log = model.predict(X_scaled)

    # Обратное преобразование в доллары: expm1(x) = exp(x) - 1
    y_true_real = np.expm1(y_true_log)
    y_pred_real = np.expm1(y_pred_log)

    # Метрики в лог-шкале
    rmse_log = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    mae_log = float(mean_absolute_error(y_true_log, y_pred_log))
    r2_log = float(r2_score(y_true_log, y_pred_log))

    # Метрики в долларах
    rmse_real = float(np.sqrt(mean_squared_error(y_true_real, y_pred_real)))
    mae_real = float(mean_absolute_error(y_true_real, y_pred_real))
    r2_real = float(r2_score(y_true_real, y_pred_real))

    # MAPE — процентная ошибка, удобна для бизнес-интерпретации
    mape = float(np.mean(np.abs((y_true_real - y_pred_real) / y_true_real)) * 100)

    return {
        'model': name,
        'rmse_log': rmse_log, 'mae_log': mae_log, 'r2_log': r2_log,
        'rmse_real': rmse_real, 'mae_real': mae_real, 'r2_real': r2_real,
        'mape_pct': mape,
        'y_pred_log': y_pred_log,
    }


# Считаем метрики для всех обученных моделей
eval_results = {}
for name, model in models.items():
    eval_results[name] = evaluate_model(model, X_val_sc, y_val, name)

# Собираем в таблицу для отображения
metrics_df = pd.DataFrame([
    {'Модель': v['model'],
     'RMSE (log)': v['rmse_log'], 'MAE (log)': v['mae_log'],
     'R² (log)': v['r2_log'], 'R² ($)': v['r2_real'],
     'RMSE ($)': v['rmse_real'], 'MAE ($)': v['mae_real'],
     'MAPE, %': v['mape_pct']}
    for v in eval_results.values()
]).sort_values('R² (log)', ascending=False).reset_index(drop=True)

print('=== МЕТРИКИ НА ОТЛОЖЕННОЙ ВЫБОРКЕ (hold-out 20%) ===')
display(metrics_df.round(4))

# Лучшая модель — по R² в лог-шкале (основная метрика отчёта)
best_name = metrics_df.loc[0, 'Модель']
best_metrics = eval_results[best_name]
best_model = models[best_name]
print(f'Лучшая модель: {best_name} (R² log = {best_metrics["r2_log"]:.4f})')

# %%
# %%
# ============================================================
# 7.2. ГРАФИК «ПРЕДСКАЗАНИЕ vs ФАКТ» ДЛЯ ЛУЧШЕЙ МОДЕЛИ
# ============================================================

y_val_real = np.expm1(y_val)
y_pred_best_real = np.expm1(best_metrics['y_pred_log'])

fig, axes = plt.subplots(1, 2, figsize=(16, 5.6))

# --- Панель 1: доллары ---
axes[0].scatter(y_val_real, y_pred_best_real, s=24, alpha=.6,
                color='#4c72b0', edgecolor='none')
lims = [min(y_val_real.min(), y_pred_best_real.min()) * 0.95,
        max(y_val_real.max(), y_pred_best_real.max()) * 1.05]
axes[0].plot(lims, lims, 'r--', lw=1.5, label='идеальное предсказание (y = x)')
axes[0].set_xlabel('Реальная цена, $')
axes[0].set_ylabel('Предсказанная цена, $')
axes[0].set_title(f'{MODEL_TITLES[best_name]}: реальные vs предсказанные '
                  f'(R² = {best_metrics["r2_real"]:.3f}, N = {len(y_val)})')
axes[0].legend()

# --- Панель 2: лог-шкала (там, где обучалась модель) ---
axes[1].scatter(y_val, best_metrics['y_pred_log'], s=24, alpha=.6,
                color='#55a868', edgecolor='none')
lims2 = [y_val.min() * 0.99, y_val.max() * 1.01]
axes[1].plot(lims2, lims2, 'r--', lw=1.5, label='y = x')
axes[1].set_xlabel('log1p(реальная цена)')
axes[1].set_ylabel('log1p(предсказанная цена)')
axes[1].set_title(f'{MODEL_TITLES[best_name]}: лог-шкала (R² = {best_metrics["r2_log"]:.3f})')
axes[1].legend()

fig.suptitle('Рисунок 7 — Предсказание vs факт для лучшей модели', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('examples/07_predictions_scatter.png', dpi=160, bbox_inches='tight')
plt.show()

# Числовая проверка: сколько объектов ошиблись более чем на 20%
err_pct = np.abs(y_pred_best_real - y_val_real) / y_val_real * 100
print(f'Объектов с ошибкой < 10%: {(err_pct < 10).mean()*100:.1f}%')
print(f'Объектов с ошибкой < 20%: {(err_pct < 20).mean()*100:.1f}%')
print(f'Объектов с ошибкой > 30%: {(err_pct > 30).mean()*100:.1f}%')
print(f'Медианная абсолютная ошибка: ${np.median(np.abs(y_pred_best_real - y_val_real)):,.0f}')

# %%
# %%
# ============================================================
# 7.3. АНАЛИЗ ОСТАТКОВ
# ============================================================

# Остатки в долларах и в лог-шкале
residuals = y_val_real - y_pred_best_real
residuals_log = y_val - best_metrics['y_pred_log']

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# --- 1. Остатки против предсказаний: ищем «воронку» (гетероскедастичность) ---
axes[0, 0].scatter(y_pred_best_real, residuals, s=22, alpha=.6, color='#4c72b0')
axes[0, 0].axhline(0, color='red', ls='--', lw=1.5)
axes[0, 0].set_xlabel('Предсказанная цена, $')
axes[0, 0].set_ylabel('Остаток (факт − предсказание), $')
axes[0, 0].set_title('Остатки vs предсказания (доллары)')

# --- 2. Гистограмма остатков: форма должна быть близка к нормальной ---
sns.histplot(residuals, bins=40, kde=True, color='#55a868', ax=axes[0, 1])
axes[0, 1].axvline(0, color='red', ls='--', lw=1.5)
axes[0, 1].axvline(residuals.mean(), color='black', ls=':', lw=1.5,
                   label=f'среднее = ${residuals.mean():,.0f}')
axes[0, 1].set_xlabel('Остаток, $')
axes[0, 1].set_title(f'Распределение остатков (std = ${residuals.std():,.0f})')
axes[0, 1].legend()

# --- 3. QQ-plot остатков: проверка нормальности ---
stats.probplot(residuals_log, dist='norm', plot=axes[1, 0])
axes[1, 0].get_lines()[0].set_markerfacecolor('#4c72b0')
axes[1, 0].get_lines()[0].set_markersize(3)
axes[1, 0].set_title('QQ-plot остатков (лог-шкала)')
axes[1, 0].set_xlabel('Теоретические квантили')
axes[1, 0].set_ylabel('Наблюдаемые квантили')

# --- 4. Остатки vs реальная цена: видно, где модель недооценивает ---
axes[1, 1].scatter(y_val_real, residuals_log, s=22, alpha=.6, color='#c44e52')
axes[1, 1].axhline(0, color='black', ls='--', lw=1.5)
axes[1, 1].set_xlabel('Реальная цена, $')
axes[1, 1].set_ylabel('Остаток в лог-шкале')
axes[1, 1].set_title('Остатки vs реальная цена (лог-шкала)')

fig.suptitle('Рисунок 8 — Анализ остатков лучшей модели', fontsize=13, y=1.0)
plt.tight_layout()
plt.savefig('examples/08_residuals.png', dpi=160, bbox_inches='tight')
plt.show()

# --- Числовые характеристики остатков ---
from scipy.stats import shapiro
print('=== СТАТИСТИКА ОСТАТКОВ ===')
print(f'Среднее остатков        : ${residuals.mean():>12,.0f}  (смещение: должно быть ~0)')
print(f'Стандартное отклонение  : ${residuals.std():>12,.0f}')
print(f'Медиана остатков        : ${np.median(residuals):>12,.0f}')
print(f'Минимум / максимум      : ${residuals.min():,.0f} / ${residuals.max():,.0f}')
print(f'Асимметрия остатков     : {pd.Series(residuals).skew():>12.3f}')
print(f'Доля |остаток| < $20k   : {(np.abs(residuals) < 20000).mean()*100:>12.1f}%')

# Тест Шапиро — формальная проверка нормальности остатков в лог-шкале
stat_sw, p_sw = shapiro(residuals_log)
print(f'Тест Шапиро-Уилка       : W={stat_sw:.4f}, p-value={p_sw:.4g}')
print('  (H0: остатки нормальны; при p > 0.05 гипотеза не отвергается)')

# %%
# %%
# ============================================================
# 7.4. СВОДНАЯ ТАБЛИЦА И СОХРАНЕНИЕ metrics.json
# ============================================================

# Собираем полный словарь метрик: все модели, время, CV, гиперпараметры, версии
metrics = {
    'module': 'module-2-house-prices',
    'dataset': 'House Prices — Advanced Regression Techniques',
    'author': 'Канищев Егор И., АСОиУбз-23-1',
    'trained_at': str(pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')),
    'random_state': RANDOM_STATE,
    'data': {
        'n_train_rows_raw': int(train_df.shape[0]),
        'n_test_rows': int(test_df.shape[0]),
        'n_train_after_outliers': int(n_train_final),
        'n_outliers_removed': int(n_before - n_after),
        'n_features': int(len(feature_cols)),
        'holdout_size': int(len(X_val)),
        'target_transform': 'log1p',
    },
    'versions': {
        'python': sys.version.split()[0],
        'pandas': pd.__version__,
        'numpy': np.__version__,
        'scikit-learn': sklearn.__version__,
        'matplotlib': matplotlib.__version__,
        'seaborn': sns.__version__,
        'joblib': joblib.__version__,
    },
    'models': {},
    'cv_5fold': {},
    'best_model': best_name,
}

# Метрики каждой модели + время обучения + гиперпараметры
for key, res in eval_results.items():
    metrics['models'][key] = {
        'rmse_log': round(res['rmse_log'], 6),
        'mae_log': round(res['mae_log'], 6),
        'r2_log': round(res['r2_log'], 6),
        'rmse_real': round(res['rmse_real'], 2),
        'mae_real': round(res['mae_real'], 2),
        'r2_real': round(res['r2_real'], 6),
        'mape_pct': round(res['mape_pct'], 3),
        'train_time_sec': round(float(times[key]), 4),
        'best_params': {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                        for k, v in search_info.get(key, {}).items()},
    }

# Результаты кросс-валидации
for key, res in cv_raw.items():
    metrics['cv_5fold'][key] = {
        'r2_mean': round(float(res['test_r2'].mean()), 6),
        'r2_std': round(float(res['test_r2'].std()), 6),
        'rmse_mean': round(float(-res['test_rmse'].mean()), 6),
        'mae_mean': round(float(-res['test_mae'].mean()), 6),
    }

# Lasso дополнительно: сколько признаков обнулено
metrics['lasso_selection'] = {
    'n_features_total': int(len(feature_cols)),
    'n_zeroed': int((models['lasso'].coef_ == 0).sum()),
    'n_selected': int((models['lasso'].coef_ != 0).sum()),
}

with io.open('models/metrics.json', 'w', encoding='utf-8') as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

print('models/metrics.json сохранён')
print(f'Лучшая модель по R² (log): {best_name}')
print(f'  RMSE (log) = {best_metrics["rmse_log"]:.4f}')
print(f'  MAE  (log) = {best_metrics["mae_log"]:.4f}')
print(f'  R²   (log) = {best_metrics["r2_log"]:.4f}')
print(f'  RMSE ($)   = ${best_metrics["rmse_real"]:,.0f}')
print(f'  MAE  ($)   = ${best_metrics["mae_real"]:,.0f}')

# %%
# %%
# ============================================================
# 8.1. КОЭФФИЦИЕНТЫ ЛУЧШЕЙ ЛИНЕЙНОЙ МОДЕЛИ: ТОП-10 ПО МОДУЛЮ
# ============================================================

# Для интерпретации берём лучшую из линейных моделей (у RF нет коэффициентов)
linear_names = ['linear_regression', 'ridge', 'lasso', 'elasticnet']
interp_name = best_name if best_name in linear_names else 'ridge'
interp_model = models[interp_name]

# Собираем таблицу «признак — коэффициент» для стандартизованных признаков
coef_df = pd.DataFrame({
    'feature': feature_cols,
    'coef': interp_model.coef_,
})
# Процентное изменение цены при росте признака на 1 стандартное отклонение
coef_df['pct_change'] = (np.expm1(coef_df['coef']) * 100).round(2)
coef_df['abs_coef'] = coef_df['coef'].abs()
coef_df = coef_df.sort_values('abs_coef', ascending=False).reset_index(drop=True)

print(f'=== ТОП-10 ПРИЗНАКОВ ПО |КОЭФФИЦИЕНТУ| ({interp_name}) ===')
display(coef_df.head(10)[['feature', 'coef', 'pct_change']].round(4))

# --- Визуализация: топ-10 по модулю, цвет = знак коэффициента ---
top10 = coef_df.head(10).iloc[::-1]   # разворачиваем, чтобы лидер был сверху
colors = ['#2ecc71' if c > 0 else '#e74c3c' for c in top10['coef']]

plt.figure(figsize=(11, 6))
plt.barh(top10['feature'], top10['coef'], color=colors, edgecolor='black', linewidth=.5)
plt.axvline(0, color='black', lw=.9)
plt.xlabel('Коэффициент (изменение log1p(SalePrice) на 1 std признака)')
plt.title(f'Рисунок 9 — Топ-10 признаков по модулю коэффициента ({MODEL_TITLES[interp_name]})')
plt.grid(axis='x', alpha=.4)

# Расширяем пределы оси, чтобы подписи значений не наезжали на названия признаков
vmin = min(float(top10['coef'].min()), 0.0)
vmax = max(float(top10['coef'].max()), 0.0)
span = vmax - vmin
plt.xlim(vmin - 0.18 * span, vmax + 0.16 * span)

for i, v in enumerate(top10['coef']):
    plt.text(v + (0.012 * span if v > 0 else -0.012 * span), i, f'{v:+.3f}',
             va='center', ha='left' if v > 0 else 'right', fontsize=9)

plt.tight_layout()
plt.savefig('examples/09_coefficients.png', dpi=160, bbox_inches='tight')
plt.show()

# %%
# %%
# ============================================================
# 8.2. ОТБОР ПРИЗНАКОВ ЧЕРЕЗ LASSO
# ============================================================

lasso_model = models['lasso']
n_total = len(feature_cols)
n_zero = int((lasso_model.coef_ == 0).sum())
n_nonzero = n_total - n_zero

print(f'Lasso обнулил: {n_zero} из {n_total} признаков')
print(f'Осталось значимых: {n_nonzero} ({n_nonzero / n_total * 100:.1f}%)')

# Таблица значимых признаков, упорядоченная по величине вклада
lasso_coef = pd.DataFrame({
    'feature': feature_cols,
    'coef': lasso_model.coef_,
})
lasso_nonzero = lasso_coef[lasso_coef['coef'] != 0].copy()
lasso_nonzero['pct_change'] = (np.expm1(lasso_nonzero['coef']) * 100).round(2)
lasso_nonzero = (lasso_nonzero
                 .assign(abs_coef=lasso_nonzero['coef'].abs())
                 .sort_values('abs_coef', ascending=False)
                 .reset_index(drop=True))

print('\n=== ТОП-15 ЗНАЧИМЫХ ПРИЗНАКОВ ПО LASSO ===')
display(lasso_nonzero.head(15)[['feature', 'coef', 'pct_change']].round(4))

# Какие группы признаков Lasso «выбросил» — интересно для отчёта
dropped = lasso_coef[lasso_coef['coef'] == 0]['feature'].tolist()
dummy_dropped = [c for c in dropped if '_' in c and c.split('_')[0] in
                 ['MSZoning', 'Neighborhood', 'Exterior1st', 'Exterior2nd',
                  'SaleType', 'Condition1', 'RoofMatl', 'MiscFeature', 'Fence', 'Alley']]
print(f'\nВсего отброшено признаков: {len(dropped)}')
print(f'Из них dummy-колонок редких категорий: {len(dummy_dropped)}')

# Небольшая диаграмма: сколько признаков оставил каждый тип штрафа
fig, ax = plt.subplots(figsize=(10, 4.2))
counts = {
    'Lasso (L1)': int((models['lasso'].coef_ != 0).sum()),
    'ElasticNet (L1+L2)': int((models['elasticnet'].coef_ != 0).sum()),
    'Ridge (L2)': int((models['ridge'].coef_ != 0).sum()),
    'LinearRegression': int((models['linear_regression'].coef_ != 0).sum()),
}
bars = ax.bar(list(counts.keys()), list(counts.values()),
              color=['#e74c3c', '#e67e22', '#3498db', '#95a5a6'],
              edgecolor='black', linewidth=.6)
ax.axhline(n_total, color='black', ls='--', lw=1, label=f'всего признаков: {n_total}')
ax.set_ylabel('Ненулевых коэффициентов')
ax.set_title('Рисунок 10 — Сколько признаков оставляет каждая форма регуляризации')
ax.legend()
ax.tick_params(axis='x', rotation=12)
# запас сверху, чтобы подписи значений не перекрывались пунктиром
ax.set_ylim(0, n_total * 1.15)
for b, v in zip(bars, counts.values()):
    ax.text(b.get_x() + b.get_width() / 2, v + n_total * 0.02, str(v),
        ha='center', fontsize=11)

plt.tight_layout()
plt.savefig('examples/10_feature_selection.png', dpi=160, bbox_inches='tight')
plt.show()

# %%
# %%
# ============================================================
# 8.3. ВАЖНОСТЬ ПРИЗНАКОВ RANDOM FOREST (ДЛЯ СРАВНЕНИЯ)
# ============================================================

# У деревьев нет коэффициентов, но есть impurity-based importance
rf_imp = pd.DataFrame({
    'feature': feature_cols,
    'importance': models['random_forest'].feature_importances_,
}).sort_values('importance', ascending=False).head(12).reset_index(drop=True)

print('=== ТОП-12 ПРИЗНАКОВ ПО ВАЖНОСТИ (RandomForest) ===')
display(rf_imp.round(4))
print('Сумма важностей топ-12: '
      f'{rf_imp["importance"].sum():.3f} из 1.0')

# %%
# %%
# ============================================================
# 8.5. ПЕРЕВОД КОЭФФИЦИЕНТОВ В ПРОЦЕНТЫ (ДЛЯ ТАБЛИЦЫ ИНСАЙТОВ)
# ============================================================

def log_effect_per_unit(model, col):
    '''Лог-эффект на +1 НЕмасштабированную единицу признака.

    Коэффициент модели относится к стандартизованному признаку, поэтому
    делим его на стандартное отклонение исходного признака.
    '''
    if col not in feature_cols:
        return float('nan')
    b_scaled = float(model.coef_[feature_cols.index(col)])
    std_col = float(X_all[col].std())
    return b_scaled / std_col if std_col > 0 else 0.0


def pct_change(b_log, k=1.0):
    '''Перевод лог-эффекта в проценты изменения цены для k единиц признака.'''
    return float(np.expm1(b_log * k) * 100)


# Лог-эффекты шести ключевых признаков для лучшей линейной модели
effects = {c: log_effect_per_unit(interp_model, c) for c in
           ['OverallQual', 'TotalSF', 'GrLivArea', 'GarageCars', 'TotalBath',
            'HouseAge']}

insights = {
    'OverallQual (+1 балл)':  pct_change(effects['OverallQual'], 1),
    'TotalSF (+1 кв. фут)':   pct_change(effects['TotalSF'], 1),
    'GrLivArea (+1 кв. фут)': pct_change(effects['GrLivArea'], 1),
    'GarageCars (+1 машина)': pct_change(effects['GarageCars'], 1),
    'TotalBath (+1 ванная)':  pct_change(effects['TotalBath'], 1),
    'HouseAge (+1 год)':      pct_change(effects['HouseAge'], 1),
}

print(f'=== ЭФФЕКТЫ ПРИЗНАКОВ ({interp_name}), % к цене за +1 единицу ===')
for k, v in insights.items():
    print(f'  {k:<24}: {v:+8.4f}%')

# Масштабируем до «человеческих» величин: 100/200 кв. футов и 10 лет.
# В лог-пространстве эффекты складываются, поэтому k*b — корректная формула.
tsf_per_100 = pct_change(effects['TotalSF'], 100)
tsf_per_200 = pct_change(effects['TotalSF'], 200)
age_per_10 = pct_change(effects['HouseAge'], 10)
print(f'\n  TotalSF  +100 кв. футов : {tsf_per_100:+8.4f}%')
print(f'  TotalSF  +200 кв. футов : {tsf_per_200:+8.4f}%')
print(f'  HouseAge +10 лет        : {age_per_10:+8.4f}%')

# Сохраняем эффекты в metrics.json (пригодятся при защите работы)
metrics['insights_pct'] = {k: round(v, 4) for k, v in insights.items()}
metrics['insights_pct']['TotalSF_plus_100sf'] = round(float(tsf_per_100), 4)
metrics['insights_pct']['TotalSF_plus_200sf'] = round(float(tsf_per_200), 4)
metrics['insights_pct']['HouseAge_plus_10y'] = round(float(age_per_10), 4)
metrics['interpreted_model'] = interp_name
with io.open('models/metrics.json', 'w', encoding='utf-8') as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
print('\nЭффекты признаков добавлены в models/metrics.json')

# %%
# %%
# ============================================================
# 9.1. ОПРЕДЕЛЕНИЕ ФУНКЦИИ predict_price()
# ============================================================

# Базовый профиль «типичного дома»: медианы всех признаков по train.
# Используется как заполнитель для признаков, которые не передал пользователь.
train_defaults = X_all.median().to_dict()

def predict_price(house_data, model=None, scaler=None, feature_cols=None,
                  defaults=None):
    '''Предсказывает цену дома в долларах.

    Параметры
    ---------
    house_data : dict
        Характеристики дома, например {'OverallQual': 8, 'GrLivArea': 2000}.
        Ключи должны совпадать с именами в models/feature_cols.json.
    model : обученная модель sklearn (по умолчанию лучшая).
    scaler : обученный StandardScaler (по умолчанию глобальный scaler).
    feature_cols : список признаков в правильном порядке.
    defaults : dict значений по умолчанию (медианы train).

    Возвращает
    ----------
    float — предсказанная цена в долларах США.
    '''
    # Значения по умолчанию: лучшая модель, scaler и список признаков ноутбука
    model = model if model is not None else best_model
    scaler = scaler if scaler is not None else globals()['scaler']
    feature_cols = feature_cols if feature_cols is not None else globals()['feature_cols']
    defaults = defaults if defaults is not None else train_defaults

    # 1. Берём базовый профиль и накладываем на него переданные признаки
    row = dict(defaults)
    unknown = []
    for key, value in house_data.items():
        if key in feature_cols:
            row[key] = float(value)
        else:
            unknown.append(key)
    if unknown:
        print(f'  [!] Признаки проигнорированы (нет в модели): {unknown}')

    # 2. Формируем DataFrame с признаками строго в том порядке, что при обучении
    X_new = pd.DataFrame([[row[c] for c in feature_cols]], columns=feature_cols)

    # 3. Масштабируем ТЕМ ЖЕ scaler, что при обучении
    X_new_scaled = scaler.transform(X_new)

    # 4. Предсказание в лог-пространстве и возврат в доллары
    y_log_pred = float(model.predict(X_new_scaled)[0])
    return float(np.expm1(y_log_pred))


# Быстрая проверка работоспособности на «среднем» доме
test_price = predict_price({'OverallQual': 6, 'GrLivArea': 1500})
print(f'Проверка: дом OverallQual=6, GrLivArea=1500 -> ${test_price:,.0f}')
print(f'Медианная цена в train: ${np.median(y_real):,.0f}')

# %%
# %%
# ============================================================
# 9.2. ПЯТЬ ДЕМОНСТРАЦИОННЫХ ПРИМЕРОВ
# ============================================================

# Опорный год для расчёта возраста: медиана YrSold в данных (2006-2010)
REF_YEAR = int(train_df['YrSold'].median())
print(f'Опорный год для HouseAge: {REF_YEAR} (медиана YrSold)\n')

# Пять профилей домов: от дешёвого до элитного
demo_houses = [
    {'Профиль': 'Элитный',
     'OverallQual': 10, 'GrLivArea': 3800, 'TotalSF': 5600, 'HouseAge': REF_YEAR - 2015,
     'GarageCars': 4, 'TotalBath': 4.0, 'HasGarage': 1, 'HasFireplace': 1,
     'Has2ndFloor': 1, 'HasBsmt': 1, 'OverallQual_TotalSF': 56000},
    {'Профиль': 'Дорогой',
     'OverallQual': 9, 'GrLivArea': 2800, 'TotalSF': 4600, 'HouseAge': REF_YEAR - 2000,
     'GarageCars': 3, 'TotalBath': 3.5, 'HasGarage': 1, 'HasFireplace': 1,
     'Has2ndFloor': 1, 'HasBsmt': 1, 'OverallQual_TotalSF': 41400},
    {'Профиль': 'Средний',
     'OverallQual': 6, 'GrLivArea': 1500, 'TotalSF': 2500, 'HouseAge': REF_YEAR - 2000,
     'GarageCars': 2, 'TotalBath': 2.0, 'HasGarage': 1, 'HasFireplace': 0,
     'Has2ndFloor': 0, 'HasBsmt': 1, 'OverallQual_TotalSF': 15000},
    {'Профиль': 'Средний-',
     'OverallQual': 5, 'GrLivArea': 1200, 'TotalSF': 1800, 'HouseAge': REF_YEAR - 1985,
     'GarageCars': 1, 'TotalBath': 1.5, 'HasGarage': 1, 'HasFireplace': 0,
     'Has2ndFloor': 0, 'HasBsmt': 1, 'OverallQual_TotalSF': 9000},
    {'Профиль': 'Дешёвый',
     'OverallQual': 4, 'GrLivArea': 900, 'TotalSF': 1500, 'HouseAge': REF_YEAR - 1950,
     'GarageCars': 1, 'TotalBath': 1.0, 'HasGarage': 0, 'HasFireplace': 0,
     'Has2ndFloor': 0, 'HasBsmt': 1, 'OverallQual_TotalSF': 6000},
]

# Предсказания делаем для ВСЕХ четырёх линейных моделей + RF — для сравнения
model_labels = {'linear_regression': 'LinReg', 'ridge': 'Ridge',
                'lasso': 'Lasso', 'elasticnet': 'ElasticNet',
                'random_forest': 'RandForest'}

rows = []
for house in demo_houses:
    profile = house.pop('Профиль')
    row = {'Профиль': profile,
           'OverallQual': house['OverallQual'],
           'GrLivArea': house['GrLivArea'],
           'TotalSF': house['TotalSF'],
           'HouseAge': house['HouseAge'],
           'GarageCars': house['GarageCars'],
           'TotalBath': house['TotalBath']}
    for key, label in model_labels.items():
        row[label] = round(predict_price(house, model=models[key]), 0)
    rows.append(row)

demo_df = pd.DataFrame(rows)
demo_table = demo_df.rename(columns={c: f'{c}, $' for c in model_labels.values()})
print('\n=== ПРЕДСКАЗАНИЯ ДЛЯ 5 ПРОФИЛЕЙ ДОМОВ ===')
display(demo_table)

# Вывод в удобочитаемом виде для лучшей модели
print(f'\n=== ЦЕНЫ ПО ЛУЧШЕЙ МОДЕЛИ ({best_name}) ===')
for _, r in demo_df.iterrows():
    print(f'  {r["Профиль"]:<10} (кач={r["OverallQual"]:>2}, {r["GrLivArea"]:>4} кв.фут) '
          f'-> ${r[model_labels[best_name]]:>10,.0f}')

# Проверяем, насколько профили выходят за пределы обучающей выборки:
# чем дальше объект от данных, тем сильнее расходятся модели
oq_tsf_q99 = float(X_all['OverallQual_TotalSF'].quantile(0.99))
print('\n=== ПРОВЕРКА НА ЭКСТРАПОЛЯЦИЮ ===')
print(f'99-й перцентиль OverallQual_TotalSF в train: {oq_tsf_q99:,.0f}')
for _, r in demo_df.iterrows():
    val = float(r['OverallQual'] * r['TotalSF'])
    flag = 'внутри данных' if val <= oq_tsf_q99 else 'ВЫШЕ 99-го перцентиля'
    print(f'  {r["Профиль"]:<10} OverallQual_TotalSF = {val:>7,.0f} -> {flag}')

# %%
# %%
# ============================================================
# 10.1. СЕРИАЛИЗАЦИЯ МОДЕЛЕЙ И SCALER
# ============================================================

os.makedirs('models', exist_ok=True)

# 1. Лучшая модель — под отдельным «публичным» именем
joblib.dump(best_model, 'models/best_model.pkl')

# 2. Каждая модель под своим именем (требование структуры репозитория)
joblib.dump(models['linear_regression'], 'models/lr_model.pkl')
joblib.dump(models['ridge'], 'models/ridge_model.pkl')
joblib.dump(models['lasso'], 'models/lasso_model.pkl')
joblib.dump(models['elasticnet'], 'models/enet_model.pkl')
# RandomForest содержит 300 деревьев -> сжимаем, иначе файл ~31 МБ
joblib.dump(models['random_forest'], 'models/rf_model.pkl', compress=3)

# 3. Scaler — без него модель бесполезна: коэффициенты обучены на масштабированных данных
joblib.dump(scaler, 'models/scaler.pkl')

# 4. Полный препроцессор одним объектом: всё, что нужно для инференса
preprocessor = {
    'scaler': scaler,
    'feature_cols': feature_cols,
    'defaults': {k: float(v) for k, v in train_defaults.items()},
    'ordinal_maps': ORDINAL_MAPS,
    'quality_cols': QUALITY_COLS,
    'quality_map': QUAL_MAP,
    'nominal_cols': NOMINAL_COLS,
    'semantic_none_cols': SEMANTIC_NONE_CAT,
    'semantic_zero_cols': SEMANTIC_ZERO_NUM,
    'target_transform': 'log1p',
    'random_state': RANDOM_STATE,
}
joblib.dump(preprocessor, 'models/preprocessor.pkl')

print('=== СОХРАНЁННЫЕ ФАЙЛЫ ===')
for fname in sorted(os.listdir('models')):
    full = os.path.join('models', fname)
    print(f'  {fname:<22} {os.path.getsize(full):>9,} байт')

# %%
# %%
# ============================================================
# 10.2. ПРОВЕРКА: ЗАГРУЖАЕМ СОХРАНЁННЫЕ ФАЙЛЫ И СРАВНИВАЕМ ПРЕДСКАЗАНИЯ
# ============================================================

# Загружаем «с диска» — так же, как это сделает внешний пользователь
best_check = joblib.load('models/best_model.pkl')
scaler_check = joblib.load('models/scaler.pkl')
with io.open('models/feature_cols.json', encoding='utf-8') as f:
    feature_cols_check = json.load(f)

# Предсказания загруженной и исходной модели должны совпадать побитово
pred_original = best_model.predict(X_val_sc)
pred_loaded = best_check.predict(scaler_check.transform(X_val))

diff = np.abs(pred_original - pred_loaded).max()
print(f'Признаков загружено      : {len(feature_cols_check)}')
print(f'Максимальное расхождение : {diff:.2e}')
assert diff < 1e-9, 'Загруженная модель даёт другие предсказания!'
print('Проверка пройдена: загруженная модель идентична обученной.')

# Дополнительно: функция predict_price работает с загруженными объектами
price_loaded = predict_price({'OverallQual': 8, 'GrLivArea': 2200},
                             model=best_check, scaler=scaler_check,
                             feature_cols=feature_cols_check)
price_original = predict_price({'OverallQual': 8, 'GrLivArea': 2200})
print(f'\npredict_price с загруженными объектами: ${price_loaded:,.2f}')
print(f'predict_price с исходными объектами   : ${price_original:,.2f}')

# %%
# %%
# ============================================================
# 11.1. ЗАГРУЗКА МОДЕЛИ ПО RAW-ССЫЛКЕ GITHUB (С FALLBACK НА ЛОКАЛЬНЫЙ ФАЙЛ)
# ============================================================

# Базовый URL репозитория. ВНИМАНИЕ: путь обязан включать папку module-2-house-prices/
BASE_URL = ('https://raw.githubusercontent.com/KanishchevEI/ml-course-kanishchev/'
            'main/module-2-house-prices')

FILES = {
    'model': f'{BASE_URL}/models/best_model.pkl',
    'scaler': f'{BASE_URL}/models/scaler.pkl',
    'features': f'{BASE_URL}/models/feature_cols.json',
    'metrics': f'{BASE_URL}/models/metrics.json',
}

repo_objects = {}
load_source = None

try:
    # Пытаемся скачать всё по сети (таймаут 10 с, чтобы не ждать бесконечно)
    import requests

    for key, url in FILES.items():
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()      # 404 от заглушки KanishchevEI попадёт в except
        if key == 'features':
            repo_objects[key] = resp.json()
        elif key == 'metrics':
            repo_objects[key] = resp.json()
        else:
            repo_objects[key] = joblib.load(io.BytesIO(resp.content))
    load_source = 'github'
    print('Модель, scaler и метаданные загружены с GitHub по raw-ссылке.')

except Exception as exc:
    # Любая проблема (нет сети, 404, приватный репозиторий) -> локальный fallback
    print(f'Загрузка по сети не удалась: {type(exc).__name__}: {exc}')
    print('Переключаюсь на локальные файлы из папки models/ ...')

    repo_objects['model'] = joblib.load('models/best_model.pkl')
    repo_objects['scaler'] = joblib.load('models/scaler.pkl')
    with io.open('models/feature_cols.json', encoding='utf-8') as f:
        repo_objects['features'] = json.load(f)
    with io.open('models/metrics.json', encoding='utf-8') as f:
        repo_objects['metrics'] = json.load(f)
    load_source = 'local'
    print('Модель, scaler и метаданные загружены из локальной папки models/.')
    print('Команда для публикации (после git push) сделает тот же код рабочим по сети.')

print(f'\nИсточник загрузки: {load_source}')
print(f'Тип модели       : {type(repo_objects["model"]).__name__}')
print(f'Признаков        : {len(repo_objects["features"])}')
print(f'Лучшая модель в metrics.json: {repo_objects["metrics"]["best_model"]}')

# %%
# %%
# ============================================================
# 11.2. ПРОВЕРКА: ЗАГРУЖЕННАЯ МОДЕЛЬ ДАЁТ ТЕ ЖЕ ПРЕДСКАЗАНИЯ
# ============================================================

# Те же три дома, что в разделе 9 — результаты обязаны совпасть
check_houses = [
    {'name': 'Элитный', 'data': {'OverallQual': 10, 'GrLivArea': 3800, 'TotalSF': 5600}},
    {'name': 'Средний', 'data': {'OverallQual': 6, 'GrLivArea': 1500, 'TotalSF': 2500}},
    {'name': 'Дешёвый', 'data': {'OverallQual': 4, 'GrLivArea': 900, 'TotalSF': 1500}},
]

print('=== СРАВНЕНИЕ: МОДЕЛЬ ИЗ РЕПОЗИТОРИЯ vs ИСХОДНАЯ МОДЕЛЬ ===')
max_diff = 0.0
for house in check_houses:
    price_repo = predict_price(house['data'],
                               model=repo_objects['model'],
                               scaler=repo_objects['scaler'],
                               feature_cols=repo_objects['features'])
    price_orig = predict_price(house['data'])
    d = abs(price_repo - price_orig)
    max_diff = max(max_diff, d)
    print(f'  {house["name"]:<9}: из репозитория ${price_repo:>10,.0f} | '
          f'исходная ${price_orig:>10,.0f} | разница ${d:,.4f}')

print(f'\nМаксимальная разница: ${max_diff:,.6f}')
assert max_diff < 1.0, 'Предсказания загруженной модели не совпадают!'
print('Проверка пройдена: загрузка модели из репозитория работает корректно.')

# %%
# %%
# ============================================================
# 14.1. СБОРКА ПОЛНОГО ЛИСТИНГА КОДА (JUPYTEXT, РАЗДЕЛИТЕЛИ # %%)
# ============================================================

# Читаем исходный ноутбук с диска (nbconvert сохраняет его рядом)
with io.open('notebook.ipynb', encoding='utf-8') as f:
    nb_json = json.load(f)

chunks = []
for cell in nb_json['cells']:
    if cell['cell_type'] == 'code':
        src = ''.join(cell['source']).strip('\n')
        if src.strip():
            chunks.append('# %%\n' + src)

header = ('# module-2-house-prices — полный код ноутбука (Jupytext, разделители # %%).\n'
          '# Модуль 2: предобработка данных и регрессия на датасете House Prices.\n'
          '# Автор: Канищев Егор И., группа АСОиУбз-23-1.\n'
          '# Файл сгенерирован автоматически из notebook.ipynb.\n\n')
listing = header + '\n\n'.join(chunks) + '\n'

with io.open('examples/notebook_code_listing.py', 'w', encoding='utf-8') as f:
    f.write(listing)

print(f'Листинг кода собран: examples/notebook_code_listing.py')
print(f'  код-ячеек : {len(chunks)}')
print(f'  размер    : {os.path.getsize("examples/notebook_code_listing.py"):,} байт')

# Печатаем итоговый requirements.txt как часть приложения
print('\n=== requirements.txt ===')
with io.open('requirements.txt', encoding='utf-8') as f:
    print(f.read())

# Финальная сводка по всем артефактам модуля
print('=== АРТЕФАКТЫ МОДУЛЯ ===')
for folder in ('data', 'models', 'examples'):
    files = sorted(os.listdir(folder))
    print(f'\n{folder}/ ({len(files)} файлов):')
    for name in files:
        print(f'  {name:<32} {os.path.getsize(os.path.join(folder, name)):>10,} байт')
