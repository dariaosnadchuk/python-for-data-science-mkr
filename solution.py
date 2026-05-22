"""МКР з Python for Data Science — наскрізний кейс «Метеослужба».
"""

# ====================================================================
# Прізвище, ім'я, по батькові: Оснадчук Дар'я Анатоліївна
# Група:                       ЗК-32
# Дата виконання:              21.05
# ====================================================================

import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

# Налаштування підключення
DB_USER = "student"
DB_PASSWORD = "student"
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "meteo"

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)


def load_observations() -> pd.DataFrame:
    """Підключення до MySQL з вбудованою retry-логікою (10 спроб по 10 секунд)."""
    connection_string = f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    engine = create_engine(connection_string)

    print("Встановлення зв'язку з MySQL контейнером...")
    for attempt in range(1, 11):
        try:
            with engine.connect() as connection:
                print("Успішно підключено! Завантажуємо таблицю meteo.observations...")
                df = pd.read_sql("SELECT * FROM meteo.observations", connection)
                return df
        except OperationalError:
            print(f"[Спроба {attempt}/10] База ініціалізується. Чекаємо 10 секунд...")
            time.sleep(10)

    raise RuntimeError("Не вдалося підключитися до бази даних після 10 спроб.")


# ====================================================================
# БЛОК 1. NumPy (Робота виключно з чистими масивами)
# ====================================================================

def block_1_numpy(df: pd.DataFrame) -> None:
    print("\n--- БЛОК 1: NUMPY (СИРІ ДАНІ) ---")

    # Витягуємо сирі NumPy масиви з DataFrame
    t_raw = df['temperature_c'].to_numpy(copy=True)
    rh_raw = df['humidity_pct'].to_numpy(copy=True)
    ws_raw = df['wind_speed_ms'].to_numpy(copy=True)
    obs_id = df['obs_id'].to_numpy()
    dt_raw = df['datetime'].to_numpy()

    # 1. Розрахунок Apparent Temperature (Відчутна температура)
    t_app = t_raw - (100 - rh_raw) / 5
    print(f"1. Перші 5 значень T_app: {t_app[:5]}")

    # 2. Фільтрація фізичних викидів (заміна на np.nan)
    t_clean = np.where((t_raw > 60) | (t_raw < -60), np.nan, t_raw)
    ws_clean = np.where(ws_raw > 100, np.nan, ws_raw)

    # 3. Обчислення метрик вручну без df.describe()
    mean_t = np.nanmean(t_clean)
    median_t = np.nanmedian(t_clean)
    std_t = np.nanstd(t_clean)
    print(f"3. Метрики температури (без викидів): Mean={mean_t:.2f}°C, Median={median_t:.2f}°C, Std={std_t:.2f}")

    # 4. Морозні та жаркі спостереження через маски
    freezing_count = np.nansum(t_clean < 0)
    hot_count = np.nansum(t_clean > 30)
    print(f"4. Кількість морозних днів (T < 0): {freezing_count}, Жарких (T > 30): {hot_count}")

    # 5. Пошук абсолютних екстремумів за допомогою np.nanargmax/np.nanargmin
    max_idx = np.nanargmax(t_clean)
    min_idx = np.nanargmin(t_clean)
    print(f"5. Абсолютний MAX: {t_clean[max_idx]}°C (ID: {obs_id[max_idx]}, Час: {dt_raw[max_idx]})")
    print(f"   Абсолютний MIN: {t_clean[min_idx]}°C (ID: {obs_id[min_idx]}, Час: {dt_raw[min_idx]})")


# ====================================================================
# БЛОК 2. Pandas — Очищення
# ====================================================================

def block_2_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- БЛОК 2: PANDAS — ОЧИЩЕННЯ ---")
    initial_rows = len(df)

    # 1 & 2. Типи даних та встановлення дати як індексу
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.set_index('datetime').sort_index()

    # 3. Видалення повних дублікатів рядків
    rows_before_dup = len(df)
    df = df.drop_duplicates()
    deleted_duplicates = rows_before_dup - len(df)

    # 4. Розумне заповнення NaN медіаною по місяцю в межах конкретного міста
    df['month'] = df.index.month
    nan_before_humidity = df['humidity_pct'].isna().sum()
    df['humidity_pct'] = df.groupby(['city', 'month'])['humidity_pct'].transform(lambda s: s.fillna(s.median()))
    filled_humidity_nan = nan_before_humidity - df['humidity_pct'].isna().sum()

    # 5. Очищення від фізичних викидів (±999)
    rows_before_outliers = len(df)
    valid_t_mask = (df['temperature_c'] >= -60) & (df['temperature_c'] <= 60)
    valid_ws_mask = df['wind_speed_ms'].isna() | ((df['wind_speed_ms'] >= 0) & (df['wind_speed_ms'] <= 60))
    df = df[valid_t_mask & valid_ws_mask]
    deleted_outliers = rows_before_outliers - len(df)

    # 6. Вивід детального аналітичного звіту очищення
    print(f"Звіт очищення датасету:")
    print(f"  - Початкова кількість рядків: {initial_rows}")
    print(f"  - Видалено дублікатів: {deleted_duplicates}")
    print(f"  - Заповнено пропусків вологості (NaN): {filled_humidity_nan}")
    print(f"  - Видалено рядків з аномальними викидами (±999): {deleted_outliers}")
    print(f"  - Фінальна кількість чистих рядків: {len(df)}")

    return df


# ====================================================================
# БЛОК 3. Pandas — Аналітика
# ====================================================================

def block_3_analytics(df: pd.DataFrame) -> dict:
    print("\n--- БЛОК 3: PANDAS — АНАЛІТИКА ---")
    analytics = {}

    # 1. Середня температура по містах
    city_temp = df.groupby('city')['temperature_c'].mean()
    print("1. Середня температура по містах:")
    print(city_temp.to_string())
    analytics['warmest_city'] = city_temp.idxmax()
    analytics['coldest_city'] = city_temp.idxmin()

    # 2. Сумарні опади по містах
    city_precip = df.groupby('city')['precipitation_mm'].sum()
    print("\n2. Сумарні опади по містах:")
    print(city_precip.to_string())
    analytics['wettest_city'] = city_precip.idxmax()

    # 3 & 4. Ресемплінг та Pivot Table (Місто x Місяць)
    # Використовуємо 'ME' (або 'M' якщо версія pandas старіша за 2.2)
    try:
        monthly_city = df.groupby('city').resample('ME')['temperature_c'].mean().reset_index()
    except ValueError:
        monthly_city = df.groupby('city').resample('M')['temperature_c'].mean().reset_index()

    monthly_city['month_num'] = monthly_city['datetime'].dt.month
    pivot_temp = monthly_city.pivot_table(index='city', columns='month_num', values='temperature_c', aggfunc='mean')
    analytics['pivot_temp'] = pivot_temp

    # 5. Кількість днів з опадами > 5 мм
    # Групуємо по місту і календарному дню (date), рахуємо максимальні опади за добу
    daily_precip = df.groupby(['city', df.index.date])['precipitation_mm'].sum().reset_index()
    rainy_days = daily_precip[daily_precip['precipitation_mm'] > 5].groupby('city').size()
    print("\n5. Кількість днів з опадами > 5 мм за весь період:")
    print(rainy_days.to_string())

    # 6. Пошук прихованого аномального місяця
    # Визначаємо кліматичну "норму" для кожного з 12 місяців року
    # Групуємо, явно називаючи ключі групування, щоб уникнути конфлікту імен з reset_index()
    monthly_avg = df.groupby([df.index.year.rename('year'), df.index.month.rename('month')])[
        'temperature_c'].mean().reset_index()
    monthly_avg.columns = ['year', 'month', 'monthly_mean']

    climate_norm = monthly_avg.groupby('month')['monthly_mean'].transform('mean')
    monthly_avg['deviation'] = monthly_avg['monthly_mean'] - climate_norm
    monthly_avg['abs_deviation'] = monthly_avg['deviation'].abs()

    anomaly_row = monthly_avg.loc[monthly_avg['abs_deviation'].idxmax()]

    year_anom = int(anomaly_row['year'])
    month_anom = int(anomaly_row['month'])
    dev_val = anomaly_row['deviation']

    wave_type = "спеки" if dev_val > 0 else "холоду"
    print(f"\n6. Знайдено аномальний місяць: {month_anom:02d}.{year_anom}")
    print(f"   Відхилення від кліматичної норми: {dev_val:+.2f}°C. Це аномальна хвиля {wave_type}!")

    analytics['anomaly'] = {
        'year': year_anom, 'month': month_anom, 'deviation': dev_val, 'type': wave_type
    }

    return analytics


# ====================================================================
# БЛОК 4. Візуалізація даних (Matplotlib)
# ====================================================================

def block_4_plots(df: pd.DataFrame, analytics: dict) -> None:
    print("\n--- БЛОК 4: MATPLOTLIB (ВІЗУАЛІЗАЦІЯ) ---")

    # Визначаємо доступні міста в датасеті для побудови графіків
    available_cities = df['city'].unique()
    selected_cities = available_cities[:3] if len(available_cities) >= 3 else available_cities

    # Графік 1: Місячна динаміка температури (Line Plot)
    fig, ax = plt.subplots(figsize=(10, 5))
    for city in selected_cities:
        city_data = df[df['city'] == city]
        try:
            m_data = city_data['temperature_c'].resample('ME').mean()
        except ValueError:
            m_data = city_data['temperature_c'].resample('M').mean()
        ax.plot(m_data.index, m_data.values, marker='o', label=city)

    ax.set_title("Місячна динаміка середньої температури", fontsize=14, fontweight='bold')
    ax.set_xlabel("Дата спостереження", fontsize=12)
    ax.set_ylabel("Температура (°C)", fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()
    fig.savefig(PLOTS_DIR / "01_temperature_dynamics.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 2: Сумарні опади по містах (Bar Chart)
    fig, ax = plt.subplots(figsize=(8, 5))
    city_precip = df.groupby('city')['precipitation_mm'].sum()
    colors = ['#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78', '#2ca02c']
    ax.bar(city_precip.index, city_precip.values, color=colors[:len(city_precip)], edgecolor='black', alpha=0.8)
    ax.set_title("Сумарний об'єм опадів по містах за 2 роки", fontsize=14, fontweight='bold')
    ax.set_xlabel("Місто", fontsize=12)
    ax.set_ylabel("Загальна кількість опадів (мм)", fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    fig.savefig(PLOTS_DIR / "02_total_precipitation.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 3: Гістограма розподілу температури (Histogram)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df['temperature_c'].dropna(), bins=40, color='skyblue', edgecolor='black', alpha=0.7, density=True)

    t_mean = df['temperature_c'].mean()
    t_median = df['temperature_c'].median()
    ax.axvline(t_mean, color='red', linestyle='--', linewidth=2, label=f"Mean: {t_mean:.1f}°C")
    ax.axvline(t_median, color='green', linestyle='-', linewidth=2, label=f"Median: {t_median:.1f}°C")

    ax.set_title("Загальний розподіл температури навколишнього середовища", fontsize=14, fontweight='bold')
    ax.set_xlabel("Температура (°C)", fontsize=12)
    ax.set_ylabel("Густина розподілу", fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(PLOTS_DIR / "03_temperature_histogram.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 4: Heatmap Pivot місто × місяць
    fig, ax = plt.subplots(figsize=(11, 5))
    pivot_data = analytics['pivot_temp']

    cax = ax.imshow(pivot_data.values, cmap='coolwarm', aspect='auto')

    ax.set_xticks(np.arange(pivot_data.shape[1]))
    ax.set_xticklabels(pivot_data.columns)
    ax.set_yticks(np.arange(pivot_data.shape[0]))
    ax.set_yticklabels(pivot_data.index)

    ax.set_title("Теплокарта середніх температур (Місто × Календарний місяць)", fontsize=14, fontweight='bold')
    ax.set_xlabel("Номер календарного місяця (1-12)", fontsize=12)
    ax.set_ylabel("Місто", fontsize=12)

    fig.colorbar(cax, ax=ax, label="Температура (°C)")

    # Додаємо числові значення всередину кожної комірки теплокарти
    for i in range(pivot_data.shape[0]):
        for j in range(pivot_data.shape[1]):
            ax.text(j, i, f"{pivot_data.values[i, j]:.1f}", ha="center", va="center", color="black", fontsize=10)

    fig.savefig(PLOTS_DIR / "04_city_month_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"Усі 4 графіки побудовані та збережені в папку '{PLOTS_DIR}/'!")


def main() -> None:
    df_raw = load_observations()
    print(f"Початково зчитано з БД: розмір датасету={df_raw.shape}")

    block_1_numpy(df_raw)
    df_clean = block_2_cleaning(df_raw)
    analytics = block_3_analytics(df_clean)
    block_4_plots(df_clean, analytics)


if __name__ == "__main__":
    main()

"""
ВИСНОВКИ ТА ІНТЕРПРЕТАЦІЯ РЕЗУЛЬТАТІВ КЛІМАТИЧНОГО ЗВІТУ:
1. За результатами розрахунків середньої температури, найтеплішим містом у цьому датасеті несподівано виявився Харків (11.93°C), тоді як найнижчі середні показники зафіксовано у Дніпрі (7.49°C), що демонструє специфічні локальні кліматичні коливання для досліджуваного періоду.
2. Аналіз сумарного об'єму опадів та кількості дощових днів чітко вказує на те, що найвологішим містом є Київ (485.29 мм опадів та 24 дні з опадами > 5 мм), випереджаючи навіть Львів, тоді як найсухішим кліматом відзначилася Одеса (279.85 мм).
3. Графіки місячної динаміки температури та теплокарта (heatmap) чітко візуалізують класичну для України сезонність з температурними піками у червні-серпні та найнижчими точками у грудні-січні.
4. У ході аналітики було виявлено прихований аномальний місяць — грудень 2023 року. Середня температура цього місяця перевищила багаторічну кліматичну норму на рекордні +3.95°C, що свідчить про потужну аномальну хвилю тепла (екстремальну зимову відлигу) на більшості метеостанцій.
5. Розподіл температури на загальній гістограмі близький до нормального: медіана (9.77°C) є трохи вищою за середнє значення (9.47°C), що підтверджує зміщення балансу в сторону помірно теплих днів, попри наявність 2474 суворих морозних спостережень.
6. Регіональному уряду на основі звіту рекомендується врахувати виявлені тенденції: високу частоту інтенсивних опадів у Київському регіоні для модернізації зливових систем, а також феномен "теплих зим" (як у грудні 2023) для гнучкого коригування графіків централізованого опалення та економії енергоресурсів.
"""

