import pandas as pd
import pickle


# 1. Загрузка данных
df_sessions = pd.read_csv(
    'ga_sessions.csv',
    dtype={'utm_keyword': str},
    low_memory=False
)

df_hits = pd.read_csv('ga_hits.csv')

#  Убеждаемся, что в хитах нет пустых session_id
assert df_hits['session_id'].notna().all(), "Есть пустые session_id в хитах!"

print("Сессии:", df_sessions.shape)
print("Хиты:", df_hits.shape)

# 2. Анализ пропусков
def print_null_percent(df, name):
    print(f"\nПропуски в {name} (%, отсортировано по убыванию):")
    print((df.isnull().mean().round(4) * 100).sort_values(ascending=False))

print_null_percent(df_sessions, "сессиях")
print_null_percent(df_hits, "хитах")

# 3. Удаление бесполезных столбцов
df_sessions.drop(columns=['device_model'], inplace=True)
df_hits.drop(columns=['hit_date'], inplace=True)  # дублирует visit_date

# 4. Заполнение пропусков
# Сессии
df_sessions['utm_keyword'] = df_sessions['utm_keyword'].fillna('not_set')
df_sessions['device_os'] = df_sessions['device_os'].fillna('unknown')
df_sessions['device_brand'] = df_sessions['device_brand'].fillna('unknown')
df_sessions['utm_adcontent'] = df_sessions['utm_adcontent'].fillna('not_set')

# Хиты
df_hits['hit_time'] = pd.to_numeric(df_hits['hit_time'], errors='coerce')
df_hits['hit_referer'] = df_hits['hit_referer'].fillna('direct')
df_hits['event_label'] = df_hits['event_label'].fillna('not_set')

# 5. Приведение типов
df_sessions['visit_date'] = pd.to_datetime(df_sessions['visit_date'])
df_sessions['visit_number'] = pd.to_numeric(df_sessions['visit_number'], errors='coerce').astype('int32')
df_hits['hit_number'] = pd.to_numeric(df_hits['hit_number'], errors='coerce')

df_sessions['session_id'] = df_sessions['session_id'].astype(str)
df_hits['session_id'] = df_hits['session_id'].astype(str)

# 6. Проверка дубликатов
print("Дубликаты в сессиях:", df_sessions.duplicated().sum())
print("Дубликаты в хитах:", df_hits.duplicated().sum())
print("Дубли session_id в сессиях:", df_sessions['session_id'].duplicated().sum())
print("Дубли session_id в хитах:", df_hits['session_id'].duplicated().sum())

assert df_sessions['session_id'].is_unique, "В df_sessions есть дубликаты session_id!"


df_hits.event_category.unique()
print("Столбцы:", df_sessions.columns.tolist())
print("Столбцы:", df_hits.columns.tolist())
print("Типы:", df_sessions.dtypes)
print("Типы:", df_hits.dtypes)
print("Пропуски:", df_sessions.isnull().sum())
print("Пропуски:", df_hits.isnull().sum())

# 2. Определяем целевые действия
target_actions = [
    'sub_car_claim_click',
    'sub_car_claim_submit_click',
    'sub_open_dialog_click',
    'sub_custom_question_submit_click',
    'sub_call_number_click',
    'sub_callback_submit_click',
    'sub_submit_success',
    'sub_car_request_submit_click'
]

# 4. Агрегация хитов по session_id (без бинарных флагов по категориям)
agg_dict = {
    'total_hits': ('hit_number', 'count'),
    'max_hit_depth': ('hit_number', 'max'),
    'unique_pages': ('hit_page_path', 'nunique'),
    'non_direct_hits': ('hit_referer', lambda x: (x != 'direct').sum())
}

hits_aggregated = df_hits.groupby('session_id').agg(**agg_dict).reset_index()

# 5. Объединение сессионных данных с агрегированными хитами
df_merged = pd.merge(
    df_sessions,
    hits_aggregated,
    on='session_id',
    how='left',
    suffixes=('', '_agg')
)

# 6. Добавляем флаг целевого действия
df_hits['is_target'] = df_hits['event_action'].isin(target_actions)
has_target = df_hits.groupby('session_id')['is_target'].any().astype('int16')

df_merged = df_merged.merge(
    has_target.reset_index(name='has_target_action'),
    on='session_id',
    how='left'
)

# 7. Заполняем пропуски для числовых столбцов
numeric_cols = [
    'total_hits',
    'max_hit_depth',
    'unique_pages',
    'non_direct_hits',
    'has_target_action'
]

# Проверяем наличие столбцов и заполняем пропуски
for col in numeric_cols:
    if col not in df_merged.columns:
        df_merged[col] = 0

df_merged[numeric_cols] = df_merged[numeric_cols].fillna(0).astype('int8')

# 8. Проверка
print("Форма df_merged:", df_merged.shape)
print("\nКлючевые столбцы:")
print(df_merged.columns.tolist())

print("\nПример данных:")
print(df_merged[['session_id', 'total_hits', 'unique_pages', 'has_target_action']].head())
print_null_percent(df_merged, "сессиях")

# 1. Для столбцов с малым % пропусков — удаляем строки
df_merged = df_merged.dropna(subset=['utm_source'])

# 2. Для столбцов со средним % пропусков — заполняем mode
mode_value = df_merged['utm_campaign'].mode()[0]
df_merged.loc[:, 'utm_campaign'] = df_merged['utm_campaign'].fillna(mode_value)

# Проверка: пропусков больше нет
print(df_merged[['utm_source', 'utm_campaign']].isna().sum())

df_merged.columns

# Список столбцов, которые нужно перевести в category
categorical_cols = [
    'utm_source',
    'utm_medium',
    'utm_campaign',
    'utm_adcontent',
    'utm_keyword',
    'device_category',
    'device_os',
    'device_brand',
    'device_screen_resolution',
    'device_browser',
    'geo_country',
    'geo_city'
]

for col in categorical_cols:
    df_merged[col] = df_merged[col].astype('category')

print("Столбцы:", df_merged.columns.tolist())
print("Типы:", df_merged.dtypes)
print("Пропуски:", df_merged.isnull().sum())

df_merged.info()

with open('df_merged.pkl', 'wb') as f:
    pickle.dump(df_merged, f)

    df_merged.has_target_action.unique()

df_merged.head()