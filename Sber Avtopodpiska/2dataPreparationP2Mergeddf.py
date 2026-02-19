
import dill
import pandas as pd
import pickle
import time


from datetime import datetime
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score, classification_report, confusion_matrix
)
import warnings
warnings.filterwarnings('ignore')



# === 1. ЗАГРУЗКА И ПРЕДВАРИТЕЛЬНАЯ ОБРАБОТКА ===
def load_and_preprocess_data(filepath):
    """
    Загружает данные и выполняет предобработку:
    - Извлечение признаков из разрешения экрана
    - One-hot кодирование категориальных переменных
    - Frequency encoding для категориальных колонок
    - Генерация временных признаков
    """
    print("Загрузка данных...")
    with open('df_merged.pkl', 'rb') as f:
        df = pickle.load(f)

    # 1.1. Обработка разрешения экрана
    def get_device_type(res):
        if pd.isna(res) or res in ['(not set)', '0x0', '']:
            return 'unknown'
        try:
            w, h = map(int, res.split('x'))
            if w < 600 or h < 600:
                return 'mobile'
            elif w < 1200 and h < 800:
                return 'tablet'
            else:
                return 'desktop'
        except:
            return 'unknown'

    def get_orientation(res):
        if pd.isna(res) or res in ['(not set)', '0x0', '']:
            return 'unknown'
        try:
            w, h = map(int, res.split('x'))
            return 'portrait' if w < h else 'landscape'
        except:
            return 'unknown'

    def bin_resolution(res):
        if pd.isna(res) or res in ['(not set)', '0x0', '']:
            return 'unknown'
        try:
            w, h = map(int, res.split('x'))
            area = w * h
            if area < 300_000:
                return 'small'
            elif area < 1_000_000:
                return 'medium'
            else:
                return 'large'
        except:
            return 'unknown'

    print("Обработка разрешения экрана...")
    resolutions = df['device_screen_resolution'].copy()
    df['device_type'] = resolutions.apply(get_device_type)
    df['screen_orientation'] = resolutions.apply(get_orientation)
    df['resolution_bin'] = resolutions.apply(bin_resolution)

    # 1.2. One-hot кодирование
    print("One-hot кодирование...")
    df = pd.get_dummies(
        df,
        columns=['device_type', 'screen_orientation', 'resolution_bin'],
        prefix=['device', 'orientation', 'res_bin'],
        drop_first=False,
        dtype=int
    )

    # 1.3. Frequency encoding
    print("Frequency encoding...")
    freq_cols = [
        'device_brand', 'geo_country', 'geo_city', 'device_browser', 'device_os',
        'utm_keyword', 'utm_source', 'utm_medium', 'utm_campaign'
    ]
    for col in freq_cols:
        freq = df[col].value_counts(normalize=True)
        df[f'{col}_freq'] = df[col].map(freq).fillna(0)

    # 1.4. Временные признаки
    print("Генерация временных признаков...")
    df['visit_date'] = pd.to_datetime(df['visit_date'])
    df['visit_time'] = pd.to_datetime(df['visit_time'], format='%H:%M:%S').dt.time
    df['hour'] = df['visit_time'].apply(lambda t: t.hour)

    df['time_of_day'] = pd.cut(
        df['hour'],
        bins=[0, 6, 12, 18, 24],
        labels=['Ночь', 'Утро', 'День', 'Вечер'],
        include_lowest=True
    )
    df['time_of_day_num'] = df['time_of_day'].astype('category').cat.codes

    df['weekday'] = df['visit_date'].dt.dayofweek
    df['is_weekend'] = (df['weekday'] >= 5).astype('int8')

    df['month'] = df['visit_date'].dt.month
    season_map = {
        12: 'Зима', 1: 'Зима', 2: 'Зима',
        3: 'Весна', 4: 'Весна', 5: 'Весна',
        6: 'Лето', 7: 'Лето', 8: 'Лето',
        9: 'Осень', 10: 'Осень', 11: 'Осень'
    }
    df['season'] = df['month'].map(season_map)
    df['season_num'] = df['season'].astype('category').cat.codes

    df['week_of_year'] = df['visit_date'].dt.isocalendar().week.astype('int8')
    reference_date = pd.Timestamp('2021-12-31')
    df['days_since_reference'] = (reference_date - df['visit_date']).dt.days

    holiday_dates = pd.to_datetime([
        '2021-06-12',  # День России
        '2021-11-04',  # День народного единства
        '2021-12-31'   # Канун Нового года
    ])
    df['is_holiday'] = df['visit_date'].isin(holiday_dates).astype('int8')

    df['is_peak_hour'] = df['hour'].isin([10, 11, 19, 20]).astype('int8')
    df['hours_to_midnight'] = (24 - df['hour']) % 24
    df['is_morning'] = df['hour'].between(6, 11).astype('int8')
    df['is_evening'] = df['hour'].between(18, 22).astype('int8')

    # 1.5. Удаление избыточных столбцов
    columns_for_drop = [
        'session_id', 'client_id', 'visit_date', 'visit_time', 'visit_number',
        'utm_source', 'utm_medium', 'utm_campaign', 'utm_adcontent', 'utm_keyword',
        'device_category', 'device_os', 'device_brand', 'device_screen_resolution',
        'device_browser', 'geo_country', 'geo_city', 'time_of_day', 'season'
    ]
    df = df.drop(columns=columns_for_drop, errors='ignore')

    # 1.6. Оптимизация типов
    float_cols = [col for col in df.columns if col.endswith('_freq')]
    df[float_cols] = df[float_cols].astype('float32')

    print(f"Итоговые столбцы: {df.columns.tolist()}")
    print(f"Форма данных: {df.shape}")
    print(f"Типы данных:\n{df.dtypes.value_counts()}")
    return df




# === 2. РАЗДЕЛЕНИЕ ДАННЫХ И ОТБОР ПРИЗНАКОВ ===
def prepare_train_test(df, target_col, safe_features, test_size=0.3, random_state=42):
    """Разделяет данные и отбирает указанные признаки."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Проверка наличия всех требуемых признаков
    missing = set(safe_features) - set(X_train.columns)
    if missing:
        raise ValueError(f"Отсутствуют признаки в данных: {missing}")

    X_train_safe = X_train[safe_features].copy()
    X_test_safe = X_test[safe_features].copy()

    print("Признаки успешно отобраны!")
    print(f"X_train_safe.shape: {X_train_safe.shape}")
    print(f"X_test_safe.shape: {X_test_safe.shape}")

    return X_train_safe, X_test_safe, y_train, y_test


# === 3. НАСТРОЙКА И ОБУЧЕНИЕ МОДЕЛЕЙ ===
def setup_models():
    """Инициализирует пайплайны и модели для тестирования."""
    pipeline_lr = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(
            random_state=42,
            max_iter=2000,
            class_weight='balanced'
        ))
    ])

    pipeline_mlp = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', MLPClassifier(
            random_state=42,
            max_iter=1000,
            alpha=0.001,
            learning_rate='adaptive',
            hidden_layer_sizes=(100,)
        ))
    ])

    model_rf = RandomForestClassifier(
        random_state=42,
        class_weight='balanced',
        n_estimators=100,
        max_depth=10
    )

    models = {
        'LogisticRegression': pipeline_lr,
        'RandomForest': model_rf,
        'MLP': pipeline_mlp
    }
    return models


def tune_models(X_train, y_train, models):
    """Выполняет настройку гиперпараметров для каждой модели."""
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_models = {}
    cv_scores = {}

    param_grids = {
        'LogisticRegression': {
            'classifier__C': [0.1],
            'classifier__solver': ['saga']
        },
        'RandomForest': {
            'n_estimators': [100],
            'max_depth': [10],
            'min_samples_split': [5],
            'min_samples_leaf': [1]
        },
        'MLP': {
            'classifier__hidden_layer_sizes': [(100,)],
            'classifier__alpha': [0.01],
            'classifier__learning_rate': ['adaptive']
        }
    }

    for name, model in models.items():
        print(f"\n=== Настройка модели: {name} ===")
        start_time = time.time()

        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grids[name],
            cv=cv_strategy,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )

        try:
            grid_search.fit(X_train, y_train)
            best_models[name] = grid_search.best_estimator_
            cv_scores[name] = grid_search.best_score_

            print(f"Лучшие параметры: {grid_search.best_params_}")
            print(f"CV ROC-AUC: {grid_search.best_score_:.4f}")
            print(f"Время настройки: {time.time() - start_time:.2f} сек")

        except Exception as e:
            print(f"Ошибка при настройке {name}: {e}")

    return best_models, cv_scores


# === 4. ОЦЕНКА МОДЕЛЕЙ ===
def evaluate_model(best_models, cv_scores, X_test, y_test):
    """Оценивает лучшую модель на тестовой выборке."""
    # Выбор лучшей модели по CV
    best_model_name = max(cv_scores, key=cv_scores.get)
    best_model = best_models[best_model_name]

    print(f"\nЛучшая модель по CV: {best_model_name}")
    print(f"CV ROC-AUC лучшей модели: {cv_scores[best_model_name]:.4f}")

    # Предсказания на тесте
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    y_pred = best_model.predict(X_test)

    test_roc_auc = roc_auc_score(y_test, y_pred_proba)
    test_f1 = f1_score(y_test, y_pred)
    test_accuracy = accuracy_score(y_test, y_pred)

    print("\n=== Результаты на тесте ===")
    print(f"ROC-AUC: {test_roc_auc:.4f}")
    print(f"F1-score: {test_f1:.4f}")
    print(f"Accuracy: {test_accuracy:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    print("\nМатрица ошибок на тесте:")
    print(cm)

    # Проверка на переобучение
    cv_score = cv_scores[best_model_name]
    print(f"\nПроверка на переобучение:")
    print(f"CV ROC-AUC (тренировка): {cv_score:.4f}")
    print(f"Test ROC-AUC (тест): {test_roc_auc:.4f}")

    if abs(cv_score - test_roc_auc) < 0.02:
        print("Модель не переобучилась: разница CV и Test < 0.02")
    else:
        print("Возможное переобучение: разница CV и Test ≥ 0.02")

    diff = abs(cv_score - test_roc_auc)
    print(f"Разница CV − Test: {diff:.4f}")

    return best_model, test_roc_auc


# === 5. ОСНОВНАЯ ФУНКЦИЯ ===
def main():
    # Параметры
    filepath = 'df_merged.pkl'
    target_col = 'has_target_action'
    safe_features = [
        'device_desktop', 'device_mobile', 'device_tablet', 'device_unknown',
        'orientation_landscape', 'orientation_portrait', 'orientation_unknown',
        'res_bin_large', 'res_bin_medium', 'res_bin_small', 'res_bin_unknown',
        'device_brand_freq', 'geo_country_freq', 'geo_city_freq',
        'device_browser_freq', 'device_os_freq', 'utm_keyword_freq',
        'utm_source_freq', 'utm_medium_freq', 'utm_campaign_freq',
        'hour', 'time_of_day_num', 'weekday', 'is_weekend', 'month', 'season_num',
        'week_of_year', 'days_since_reference', 'is_holiday', 'is_peak_hour',
        'hours_to_midnight', 'is_morning', 'is_evening'
    ]

    # 1. Загрузка и предобработка
    df = load_and_preprocess_data(filepath)

    # 2. Разделение данных
    X_train, X_test, y_train, y_test = prepare_train_test(
        df, target_col, safe_features, test_size=0.3, random_state=42
    )

    # 3. Настройка моделей
    models = setup_models()
    best_models, cv_scores = tune_models(X_train, y_train, models)

    # 4. Оценка
    best_model, test_roc_auc = evaluate_model(best_models, cv_scores, X_test, y_test)

    # 5. Сохранение лучшей модели с метаданными
    best_model_name = max(cv_scores, key=cv_scores.get)
    model_filename = f'target_action_{best_model_name}.pkl'

    try:
        with open(model_filename, 'wb') as file:
            dill.dump({
                'model': best_models[best_model_name],  # берём лучшую модель
                'metadata': {
                    'name': 'Best classification model',
                    'author': 'Rafael',
                    'version':  "1.0",
                    'date': datetime.now(),
                    'type': best_model_name,
                    'cv_roc_auc': cv_scores[best_model_name],
                    'target_column': target_col,
                    'features': safe_features

                }
            }, file)
        print(f"\nЛучшая модель сохранена как: {model_filename}")
    except Exception as e:
        print(f"Ошибка при сохранении модели: {e}")

if __name__ == '__main__':
    main()
