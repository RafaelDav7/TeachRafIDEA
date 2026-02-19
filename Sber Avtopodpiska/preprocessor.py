import pandas as pd

def preprocess_input(df: pd.DataFrame) -> pd.DataFrame:
    """
    Преобразует входной DataFrame (из API) в признаки для модели.
    Не загружает данные с диска — работает только с переданным df.
    """
    # 1.1. Обработка разрешения экрана (как в вашем коде)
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
    df = pd.get_dummies(
        df,
        columns=['device_type', 'screen_orientation', 'resolution_bin'],
        prefix=['device', 'orientation', 'res_bin'],
        drop_first=False,
        dtype=int
    )

    # 1.3. Frequency encoding (только для колонок, которые есть в df)
    freq_cols = [
        'device_brand', 'geo_country', 'geo_city', 'device_browser', 'device_os',
        'utm_keyword', 'utm_source', 'utm_medium', 'utm_campaign'
    ]
    for col in freq_cols:
        if col in df.columns:  # проверяем наличие колонки
            freq = df[col].value_counts(normalize=True)
            df[f'{col}_freq'] = df[col].map(freq).fillna(0)

    # 1.4. Временные признаки (если есть visit_date и visit_time)
    if 'visit_date' in df.columns and 'visit_time' in df.columns:
        df['visit_date'] = pd.to_datetime(df['visit_date'])
        df['visit_time'] = pd.to_datetime(df['visit_time'], format='%H:%M:%S').dt.time
        df['hour'] = df['visit_time'].apply(lambda t: t.hour)
        # ... остальные временные признаки ...

    # 1.5. Удаление избыточных столбцов
    columns_for_drop = [
        'session_id', 'client_id', 'visit_date', 'visit_time', 'visit_number',
        'utm_adcontent', 'time_of_day', 'season'
    ]
    df.drop(columns=[col for col in columns_for_drop if col in df.columns], errors='ignore', inplace=True)


    # 1.6. Оптимизация типов
    float_cols = [col for col in df.columns if col.endswith('_freq')]
    df[float_cols] = df[float_cols].astype('float32')


    return df