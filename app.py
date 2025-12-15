import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# --- КОНСТАНТЫ И НАСТРОЙКИ ---

# Настройка страницы
st.set_page_config(page_title="Adult Income Prediction", layout="centered")

# Параметры лучшей модели (Gradient Boosting)
MODEL_PARAMS = {
    'n_estimators': 100,
    'max_depth': 5,
    'criterion': 'friedman_mse', 
    'max_features': 5,
    'random_state': 42
}
TARGET_COL = '>50K,<=50K'
NUMERIC_FEATURES = ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']

# Содержательные подписи для признаков (для удобства пользователя)
FEATURE_LABELS = {
    'age': '1. Возраст (лет)',
    'fnlwgt': '2. Финальный вес выборки (fnlwgt)',
    'education-num': '3. Уровень образования (число лет)',
    'capital-gain': '4. Прирост капитала (Capital Gain)',
    'capital-loss': '5. Потери капитала (Capital Loss)',
    'hours-per-week': '6. Часов работы в неделю'
}


# --- ФУНКЦИИ ДЛЯ ПОДГОТОВКИ ДАННЫХ И ОБУЧЕНИЯ ---

@st.cache_data
def load_and_preprocess_data(file_path):
    st.write("### ⚙️ Инициализация: Загрузка и подготовка данных...") 
    
    try:
        # Пытаемся прочитать, учитывая возможные пробелы после запятой
        df = pd.read_csv(file_path, skipinitialspace=True)
        st.write(f"✅ Файл загружен. Размер исходных данных: {df.shape}")
        
        # Проверка наличия колонок
        missing_cols = [col for col in NUMERIC_FEATURES if col not in df.columns]
        if missing_cols:
            st.error(f"❌ Ошибка: В файле не найдены числовые колонки: {missing_cols}")
            return None, None

        # Удаление строк с пропусками '?'
        df_clean = df.replace('?', np.nan).dropna()
        
        if df_clean.shape[0] == 0:
            st.error("❌ Внимание: После очистки данных не осталось строк! Проверьте формат CSV.")
            return None, None

        # Обработка целевой переменной
        if TARGET_COL not in df_clean.columns:
             st.error(f"❌ Колонка целевой переменной '{TARGET_COL}' не найдена.")
             return None, None

        # Преобразование таргета: 1 для '>50K', 0 для '<=50K'
        y = df_clean[TARGET_COL].apply(lambda x: 1 if '>50K' in str(x) else 0)
        X_num = df_clean[NUMERIC_FEATURES]
        
        st.write(f"🧹 Данные очищены и готовы к обучению: {X_num.shape[0]} объектов.")
        return X_num, y

    except FileNotFoundError:
        st.error(f"❌ Ошибка FileNotFoundError: Файл '{file_path}' не найден. Убедитесь, что он лежит рядом с app.py.")
        return None, None
    except Exception as e:
        st.error(f"❌ Произошла неожиданная ошибка при загрузке: {e}")
        return None, None

@st.cache_resource
def train_model(X, y):
    st.write("🧠 Обучение модели Gradient Boosting...")
    # 1. Обучение StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=NUMERIC_FEATURES)
    
    # 2. Обучение GradientBoostingClassifier
    model = GradientBoostingClassifier(**MODEL_PARAMS)
    model.fit(X_scaled_df, y)
    st.write("✅ Модель успешно обучена!")
    return scaler, model

# --- ОСНОВНАЯ ЛОГИКА STREAMLIT ---

st.title("💰 Прогноз годового дохода (> $50,000)")
st.caption("Модель: Gradient Boosting Classifier (ROC-AUC ≈ 0.8679)")


X_data, y_data = load_and_preprocess_data('data.adult.csv')

if X_data is not None and not X_data.empty:
    # Обучаем модель при условии, что данные загружены
    scaler, model = train_model(X_data, y_data)
    
    st.success("Система готова к работе. Введите параметры на боковой панели.")
    st.markdown("---")

    # --- ИНТЕРФЕЙС ВВОДА ДАННЫХ (БОКОВАЯ ПАНЕЛЬ) ---
    
    st.sidebar.header("Ввод данных пользователя")
    st.sidebar.markdown("Передвиньте ползунки для настройки параметров человека:")

    input_data = {}
    for col in NUMERIC_FEATURES:
        # **Используем содержательный лейбл**
        label = FEATURE_LABELS.get(col, col) 
        
        min_val = int(X_data[col].min())
        max_val = int(X_data[col].max())
        # Используем медиану или среднее в качестве значения по умолчанию
        avg_val = int(X_data[col].median()) if col in ['fnlwgt'] else int(X_data[col].mean())
        
        # Создание слайдера
        input_data[col] = st.sidebar.slider(
            label,                      
            min_val, 
            max_val, 
            avg_val
        )

    input_df = pd.DataFrame([input_data])
    
    # --- ВЫВОД ВВЕДЕННЫХ ДАННЫХ ---
    
    st.subheader('Введенные параметры')
    # Для красивого отображения меняем названия колонок на содержательные
    display_df = input_df.rename(columns=FEATURE_LABELS)
    st.dataframe(display_df.T, use_container_width=True) # Транспонируем для лучшей читаемости

    # --- ПРЕДСКАЗАНИЕ ---
    
    # 1. Масштабирование введенных данных
    input_scaled = scaler.transform(input_df)
    
    # 2. Предсказание вероятности
    prediction_proba = model.predict_proba(input_scaled)[:, 1]
    probability = prediction_proba[0]
    
    # 3. Вывод результата
    st.subheader('🔮 Результат прогноза')
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            label="Вероятность дохода > $50K", 
            value=f"{probability:.2%}"
        )

    with col2:
        if probability > 0.5:
            st.success("Прогноз: Доход, вероятно, превысит $50,000.")
        else:
            st.warning("Прогноз: Доход, вероятно, не превысит $50,000.")
            
    st.markdown("---")
    
else:
    st.error("### ❌ Приложение не может запуститься из-за ошибок при загрузке или обработке данных.")
    st.info("Проверьте вывод выше на предмет сообщений '❌ Ошибка' для диагностики.")