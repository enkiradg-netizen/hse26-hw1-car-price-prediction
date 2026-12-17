from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Car Price Lab', page_icon='🚗', layout='wide')


@st.cache_resource
def load_model():
    # Загружаем только собственный доверенный pickle из репозитория.
    with (ROOT / 'model.pickle').open('rb') as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / 'eda_data.csv')


if not all((ROOT / name).is_file() for name in ['model.pickle', 'eda_data.csv']):
    st.error('Не найдены model.pickle или eda_data.csv. Сначала выполни ячейку экспорта в ноутбуке.')
    st.stop()

model = load_model()
df = load_data()
preprocessor = model.named_steps['preprocessor']
encoder = preprocessor.named_transformers_['encoder']
cat_features = ['fuel', 'seller_type', 'transmission', 'owner', 'seats']
numeric_features = ['year', 'km_driven', 'mileage', 'engine', 'max_power']
options = dict(zip(cat_features, [values.tolist() for values in encoder.categories_]))
labels = {'year': 'Год выпуска', 'km_driven': 'Пробег, км', 'mileage': 'Экономичность, км/л или км/кг',
          'engine': 'Объём двигателя, см³', 'max_power': 'Мощность, bhp', 'fuel': 'Топливо',
          'seller_type': 'Тип продавца', 'transmission': 'Коробка передач', 'owner': 'Владельцы',
          'seats': 'Количество мест', 'selling_price': 'Цена продажи'}

st.title('🚗 Car Price Lab')
st.caption('HSE · Machine Learning · HW1 | Анализ и прогноз стоимости автомобилей')
section = st.sidebar.radio('Разделы', ['Overview', 'Exploratory Data Analysis', 'Price Prediction', 'Model Interpretation'])
st.sidebar.markdown('**Модель:** Ridge + StandardScaler + OneHotEncoder')
st.sidebar.caption('Учебный проект. Предсказание не является рыночной оценкой.')

if section == 'Overview':
    st.header('От данных к прогнозу')
    st.write('Сервис оценивает стоимость автомобиля по техническим характеристикам, типу топлива, продавцу и другим признакам. Модель обучена на тренировочной выборке.')
    a, b, c, d = st.columns(4)
    a.metric('R² · test', '0.6455', '+0.0513 vs baseline')
    b.metric('MSE · test', '2.038e11', '−12.64% vs baseline', delta_color='inverse')
    c.metric('Ошибка ≤ 10%', '24.8%', '+2.1 п.п.')
    d.metric('Объектов · train', f'{len(df):,}'.replace(',', ' '))
    st.caption('Метрики из экспериментов в ноутбуке. Они не пересчитываются на новых пользовательских объектах.')
    st.subheader('Сравнение моделей на тестовой выборке')
    results = pd.DataFrame({'Модель': ['Linear Regression', 'Linear Regression scaled', 'Lasso default', 'Lasso optimized', 'ElasticNet optimized', 'Ridge optimized'],
                            'R²': [0.594142, 0.594142, 0.594141, 0.581592, 0.570973, 0.645451],
                            'MSE': [2.332988e11, 2.332988e11, 2.332994e11, 2.405126e11, 2.466172e11, 2.038048e11],
                            'Business metric, %': [22.7, 22.7, 22.7, 23.5, 23.6, 24.8]}).set_index('Модель')
    st.dataframe(results.style.format({'R²': '{:.4f}', 'MSE': '{:.3e}', 'Business metric, %': '{:.1f}'}), width='stretch')
    st.bar_chart(results['R²'])
    st.info('Даже лучшая модель выходит за пределы допустимой ошибки 10% в 75.2% случаев. Используй прогноз как ориентир.')

elif section == 'Exploratory Data Analysis':
    st.header('Исследовательский анализ данных')
    st.caption('Все графики построены по очищенной тренировочной выборке.')
    selected = st.selectbox('Признак для анализа', numeric_features + ['selling_price'], format_func=lambda col: labels[col], index=5)
    left, right = st.columns(2)
    with left:
        st.subheader('Распределение')
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df[selected], bins=40, ax=ax, color='#147D92')
        ax.set(xlabel=labels[selected], ylabel='Количество автомобилей')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.subheader('Связь с ценой')
        feature = selected if selected != 'selling_price' else 'max_power'
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=df, x=feature, y='selling_price', alpha=0.35, s=16, ax=ax, color='#147D92')
        ax.set(xlabel=labels[feature], ylabel='Цена продажи')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.subheader('Корреляции числовых признаков')
    fig, ax = plt.subplots(figsize=(9, 6))
    corr = df[numeric_features + ['seats', 'selling_price']].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='vlag', vmin=-1, vmax=1, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption('Корреляция показывает линейную связь, но не доказывает причинность.')
    st.subheader('Категориальные признаки')
    category = st.selectbox('Категория', cat_features, format_func=lambda col: labels[col])
    summary = df.groupby(category)['selling_price'].agg(['count', 'median']).rename(columns={'count': 'Количество', 'median': 'Медианная цена'})
    st.bar_chart(summary['Медианная цена'])
    st.dataframe(summary, width='stretch')

elif section == 'Price Prediction':
    st.header('Оценка стоимости автомобиля')
    st.write('Заполни характеристики. Кодирование и стандартизация выполняются автоматически сохранённым пайплайном.')
    with st.form('prediction_form'):
        left, right = st.columns(2)
        values = {}
        with left:
            for col in numeric_features:
                default = float(df[col].median())
                if col in ['year', 'km_driven', 'engine']:
                    values[col] = st.number_input(labels[col], min_value=1 if col != 'km_driven' else 0, value=int(default), step=1, key=col)
                else:
                    values[col] = st.number_input(labels[col], min_value=0.0, value=default, step=0.1, key=col)
        with right:
            for col in cat_features:
                choices = options[col]
                mode = df[col].mode().iloc[0]
                index = choices.index(mode) if mode in choices else 0
                values[col] = st.selectbox(labels[col], choices, index=index, key=col)
        submitted = st.form_submit_button('Рассчитать стоимость', type='primary')
    if submitted:
        row = pd.DataFrame([values], columns=model.feature_names_in_)
        estimate = float(model.predict(row)[0])
        st.metric('Прогноз цены', f'{estimate:,.0f}'.replace(',', ' '))
        st.caption('В денежных единицах исходного датасета. Прогноз не является гарантией фактической цены.')
        outside = [labels[col] for col in numeric_features if not df[col].min() <= values[col] <= df[col].max()]
        if outside:
            st.warning('Вне диапазона тренировочных данных: ' + ', '.join(outside) + '. Надёжность прогноза может снижаться.')
        if estimate < 0:
            st.warning('Модель предсказала отрицательную цену. Это ограничение линейной регрессии; такой результат не следует использовать как оценку.')
        st.dataframe(row, width='stretch')
    st.info('На тестовой выборке 24.8% прогнозов имели относительную ошибку не более 10%. Это общая метрика, а не вероятность точности для конкретного автомобиля.')

else:
    st.header('Интерпретация модели')
    ridge = model.named_steps['ridge']
    names = preprocessor.get_feature_names_out()
    names = [name.split('__', 1)[-1] for name in names]
    coefs = pd.Series(np.asarray(ridge.coef_).ravel(), index=names, name='Коэффициент')
    st.caption(f'Выбранный alpha: {ridge.alpha:g} | Свободный член: {float(ridge.intercept_):,.0f}')
    limit = st.slider('Количество отображаемых коэффициентов', min_value=1, max_value=len(coefs), value=min(15, len(coefs)))
    top = coefs.loc[coefs.abs().nlargest(limit).index].sort_values()
    fig, ax = plt.subplots(figsize=(10, max(4, limit * 0.35)))
    ax.barh(top.index, top.values, color=['#147D92' if value >= 0 else '#D97757' for value in top])
    ax.axvline(0, color='gray', linewidth=0.8)
    ax.set_xlabel('Изменение предсказанной цены')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.write('Для числовых признаков коэффициент соответствует изменению на одно стандартное отклонение; для OneHot-признаков — переходу от исключённой базовой категории к указанной при прочих равных.')
    st.caption('Модули коэффициентов числовых и бинарных признаков не полностью сопоставимы: они имеют разный масштаб. Коэффициенты не доказывают причинность.')
    st.dataframe(coefs.loc[coefs.abs().sort_values(ascending=False).index].to_frame(), width='stretch')
    base = {col: categories[drop] for col, categories, drop in zip(cat_features, encoder.categories_, encoder.drop_idx_) if drop is not None}
    st.write('Базовые категории:', base)
