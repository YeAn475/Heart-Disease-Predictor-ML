import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import warnings
warnings.filterwarnings('ignore')

# 페이지 설정
st.set_page_config(page_title="심부전 예측 프로젝트", page_icon="❤️", layout="wide")

st.title("❤️ 심부전 예측 프로젝트")
st.markdown("**Framingham Heart Study 데이터를 활용한 10년 내 심장질환 발생 예측**")

# 이상치 제거 함수
def remove_outliers_iqr(df, columns):
    df_clean = df.copy()
    for col in columns:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]
    return df_clean

# 데이터 로드 및 전처리
@st.cache_data
def load_and_preprocess():
    df = pd.read_csv('./dataset/framingham.csv')
    df_filled = df.fillna(df.mean())
    numeric_cols = ['age', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']
    df_clean = remove_outliers_iqr(df_filled, numeric_cols)
    return df, df_filled, df_clean

# 모델 학습
@st.cache_resource
def train_model(df_clean):
    X = df_clean.drop('TenYearCHD', axis=1)
    y = df_clean['TenYearCHD']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
    model.fit(X_train_scaled, y_train)
    
    return model, scaler, X, y, X_test_scaled, y_test

# 데이터 로드
df, df_filled, df_clean = load_and_preprocess()

# 모델 학습
model, scaler, X, y, X_test_scaled, y_test = train_model(df_clean)

# 탭 구성
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 데이터 탐색", "🔧 전처리", "📊 Feature Importance", "🎯 혼동행렬", "🔮 심부전 예측"
])

# ============ 탭 1: 데이터 탐색 ============
with tab1:
    st.header("📊 데이터 탐색")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("데이터 미리보기")
        st.dataframe(df.head(10), use_container_width=True)
    with col2:
        st.subheader("데이터 정보")
        st.write(f"**행 수:** {df.shape[0]}")
        st.write(f"**열 수:** {df.shape[1]}")
    
    st.subheader("기술 통계량")
    st.dataframe(df.describe(), use_container_width=True)
    
    # 타겟 분포
    st.subheader("타겟 변수 분포 (TenYearCHD)")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        df['TenYearCHD'].value_counts().plot(kind='bar', color=['#2ecc71', '#e74c3c'], ax=ax)
        ax.set_xlabel('TenYearCHD')
        ax.set_ylabel('Count')
        ax.set_xticklabels(['No CHD (0)', 'CHD (1)'], rotation=0)
        st.pyplot(fig)
    with col2:
        chd_ratio = df['TenYearCHD'].value_counts(normalize=True)
        st.metric("정상 비율", f"{chd_ratio[0]*100:.1f}%")
        st.metric("심장질환 비율", f"{chd_ratio[1]*100:.1f}%")
        st.warning("⚠️ 불균형 데이터입니다!")

# ============ 탭 2: 전처리 ============
with tab2:
    st.header("🔧 데이터 전처리")
    
    # 결측치 확인
    st.subheader("1. 결측치 확인")
    missing = df.isnull().sum()
    missing_df = pd.DataFrame({
        '결측치 수': missing,
        '결측치 비율(%)': (missing / len(df) * 100).round(2)
    })
    missing_df = missing_df[missing_df['결측치 수'] > 0]
    if len(missing_df) > 0:
        st.dataframe(missing_df, use_container_width=True)
    else:
        st.success("결측치가 없습니다!")
    
    # 결측치 처리
    st.subheader("2. 결측치 처리 (평균값 대체)")
    st.success("✅ 결측치를 평균값으로 대체 완료!")
    
    # 상관계수 히트맵
    st.subheader("3. 상관계수 히트맵")
    fig, ax = plt.subplots(figsize=(12, 10))
    corr_matrix = df_filled.corr()
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='RdBu_r', center=0, ax=ax)
    ax.set_title('Correlation Heatmap', fontsize=16)
    st.pyplot(fig)
    
    # TenYearCHD와의 상관관계
    st.subheader("4. TenYearCHD와의 상관관계")
    chd_corr = corr_matrix['TenYearCHD'].drop('TenYearCHD').sort_values(ascending=False)
    col1, col2 = st.columns(2)
    with col1:
        st.write("**양의 상관관계 Top 5**")
        st.dataframe(chd_corr.head(5))
    with col2:
        st.write("**음의 상관관계 Top 5**")
        st.dataframe(chd_corr.tail(5))
    
    # 이상치 제거
    st.subheader("5. 이상치 제거 (IQR 방법)")
    numeric_cols = ['age', 'totChol', 'sysBP', 'diaBP', 'BMI', 'heartRate', 'glucose']
    
    col1, col2, col3 = st.columns(3)
    col1.metric("제거 전", f"{len(df_filled)}개")
    col2.metric("제거 후", f"{len(df_clean)}개")
    col3.metric("제거된 데이터", f"{len(df_filled) - len(df_clean)}개")
    
    # 이상치 제거 전후 비교 박스플롯
    st.subheader("6. 이상치 제거 전후 비교 (Box Plot)")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    df_filled[numeric_cols].boxplot(ax=axes[0])
    axes[0].set_title('Before Outlier Removal', fontsize=14, fontweight='bold')
    axes[0].set_xticklabels(numeric_cols, rotation=45)
    
    df_clean[numeric_cols].boxplot(ax=axes[1])
    axes[1].set_title('After Outlier Removal', fontsize=14, fontweight='bold')
    axes[1].set_xticklabels(numeric_cols, rotation=45)
    
    plt.tight_layout()
    st.pyplot(fig)

# ============ 탭 3: Feature Importance ============
with tab3:
    st.header("📊 Feature Importance")
    
    st.subheader("Logistic Regression 계수")
    
    feature_names = X.columns.tolist()
    coefficients = model.coef_[0]
    
    coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefficients})
    coef_df['Abs_Coefficient'] = coef_df['Coefficient'].abs()
    coef_df = coef_df.sort_values(by='Abs_Coefficient', ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ['red' if c > 0 else 'blue' for c in coef_df['Coefficient']]
    sns.barplot(x='Coefficient', y='Feature', data=coef_df, palette=colors, ax=ax)
    ax.set_title('Logistic Regression Coefficients', fontsize=14)
    ax.axvline(x=0, color='black', linestyle='--')
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("🔴 **빨강**: 심장병 위험 증가 | 🔵 **파랑**: 심장병 위험 감소")
    
    st.subheader("계수 상세 테이블")
    st.dataframe(coef_df[['Feature', 'Coefficient']].round(4), use_container_width=True)

# ============ 탭 4: 혼동행렬 ============
with tab4:
    st.header("🎯 혼동행렬 (Confusion Matrix)")
    
    y_pred = model.predict(X_test_scaled)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("혼동행렬")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No CHD', 'CHD'])
        disp.plot(cmap='Blues', values_format='d', ax=ax)
        ax.set_title('Confusion Matrix - Logistic Regression')
        st.pyplot(fig)
    
    with col2:
        st.subheader("혼동행렬 해석")
        tn, fp, fn, tp = cm.ravel()
        st.markdown(f"""
        | 구분 | 값 | 설명 |
        |------|-----|------|
        | **TN** | {tn} | 정상 → 정상 ✅ |
        | **FP** | {fp} | 정상 → 심장병 ⚠️ |
        | **FN** | {fn} | 심장병 → 정상 ❌ |
        | **TP** | {tp} | 심장병 → 심장병 ✅ |
        """)
    
    st.subheader("상세 분류 리포트")
    report = classification_report(y_test, y_pred, target_names=['No CHD', 'CHD'], output_dict=True)
    report_df = pd.DataFrame(report).T
    st.dataframe(report_df.round(4), use_container_width=True)

# ============ 탭 5: 심부전 예측 ============
with tab5:
    st.header("🔮 심부전 예측")
    st.markdown("**개인 건강 정보를 입력하면 10년 내 심장질환 발생 위험을 예측합니다.**")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("👤 기본 정보")
        male = st.selectbox("성별", options=[0, 1], format_func=lambda x: "여성" if x == 0 else "남성")
        age = st.slider("나이", min_value=20, max_value=80, value=50)
        education = st.selectbox("교육 수준", options=[1, 2, 3, 4], 
                                  format_func=lambda x: {1: "고졸 미만", 2: "고졸", 3: "대학 재학", 4: "대졸 이상"}[x])
    
    with col2:
        st.subheader("🚬 생활 습관")
        currentSmoker = st.selectbox("현재 흡연 여부", options=[0, 1], 
                                      format_func=lambda x: "비흡연" if x == 0 else "흡연")
        cigsPerDay = st.slider("하루 흡연량 (개비)", min_value=0, max_value=70, value=0)
        BPMeds = st.selectbox("혈압약 복용", options=[0, 1], 
                               format_func=lambda x: "아니오" if x == 0 else "예")
    
    with col3:
        st.subheader("🏥 병력")
        prevalentStroke = st.selectbox("뇌졸중 이력", options=[0, 1], 
                                        format_func=lambda x: "없음" if x == 0 else "있음")
        prevalentHyp = st.selectbox("고혈압", options=[0, 1], 
                                     format_func=lambda x: "없음" if x == 0 else "있음")
        diabetes = st.selectbox("당뇨", options=[0, 1], 
                                 format_func=lambda x: "없음" if x == 0 else "있음")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💉 건강 수치")
        totChol = st.slider("총 콜레스테롤 (mg/dL)", min_value=100, max_value=600, value=200)
        sysBP = st.slider("수축기 혈압 (mmHg)", min_value=80, max_value=300, value=120)
        diaBP = st.slider("이완기 혈압 (mmHg)", min_value=40, max_value=150, value=80)
    
    with col2:
        st.subheader("📊 기타 수치")
        BMI = st.slider("BMI", min_value=15.0, max_value=50.0, value=25.0, step=0.1)
        heartRate = st.slider("심박수 (bpm)", min_value=40, max_value=150, value=75)
        glucose = st.slider("혈당 (mg/dL)", min_value=40, max_value=400, value=80)
    
    st.markdown("---")
    
    if st.button("🔍 심부전 위험 예측", type="primary", use_container_width=True):
        input_data = np.array([[male, age, education, currentSmoker, cigsPerDay, BPMeds,
                                prevalentStroke, prevalentHyp, diabetes, totChol, sysBP,
                                diaBP, BMI, heartRate, glucose]])
        
        input_scaled = scaler.transform(input_data)
        
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]
        
        st.markdown("---")
        st.subheader("📋 예측 결과")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if prediction == 0:
                st.success("### ✅ 저위험")
                st.write("10년 내 심장질환 발생 위험이 낮습니다.")
            else:
                st.error("### ⚠️ 고위험")
                st.write("10년 내 심장질환 발생 위험이 높습니다.")
        
        with col2:
            st.metric("정상 확률", f"{probability[0]*100:.1f}%")
        
        with col3:
            st.metric("심장질환 확률", f"{probability[1]*100:.1f}%")
        
        # 확률 시각화
        st.subheader("위험도 게이지")
        fig, ax = plt.subplots(figsize=(10, 2))
        ax.barh(['위험도'], [probability[1]], color='#e74c3c', height=0.5)
        ax.barh(['위험도'], [probability[0]], left=[probability[1]], color='#2ecc71', height=0.5)
        ax.set_xlim(0, 1)
        ax.set_xlabel('확률')
        ax.legend(['심장질환 위험', '정상'], loc='upper right')
        plt.tight_layout()
        st.pyplot(fig)
        
        # 주요 위험 요인 표시
        st.subheader("⚠️ 주의가 필요한 항목")
        warnings_list = []
        if age >= 60:
            warnings_list.append("• 나이가 60세 이상입니다.")
        if sysBP >= 140:
            warnings_list.append("• 수축기 혈압이 높습니다 (140 이상).")
        if totChol >= 240:
            warnings_list.append("• 총 콜레스테롤이 높습니다 (240 이상).")
        if glucose >= 126:
            warnings_list.append("• 혈당 수치가 높습니다 (126 이상).")
        if BMI >= 30:
            warnings_list.append("• BMI가 비만 범위입니다 (30 이상).")
        if currentSmoker == 1:
            warnings_list.append("• 현재 흡연 중입니다.")
        if diabetes == 1:
            warnings_list.append("• 당뇨가 있습니다.")
        if prevalentHyp == 1:
            warnings_list.append("• 고혈압이 있습니다.")
        
        if warnings_list:
            for w in warnings_list:
                st.warning(w)
        else:
            st.success("특별한 위험 요인이 발견되지 않았습니다!")
        
        st.info("💡 **참고**: 이 예측은 통계 모델에 기반한 것으로, 정확한 진단은 전문 의료진과 상담하세요.")