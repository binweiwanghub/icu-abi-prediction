import joblib
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ---------------- 1. 页面基本设置 ----------------
st.set_page_config(page_title="ICU ABI Prediction System", layout="wide")

# 侧边栏语言切换选项
lang = st.sidebar.radio("🌐 Language / 语言", ["中文", "English"])

# ---------------- 2. 结局配置与模型路径映射 ----------------
OUTCOME_MAP = {
    "中文": {
        "结局 1：全因28天死亡": "models/outcome_28d_mortality_model.pkl",
        "结局 2：AKI (急性肾损伤)": "models/outcome_aki_model.pkl",
        "结局 3：肺炎": "models/outcome_pneumonia_model.pkl",
        "结局 4：脓毒症": "models/outcome_sepsis_model.pkl",
        "结局 5：谵妄": "models/outcome_delirium_model.pkl",
    },
    "English": {
        "Outcome 1: 28-day Mortality": "models/outcome_28d_mortality_model.pkl",
        "Outcome 2: AKI (Acute Kidney Injury)": "models/outcome_aki_model.pkl",
        "Outcome 3: Pneumonia": "models/outcome_pneumonia_model.pkl",
        "Outcome 4: Sepsis": "models/outcome_sepsis_model.pkl",
        "Outcome 5: Delirium": "models/outcome_delirium_model.pkl",
    }
}

# 界面多语言文本
TEXTS = {
    "中文": {
        "title": "ICU 急性脑损伤 (ABI) 多结局风险评估系统",
        "subtitle": "基于机器学习算法的临床风险预测模型",
        "outcome_header": "🎯 预测目标",
        "param_header": "📝 患者参数输入",
        "overview": "### 当前患者参数概览",
        "btn": "🚀 开始计算风险概率",
        "high": "高风险 (High Risk)",
        "low": "低风险 (Low Risk)",
        "result": "### 预测结果",
        "risk": "风险",
        "non_risk": "无风险",
        "prob": "风险概率",
        "file_err": "未找到对应的模型文件，请确保该模型已放入 models/ 文件夹中：",
    },
    "English": {
        "title": "ICU Acute Brain Injury (ABI) Multi-Outcome Prediction System",
        "subtitle": "Clinical Multi-Outcome Risk Assessment Model Based on Machine Learning",
        "outcome_header": "🎯 Target Outcome",
        "param_header": "📝 Input Patient Parameters",
        "overview": "### Current Patient Parameters Overview",
        "btn": "🚀 Predict Risk Probability",
        "high": "High Risk",
        "low": "Low Risk",
        "result": "### Prediction Result",
        "risk": "Risk",
        "non_risk": "Non-Risk",
        "prob": "Risk Prob",
        "file_err": "Model file not found. Please ensure it is placed in the models/ folder: ",
    }
}

# 特征变量中英文显示对照表
FEATURE_DICT = {
    "中文": {
        "Age": "年龄 (Age)",
        "GCS": "格拉斯哥昏迷评分 (GCS)",
        "Hematocrit": "红细胞压积 (Hematocrit)",
        "WBC": "白细胞计数 (WBC)",
        "Anion_gap": "阴离子间隙 (Anion Gap)",
        "Total_calcium": "总钙 (Total Calcium)",
        "Sodium": "血钠 (Sodium)",
        "PT": "凝血酶原时间 (PT)",
        "APTT": "活化部分凝血活酶时间 (APTT)",
        "Systolic_blood_pressure": "收缩压 (Systolic BP)",
        "Diastolic_blood_pressure": "舒张压 (Diastolic BP)",
        "Mean_arterial_pressure": "平均动脉压 (MAP)",
        "RDW_to_Platelet_Ratio": "RDW/血小板比值 (RPR)",
        "Glucose_Potassium_Ratio": "血糖/血钾比值 (GPR)",
        "BUN": "血尿素氮 (BUN)",
        "Sepsis": "脓毒症 (Sepsis)",
        "Vasopressor": "血管活性药物 (Vasopressor)",
        "Lactate": "乳酸 (Lactate)",
        "Aki": "急性肾损伤 (AKI)"
    },
    "English": {
        "Age": "Age",
        "GCS": "GCS Score",
        "Hematocrit": "Hematocrit",
        "WBC": "WBC",
        "Anion_gap": "Anion Gap",
        "Total_calcium": "Total Calcium",
        "Sodium": "Sodium",
        "PT": "PT",
        "APTT": "APTT",
        "Systolic_blood_pressure": "Systolic BP",
        "Diastolic_blood_pressure": "Diastolic BP",
        "Mean_arterial_pressure": "MAP",
        "RDW_to_Platelet_Ratio": "RDW/Platelet Ratio",
        "Glucose_Potassium_Ratio": "Glucose/Potassium Ratio",
        "BUN": "BUN",
        "Sepsis": "Sepsis",
        "Vasopressor": "Vasopressor",
        "Lactate": "Lactate",
        "Aki": "AKI"
    }
}

t = TEXTS[lang]

st.title(t["title"])
st.markdown(t["subtitle"])

# ---------------- 3. 模型缓存加载机制 ----------------
@st.cache_resource
def load_model(path):
    try:
        return joblib.load(path)
    except Exception:
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None

# ---------------- 4. 侧边栏交互选择 ----------------
st.sidebar.header(t["outcome_header"])
selected_outcome = st.sidebar.selectbox("Select/选择", list(OUTCOME_MAP[lang].keys()))
model_path = OUTCOME_MAP[lang][selected_outcome]

model = load_model(model_path)

if model is None:
    st.error(f"⚠️ {t['file_err']} `{model_path}`")
    st.stop()

# 自动解析模型包含的特征列表
if hasattr(model, "feature_names_in_"):
    features = list(model.feature_names_in_)
elif hasattr(model, "feature_name_"):
    features = list(model.feature_name_)
elif hasattr(model, "booster_"):
    features = list(model.booster_.feature_name())
else:
    st.error("未能自动读取模型特征列，请确认模型导出格式。")
    st.stop()

# 侧边栏动态构建输入框
st.sidebar.header(t["param_header"])
input_data = {}

for feature in features:
    label = FEATURE_DICT[lang].get(feature, feature)
    # 对分类二值变量自动生成下拉选择框，对其余连续变量生成数值输入框
    if feature in ["Sepsis", "Vasopressor", "Aki", "AKI"]:
        val = st.sidebar.selectbox(
            label, 
            options=[0, 1], 
            format_func=lambda x: f"0 (否/No)" if x == 0 else f"1 (是/Yes)"
        )
    else:
        val = st.sidebar.number_input(label, value=0.0, format="%.2f")
    input_data[feature] = val

input_df = pd.DataFrame([input_data])

# ---------------- 5. 主界面数据与可视化预测 ----------------
st.write(t["overview"])
st.dataframe(input_df, hide_index=True)

if st.button(t["btn"], type="primary"):
    # 确保特征列顺序与模型训练时完全对齐
    if hasattr(model, "feature_names_in_"):
        input_df = input_df[model.feature_names_in_]

    # 获取预测概率
    if hasattr(model, "predict_proba"):
        pred_prob = model.predict_proba(input_df)[0][1]
    else:
        pred_prob = model.predict(input_df)[0]

    # 设定判定阈值（可调，默认 0.15）
    threshold = 0.15
    risk_label = t["high"] if pred_prob >= threshold else t["low"]

    st.write("---")
    st.write(f"{t['result']}: **{risk_label}**")

    # ---------------- 6. 绘制环形图 (Donut Chart) ----------------
    fig, ax = plt.subplots(figsize=(6, 6))
    
    ratios = [pred_prob, 1 - pred_prob]
    labels = [t['risk'], t['non_risk']]
    colors = ['#ED0000', '#0099B4']  # 红蓝经典临床配色

    wedges, texts_pie, autotexts = ax.pie(
        ratios,
        colors=colors,
        labels=labels,
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.85,
        textprops={'fontsize': 14, 'weight': 'bold'}
    )

    centre_circle = plt.Circle((0, 0), 0.70, fc='white')
    fig.gca().add_artist(centre_circle)

    ax.text(
        0, 0, 
        f"{t['prob']}\n{pred_prob * 100:.1f}%", 
        ha='center', va='center', 
        fontsize=18, fontweight='bold', color='black'
    )

    ax.axis('equal')
    st.pyplot(fig)