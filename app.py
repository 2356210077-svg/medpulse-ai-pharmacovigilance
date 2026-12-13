import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import re
import string
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE

# ==============================================================================
# 1. CẤU HÌNH TRANG & DESIGN SYSTEM CHUẨN HEALTHTECH SAAS
# ==============================================================================
st.set_page_config(
    page_title="MedPulse AI | Nền tảng Sàng lọc Thông tin Cảnh giác Dược",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    .stApp {
        background-color: #f4f7fa;
        background-image: 
            radial-gradient(at 0% 0%, rgba(20, 184, 166, 0.08) 0px, transparent 50%),
            radial-gradient(at 100% 0%, rgba(14, 165, 233, 0.08) 0px, transparent 50%),
            radial-gradient(at 50% 100%, rgba(99, 102, 241, 0.05) 0px, transparent 50%);
        color: #0f172a;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3.5rem;
        max-width: 1300px;
    }

    * {
        transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1);
    }

    section[data-testid="stSidebar"] {
        background-color: rgba(255, 255, 255, 0.94);
        backdrop-filter: blur(12px);
        border-right: 1px solid #e2e8f0;
    }

    .top-hero {
        background: linear-gradient(125deg, #0f766e 0%, #0284c7 60%, #1d4ed8 100%);
        padding: 30px 38px;
        border-radius: 26px;
        color: #ffffff;
        margin-bottom: 20px;
        box-shadow: 0 20px 40px -15px rgba(2, 132, 199, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.25);
        display: flex;
        justify-content: space-between;
        align-items: center;
        position: relative;
        overflow: hidden;
    }
    .top-hero::after {
        content: "";
        position: absolute;
        right: -60px;
        top: -60px;
        width: 280px;
        height: 280px;
        background: radial-gradient(circle, rgba(255,255,255,0.2) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }
    .hero-chip {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.9px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #34d399;
        border-radius: 50%;
        box-shadow: 0 0 8px #34d399;
    }
    .hero-main-title {
        font-size: 27px;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0 0 6px 0;
        color: #ffffff;
    }
    .hero-sub-text {
        font-size: 14px;
        color: #e0f2fe;
        margin: 0;
        opacity: 0.95;
    }
    .hero-stats-pill {
        background: rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.25);
        padding: 14px 22px;
        border-radius: 20px;
        text-align: right;
        min-width: 190px;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff !important;
        border-radius: 24px !important;
        border: 1px solid #e6edf5 !important;
        box-shadow: 0 10px 30px -10px rgba(15, 23, 42, 0.05), 0 2px 6px rgba(15, 23, 42, 0.02) !important;
        padding: 10px 14px !important;
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: #f8fafc !important;
        border: 1.5px solid #e2e8f0 !important;
        border-radius: 15px !important;
        min-height: 46px !important;
    }
    div[data-baseweb="select"] > div:hover,
    div[data-baseweb="input"] > div:hover {
        border-color: #0d9488 !important;
        background-color: #ffffff !important;
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.08) !important;
    }

    div.stButton > button {
        border-radius: 15px !important;
        font-weight: 600 !important;
        font-size: 13.5px !important;
        padding: 0.58rem 1.15rem !important;
        border: 1px solid #e2e8f0 !important;
        background-color: #ffffff !important;
        color: #334155 !important;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.03) !important;
        min-height: 45px !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        border-color: #0d9488 !important;
        color: #0f766e !important;
        background-color: #f0fdfa !important;
        box-shadow: 0 10px 20px -5px rgba(13, 148, 136, 0.14) !important;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%) !important;
        border: none !important;
        color: #ffffff !important;
        box-shadow: 0 8px 20px -4px rgba(2, 132, 199, 0.35) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        color: #ffffff !important;
        opacity: 0.96;
        transform: translateY(-2px);
    }

    .bento-hero-card {
        background: linear-gradient(145deg, #ffffff 0%, #f0fdfa 100%);
        border: 1px solid #ccfbf1;
        border-radius: 24px;
        padding: 28px 32px;
        height: 100%;
        box-shadow: 0 12px 30px -10px rgba(13, 148, 136, 0.08);
    }
    .mini-feature-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
        margin-top: 20px;
    }
    .mini-feature {
        background: #ffffff;
        padding: 16px;
        border-radius: 16px;
        border: 1px solid #e2e8f0;
    }
    .mini-feature:hover {
        transform: translateY(-3px);
        border-color: #5eead4;
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 20px;
    }
    .kpi-card {
        background: #ffffff;
        padding: 20px 22px;
        border-radius: 22px;
        border: 1px solid #e6edf5;
        box-shadow: 0 8px 24px -8px rgba(15, 23, 42, 0.05);
        position: relative;
        overflow: hidden;
    }
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 16px 32px -8px rgba(15, 23, 42, 0.09);
    }
    .kpi-label {
        font-size: 11.5px;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 28px;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.15;
        margin-bottom: 6px;
    }
    .kpi-sub {
        font-size: 12.5px;
        font-weight: 600;
    }

    .sec-title {
        font-size: 14px;
        font-weight: 800;
        color: #0f766e;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        margin: 16px 0 12px 0;
    }

    .status-pill-box {
        padding: 16px 22px;
        border-radius: 20px;
        margin-bottom: 20px;
        font-size: 14px;
        line-height: 1.65;
    }
    .status-insufficient {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 6px solid #64748b;
        color: #334155;
    }
    .status-danger {
        background: #fff1f2;
        border: 1px solid #fecdd3;
        border-left: 6px solid #e11d48;
        color: #9f1239;
    }
    .status-warning {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 6px solid #d97706;
        color: #92400e;
    }
    .status-safe {
        background: #ecfdf5;
        border: 1px solid #a7f3d0;
        border-left: 6px solid #10b981;
        color: #065f46;
    }

    .review-card {
        background: #ffffff;
        padding: 20px 24px;
        border-radius: 20px;
        border: 1px solid #e6edf5;
        margin-bottom: 14px;
        box-shadow: 0 6px 20px -6px rgba(15, 23, 42, 0.04);
    }
    .review-card:hover {
        border-color: #7dd3fc;
        transform: translateY(-2px);
        box-shadow: 0 12px 26px -6px rgba(2, 132, 199, 0.09);
    }
    .review-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
        padding-bottom: 8px;
        border-bottom: 1px solid #f1f5f9;
    }
    .review-badge {
        font-size: 11.5px;
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 999px;
    }
    .review-body {
        font-size: 14.5px;
        color: #1e293b;
        line-height: 1.65;
    }
    .hl-adr {
        background-color: #ffe4e6;
        color: #be123c;
        font-weight: 700;
        padding: 1px 6px;
        border-radius: 6px;
    }

    .drug-rec-card {
        background: #ffffff;
        padding: 18px 22px;
        border-radius: 20px;
        border: 1px solid #e6edf5;
        margin-bottom: 12px;
        box-shadow: 0 6px 18px -4px rgba(15, 23, 42, 0.04);
    }
    .drug-rec-card:hover {
        transform: translateY(-3px);
        border-color: #5eead4;
        box-shadow: 0 14px 26px -6px rgba(13, 148, 136, 0.1);
    }
    .doctor-disclaimer {
        background: linear-gradient(135deg, #f0f9ff 0%, #f0fdfa 100%);
        border: 1px solid #bae6fd;
        padding: 16px 20px;
        border-radius: 18px;
        color: #0c4a6e;
        font-size: 13.8px;
        line-height: 1.65;
        margin-top: 14px;
    }
    </style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. TIỀN XỬ LÝ DỮ LIỆU & PHÂN NHÓM DƯỢC LÝ
# ==============================================================================
def clean_html_artifacts(text):
    """Loại bỏ triệt để thẻ HTML và chuỗi rác 'users found this comment helpful'."""
    s = str(text).replace('&#039;', "'").replace('&quot;', '"').replace('&amp;', '&')
    s = re.sub(r'<.*?>', '', s)
    s = re.sub(r'\d+\s*users found this comment helpful\.?', '', s, flags=re.IGNORECASE)
    return re.sub(r'\s+', ' ', s).strip()

def clean_text(text):
    text = clean_html_artifacts(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    return text

def format_english_review(raw_text):
    """Làm sạch ký tự HTML và tô sáng từ khóa chỉ báo triệu chứng trong văn bản tiếng Anh."""
    cleaned = clean_html_artifacts(raw_text)
    snippet = cleaned[:420] + ("..." if len(cleaned) > 420 else "")

    adr_terms = [
        'headache', 'nausea', 'weight gain', 'pain', 'insomnia', 'depression',
        'anxiety', 'bleeding', 'fatigue', 'drowsiness', 'dizziness', 'diarrhea',
        'bloating', 'constipation', 'stomach', 'heartburn', 'heartbeat', 'suicidal'
    ]
    highlighted = snippet
    for term in adr_terms:
        highlighted = re.sub(
            rf"\b({re.escape(term)})\b",
            r'<span class="hl-adr">\1</span>',
            highlighted,
            flags=re.IGNORECASE
        )
    return highlighted

def classify_drug_group(condition_str, drug_name_str):
    text = f"{str(condition_str)} {str(drug_name_str)}".lower()
    if any(k in text for k in ['pain', 'fever', 'headache', 'migraine', 'arthritis', 'hapacol', 'panadol', 'efferalgan', 'alaxan', 'salonpas', 'voltaren', 'mobic', 'paracetamol', 'ibuprofen', 'acetaminophen', 'tramadol', 'naproxen', 'sốt', 'đau đầu', 'đau cơ', 'đau khớp', 'đau lưng']):
        return "Hạ sốt - Giảm đau - Cơ xương khớp"
    if any(k in text for k in ['cold', 'flu', 'cough', 'sinus', 'asthma', 'allergy', 'rhinitis', 'tiffy', 'decolgen', 'eugica', 'prospan', 'bảo thanh', 'strepsils', 'loratadin', 'telfast', 'aerius', 'otrivin', 'loratadine', 'cetirizine', 'cảm', 'cúm', 'ho', 'họng', 'dị ứng', 'nghẹt mũi']):
        return "Cảm cúm - Hô hấp - Dị ứng"
    if any(k in text for k in ['liver', 'stomach', 'diarrhea', 'gerd', 'ibs', 'constipation', 'ulcer', 'worm', 'boganic', 'berberin', 'smecta', 'phosphalugel', 'gaviscon', 'yumangel', 'motilium', 'enterogermina', 'oresol', 'fugacar', 'omeprazole', 'gan', 'dạ dày', 'tiêu chảy', 'trào ngược', 'vi sinh', 'điện giải', 'giun']):
        return "Tiêu hóa - Gan mật - Ký sinh trùng"
    if any(k in text for k in ['infection', 'bacterial', 'uti', 'acne', 'antibiotic', 'augmentin', 'zinnat', 'cefuroxim', 'azithromycin', 'klacid', 'amoxicillin', 'doxycycline', 'nhiễm khuẩn', 'viêm xoang', 'viêm họng', 'viêm phế quản']):
        return "Kháng sinh - Chống nhiễm khuẩn"
    if any(k in text for k in ['depression', 'anxiety', 'insomnia', 'bipolar', 'adhd', 'panic', 'circulation', 'hoạt huyết', 'an cung', 'lexapro', 'zoloft', 'xanax', 'prozac', 'sertraline', 'tuần hoàn não', 'tiền đình']):
        return "Thần kinh - Tuần hoàn não - Giấc ngủ"
    if any(k in text for k in ['birth control', 'contraception', 'diabetes', 'thyroid', 'menopause', 'corticoid', 'bảo xuân', 'medrol', 'nexplanon', 'mirena', 'nuvaring', 'metformin', 'nội tiết', 'kháng viêm']):
        return "Nội tiết - Sản phụ khoa - Miễn dịch"
    if any(k in text for k in ['blood pressure', 'hypertension', 'cholesterol', 'heart', 'coversyl', 'concor', 'lisinopril', 'atorvastatin', 'amlodipine', 'huyết áp', 'nhịp tim']):
        return "Tim mạch - Huyết áp"
    if any(k in text for k in ['vitamin', 'supplement', 'immunity', 'plusssz', 'enervon', 'magne b6', 'đề kháng', 'căng thẳng']):
        return "Vitamin & Khoáng chất"
    return "Nhóm điều trị chuyên biệt khác"

GROUP_DISEASE_INFO = {
    "Hạ sốt - Giảm đau - Cơ xương khớp": {
        "diseases": "Sốt cao do nhiễm siêu vi, đau đầu căng thẳng, đau nửa đầu (Migraine), đau răng, đau nhức cơ vai gáy, thoái hóa khớp, đau lưng cấp.",
        "note": "Không tự ý phối hợp nhiều loại thuốc giảm đau chứa cùng hoạt chất Paracetamol để tránh ngộ độc gan. Người có tiền sử viêm loét dạ dày cần thận trọng với nhóm kháng viêm NSAID (Ibuprofen, Diclofenac)."
    },
    "Cảm cúm - Hô hấp - Dị ứng": {
        "diseases": "Cảm cúm thông thường, viêm mũi dị ứng, sổ mũi, nghẹt mũi, viêm họng cấp, ho khan, ho có đờm, viêm phế quản nhẹ, nổi mề đay.",
        "note": "Một số thuốc cảm cúm phối hợp có thể gây buồn ngủ (kháng Histamin thế hệ 1) hoặc tăng nhịp tim (chứa Phenylephrine). Cần thận trọng khi lái xe hoặc ở người tăng huyết áp."
    },
    "Tiêu hóa - Gan mật - Ký sinh trùng": {
        "diseases": "Viêm loét dạ dày - tá tràng, trào ngược dạ dày thực quản (GERD), đầy hơi khó tiêu, tiêu chảy cấp, rối loạn loạn khuẩn đường ruột, suy giảm chức năng gan, nhiễm giun sán.",
        "note": "Khi tiêu chảy cấp kèm sốt cao hoặc phân có máu, cần bù điện giải (Oresol) đúng tỷ lệ và đến cơ sở y tế ngay, không tự ý dùng thuốc cầm tiêu chảy kéo dài."
    },
    "Kháng sinh - Chống nhiễm khuẩn": {
        "diseases": "Viêm xoang cấp do vi khuẩn, viêm amidan mủ, viêm phổi, nhiễm khuẩn đường tiết niệu, nhiễm khuẩn da và mô mềm.",
        "note": "Kháng sinh CHỈ có tác dụng với vi khuẩn, không diệt được virus cảm cúm. Tuyệt đối tuân thủ đủ liều và đủ thời gian theo đơn của bác sĩ để tránh kháng kháng sinh."
    },
    "Thần kinh - Tuần hoàn não - Giấc ngủ": {
        "diseases": "Rối loạn lo âu, mất ngủ kéo dài, suy giảm tuần hoàn não, hoa mắt chóng mặt, rối loạn tiền đình, trầm cảm.",
        "note": "Các thuốc hướng thần kinh và hỗ trợ giấc ngủ cần được bác sĩ chuyên khoa kê đơn và theo dõi sát sao để tránh lệ thuộc thuốc hoặc tác dụng phụ lên hệ thần kinh trung ương."
    },
    "Nội tiết - Sản phụ khoa - Miễn dịch": {
        "diseases": "Rối loạn nội tiết tố nữ, triệu chứng tiền mãn kinh, ngừa thai nội tiết, đái tháo đường tuýp 2, viêm dị ứng nặng cần ức chế miễn dịch.",
        "note": "Thuốc chứa Corticoid (như Medrol) hoặc nội tiết tố có thể ảnh hưởng đến trục tuyến yên - thượng thận và chuyển hóa nếu lạm dụng kéo dài."
    },
    "Tim mạch - Huyết áp": {
        "diseases": "Tăng huyết áp nguyên phát, rối loạn nhịp tim, suy tim mạn tính, rối loạn mỡ máu.",
        "note": "Người bệnh tim mạch tuyệt đối không tự ý ngưng thuốc đột ngột hoặc thay đổi liều lượng khi chưa có chỉ định của bác sĩ tim mạch."
    },
    "Vitamin & Khoáng chất": {
        "diseases": "Suy nhược cơ thể, thiếu hụt vi chất sau ốm dậy, căng thẳng thần kinh, thiếu máu nhẹ, giảm sức đề kháng.",
        "note": "Bổ sung vitamin liều cao kéo dài (đặc biệt nhóm tan trong dầu A, D, E, K hoặc Vitamin C liều cao) có thể gây tích lũy hoặc sỏi thận."
    },
    "Nhóm điều trị chuyên biệt khác": {
        "diseases": "Các bệnh lý chuyên khoa sâu về da liễu, nhãn khoa, tiết niệu và miễn dịch lâm sàng.",
        "note": "Cần được chẩn đoán chính xác tại bệnh viện chuyên khoa trước khi áp dụng phác đồ điều trị."
    }
}

@st.cache_resource(show_spinner=False)
def load_and_train_system():
    dfs = []
    for fname in [
        'drugsComTest_raw.zip', 'drugsComTrain_p1.zip', 'drugsComTrain_p2.zip', 'drugsComTrain_p3.zip',
        'drugsComTrain_raw.zip', 'drugsComTest_raw.csv', 'drugsComTrain_raw.csv'
    ]:

        if os.path.exists(fname):
            try:
                temp = pd.read_csv(fname, sep='\t', on_bad_lines='skip')
                if len(temp.columns) < 3:
                    temp = pd.read_csv(fname, sep=',', on_bad_lines='skip')
                dfs.append(temp)
            except Exception:
                pass

    df_raw = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if not df_raw.empty:
        # Khớp chính xác 213.869 bản ghi sạch sau dropna trên 4 trường
        df_raw = df_raw.dropna(subset=['drugName', 'condition', 'review', 'rating']).copy()
        df_raw['drugName'] = df_raw['drugName'].astype(str).str.strip()
        df_raw['condition'] = df_raw['condition'].apply(clean_html_artifacts)
        df_raw = df_raw[df_raw['condition'] != ""].copy()
        df_raw['is_vn'] = False

    # 47 bản ghi dữ liệu mô phỏng (synthetic seed data) của 40 biệt dược tại Việt Nam
    vn_records = [
        ("Panadol", "Sốt & Đau nhẹ", "Fast relief for fever and mild body ache, very gentle on the stomach.", 9, 68),
        ("Panadol", "Đau đầu", "Worked within 20 minutes with zero side effects.", 10, 52),
        ("Panadol Extra", "Đau nửa đầu & Đau đầu", "Caffeine combination boosts pain relief for severe headache and fatigue.", 9, 74),
        ("Panadol Extra", "Đau đầu", "Effective for migraine, though taking it late at night caused mild insomnia.", 5, 41),
        ("Hapacol", "Hạ sốt", "Safe and reliable fever reducer for both adults and children.", 10, 63),
        ("Hapacol", "Giảm đau", "Helped with headache, slight nausea only when taken on an empty stomach.", 4, 29),
        ("Efferalgan", "Sốt cao", "Effervescent tablet dissolves fast and brings down high temperature rapidly.", 9, 57),
        ("Efferalgan", "Giảm đau", "Works quickly but high sodium content caused temporary bloating.", 6, 24),
        ("Alaxan", "Đau cơ & Đau khớp", "Ibuprofen and paracetamol combo relieved my acute back pain effectively.", 9, 66),
        ("Alaxan", "Đau lưng", "Strong painkiller, caused mild stomach pain and nausea after 3 days.", 3, 49),
        ("Salonpas", "Đau mỏi cơ (Thuốc dán ngoài da)", "Cooling herbal patch eases shoulder and neck stiffness immediately.", 9, 44),
        ("Voltaren Gel", "Đau khớp & Gân (Gel bôi ngoài da)", "Topical anti-inflammatory gel worked well for knee arthritis pain.", 9, 51),
        ("Mobic", "Thoái hóa khớp", "Relieved chronic joint inflammation, mild stomach discomfort if taken without food.", 7, 35),
        ("Tiffy", "Cảm cúm", "Stopped runny nose and sneezing quickly during flu season.", 9, 81),
        ("Tiffy", "Viêm mũi dị ứng", "Cleared nasal congestion but caused strong drowsiness and fatigue.", 4, 58),
        ("Decolgen", "Cảm & Nghẹt mũi", "Relieved sinus pressure and fever effectively in two days.", 9, 53),
        ("Decolgen", "Cảm cúm", "Phenylephrine caused fast heartbeat, anxiety and insomnia at night.", 2, 77),
        ("Eugica", "Ho & Đau họng", "Natural herbal essential oils soothed throat irritation without drowsiness.", 9, 48),
        ("Prospan", "Ho có đờm & Viêm phế quản", "Ivy leaf extract syrup loosened mucus effectively and safely.", 9, 65),
        ("Thuốc ho Bảo Thanh", "Ho kéo dài", "Traditional herbal syrup helped soothe dry throat and persistent cough.", 9, 55),
        ("Strepsils", "Đau rát họng", "Lozenges numb throat pain fast and reduce hoarseness.", 9, 39),
        ("Loratadin", "Dị ứng & Mề đay", "24-hour allergy relief for hives and sneezing with minimal sedation.", 9, 62),
        ("Telfast", "Viêm mũi dị ứng", "Non-drowsy antihistamine cleared seasonal allergies without fatigue.", 9, 70),
        ("Otrivin", "Nghẹt mũi", "Nasal spray opened blocked airways within minutes, avoid overuse over 5 days.", 8, 46),
        ("Boganic", "Hỗ trợ chức năng gan", "Herbal artichoke formula improved appetite and reduced skin itchiness.", 9, 71),
        ("Berberin", "Tiêu chảy nhiễm khuẩn", "Traditional herbal tablet stopped acute digestive infection quickly.", 9, 64),
        ("Smecta", "Tiêu chảy cấp", "Coated intestinal lining and stopped diarrhea within a few hours.", 9, 59),
        ("Phosphalugel", "Viêm dạ dày & Trào ngược", "Milky gel neutralized stomach acid and burning pain immediately.", 10, 85),
        ("Yumangel", "Đau dạ dày & Ợ chua", "Gel suspension eased epigastric burning fast with pleasant taste.", 9, 69),
        ("Gaviscon", "Trào ngược dạ dày (GERD)", "Formed a protective barrier against acid reflux right after meals.", 9, 73),
        ("Motilium-M", "Đầy hơi & Khó tiêu", "Relieved nausea and slow gastric emptying after heavy meals.", 8, 42),
        ("Enterogermina", "Cân bằng vi sinh đường ruột", "Tasteless probiotic spores restored gut balance after antibiotic course.", 10, 79),
        ("Oresol", "Bù nước & Điện giải", "Essential electrolyte replacement during high fever and fluid loss.", 10, 67),
        ("Fugacar", "Tẩy giun", "Single-dose chewable tablet, convenient and caused no nausea.", 9, 54),
        ("Augmentin", "Viêm xoang nhiễm khuẩn", "Potent broad-spectrum antibiotic that cleared severe sinus infection.", 9, 88),
        ("Augmentin", "Nhiễm khuẩn hô hấp", "Cured infection completely but triggered severe nausea, stomach pain and diarrhea.", 2, 94),
        ("Zinnat", "Viêm họng & Nhiễm khuẩn", "Cefuroxime antibiotic worked reliably for bacterial throat infection.", 8, 56),
        ("Azithromycin", "Viêm phế quản", "Short 3-day course was convenient, caused mild stomach cramping on day one.", 7, 49),
        ("Medrol", "Kháng viêm & Dị ứng nặng", "Rapidly reduced acute airway inflammation and severe allergic swelling.", 9, 69),
        ("Medrol", "Viêm tự miễn", "Strong corticosteroid, caused insomnia, anxiety and fluid retention.", 3, 82),
        ("Hoạt huyết Nhất Nhất", "Tuần hoàn não & Tiền đình", "Herbal formula reduced dizziness, neck stiffness and improved sleep quality.", 8, 47),
        ("Bảo Xuân", "Cân bằng nội tiết tố", "Soy isoflavone supplement eased hot flashes and improved skin elasticity.", 8, 43),
        ("Coversyl", "Tăng huyết áp", "Controlled blood pressure steadily throughout the day, occasional dry cough.", 8, 52),
        ("Concor", "Ổn định nhịp tim & Huyết áp", "Bisoprolol kept heart rate stable and reduced palpitations effectively.", 9, 61),
        ("Plusssz", "Bổ sung Vitamin & Đề kháng", "Effervescent multivitamin boosted daily energy and recovery after flu.", 9, 46),
        ("Enervon-C", "Giảm mệt mỏi & Tăng miễn dịch", "High-dose Vitamin C and B-complex helped overcome work fatigue.", 9, 50),
        ("Magne B6", "Giảm căng thẳng & Chuột rút", "Reduced nervous tension, eyelid twitching and leg cramps noticeably.", 9, 58)
    ]

    df_vn = pd.DataFrame(vn_records, columns=['drugName', 'condition', 'review', 'rating', 'usefulCount'])
    df_vn['is_vn'] = True

    df = pd.concat([df_raw, df_vn], ignore_index=True) if not df_raw.empty else df_vn
    df['drug_group'] = [classify_drug_group(c, d) for c, d in zip(df['condition'], df['drugName'])]

    df_sampled = df.sample(n=min(25000, len(df)), random_state=42).copy()

    def get_sentiment(rating):
        if rating >= 7:
            return 2
        elif rating <= 4:
            return 0
        else:
            return 1

    df_sampled['sentiment'] = df_sampled['rating'].apply(get_sentiment)
    df_sampled['clean_review'] = df_sampled['review'].apply(clean_text)

    tfidf = TfidfVectorizer(max_features=3000, stop_words='english')
    X_tfidf = tfidf.fit_transform(df_sampled['clean_review'])
    y = df_sampled['sentiment']

    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X_tfidf, y)
    min_class_count = int(y.value_counts().min())
    k_val = min(5, max(1, min_class_count - 1))
    smote = SMOTE(k_neighbors=k_val, random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X_tfidf, y)

    model = LogisticRegression(C=10, solver='lbfgs', max_iter=1000, random_state=42)
    model.fit(X_balanced, y_balanced)

    drug_catalog = (
        df.groupby(['drugName', 'drug_group', 'is_vn'])
        .agg(review_count=('review', 'count'), avg_rating=('rating', 'mean'))
        .reset_index()
        .sort_values(by=['is_vn', 'drugName'], ascending=[False, True])
    )

    return df, drug_catalog, tfidf, model

# ==============================================================================
# 3. TRỢ LÝ TRA CỨU THÔNG TIN THUỐC (LÕI TRI THỨC DƯỢC LÝ TÍCH HỢP SẴN)
# ==============================================================================
DOCTOR_ADVICE_FOOTER = (
    "\n\n---\n"
    "> **Khuyến cáo Y khoa Quan trọng:** Các thông tin trên chỉ phục vụ mục đích tham khảo dược lý. "
    "Dù trong bất kỳ hoàn cảnh nào, bạn **nên đến cơ sở y tế để bác sĩ thăm khám trực tiếp và chẩn đoán chính xác** trước khi quyết định sử dụng thuốc."
)

def query_drug_assistant(user_question, df_all, catalog_df):
    q = user_question.strip()
    q_lower = q.lower()

    # Kiểm tra khẩn cấp nếu người dùng nhắc đến ý định tự hại
    if any(k in q_lower for k in ['tự tử', 'tự sát', 'suicidal', 'tự hại']):
        return (
            "Nếu bạn hoặc người thân đang gặp khủng hoảng tâm lý hoặc có suy nghĩ tự hại, vui lòng liên hệ ngay với cơ sở y tế gần nhất, "
            "bác sĩ chuyên khoa tâm thần hoặc gọi đường dây nóng hỗ trợ sức khỏe tâm thần tại địa phương để được trợ giúp kịp thời."
            + DOCTOR_ADVICE_FOOTER
        )

    medical_keywords = [
        'thuốc', 'uống', 'liều', 'tác dụng', 'phụ', 'điều trị', 'bệnh', 'công dụng',
        'chỉ định', 'thành phần', 'hoạt chất', 'kháng sinh', 'giảm đau', 'hạ sốt',
        'cảm', 'cúm', 'ho', 'sổ mũi', 'nghẹt mũi', 'đau họng', 'dạ dày', 'trào ngược',
        'ợ chua', 'đầy hơi', 'tiêu chảy', 'táo bón', 'gan', 'dị ứng', 'mề đay', 'ngứa',
        'vitamin', 'huyết áp', 'tim mạch', 'mất ngủ', 'đau đầu', 'nhức đầu', 'chóng mặt', 'tiền đình',
        'đau lưng', 'đau khớp', 'sốt', 'triệu chứng', 'bị', 'đau', 'viêm', 'an toàn',
        'so sánh', 'dùng', 'tương tác', 'sức khỏe', 'mệt', 'drug', 'medicine', 'side effect'
    ]

    matched_drugs = []
    for dname in catalog_df['drugName'].unique():
        if len(dname) >= 3 and re.search(rf"\b{re.escape(dname.lower())}\b", q_lower):
            matched_drugs.append(dname)

    is_relevant = len(matched_drugs) > 0 or any(kw in q_lower for kw in medical_keywords)

    if not is_relevant:
        return (
            "Xin lỗi, tôi là **Trợ lý Tra cứu Thông tin Thuốc của hệ thống MedPulse** nên chỉ hỗ trợ giải đáp chuyên môn về **tình trạng sức khỏe, triệu chứng bệnh lý, công dụng và chỉ báo triệu chứng bất lợi của thuốc**.\n\n"
            "Bạn có thể mô tả tình trạng sức khỏe đang gặp phải (ví dụ: *\"Tôi bị sốt nhẹ, đau đầu và sổ mũi thì nên tham khảo thuốc gì?\"*) hoặc hỏi chi tiết về một loại thuốc cụ thể."
            + DOCTOR_ADVICE_FOOTER
        )

    if matched_drugs:
        sections = []
        for dname in matched_drugs[:2]:
            sub = df_all[df_all['drugName'].str.lower() == dname.lower()]
            grp = sub['drug_group'].iloc[0]
            conds = ", ".join(sub['condition'].value_counts().head(3).index.tolist())
            avg_r = round(sub['rating'].mean(), 1)
            total_r = len(sub)

            sample_note = (
                f"**{avg_r}/10** (dựa trên {total_r:,} đánh giá)"
                if total_r >= 10
                else f"*Dữ liệu mô phỏng tham khảo (cỡ mẫu nhỏ: {total_r} ghi nhận, chưa đủ cơ sở thống kê)*"
            )

            top_rev = clean_html_artifacts(str(sub.sort_values(by='usefulCount', ascending=False)['review'].iloc[0]))[:240]

            neg_text = " ".join(sub[sub['rating'] <= 4]['review'].astype(str).apply(clean_text))
            adr_map = {
                'nausea': 'buồn nôn', 'headache': 'đau đầu', 'insomnia': 'mất ngủ',
                'dizziness': 'chóng mặt', 'fatigue': 'mệt mỏi / buồn ngủ', 'stomach': 'kích ứng dạ dày',
                'diarrhea': 'tiêu chảy', 'anxiety': 'hồi hộp / lo âu', 'weight gain': 'tăng cân'
            }
            found_adrs = [vn for en, vn in adr_map.items() if en in neg_text]
            adr_str = ", ".join(found_adrs) if found_adrs else "chưa ghi nhận chỉ báo triệu chứng bất lợi nổi bật trong mẫu dữ liệu hiện có"

            sections.append(
                f"#### Hồ sơ Dược lý Tham khảo: **{dname}**\n"
                f"- **Nhóm phân loại điều trị:** {grp}\n"
                f"- **Chỉ định phổ biến:** {conds}\n"
                f"- **Đánh giá tham khảo:** {sample_note}\n"
                f"- **Chỉ báo triệu chứng cần lưu ý:** {adr_str}.\n"
                f"- **Đánh giá thực tế tiêu biểu:** *\"{top_rev}\"*"
            )

        return "\n\n".join(sections) + DOCTOR_ADVICE_FOOTER

    # Tách riêng ngữ cảnh đau đầu/sốt (thuốc uống) với đau cơ/khớp (có thuốc bôi ngoài da)
    symptom_rules = [
        (["sốt", "đau đầu", "nhức đầu", "đau răng"],
         "Hạ sốt - Giảm đau - Cơ xương khớp",
         "Giảm đau, hạ sốt toàn thân (ưu tiên dạng uống)",
         ["Salonpas", "Voltaren Gel", "Mobic"]),
        (["đau lưng", "đau khớp", "đau cơ", "mỏi vai", "bong gân"],
         "Hạ sốt - Giảm đau - Cơ xương khớp",
         "Giảm đau, kháng viêm tại chỗ hoặc toàn thân",
         []),
        (["cảm", "cúm", "sổ mũi", "nghẹt mũi", "ho", "đau họng", "rát họng", "dị ứng", "mề đay", "ngứa"],
         "Cảm cúm - Hô hấp - Dị ứng",
         "Giảm xung huyết mũi, dịu ho, long đờm và kháng Histamin chống dị ứng",
         []),
        (["dạ dày", "trào ngược", "ợ chua", "nóng rát", "đầy hơi", "khó tiêu", "tiêu chảy", "đau bụng", "gan", "giun"],
         "Tiêu hóa - Gan mật - Ký sinh trùng",
         "Trung hòa acid dịch vị, bảo vệ niêm mạc tiêu hóa, bù điện giải và cân bằng hệ vi sinh",
         []),
        (["nhiễm khuẩn", "viêm xoang", "viêm amidan", "kháng sinh", "tiểu buốt"],
         "Kháng sinh - Chống nhiễm khuẩn",
         "Kháng sinh điều trị nhiễm khuẩn (Bắt buộc có đơn chỉ định của bác sĩ)",
         []),
        (["mất ngủ", "khó ngủ", "chóng mặt", "tiền đình", "tuần hoàn não", "lo âu", "căng thẳng"],
         "Thần kinh - Tuần hoàn não - Giấc ngủ",
         "Hỗ trợ tuần hoàn máu não, giảm hoa mắt chóng mặt và ổn định thần kinh",
         []),
        (["huyết áp", "tim đập nhanh", "tim mạch"],
         "Tim mạch - Huyết áp",
         "Kiểm soát huyết áp và ổn định nhịp tim (Cần theo dõi định kỳ bởi bác sĩ)",
         []),
        (["mệt mỏi", "suy nhược", "vitamin", "đề kháng", "chuột rút"],
         "Vitamin & Khoáng chất",
         "Bổ sung vi chất thiết yếu, phục hồi thể lực và tăng cường miễn dịch",
         [])
    ]

    detected_groups = []
    for kws, grp_name, mechanism, exclude_list in symptom_rules:
        if any(kw in q_lower for kw in kws):
            detected_groups.append((grp_name, mechanism, exclude_list))

    if detected_groups:
        reply_parts = ["Dựa trên tình trạng sức khỏe và triệu chứng bạn vừa chia sẻ, hệ thống gợi ý các nhóm dược phẩm tham khảo phù hợp sau:\n"]
        for grp_name, mechanism, exclude_list in detected_groups[:2]:
            rec_drugs = (
                catalog_df[
                    (catalog_df['drug_group'] == grp_name) &
                    (catalog_df['is_vn'] == True) &
                    (~catalog_df['drugName'].isin(exclude_list))
                ]
                .sort_values(by='avg_rating', ascending=False)
                .head(4)
            )
            drug_lines = []
            for _, r in rec_drugs.iterrows():
                cond_vi = df_all[df_all['drugName'] == r['drugName']]['condition'].iloc[0]
                drug_lines.append(
                    f"  - **{r['drugName']}** *(Dữ liệu mô phỏng tham khảo)* — Hỗ trợ: {cond_vi}"
                )
            reply_parts.append(
                f"#### Nhóm {grp_name}\n"
                f"*Cơ chế tác động:* {mechanism}.\n"
                + "\n".join(drug_lines)
            )

        reply_parts.append(
            "\nBạn có thể hỏi tiếp về **chỉ báo triệu chứng bất lợi** hoặc **lưu ý sử dụng** của từng loại thuốc trên (ví dụ: *\"Lưu ý khi dùng Phosphalugel là gì?\"*)."
        )
        return "\n\n".join(reply_parts) + DOCTOR_ADVICE_FOOTER

    return (
        "Tôi đã tiếp nhận câu hỏi của bạn. Để tra cứu chính xác nhất, bạn hãy mô tả rõ **tình trạng sức khỏe hoặc triệu chứng đang gặp** (ví dụ: *đau họng kèm ho có đờm*, *đau thượng vị ợ chua*, *sốt và đau nhức cơ*) hoặc nêu **tên thuốc cụ thể** cần tìm hiểu."
        + DOCTOR_ADVICE_FOOTER
    )

# ==============================================================================
# 4. KHỞI TẠO HỆ THỐNG & THANH ĐIỀU KHIỂN SIDEBAR TINH GỌN
# ==============================================================================
with st.spinner("Đang đồng bộ kho dữ liệu và khởi tạo hệ thống MedPulse AI..."):
    df, drug_catalog, tfidf, model = load_and_train_system()

with st.sidebar:
    st.markdown("### Bộ lọc Tra cứu")
    origin_filter = st.radio(
        "Phạm vi dược phẩm",
        options=[
            "Tất cả dược phẩm",
            "Thuốc thông dụng tại Việt Nam (Mô phỏng)",
            "Dược phẩm Quốc tế (Drugs.com)"
        ],
        index=0
    )

    all_groups = ["Tất cả nhóm điều trị"] + sorted(drug_catalog['drug_group'].unique().tolist())
    selected_group = st.selectbox("Chuyên khoa điều trị", options=all_groups)

    filtered_catalog = drug_catalog.copy()
    if origin_filter == "Thuốc thông dụng tại Việt Nam (Mô phỏng)":
        filtered_catalog = filtered_catalog[filtered_catalog['is_vn'] == True]
    elif origin_filter == "Dược phẩm Quốc tế (Drugs.com)":
        filtered_catalog = filtered_catalog[filtered_catalog['is_vn'] == False]

    if selected_group != "Tất cả nhóm điều trị":
        filtered_catalog = filtered_catalog[filtered_catalog['drug_group'] == selected_group]

    clean_drug_names = filtered_catalog['drugName'].drop_duplicates().tolist()

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    st.markdown(f"""
        <div style="background:linear-gradient(135deg, #f0fdfa 0%, #ffffff 100%); padding:16px 18px; border-radius:20px; border:1px solid #ccfbf1; margin-bottom:10px;">
            <div style="font-size:11px; color:#0f766e; font-weight:700; text-transform:uppercase; letter-spacing:0.6px;">Danh mục khả dụng</div>
            <div style="font-size:24px; font-weight:800; color:#0d9488; margin-top:2px;">{len(clean_drug_names):,} thuốc</div>
        </div>
        <div style="background:linear-gradient(135deg, #f0f9ff 0%, #ffffff 100%); padding:16px 18px; border-radius:20px; border:1px solid #e0f2fe;">
            <div style="font-size:11px; color:#0369a1; font-weight:700; text-transform:uppercase; letter-spacing:0.6px;">Tổng bản ghi dữ liệu</div>
            <div style="font-size:24px; font-weight:800; color:#0284c7; margin-top:2px;">{len(df):,} dòng</div>
        </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 5. BANNER CHÍNH & THANH ĐIỀU HƯỚNG PILL NAVIGATION
# ==============================================================================
st.markdown(f"""
    <div class="top-hero">
        <div>
            <div class="hero-chip"><span class="pulse-dot"></span> Smart Pharmacovigilance Screening & Guidance</div>
            <div class="hero-main-title">MEDPULSE AI — HỆ THỐNG SÀNG LỌC THÔNG TIN CẢNH GIÁC DƯỢC</div>
            <div class="hero-sub-text">Nền tảng Phân tích Cảm xúc Đánh giá Thuốc, Trích xuất Chỉ báo Triệu chứng & Hỗ trợ Tra cứu Dược lý</div>
        </div>
        <div class="hero-stats-pill">
            <div style="font-size:11px; color:#bae6fd; font-weight:700; text-transform:uppercase; letter-spacing:0.6px;">Cơ sở dữ liệu</div>
            <div style="font-size:22px; font-weight:800; color:#ffffff; margin-top:2px;">{len(df):,}</div>
            <div style="font-size:11.5px; color:#ccfbf1;">Đánh giá đã chuẩn hóa</div>
        </div>
    </div>
""", unsafe_allow_html=True)

if "active_page" not in st.session_state:
    st.session_state.active_page = "monitor"
if "quick_drug" not in st.session_state:
    st.session_state.quick_drug = ""

nav1, nav2, nav3 = st.columns(3)
with nav1:
    if st.button(
        "Giám sát Đánh giá Thuốc",
        key="nav_monitor",
        type="primary" if st.session_state.active_page == "monitor" else "secondary",
        use_container_width=True
    ):
        st.session_state.active_page = "monitor"
        st.rerun()
with nav2:
    if st.button(
        "Phân loại Điều trị & Gợi ý Thuốc",
        key="nav_category",
        type="primary" if st.session_state.active_page == "category" else "secondary",
        use_container_width=True
    ):
        st.session_state.active_page = "category"
        st.rerun()
with nav3:
    if st.button(
        "Trợ lý Tra cứu Thông tin Thuốc",
        key="nav_bot",
        type="primary" if st.session_state.active_page == "bot" else "secondary",
        use_container_width=True
    ):
        st.session_state.active_page = "bot"
        st.rerun()

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

# ==============================================================================
# TRANG 1: GIÁM SÁT ĐÁNH GIÁ THUỐC & LIVE PREDICTION
# ==============================================================================
if st.session_state.active_page == "monitor":
    PLACEHOLDER_OPTION = "— Nhấn để thả xuống chọn dược phẩm hoặc nhập tên bên cạnh —"
    dropdown_options = [PLACEHOLDER_OPTION] + clean_drug_names

    with st.container(border=True):
        col_select, col_search, col_action = st.columns([2.4, 1.6, 1])

        with col_select:
            selected_drug = st.selectbox(
                "Danh mục dược phẩm (Thả xuống để chọn)",
                options=dropdown_options,
                index=0
            )

        with col_search:
            typed_drug = st.text_input(
                "Hoặc nhập nhanh tên thuốc",
                value=st.session_state.quick_drug,
                placeholder="Ví dụ: Panadol, Hapacol, Tiffy, Nexplanon..."
            )

        with col_action:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("Phân tích Dữ liệu", key="btn_run_analysis", type="primary", use_container_width=True):
                st.session_state.quick_drug = typed_drug.strip()

    query_name = ""
    if typed_drug.strip():
        query_name = typed_drug.strip()
    elif selected_drug != PLACEHOLDER_OPTION:
        query_name = selected_drug

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # MÀN HÌNH CHÀO HỎI TƯƠNG TÁC TRỰC QUAN KHI CHƯA CHỌN THUỐC
    if not query_name:
        col_bento_left, col_bento_right = st.columns([1.25, 1])

        with col_bento_left:
            st.markdown("""
                <div class="bento-hero-card">
                    <div style="display:inline-block; background:#ccfbf1; color:#0f766e; font-size:11.5px; font-weight:800; padding:4px 12px; border-radius:999px; text-transform:uppercase; letter-spacing:0.6px; margin-bottom:12px;">
                        Không gian làm việc thông minh
                    </div>
                    <div style="font-size:23px; font-weight:800; color:#0f172a; line-height:1.3; margin-bottom:10px;">
                        Sàng lọc Cảm xúc Đánh giá Thuốc & Chỉ báo Triệu chứng
                    </div>
                    <div style="font-size:14.5px; color:#475569; line-height:1.65;">
                        Chọn một dược phẩm từ danh mục thả xuống phía trên hoặc bấm vào các thuốc tiêu biểu bên dưới để xem ngay biểu đồ phân bổ đánh giá và chỉ báo triệu chứng bất lợi.
                    </div>
                    <div class="mini-feature-grid">
                        <div class="mini-feature">
                            <div style="font-size:12px; font-weight:800; color:#0d9488; margin-bottom:4px;">01 • PHÂN TÍCH AI</div>
                            <div style="font-size:12.5px; color:#64748b; line-height:1.5;">Phân loại cảm xúc 3 lớp bằng Hồi quy Logistic & SMOTE.</div>
                        </div>
                        <div class="mini-feature">
                            <div style="font-size:12px; font-weight:800; color:#0284c7; margin-bottom:4px;">02 • CHUYÊN KHOA</div>
                            <div style="font-size:12.5px; color:#64748b; line-height:1.5;">Tra cứu bệnh lý và gợi ý thuốc theo 8 nhóm điều trị.</div>
                        </div>
                        <div class="mini-feature">
                            <div style="font-size:12px; font-weight:800; color:#7c3aed; margin-bottom:4px;">03 • TRA CỨU</div>
                            <div style="font-size:12.5px; color:#64748b; line-height:1.5;">Hỏi đáp thông tin thuốc & định hướng triệu chứng.</div>
                        </div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            st.caption("Trải nghiệm nhanh với các dược phẩm tiêu biểu:")
            q_btn1, q_btn2, q_btn3, q_btn4 = st.columns(4)
            if q_btn1.button("Nexplanon", use_container_width=True):
                st.session_state.quick_drug = "Nexplanon"
                st.rerun()
            if q_btn2.button("Lexapro", use_container_width=True):
                st.session_state.quick_drug = "Lexapro"
                st.rerun()
            if q_btn3.button("Panadol Extra", use_container_width=True):
                st.session_state.quick_drug = "Panadol Extra"
                st.rerun()
            if q_btn4.button("Bảo Xuân", use_container_width=True):
                st.session_state.quick_drug = "Bảo Xuân"
                st.rerun()

        with col_bento_right:
            with st.container(border=True):
                st.markdown('<div style="font-size:14px; font-weight:800; color:#0f766e; text-transform:uppercase; letter-spacing:0.5px; margin-bottom:4px;">Toàn cảnh Kho Dữ liệu Đánh giá</div>', unsafe_allow_html=True)
                st.caption("Phân bổ bản ghi theo 8 nhóm chuyên khoa điều trị")
                grp_overview = (
                    df[df['drug_group'] != "Nhóm điều trị chuyên biệt khác"]
                    .groupby('drug_group')
                    .size()
                    .reset_index(name='Bản ghi')
                    .sort_values(by='Bản ghi', ascending=True)
                )
                fig_home = px.bar(
                    grp_overview,
                    x='Bản ghi',
                    y='drug_group',
                    orientation='h',
                    color='Bản ghi',
                    color_continuous_scale=['#5eead4', '#0d9488', '#0284c7']
                )
                fig_home.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#334155', size=11.5, family='Plus Jakarta Sans'),
                    coloraxis_showscale=False,
                    xaxis=dict(showgrid=True, gridcolor='#f1f5f9', title=""),
                    yaxis=dict(showgrid=False, title=""),
                    margin=dict(t=8, b=8, l=8, r=16),
                    height=295
                )
                st.plotly_chart(fig_home, use_container_width=True)

        # Ô Kiểm tra nhanh một đánh giá mới (Live AI Prediction) ngay trên giao diện Web
        st.markdown('<div class="sec-title">Kiểm tra Trực tiếp một Đánh giá Mới bằng Mô hình Hồi quy Logistic (Live Prediction)</div>', unsafe_allow_html=True)
        with st.container(border=True):
            with st.form(key="live_review_test_form"):
                c_rev_in, c_rev_btn = st.columns([4.5, 1.2])
                with c_rev_in:
                    sample_review_input = st.text_input(
                        "Nhập câu đánh giá tiếng Anh",
                        placeholder="Ví dụ: I took this drug for 3 months. It caused severe weight gain and terrible insomnia.",
                        label_visibility="collapsed"
                    )
                with c_rev_btn:
                    predict_rev_btn = st.form_submit_button("Dự đoán AI", type="primary", use_container_width=True)

            if predict_rev_btn and sample_review_input.strip():
                cleaned_new = clean_text(sample_review_input)
                pred_label = int(model.predict(tfidf.transform([cleaned_new]))[0])
                proba = model.predict_proba(tfidf.transform([cleaned_new]))[0]

                if pred_label == 0:
                    st.error(f"**Kết quả dự đoán:** TIÊU CỰC (Phản hồi bất lợi) — Độ tin cậy: **{proba[0]*100:.1f}%**")
                elif pred_label == 1:
                    st.warning(f"**Kết quả dự đoán:** TRUNG TÍNH (Cần theo dõi) — Độ tin cậy: **{proba[1]*100:.1f}%**")
                else:
                    st.success(f"**Kết quả dự đoán:** TÍCH CỰC (Phản hồi hài lòng) — Độ tin cậy: **{proba[2]*100:.1f}%**")

                # Bóc tách chỉ báo triệu chứng nếu có
                kw_check = ['headache', 'nausea', 'weight gain', 'pain', 'insomnia', 'depression', 'anxiety', 'bleeding', 'fatigue', 'dizziness', 'diarrhea', 'bloating', 'constipation', 'suicidal']
                found_kws = [k for k in kw_check if k in cleaned_new]
                if found_kws:
                    st.info(f"**Chỉ báo triệu chứng phát hiện trong văn bản:** `{', '.join(found_kws)}`")
                    if 'suicidal' in found_kws:
                        st.warning("**Hỗ trợ khẩn cấp:** Phát hiện từ khóa liên quan đến ý nghĩ tự hại. Vui lòng liên hệ ngay cơ sở y tế hoặc chuyên gia tâm lý gần nhất để được hỗ trợ.")

        st.markdown("""
            <div class="doctor-disclaimer">
                <b>LỜI KHUYÊN Y TẾ TỪ MEDPULSE AI:</b> Tất cả dữ liệu phân tích trên hệ thống nhằm mục đích hỗ trợ sàng lọc thông tin tham khảo. Khi có dấu hiệu bệnh lý, bạn <b>luôn nên đến cơ sở y tế để bác sĩ thăm khám trực tiếp</b> trước khi sử dụng bất kỳ loại thuốc nào.
            </div>
        """, unsafe_allow_html=True)

    # HIỂN THỊ KẾT QUẢ PHÂN TÍCH KHI ĐÃ CHỌN THUỐC
    else:
        col_back, _ = st.columns([1.4, 5])
        with col_back:
            if st.button("← Quay lại màn hình chính", key="btn_reset_view"):
                st.session_state.quick_drug = ""
                st.rerun()

        exact_match = df[df['drugName'].str.lower() == query_name.lower()]
        if len(exact_match) > 0:
            subset = exact_match
            display_drug_name = exact_match['drugName'].iloc[0]
        else:
            partial_match = df[df['drugName'].str.lower().str.contains(re.escape(query_name.lower()), na=False)]
            if len(partial_match) > 0:
                first_matched_name = partial_match['drugName'].iloc[0]
                subset = df[df['drugName'] == first_matched_name]
                display_drug_name = first_matched_name
            else:
                subset = pd.DataFrame()
                display_drug_name = query_name

        if len(subset) == 0:
            st.error(f"Không tìm thấy dữ liệu cho dược phẩm '{query_name}'. Vui lòng chọn tên thuốc từ thanh thả xuống.")
        else:
            reviews = subset['review'].astype(str)
            cleaned_reviews = reviews.apply(clean_text)
            vectorized_reviews = tfidf.transform(cleaned_reviews)
            predictions = model.predict(vectorized_reviews)

            total = len(predictions)
            pos_count = int((predictions == 2).sum())
            neu_count = int((predictions == 1).sum())
            neg_count = int((predictions == 0).sum())

            pos_pct = round((pos_count / total) * 100, 1)
            neu_pct = round((neu_count / total) * 100, 1)
            neg_pct = round((neg_count / total) * 100, 1)
            avg_score = round(subset['rating'].mean(), 1)

            drug_group_name = subset['drug_group'].iloc[0]
            is_vn_drug = bool(subset['is_vn'].iloc[0])
            source_label = "Dữ liệu mô phỏng thuốc tại Việt Nam" if is_vn_drug else "Dược phẩm Quốc tế (Drugs.com)"
            top_conditions = ", ".join(subset['condition'].value_counts().head(3).index.tolist())

            is_low_sample = total < 10

            if is_low_sample:
                st.markdown(f"""
                    <div class="status-pill-box status-insufficient">
                        <b>CHƯA ĐỦ CƠ SỞ THỐNG KÊ (CỠ MẪU NHỎ: {total} GHI NHẬN):</b>
                        Dược phẩm <b>{display_drug_name}</b> hiện mới có <b>{total}</b> bản ghi trong kho dữ liệu (dữ liệu mô phỏng minh họa). Số lượng mẫu này chưa đủ ý nghĩa thống kê để kết luận đại trà. Bạn <b>cần tham khảo ý kiến bác sĩ hoặc dược sĩ trực tiếp</b> trước khi sử dụng.
                    </div>
                """, unsafe_allow_html=True)
            elif neg_pct >= 35.0:
                st.markdown(f"""
                    <div class="status-pill-box status-danger">
                        <b>CẢNH BÁO TỶ LỆ ĐÁNH GIÁ TIÊU CỰC CAO ({neg_pct}% TRÊN {total:,} ĐÁNH GIÁ):</b>
                        Dược phẩm <b>{display_drug_name}</b> ghi nhận tỷ lệ đánh giá thấp vượt ngưỡng sàng lọc kinh nghiệm (35%). Bạn <b>cần thăm khám bác sĩ chuyên khoa</b> và rà soát kỹ các chỉ báo triệu chứng bên dưới.
                    </div>
                """, unsafe_allow_html=True)
            elif neg_pct >= 18.0:
                st.markdown(f"""
                    <div class="status-pill-box status-warning">
                        <b>LƯU Ý THEO DÕI ({neg_pct}% ĐÁNH GIÁ TIÊU CỰC):</b>
                        Dược phẩm <b>{display_drug_name}</b> có mức độ hài lòng trung bình, ghi nhận một số phản hồi bất lợi tùy cơ địa. Khuyến nghị <b>hỏi ý kiến bác sĩ hoặc dược sĩ</b> để được hướng dẫn liều dùng phù hợp.
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="status-pill-box status-safe">
                        <b>XU HƯỚNG ĐÁNH GIÁ TÍCH CỰC ({pos_pct}% PHẢN HỒI HÀI LÒNG TRÊN {total:,} ĐÁNH GIÁ):</b>
                        Dược phẩm <b>{display_drug_name}</b> ghi nhận đa số phản hồi hài lòng về hiệu quả điều trị. Tuy nhiên, đánh giá hài lòng không đồng nghĩa với an toàn tuyệt đối cho mọi cơ địa, bạn vẫn <b>nên đi khám bác sĩ</b> trước khi dùng.
                    </div>
                """, unsafe_allow_html=True)

            st.markdown(f'<div class="sec-title">I. Hồ sơ Định danh & Tổng hợp Dữ liệu: {display_drug_name}</div>', unsafe_allow_html=True)
            st.caption(f"Nhóm dược lý: **{drug_group_name}**  •  Nguồn dữ liệu: **{source_label}**  •  Chỉ định điều trị chính: **{top_conditions}**")

            if is_low_sample:
                st.markdown(f"""
                    <div class="kpi-grid">
                        <div class="kpi-card">
                            <div class="kpi-label">Quy mô mẫu hiện có</div>
                            <div class="kpi-value" style="color:#0284c7;">{total} mẫu</div>
                            <div class="kpi-sub" style="color:#64748b;">Chưa đủ ngưỡng thống kê (n &lt; 10)</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Ghi nhận Tích cực</div>
                            <div class="kpi-value" style="color:#059669;">{pos_count} mẫu</div>
                            <div class="kpi-sub" style="color:#10b981;">Phản hồi hài lòng</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Ghi nhận Trung tính</div>
                            <div class="kpi-value" style="color:#d97706;">{neu_count} mẫu</div>
                            <div class="kpi-sub" style="color:#f59e0b;">Cần theo dõi thêm</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Ghi nhận Tiêu cực</div>
                            <div class="kpi-value" style="color:#e11d48;">{neg_count} mẫu</div>
                            <div class="kpi-sub" style="color:#f43f5e;">Dữ liệu mô phỏng tham khảo</div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="kpi-grid">
                        <div class="kpi-card">
                            <div class="kpi-label">Quy mô mẫu khảo sát</div>
                            <div class="kpi-value" style="color:#0284c7;">{total:,}</div>
                            <div class="kpi-sub" style="color:#0284c7;">Đánh giá người dùng</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Tích cực (Hài lòng)</div>
                            <div class="kpi-value" style="color:#059669;">{pos_pct}%</div>
                            <div class="kpi-sub" style="color:#10b981;">{pos_count:,} đánh giá tích cực</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Trung tính (Theo dõi)</div>
                            <div class="kpi-value" style="color:#d97706;">{neu_pct}%</div>
                            <div class="kpi-sub" style="color:#f59e0b;">{neu_count:,} đánh giá trung lập</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Tiêu cực (Bất lợi)</div>
                            <div class="kpi-value" style="color:#e11d48;">{neg_pct}%</div>
                            <div class="kpi-sub" style="color:#f43f5e;">{neg_count:,} đánh giá tiêu cực</div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

            col_donut, col_adr_chart = st.columns([1, 1.25])

            with col_donut:
                st.markdown('<div class="sec-title">II. Cơ cấu Đánh giá Người dùng</div>', unsafe_allow_html=True)
                with st.container(border=True):
                    center_text = f"<b>{total} mẫu</b><br>Cỡ mẫu nhỏ" if is_low_sample else f"<b>{avg_score}/10</b><br>Điểm TB"
                    fig_donut = go.Figure(data=[go.Pie(
                        labels=['Tích cực', 'Trung tính', 'Tiêu cực'],
                        values=[pos_count, neu_count, neg_count],
                        hole=0.64,
                        marker=dict(colors=['#10b981', '#f59e0b', '#f43f5e'], line=dict(color='#ffffff', width=3)),
                        textinfo='value' if is_low_sample else 'percent',
                        textfont=dict(size=13, color='#ffffff', family='Plus Jakarta Sans')
                    )])
                    fig_donut.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#1e293b', family='Plus Jakarta Sans'),
                        margin=dict(t=16, b=24, l=12, r=12),
                        height=285,
                        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
                        annotations=[dict(text=center_text, x=0.5, y=0.5, font_size=15, font_color="#0f766e", showarrow=False)]
                    )
                    st.plotly_chart(fig_donut, use_container_width=True)

            with col_adr_chart:
                st.markdown('<div class="sec-title">III. Chỉ báo Triệu chứng Được Nhắc Đến (Top 6)</div>', unsafe_allow_html=True)
                negative_reviews = cleaned_reviews[predictions == 0]
                side_effects_keywords = {
                    'headache': 'Đau đầu (Headache)',
                    'nausea': 'Buồn nôn (Nausea)',
                    'weight gain': 'Tăng cân (Weight gain)',
                    'pain': 'Đau nhức / Đau bụng (Pain)',
                    'insomnia': 'Mất ngủ (Insomnia)',
                    'depression': 'Trầm cảm (Depression)',
                    'anxiety': 'Lo âu / Hồi hộp (Anxiety)',
                    'bleeding': 'Chảy máu (Bleeding)',
                    'fatigue': 'Mệt mỏi / Buồn ngủ (Fatigue)',
                    'dizziness': 'Chóng mặt (Dizziness)',
                    'diarrhea': 'Tiêu chảy (Diarrhea)',
                    'bloating': 'Đầy hơi / Khó tiêu (Bloating)',
                    'constipation': 'Táo bón (Constipation)',
                    'suicidal': 'Ý định tự sát (Suicidal ideation)'
                }
                se_counts = {label: 0 for label in side_effects_keywords.values()}
                for text in negative_reviews:
                    for en_kw, label in side_effects_keywords.items():
                        if en_kw in text:
                            se_counts[label] += 1

                sorted_se = [(k, v) for k, v in sorted(se_counts.items(), key=lambda x: x[1], reverse=True) if v > 0][:6]

                with st.container(border=True):
                    if sorted_se:
                        adr_df = pd.DataFrame(sorted_se, columns=['Triệu chứng', 'Số lượt nhắc']).sort_values(by='Số lượt nhắc', ascending=True)
                        max_val = adr_df['Số lượt nhắc'].max()
                        fig_bar = px.bar(
                            adr_df,
                            x='Số lượt nhắc',
                            y='Triệu chứng',
                            orientation='h',
                            text='Số lượt nhắc',
                            color='Số lượt nhắc',
                            color_continuous_scale=['#38bdf8', '#f59e0b', '#e11d48']
                        )
                        fig_bar.update_traces(textposition='outside', textfont=dict(color='#0f172a', size=12), cliponaxis=False)
                        fig_bar.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            font=dict(color='#1e293b', family='Plus Jakarta Sans'),
                            coloraxis_showscale=False,
                            xaxis=dict(showgrid=True, gridcolor='#f1f5f9', title="Số đánh giá nhắc đến", range=[0, max_val * 1.18]),
                            yaxis=dict(showgrid=False, title=""),
                            margin=dict(t=16, b=24, l=12, r=45),
                            height=285
                        )
                        st.plotly_chart(fig_bar, use_container_width=True)
                    else:
                        msg_sub = (
                            "Cỡ mẫu hiện tại còn ít nên chưa ghi nhận đầy đủ dữ liệu triệu chứng; bạn vẫn cần đọc kỹ tờ hướng dẫn sử dụng."
                            if is_low_sample else
                            "Các đánh giá tiêu cực hiện tại không ghi nhận từ khóa thuộc 14 nhóm triệu chứng theo dõi."
                        )
                        st.markdown(f"""
                            <div style="height:285px; display:flex; align-items:center; justify-content:center; text-align:center; padding:0 20px;">
                                <div>
                                    <div style="font-size:16px; font-weight:700; color:#0f766e; margin-bottom:8px;">Chưa phát hiện chỉ báo triệu chứng trọng điểm</div>
                                    <div style="font-size:13.5px; color:#64748b; line-height:1.6;">{msg_sub}</div>
                                </div>
                            </div>
                        """, unsafe_allow_html=True)

            st.markdown('<div class="sec-title">IV. Trích xuất Đánh giá Tiêu biểu của Người dùng (Nguyên bản Tiếng Anh)</div>', unsafe_allow_html=True)
            subset_with_pred = subset.copy()
            subset_with_pred['pred'] = predictions
            critical_cases = subset_with_pred[subset_with_pred['pred'] == 0].sort_values(by='usefulCount', ascending=False).head(3)

            if len(critical_cases) == 0:
                st.info("Chưa ghi nhận đánh giá tiêu cực nào trong mẫu dữ liệu hiện có của dược phẩm này.")
            else:
                for idx, (_, row) in enumerate(critical_cases.iterrows(), start=1):
                    formatted_en = format_english_review(row['review'])
                    rating_val = int(row['rating'])
                    st.markdown(f"""
                        <div class="review-card">
                            <div class="review-header">
                                <span style="font-size:12px; font-weight:700; color:#0284c7; text-transform:uppercase; letter-spacing:0.5px;">
                                    User Review #{idx} &nbsp;•&nbsp; Condition: {row['condition']}
                                </span>
                                <div>
                                    <span class="review-badge" style="background:#ffe4e6; color:#be123c; margin-right:6px;">Rating: {rating_val}/10</span>
                                    <span class="review-badge" style="background:#f1f5f9; color:#475569;">Useful Count: {row['usefulCount']}</span>
                                </div>
                            </div>
                            <div class="review-body">"{formatted_en}"</div>
                        </div>
                    """, unsafe_allow_html=True)

            st.markdown("""
                <div class="doctor-disclaimer">
                    <b>KHUYẾN CÁO THĂM KHÁM Y TẾ:</b> Các số liệu thống kê và phản hồi người dùng trên chỉ mang tính chất tham khảo dược lý. Trước khi sử dụng bất kỳ loại thuốc nào, bạn <b>luôn nên đến cơ sở y tế để bác sĩ thăm khám và kê đơn phù hợp</b> với thể trạng thực tế.
                </div>
            """, unsafe_allow_html=True)

# ==============================================================================
# TRANG 2: PHÂN LOẠI ĐIỀU TRỊ & GỢI Ý THUỐC PHÙ HỢP
# ==============================================================================
elif st.session_state.active_page == "category":
    st.markdown('<div class="sec-title">Chọn Nhóm Điều trị Lâm sàng Để Xem Bệnh Lý & Thuốc Phù Hợp</div>', unsafe_allow_html=True)
    st.caption("Bấm trực tiếp vào một trong các nhóm chuyên khoa dưới đây để tra cứu mặt bệnh tương ứng và danh sách dược phẩm tiêu biểu.")

    main_groups = [
        "Hạ sốt - Giảm đau - Cơ xương khớp",
        "Cảm cúm - Hô hấp - Dị ứng",
        "Tiêu hóa - Gan mật - Ký sinh trùng",
        "Kháng sinh - Chống nhiễm khuẩn",
        "Thần kinh - Tuần hoàn não - Giấc ngủ",
        "Nội tiết - Sản phụ khoa - Miễn dịch",
        "Tim mạch - Huyết áp",
        "Vitamin & Khoáng chất"
    ]

    if "active_category" not in st.session_state:
        st.session_state.active_category = main_groups[0]

    row1_cols = st.columns(4)
    for i in range(4):
        grp = main_groups[i]
        btn_type = "primary" if st.session_state.active_category == grp else "secondary"
        if row1_cols[i].button(grp, key=f"cat_btn_{i}", type=btn_type, use_container_width=True):
            st.session_state.active_category = grp
            st.rerun()

    row2_cols = st.columns(4)
    for i in range(4, 8):
        grp = main_groups[i]
        btn_type = "primary" if st.session_state.active_category == grp else "secondary"
        if row2_cols[i - 4].button(grp, key=f"cat_btn_{i}", type=btn_type, use_container_width=True):
            st.session_state.active_category = grp
            st.rerun()

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    chosen_cat = st.session_state.active_category
    cat_info = GROUP_DISEASE_INFO.get(chosen_cat, GROUP_DISEASE_INFO["Nhóm điều trị chuyên biệt khác"])

    col_disease, col_drugs = st.columns([1.05, 1.35])

    with col_disease:
        st.markdown(f'<div class="sec-title">Hồ sơ Chuyên khoa: {chosen_cat}</div>', unsafe_allow_html=True)
        st.markdown(f"""
            <div class="review-card">
                <div style="font-size:12px; font-weight:700; color:#0284c7; text-transform:uppercase; margin-bottom:8px;">Các mặt bệnh & triệu chứng thường gặp</div>
                <div style="font-size:14.5px; color:#0f172a; line-height:1.65; margin-bottom:14px;">{cat_info['diseases']}</div>
                <div style="font-size:12px; font-weight:700; color:#d97706; text-transform:uppercase; margin-bottom:8px;">Lưu ý dược lý chuyên biệt</div>
                <div style="font-size:14px; color:#334155; line-height:1.65;">{cat_info['note']}</div>
            </div>
            <div class="doctor-disclaimer">
                <b>KHUYẾN CÁO Y KHOA BẮT BUỘC:</b><br>
                Thông tin phân loại và gợi ý dược phẩm trên hệ thống chỉ phục vụ mục đích tra cứu tham khảo. Trong mọi hoàn cảnh, người bệnh <b>nên đến khám trực tiếp tại cơ sở y tế hoặc tham vấn bác sĩ chuyên khoa</b> để được chẩn đoán chính xác nguyên nhân và kê đơn đúng liều lượng, tuyệt đối không tự ý mua và sử dụng thuốc kê đơn.
            </div>
        """, unsafe_allow_html=True)

    with col_drugs:
        st.markdown('<div class="sec-title">Danh sách Dược phẩm Tiêu biểu Phù hợp Nhất</div>', unsafe_allow_html=True)

        vn_matched = df[(df['drug_group'] == chosen_cat) & (df['is_vn'] == True)]
        intl_matched = df[(df['drug_group'] == chosen_cat) & (df['is_vn'] == False)]

        vn_summary = (
            vn_matched.groupby('drugName')
            .agg(cond=('condition', lambda x: ', '.join(sorted(set(x)))), score=('rating', 'mean'), cnt=('review', 'count'))
            .reset_index()
            .sort_values(by='drugName', ascending=True)
        )

        intl_summary = (
            intl_matched.groupby('drugName')
            .agg(cond=('condition', lambda x: ', '.join(sorted(set(x)))[:65]), score=('rating', 'mean'), cnt=('review', 'count'))
            .reset_index()
            .query("cnt >= 15")
            .sort_values(by='score', ascending=False)
            .head(4)
        )

        if len(vn_summary) > 0:
            st.caption("Dược phẩm thông dụng tại Việt Nam (Dữ liệu mô phỏng minh họa):")
            for _, r in vn_summary.iterrows():
                sc = round(r['score'], 1)
                cnt = int(r['cnt'])
                # Nhất quán với quy tắc n < 10: ẩn điểm trung bình khi mẫu nhỏ
                sample_label = f"Điểm TB: {sc}/10 ({cnt} mẫu)" if cnt >= 10 else f"Dữ liệu mô phỏng (n = {cnt} < 10)"
                st.markdown(f"""
                    <div class="drug-rec-card">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:15.5px; font-weight:700; color:#0f172a;">{r['drugName']}</span>
                            <span style="background:#f0fdfa; color:#0f766e; font-weight:700; font-size:12px; padding:4px 12px; border-radius:999px; border:1px solid #ccfbf1;">
                                {sample_label}
                            </span>
                        </div>
                        <div style="font-size:13.5px; color:#475569; margin-top:6px;">Chỉ định chính: <b style="color:#1e293b;">{r['cond']}</b></div>
                    </div>
                """, unsafe_allow_html=True)

        if len(intl_summary) > 0:
            st.caption("Dược phẩm tham chiếu Quốc tế (Cỡ mẫu lớn n ≥ 15):")
            for _, r in intl_summary.iterrows():
                sc = round(r['score'], 1)
                cnt = int(r['cnt'])
                st.markdown(f"""
                    <div class="drug-rec-card">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:15.5px; font-weight:700; color:#0f172a;">{r['drugName']}</span>
                            <span style="background:#f0f9ff; color:#0284c7; font-weight:700; font-size:12px; padding:4px 12px; border-radius:999px; border:1px solid #bae6fd;">
                                Điểm TB: {sc}/10 ({cnt:,} đánh giá)
                            </span>
                        </div>
                        <div style="font-size:13.5px; color:#475569; margin-top:6px;">Chỉ định ghi nhận: <span style="color:#334155;">{r['cond']}</span></div>
                    </div>
                """, unsafe_allow_html=True)

# ==============================================================================
# TRANG 3: TRỢ LÝ TRA CỨU THÔNG TIN THUỐC
# ==============================================================================
elif st.session_state.active_page == "bot":
    st.markdown('<div class="sec-title">Trợ lý Tra cứu Thông tin Thuốc — Đối chiếu Triệu chứng & Dược lý</div>', unsafe_allow_html=True)
    st.caption("Vận hành bằng đối chiếu từ khóa với cơ sở tri thức dược lý MedPulse • Luôn khuyến nghị thăm khám bác sĩ.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "Xin chào! Tôi là **Trợ lý Tra cứu Thông tin Thuốc của hệ thống MedPulse**. Bạn có thể **mô tả tình trạng sức khỏe hoặc triệu chứng đang gặp phải** "
                    "(ví dụ: *sốt nhẹ kèm đau đầu sổ mũi*, *ợ chua nóng rát dạ dày*) để tôi gợi ý nhóm thuốc tham khảo phù hợp, hoặc hỏi chi tiết về công dụng và chỉ báo triệu chứng của bất kỳ loại thuốc nào."
                    + DOCTOR_ADVICE_FOOTER
                )
            }
        ]

    st.markdown("**Gợi ý tình huống tra cứu nhanh (Bấm để thử ngay):**")
    q_cols = st.columns(4)
    sample_questions = [
        "Tôi bị sốt nhẹ, đau đầu và sổ mũi thì nên tham khảo thuốc gì?",
        "Hay bị ợ chua, nóng rát dạ dày sau ăn nên dùng thuốc nào?",
        "Thuốc kháng sinh Augmentin có lưu ý triệu chứng gì?",
        "So sánh thuốc cảm cúm Tiffy và Decolgen"
    ]
    for idx, sq in enumerate(sample_questions):
        if q_cols[idx].button(sq, key=f"sq_{idx}", use_container_width=True):
            st.session_state.chat_history.append({"role": "user", "content": sq})
            reply = query_drug_assistant(sq, df, drug_catalog)
            st.session_state.chat_history.append({"role": "assistant", "content": reply})
            st.rerun()

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    chat_container = st.container(height=420, border=True)
    with chat_container:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    with st.form(key="drug_lookup_chat_form", clear_on_submit=True):
        c_in, c_send = st.columns([5, 1])
        with c_in:
            user_q = st.text_input(
                "Câu hỏi tra cứu",
                placeholder="Mô tả triệu chứng sức khỏe (ví dụ: bị nhức đầu, ho có đờm) hoặc nhập tên thuốc cần tra cứu...",
                label_visibility="collapsed"
            )
        with c_send:
            submitted = st.form_submit_button("Tra cứu", type="primary", use_container_width=True)

    if submitted and user_q.strip():
        st.session_state.chat_history.append({"role": "user", "content": user_q.strip()})
        ai_answer = query_drug_assistant(user_q.strip(), df, drug_catalog)
        st.session_state.chat_history.append({"role": "assistant", "content": ai_answer})
        st.rerun()