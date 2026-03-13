import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Student Performance Optimizer",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: white;
        text-align: center;
        padding: 20px;
        background: linear-gradient(90deg, #4776E6 0%, #8E54E9 100%);
        border-radius: 10px;
        margin-bottom: 30px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .student-card {
        background: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px;
        border-left: 5px solid #4776E6;
    }
    .metric-good {
        color: #10b981;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .metric-bad {
        color: #ef4444;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .recommendation-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .factor-card {
        background: #f8f9fa;
        padding: 10px;
        border-radius: 8px;
        margin: 5px 0px;
        border-left: 3px solid #4776E6;
    }
    .stButton>button {
        background: linear-gradient(90deg, #4776E6 0%, #8E54E9 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 10px 20px;
        border-radius: 5px;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #2196f3;
        margin: 10px 0px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Деректерді жүктеу"""
    try:
        df = pd.read_csv("ONLINE EDUCATION SYSTEM REVIEW.csv")
        return df
    except:
        st.warning("CSV файлы табылмады, демо-деректер қолданылады")
        n_samples = 100
        data = {
            'Clearing doubts with faculties in online mode': np.random.randint(1, 6, n_samples),
            'Your interaction in online mode': np.random.randint(1, 6, n_samples),
            'Study time (Hours)': np.random.uniform(1, 12, n_samples).round(1),
            'Number of Subjects': np.random.randint(3, 10, n_samples),
            'Age(Years)': np.random.randint(17, 25, n_samples),
            'Time spent on social media (Hours)': np.random.uniform(0, 8, n_samples).round(1),
            'Sleep time (Hours)': np.random.uniform(5, 9, n_samples).round(1),
            'Internet facility in your locality': np.random.randint(1, 6, n_samples),
            'Family size': np.random.randint(2, 7, n_samples),
            'Interested in Gaming?': np.random.choice(['Yes', 'No'], n_samples),
            'Have separate room for studying?': np.random.choice(['Yes', 'No'], n_samples),
            'Do elderly people monitor you?': np.random.choice(['Yes', 'No'], n_samples),
            'Are you involved in any sports?': np.random.choice(['Yes', 'No'], n_samples),
            'Engaged in group studies?': np.random.choice(['Yes', 'No'], n_samples),
            'Average marks scored before pandemic in traditional classroom': np.random.choice(['71-80', '81-90', '91-100'], n_samples),
            'Performance in online': np.random.randint(3, 10, n_samples)
        }
        return pd.DataFrame(data)

SHAP_VALUES = {
    'doubt_clearing': 0.5533,
    'interaction': 0.4018,
    'internet_quality': 0.1736,
    'study_time': 0.0923,
    'num_subjects': 0.0593,
    'social_time': 0.0514,
    'age': 0.0467,
    'sleep_time': 0.0466,
    'prev_performance': 0.0412,
    'separate_room': 0.0292
}

FACTOR_INFO = {
    'doubt_clearing': {
        'name': 'Оқытушымен кері байланыс',
        'min': 1, 'max': 5, 'optimal': (4, 5),
        'shap': 0.5533,
        'description': 'Сабақ барысында сұрақ қою, күмәндерді сұрау'
    },
    'interaction': {
        'name': 'Сабақтағы белсенділік',
        'min': 1, 'max': 5, 'optimal': (4, 5),
        'shap': 0.4018,
        'description': 'Пікірталасқа қатысу, жауап беру'
    },
    'internet_quality': {
        'name': 'Интернет сапасы',
        'min': 1, 'max': 5, 'optimal': (4, 5),
        'shap': 0.1736,
        'description': 'Интернет байланысының сапасы'
    },
    'study_time': {
        'name': 'Оқу уақыты (сағ/күн)',
        'min': 0, 'max': 12, 'optimal': (6, 8),
        'shap': 0.0923,
        'description': 'Күніне оқуға кететін уақыт'
    },
    'num_subjects': {
        'name': 'Пән саны',
        'min': 1, 'max': 20, 'optimal': (5, 7),
        'shap': 0.0593,
        'description': 'Семестрдегі пәндер саны'
    },
    'social_time': {
        'name': 'Әлеуметтік желі (сағ/күн)',
        'min': 0, 'max': 10, 'optimal': (0, 2),
        'shap': 0.0514,
        'description': 'Әлеуметтік желідегі уақыт'
    },
    'age': {
        'name': 'Жасы',
        'min': 16, 'max': 40, 'optimal': (18, 25),
        'shap': 0.0467,
        'description': 'Студент жасы'
    },
    'sleep_time': {
        'name': 'Ұйқы уақыты (сағ)',
        'min': 4, 'max': 10, 'optimal': (7, 8),
        'shap': 0.0466,
        'description': 'Тәуліктік ұйқы уақыты'
    },
    'prev_performance': {
        'name': 'Бұрынғы үлгерім',
        'min': 1, 'max': 10, 'optimal': (7, 10),
        'shap': 0.0412,
        'description': 'Пандемияға дейінгі үлгерім'
    },
    'separate_room': {
        'name': 'Жеке бөлме',
        'min': 0, 'max': 1, 'optimal': (1, 1),
        'shap': 0.0292,
        'description': 'Жеке оқу бөлмесінің болуы'
    }
}

ACTIONS = {
    1: {
        'name': 'ask_more_questions',
        'description': 'Оқытушыға көбірек сұрақ қою',
        'target': 'doubt_clearing',
        'effect': '+0.8',
        'effectiveness': 0.55,
        'icon': ' '
    },
    2: {
        'name': 'consult_with_teacher',
        'description': 'Оқытушымен жеке кеңесу',
        'target': 'doubt_clearing',
        'effect': '+1.0',
        'effectiveness': 0.55,
        'icon': ' '
    },
    3: {
        'name': 'participate_in_discussions',
        'description': 'Пікірталасқа белсенді қатысу',
        'target': 'interaction',
        'effect': '+0.8',
        'effectiveness': 0.40,
        'icon': ' '
    },
    4: {
        'name': 'answer_questions',
        'description': 'Мұғалім сұрақтарына жауап беру',
        'target': 'interaction',
        'effect': '+0.6',
        'effectiveness': 0.40,
        'icon': ' '
    },
    5: {
        'name': 'improve_internet',
        'description': 'Интернет сапасын жақсарту',
        'target': 'internet_quality',
        'effect': '+1.0',
        'effectiveness': 0.17,
        'icon': ' '
    },
    6: {
        'name': 'increase_study_time',
        'description': 'Оқуға көбірек уақыт бөлу',
        'target': 'study_time',
        'effect': '+1.0',
        'effectiveness': 0.09,
        'icon': ' '
    },
    7: {
        'name': 'reduce_subjects',
        'description': 'Пән санын азайту',
        'target': 'num_subjects',
        'effect': '-1',
        'effectiveness': 0.06,
        'icon': ' '
    },
    8: {
        'name': 'reduce_social_media',
        'description': 'Әлеуметтік желі уақытын азайту',
        'target': 'social_time',
        'effect': '-1.0',
        'effectiveness': 0.05,
        'icon': ' '
    },
    9: {
        'name': 'improve_sleep',
        'description': 'Ұйқы режимін түзету',
        'target': 'sleep_time',
        'effect': '→7.5',
        'effectiveness': 0.05,
        'icon': ' '
    },
    10: {
        'name': 'create_study_space',
        'description': 'Жеке оқу орнын жасау',
        'target': 'separate_room',
        'effect': '+1',
        'effectiveness': 0.03,
        'icon': ' '
    }
}
def extract_state_from_student(student_data):
    """Студент деректерінен күйді алу"""
    state = {}
    
    binary_mapping = {'Yes': 1, 'No': 0}
    
    state['doubt_clearing'] = float(student_data.get('Clearing doubts with faculties in online mode', 3))
    state['interaction'] = float(student_data.get('Your interaction in online mode', 3))
    state['internet_quality'] = float(student_data.get('Internet facility in your locality', 3))
    state['study_time'] = float(student_data.get('Study time (Hours)', 4))
    state['num_subjects'] = float(student_data.get('Number of Subjects', 5))
    state['social_time'] = float(student_data.get('Time spent on social media (Hours)', 2))
    state['age'] = float(student_data.get('Age(Years)', 20))
    state['sleep_time'] = float(student_data.get('Sleep time (Hours)', 7))
    state['separate_room'] = binary_mapping.get(student_data.get('Have separate room for studying?', 'No'), 0)
    
    # Бұрынғы үлгерім
    marks = student_data.get('Average marks scored before pandemic in traditional classroom', '71-80')
    marks_map = {'0-10':1, '11-20':2, '21-30':3, '31-40':4, '41-50':5,
                 '51-60':6, '61-70':7, '71-80':8, '81-90':9, '91-100':10}
    state['prev_performance'] = marks_map.get(marks, 8)
    
    return state

def estimate_performance(state_dict):
    """Үлгерімді бағалау"""
    base = 5.0
    
    base += (state_dict.get('doubt_clearing', 3) - 3) * 0.55 * 2
    base += (state_dict.get('interaction', 3) - 3) * 0.40 * 2
    base += (state_dict.get('internet_quality', 3) - 3) * 0.17 * 2
    base += (state_dict.get('study_time', 4) - 4) * 0.09
    base += state_dict.get('separate_room', 0) * 0.03 * 3
    base += state_dict.get('prev_performance', 5) * 0.04
    
    base -= state_dict.get('social_time', 2) * 0.05
    base -= max(0, state_dict.get('num_subjects', 5) - 7) * 0.06
    
    sleep = state_dict.get('sleep_time', 7)
    if sleep < 6 or sleep > 9:
        base -= 0.5
    
    return np.clip(base, 1, 10)

def get_factor_status(value, optimal_min, optimal_max):
    if optimal_min <= value <= optimal_max:
        return "✅", "Жақсы", "#10b981"
    elif value < optimal_min:
        return "⬆️", f"{optimal_min - value:.1f} кем", "#f59e0b"
    else:
        return "⬇️", f"{value - optimal_max:.1f} артық", "#f59e0b"

def get_recommendations(state_dict, top_k=5):
    recommendations = []
    
    for action_id, action in ACTIONS.items():
        target = action['target']
        current_val = state_dict.get(target, 0)
        target_info = FACTOR_INFO[target]
        opt_min, opt_max = target_info['optimal']
        
        need_score = 0
        
        if current_val < opt_min:
            need = (opt_min - current_val) / (opt_min - target_info['min'])
            need_score = need * target_info['shap'] * 10
        elif current_val > opt_max and target in ['social_time', 'num_subjects']:
            need = (current_val - opt_max) / (target_info['max'] - opt_max)
            need_score = need * target_info['shap'] * 10
        
        if need_score > 0:
            effect_val = float(action['effect'].replace('+', '').replace('→', '').replace('-', ''))
            new_val = current_val
            if '+' in action['effect']:
                new_val = min(target_info['max'], current_val + effect_val)
            elif '-' in action['effect']:
                new_val = max(target_info['min'], current_val - effect_val)
            elif '→' in action['effect']:
                new_val = effect_val
            
            recommendations.append({
                'action_id': action_id,
                'description': action['description'],
                'target': target_info['name'],
                'need_score': need_score,
                'effectiveness': action['effectiveness'],
                'current_val': current_val,
                'new_val': new_val,
                'icon': action['icon'],
                'effect': action['effect']
            })
    
    recommendations.sort(key=lambda x: x['need_score'], reverse=True)
    return recommendations[:top_k]

def create_gauge_chart(value, title):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': title},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={
            'axis': {'range': [1, 10]},
            'bar': {'color': "#4776E6"},
            'steps': [
                {'range': [1, 4], 'color': "#ffcccc"},
                {'range': [4, 7], 'color': "#fff2cc"},
                {'range': [7, 10], 'color': "#ccffcc"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 7
            }
        }
    ))
    fig.update_layout(height=200, margin=dict(l=20, r=20, t=50, b=20))
    return fig



st.markdown('<div class="main-header"> Student Performance Optimization System</div>', 
            unsafe_allow_html=True)

df = load_data()

with st.sidebar:
    #st.image("https://img.icons8.com/fluency/96/student-male--v1.png", width=80)
    st.title("⚙️ Басқару панелі")
    
    st.subheader(" Студентті таңдау")
    
    if 'student_idx' not in st.session_state:
        st.session_state['student_idx'] = 0
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Кездейсоқ"):
            st.session_state['student_idx'] = np.random.randint(len(df))
    with col2:
        if st.button("Қайта"):
            st.session_state['student_idx'] = 0
    
    student_idx = st.selectbox(
        "Студент индексі",
        options=range(len(df)),
        index=st.session_state['student_idx'],
        format_func=lambda x: f"Студент #{x}"
    )
    st.session_state['student_idx'] = student_idx
    

student_data = df.iloc[student_idx].to_dict()
state_dict = extract_state_from_student(student_data)
performance = estimate_performance(state_dict)

st.markdown(f'<div class="student-card">', unsafe_allow_html=True)

col1, col2, col3 = st.columns([1, 2, 1])

with col1:
    st.image("https://img.icons8.com/fluency/96/user-male-circle--v1.png", width=120)

with col2:
    st.markdown(f"###  Студент #{student_idx}")
    st.markdown(f"**Жасы:** {state_dict.get('age', 20):.0f} жас")
    st.markdown(f"**Пән саны:** {state_dict.get('num_subjects', 5):.0f}")
    st.markdown(f"**Бұрынғы үлгерім:** {state_dict.get('prev_performance', 8):.1f}/10")

with col3:
    st.metric("Қазіргі үлгерім", f"{performance:.1f} / 10")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown("###  Студент факторлары")

cols = st.columns(2)

for idx, (factor_key, info) in enumerate(FACTOR_INFO.items()):
    if factor_key in state_dict:
        value = state_dict[factor_key]
        icon, status_msg, color = get_factor_status(value, info['optimal'][0], info['optimal'][1])
        
        with cols[idx % 2]:
            st.markdown(f"""
            <div class="factor-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <strong>{info['name']}</strong><br>
                        <small>{info['description']}</small>
                    </div>
                    <div style="text-align: right;">
                        <span style="font-size: 1.5rem; color: {color};">{value:.1f}</span><br>
                        <span style="color: {color};">{icon} {status_msg}</span>
                    </div>
                </div>
                <div style="margin-top: 5px;">
                    <small>Оңтайлы: {info['optimal'][0]}-{info['optimal'][1]} | SHAP: {info['shap']*100:.1f}%</small>
                </div>
            </div>
            """, unsafe_allow_html=True)

st.markdown("###  Жасанды интеллект ұсыныстары")

if st.button(" Рекомендация алу", use_container_width=True):
    with st.spinner("Талдау жүргізілуде..."):
        recommendations = get_recommendations(state_dict)
        
        if recommendations:
            for i, rec in enumerate(recommendations):
                st.markdown(f"""
                <div class="recommendation-card">
                    <div style="display: flex; align-items: center;">
                        <span style="font-size: 2rem; margin-right: 15px;">{rec['icon']}</span>
                        <div>
                            <h4 style="margin: 0;">{i+1}. {rec['description']}</h4>
                            <p style="margin: 5px 0; opacity: 0.9;"> Мақсат: {rec['target']} {rec['effect']}</p>
                            <div style="display: flex; gap: 20px; margin-top: 5px;">
                                <span>{rec['current_val']:.1f} → {rec['new_val']:.1f}</span>
                                <span>Тиімділік: {rec['effectiveness']*100:.0f}%</span>
                                <span>Қажеттілік: {rec['need_score']:.1f}</span>
                            </div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Барлық факторлар оңтайлы! Қосымша рекомендация қажет емес.")



st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 10px;'>
    <p>© 2026 Student Performance Optimization System | SHAP + Reinforcement Learning</p>
    <p style='font-size: 0.8rem;'>Бұл жүйе студенттердің үлгеріміне әсер ететін факторларды талдап, жеке рекомендациялар береді</p>
</div>
""", unsafe_allow_html=True)


