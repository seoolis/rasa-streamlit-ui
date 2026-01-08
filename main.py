import streamlit as st
import json
import os
import yaml
import subprocess
import requests
import time
import shutil
import zipfile
from io import BytesIO

# КОНФИГУРАЦИЯ
DB_FILE = "agents_db.json"
RASA_API_URL = "http://127.0.0.1:5005/webhooks/rest/webhook"
RASA_MODEL_PARSE = "http://127.0.0.1:5005/model/parse"

RASA_CONFIG_CONTENT = """
recipe: default.v1
language: ru
pipeline:
  - name: WhitespaceTokenizer
  - name: RegexFeaturizer
  - name: LexicalSyntacticFeaturizer
  - name: CountVectorsFeaturizer
  - name: CountVectorsFeaturizer
    analyzer: char_wb
    min_ngram: 1
    max_ngram: 4
  - name: DIETClassifier
    epochs: 100
  - name: EntitySynonymMapper
  - name: ResponseSelector
    epochs: 100
policies:
  - name: MemoizationPolicy
  - name: TEDPolicy
    max_history: 5
    epochs: 100
  - name: RulePolicy
"""


# 1. КЛАСС АГЕНТА

class Agent:
    def __init__(self, name):
        self.name = name
        # intents: { "intent_name": { "phrases": [], "response": "", "next_agent": None } }
        self.intents = {}
        self.entities = {}  # { "entity": ["val1", "val2"] }

    def add_intent(self, name, phrases, response, next_agent=None):
        self.intents[name] = {
            "phrases": phrases,
            "response": response,
            "next_agent": next_agent
        }

    def add_entity(self, name, values):
        self.entities[name] = values

    def to_dict(self):
        return {
            "name": self.name,
            "intents": self.intents,
            "entities": self.entities
        }

    @staticmethod
    def from_dict(data):
        agent = Agent(data['name'])
        agent.intents = data['intents']
        agent.entities = data.get('entities', {})
        return agent


# 2. МЕНЕДЖЕР RASA

def init_rasa_project():
    """Создает базовую структуру, если её нет"""
    if not os.path.exists("config.yml"):
        with open("config.yml", "w", encoding="utf-8") as f:
            f.write(RASA_CONFIG_CONTENT.strip())

        os.makedirs("data", exist_ok=True)
        with open("domain.yml", "w", encoding="utf-8") as f:
            f.write(
                "version: '2.0'\nsession_config:\n  session_expiration_time: 60\n  carry_over_slots_to_new_session: true\n")


def generate_rasa_files(agents):
    """Превращает агентов в файлы Rasa"""
    nlu_data = {"version": "2.0", "nlu": []}
    domain_data = {
        "version": "2.0",
        "intents": [],
        "entities": [],
        "responses": {},
        "session_config": {"session_expiration_time": 60, "carry_over_slots_to_new_session": True}
    }

    all_intents = set()
    all_entities = set()

    for agent_name, agent in agents.items():
        for ent_name, vals in agent.entities.items():
            all_entities.add(ent_name)
            nlu_data["nlu"].append({
                "lookup": ent_name,
                "examples": "\n".join([f"- {v}" for v in vals])
            })

        for int_name, data in agent.intents.items():
            if int_name not in all_intents:
                all_intents.add(int_name)
                examples = "\n".join([f"- {p}" for p in data['phrases']])
                nlu_data["nlu"].append({"intent": int_name, "examples": examples})
                domain_data["responses"][f"utter_{int_name}"] = [{"text": data['response']}]

    domain_data["intents"] = list(all_intents)
    domain_data["entities"] = list(all_entities)

    stories_data = {"version": "2.0", "stories": []}
    for int_name in all_intents:
        stories_data["stories"].append({
            "story": f"reply to {int_name}",
            "steps": [{"intent": int_name}, {"action": f"utter_{int_name}"}]
        })

    # ЗАПИСЬ
    with open("data/nlu.yml", "w", encoding="utf-8") as f:
        yaml.dump(nlu_data, f, allow_unicode=True, sort_keys=False)
    with open("data/stories.yml", "w", encoding="utf-8") as f:
        yaml.dump(stories_data, f, allow_unicode=True, sort_keys=False)
    with open("domain.yml", "w", encoding="utf-8") as f:
        yaml.dump(domain_data, f, allow_unicode=True, sort_keys=False)


def train_rasa_model():
    """Запускает rasa train, используя прямой путь к программе"""
    path_to_rasa = r"C:\streamlint-rasa\.venv\Scripts\rasa.exe"

    try:
        process = subprocess.run([path_to_rasa, "train"], capture_output=True, text=True)
        if process.returncode == 0:
            return True, "Модель успешно обучена!"
        else:
            return False, f"Ошибка Rasa:\n{process.stderr}"
    except Exception as e:
        return False, f"Не удалось запустить Rasa по пути {path_to_rasa}. Ошибка: {e}"


# 3. UI И СИСТЕМНЫЕ ФУНКЦИИ

def load_db():
    if os.path.exists(DB_FILE):
        with open(DB_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return {name: Agent.from_dict(d) for name, d in data.items()}
    return {}


def save_db(agents):
    data = {name: a.to_dict() for name, a in agents.items()}
    with open(DB_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def create_agent_zip(agent_name, agent_obj):
    """Создает ZIP-архив с конфигурацией конкретного агента"""
    buf = BytesIO()
    with zipfile.ZipFile(buf, "a", zipfile.ZIP_DEFLATED, False) as zf:
        agent_data = json.dumps(agent_obj.to_dict(), ensure_ascii=False, indent=2)
        zf.writestr(f"{agent_name}/agent_config.json", agent_data)
        nlu = {"version": "2.0", "nlu": []}
        for int_name, data in agent_obj.intents.items():
            examples = "\n".join([f"- {p}" for p in data['phrases']])
            nlu["nlu"].append({"intent": int_name, "examples": examples})

        zf.writestr(f"{agent_name}/nlu.yml", yaml.dump(nlu, allow_unicode=True))

    return buf.getvalue()

st.set_page_config(
    page_title="Rasa Agent Builder",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Инициализация
init_rasa_project()
if 'agents' not in st.session_state:
    st.session_state['agents'] = load_db()
if 'agent_chats' not in st.session_state:
    st.session_state['agent_chats'] = {}
if 'active_chats' not in st.session_state:
    st.session_state['active_chats'] = []
if 'current_agent_name' not in st.session_state:
    st.session_state['current_agent_name'] = None
if 'selected_chat_agent' not in st.session_state:
    st.session_state['selected_chat_agent'] = None
if 'active_chat_name' not in st.session_state:
    st.session_state['active_chat_name'] = None
if 'active_tab_index' not in st.session_state:
    st.session_state['active_tab_index'] = 0

# САЙДБАР
with st.sidebar:
    st.title("🛠 Rasa Конструктор")

    with st.expander("👤 Создать нового агента", expanded=False):
        new_name = st.text_input("Имя (на англ.)", key="create_name")
        if st.button("Создать", use_container_width=True):
            if new_name and new_name not in st.session_state['agents']:
                st.session_state['agents'][new_name] = Agent(new_name)
                save_db(st.session_state['agents'])
                st.success(f"Агент {new_name} создан!")
                st.rerun()

    agent_names = list(st.session_state['agents'].keys())
    if not agent_names:
        st.warning("Сначала создайте агента")
        st.stop()

    selected_agent = st.selectbox("🎯 Агент для настройки:", agent_names)
    agent = st.session_state['agents'][selected_agent]

    st.divider()

    with st.expander("🧠 Обучение (Интенты)", expanded=False):
        i_name = st.text_input("Имя интента (id)", key="intent_input")
        i_phrases = st.text_area("Фразы (по строкам)", key="phrases_input", help="Каждая фраза с новой строки")
        i_response = st.text_input("Ответ бота", key="response_input")

        transfer_targets = ["Нет"] + [n for n in agent_names if n != selected_agent]
        i_transfer = st.selectbox("Перевод на агента:", transfer_targets)
        next_ag = None if i_transfer == "Нет" else i_transfer

        if st.button("💾 Сохранить интент", use_container_width=True):
            phrases_list = [p.strip() for p in i_phrases.split('\n') if p.strip()]
            if i_name and phrases_list and i_response:
                agent.add_intent(i_name, phrases_list, i_response, next_ag)
                save_db(st.session_state['agents'])
                st.success(f"Интент {i_name} сохранен!")
            else:
                st.error("Заполните все поля")

    with st.expander("📦 Сущности (Entities)", expanded=False):
        ent_name = st.text_input("Имя сущности (eng)", key="ent_name_input")
        ent_values = st.text_area("Значения (через запятую)", key="ent_values_input")

        if st.button("📦 Добавить сущность", use_container_width=True):
            if ent_name and ent_values:
                val_list = [v.strip() for v in ent_values.split(',')]
                agent.add_entity(ent_name, val_list)
                save_db(st.session_state['agents'])
                st.success(f"Сущность {ent_name} добавлена!")
                st.rerun()
            else:
                st.error("Заполните поля")

    with st.expander("📤 Экспорт и файлы", expanded=False):
        try:
            zip_data = create_agent_zip(selected_agent, agent)
            st.download_button(
                label=f"📦 Скачать {selected_agent}.zip",
                data=zip_data,
                file_name=f"agent_{selected_agent}.zip",
                mime="application/zip",
                use_container_width=True
            )
            st.caption("Архив содержит config.json и nlu.yml")
        except Exception as e:
            st.error(f"Ошибка архива: {e}")

    st.divider()

    if st.button("🚀 ЗАПУСТИТЬ ОБУЧЕНИЕ RASA", use_container_width=True, type="primary"):
        with st.spinner("Обучаем..."):
            generate_rasa_files(st.session_state['agents'])
            success, msg = train_rasa_model()
            if success:
                st.success(msg)
            else:
                st.error(msg)

# ЧАТ

def get_agent_greeting(agent_name):
    """Получает приветственное сообщение для агента"""
    if agent_name not in st.session_state['agents']:
        return f"Здравствуйте! Я {agent_name}. Чем могу помочь?"
    agent = st.session_state['agents'][agent_name]
    if 'greeting' in agent.intents:
        return agent.intents['greeting']['response']
    return f"Здравствуйте! Я {agent_name}. Чем могу помочь?"

def get_agent_color(agent_name):
    colors = {
        "Sales": "#FF6B6B",
        "Support": "#4ECDC4",
        "Test": "#95E1D3"
    }
    return colors.get(agent_name, "#95A5A6")


def process_message(user_text, current_agent_name):
    if current_agent_name not in st.session_state['agent_chats']:
        st.session_state['agent_chats'][current_agent_name] = []
    st.session_state['agent_chats'][current_agent_name].append({
        "role": "user",
        "content": user_text
    })

    try:
        parse_resp = requests.post(RASA_MODEL_PARSE, json={"text": user_text})
        nlu_result = parse_resp.json()

        intent = nlu_result['intent']['name']
        confidence = nlu_result['intent']['confidence']
        entities = nlu_result.get('entities', [])

        found_agent = current_agent_name
        current_agent_obj = st.session_state['agents'][current_agent_name]

        if intent in current_agent_obj.intents:
            target = current_agent_obj.intents[intent].get('next_agent')

            if target and target not in ["Нет", "None", None]:
                found_agent = target

        full_trace = {
            "intent": intent,
            "confidence": confidence,
            "entities": entities,
            "owner_agent": current_agent_name
        }

        if found_agent != current_agent_name:
            st.session_state['agent_chats'][current_agent_name].append({
                "role": "assistant",
                "content": f"Перенаправляю ваш запрос агенту {found_agent}...",
                "is_transfer": True,
                "trace": {**full_trace, "action": "handover_detected"}
            })

            placeholder = st.empty()
            for i in range(2, 0, -1):
                placeholder.markdown(f"### 🔄 Переключение на {found_agent}...")
                time.sleep(1)
            placeholder.empty()

            if found_agent not in st.session_state['active_chats']:
                st.session_state['active_chats'].append(found_agent)

            st.session_state['active_chat_name'] = found_agent
            st.rerun()

        else:
            if intent in current_agent_obj.intents:
                bot_text = current_agent_obj.intents[intent].get('response', "Ответ не найден")
            else:
                bot_text = "Я распознал интент " + intent + ", но у меня нет на него своего ответа."

            st.session_state['agent_chats'][current_agent_name].append({
                "role": "assistant",
                "content": bot_text,
                "trace": full_trace
            })
            st.rerun()

    except Exception as e:
        st.error(f"Ошибка в process_message: {e}")

agent_names = list(st.session_state['agents'].keys())
if not agent_names:
    st.warning("Сначала создайте агента в сайдбаре")
    st.stop()

if not st.session_state['active_chats']:
    st.title("🤖 Чат с Rasa")
    st.markdown("---")

    st.subheader("Выберите агента для начала разговора")

    selected_for_chat = st.selectbox(
        "С кем вы хотите поговорить?",
        options=["-- Выберите агента --"] + agent_names,
        key="agent_selector",
        label_visibility="collapsed"
    )

    if st.button("Начать чат 🚀", use_container_width=True, type="primary",
                 disabled=(selected_for_chat == "-- Выберите агента --")):
        if selected_for_chat and selected_for_chat != "-- Выберите агента --":
            if selected_for_chat not in st.session_state['agent_chats']:
                st.session_state['agent_chats'][selected_for_chat] = []
                greeting = get_agent_greeting(selected_for_chat)
                st.session_state['agent_chats'][selected_for_chat].append({
                    "role": "assistant",
                    "content": greeting,
                    "agent": selected_for_chat,
                    "is_greeting": True
                })
            st.session_state['active_chats'].append(selected_for_chat)
            st.session_state['selected_chat_agent'] = selected_for_chat
            st.session_state['current_agent_name'] = selected_for_chat
            st.rerun()
    st.stop()

col_header1, col_header2 = st.columns([3, 1])
with col_header1:
    st.title("🤖 Чат с Rasa")
with col_header2:
    try:
        response = requests.get("http://127.0.0.1:5005/", timeout=2)
        server_status, status_color = ("🟢 Доступен", "#00C851") if response.status_code == 200 else (
        "🟡 Ошибка", "#FFBB33")
    except:
        server_status, status_color = ("🔴 Не запущен", "#FF4444")
    st.markdown(
        f'<div style="border: 1px solid {status_color}; border-radius: 6px; padding: 6px; text-align: center;">{server_status}</div>',
        unsafe_allow_html=True)

# Кнопка добавления нового чата
with st.expander("➕ Открыть новый диалог с другим агентом", expanded=False):
    available = [a for a in agent_names if a not in st.session_state['active_chats']]
    if available:
        new_chat_agent = st.selectbox("Выберите агента:", ["-- Выберите --"] + available)
        if st.button("Подключить агента", use_container_width=True):
            if new_chat_agent != "-- Выберите --":
                if new_chat_agent not in st.session_state['agent_chats']:
                    st.session_state['agent_chats'][new_chat_agent] = [
                        {"role": "assistant", "content": get_agent_greeting(new_chat_agent), "agent": new_chat_agent,
                         "is_greeting": True}]
                st.session_state['active_chats'].append(new_chat_agent)
                st.session_state['active_chat_name'] = new_chat_agent
                st.rerun()

st.divider()

# ЛОГИКА ВКЛАДОК
if st.session_state['active_chats']:
    if st.session_state['active_chat_name'] not in st.session_state['active_chats']:
        st.session_state['active_chat_name'] = st.session_state['active_chats'][0]

    cols = st.columns(len(st.session_state['active_chats']) + 1)
    for i, name in enumerate(st.session_state['active_chats']):
        is_active = (name == st.session_state['active_chat_name'])
        if cols[i].button(name, key=f"tab_{name}", use_container_width=True,
                          type="primary" if is_active else "secondary"):
            st.session_state['active_chat_name'] = name
            st.rerun()

    active_agent = st.session_state['active_chat_name']
    agent_color = get_agent_color(active_agent)

    # Панель управления выбранным агентом
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.subheader(f"Вы общаетесь с: {active_agent}")
    if c2.button("🗑️ Очистить", key=f"clr_{active_agent}", use_container_width=True):
        st.session_state['agent_chats'][active_agent] = [st.session_state['agent_chats'][active_agent][0]]
        st.rerun()
    if c3.button("❌ Закрыть", key=f"cls_{active_agent}", use_container_width=True):
        st.session_state['active_chats'].remove(active_agent)
        st.session_state['active_chat_name'] = None
        st.rerun()

    # ИСТОРИЯ СООБЩЕНИЙ
    for msg in st.session_state['agent_chats'].get(active_agent, []):
        if msg.get('is_transfer'):
            target_name = msg.get('trace', {}).get('owner_agent', "другому агенту")
            st.info(f"🔄 Перенаправляю ваш запрос: **{target_name}**")

        with st.chat_message(msg['role']):
            st.write(msg['content'])

            if 'trace' in msg:
                with st.expander("🔍 Trace"):
                    st.json(msg['trace'])

    # Поле ввода
    u_text = st.chat_input(f"Напишите {active_agent}...")
    if u_text:
        process_message(u_text, active_agent)
else:
    st.info("Нет активных диалогов.")