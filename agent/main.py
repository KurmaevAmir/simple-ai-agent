import json
import logging
import operator
import os
import re
import sqlite3
from typing import Annotated, Any, Optional, TypedDict

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langgraph.graph import END, START, StateGraph

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

load_dotenv()

HF_MODEL_NAME: str = os.environ.get(
    "HF_MODEL_NAME",
    "Qwen/Qwen2.5-7B-Instruct"
)
HF_TOKEN: Optional[str] = os.environ.get("HUGGINGFACE_API_TOKEN", None)

CHINOOK_DB: str = "../data/chinook.db"
TITANIC_CSV: str = "../data/titanic.csv"

FORBIDDEN_SQL_PATTERNS: list[str] = [
    r";", r"\bINSERT\b", r"\bUPDATE\b", r"\bDELETE\b", r"\bDROP\b",
    r"\bATTACH\b",
    r"\bDETACH\b", r"\bPRAGMA\b", r"\bREPLACE\b", r"\bALTER\b", r"\bCREATE\b",
    r"\bTRUNCATE\b", r"\bGRANT\b", r"\bREVOKE\b", r"\bEXEC\b", r"\bEXECUTE\b"
]

GLOBAL_STORE: dict[str, Any] = {}


class AgentState(TypedDict, total=False):
    """
    Тип состояния агента (используется в графе выполнения).

    Args:
        question: Текущий вопрос пользователя.
        total_plan: План выполнения (какие инструменты использовать).
        total_results: Список результатов, возвращённых инструментами.
        trace: Список строк трассировки выполнения.
        final_answer: Итоговый ответ (если сформирован).
        completed_tools: Список завершённых инструментов (идентификаторы).
    """

    question: str
    total_plan: dict[str, Any]
    total_results: Annotated[list, operator.add]
    trace: list[str]
    final_answer: Optional[str]
    completed_tools: Annotated[list, operator.add]


def call_llm_strict(llm: ChatHuggingFace, message: list[Any]) -> str:
    """
    Вызов LLM и получение текстового контента ответа.

    Args:
        llm: Экземпляр ChatHuggingFace.
        message: Список сообщений (SystemMessage/HumanMessage и т.п.).

    Returns:
        Контент ответа в виде строки. Если объект ответа не имеет
        атрибута `content`, возвращается строковое представление ответа.
    """
    response = llm.invoke(message)
    return getattr(response, "content", str(response))


def initialize_llm() -> ChatHuggingFace:
    """
    Инициализация и обёртка HuggingFace модели в ChatHuggingFace.

    Returns:
        Инициализированный объект ChatHuggingFace.
    """
    logger.info(f"Инициализация HuggingFace модели: {HF_MODEL_NAME}")

    llm = HuggingFaceEndpoint(
        repo_id=HF_MODEL_NAME,
        huggingfacehub_api_token=HF_TOKEN,
        temperature=0.1,
        max_new_tokens=512,
        task="text-generation",
    )
    return ChatHuggingFace(llm=llm)


LLM: ChatHuggingFace = initialize_llm()


def csv_tool_node(state: AgentState) -> dict[str, Any]:
    """
    Инструмент для работы с CSV (Titanic). Загружает данные и
    выполняет операции: show, count, aggregate согласно инструкциям LLM
    или эвристики.

    Args:
        state: Состояние агента, содержащее ключи:
            - question: вопрос пользователя,
            - trace: список трассировки.

    Returns:
        Словарь с ключами:
            - 'total_results': список словарей с результатом под ключом 'csv'
            - 'completed_tools': список завершённых инструментов (['csv'])
    """
    question = state.get('question', '')
    trace = state.get('trace', [])
    trace.append(f'CSV tool: обработка вопроса: "{question}"')

    df = GLOBAL_STORE.get('titanic_df')

    if df is None:
        if not os.path.exists(TITANIC_CSV):
            error_msg = f'{TITANIC_CSV} не найден.'
            logger.error(error_msg)
            csv_payload = {'error': error_msg}
            trace.append(error_msg)
            return {
                'total_results': [{'csv': csv_payload}],
                'completed_tools': ['csv']
            }

        try:
            df = pd.read_csv(TITANIC_CSV)
            df.columns = [column.strip() for column in df.columns]
            GLOBAL_STORE['titanic_df'] = df
            trace.append(
                f'CSV загружен: {len(df)} строк, {len(df.columns)} столбцов')
            logger.info(trace[-1])
        except Exception as e:
            error_msg = f'Ошибка чтения CSV: {e}'
            logger.error(error_msg)
            csv_payload = {'error': error_msg}
            trace.append(error_msg)
            return {
                'total_results': [{'csv': csv_payload}],
                'completed_tools': ['csv']
            }

    messages = [
        SystemMessage(content=(
            "Вы анализируете данные Титаника. Таблица содержит столбцы: "
            "PassengerId, Survived (0/1), Pclass (1-3), Name, Sex, Age, SibSp,"
            " Parch, Ticket, Fare, Cabin, Embarked.\n\n"
            "Верните ТОЛЬКО JSON с полями:\n"
            "- action: 'show' (показать строки), 'count' (подсчёт), "
            "или 'aggregate' (агрегация)\n"
            "- filter: pandas query выражение (например: 'Age < 10' или "
            "'Sex == \"female\" & Pclass == 1')\n"
            "- group_by: список столбцов для группировки (например: ['Sex', "
            "'Survived'])\n"
            "- agg: словарь агрегаций (например: {'Age': 'mean', 'Survived': "
            "'sum'})\n"
            "- columns: список столбцов для отображения (пустой = все)\n"
            "- limit: максимальное количество строк (опционально)\n\n"
            "ВАЖНО: Отвечайте ТОЛЬКО валидным JSON, без дополнительного "
            "текста.\n"
            "Пример: {\"action\": \"aggregate\", \"filter\": \"Age < 10\", "
            "\"group_by\": [], \"agg\": {\"PassengerId\": \"count\"},"
            " \"columns\": []}"
        )),
        HumanMessage(content=f"Вопрос: {question}")
    ]

    try:
        content = call_llm_strict(LLM, messages)
    except Exception as e:
        logger.warning(
            f'CSV tool: LLM вызов не удался {e}, применяю эвристику')
        content = ''

    instr = None
    try:
        if content:
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                instr = json.loads(json_match.group(0))
            else:
                instr = json.loads(content.strip())

        if not isinstance(instr, dict):
            raise ValueError("Ответ не является словарём")

    except Exception as e:
        logger.warning(
            f"CSV tool: LLM не вернул корректный JSON ({e}), применяю "
            f"эвристику")
        trace.append(
            f"CSV tool: Fallback на эвристику (ошибка парсинга: {e})")

    if instr is None:
        ql = question.lower()
        if any(word in ql for word in ['младше', 'моложе', 'younger',
                                       'less than', 'меньше']):
            age_match = re.search(r'(\d+)', ql)
            age = int(age_match.group(1)) if age_match else 10
            instr = {
                'action': 'show',
                'filter': f'Age < {age}',
                'group_by': [],
                'agg': {},
                'columns': ['Name', 'Age', 'Sex', 'Survived']
            }
        elif any(word in ql for word in ['сколько', 'количество',
                                         'count', 'how many']):
            instr = {
                'action': 'aggregate',
                'filter': '',
                'group_by': [],
                'agg': {'PassengerId': 'count'},
                'columns': []
            }
        elif any(word in ql for word in ['выжи', 'survived', 'спас']):
            instr = {
                'action': 'aggregate',
                'filter': 'Survived == 1',
                'group_by': [],
                'agg': {'Survived': 'sum'},
                'columns': []
            }
        elif any(word in ql for word in ['сравни', 'compare',
                                         'мужчин', 'женщин', 'sex']):
            instr = {
                'action': 'aggregate',
                'filter': '',
                'group_by': ['Sex'],
                'agg': {'Survived': 'mean'},
                'columns': []
            }
        elif any(word in ql for word in ['интересн', 'расскаж',
                                         'информац', 'данн']):
            instr = {
                'action': 'aggregate',
                'filter': '',
                'group_by': ['Sex', 'Survived'],
                'agg': {'PassengerId': 'count', 'Age': 'mean'},
                'columns': []
            }
        else:
            instr = {
                'action': 'show',
                'filter': '',
                'group_by': [],
                'agg': {},
                'columns': [],
                'limit': 5
            }

    action = instr.get('action', 'show')
    filter_expr = instr.get('filter', '')
    group_by = instr.get('group_by', [])
    agg = instr.get('agg', {})
    columns = instr.get('columns', [])
    limit = instr.get('limit', None)

    df_work = df.copy()

    if filter_expr:
        if not re.match(r'^[\w\s<>=!&|().,\'"-:]+$', filter_expr):
            error_msg = 'Небезопасный фильтр отклонён'
            logger.warning(f"CSV tool: {error_msg}: {filter_expr}")
            csv_payload = {'error': 'invalid_filter'}
            trace.append(error_msg)
            return {
                'total_results': [{'csv': csv_payload}],
                'completed_tools': ['csv']
            }
        try:
            df_work = df_work.query(filter_expr)
            logger.info(f"Фильтр применён: {len(df_work)} строк осталось")
            trace.append(
                f'CSV tool: фильтр применён, {len(df_work)} строк '
                f'осталось')
        except Exception as e:
            error_msg = f'Ошибка фильтрации: {e}'
            logger.error(error_msg)
            csv_payload = {'error': f'query_error: {e}'}
            trace.append(error_msg)
            return {
                'total_results': [{'csv': csv_payload}],
                'completed_tools': ['csv']
            }

    if action == 'show':
        res = df_work
        if columns:
            cols_ok = [c for c in columns if c in res.columns]
            if cols_ok:
                res = res[cols_ok]
        if limit:
            res = res.head(int(limit))
        csv_payload = {
            'type': 'rows',
            'data': res.to_dict(orient='records')
        }
        trace.append(f'CSV tool: показано {len(res)} строк')

    elif action == 'count':
        cnt = len(df_work)
        csv_payload = {'type': 'count', 'count': cnt}
        trace.append(f'CSV tool: подсчёт = {cnt}')

    elif action == 'aggregate':
        try:
            if group_by:
                valid_groups = [g for g in group_by if g in df_work.columns]
                valid_agg = {k: v for k, v in agg.items() if
                             k in df_work.columns}

                if valid_groups and valid_agg:
                    res_df = df_work.groupby(valid_groups).agg(
                        valid_agg).reset_index()
                    csv_payload = {
                        'type': 'table',
                        'data': res_df.to_dict(orient='records')
                    }
                    trace.append(
                        f'CSV tool: агрегация по группам -> {len(res_df)} '
                        f'строк')
                else:
                    raise ValueError(
                        "Некорректные столбцы для группировки/агрегации")
            else:
                out = {}
                for col, fn in agg.items():
                    if col not in df_work.columns:
                        continue
                    fn_l = str(fn).lower()
                    if fn_l == 'mean':
                        out[col] = float(df_work[col].mean())
                    elif fn_l == 'sum':
                        out[col] = float(df_work[col].sum())
                    elif fn_l == 'count':
                        out[col] = int(df_work[col].count())
                    else:
                        out[col] = None
                csv_payload = {'type': 'aggregate', 'data': out}
                trace.append(f'CSV tool: глобальная агрегация -> {out}')
        except Exception as e:
            logger.error(f"Ошибка агрегации: {e}")
            csv_payload = {'error': f'aggregation_error: {e}'}
            trace.append(f'CSV tool: ошибка агрегации: {e}')
    else:
        csv_payload = {'error': f'unknown_action: {action}'}
        trace.append(f'CSV tool: неизвестное действие {action}')

    if csv_payload is None:
        csv_payload = {'type': 'rows', 'data': []}
        trace.append('CSV tool: пустой payload (fallback)')

    return {
        'total_results': [{'csv': csv_payload}],
        'completed_tools': ['csv']
    }


def sql_safe_check(sql: str) -> bool:
    """
    Проверка SQL-запроса на запрещённые операции и структуру.

    Args:
        sql: Текст SQL запроса.

    Returns:
        True если запрос безопасен (начинается с SELECT и не содержит
        запрещённых шаблонов), иначе False.
    """
    sql_upper = sql.strip().upper()
    if not sql_upper.startswith('SELECT'):
        return False
    for pattern in FORBIDDEN_SQL_PATTERNS:
        if re.search(pattern, sql_upper, flags=re.IGNORECASE):
            return False
    if sql.count(';') > 1 or (';' in sql and not sql.strip().endswith(';')):
        return False
    return True


def sql_tool_node(state: AgentState) -> dict:
    """
    Инструмент для выполнения безопасных SELECT-запросов к базе Chinook.

    Args:
        state: Состояние агента с ключами:
            - question: строка с вопросом,
            - trace: список трассировки.

    Returns:
        Словарь с результатом под ключом 'sql' внутри 'total_results' и
        списком 'completed_tools' равным ['sql'].
    """
    question = state.get("question", "")
    trace = state.get('trace', [])
    trace.append(f"SQL tool: обработка вопроса: '{question}'")

    sql_payload = None

    if not os.path.exists(CHINOOK_DB):
        error_msg = f"{CHINOOK_DB} не найден"
        logger.error(error_msg)
        sql_payload = {"error": error_msg}
        trace.append(error_msg)
        return {
            'total_results': [{'sql': sql_payload}],
            'completed_tools': ['sql']
        }

    messages = [
        SystemMessage(content=(
            "Вы работаете с базой данных Chinook (музыкальный магазин). "
            "Основные таблицы: Track, Album, Artist, Invoice, InvoiceLine, "
            "Customer, Employee, Genre.\n\n"
            "Верните ТОЛЬКО один корректный SELECT SQL запрос без "
            "пояснений.\n\n"
            "Атрибуты таблиц:\n"
            "Track: TrackId, Name, AlbumId, MediaTypeId, GenreId, Composer, "
            "Milliseconds, Bytes, UnitPrice\n"
            "Album: AlbumId, Title, ArtistId\n"
            "Artist: ArtistId, Name\n"
            "Invoice: InvoiceId, CustomerId, InvoiceDate, BillingAddress, "
            "BillingCity, BillingState, BillingCountry, BillingPostalCode, "
            "Total\n"
            "InvoiceLine: InvoiceLineId, InvoiceId, TrackId, UnitPrice, "
            "Quantity\n"
            "Customer: CustomerId, FirstName, LastName, Company, Address, "
            "City, State, Country, PostalCode, Phone, Fax, Email, "
            "SupportRepId\n"
            "Employee: EmployeeId, LastName, FirstName, Title, ReportsTo, "
            "BirthDate, HireDate, Address, City, State, Country, PostalCode, "
            "Phone, Fax, Email\n"
            "Genre: GenreId, Name\n\n"
            "Примеры запросов:\n"
            "- Топ 10 треков: SELECT t.Name, COUNT(*) as sales FROM Track t "
            "JOIN InvoiceLine il ON t.TrackId = il.TrackId GROUP BY t.TrackId"
            " ORDER BY sales DESC LIMIT 10\n"
            "- Клиенты из Бразилии: SELECT * FROM Customer WHERE Country = "
            "'Brazil'\n"
            "- Продажи по сотрудникам: SELECT e.FirstName, e.LastName, "
            "SUM(i.Total) as TotalSales FROM Employee e JOIN Customer c "
            "ON e.EmployeeId = c.SupportRepId JOIN Invoice i ON c.CustomerId "
            "= i.CustomerId GROUP BY e.EmployeeId ORDER BY TotalSales DESC\n\n"
            "ВАЖНО: НЕ используйте символы ```sql или другое форматирование, "
            "только чистый SQL."
        )),
        HumanMessage(content=f"Вопрос: {question}")
    ]

    try:
        content = call_llm_strict(LLM, messages)
    except Exception as e:
        logger.warning(f'SQL tool: LLM вызов не удался {e}')
        sql_payload = {'error': f'llm_error: {e}'}
        trace.append(str(e))
        return {
            'total_results': [{'sql': sql_payload}],
            'completed_tools': ['sql']
        }

    sql_candidate = content.strip()
    sql_candidate = re.sub(r'```(?:sql)?\s*', '', sql_candidate,
                           flags=re.IGNORECASE)
    sql_candidate = sql_candidate.replace('```', '')
    sql_candidate = sql_candidate.rstrip(";").strip()

    trace.append(f"SQL tool: сгенерирован SQL: {sql_candidate[:100]}...")
    logger.info(f"Generated SQL: {sql_candidate}")

    if not sql_safe_check(sql_candidate):
        error_msg = "SQL отклонён как небезопасный"
        logger.warning(f"{error_msg}: {sql_candidate}")
        sql_payload = {
            "error": "unsafe_sql_attempt",
            "sql_candidate": sql_candidate
        }
        trace.append(error_msg)
        return {
            'total_results': [{'sql': sql_payload}],
            'completed_tools': ['sql']
        }

    try:
        conn = sqlite3.connect(f"file:{CHINOOK_DB}?mode=ro",
                               uri=True, timeout=5.0)
        cur = conn.cursor()
        cur.execute(sql_candidate)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(1000)
        data = [dict(zip(cols, r)) for r in rows]

        sql_payload = {
            "type": "rows",
            "data": data,
            "sql": sql_candidate
        }
        trace.append(
            f"SQL tool: выполнено успешно, получено {len(data)} строк")
        logger.info(f"SQL executed successfully: {len(data)} rows")

    except sqlite3.Error as e:
        error_msg = f"Ошибка выполнения SQL: {e}"
        logger.error(error_msg)
        sql_payload = {
            "error": f"sql_exec_error: {e}",
            "sql": sql_candidate
        }
        trace.append(error_msg)
    except Exception as e:
        error_msg = f"Неожиданная ошибка: {e}"
        logger.error(error_msg)
        sql_payload = {
            "error": f"unexpected_error: {e}",
            "sql": sql_candidate
        }
        trace.append(error_msg)
    finally:
        if 'conn' in locals():
            conn.close()

    if sql_payload is None:
        sql_payload = {'type': 'rows', 'data': [], 'sql': ''}
        trace.append('SQL tool: пустой payload (fallback)')

    return {
        'total_results': [{'sql': sql_payload}],
        'completed_tools': ['sql']
    }


def decide_node(state: AgentState) -> dict:
    """
    Узел принятия решения: определяет, какие инструменты (CSV/SQL) нужны.

    Если план уже присутствует в состоянии, он возвращается без изменений.

    Args:
        state: Состояние агента с ключом 'question' и 'trace'.

    Returns:
        Словарь с 'total_plan' (dict) и 'completed_tools' (список).
    """
    question = state.get('question', '').strip()
    trace = state.get('trace', [])
    trace.append(f'Decider: анализ вопроса: "{question}"')

    if 'total_plan' in state:
        plan = state['total_plan']
        trace.append(
            'Decider: план уже присутствует, повторная оценка не выполняется')
        logger.info(f"Decision (existing): {plan}")
        return {
            'total_plan': plan,
            'completed_tools': []
        }

    messages = [
        SystemMessage(content=(
            "Вы модуль принятия решений. Проанализируйте вопрос и определите, "
            "какие инструменты нужны:\n\n"
            "- use_csv: true, если вопрос о пассажирах Титаника (выживаемость,"
            " возраст, пол, класс, билеты)\n"
            "- use_sql: true, если вопрос о музыкальном магазине Chinook "
            "(треки, альбомы, артисты, продажи, клиенты, сотрудники)\n"
            "- оба true, если вопрос просит сравнить или объединить данные "
            "из обоих источников\n"
            "- оба false, если это общий вопрос (столица, определение, "
            "совет)\n\n"
            "Верните ТОЛЬКО JSON: {\"use_csv\": true/false, \"use_sql\":"
            " true/false, \"reason\": \"краткое объяснение\"}\n\n"
            "ВАЖНО: Отвечайте ТОЛЬКО валидным JSON без дополнительного "
            "текста.\n"
            "Пример: {\"use_csv\": true, \"use_sql\": false, \"reason\": "
            "\"Вопрос о данных Титаника\"}"
        )),
        HumanMessage(content=f"Вопрос: {question}")
    ]

    try:
        content = call_llm_strict(LLM, messages)
    except Exception as e:
        logger.warning(
            f"Decider: LLM вызов не удался ({e}), применяю эвристику"
        )
        content = ""

    plan = {
        "use_csv": False,
        "use_sql": False,
        "reason": ""
    }

    try:
        if content:
            json_match = re.search(r'\{[^}]*"use_csv"[^}]*\}', content,
                                   re.DOTALL)
            if json_match:
                plan_candidate = json.loads(json_match.group(0))
            else:
                plan_candidate = json.loads(content.strip())

            if isinstance(plan_candidate, dict):
                plan.update(plan_candidate)

    except Exception as e:
        logger.warning(f"Decider: ошибка парсинга JSON ({e}), "
                       f"применяю эвристику")

        ql = question.lower()
        if any(word in ql for word in ['титаник', 'titanic', 'пассажир',
                                       'passenger', 'выжи', 'survived']):
            plan['use_csv'] = True
            plan['reason'] = "Вопрос о Титанике (эвристика)"
        if any(word in ql for word in ['chinook', 'трек', 'track', 'альбом',
                                       'album', 'продаж', 'sales', 'клиент',
                                       'customer', 'сотрудник', 'employee']):
            plan['use_sql'] = True
            plan['reason'] = "Вопрос о Chinook (эвристика)"
        if any(word in ql for word in ['обоих', 'both', 'оба набора',
                                       'two datasets']):
            plan['use_csv'] = True
            plan['use_sql'] = True
            plan['reason'] = "Вопрос об обоих наборах данных (эвристика)"

    logger.info(f"Decision: {plan}")
    return {
        'total_plan': plan,
        'completed_tools': []
    }


def final_node(state: AgentState) -> AgentState:
    """
    Финальный узел: собирает результаты инструментов и формирует
    итоговый ответ.

    Если инструменты не дали валидных результатов, пытается ответить напрямую
    через LLM.

    Args:
        state: Состояние агента, содержащее 'total_results', 'trace'
        и 'question'.

    Returns:
        Обновлённое состояние агента с заполненным 'final_answer' и
        расширенной трассировкой.
    """
    trace = state.get("trace", [])
    trace.append("Final: формирование итогового ответа")

    parts = []
    tr_list = state.get('total_results', [])

    merged = {}
    for item in tr_list:
        if isinstance(item, dict):
            merged.update(item)

    tr = merged

    has_valid_results = False

    if 'csv' in tr:
        csv_res = tr['csv']
        if 'error' in csv_res:
            parts.append(f'CSV ошибка: {csv_res["error"]}')
        else:
            has_valid_results = True
            t = csv_res.get('type')
            if t == 'count':
                parts.append(f'CSV: количество = {csv_res["count"]}')
            elif t == 'rows':
                rows = csv_res.get('data', [])
                parts.append(
                    f'CSV: найдено {len(rows)} записей:\n{
                    json.dumps(rows[:5],
                               ensure_ascii=False,
                               indent=2)
                    }')
            elif t == 'table':
                data = csv_res.get('data', [])
                parts.append(
                    f'CSV: таблица агрегации ({len(data)} строк):\n{
                    json.dumps(data, ensure_ascii=False, indent=2)
                    }')
            elif t == 'aggregate':
                data = csv_res.get('data', {})
                parts.append(
                    f'CSV: агрегированные данные:\n{
                    json.dumps(data, ensure_ascii=False, indent=2)
                    }')
            else:
                parts.append(f'CSV: {csv_res}')

    if "sql" in tr:
        sql_res = tr["sql"]
        if "error" in sql_res:
            parts.append(f'SQL ошибка: {sql_res["error"]}')
        else:
            has_valid_results = True
            rows = sql_res.get("data", [])
            sql_query = sql_res.get("sql", "")
            parts.append(f'SQL запрос: {sql_query}')
            parts.append(
                f'SQL: найдено {len(rows)} записей:\n{
                json.dumps(rows[:5], ensure_ascii=False, indent=2)
                }')

    if not has_valid_results:
        question = state.get('question', '')
        messages = [
            SystemMessage(
                content='Ответьте кратко и точно на вопрос. '
                        'Используйте ваши знания.'),
            HumanMessage(content=question)
        ]
        try:
            content = call_llm_strict(LLM, messages)
        except Exception as e:
            logger.warning(f'Final: LLM вызов не удался ({e})')
            content = ("Извините, я не могу предоставить ответ на "
                       "данный вопрос.")
        state['final_answer'] = content.strip()
        trace.append(
            'Final: прямой ответ LLM (инструменты не дали результатов)')
        logger.info("Direct LLM response (no valid tool results)")
        return state

    short_answer = '\n\n'.join(parts)

    assemble_messages = [
        SystemMessage(content=(
            "Вы помощник, который формирует понятный ответ на основе "
            "данных из инструментов.\n\n"
            "Ваша задача:\n"
            "1. Проанализировать полученные данные из CSV и/или SQL "
            "инструментов\n"
            "2. Сформулировать чёткий, развёрнутый ответ на вопрос"
            " пользователя\n"
            "3. Использовать конкретные цифры и факты из данных\n"
            "4. Добавить краткую трассировку выполнения\n\n"
            "Формат ответа:\n"
            "Ответ\n"
            "[ваш развёрнутый ответ с анализом данных]\n\n"
            "Трассировка выполнения\n"
            "[список ключевых шагов]\n\n"
            "ВАЖНО: НЕ говорите 'нет доступа к данным' - данные УЖЕ "
            "ПОЛУЧЕНЫ и представлены ниже!"
        )),
        HumanMessage(content=json.dumps({
            'question': state.get('question', ''),
            'data_summary': short_answer,
            'last_steps': trace[-8:]
        }, ensure_ascii=False, indent=2))
    ]

    try:
        final_text = call_llm_strict(LLM, assemble_messages)
    except Exception as e:
        logger.warning(
            f"Final: LLM вызов не удался ({e}), возвращаю агрегированный"
            f" short_answer")
        final_text = (f"Ответ\n{short_answer}\n\nТрассировка выполнения\n" +
                      "\n".join(
                          trace[-20:]))
    state['final_answer'] = final_text.strip()
    trace.append(
        'Final: итоговый ответ сформирован на основе данных инструментов')
    logger.info("Final answer assembled from tool results")

    return state


def build_graph() -> Any:
    """
    Построение и компиляция графа StateGraph для последовательного выполнения.

    Возвращается скомпилированный граф (объект с методом invoke).
    """
    graph = StateGraph(AgentState)

    graph.add_node("decider", decide_node)
    graph.add_node("csv_tool", csv_tool_node)
    graph.add_node("sql_tool", sql_tool_node)
    graph.add_node("final", final_node)

    graph.add_edge(START, "decider")

    def routing_fn(state: AgentState) -> list[str]:
        """Определяет путь выполнения на основе решения decider"""
        plan = state.get('total_plan', {})
        completed = set(state.get('completed_tools', []))

        use_csv = bool(plan.get("use_csv"))
        use_sql = bool(plan.get("use_sql"))

        to_run = []
        if use_csv and ('csv' not in completed):
            to_run.append("csv_tool")
        if use_sql and ('sql' not in completed):
            to_run.append("sql_tool")

        if to_run:
            logger.info(f'Coordinator routing to: {to_run}')
            return to_run

        logger.info('Coordinator -> final')
        return ['final']

    graph.add_conditional_edges("decider", routing_fn)

    graph.add_edge("csv_tool", "final")
    graph.add_edge("sql_tool", "final")

    graph.add_edge("final", END)

    return graph.compile()


def demo_loop():
    """
    Демонстрационный цикл: прогон примеров через скомпилированный граф.

    Возвращает:
        None — выводится результат в stdout.
    """
    logger.info("Инициализация графа агента...")
    compiled = build_graph()

    logger.info(f"Используется модель: {HF_MODEL_NAME}")

    sample_questions = [
        "Какая столица Франции?",
        "Сколько пассажиров «Титаника» были младше 10 лет?",
        "Какой музыкальный жанр самый популярный в магазине Chinook?",
        "Сравните выживаемость мужчин и женщин на Титанике.",
        "Кто из сотрудников имеет самый высокий общий объем продаж в Chinook?",
        "Расскажите мне что-нибудь интересное об обоих наборах данных."
    ]

    for i, q in enumerate(sample_questions, 1):
        print(f"\nВОПРОС {i}/{len(sample_questions)}: {q}")

        initial_state = {
            "question": q,
            "trace": [],
            "total_results": [],
            "completed_tools": []
        }

        try:
            result_state = compiled.invoke(initial_state)

            print("\nФИНАЛЬНЫЙ ОТВЕТ:")
            print(result_state.get("final_answer", "Ответ не получен"))

            print("\nТРАССИРОВКА ВЫПОЛНЕНИЯ:")
            for j, t in enumerate(result_state.get("trace", []), 1):
                print(f"{j}. {t}")

        except Exception as e:
            logger.error(f"Ошибка при обработке вопроса '{q}': "
                         f"{e}", exc_info=True)
            print(f"\nОШИБКА: {e}")


if __name__ == '__main__':
    demo_loop()
