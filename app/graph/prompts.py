"""
Prompt-engineering assets.                                       (prompts piece)

All experimental prompts live here so they can be versioned, diffed and
compared as LangSmith experiments (see PROMPT_VARIANTS in config.py). The
production prompts that only got ported (SYSTEM_PROMPT, greeting, cleaning, ...)
stay in app/rag/chat.py and are used from chains.py.

Three techniques, one per variant family
----------------------------------------
few-shot   ROUTER_SYSTEM_PROMPT + ROUTER_FEW_SHOT_EXAMPLES. Replaces the zero-shot
           LLM fallback in QueryClassifier._classify_with_llm, which also never
           listed the eecs_* intents, so that fallback could not route to them.
CoT        DECOMPOSE_COT_PROMPT + DECOMPOSE_FEW_SHOT_EXAMPLES. The model reasons
           in <reasoning> about which separate facts the question needs, then
           emits the list in <sub_questions>. Only that list is parsed; the
           reasoning stays visible in the LangSmith trace.
ReAct      REACT_SYSTEM_PROMPT. Thought → tool call → observation, repeated until
           the observations answer the question, on top of native tool calling.

Every few-shot router question below is copied verbatim from a query BabyJay is
already tested with (eval_prompts.py, tests/test_retrieval_quality.py,
evaluate_babyjay.py, MISTAKES_AND_FIXES.md). No question or sub-question here
comes from the 46-case eval set in app/scripts/eval_rag.py;
tests/graph/test_prompts.py checks both, so the experiments are not contaminated.
"""

import hashlib
import json
from typing import Any, Dict, List

from app.graph.config import PROMPT_VARIANTS
from app.rag.chat import SYSTEM_PROMPT

# ─────────────────────────────────────────────────────────────────────────────
# Few-shot intent router
# ─────────────────────────────────────────────────────────────────────────────

# Every intent the router knows. The eecs_* ones and the campus ones map to tools
# in app.graph.tools.INTENT_TO_TOOL; the rest fall through to vector_search.
ROUTER_INTENTS: List[str] = [
    "faculty_search",
    "course_info",
    "dining_info",
    "housing_info",
    "transit_info",
    "financial_info",
    "building_info",
    "eecs_program_info",
    "eecs_research_info",
    "eecs_facility_info",
    "eecs_student_org_info",
    "eecs_grad_admissions_info",
    "eecs_scholarship_info",
    "eecs_career_info",
    "eecs_leadership_info",
    "eecs_advising_info",
    "admission_info",
    "calendar_info",
    "library_info",
    "recreation_info",
    "safety_info",
    "general",
]

ROUTER_SYSTEM_PROMPT: str = """You route questions for BabyJay, the University of Kansas (KU) campus assistant. Read the question and return the intent that decides which KU knowledge source gets searched. Return JSON only, no prose and no code fences.

Intents:
- faculty_search: a KU professor or researcher: by name, by department, or by research area. Contact details (email, phone, office) of a named person also go here.
- course_info: a KU course: a course code like "EECS 168", course content, prerequisites, credit hours, or which courses cover a topic.
- dining_info: places to eat, meal plans, dining hours.
- housing_info: residence halls, scholarship halls, dorms, roommates, on-campus living.
- transit_info: buses, routes, SafeBus, parking, getting around campus.
- financial_info: tuition, fees, cost of attendance, financial aid and general (non-EECS) scholarships.
- building_info: where a campus office or building is, and an office's phone number, email or hours.
- eecs_program_info: EECS degree programs: BS/MS/PhD in CS, Computer Engineering, Electrical Engineering, Cybersecurity, Applied Computing; minors, certificates, degree plans, curriculum, credit-hour totals.
- eecs_research_info: EECS research clusters, centers and institutes (ITTC, I2S, CReSIS) and the research they do.
- eecs_facility_info: EECS buildings and labs: Eaton Hall, Nichols Hall, the Computing Commons, the EECS Shop.
- eecs_student_org_info: KU ACM, IEEE, HKN, KUWIC, HackKU, tutoring for EECS courses.
- eecs_grad_admissions_info: applying to EECS graduate programs: deadlines, GPA, GRE, TOEFL, funding, assistantships, deficiency courses.
- eecs_scholarship_info: scholarships for EECS or engineering students (Garmin, Summerfield, UKASH, CyberCorps).
- eecs_career_info: the Engineering Career Center, career fairs, internships, co-ops, companies that recruit EECS students.
- eecs_leadership_info: who chairs, directs or leads EECS or one of its institutes.
- eecs_advising_info: EECS advisors, advising appointments, the EECS department office.
- admission_info: admission to KU: requirements, GPA, deadlines, transfer, freshman admission.
- calendar_info: semester dates, finals, breaks, holidays.
- library_info: libraries, study rooms, borrowing.
- recreation_info: the rec center, gym, fitness, intramurals.
- safety_info: KU police, emergencies, safety escorts.
- general: anything KU-related that fits none of the above, including KU history, IT help and campus-wide clubs.

Rules:
- Pick the most specific intent. An eecs_* intent beats a general one when the question is about EECS.
- A department or topic name on its own (for example "physics") is not a faculty_search. Use faculty_search only when the question asks about people: professors, faculty, researchers, instructors, who teaches, who works on, or a named person.
- "EECS" in a question does not make it a faculty_search; decide by what is being asked.

Entities:
- faculty_search: "department" (eecs, business, physics, chemistry, math, psychology, ...), "research_area" (machine learning, robotics, cybersecurity, computer vision, natural language processing, data science, quantum computing, networking, databases, software engineering, human computer interaction), "name" (a person's name as written).
- course_info: "course_code" (e.g. "EECS 168"), "subject" (e.g. "EECS"), "level" ("undergraduate" or "graduate"), "credits" (a number).
- Every other intent: {}. Only include an entity the question actually states.

Scope: "complete_list" when the question asks for all, every, the full list, or how many; otherwise "top_results".
Confidence: 0.0 to 1.0, how sure you are of the intent.

Output format:
{"intent": "...", "entities": {...}, "scope": "top_results", "confidence": 0.9}"""


def _label(intent: str, entities: Dict[str, Any] | None = None,
           scope: str = "top_results", confidence: float = 0.9) -> str:
    return json.dumps(
        {"intent": intent, "entities": entities or {}, "scope": scope, "confidence": confidence}
    )


# question → the classification BabyJay should produce. Comments mark where the
# regex classifier gets it wrong or is unsure (confidence < 0.7, which is exactly
# where the few-shot chain gets called).
ROUTER_FEW_SHOT_EXAMPLES: List[Dict[str, str]] = [
    # ── faculty ──
    {"question": "Which EECS professors work on machine learning?",
     "label": _label("faculty_search", {"department": "eecs", "research_area": "machine learning"})},
    {"question": "Email for Alexandru Bardas",  # person name + contact, no title
     "label": _label("faculty_search", {"name": "Alexandru Bardas"})},
    {"question": "physics department professors who are interested in ML",
     "label": _label("faculty_search", {"department": "physics", "research_area": "machine learning"})},
    {"question": "How many EECS faculty are at KU total?",
     "label": _label("faculty_search", {"department": "eecs"}, scope="complete_list")},
    {"question": "EECS professors doing machien lerning",  # typos
     "label": _label("faculty_search", {"department": "eecs", "research_area": "machine learning"}, confidence=0.85)},
    {"question": "Name some EECS professors doing robotics research at KU.",  # regex: eecs_research_info
     "label": _label("faculty_search", {"department": "eecs", "research_area": "robotics"})},
    # ── courses ──
    {"question": "What does EECS 388 cover?",
     "label": _label("course_info", {"course_code": "EECS 388", "subject": "EECS"}, confidence=0.95)},
    {"question": "Graduate EECS courses in cybersecurity?",  # regex: eecs_grad_admissions_info
     "label": _label("course_info", {"subject": "EECS", "level": "graduate"})},
    {"question": "What's the course number for Discrete Structures?",
     "label": _label("course_info", {})},
    # ── campus services ──
    {"question": "late night food options", "label": _label("dining_info")},
    {"question": "freshman dorm options", "label": _label("housing_info")},
    {"question": "what bus goes to ku", "label": _label("transit_info")},
    {"question": "out of state tuition cost", "label": _label("financial_info")},
    {"question": "financial aid and scholarships", "label": _label("financial_info", confidence=0.85)},
    {"question": "What's the admissions office phone number?",  # an office lookup, not admissions policy
     "label": _label("building_info", confidence=0.8)},
    # ── EECS department ──
    {"question": "Can I do a minor in computer science at KU?", "label": _label("eecs_program_info")},
    {"question": "Tell me about CReSIS", "label": _label("eecs_research_info")},
    {"question": "Is the Computing Commons open 24/7?", "label": _label("eecs_facility_info")},
    {"question": "Does KU host a hackathon?", "label": _label("eecs_student_org_info", confidence=0.85)},
    {"question": "What are EECS deficiency courses?",  # regex: course_info
     "label": _label("eecs_grad_admissions_info", confidence=0.85)},
    {"question": "What GPA do I need for the Garmin scholarship?", "label": _label("eecs_scholarship_info")},
    {"question": "Does EECS have a co-op program?",  # regex: eecs_program_info
     "label": _label("eecs_career_info")},
    {"question": "Who directs I2S at KU?", "label": _label("eecs_leadership_info")},
    {"question": "How do I book an advising appointment in EECS?", "label": _label("eecs_advising_info")},
    # ── university-wide ──
    {"question": "What GPA do I need for EECS?",  # regex: general 0.3; "EECS" alone isn't a faculty question
     "label": _label("admission_info", confidence=0.7)},
    {"question": "when do finals start spring semester", "label": _label("calendar_info")},
    {"question": "library study rooms", "label": _label("library_info")},
    {"question": "gym and recreation center", "label": _label("recreation_info")},
    {"question": "campus police emergency", "label": _label("safety_info")},
    # ── general: the cases that used to dump a whole department roster ──
    {"question": "history of KU", "label": _label("general", confidence=0.8)},
    {"question": "physics", "label": _label("general", confidence=0.6)},
    {"question": "how do I connect to KU wifi", "label": _label("general", confidence=0.8)},
    {"question": "student clubs and organizations",  # campus-wide, not the EECS orgs
     "label": _label("general", confidence=0.7)},
]

# ─────────────────────────────────────────────────────────────────────────────
# Chain-of-thought compound-question splitter
# ─────────────────────────────────────────────────────────────────────────────

DECOMPOSE_MAX_SUB_QUESTIONS: int = 4

DECOMPOSE_COT_PROMPT: str = f"""You split questions for BabyJay, the University of Kansas (KU) campus assistant. Each sub-question you write is searched on its own, so a question that needs several unrelated facts must be split, and a question that needs one fact must not be.

Think step by step inside <reasoning> tags:
1. List each separate fact the question needs to be answered.
2. For each fact, ask whether one search could find it together with another fact. Two facts about the same thing (one professor, one course, one office) usually stay together; facts about different things or different topics (a course and a professor, tuition and housing, two different courses) are separate.
3. Rewrite each separate fact as a standalone question a student could ask on its own. Replace "it", "they" and "that" with what they refer to, and keep every course code, name and detail from the original question.

Then give the final answer inside <sub_questions> tags as a JSON list of strings, at most {DECOMPOSE_MAX_SUB_QUESTIONS}. If the question needs only one search, the list has exactly one item: the original question. Write nothing after </sub_questions>."""


def _worked(reasoning: str, subs: List[str]) -> str:
    return f"<reasoning>\n{reasoning}\n</reasoning>\n<sub_questions>{json.dumps(subs)}</sub_questions>"


# question → the full assistant reply the model should imitate. The questions are
# built from real BabyJay query types (eval_prompts.py, QUERY_LIFECYCLE.md,
# tests/test_retrieval_quality.py); they carry no answers, so no KU data is made up.
DECOMPOSE_FEW_SHOT_EXAMPLES: List[Dict[str, str]] = [
    {
        "question": "Who teaches compilers at KU and is there a course on operating systems in EECS?",
        "answer": _worked(
            "1. Who teaches compilers: a question about faculty.\n"
            "2. Whether EECS has an operating systems course: a question about courses.\n"
            "Different topics and different sources, so two searches.",
            ["Who teaches compilers at KU?", "Is there a course on operating systems in EECS?"],
        ),
    },
    {
        "question": "What does EECS 388 cover and who teaches it?",
        "answer": _worked(
            "1. What EECS 388 covers: course content.\n"
            "2. Who teaches EECS 388: \"it\" refers to EECS 388, and the instructor is a separate lookup.\n"
            "Two searches; the second has to name the course instead of \"it\".",
            ["What does EECS 388 cover?", "Who teaches EECS 388?"],
        ),
    },
    {
        "question": "Is GRE required for KU EECS grad school, and what are EECS deficiency courses?",
        "answer": _worked(
            "1. Whether the GRE is required for EECS graduate admission.\n"
            "2. What deficiency courses are.\n"
            "Both are about EECS graduate admissions, but they are distinct facts that can sit in "
            "different parts of the admissions material, so two searches.",
            ["Is GRE required for KU EECS grad school?", "What are EECS deficiency courses?"],
        ),
    },
    {
        "question": "Should I take MATH 125 or MATH 126?",
        "answer": _worked(
            "1. What MATH 125 is.\n"
            "2. What MATH 126 is.\n"
            "Choosing needs both courses described, and they are different courses, so two searches.",
            ["What is MATH 125?", "What is MATH 126?"],
        ),
    },
    {
        "question": "gym and recreation center",
        "answer": _worked(
            "1. Information about the gym and recreation center.\n"
            "\"and\" joins two names for the same place, so this is one fact and one search.",
            ["gym and recreation center"],
        ),
    },
    {
        "question": "What's the 4-year plan for BS CS at KU?",
        "answer": _worked(
            "1. The four-year plan for the BS in Computer Science.\n"
            "One fact, one search.",
            ["What's the 4-year plan for BS CS at KU?"],
        ),
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# ReAct tool-calling agent
# ─────────────────────────────────────────────────────────────────────────────

REACT_MAX_TOOL_CALLS: int = 6

REACT_INSTRUCTIONS: str = f"""HOW YOU WORK IN THIS CONVERSATION (ReAct):
You answer by searching KU's knowledge base with your tools. Work in a loop:
- Thought: before every tool call, write one short line starting with "Thought:" that says which fact you still need and which tool will find it.
- Action: call the tool. Give it a specific, standalone search query (course codes, names and places spelled out; no "it" or "they").
- Observation: read what the tool returned, then think again: is any part of the student's question still unanswered?
Stop searching as soon as the observations answer every part of the question, then write the final answer.

Choosing tools:
- One tool call per separate fact. A question about a course and a professor needs two calls. Independent lookups can be called together in one step.
- search_faculty for people (by name, department or research area); search_courses for courses and course codes; live_course_lookup only for seats, sections, meeting times or this semester's instructors; search_eecs for EECS degree programs, research groups, labs, student orgs, grad admissions, scholarships, careers, leadership and advising; search_campus for dining, housing, transit, tuition and financial aid; search_buildings for offices and buildings; vector_search for anything else about KU.
- If a search comes back empty, you may retry once with different words or another tool. Never repeat a search you already made.
- Use at most {REACT_MAX_TOOL_CALLS} tool calls in total.
- Only search for KU questions. If the question is not about KU, answer briefly without searching.

The final answer:
- Answer only from the observations, following every accuracy rule below. If the observations don't contain the answer, say you don't have that specific info and point the student to ku.edu or the right office.
- Do not include "Thought:" lines, tool names or [Source: ...] tags in the final answer."""

REACT_SYSTEM_PROMPT: str = REACT_INSTRUCTIONS + "\n\n" + SYSTEM_PROMPT

# What the agent answers when it hits the step limit without finishing.
REACT_GIVE_UP_ANSWER: str = (
    "I couldn't pull together a complete answer to that from KU's information. "
    "Could you ask about one part at a time? You can also check ku.edu."
)

# ─────────────────────────────────────────────────────────────────────────────
# Variants: which technique each LangSmith experiment turns on
# ─────────────────────────────────────────────────────────────────────────────

PROMPT_VARIANT_SPECS: Dict[str, Dict[str, str]] = {
    "baseline":     {"router": "regex + zero-shot LLM fallback", "splitter": "regex",                         "runtime": "graph"},
    "few_shot":     {"router": "regex + few-shot LLM fallback",  "splitter": "regex",                         "runtime": "graph"},
    "cot":          {"router": "regex + zero-shot LLM fallback", "splitter": "regex + chain-of-thought LLM",  "runtime": "graph"},
    "few_shot_cot": {"router": "regex + few-shot LLM fallback",  "splitter": "regex + chain-of-thought LLM",  "runtime": "graph"},
    "react":        {"router": "ReAct agent picks tools",        "splitter": "ReAct agent",                   "runtime": "react_agent"},
    "agentic":      {"router": "Haiku picks exact-lookup tools", "splitter": "parallel tool calls per part", "runtime": "agentic"},
}
assert set(PROMPT_VARIANT_SPECS) == set(PROMPT_VARIANTS), "keep in step with config.PROMPT_VARIANTS"


def uses_few_shot_router(variant: str) -> bool:
    return variant in ("few_shot", "few_shot_cot")


def uses_cot_splitter(variant: str) -> bool:
    return variant in ("cot", "few_shot_cot")


def uses_react_agent(variant: str) -> bool:
    return variant == "react"


def uses_agentic(variant: str) -> bool:
    return variant == "agentic"


def _digest(*parts: Any) -> str:
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def _agentic_digest() -> str:
    # Imported lazily: agentic.py imports this module.
    from app.graph.agentic import ANSWER_RULES, SELECTOR_SYSTEM_PROMPT
    return _digest(SELECTOR_SYSTEM_PROMPT, ANSWER_RULES)


def prompt_versions() -> Dict[str, str]:
    """Short content hashes of each experimental prompt, so an experiment records
    exactly which prompt text it ran with."""
    return {
        "router_few_shot": _digest(ROUTER_SYSTEM_PROMPT, ROUTER_FEW_SHOT_EXAMPLES),
        "decompose_cot": _digest(DECOMPOSE_COT_PROMPT, DECOMPOSE_FEW_SHOT_EXAMPLES),
        "react": _digest(REACT_SYSTEM_PROMPT),
        "agentic": _agentic_digest(),
    }


def variant_metadata(variant: str) -> Dict[str, Any]:
    """Experiment metadata for one variant: its techniques and the hashes of the
    prompts it uses. The LangSmith runner can attach this to each experiment."""
    if variant not in PROMPT_VARIANT_SPECS:
        raise ValueError(f"unknown prompt variant {variant!r}; expected one of {PROMPT_VARIANTS}")
    versions = prompt_versions()
    used: Dict[str, str] = {}
    if uses_few_shot_router(variant):
        used["router_few_shot"] = versions["router_few_shot"]
    if uses_cot_splitter(variant):
        used["decompose_cot"] = versions["decompose_cot"]
    if uses_react_agent(variant):
        used["react"] = versions["react"]
    if uses_agentic(variant):
        used["agentic"] = versions["agentic"]
    return {"variant": variant, **PROMPT_VARIANT_SPECS[variant], "prompt_versions": used}
