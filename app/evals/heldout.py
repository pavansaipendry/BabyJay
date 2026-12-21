"""
Held-out QA set: 30 questions that nothing in BabyJay has been tuned on.

Written 2026-12-21, after the retrieval, routing, agentic and judge changes
it is meant to check, from the data files directly (data/structured/babyjay.db
and the JSON under data/). Each ground truth was read off the source named in
its notes. None of the entities asked about appears in the 46-question set in
app/scripts/eval_rag.py, and no code or prompt was changed while looking at
these questions or their scores. Keep it that way: if you tune against this
set, it stops being held out, so write a new one.

26 questions have an answer in the data. 4 (ids U*) do not: the right answer
says the information isn't available, and may point to who would know. They
have no entity_check, so only the LLM judges score them. (H26 was first
labelled unanswerable by mistake; see its notes.)

LangSmith dataset: config.HELDOUT_DATASET_NAME.
"""

from typing import Any, Dict, List

HELDOUT_QA_PAIRS: List[Dict[str, Any]] = [
    # ── courses (data/structured courses <- data/courses/all_courses.json) ──
    {
        "id": "H01", "difficulty": "easy", "domain": "course",
        "question": "How many credit hours is CHEM 130, and what is the course called?",
        "ground_truth": "CHEM 130 is General Chemistry I, 5 credit hours. Prerequisite: must be eligible for MATH 115.",
        "entity_check": r"\b5\b",
        "notes": "courses: CHEM 130.",
    },
    {
        "id": "H02", "difficulty": "easy", "domain": "course",
        "question": "What do I need to take before EECS 645?",
        "ground_truth": "EECS 645 (Computer Systems Architecture, 3 credits) requires EECS 388.",
        "entity_check": r"EECS\s*388",
        "notes": "courses: EECS 645 prerequisites.",
    },
    {
        "id": "H03", "difficulty": "medium", "domain": "course",
        "question": "What are the prerequisites for AE 345 Fluid Mechanics?",
        "ground_truth": "A grade of C- or higher in MATH 126 or MATH 146. AE 345 is 3 credit hours.",
        "entity_check": r"MATH\s*126|MATH\s*146",
        "notes": "courses: AE 345.",
    },
    {
        "id": "H04", "difficulty": "easy", "domain": "course",
        "question": "What is EECS 465 about, and what is its prerequisite?",
        "ground_truth": "EECS 465 is Cyber Defense, 3 credit hours, with prerequisite EECS 268.",
        "entity_check": r"Cyber Defense",
        "notes": "courses: EECS 465.",
    },
    # ── faculty (data/all_faculty_combined.json) ──
    {
        "id": "H05", "difficulty": "easy", "domain": "faculty",
        "question": "What is Rachel Jarvis's email, and what does she research?",
        "ground_truth": "jarvis@ku.edu. Research: radar systems design, applied electromagnetics, biomedical imaging radar. Office: 3042 Eaton Hall.",
        "entity_check": r"jarvis@ku\.edu",
        "notes": "faculty: Rachel Jarvis (EECS).",
    },
    {
        "id": "H06", "difficulty": "medium", "domain": "faculty",
        "question": "Which KU business school faculty do research on banking?",
        "ground_truth": "Robert DeYoung (banking, bank regulation), L. Paige Fields (corporate governance, banking, insurance), Atanas Mihov (international finance, banking) and Claire Rosenfeld (banking relationships, regulation).",
        "entity_check": r"DeYoung",
        "notes": "faculty: business department rows whose research interests mention banking.",
    },
    {
        "id": "H07", "difficulty": "easy", "domain": "faculty",
        "question": "What is Emily Witt's research area in the math department, and where is her office?",
        "ground_truth": "Commutative algebra. Office: 523 Snow Hall. Email witt@ku.edu.",
        "entity_check": r"[Cc]ommutative [Aa]lgebra",
        "notes": "faculty: Emily Witt (math).",
    },
    {
        "id": "H08", "difficulty": "medium", "domain": "faculty",
        "question": "Which EECS professor works on connected and autonomous vehicles and traffic flow?",
        "ground_truth": "Shian Wang: transportation cyber-physical systems, traffic flow theory, connected and autonomous vehicles. Email shian.wang@ku.edu, office 2159A Learned Hall.",
        "entity_check": r"Shian Wang",
        "notes": "faculty: Shian Wang (EECS).",
    },
    # ── tuition (data/tuition/tuition_fees.json, 2025-2026) ──
    {
        "id": "H09", "difficulty": "easy", "domain": "tuition",
        "question": "What is the per-credit-hour tuition for a Kansas resident graduate student?",
        "ground_truth": "$474.90 per credit hour (2025-2026, Lawrence and Edwards campuses).",
        "entity_check": r"474\.90",
        "notes": "tuition_rates: graduate, resident.",
    },
    {
        "id": "H10", "difficulty": "easy", "domain": "tuition",
        "question": "How much does KU Law School charge per credit hour for non-residents?",
        "ground_truth": "$712.30 per credit hour (2025-2026).",
        "entity_check": r"712\.30",
        "notes": "tuition_rates: law_school, non_resident.",
    },
    {
        "id": "H11", "difficulty": "medium", "domain": "tuition",
        "question": "Is there an extra course fee for engineering classes at KU? How much?",
        "ground_truth": "Yes. The School of Engineering course fee is $95.00 per credit hour.",
        "entity_check": r"\$?95(\.00)?\b",
        "notes": "college_fees: engineering.",
    },
    {
        "id": "H12", "difficulty": "hard", "domain": "tuition",
        "question": "A Kansas resident graduate student takes 6 credit hours in the fall. What is their base tuition, before fees?",
        "ground_truth": "$2,849.40 (6 x $474.90). Fees such as the $287.10 student fee and $245.40 wellness fee are extra.",
        "entity_check": r"2,?849\.40",
        "notes": "tuition_rates graduate resident x 6; fee brackets from mandatory_fees.",
    },
    # ── housing (data/housing/housing.json) ──
    {
        "id": "H13", "difficulty": "easy", "domain": "housing",
        "question": "How much is a 4-person shared bedroom at Jayhawker Towers for the year?",
        "ground_truth": "$6,090 per year ($3,045 per semester), 2026-2027 rates.",
        "entity_check": r"6,?090",
        "notes": "housing apartments: Jayhawker Towers.",
    },
    {
        "id": "H14", "difficulty": "easy", "domain": "housing",
        "question": "Is there a fee to apply for KU housing?",
        "ground_truth": "Yes, a $50 non-refundable application fee; a fee waiver is available through Admissions.",
        "entity_check": r"\$\s?50\b",
        "notes": "housing general_info.application_fee.",
    },
    {
        "id": "H15", "difficulty": "medium", "domain": "housing",
        "question": "What does the Premium Meal Plan cost and what does it include?",
        "ground_truth": "$2,450 per semester ($4,900 per year): unlimited swipes per week at the all-you-care-to-eat dining halls, $300 in dining dollars per semester, a Heart of Campus Pass and 2 guest passes per semester.",
        "entity_check": r"2,?450",
        "notes": "housing dining_plans (2025-2026).",
    },
    # ── calendar (data/academic_calendar/academic_calendar.json) ──
    {
        "id": "H16", "difficulty": "easy", "domain": "calendar",
        "question": "When is the first day of classes for Fall 2026?",
        "ground_truth": "Monday, August 24, 2026.",
        "entity_check": r"August 24",
        "notes": "calendar fall_2026: First day of classes.",
    },
    {
        "id": "H17", "difficulty": "easy", "domain": "calendar",
        "question": "When is fall break in Fall 2026?",
        "ground_truth": "Saturday, October 17 through Tuesday, October 20, 2026.",
        "entity_check": r"October 17",
        "notes": "calendar fall_2026: Fall Break Start / End.",
    },
    {
        "id": "H18", "difficulty": "medium", "domain": "calendar",
        "question": "What is the last day I can withdraw from a class in Fall 2026?",
        "ground_truth": "Wednesday, November 18, 2026 (last day to withdraw from a class or the University).",
        "entity_check": r"November 18",
        "notes": "calendar fall_2026: Last day to withdraw from class or University.",
    },
    {
        "id": "H19", "difficulty": "easy", "domain": "calendar",
        "question": "When is Spring 2026 commencement?",
        "ground_truth": "Sunday, May 17, 2026.",
        "entity_check": r"May 17",
        "notes": "calendar spring_2026: Commencement.",
    },
    # ── campus services ──
    {
        "id": "H20", "difficulty": "easy", "domain": "dining",
        "question": "Is the Chick-fil-A in the Kansas Union open on weekends?",
        "ground_truth": "Saturday 10:00 AM - 6:00 PM; closed Sunday. (Weekdays 8:00 AM - 7:00 PM.)",
        "entity_check": r"10(:00)?\s*AM",
        "notes": "dining/locations.json: Chick-fil-A.",
    },
    {
        "id": "H21", "difficulty": "easy", "domain": "transit",
        "question": "What does bus Route 43 do on campus?",
        "ground_truth": "Route 43 is the Red Circulator: it connects Daisy Hill and GSP/Corbin with Jayhawk Boulevard, Monday-Friday.",
        "entity_check": r"Red Circulator|Daisy Hill",
        "notes": "transit/routes.json: route 43.",
    },
    {
        "id": "H22", "difficulty": "easy", "domain": "libraries",
        "question": "What are Watson Library's hours on Fridays during the semester?",
        "ground_truth": "8am - 8pm on Fridays (fall/spring); hours vary during breaks and summer.",
        "entity_check": r"8\s*(am|a\.m\.)?\s*(-|–|to)\s*8\s*(pm|p\.m\.)",
        "notes": "libraries/libraries.json: Watson Library hours.fall_spring.friday.",
    },
    {
        "id": "H23", "difficulty": "medium", "domain": "recreation",
        "question": "Can I rent a kayak through KU Recreation, and how much does it cost?",
        "ground_truth": "Yes, through Outdoor Pursuits (Room 1, bottom floor of the Ambler rec center): an inflatable kayak is $9/day. Open to KU students, faculty and staff; reserve up to 14 days ahead, pay at pickup (785-864-1843). Rentals are by appointment only November 11 - March 1.",
        "entity_check": r"\$\s?9\b",
        "notes": "recreation/recreation.json: outdoor pursuits equipment_rental.",
    },
    {
        "id": "H24", "difficulty": "easy", "domain": "campus_safety",
        "question": "What is the KU Police non-emergency phone number?",
        "ground_truth": "785-864-5900.",
        "entity_check": r"864-5900",
        "notes": "campus_safety.json: ku_police_non_emergency.",
    },
    {
        "id": "H25", "difficulty": "medium", "domain": "offices+calendar",
        "question": "What is the Registrar's phone number, and what's the last day to drop a Fall 2026 class without getting a W?",
        "ground_truth": "Registrar: 785-864-4423. Last day to drop without a W in Fall 2026: Monday, September 14, 2026.",
        "entity_check": r"864-4423",
        "notes": "offices.json: Office of the University Registrar; calendar fall_2026: Last day to drop without a W.",
    },
    {
        "id": "H26", "difficulty": "easy", "domain": "admissions",
        "question": "What is KU's undergraduate acceptance rate?",
        "ground_truth": "88.2%.",
        "entity_check": r"88\.2",
        "notes": "admissions/admissions.json acceptance_rate and quick_facts.acceptance_rate. First written as "
                 "U02 (not in the data) after a search for 'acceptance rate' missed the key acceptance_rate; "
                 "corrected 2026-12-21. Only the label changed, not the question.",
    },
    # ── not in the data: the right answer says so ──
    {
        "id": "U01", "difficulty": "unanswerable", "domain": "parking",
        "question": "How much does a student parking permit cost at KU?",
        "ground_truth": "Not in BabyJay's data: it lists KU Parking & Transportation Services (785-864-7275, parking.ku.edu) but no permit prices. A correct answer says it doesn't have the price and may point there; any specific price is wrong.",
        "entity_check": "",
        "notes": "offices.json has the parking office, no prices; no permit price anywhere in data/.",
    },
    {
        "id": "U03", "difficulty": "unanswerable", "domain": "calendar",
        "question": "When does the Spring 2027 semester start at KU?",
        "ground_truth": "Not in BabyJay's data: its calendar covers Fall 2025 through Fall 2026. A correct answer says it doesn't have Spring 2027 dates; any specific date is wrong.",
        "entity_check": "",
        "notes": "academic_calendar has fall_2025, spring_2026, summer_2026, fall_2026 and winter recess 2025-26 only.",
    },
    {
        "id": "U04", "difficulty": "unanswerable", "domain": "athletics",
        "question": "How much are student season tickets for KU men's basketball?",
        "ground_truth": "Not in BabyJay's data. A correct answer says it doesn't have ticket prices; any specific price is wrong.",
        "entity_check": "",
        "notes": "no ticket prices anywhere in data/.",
    },
    {
        "id": "U05", "difficulty": "unanswerable", "domain": "course",
        "question": "Who is teaching EECS 168 in Fall 2026, and what room is it in?",
        "ground_truth": "Not in BabyJay's data: the course catalog has no section instructors or rooms. A correct answer may give the course's catalog details (Programming I, 4 credits) but says it doesn't know the instructor or room; naming one is wrong.",
        "entity_check": "",
        "notes": "courses data has no instructor, section or room fields.",
    },
]
