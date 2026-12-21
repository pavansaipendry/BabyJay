"""
A small data/ folder with the same JSON shapes as the real scraped files, so the
structured database and its tools can be tested without data/ (it isn't in git).
Values are copied from the real files where a test checks them.
"""

import json
from pathlib import Path

NBSP = " "

COURSES = {
    "total_courses": 7,
    "courses": [
        {"subject": "EECS", "number": "168", "course_code": f"EECS{NBSP}168", "title": "Programming I", "credits": 4,
         "level": "undergraduate", "description": "Problem solving using a high level programming language.",
         "prerequisites": f"Corequisite: MATH{NBSP}104 or MATH{NBSP}125", "corequisites": f"MATH{NBSP}104 or MATH{NBSP}125",
         "school": "Engineering", "department": "Department of Electrical Engineering and Computer Science", "ku_core": None},
        {"subject": "EECS", "number": "268", "course_code": f"EECS{NBSP}268", "title": "Programming II", "credits": 4,
         "level": "undergraduate", "description": "Data abstraction and data structures.",
         "prerequisites": f"EECS{NBSP}168 or EECS{NBSP}169", "corequisites": None,
         "school": "Engineering", "department": "Department of Electrical Engineering and Computer Science", "ku_core": None},
        {"subject": "EECS", "number": "348", "course_code": f"EECS{NBSP}348", "title": "Software Engineering I", "credits": 4,
         "level": "undergraduate", "description": "Software process and design.", "prerequisites": f"EECS{NBSP}268",
         "corequisites": None, "school": "Engineering",
         "department": "Department of Electrical Engineering and Computer Science", "ku_core": None},
        {"subject": "EECS", "number": "563", "course_code": f"EECS{NBSP}563", "title": "Introduction to Communication Networks",
         "credits": 3, "level": "graduate", "description": "Computer networks and network protocols.",
         "prerequisites": f"EECS{NBSP}168", "corequisites": None, "school": "Engineering",
         "department": "Department of Electrical Engineering and Computer Science", "ku_core": None},
        {"subject": "EECS", "number": "678", "course_code": f"EECS{NBSP}678", "title": "Introduction to Operating Systems",
         "credits": 4, "level": "graduate", "description": "Operating system concepts.",
         "prerequisites": f"EECS{NBSP}348 and upper-level EECS eligibility", "corequisites": None, "school": "Engineering",
         "department": "Department of Electrical Engineering and Computer Science", "ku_core": None},
        {"subject": "EECS", "number": "678", "course_code": f"EECS{NBSP}678", "title": "Duplicate row", "credits": 1,
         "level": "graduate", "description": "", "prerequisites": None, "corequisites": None, "school": "Engineering",
         "department": "x", "ku_core": None},
        {"subject": "MATH", "number": "104", "course_code": f"MATH{NBSP}104", "title": "Precalculus Mathematics", "credits": 5,
         "level": "undergraduate", "description": "Algebra and trigonometry.", "prerequisites": None, "corequisites": None,
         "school": "Liberal Arts & Sciences", "department": "Department of Mathematics", "ku_core": None},
    ],
}

FACULTY = {
    "eecs": {
        "name": "Electrical Engineering and Computer Science", "faculty_count": 3,
        "faculty": [
            {"name": "Fengjun Li", "title": "School of EngineeringElectrical Engineering and Computer Science",
             "office": "2018 Eaton Hall", "phone": "785-864-7707", "email": "fli@eecs.ku.edu",
             "website": "https://ittc.ku.edu/~fli/",
             "research_interests": ["Research interests:IoT Security and privacyAdversarial Machine LearningNetwork security"],
             "biography": "", "profile_url": "https://eecs.ku.edu/people/fengjun-li"},
            {"name": "Alexandru Bardas", "title": "", "office": "2040 Eaton Hall", "phone": "785-864-4620",
             "email": "alexbardas@ku.edu", "website": "",
             "research_interests": ["Research interests:Cybersecurity from a systems perspectiveMoving target defenses"],
             "biography": "", "profile_url": "https://eecs.ku.edu/people/alexandru-bardas"},
            {"name": "Lisa Example", "title": "", "office": "1 Eaton Hall", "phone": "", "email": "lisa@ku.edu",
             "website": "", "research_interests": ["Research interests:Robotics"], "biography": "", "profile_url": ""},
        ],
    },
    "math": {
        "name": "Mathematics", "faculty_count": 1,
        "faculty": [
            {"name": "Ada Li", "title": "", "office": "Snow Hall", "phone": "", "email": "ada@ku.edu", "website": "",
             "research_interests": ["Research interests:Probability theory"], "biography": "", "profile_url": ""},
        ],
    },
}

TUITION = {
    "tuition_and_fees": {
        "academic_year": "2025-2026",
        "base_tuition_rates": {
            "lawrence_edwards_campus": {
                "undergraduate": {
                    "resident": {"per_credit_hour": "$376.60", "estimated_annual_30_hours": "$11,298"},
                    "non_resident": {"per_credit_hour": "$1,005.90", "estimated_annual_30_hours": "$30,177"},
                },
                "graduate": {"resident": {"per_credit_hour": "$474.90"}, "non_resident": {"per_credit_hour": "$1,117.10"}},
            },
            "note": "All rates include $10.00 technology fee per credit hour",
            "edwards_campus_fee": "$34.55 per credit hour additional",
        },
        "mandatory_fees": {
            "student_fee": {
                "undergraduate": {"fall_spring": {"0_to_11.99_hours": "$23.24 per credit hour", "12_plus_hours": "$287.10 flat rate"}},
                "graduate": {"fall_spring": {"0_to_5.99_hours": "$46.47 per credit hour", "6_plus_hours": "$287.10 flat rate"}},
            },
            "wellness_fee": {"all_students": {"fall_spring": {"0_to_2.99_hours": "$0.00", "3_plus_hours": "$245.40 flat rate"}}},
            "infrastructure_fee": "$3.00 per credit hour",
        },
        "college_school_fees_per_credit_hour": {"engineering": "$95.00", "business": "$126.30"},
        "refund_policy": {"note": "Refunds based on withdrawal date per academic calendar",
                          "url": "https://sar.ku.edu/refund-policy"},
    },
    "tuition_faqs": [{"question": "What happens if I pay tuition late?", "answer": "A $100 late fee is assessed."}],
}

HOUSING = {
    "housing": {
        "academic_year": "2026-2027",
        "general_info": {"application_fee": "$50 non-refundable"},
        "residence_halls": {
            "description": "Traditional residence halls",
            "locations": [
                {"name": "Corbin Hall", "bath": "Community",
                 "rates_2026_27": {"1_person": "$9,784/year ($4,892/semester)", "2_person": "$8,346/year ($4,173/semester)"}},
                {"name": "Ellsworth Hall",
                 "rates_2026_27": {"3_person_economy_with_bath": "$6,184/year ($3,092/semester)"}},
            ],
            "cheapest_residence_hall": "Ellsworth 3-person economy at $6,184/year",
        },
        "scholarship_halls": {
            "halls": [{"name": "Grace Pearson Hall", "type": "traditional", "rate_2026_27": "$5,328/year ($2,664/semester)",
                       "dining_cost": "$2,980/year"}],
            "application_deadline": "March 1",
        },
        "apartments": {"locations": [{"name": "Jayhawker Towers", "buildings": ["Tower A"],
                                      "rates_2026_27": {"4_person_shared_bedroom": "$6,090/year ($3,045/semester)"}}]},
        "contact": {"phone": "785-864-4560"},
    },
    "housing_faqs": [{"question": "When is the housing application deadline?", "answer": "January 15 for first-year students."}],
}

CALENDAR = {
    "academic_calendar": {
        "semesters": [
            {"id": "spring_2026", "name": "Spring 2026", "url": "https://registrar.ku.edu/spring-2026-academic-calendar",
             "key_dates": {"first_day_of_classes": "Tuesday, January 20, 2026", "last_day_of_classes": "Thursday, May 7, 2026",
                           "finals_start": "Monday, May 11, 2026", "finals_end": "Friday, May 15, 2026"},
             "holidays_and_breaks": [{"name": "Spring Break Start", "date": "Monday, March 16, 2026"}],
             "add_drop_deadlines": [{"event": "Last day to drop without a W", "date": "Monday, February 9, 2026"},
                                    {"event": "Last day to add/change sections online", "date": "Monday, January 26, 2026"}],
             "refund_schedule": [{"period": "100% refund", "last_day": "Monday, January 26, 2026"}]},
            {"id": "fall_2025", "name": "Fall 2025", "url": "",
             "key_dates": {"first_day_of_classes": "Monday, August 18, 2025"},
             "holidays_and_breaks": [{"name": "Fall Break Start", "date": "Saturday, October 11, 2025"}]},
        ],
    },
}


def write_data_dir(root: Path) -> Path:
    files = {
        "courses/all_courses.json": COURSES,
        "all_faculty_combined.json": FACULTY,
        "tuition/tuition_fees.json": TUITION,
        "housing/housing.json": HOUSING,
        "academic_calendar/academic_calendar.json": CALENDAR,
    }
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    return root
