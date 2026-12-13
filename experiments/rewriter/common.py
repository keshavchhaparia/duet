"""Shared facts for the distilled rewriter: paths, the business list, the student's input format.

Kept in one place so data generation, training, export and eval cannot drift apart.
The eval domains (ac, isp, retail, saas in experiments/retrieval/domains.py) are deliberately
absent from BUSINESSES: the student must never see them, or its eval numbers would flatter it.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MODEL_DIR = ROOT / "models" / "rewriter-duet-v1"
RETRIEVAL = ROOT / "experiments" / "retrieval"

for p in (str(ROOT), str(RETRIEVAL), str(ROOT / "models")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Student input: the rcd1 format (models/kbtrigger.py::transcript), defined once in student.py.
from student import source as student_input  # noqa: E402

MAX_SRC_TOKENS = 384  # fast_t5 keeps the last 384 input tokens; train on the same view
MAX_TGT_TOKENS = 64

# (key, agent persona). Picked to be unlike the eval domains: no air conditioners, no home
# internet, no furniture retail, no accounting software.
BUSINESSES = {
    "bank_cards": "Priya, a support agent for Harbor Bank's credit and debit cards",
    "airline": "Tom, a reservations agent for SkyLark Airlines",
    "car_insurance": "Nadia, an agent for Shieldline car insurance",
    "laundry_appliances": "Omar, a support agent for Brightwash washing machines and dryers",
    "food_delivery": "Jess, a support agent for Forkfast, a food delivery app",
    "mobile_carrier": "Raj, a support agent for Volt Mobile, a mobile phone carrier",
    "energy_utility": "Grace, an agent for Cityline Energy, an electricity and gas supplier",
    "project_software": "Ben, a support agent for Taskloom, a project management app",
    "gym": "Carla, a front desk agent for Ironpeak Fitness clubs",
    "hotel": "Luis, a reservations agent for Seabird Hotels",
    "clinic_scheduling": "Hannah, a scheduling agent for Riverside Family Clinic",
    "auto_repair": "Mike, a service advisor at Gearhouse Auto Repair",
    "elearning": "Tara, a support agent for Learnwise, an online course platform",
    "property_rentals": "Dev, a leasing agent for Oakline Property Management",
    "payroll": "Sofia, a support agent for Payfield, a payroll service for employers",
    "parcel_delivery": "Kofi, a support agent for Swiftbox parcel delivery",
    "pet_care": "Emma, a receptionist at Pawsome Vet Clinic and pet insurance",
    "streaming_tv": "Noah, a support agent for Reelbox, a TV streaming service",
    "home_security": "Ivy, a support agent for Watchnest smart security cameras",
    "car_rental": "Sam, an agent for Roadway Car Rental",
    "pharmacy": "Lena, a pharmacist assistant at Medway online pharmacy",
    "ride_hailing": "Arjun, a support agent for Hopride, a ride-hailing app",
    "solar": "Mateo, a support agent for Sunroof Solar panels and home batteries",
    "ebikes": "Zoe, a support agent for Voltcycle electric bikes",
}

# Dev split by business type: the student is selected on businesses it never trained on.
DEV_BUSINESSES = {"hotel", "pet_care", "payroll", "ebikes"}


# ----------------------------------------------------------------------------- duet-v2 data
# duet-v2 adds conversations shaped like REAL calls: workflow agents asking
# structured questions answered in 1-3 words, transfer offers, detail-only turns, long rambling turns, ASR
# errors. New business types, again none from an eval domain: not AC, ISP, retail, SaaS, dental, ignition
# vehicle-device programs, payments terminals; and none that is already in BUSINESSES.
DATA_V2 = DATA / "v2"
BUSINESSES_V2 = {
    "pest_control": "Dana, an intake agent for Bugaway Pest Control (inspections, treatments, quotes)",
    "moving": "Kyle, a booking agent for Haulright Movers (home and office moves, packing, quotes)",
    "home_insurance_claims": "Rosa, a claims intake agent for Stonegate Home Insurance",
    "event_venue": "Felix, an events coordinator for Lakeview Hall wedding and event venue",
    "childcare": "Maya, an enrolment officer at Little Acorns childcare centres",
    "university_admissions": "Owen, an admissions adviser at Northfield College",
    "waste_collection": "Gwen, a customer service officer for the city council's bins and waste collection service",
    "hearing_aids": "Victor, a clinic coordinator for ClearSound hearing aid clinics",
    "water_utility": "Ruth, a customer service agent for Bluewater, a household water supplier",
    "phone_repair": "Leo, a repair desk agent at FixPoint phone and tablet repair",
    "self_storage": "Nina, a rental agent for Boxwell self storage units",
    "lawn_care": "Hugo, a service coordinator for GreenEdge lawn care and landscaping",
    "travel_insurance": "Iris, a claims and policy agent for Wayfarer travel insurance",
    "coworking": "Theo, a community manager for Hive coworking spaces",
    "staffing_agency": "Paula, a recruitment coordinator at Brightpath staffing agency",
    "charity": "Ana, a supporter care agent for Open Hands, a charity (donations, volunteering, fundraising)",
    "visa_services": "Karim, a case officer at Global Pathways visa and passport services",
    "music_school": "Lucy, a registrar at Tempo music school (lessons, exams, instrument hire)",
    "roofing": "Jack, an estimator for Summit Roofing (inspections, repairs, replacement quotes)",
    "home_care": "Helen, an intake coordinator for Kindred home care services for older adults",
    "event_ticketing": "Ravi, a support agent for Gatepass event ticketing",
}
DEV_BUSINESSES_V2 = {"self_storage", "roofing", "charity", "music_school"}


# ----------------------------------------------------------------------------- duet-v3 data
# duet-v3 keeps every v1 and v2 conversation and adds turns that need NO search (thanks, goodbye,
# acknowledgements, hold on, small talk), each continued from one of those conversations, plus
# contrast turns that thank the agent and then ask something new. All are relabelled by the v3
# teacher (short search phrases, an empty query for no search). Same businesses, same dev split.
DATA_V3 = DATA / "v3"
NO_SEARCH = "NONE"  # what the v3 teacher writes for a turn that needs no search; stored as ""


# ----------------------------------------------------------------------------- duet-v4 data
# duet-v4: the same conversations plus synthetic Tillwave call turns, each labelled with the teacher's
# candidate summary that retrieved the right page best (v4.py). Same businesses, same dev split.
DATA_V4 = DATA / "v4"


# ----------------------------------------------------------------------------- duet-v5 data
# duet-v5: the v4 pairs plus new business types (none an eval domain, none in BUSINESSES or BUSINESSES_V2,
# no payment terminals, receipt printers or vehicle-device programs), weighted toward the shapes the
# student is weakest on (rambling, vague symptom openings, ASR-garbled, workflow short answers, transfers,
# details only), and more synthetic Tillwave calls on the guide's non-demo sections. Product businesses get
# a manual-style knowledge base written the way a PDF converter outputs it (the real guides look like that);
# service businesses get help-centre articles. Labels by the v4 recipe (retrieval-checked candidates).
DATA_V5 = DATA / "v5"
BUSINESSES_V5_MANUAL = {
    "espresso_machines": "Gino, a support agent for Crema Bella espresso machines and grinders",
    "printers_3d": "Ada, a support agent for Layerforge 3D printers and filament",
    "robot_vacuums": "Ken, a support agent for Dustbot robot vacuums and mops",
    "baby_monitors": "Mia, a support agent for Cradlecam video baby monitors",
    "cpap": "Olivia, a patient support agent for Restwell CPAP sleep therapy machines and masks",
    "mobility_scooters": "Frank, a service agent for Rovia mobility scooters and powerchairs",
    "hot_tubs": "Sienna, a support agent for Aquaspa hot tubs and spa covers",
    "power_tools": "Duke, a support agent for Torqline cordless power tools and batteries",
    "ev_chargers": "Priyanka, a support agent for Plugwell home electric car chargers",
    "smart_locks": "Elliot, a support agent for Latchly smart door locks and keypads",
    "garage_doors": "Reggie, a support agent for Uplift garage door openers and remotes",
    "sewing_machines": "Martha, a support agent for Stitchcraft sewing and embroidery machines",
    "treadmills": "Jordan, a support agent for Stridepro home treadmills and exercise bikes",
    "water_softeners": "Glen, a support agent for Purflow water softeners and under-sink filters",
    "generators": "Wade, a support agent for Voltmax portable generators and power stations",
    "glucose_meters": "Nora, a support agent for Glucocheck blood glucose meters and test strips",
    "drones": "Kai, a support agent for Skyhawk camera drones",
    "e_readers": "Beth, a support agent for Pageleaf e-readers",
}
BUSINESSES_V5_HELP = {
    "mortgage_servicing": "Diane, a mortgage servicing agent at Keystone Home Loans",
    "student_loans": "Marcus, a student loan servicing agent at Brightfuture Loans",
    "credit_union": "Carmen, a member services agent at Riverbend Credit Union",
    "driving_school": "Pete, a bookings agent at Roadready driving school",
    "physiotherapy": "Anika, a receptionist at Motion Physio clinics",
    "opticians": "Isla, a receptionist at Clearview opticians (eye tests, glasses, contact lenses)",
    "meal_kits": "Remy, a support agent for Freshcrate meal kit subscriptions",
    "public_transit": "Tomas, a support agent for the Metrolink transit card and fares",
    "parking": "Hank, a support agent for Parkeasy city parking permits and the parking app",
    "cruise_line": "Celia, a reservations agent for Oceanic Star cruises",
    "florist": "Petra, a support agent for Bloomday flower delivery",
    "language_app": "Yuki, a support agent for Lingora, a language learning app",
    "library": "Agnes, a librarian at the City Library (memberships, loans, ebooks, room bookings)",
    "dog_daycare": "Bella, a front desk agent at Happy Tails dog daycare and grooming",
    "bike_share": "Finn, a support agent for Spinloop bike and e-scooter share",
    "campground": "Rhea, a reservations agent for Pinecrest campgrounds and RV parks",
    "pension": "Walter, a member services agent for the Northstar pension fund",
    "ski_resort": "Sven, a guest services agent at Alpine Ridge ski resort (lift passes, lessons, rentals)",
}
BUSINESSES_V5 = BUSINESSES_V5_MANUAL | BUSINESSES_V5_HELP
DEV_BUSINESSES_V5 = {"robot_vacuums", "cpap", "sewing_machines", "opticians", "campground", "credit_union"}
DEV_BUSINESSES_ALL = DEV_BUSINESSES | DEV_BUSINESSES_V2 | DEV_BUSINESSES_V5

# v5b: turns where meaning decides the search (a "no" to the agent's question, a fix that worked or did not), on the
# v5 training businesses' topics and knowledge bases, plus every turn's candidates checked for flipped meaning (v5b.py).
DATA_V5B = DATA / "v5b"
