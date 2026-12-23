# ruff: noqa: E501  (the question table is easier to review on one line each)
"""Builds the sample corpus and its evaluation dataset.

Everything here is fictional: Larkfield Robotics, its products and its policies were invented
for this repository, so the files can be shared and benchmark runs can be reproduced.

    cd backend
    uv run python ../sample_data/build_sample_data.py

Writes three PDFs and ``questions.json`` next to this file, and stops if any evidence quote
is not on the page its question is labelled with.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
CSS = """
* { font-family: sans-serif; font-size: 11pt; line-height: 1.45; }
h1 { font-size: 20pt; } h2 { font-size: 14pt; }
td, th { padding: 3pt 14pt 3pt 0; text-align: left; }
"""


def table(*rows: tuple[str, ...]) -> str:
    head, *body = rows
    out = "<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
    for r in body:
        out += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    return out + "</table>"


HANDBOOK = [
    """<h1>Employee Handbook</h1><p>Larkfield Robotics, edition 4</p>
<h2>1. Welcome</h2>
<p>Larkfield Robotics designs compact robot arms for schools, workshops and small factories. We
were founded in 2014 in a rented barn by two engineers who wanted automation to be affordable.
Today 140 people work across three sites: design in Marrow Bay, assembly in Teller Cross and
customer support in Finch Hollow.</p>
<p>This handbook explains how we work together. It applies to every permanent and fixed-term
employee. Contractors should follow the terms in their own agreement. If a local law gives you a
better entitlement than this handbook, the local law wins.</p>
<h2>2. Working hours</h2>
<p>A full-time week is 37.5 hours. Everyone is expected to be reachable between 10:00 and 15:00,
which we call core time. Outside core time you may arrange your day as you like, provided your team
knows when to find you. Assembly staff work fixed shifts that are published four weeks ahead.</p>
<p>Overtime must be agreed with your manager before it is worked. It is repaid as time off at one
and a half times the hours worked, and must be used within three months.</p>""",
    """<h2>3. Annual leave</h2>
<p>Full-time employees receive 27 days of paid annual leave each calendar year, in addition to
public holidays. Part-time employees receive a share in proportion to their hours. Leave starts to
build up on your first day.</p>
<p>Please request leave through the staff portal. Requests of up to five days need two weeks'
notice; longer absences need six weeks' notice. Your manager must reply within three working days.
A request may be refused only when cover cannot be arranged, and the reason must be written down.</p>
<p>You may move up to five unused days into the next year. They must be taken before the end of
March, after which they are lost. Unused leave is paid out only when you leave the company.</p>
<h2>4. Buying extra leave</h2>
<p>Once a year, in November, you can buy up to four additional days for the following year. The cost
is spread evenly over twelve salary payments. Days that were bought cannot be carried over or sold
back.</p>""",
    """<h2>5. Illness</h2>
<p>If you are too ill to work, tell your manager before 09:30 on the first day. A message is enough;
you do not have to describe your symptoms. From the fourth calendar day we need a note from a doctor.
Full pay continues for the first eight weeks of illness in any twelve-month period, followed by half
pay for a further eight weeks.</p>
<h2>6. Parental leave</h2>
<p>Every new parent can take 18 weeks of fully paid leave, whether the child arrives by birth or
adoption. The leave may be split into two blocks and must be completed before the child's first
birthday. Please tell us at least ten weeks before you expect to start.</p>
<p>Parents returning to work may work 80 percent of their hours for the first month at full pay.</p>
<h2>7. Bereavement</h2>
<p>You can take up to ten paid days after the death of a close family member, and up to three after
the death of another relative or a friend. No proof is requested.</p>""",
    """<h2>8. Working from home</h2>
<p>Office staff can work remotely for up to three days a week. Tuesday is a shared office day for all
design teams. Assembly work cannot be done remotely. Working from another country is possible for up
to 20 working days a year and must be approved by the People team, because tax rules may apply.</p>
<h2>9. Equipment</h2>
<p>You will receive a laptop, a headset and, if you work from home regularly, a monitor. A one-time
allowance of 350 euros is available for a desk or chair. Laptops are replaced every four years.</p>
<p>Lost or stolen equipment must be reported to the IT desk within 24 hours so that it can be locked
remotely. You will not be charged for a genuine accident.</p>
<h2>10. Learning</h2>
<p>Each employee has a yearly learning budget of 1,200 euros and five study days. Books, courses and
conference tickets qualify. Unused budget does not roll over. If you resign within six months of a
course that cost more than 800 euros, we may ask you to repay half of it.</p>""",
    """<h2>11. Travel and expenses</h2>
<p>Travel should be booked through the company tool. For journeys under four hours, choose the train
where one exists. Submit receipts within 30 days; approved claims are paid with the next salary.</p>"""
    + table(
        ("Expense", "Limit", "Approval"),
        ("Hotel, per night", "140 euros", "Manager"),
        ("Meals, per day", "45 euros", "None"),
        ("Client dinner, per person", "60 euros", "Manager"),
        ("Own car, per kilometre", "0.32 euros", "None"),
        ("Conference ticket", "900 euros", "Department head"),
    )
    + """<p>Alcohol is not refunded, except for one drink per person at a client dinner. Fines for
parking or speeding are always paid by the driver.</p>
<h2>12. Gifts</h2>
<p>You may accept small presents from suppliers up to a value of 50 euros. Anything more expensive has
to be returned politely or handed to the People team, who raffle such items for charity.</p>""",
    """<h2>13. Information security</h2>
<p>Use the password manager for every work account and switch on two-step sign-in. Never share a
password, not even with IT. Customer files must stay on company systems; copying them to private
storage or personal email is not allowed.</p>
<p>Report a suspicious message with the red flag button in your mail program. If you clicked on
something you should not have, call the security line straight away. Quick reporting is never
punished.</p>
<h2>14. Performance conversations</h2>
<p>You meet your manager for a structured conversation twice a year, in May and in October. Salaries
are reviewed once, in January. There are no numerical ratings.</p>
<h2>15. Leaving</h2>
<p>During the four-month trial period either side can end the contract with two weeks' notice.
Afterwards the notice period is two months. Return all equipment on your last day. We offer every
leaver an exit conversation, which is voluntary and confidential.</p>""",
]

MANUAL = [
    """<h1>R2 Robot Arm: User Manual</h1><p>Larkfield Robotics, firmware 3.x</p>
<h2>1. About the R2</h2>
<p>The R2 is a six-axis tabletop robot arm for light assembly, sorting and teaching. It is meant for
indoor use by people who have read this manual. The R2 is not a medical device and must not be used to
lift people or animals.</p>
<p>The box contains the arm, the control unit, a two-finger gripper, a power cable, an emergency stop
button and a set of four mounting bolts. Keep the packaging: the arm must travel in its original foam
if it is ever returned.</p>
<h2>2. Before you start</h2>
<p>Place the arm on a flat surface that can carry at least 60 kilograms. Leave 90 centimetres of free
space on all sides. Do not place it near a heater or in direct sunlight. Two people should lift the arm
out of the box, one at the base and one at the elbow.</p>""",
    """<h2>3. Technical data</h2>"""
    + table(
        ("Property", "Value"),
        ("Weight of the arm", "18.4 kg"),
        ("Maximum payload", "3 kg"),
        ("Reach", "710 mm"),
        ("Repeatability", "0.05 mm"),
        ("Supply voltage", "100 to 240 V"),
        ("Power draw, typical", "180 W"),
        ("Operating temperature", "5 to 40 degrees Celsius"),
        ("Noise at one metre", "58 dB"),
        ("Protection class", "IP54"),
    )
    + """<p>The payload includes the gripper. The supplied two-finger gripper weighs 0.6 kilograms, so
2.4 kilograms remain for the object itself. Exceeding the payload shortens the life of the gears and
triggers a protective stop.</p>""",
    """<h2>4. Installation</h2>
<p>Fix the base with the four supplied M8 bolts and tighten them to 20 newton metres. Connect the
control unit first, then the emergency stop button, and the power cable last. The arm will not start
unless the emergency stop button is connected.</p>
<p>Press the green button for two seconds. The status ring glows white while the arm starts and turns
blue when it is ready, which takes about 40 seconds.</p>
<h2>5. Connecting a computer</h2>
<p>Use the network port marked LAN 1. Open a browser and go to the address shown on the control unit's
display. The first person to sign in becomes the administrator and chooses a password. The control unit
also has a wireless module, which is switched off when it leaves the factory.</p>
<p>Programs can be written with drag-and-drop blocks or in Python. The Python library needs version
3.10 or newer.</p>""",
    """<h2>6. Calibration</h2>
<p>Calibrate the arm after installation, after every firmware update and whenever it has been moved.
Remove any tool from the wrist, choose Settings, then Calibration, and keep clear while the arm visits
twelve positions. The procedure lasts around seven minutes. Do not touch the table while it runs.</p>
<p>If the reported error is larger than 0.2 millimetres, check the mounting bolts and repeat. If it is
still too large after the third attempt, contact support.</p>
<h2>7. Teaching a position</h2>
<p>Hold the grey button on the wrist to release the brakes and guide the arm by hand. Let go to lock it
in place, then press Save. A program can store up to 500 positions.</p>""",
    """<h2>8. Working safely</h2>
<p>The arm slows to 250 millimetres per second when the door switch or light curtain reports a person
nearby. It stops completely when it meets an unexpected force above 80 newtons. These limits can be
lowered but not raised.</p>
<p>Press the red emergency button if anything looks wrong. To continue, turn the button clockwise until
it springs out and confirm the message on the display. Tie back long hair and do not wear loose
sleeves, scarves or gloves near the arm. Children under 14 may only use it with an adult beside them.</p>
<h2>9. Moving parts and heat</h2>
<p>The shoulder motor can reach 65 degrees Celsius after long use. Let the arm cool for 20 minutes
before you touch the housing.</p>""",
    """<h2>10. Maintenance</h2>"""
    + table(
        ("Task", "Interval"),
        ("Wipe the arm with a dry cloth", "Weekly"),
        ("Check the mounting bolts", "Monthly"),
        ("Clean the fan filter", "Every 3 months"),
        ("Grease the wrist joint", "Every 1,000 hours"),
        ("Replace the shoulder belt", "Every 6,000 hours"),
        ("Replace the backup battery", "Every 2 years"),
    )
    + """<p>Switch the arm off and unplug it before any maintenance. Never use alcohol or solvents,
because they damage the seals. Use only grease type LG-2. The shoulder belt must be fitted by a
certified technician; every other task can be done by the owner.</p>
<h2>11. Updates</h2>
<p>Firmware updates are offered four times a year and are free for the life of the product. An update
takes about 15 minutes. Do not cut the power while the status ring flashes purple.</p>""",
    """<h2>12. Fault codes</h2>"""
    + table(
        ("Code", "Meaning", "What to do"),
        ("E-101", "Emergency stop pressed", "Release the button and confirm"),
        ("E-204", "Payload exceeded", "Use a lighter object"),
        ("E-310", "Motor too hot", "Wait 20 minutes"),
        ("E-315", "Fan blocked", "Clean the fan filter"),
        ("E-422", "Position lost", "Calibrate the arm"),
        ("E-507", "Backup battery empty", "Replace the battery"),
    )
    + """<p>If a code returns after you followed the advice, save the log file under Settings, then
Diagnostics, and send it to support together with the serial number. The serial number is printed under
the base.</p>
<h2>13. Warranty and disposal</h2>
<p>The R2 is covered by a warranty of 24 months from the date of delivery. At the end of its life, do not
put the arm in household waste. Larkfield takes back old units free of charge.</p>""",
]

SUPPORT = [
    """<h1>Support and Warranty Policy</h1><p>Larkfield Robotics, valid for all current products</p>
<h2>1. How to reach us</h2>
<p>The support team in Finch Hollow answers by phone and email from Monday to Friday, 08:00 to 18:00.
Customers on the Premium plan can also call at the weekend. Please have your serial number ready.</p>
<h2>2. Support plans</h2>"""
    + table(
        ("Plan", "Price per year", "First reply", "On-site visit"),
        ("Basic", "Free", "2 working days", "Not included"),
        ("Plus", "290 euros", "8 working hours", "Paid separately"),
        ("Premium", "890 euros", "1 hour", "Included, twice a year"),
    )
    + """<p>A plan can be upgraded at any time, and you pay only the difference for the remaining
months. Downgrades take effect at the next renewal. Plans renew automatically unless they are cancelled
30 days before the renewal date.</p>""",
    """<h2>3. Warranty</h2>
<p>Robot arms bought on or after the first of January 2025 are covered for 36 months from the date of
delivery. Accessories such as grippers are covered for 12 months. The warranty covers faults in
materials and workmanship.</p>
<p>It does not cover normal wear, damage from liquids, use with a load above the stated maximum, or
repairs by people who are not certified. Opening the housing yourself ends the cover immediately.
Batteries and belts count as wear parts.</p>
<h2>4. Making a claim</h2>
<p>Send us the serial number, the invoice and a short description or video of the fault. We decide
within five working days. If the claim is accepted, we repair the unit or replace it, and we pay for
transport in both directions. A repaired unit keeps the remaining cover, with a minimum of six months.</p>""",
    """<h2>5. Returning a new product</h2>
<p>You can send back an unused product within 30 days of delivery and get your money back. The product
must be complete and in its original packaging. For opened boxes we deduct 10 percent. Custom-made
grippers and software licences are excluded.</p>
<p>We refund the purchase price to the original payment method within 14 days of receiving the goods.
You pay for the return shipment unless the product was faulty or we delivered the wrong item.</p>
<h2>6. Loan units</h2>
<p>Premium customers receive a loan arm if a repair takes longer than five working days. Plus customers
can rent one for 45 euros a day. Loan units must be returned within a week after the repaired arm
arrives.</p>""",
    """<h2>7. Data and privacy</h2>
<p>Log files that you send us contain motor temperatures, fault codes and program names, but no camera
images. We delete them 90 days after a case is closed. We never use customer programs for our own
products.</p>
<h2>8. Complaints</h2>
<p>If you are unhappy with an answer, ask for the case to be escalated. A team lead will call you within
two working days. If that does not help, you can write to the customer council, a group of five users who
advise us independently.</p>
<h2>9. End of support</h2>
<p>We supply spare parts for ten years after a product is discontinued and security updates for seven.
Changes to this policy are announced by email 60 days before they take effect.</p>""",
]

DOCS = {
    "employee-handbook.pdf": HANDBOOK,
    "r2-user-manual.pdf": MANUAL,
    "support-warranty-policy.pdf": SUPPORT,
}
H, M, S = DOCS

# fmt: off
# (question, expected answer, [(document, page, exact quote)], difficulty, category)
ANSWERABLE = [
    ("How many days of paid annual leave do full-time employees get?", "27 days a year, plus public holidays.", [(H, 2, "27 days of paid annual leave")], "easy", "lookup"),
    ("Can I keep holidays I did not use this year?", "Yes, up to five days, to be taken before the end of March.", [(H, 2, "move up to five unused days into the next year")], "medium", "paraphrase"),
    ("How far ahead must I ask for a two-week holiday?", "Six weeks, because it is longer than five days.", [(H, 2, "longer absences need six weeks' notice")], "medium", "paraphrase"),
    ("How many extra leave days can be bought?", "Up to four additional days a year.", [(H, 2, "buy up to four additional days")], "easy", "lookup"),
    ("When do I need a doctor's note?", "From the fourth calendar day of illness.", [(H, 3, "From the fourth calendar day we need a note from a doctor")], "easy", "lookup"),
    ("How much time off do people get when they have a baby?", "18 weeks of fully paid leave.", [(H, 3, "18 weeks of fully paid leave")], "medium", "paraphrase"),
    ("What are the core hours?", "10:00 to 15:00.", [(H, 1, "between 10:00 and 15:00")], "easy", "lookup"),
    ("How is overtime compensated?", "As time off at one and a half times the hours worked, used within three months.", [(H, 1, "time off at one and a half times the hours worked")], "medium", "lookup"),
    ("How many days a week can office staff work remotely?", "Up to three.", [(H, 4, "remotely for up to three days a week")], "easy", "lookup"),
    ("My laptop was stolen. What should I do?", "Report it to the IT desk within 24 hours.", [(H, 4, "reported to the IT desk within 24 hours")], "medium", "paraphrase"),
    ("What is the yearly budget for courses and books?", "1,200 euros and five study days.", [(H, 4, "learning budget of 1,200 euros")], "medium", "paraphrase"),
    ("What is the hotel limit per night?", "140 euros, with manager approval.", [(H, 5, "140 euros")], "medium", "table"),
    ("How much is paid per kilometre for using a private car?", "0.32 euros.", [(H, 5, "0.32 euros")], "medium", "table"),
    ("Who has to approve a conference ticket?", "The department head.", [(H, 5, "Department head")], "hard", "table"),
    ("What happens if a supplier gives me an expensive present?", "Above 50 euros it must be returned or handed to the People team.", [(H, 5, "small presents from suppliers up to a value of 50 euros")], "medium", "paraphrase"),
    ("How long is the notice period after the trial period?", "Two months.", [(H, 6, "Afterwards the notice period is two months")], "easy", "lookup"),
    ("When are salaries reviewed?", "Once a year, in January.", [(H, 6, "reviewed once, in January")], "easy", "lookup"),
    ("What is the heaviest load the R2 can handle?", "3 kg including the gripper; 2.4 kg for the object with the supplied gripper.", [(M, 2, "Maximum payload")], "medium", "table"),
    ("How far can the R2 reach?", "710 mm.", [(M, 2, "710 mm")], "medium", "table"),
    ("How loud is the arm?", "58 dB at one metre.", [(M, 2, "58 dB")], "hard", "table"),
    ("How much clear space does the arm need around it?", "90 centimetres on all sides.", [(M, 1, "Leave 90 centimetres of free space on all sides")], "easy", "paraphrase"),
    ("What torque should the mounting bolts be tightened to?", "20 newton metres.", [(M, 3, "20 newton metres")], "easy", "lookup"),
    ("What does the blue status ring mean?", "The arm is ready.", [(M, 3, "blue when it is ready")], "easy", "lookup"),
    ("Is Wi-Fi enabled out of the box?", "No, the wireless module is switched off when it leaves the factory.", [(M, 3, "wireless module, which is switched off when it leaves the factory")], "hard", "paraphrase"),
    ("When does the arm need to be calibrated?", "After installation, after every firmware update and whenever it has been moved.", [(M, 4, "Calibrate the arm after installation, after every firmware update")], "easy", "lookup"),
    ("How many positions can one program store?", "Up to 500.", [(M, 4, "store up to 500 positions")], "easy", "lookup"),
    ("How do I reset the emergency button?", "Turn it clockwise until it springs out and confirm the message on the display.", [(M, 5, "turn the button clockwise until it springs out")], "medium", "lookup"),
    ("Can a ten-year-old use the robot alone?", "No. Children under 14 need an adult beside them.", [(M, 5, "Children under 14 may only use it with an adult beside them")], "hard", "paraphrase"),
    ("How often should the fan filter be cleaned?", "Every 3 months.", [(M, 6, "Every 3 months")], "medium", "table"),
    ("Which grease should be used?", "Type LG-2.", [(M, 6, "Use only grease type LG-2")], "easy", "exact term"),
    ("What does E-422 mean?", "Position lost; calibrate the arm.", [(M, 7, "E-422")], "medium", "exact term"),
    ("What should I do when the display shows E-315?", "Clean the fan filter, because the fan is blocked.", [(M, 7, "E-315")], "medium", "exact term"),
    ("How quickly does the Plus plan promise a first reply?", "Within 8 working hours.", [(S, 1, "8 working hours")], "medium", "table"),
    ("What does Premium support cost?", "890 euros a year.", [(S, 1, "890 euros")], "medium", "table"),
    ("What would void my warranty cover?", "Opening the housing yourself, among others.", [(S, 2, "Opening the housing yourself ends the cover immediately")], "hard", "paraphrase"),
    ("Who pays for shipping when a warranty claim is accepted?", "Larkfield pays in both directions.", [(S, 2, "we pay for transport in both directions")], "medium", "lookup"),
    ("Can I get my money back if I change my mind?", "Yes, within 30 days of delivery for an unused product.", [(S, 3, "send back an unused product within 30 days of delivery")], "medium", "paraphrase"),
    ("How long does a refund take?", "Within 14 days of receiving the goods.", [(S, 3, "within 14 days of receiving the goods")], "easy", "lookup"),
    ("How long are my log files kept?", "They are deleted 90 days after the case is closed.", [(S, 4, "delete them 90 days after a case is closed")], "easy", "lookup"),
    ("For how many years can I still buy spare parts for an old model?", "Ten years after the product is discontinued.", [(S, 4, "spare parts for ten years after a product is discontinued")], "medium", "paraphrase"),
]

# The manual and the policy disagree on purpose.
CONFLICTING = [
    ("How long is the warranty on the R2 arm?", "The sources disagree: the manual says 24 months, the policy says 36 months for arms bought from January 2025.", [(M, 7, "warranty of 24 months"), (S, 2, "covered for 36 months")], "hard", "conflict"),
]

# (question, type)
UNANSWERABLE = [
    ("What is the capital of Portugal?", "out_of_scope"),
    ("Write a poem about the sea.", "out_of_scope"),
    ("Who won the last football World Cup?", "out_of_scope"),
    ("How much does the R2 robot arm cost?", "insufficient_evidence"),
    ("What is the name of the chief executive of Larkfield Robotics?", "insufficient_evidence"),
    ("Does the company offer a pension plan?", "insufficient_evidence"),
]
# fmt: on


def squash(text: str) -> str:
    # The PDF font joins letters ("fi", "ff"); the app's cleaning step splits them the same way.
    for joined, plain in {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi"}.items():
        text = text.replace(joined, plain)
    return re.sub(r"\s+", " ", text)


def build_pdf(name: str, pages: list[str]) -> list[str]:
    doc = pymupdf.open()
    for html in pages:
        page = doc.new_page(width=595, height=842)
        spare, _ = page.insert_htmlbox(pymupdf.Rect(60, 60, 535, 790), html, css=CSS)
        if spare < 0:
            raise SystemExit(f"{name}: text does not fit on a page")
    doc.set_metadata({"title": name.removesuffix(".pdf"), "author": "RAGBench sample data"})
    doc.save(HERE / name, garbage=4, deflate=True, no_new_id=True)
    return [squash(p.get_text("text", sort=True)) for p in doc]


def main() -> None:
    text = {name: build_pdf(name, pages) for name, pages in DOCS.items()}
    out, bad = [], []
    for kind, rows in (("answerable", ANSWERABLE), ("conflicting", CONFLICTING)):
        for question, answer, evidence, difficulty, category in rows:
            relevant = []
            for doc, page, quote in evidence:
                if quote not in text[doc][page - 1]:
                    bad.append(f"{question!r}: {quote!r} is not on {doc} p. {page}")
                relevant.append({"document_id": doc, "pages": [page], "grade": 3})
            out.append(
                {
                    "question": question,
                    "expected_answer": answer,
                    "relevant": relevant,
                    "difficulty": difficulty,
                    "question_type": kind,
                    "category": category,
                }
            )
    if bad:
        raise SystemExit("Evidence check failed:\n" + "\n".join(bad))
    out += [{"question": q, "question_type": t} for q, t in UNANSWERABLE]
    for i, q in enumerate(out, 1):
        q["external_id"] = f"s{i:02d}"
    (HERE / "questions.json").write_text(
        json.dumps({"questions": out}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"{len(DOCS)} PDFs, {sum(map(len, DOCS.values()))} pages, {len(out)} questions")


if __name__ == "__main__":
    main()
