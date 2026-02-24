"""
Generate synthetic training dataset for ASHA Danger Sign Recognition Engine.
Part 1: Maternal danger signs (M1-M6) + Newborn danger signs (N1-N6)

Output: JSONL file with {system, user, assistant} format for MedGemma fine-tuning.
"""

import json
import random
import itertools
from pathlib import Path

random.seed(42)

# ============================================================================
# SYSTEM PROMPT (shared across all examples)
# ============================================================================

SYSTEM_PROMPT = (
    "You are a clinical triage assistant for ASHA (Accredited Social Health Activist) "
    "workers in rural India. When an ASHA describes a patient's symptoms, respond with:\n"
    "1. ACTION: One of REFER IMMEDIATELY, REFER, MONITOR, or TREAT AT HOME\n"
    "2. REASON: Why this action is needed, based on ASHA training guidelines\n"
    "3. WHAT TO DO: Immediate steps while arranging referral or treatment\n\n"
    "Be clear, concise, and use simple language. The ASHA may describe symptoms in "
    "Hindi-English mix. Always prioritize patient safety - when in doubt, REFER."
)

# ============================================================================
# TEMPLATE COMPONENTS
# ============================================================================

# Patient profile fragments
MATERNAL_PROFILES = [
    "pregnant woman, 7 months",
    "pregnant woman, 8 months",
    "pregnant woman, 9 months",
    "woman who delivered 2 days ago",
    "woman who delivered yesterday",
    "woman who delivered 3 hours ago",
    "woman in labor since morning",
    "pregnant woman, first pregnancy, 8 months",
    "pregnant woman, third pregnancy, 7 months",
    "young woman, 19 years, first pregnancy",
    "woman, 35 years, 8 months pregnant",
    "pregnant woman, 6 months",
    "woman who just delivered at home",
    "woman in labor, pains started last night",
    "pregnant woman, twins, 7 months",
]

NEWBORN_PROFILES = [
    "newborn baby, 2 days old",
    "baby born yesterday",
    "newborn, 5 days old",
    "baby born 3 days ago",
    "newborn, 1 week old",
    "baby, 10 days old",
    "newborn baby girl, 3 days old",
    "newborn baby boy, 4 days old",
    "baby born at home, 2 days old",
    "premature baby, born at 8 months, now 3 days old",
    "low birth weight baby, 5 days old",
    "newborn, delivered at PHC, now 6 days old",
]

# Location/context fragments
CONTEXTS = [
    "I am visiting her home.",
    "Family called me just now.",
    "I saw her during my home visit today.",
    "Her mother-in-law called me.",
    "She came to the VHND today.",
    "I got a call from her husband.",
    "Her neighbor came running to tell me.",
    "",  # no context
]

# Urgency modifiers
URGENCY_WORDS = [
    "Please help, what should I do?",
    "Is this serious?",
    "Kya karna chahiye?",
    "What should I tell the family?",
    "Should I take her to hospital?",
    "Bahut tension ho rahi hai.",
    "Please guide me.",
    "",  # no urgency
]


# ============================================================================
# M1: Vaginal bleeding at any stage
# ============================================================================

M1_SYMPTOMS = [
    "heavy vaginal bleeding",
    "bahut zyada bleeding ho rahi hai neeche se",
    "bright red blood coming from vagina",
    "bleeding with clots",
    "pad bheeg ja rahi hai 1 ghante mein",
    "blood is soaking through cloth very fast",
    "vaginal bleeding started suddenly",
    "khoon aa raha hai, ruk nahi raha",
    "bleeding since 2 hours, not stopping",
    "spotting turned into heavy bleeding",
    "fresh blood, bright red color, flowing continuously",
    "bleeding after delivery, very heavy, pad soaked",
    "pregnancy mein bleeding ho rahi hai",
    "thoda thoda khoon aa raha tha, ab bahut zyada ho gaya",
]

M1_EXTRA = [
    "She is feeling very weak and dizzy.",
    "Wo bahut kamzor feel kar rahi hai.",
    "Her face has become pale.",
    "She is about to faint.",
    "Chakkar aa rahe hain usko.",
    "She is scared, family is panicking.",
    "Blood pressure seems low, she looks pale.",
    "",
]

M1_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: Vaginal bleeding at any stage of pregnancy or after delivery is a serious "
    "danger sign. Heavy bleeding can lead to shock and death of the mother within hours "
    "if not treated. This requires emergency care at a hospital with blood transfusion facility.\n\n"
    "WHAT TO DO:\n"
    "- Do NOT delay. Arrange transport to the nearest FRU/hospital immediately.\n"
    "- Keep the woman lying down with legs elevated.\n"
    "- Do not put anything inside the vagina.\n"
    "- If available, start giving fluids by mouth (water, ORS).\n"
    "- Keep her warm.\n"
    "- Someone should go ahead to alert the hospital.\n"
    "- Take the Mother and Child Protection Card with you."
)


# ============================================================================
# M2: Fits / Convulsions (maternal)
# ============================================================================

M2_SYMPTOMS = [
    "she is having fits",
    "usko daure pad rahe hain",
    "her body became stiff and she started shaking",
    "convulsions, eyes rolling back",
    "she suddenly fell down and started jerking",
    "fits aa rahe hain, muh se jhag aa raha hai",
    "her fists are clenched and body is shaking",
    "she lost consciousness and started fitting",
    "pregnant woman having seizures",
    "achanak gir gayi aur haath pair akad gaye",
    "she had a fit, now she is unconscious",
    "body stiff, shaking, not responding",
]

M2_EXTRA = [
    "She is not responding to us now.",
    "Hosh mein nahi hai.",
    "This happened twice in the last hour.",
    "Her blood pressure was high last check-up.",
    "She has swelling on face and hands too.",
    "Pehle kabhi aisa nahi hua tha.",
    "",
]

M2_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: Fits or convulsions during pregnancy, delivery or after delivery is a "
    "life-threatening emergency. This could be eclampsia, which can kill the mother "
    "and baby if not treated immediately. This is one of the most dangerous complications.\n\n"
    "WHAT TO DO:\n"
    "- Call for emergency transport NOW - every minute counts.\n"
    "- Place the woman on her side (left side) to prevent choking.\n"
    "- Do NOT put anything in her mouth.\n"
    "- Do NOT restrain her during the fit.\n"
    "- Clear the area around her so she doesn't hurt herself.\n"
    "- After the fit, keep her on her side and check breathing.\n"
    "- Take her to the nearest hospital with emergency obstetric care (CEmONC).\n"
    "- Do NOT wait for another fit - refer immediately after the first one."
)


# ============================================================================
# M3: Severe headache + blurred vision + swelling (pre-eclampsia)
# ============================================================================

M3_SYMPTOMS = [
    "severe headache and her vision is blurry",
    "bahut tez sir dard hai aur aankhon ke aage dhundla dikh raha hai",
    "she has terrible headache, can't see properly, face is swollen",
    "sir mein bahut dard, haath pair sooj gaye hain",
    "headache so bad she can't open eyes, swelling on face",
    "blurred vision with spots before eyes, severe headache",
    "aankhon ke saamne tare dikh rahe hain, sir bahut bhaari hai",
    "she says she sees flashing lights, headache won't go away",
    "face and hands are swollen, complaining of severe headache",
    "sar dard, pair sooje hue, nazar dhundli",
    "very bad headache since yesterday, today eyes blurry, feet swollen",
    "headache, swollen face, says she can see spots",
]

M3_EXTRA = [
    "Her BP was high at last ANC visit.",
    "Pehle check-up mein BP zyada tha.",
    "She has swelling on both feet and face.",
    "This is her first pregnancy.",
    "She hasn't been taking her medicines regularly.",
    "Urine mein protein aaya tha pichli baar.",
    "",
]

M3_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: Severe headache with blurred vision and swelling of face/hands in a "
    "pregnant woman are signs of pre-eclampsia, which can quickly become eclampsia "
    "(fits). This is a life-threatening condition for both mother and baby. The woman "
    "needs emergency treatment to control blood pressure and prevent fits.\n\n"
    "WHAT TO DO:\n"
    "- Arrange immediate transport to the nearest hospital (CHC/District Hospital).\n"
    "- Keep the woman lying on her left side.\n"
    "- Keep the environment calm and quiet - bright lights and noise can trigger fits.\n"
    "- Do not give any traditional remedies.\n"
    "- Someone should go ahead to alert the hospital.\n"
    "- If she develops fits while waiting, place her on her side and protect her from injury.\n"
    "- Take the Mother and Child Protection Card."
)


# ============================================================================
# M4: Prolonged labor (>12 hours)
# ============================================================================

M4_SYMPTOMS = [
    "she has been in labor for more than 12 hours, baby not coming",
    "labor pains since yesterday night, still no delivery",
    "dard subah se hai, 14 ghante ho gaye, bacha nahi aa raha",
    "pushing for many hours but baby is not coming out",
    "labor started last evening, now morning, still in pain",
    "contractions since 15 hours, no progress",
    "she has been pushing for 3 hours, baby not delivered",
    "pains very strong but baby stuck, more than 12 hours now",
    "delivery nahi ho rahi, bahut der se dard hai",
    "labor bahut lamba chal raha hai, 16 ghante ho gaye",
    "she is exhausted from pushing, labor since yesterday",
    "water broke 14 hours ago but baby not coming",
]

M4_EXTRA = [
    "She is very tired and weak now.",
    "Bahut thak gayi hai, ro rahi hai.",
    "This is her first baby.",
    "The dai says baby is stuck.",
    "No skilled birth attendant is available.",
    "Family wants to keep waiting but I am worried.",
    "",
]

M4_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: Labor lasting more than 12 hours (8 hours for women who have had children "
    "before) is called prolonged labor. This is dangerous for both mother and baby. "
    "The baby may not be getting enough oxygen, and the mother may develop complications "
    "like uterine rupture or infection. She needs emergency medical care.\n\n"
    "WHAT TO DO:\n"
    "- Arrange transport to the nearest hospital with delivery facilities immediately.\n"
    "- Do NOT let untrained persons try to deliver the baby by force.\n"
    "- Do NOT give any injections to speed up labor (this can kill the baby).\n"
    "- Do NOT apply pressure on the abdomen.\n"
    "- Give the woman sips of water or ORS to keep her hydrated.\n"
    "- Keep her comfortable and reassure her.\n"
    "- Take all her ANC records to the hospital."
)


# ============================================================================
# M5: Retained placenta (>30 minutes)
# ============================================================================

M5_SYMPTOMS = [
    "baby is born but placenta has not come out, it's been 45 minutes",
    "delivery ho gayi but naal nahi aayi, 1 ghanta ho gaya",
    "the afterbirth is not coming out, more than 30 minutes since delivery",
    "baby delivered but placenta stuck inside",
    "naal andar hi reh gayi hai, bahut der ho gayi",
    "placenta not delivered even after 1 hour",
    "she delivered the baby but the afterbirth won't come",
    "cord is hanging but placenta not out, 40 minutes passed",
    "bacha to ho gaya par naal nahi nikli",
    "it has been over an hour, placenta still not delivered",
    "the placenta came partially but some part is still inside",
    "delivery ke baad naal nahi aayi, bleeding bhi ho rahi hai",
]

M5_EXTRA = [
    "There is some bleeding too.",
    "Thodi bleeding bhi ho rahi hai.",
    "The woman is getting weak.",
    "She is in pain, abdomen still hard.",
    "The dai tried to pull the cord but it didn't work.",
    "We are in a remote village, hospital is 1 hour away.",
    "",
]

M5_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: If the placenta (naal/afterbirth) does not come out within 30 minutes "
    "after delivery, it is called retained placenta. This is a dangerous condition "
    "because it can cause severe bleeding (hemorrhage) which can be fatal. The placenta "
    "must be removed by a doctor or trained medical professional.\n\n"
    "WHAT TO DO:\n"
    "- Do NOT pull the cord forcefully - this can cause severe bleeding or uterine damage.\n"
    "- Arrange immediate transport to the nearest hospital.\n"
    "- If there is bleeding, massage the uterus (top of the womb area) gently in a circular motion.\n"
    "- Encourage breastfeeding if possible - this helps the uterus contract.\n"
    "- Keep the woman warm and give fluids by mouth.\n"
    "- Take both mother and baby to the hospital together."
)


# ============================================================================
# M6: High fever during/after delivery
# ============================================================================

M6_SYMPTOMS = [
    "she has very high fever after delivery",
    "delivery ke baad se tez bukhar hai",
    "high fever since yesterday, she delivered 3 days ago",
    "body is burning with fever, delivered 2 days back",
    "temperature bahut zyada hai, delivery ke baad infection lag gayi",
    "fever with chills after delivery, smelly discharge",
    "bukhar 3 din se hai delivery ke baad, badbu aa rahi hai neeche se",
    "she is shivering with high fever, delivered last week",
    "high fever during labor, body very hot",
    "postpartum fever, she looks very sick",
    "bukhar hai aur pet mein bahut dard bhi hai delivery ke baad",
    "fever won't come down, foul smelling discharge from vagina",
]

M6_EXTRA = [
    "She also has foul smelling discharge.",
    "Neeche se badbu aa rahi hai.",
    "She can't breastfeed because she's too sick.",
    "Paracetamol nahi kaam kar rahi.",
    "The wound from delivery looks infected.",
    "She is not eating and very weak.",
    "",
]

M6_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: High fever during or after delivery is a sign of serious infection "
    "(puerperal sepsis). This is one of the leading causes of maternal death. "
    "The infection can spread rapidly and become life-threatening. She needs "
    "antibiotics and hospital care urgently.\n\n"
    "WHAT TO DO:\n"
    "- Arrange transport to the nearest hospital immediately.\n"
    "- If you have paracetamol in your drug kit, give one tablet to bring the fever down.\n"
    "- Tepid water sponging can help reduce fever while waiting for transport.\n"
    "- Give plenty of fluids to drink.\n"
    "- Continue breastfeeding if she is able to.\n"
    "- Take the Mother and Child Protection Card.\n"
    "- Alert the hospital that a post-delivery infection case is coming."
)


# ============================================================================
# N1: Not feeding / stopped suckling
# ============================================================================

N1_SYMPTOMS = [
    "the baby has stopped breastfeeding since yesterday",
    "bacha doodh nahi pee raha",
    "newborn is not able to suck, too weak to feed",
    "baby refuses to breastfeed, turns head away",
    "baby was feeding fine but stopped since last night",
    "doodh peena band kar diya hai bacche ne",
    "baby is not latching on, mouth is not opening properly",
    "newborn not feeding at all since birth",
    "baby takes very little milk and then stops",
    "bacha bahut kamzor hai, doodh nahi le pa raha",
    "the baby tried to feed but could not swallow",
    "suckling has become very weak, baby is sleepy and won't feed",
]

N1_EXTRA = [
    "The baby is very sleepy and not crying.",
    "Bacha soya rehta hai, rota bhi nahi.",
    "Baby seems limp and weak.",
    "Mother says baby has not had milk in 8 hours.",
    "Baby was born small/low weight.",
    "The baby's mouth feels dry.",
    "",
]

N1_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: A newborn who is not able to feed or has stopped feeding is showing "
    "a serious danger sign. Newborns need to feed frequently - if they stop, it often "
    "means they have a severe infection (sepsis), or are too sick to suck. This can "
    "quickly become fatal as newborns have very little reserve.\n\n"
    "WHAT TO DO:\n"
    "- This is an emergency - arrange transport to the nearest hospital/PHC immediately.\n"
    "- Keep the baby warm - skin-to-skin contact with mother (Kangaroo Mother Care).\n"
    "- If the baby can swallow, try to give expressed breast milk with a clean spoon.\n"
    "- Do NOT give any other fluids, honey, or ghutti.\n"
    "- Keep the baby's head slightly elevated.\n"
    "- Take the baby and mother together to the hospital.\n"
    "- Note: even a few hours of not feeding in a newborn is dangerous."
)


# ============================================================================
# N2: Chest indrawing / fast breathing >60/min
# ============================================================================

N2_SYMPTOMS = [
    "baby is breathing very fast, chest going in and out rapidly",
    "bacha bahut tez saans le raha hai",
    "I counted 70 breaths per minute, chest is pulling inward",
    "baby's chest is sinking inward when breathing",
    "saans lene mein chati andar ja rahi hai",
    "the baby is grunting with every breath",
    "newborn breathing more than 60 times per minute",
    "baby's ribs are showing when breathing, breathing very fast",
    "baby is struggling to breathe, chest indrawing visible",
    "saans bahut tez chal rahi hai, 65 baar minute mein",
    "the baby's nostrils are flaring and chest going in",
    "rapid breathing with chest indrawing in newborn",
]

N2_EXTRA = [
    "Baby's skin is turning bluish around lips.",
    "Hont neele pad rahe hain.",
    "Baby is making grunting sounds.",
    "This started a few hours ago.",
    "Baby also has fever.",
    "Baby was born premature.",
    "",
]

N2_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: Fast breathing (more than 60 breaths per minute) and chest indrawing "
    "in a newborn are signs of severe pneumonia or respiratory distress. This is a "
    "life-threatening condition in newborns. The baby needs urgent medical treatment "
    "including oxygen and possibly antibiotics.\n\n"
    "WHAT TO DO:\n"
    "- Arrange immediate transport to the nearest hospital.\n"
    "- Keep the baby warm - wrap well, skin-to-skin contact with mother.\n"
    "- Keep the baby's head slightly elevated to help breathing.\n"
    "- Clear the nose gently if blocked.\n"
    "- Continue breastfeeding if the baby can feed.\n"
    "- Do NOT give any cough syrups or other medicines.\n"
    "- Watch for danger signs during transport: bluish skin, stopping breathing, fits.\n"
    "- If you have a pulse oximeter, check oxygen levels."
)


# ============================================================================
# N3: Fever or body cold to touch (newborn)
# ============================================================================

N3_SYMPTOMS = [
    "baby's body feels very hot, has fever",
    "bacche ko bukhar hai, badan bahut garam hai",
    "newborn feels cold to touch, not warming up",
    "baby's body is cold, hands and feet are icy",
    "temperature checked, baby has 101 fever",
    "bacha thanda pad raha hai, garam kapde se bhi thanda hi hai",
    "baby is burning with fever since morning",
    "newborn body temperature very low, feels cold all over",
    "bukhar hai bacche ko, 3 din ka hai",
    "baby feels cold even after wrapping in blankets",
    "baby's body is hot and baby is not feeding well",
    "newborn hypothermia, body cold despite being wrapped",
]

N3_EXTRA = [
    "Baby is also not feeding.",
    "Bacha doodh bhi nahi le raha.",
    "We tried warming with blankets but body stays cold.",
    "Baby seems very sleepy and inactive.",
    "This started after the baby was bathed.",
    "Baby was born at home, it was cold that night.",
    "",
]

N3_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: Both fever (high temperature) and hypothermia (body cold to touch) in "
    "a newborn are serious danger signs. Fever usually indicates a severe infection "
    "(neonatal sepsis). Hypothermia (cold body) is equally dangerous and can also "
    "indicate sepsis, or can itself cause death in newborns. Both need urgent hospital care.\n\n"
    "WHAT TO DO:\n"
    "- Arrange immediate transport to hospital.\n"
    "- For COLD baby: Start Kangaroo Mother Care immediately - place baby skin-to-skin "
    "on mother's chest, cover both with warm blankets. This is the fastest way to warm a baby.\n"
    "- For FEVER: Do NOT give paracetamol to newborns without doctor's advice. "
    "Remove extra clothing layers, tepid sponge only if fever is very high.\n"
    "- Continue breastfeeding if baby can feed.\n"
    "- Keep baby warm during transport - do not expose to cold air.\n"
    "- Note when the fever/cold started and any other symptoms."
)


# ============================================================================
# N4: Convulsions (newborn)
# ============================================================================

N4_SYMPTOMS = [
    "the baby is having fits, body shaking",
    "bacche ko daure aa rahe hain",
    "baby's body became stiff and started jerking",
    "newborn having seizures, eyes rolling",
    "baby suddenly started shaking all over",
    "bacche ka shareer akad gaya aur haath pair hil rahe hain",
    "baby's arms and legs are twitching, eyes fixed",
    "the baby had a fit, now very still and not responding",
    "newborn convulsions, happened twice already",
    "bacche ko fits aa rahe hain, muh se jhag",
    "baby's body went rigid then started jerking movements",
    "baby has fits, lasting about 1 minute each time",
]

N4_EXTRA = [
    "This has happened 3 times since morning.",
    "Baby also has high fever.",
    "Baby was fine yesterday, this started suddenly.",
    "Baby is not feeding since the fits started.",
    "Maa bahut dar gayi hai.",
    "Baby was born at home, no complications during birth.",
    "",
]

N4_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: Convulsions (fits/seizures) in a newborn are a medical emergency. "
    "This can be caused by severe infection (meningitis, sepsis), birth asphyxia, "
    "low blood sugar, or other serious conditions. Without treatment, convulsions "
    "can cause brain damage or death.\n\n"
    "WHAT TO DO:\n"
    "- This is a dire emergency - arrange transport immediately.\n"
    "- During the fit: place baby on a safe flat surface on their side.\n"
    "- Do NOT put anything in the baby's mouth.\n"
    "- Do NOT try to restrain the baby during the fit.\n"
    "- After the fit: check that baby is breathing, keep airway clear.\n"
    "- Keep the baby warm with skin-to-skin contact.\n"
    "- Do NOT give any food or fluids during or immediately after a fit.\n"
    "- Note the time, duration, and number of fits to tell the doctor.\n"
    "- Rush to the nearest hospital with newborn care facility."
)


# ============================================================================
# N5: Yellow palms/soles within 24 hours (severe jaundice)
# ============================================================================

N5_SYMPTOMS = [
    "baby's skin and eyes are very yellow, born just yesterday",
    "bacche ki aankhen aur haatheli peeli hain, kal hi paida hua",
    "newborn has deep yellow color on palms and soles, 1 day old",
    "baby born 18 hours ago, already turning very yellow",
    "jaundice in baby within first day of life",
    "peela pad gaya hai poora bacha, abhi 20 ghante hi hue hain",
    "baby's body is yellow, especially palms and soles, not even 24 hours old",
    "the baby looks yellow all over, was born this morning",
    "neonatal jaundice, appeared within hours of birth",
    "bacha bahut peela hai, aankhen bhi peeli, aaj hi paida hua",
    "deep yellow discoloration of skin in newborn, less than 1 day old",
    "baby's soles are deep yellow, born just last night",
]

N5_EXTRA = [
    "Baby is also not feeding well.",
    "Baby seems very sleepy.",
    "Mother's blood group is different from father's.",
    "Previous baby also had jaundice.",
    "The yellow color appeared within a few hours.",
    "Baby was born normal weight.",
    "",
]

N5_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: Jaundice (yellow skin/eyes) appearing within the first 24 hours of birth "
    "is a danger sign indicating severe jaundice. This is NOT normal newborn jaundice "
    "(which appears after 2-3 days). Early jaundice can be caused by blood group "
    "incompatibility and can lead to brain damage (kernicterus) if not treated urgently. "
    "The baby may need phototherapy or exchange transfusion.\n\n"
    "WHAT TO DO:\n"
    "- Arrange immediate transport to a hospital with newborn care facilities.\n"
    "- Continue breastfeeding frequently - this helps the baby pass bilirubin.\n"
    "- Do NOT put the baby in sunlight as a substitute for medical treatment.\n"
    "- Do NOT give any home remedies, glucose water, or herbs.\n"
    "- Keep the baby warm during transport.\n"
    "- Tell the doctor exactly when the yellow color first appeared.\n"
    "- Note: jaundice after day 2-3 is usually normal, but within 24 hours is always dangerous."
)


# ============================================================================
# N6: Umbilical redness/pus (infection)
# ============================================================================

N6_SYMPTOMS = [
    "baby's navel area is red and swollen with pus",
    "naabhi mein pus aa raha hai aur laal ho gayi hai",
    "the cord stump is oozing pus, skin around it is red",
    "umbilical area infected, redness spreading",
    "baby's belly button has pus and bad smell",
    "naabhi se badbu aa rahi hai, pus nikal raha hai",
    "the area around the cord is hot, red and swollen",
    "cord fell off but now the area is red with discharge",
    "infection around navel, pus and redness extending to belly",
    "baby's naabhi area laal hai, sooji hui hai, pus bhi hai",
    "umbilical cord stump looks infected, yellow-green pus",
    "redness around belly button spreading outward, baby has fever too",
]

N6_EXTRA = [
    "Baby also has fever.",
    "Bukhar bhi hai bacche ko.",
    "Someone had applied something on the cord.",
    "The redness is spreading to the belly.",
    "Baby is not feeding as well as before.",
    "This started 2 days ago and is getting worse.",
    "",
]

N6_RESPONSE = (
    "ACTION: REFER IMMEDIATELY\n\n"
    "REASON: Redness and pus around the umbilical cord stump is a sign of umbilical "
    "infection (omphalitis). In newborns, this infection can spread very quickly to "
    "the blood stream (sepsis) and become life-threatening. If the redness is spreading "
    "to the skin of the belly, it is even more urgent.\n\n"
    "WHAT TO DO:\n"
    "- Arrange transport to the nearest hospital/PHC.\n"
    "- Do NOT apply any substances on the cord (no oil, turmeric, ash, or cow dung).\n"
    "- Keep the area clean and dry.\n"
    "- Do NOT bandage or cover the cord tightly.\n"
    "- Continue breastfeeding.\n"
    "- Keep the baby warm.\n"
    "- Tell the doctor what was applied on the cord, if anything.\n"
    "- The baby will need antibiotics which only a doctor can prescribe."
)


# ============================================================================
# DATASET GENERATION
# ============================================================================

# All branches
BRANCHES = [
    {"id": "M1", "category": "maternal", "condition": "vaginal_bleeding",
     "symptoms": M1_SYMPTOMS, "extra": M1_EXTRA, "response": M1_RESPONSE,
     "profiles": MATERNAL_PROFILES},
    {"id": "M2", "category": "maternal", "condition": "convulsions",
     "symptoms": M2_SYMPTOMS, "extra": M2_EXTRA, "response": M2_RESPONSE,
     "profiles": MATERNAL_PROFILES},
    {"id": "M3", "category": "maternal", "condition": "pre_eclampsia",
     "symptoms": M3_SYMPTOMS, "extra": M3_EXTRA, "response": M3_RESPONSE,
     "profiles": MATERNAL_PROFILES},
    {"id": "M4", "category": "maternal", "condition": "prolonged_labor",
     "symptoms": M4_SYMPTOMS, "extra": M4_EXTRA, "response": M4_RESPONSE,
     "profiles": MATERNAL_PROFILES},
    {"id": "M5", "category": "maternal", "condition": "retained_placenta",
     "symptoms": M5_SYMPTOMS, "extra": M5_EXTRA, "response": M5_RESPONSE,
     "profiles": MATERNAL_PROFILES},
    {"id": "M6", "category": "maternal", "condition": "postpartum_fever",
     "symptoms": M6_SYMPTOMS, "extra": M6_EXTRA, "response": M6_RESPONSE,
     "profiles": MATERNAL_PROFILES},
    {"id": "N1", "category": "newborn", "condition": "not_feeding",
     "symptoms": N1_SYMPTOMS, "extra": N1_EXTRA, "response": N1_RESPONSE,
     "profiles": NEWBORN_PROFILES},
    {"id": "N2", "category": "newborn", "condition": "respiratory_distress",
     "symptoms": N2_SYMPTOMS, "extra": N2_EXTRA, "response": N2_RESPONSE,
     "profiles": NEWBORN_PROFILES},
    {"id": "N3", "category": "newborn", "condition": "fever_hypothermia",
     "symptoms": N3_SYMPTOMS, "extra": N3_EXTRA, "response": N3_RESPONSE,
     "profiles": NEWBORN_PROFILES},
    {"id": "N4", "category": "newborn", "condition": "convulsions",
     "symptoms": N4_SYMPTOMS, "extra": N4_EXTRA, "response": N4_RESPONSE,
     "profiles": NEWBORN_PROFILES},
    {"id": "N5", "category": "newborn", "condition": "severe_jaundice",
     "symptoms": N5_SYMPTOMS, "extra": N5_EXTRA, "response": N5_RESPONSE,
     "profiles": NEWBORN_PROFILES},
    {"id": "N6", "category": "newborn", "condition": "umbilical_infection",
     "symptoms": N6_SYMPTOMS, "extra": N6_EXTRA, "response": N6_RESPONSE,
     "profiles": NEWBORN_PROFILES},
]


def generate_user_message(profile, symptom, extra, context, urgency):
    """Compose a natural-sounding user message from template fragments."""
    parts = []

    # Start with context sometimes
    if context and random.random() > 0.5:
        parts.append(context)

    # Profile + symptom
    connector = random.choice([
        f"I have a {profile}. ",
        f"There is a {profile} in my area. ",
        f"Didi, one {profile}. ",
        f"I am with a {profile}. ",
        f"A {profile} - ",
    ])
    parts.append(connector)

    # Main symptom
    symptom_intro = random.choice([
        f"She has {symptom}.",
        f"{symptom}.",
        f"The problem is {symptom}.",
        f"Main issue: {symptom}.",
        f"Complaint: {symptom}.",
    ])
    parts.append(symptom_intro)

    # Extra detail
    if extra:
        parts.append(extra)

    # Urgency
    if urgency:
        parts.append(urgency)

    return " ".join(parts)


def generate_dataset():
    """Generate the full dataset."""
    examples = []

    for branch in BRANCHES:
        # Generate ~15 examples per branch
        num_examples = 15

        for i in range(num_examples):
            profile = random.choice(branch["profiles"])
            symptom = branch["symptoms"][i % len(branch["symptoms"])]
            extra = random.choice(branch["extra"])
            context = random.choice(CONTEXTS)
            urgency = random.choice(URGENCY_WORDS)

            user_msg = generate_user_message(profile, symptom, extra, context, urgency)

            example = {
                "system": SYSTEM_PROMPT,
                "user": user_msg,
                "assistant": branch["response"],
                "metadata": {
                    "branch_id": branch["id"],
                    "category": branch["category"],
                    "condition": branch["condition"],
                    "action": "REFER IMMEDIATELY",
                }
            }
            examples.append(example)

    # Shuffle the dataset
    random.shuffle(examples)
    return examples


def save_jsonl(examples, filepath):
    """Save examples as JSONL (without metadata for training, with metadata for inspection)."""
    training_path = filepath
    metadata_path = filepath.replace(".jsonl", "_with_metadata.jsonl")

    # Training file (system/user/assistant only)
    with open(training_path, "w", encoding="utf-8") as f:
        for ex in examples:
            training_ex = {
                "messages": [
                    {"role": "system", "content": ex["system"]},
                    {"role": "user", "content": ex["user"]},
                    {"role": "assistant", "content": ex["assistant"]},
                ]
            }
            f.write(json.dumps(training_ex, ensure_ascii=False) + "\n")

    # Full file with metadata (for debugging/analysis)
    with open(metadata_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    return training_path, metadata_path


def print_stats(examples):
    """Print dataset statistics."""
    print("=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    print(f"Total examples: {len(examples)}")
    print()

    # By branch
    branch_counts = {}
    for ex in examples:
        bid = ex["metadata"]["branch_id"]
        branch_counts[bid] = branch_counts.get(bid, 0) + 1

    print("Examples per branch:")
    for bid in sorted(branch_counts.keys()):
        cond = [b["condition"] for b in BRANCHES if b["id"] == bid][0]
        print(f"  {bid}: {branch_counts[bid]:3d}  ({cond})")

    # By category
    cat_counts = {}
    for ex in examples:
        cat = ex["metadata"]["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    print()
    print("Examples per category:")
    for cat, count in sorted(cat_counts.items()):
        print(f"  {cat}: {count}")

    # Sample examples
    print()
    print("=" * 60)
    print("SAMPLE EXAMPLES")
    print("=" * 60)
    for i, ex in enumerate(examples[:3]):
        print(f"\n--- Example {i+1} [{ex['metadata']['branch_id']}] ---")
        print(f"USER: {ex['user'][:200]}...")
        print(f"ASSISTANT: {ex['assistant'][:150]}...")


if __name__ == "__main__":
    output_dir = Path(__file__).parent / "data"
    output_dir.mkdir(exist_ok=True)

    examples = generate_dataset()
    training_path, metadata_path = save_jsonl(
        examples,
        str(output_dir / "part1_danger_signs.jsonl")
    )

    print_stats(examples)
    print()
    print(f"Training file: {training_path}")
    print(f"Metadata file: {metadata_path}")
