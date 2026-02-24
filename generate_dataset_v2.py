"""
Generate synthetic training dataset v2 for ASHA Danger Sign Recognition Engine.
Part 1: Maternal danger signs (M1-M6) + Newborn danger signs (N1-N6)

Approach: Per-condition deep dive — feed relevant book sections to Claude,
generate ~40 diverse Q&A pairs per condition grounded in the source material.

Output: JSONL file with {messages: [{role, content}]} format for MedGemma fine-tuning.

Usage:
    export ANTHROPIC_API_KEY=your_key
    python generate_dataset_v2.py
"""

import json
import time
import re
from pathlib import Path
from anthropic import Anthropic

# ============================================================================
# CONFIG
# ============================================================================

EXAMPLES_PER_CONDITION = 40
MODEL = "claude-sonnet-4-20250514"
OUTPUT_DIR = Path(__file__).parent / "data"
OUTPUT_FILE = OUTPUT_DIR / "part1_danger_signs_v2.jsonl"
TRAINING_MATERIALS_DIR = Path(__file__).parent / "training_materials"

SYSTEM_PROMPT = (
    "You are a clinical triage assistant for ASHA (Accredited Social Health Activist) "
    "workers in rural India. When an ASHA describes a patient's symptoms, respond with:\n"
    "1. ACTION: One of REFER IMMEDIATELY, REFER, MONITOR, or TREAT AT HOME\n"
    "2. REASON: Why this action is needed, based on ASHA training guidelines\n"
    "3. WHAT TO DO: Immediate steps while arranging referral or treatment\n\n"
    "For knowledge and procedural questions, respond with clear, simple explanations "
    "that an ASHA worker can understand and act on. Always prioritize patient safety — "
    "when in doubt, REFER."
)

# ============================================================================
# CONDITION DEFINITIONS WITH LINE RANGES TO EXTRACT FROM BOOKS
# ============================================================================

# Each condition maps to relevant line ranges in each book
CONDITIONS = [
    {
        "id": "M1",
        "name": "Vaginal bleeding",
        "category": "maternal",
        "description": "Vaginal bleeding at any stage of pregnancy or after delivery",
        "book_sections": {
            "book-no-6.md": [(1052, 1085), (1198, 1210), (1421, 1435)],
            "book-no-2.md": [(447, 462)],
        },
    },
    {
        "id": "M2",
        "name": "Fits/Convulsions (maternal)",
        "category": "maternal",
        "description": "Fits or convulsions during pregnancy, delivery or after delivery (eclampsia)",
        "book_sections": {
            "book-no-6.md": [(1052, 1085), (1198, 1210), (1441, 1444)],
            "book-no-2.md": [(447, 462)],
        },
    },
    {
        "id": "M3",
        "name": "Pre-eclampsia",
        "category": "maternal",
        "description": "Severe headache + blurred vision + swelling of face/hands (pre-eclampsia signs)",
        "book_sections": {
            "book-no-6.md": [(1052, 1085), (1198, 1210), (1441, 1444), (792, 800)],
            "book-no-2.md": [(447, 462)],
        },
    },
    {
        "id": "M4",
        "name": "Prolonged labor",
        "category": "maternal",
        "description": "Labor lasting more than 12 hours (8 hours for multigravida)",
        "book_sections": {
            "book-no-6.md": [(1198, 1210), (1282, 1330)],
            "book-no-2.md": [(447, 462), (470, 480)],
        },
    },
    {
        "id": "M5",
        "name": "Retained placenta",
        "category": "maternal",
        "description": "Placenta not delivered within 30 minutes after delivery",
        "book_sections": {
            "book-no-6.md": [(1198, 1210), (1320, 1365), (1507, 1510)],
            "book-no-2.md": [(447, 462)],
        },
    },
    {
        "id": "M6",
        "name": "Postpartum fever/infection",
        "category": "maternal",
        "description": "High fever during or after delivery, puerperal sepsis",
        "book_sections": {
            "book-no-6.md": [(1421, 1470)],
            "book-no-2.md": [(447, 462), (517, 555)],
        },
    },
    {
        "id": "N1",
        "name": "Not feeding/stopped suckling",
        "category": "newborn",
        "description": "Newborn unable to feed or stopped breastfeeding",
        "book_sections": {
            "book-no-6.md": [(1633, 1634), (1768, 1800), (1884, 1920), (1980, 1995), (2044, 2045)],
            "book-no-2.md": [(578, 600)],
            "book-no-7.md": [(1800, 1850), (1878, 1878), (1993, 2025)],
        },
    },
    {
        "id": "N2",
        "name": "Chest indrawing/fast breathing",
        "category": "newborn",
        "description": "Respiratory distress in newborn: chest indrawing, fast breathing >60/min",
        "book_sections": {
            "book-no-2.md": [(578, 600)],
            "book-no-7.md": [(1060, 1115), (1993, 2025)],
        },
    },
    {
        "id": "N3",
        "name": "Fever or hypothermia (newborn)",
        "category": "newborn",
        "description": "Newborn with fever (>99F) or hypothermia (cold to touch, <97F)",
        "book_sections": {
            "book-no-6.md": [(2019, 2148)],
            "book-no-2.md": [(578, 600)],
            "book-no-7.md": [(1810, 1830), (1993, 2025)],
        },
    },
    {
        "id": "N4",
        "name": "Convulsions (newborn)",
        "category": "newborn",
        "description": "Fits or seizures in a newborn baby",
        "book_sections": {
            "book-no-2.md": [(578, 600)],
            "book-no-7.md": [(1860, 1945), (1993, 2025)],
        },
    },
    {
        "id": "N5",
        "name": "Severe jaundice (<24 hours)",
        "category": "newborn",
        "description": "Yellow skin/eyes/palms appearing within first 24 hours of birth",
        "book_sections": {
            "book-no-6.md": [(1628, 1632)],
            "book-no-2.md": [(578, 600)],
            "book-no-7.md": [(2014, 2025), (2570, 2582)],
        },
    },
    {
        "id": "N6",
        "name": "Umbilical cord infection",
        "category": "newborn",
        "description": "Redness, pus, or foul smell around the umbilical cord stump",
        "book_sections": {
            "book-no-6.md": [(1647, 1648), (1739, 1755)],
            "book-no-2.md": [(505, 515), (578, 600)],
            "book-no-7.md": [(1987, 2025), (2596, 2670)],
        },
    },
]


def read_book_lines(book_filename):
    """Read a book markdown file and return lines as a list (1-indexed)."""
    filepath = TRAINING_MATERIALS_DIR / book_filename
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()
    return lines


def extract_sections(book_lines, line_ranges):
    """Extract specified line ranges from book content. Line numbers are 1-indexed."""
    sections = []
    for start, end in line_ranges:
        # Convert to 0-indexed
        chunk = book_lines[start - 1 : end]
        sections.append("".join(chunk).strip())
    return "\n\n---\n\n".join(sections)


def build_context_for_condition(condition):
    """Build the full book context string for a condition."""
    book_cache = {}
    parts = []

    for book_file, ranges in condition["book_sections"].items():
        if book_file not in book_cache:
            book_cache[book_file] = read_book_lines(book_file)
        extracted = extract_sections(book_cache[book_file], ranges)
        if extracted.strip():
            parts.append(f"### From {book_file}\n\n{extracted}")

    return "\n\n" + "\n\n".join(parts)


def build_generation_prompt(condition, book_context):
    """Build the prompt for Claude to generate Q&A pairs for one condition."""
    return f"""You are generating a training dataset for an AI assistant that helps ASHA (Accredited Social Health Activist) workers in rural India with clinical triage decisions.

## Condition: {condition['id']} - {condition['name']}
**Description:** {condition['description']}
**Category:** {condition['category']}

## Source Material from ASHA Training Books
The following are excerpts from official ASHA training materials (Books 2, 6, 7) relevant to this condition:

{book_context}

## Task
Generate exactly {EXAMPLES_PER_CONDITION} question-answer pairs grounded in the above source material. The questions should be things an ASHA worker would realistically ask while studying or applying this material.

### Distribution:
- **15 clinical scenario questions**: Realistic patient presentations where an ASHA describes symptoms she's seeing. The answer should use the format:
  ACTION: [REFER IMMEDIATELY / REFER / MONITOR / TREAT AT HOME]
  REASON: [Why, based on ASHA guidelines]
  WHAT TO DO: [Immediate steps as bullet points]

- **15 knowledge/comprehension questions**: Questions about understanding the condition — "What are the signs of X?", "Why is X dangerous?", "What causes X?", "How do I recognize X?". Answers should be clear explanations in simple language.

- **10 procedural questions**: Questions about what to do — "How should I position the patient?", "What should I check during my home visit?", "What should I NOT do?". Answers should be step-by-step instructions.

### Requirements:
- All answers MUST be grounded in the source material above. Do not invent medical facts.
- Use simple, clear English that an ASHA worker would understand.
- Vary the questions — don't repeat the same question with minor wording changes.
- Clinical scenarios should vary in severity, presentation, and context (home visit, phone call, VHND, etc.).
- Include questions about what NOT to do (common mistakes, harmful practices).

### Output Format
Output ONLY a JSON array. Each element should be an object with exactly these fields:
- "type": one of "clinical_scenario", "knowledge", "procedural"
- "user": the question (what the ASHA asks)
- "assistant": the answer

Example format:
```json
[
  {{
    "type": "clinical_scenario",
    "user": "I am visiting a pregnant woman who...",
    "assistant": "ACTION: REFER IMMEDIATELY\\n\\nREASON: ...\\n\\nWHAT TO DO:\\n- Step 1\\n- Step 2"
  }},
  {{
    "type": "knowledge",
    "user": "What are the danger signs of...?",
    "assistant": "The danger signs include..."
  }}
]
```

Generate all {EXAMPLES_PER_CONDITION} pairs now. Output ONLY the JSON array, no other text."""


def parse_qa_pairs(response_text):
    """Parse the JSON array of Q&A pairs from Claude's response."""
    # Try to find JSON array in the response
    # Sometimes Claude wraps it in ```json ... ```
    text = response_text.strip()

    # Remove markdown code fences if present
    if text.startswith("```"):
        # Find the first newline after the opening fence
        first_newline = text.index("\n")
        # Find the last ```
        last_fence = text.rfind("```")
        if last_fence > first_newline:
            text = text[first_newline + 1 : last_fence].strip()

    # Find the JSON array
    bracket_start = text.find("[")
    bracket_end = text.rfind("]")
    if bracket_start == -1 or bracket_end == -1:
        raise ValueError("Could not find JSON array in response")

    json_str = text[bracket_start : bracket_end + 1]
    pairs = json.loads(json_str)

    # Validate structure
    for pair in pairs:
        if "user" not in pair or "assistant" not in pair:
            raise ValueError(f"Missing 'user' or 'assistant' in pair: {pair}")

    return pairs


def generate_for_condition(client, condition):
    """Generate Q&A pairs for a single condition using Claude API."""
    book_context = build_context_for_condition(condition)
    prompt = build_generation_prompt(condition, book_context)

    print(f"  Generating {EXAMPLES_PER_CONDITION} pairs for {condition['id']}: {condition['name']}...")

    message = client.messages.create(
        model=MODEL,
        max_tokens=8192,
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = message.content[0].text
    pairs = parse_qa_pairs(response_text)
    print(f"  -> Got {len(pairs)} pairs")

    # Tag each pair with metadata
    for pair in pairs:
        pair["condition_id"] = condition["id"]
        pair["condition_name"] = condition["name"]
        pair["category"] = condition["category"]

    return pairs


def save_jsonl(all_pairs, filepath):
    """Save pairs as JSONL in HF chat format."""
    training_path = str(filepath)
    metadata_path = training_path.replace(".jsonl", "_with_metadata.jsonl")

    # Training file (messages only)
    with open(training_path, "w", encoding="utf-8") as f:
        for pair in all_pairs:
            record = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": pair["user"]},
                    {"role": "assistant", "content": pair["assistant"]},
                ]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Full file with metadata
    with open(metadata_path, "w", encoding="utf-8") as f:
        for pair in all_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    return training_path, metadata_path


def print_stats(all_pairs):
    """Print dataset statistics."""
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    print(f"Total examples: {len(all_pairs)}")

    # By condition
    by_condition = {}
    for p in all_pairs:
        cid = p["condition_id"]
        by_condition[cid] = by_condition.get(cid, 0) + 1

    print("\nExamples per condition:")
    for cid in sorted(by_condition.keys()):
        name = next(c["name"] for c in CONDITIONS if c["id"] == cid)
        print(f"  {cid}: {by_condition[cid]:3d}  ({name})")

    # By type
    by_type = {}
    for p in all_pairs:
        t = p.get("type", "unknown")
        by_type[t] = by_type.get(t, 0) + 1

    print("\nExamples per type:")
    for t, count in sorted(by_type.items()):
        print(f"  {t}: {count}")

    # By category
    by_cat = {}
    for p in all_pairs:
        cat = p["category"]
        by_cat[cat] = by_cat.get(cat, 0) + 1

    print("\nExamples per category:")
    for cat, count in sorted(by_cat.items()):
        print(f"  {cat}: {count}")

    # Sample
    print("\n" + "=" * 60)
    print("SAMPLE EXAMPLES")
    print("=" * 60)
    for i, pair in enumerate(all_pairs[:3]):
        print(f"\n--- Example {i+1} [{pair['condition_id']}] ({pair.get('type', '?')}) ---")
        print(f"USER: {pair['user'][:200]}...")
        print(f"ASSISTANT: {pair['assistant'][:200]}...")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    client = Anthropic()
    all_pairs = []

    print(f"Generating dataset for {len(CONDITIONS)} conditions, {EXAMPLES_PER_CONDITION} pairs each")
    print(f"Target: ~{len(CONDITIONS) * EXAMPLES_PER_CONDITION} examples\n")

    for i, condition in enumerate(CONDITIONS):
        print(f"[{i+1}/{len(CONDITIONS)}] {condition['id']}: {condition['name']}")

        try:
            pairs = generate_for_condition(client, condition)
            all_pairs.extend(pairs)
        except Exception as e:
            print(f"  ERROR: {e}")
            print(f"  Skipping {condition['id']}")
            continue

        # Rate limiting: small delay between API calls
        if i < len(CONDITIONS) - 1:
            time.sleep(1)

    # Save
    training_path, metadata_path = save_jsonl(all_pairs, OUTPUT_FILE)

    print_stats(all_pairs)
    print(f"\nTraining file: {training_path}")
    print(f"Metadata file: {metadata_path}")


if __name__ == "__main__":
    main()
