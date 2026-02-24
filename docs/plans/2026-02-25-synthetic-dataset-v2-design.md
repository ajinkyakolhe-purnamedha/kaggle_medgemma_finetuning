# Synthetic Dataset v2 Design

## Goal
Generate ~500 Q&A examples for Part 1 (12 danger sign conditions: M1-M6 maternal, N1-N6 newborn), grounded in ASHA training Books 2, 6, 7.

## Approach: Per-Condition Deep Dive (Approach C)
For each condition, feed Claude all relevant book sections and generate ~40 diverse Q&A pairs.

## Q&A Types Per Condition (~40 each)
- **Clinical scenario** (~15): Realistic patient presentations → structured ACTION/REASON/WHAT TO DO response
- **Knowledge/comprehension** (~15): "Why is X dangerous?", "What are signs of Y?" → clear explanation
- **Procedural** (~10): "How do I do X?" → step-by-step instructions

## Response Format
- Clinical scenarios: ACTION / REASON / WHAT TO DO (structured)
- Knowledge questions: Natural explanations in simple language
- Procedural questions: Step-by-step instructions

## Language
English only (for now).

## Conditions and Book Sources

### Maternal (M1-M6)
| ID | Condition | Book 6 Lines | Book 2 Lines | Book 7 Lines |
|----|-----------|-------------|-------------|-------------|
| M1 | Vaginal bleeding | 1059-1064, 1200, 1425-1435 | 327, 451-452, 550 | 1276 |
| M2 | Fits/convulsions | 1082-1085, 1441-1444 | 455, 593 | - |
| M3 | Pre-eclampsia (headache+vision+swelling) | 1069-1072, 1080-1081, 1441-1444 | 454 | 1369-1370 |
| M4 | Prolonged labor | 1205-1206, 1282-1295 | 456 | - |
| M5 | Retained placenta | 1209, 1323-1326, 1341, 1362-1363 | 460 | - |
| M6 | Postpartum fever/sepsis | 1436-1440 | 550-553 | - |

### Newborn (N1-N6)
| ID | Condition | Book 6 Lines | Book 2 Lines | Book 7 Lines |
|----|-----------|-------------|-------------|-------------|
| N1 | Not feeding/stopped suckling | 1633, 1793, 1814, 1939, 2044 | 585 | 1804-1805, 1836-1842, 1878 |
| N2 | Chest indrawing/fast breathing | 2711 | 552, 588 | 1062-1071, 1097-1110, 1998 |
| N3 | Fever or hypothermia | 2019-2147 | 596 | 1812, 1829, 2000, 2022-2023 |
| N4 | Convulsions (newborn) | - | 593, 903 | 2021, 1882 |
| N5 | Severe jaundice (<24hrs) | 1631, 2681-2682 | 595 | 2019, 2570-2581 |
| N6 | Umbilical infection | 1647, 1739-1743 | 508, 612 | 1992, 2638, 2664 |

## Implementation
Single Python script (`generate_dataset_v2.py`) that:
1. Reads relevant sections from markdown files
2. Calls Claude API per condition with those sections
3. Parses generated Q&A pairs
4. Outputs JSONL in HF chat format

## Output
`data/part1_danger_signs_v2.jsonl` — ~500 examples in same format as v1.
