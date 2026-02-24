### Project name
ASHA Danger Sign Recognition Engine: MedGemma for Last-Mile Triage

### Your team
- Ajinkya Kolhe — CTO, Purnamedha.ai; GenAI trainer and AI product builder focused on practical, local-language AI solutions for India.
- Role: problem framing, clinical data structuring, MedGemma fine-tuning, evaluation planning, and submission development.

### Problem statement
A large share of maternal and neonatal mortality is linked to delayed danger-sign recognition and delayed referral. ASHA workers are the first point of care, but real-world triage is difficult: symptoms are described in mixed Hindi/regional language, families may resist referral, and decisions are made under time pressure.

This project addresses that gap by converting symptom descriptions into rapid, actionable triage.

Scale and potential impact (simple estimate): India has about 1 million ASHA workers and about 24–25 million births each year. This means ASHAs collectively handle around 24–25 million mother cases and 24–25 million newborn cases every year. India also sees roughly 23,000 maternal deaths and 465,000 newborn deaths annually. If this tool improves timely referral in even a part of delayed-recognition cases (example assumptions: 20% relevant cases, 70% adoption, 25% improvement), the potential impact is around 17,000 lives per year (range ~10,000–24,000). This is a modeled estimate, not a measured result.

### Overall solution:
We fine-tuned **MedGemma-4B-IT** into a focused ASHA triage assistant.

Input: free-text symptom description (Hindi/regional + English mix)
Output:
- `REFER NOW` / `Monitor` / `Treat at home`
- Brief clinical reason
- Immediate next steps

Why MedGemma (HAI-DEF):
- Medical pretraining improves reliability for health-specific reasoning.
- 4B scale is practical for low-resource/offline deployment.
- Parameter-efficient tuning enables fast adaptation to ASHA protocol logic.

### Technical details
- **Model:** MedGemma-4B-IT
- **Fine-tuning:** QLoRA SFT (4-bit NF4, LoRA r=16, all-linear)
- **Training data:** ASHA Modules 2, 6, 7 converted into 12 danger-sign categories; 180 bilingual triage examples
- **Hardware:** Kaggle T4 (16GB)
- **Artifacts/code:**
  - Data generation: `generate_dataset_part1.py`, `generate_dataset_v2.py`
  - Fine-tuning: `finetune_medgemma_danger_signs.py`, `fine_tune_with_hugging_face.py`

Feasibility and product path:
- Quantized base model + LoRA adapter supports offline-first mobile deployment.
- Can integrate into existing ASHA smartphone workflows.
- Voice-to-text front-end can reduce typing burden in field settings.

Validation plan:
- Held-out triage scenario testing
- Clinical review with supervisors/medical officers
- Metrics: referral sensitivity, false reassurance rate, and time-to-referral improvement
