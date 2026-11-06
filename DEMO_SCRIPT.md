# QatarOne 2-minute hackathon demonstration outline

1. **0:00–0:20 — Problem.** Qatar residents use multiple official systems (MOI National Address, Kahramaa, PHCC). One life event like moving requires figuring out which services apply.
2. **0:20–0:35 — User question.** “I'm moving into a rented apartment in Lusail. What should I update?”
3. **0:35–1:00 — Contextual follow-ups.** The assistant asks whether the tenancy is authenticated, then whether utilities are arranged. Answer “No” and “No”.
4. **1:00–1:25 — Personalized workflow.** Show MOI National Address, Kahramaa and optional PHCC steps, each with official sources, and highlight the lease-related conditional guidance.
5. **1:25–1:45 — Second scenario.** Ask for a new PHCC health card. Show the eligibility follow-up and current official link.
6. **1:45–2:00 — Technical advantage.** Hugging Face inference extracts bilingual intent; curated agency records + deterministic rules prevent invented procedure claims. Show live-HF status (must be connected).
7. **2:00–2:15 — Limitations.** Unofficial guidance, no live login, no transaction submission, no personal IDs collected.

IMPORTANT: Use actual app output and correct documented sources, never hardcoded demo responses or simulated AI while implying live inference.
