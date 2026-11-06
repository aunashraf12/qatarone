# Synthetic sample documents

Every file here is invented test data for the QatarOne document pipeline. No file describes a real person,
card, vehicle or contract. Upload them in the app to try extraction, review, form prefilling and readiness.

| File | What it exercises |
| --- | --- |
| `sample_qid_card.txt` | Clean QID, valid expiry |
| `sample_qid_card_expired.txt` | Expired QID: flags the date and reorders the plan |
| `sample_qid_card_ar.txt` | Arabic labels |
| `sample_passport.txt`, `sample_health_card.txt`, `sample_driving_license.txt` | Other identity documents |
| `sample_vehicle_registration.txt`, `sample_vehicle_insurance.txt` | Vehicle renewal readiness |
| `sample_lease_contract.txt` | Moving home (address prefill) |
| `sample_scan_without_fields.txt` | Unreadable/partial fields that must be flagged, not guessed |
| `sample_qid_card.pdf` | PDF with a text layer (two fields deliberately absent) |
