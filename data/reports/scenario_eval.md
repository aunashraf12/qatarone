# Scenario evaluation

Summary: {"scenarios": 10, "mean_recall@10_en": 0.6, "mean_recall@10_ar": 0.425, "mean_recall@5_with_intents": 0.975}

Discovery = expected services found in the top-10 multi-intent search results. Evidence columns show what the official sources publish; `unknown` means not published in the accessible source.

## s01_new_job_arrival: I moved to Qatar for a new job. What government registrations do I need?

Arabic: انتقلت إلى قطر لوظيفة جديدة، ما هي التسجيلات الحكومية التي أحتاجها؟

Discovery recall@10 from the raw message: EN 0.0 | AR 0.0; with LLM-style intents (issue residence permit for new employee; medical examination for residence permit; register national address; register KAHRAMAA electricity and water account): recall@5 0.75

| service | agency | verification | Metrash | fees | documents | eligibility | page |
|---|---|---|---|---|---|---|---|
| Request to Issue or Reactivate Residence Permit by Visa Number | Ministry of Interior | reviewed | explicitly_supported | known | unknown | unknown | https://hukoomi.gov.qa/en/services/request-to-issue-or-reactivate-residence-permit-by-visa-number |
| Medical Examination for Residence Permit | Ministry of Public Health | reviewed | not_stated | known | unknown | unknown | https://hukoomi.gov.qa/en/services/medical-examination-for-residence-permit |
| Request to Add or Update National Address for Individuals | Ministry of Interior | reviewed | explicitly_supported | not_applicable | unknown | unknown | https://hukoomi.gov.qa/en/services/request-to-add-or-update-national-address-for-individuals |
| Customers' Registration in KAHRAMAA Website | Qatar General Electricity and Water Corporation (KAHRAMAA) | reviewed | not_stated | not_applicable | unknown | unknown | https://hukoomi.gov.qa/en/services/customers-registration-in-kahramaa-website |

Journey: 11 nodes, 10 edges, 5 reviewed blocking edges, 5 advisory edges, 6 levels. Missing knowledge items: 10.

Notes: RP issuance is submitted by the employer/sponsor; medical exam + fingerprints are reviewed prerequisites. National address and KAHRAMAA registration are parallel, independent branches (no official evidence links them to the RP).

## s02_qid_expiry_and_dl_renewal: My QID expires soon and I want to renew my driving license.

Arabic: بطاقتي الشخصية بتنتهي قريب وأبي أجدد رخصة القيادة

Discovery recall@10 from the raw message: EN 1.0 | AR 0.5; with LLM-style intents (renew residence permit; renew driving license): recall@5 1.0

| service | agency | verification | Metrash | fees | documents | eligibility | page |
|---|---|---|---|---|---|---|---|
| Renew Residence Permit For Expatriates | Ministry of Interior | reviewed | explicitly_supported | known | unknown | unknown | https://hukoomi.gov.qa/en/services/renew-residence-permit-for-expatriates |
| Request to Renew Driving License | Ministry of Interior | reviewed | explicitly_supported | known | unknown | unknown | https://hukoomi.gov.qa/en/services/request-to-renew-driving-license |

Journey: 3 nodes, 1 edges, 0 reviewed blocking edges, 1 advisory edges, 2 levels. Missing knowledge items: 4.

Notes: No official text found that makes DL renewal depend on RP renewal; they are parallel. RP renewal window: 3 months before expiry; DL renewal window: within six months before expiry (timing constraints, not dependencies).

## s03_lusail_apartment: I rented a new apartment in Lusail. Which administrative services should I check?

Arabic: استأجرت شقة جديدة في لوسيل، ما الخدمات الإدارية التي يجب أن أتحقق منها؟

Discovery recall@10 from the raw message: EN 0.0 | AR 0.0; with LLM-style intents (register lease contract; update national address; activate KAHRAMAA account): recall@5 1.0

| service | agency | verification | Metrash | fees | documents | eligibility | page |
|---|---|---|---|---|---|---|---|
| Request Registration of Real Estate Lease Contracts | Ministry of Municipality | stale | not_stated | unknown | unknown | unknown | https://hukoomi.gov.qa/en/services/request-registration-of-real-estate-lease-contracts |
| Request to Add or Update National Address for Individuals | Ministry of Interior | reviewed | explicitly_supported | not_applicable | unknown | unknown | https://hukoomi.gov.qa/en/services/request-to-add-or-update-national-address-for-individuals |
| Activate Your KAHRAMAA Account | Qatar General Electricity and Water Corporation (KAHRAMAA) | reviewed | not_stated | not_applicable | unknown | unknown | https://hukoomi.gov.qa/en/services/activate-your-kahramaa-account |

Journey: 5 nodes, 4 edges, 3 reviewed blocking edges, 1 advisory edges, 3 levels. Missing knowledge items: 7.

Notes: Related but independent services; only the KAHRAMAA activation -> online registration edge is evidenced. Nothing Lusail-specific is published in the sources.

## s04_family_sponsorship: I want to sponsor my wife and children to live in Qatar.

Arabic: أبي أكفل زوجتي وعيالي عشان يعيشون معي في قطر

Discovery recall@10 from the raw message: EN 0.0 | AR 0.5; with LLM-style intents (family visa application; issue residence permit by visa number): recall@5 1.0

| service | agency | verification | Metrash | fees | documents | eligibility | page |
|---|---|---|---|---|---|---|---|
| Submit and Follow up on Family Visa Applications | Ministry of Interior | reviewed | not_stated | not_applicable | unknown | unknown | https://hukoomi.gov.qa/en/services/family-applications-service |
| Request to Issue or Reactivate Residence Permit by Visa Number | Ministry of Interior | reviewed | explicitly_supported | known | unknown | unknown | https://hukoomi.gov.qa/en/services/request-to-issue-or-reactivate-residence-permit-by-visa-number |

Journey: 8 nodes, 6 edges, 4 reviewed blocking edges, 2 advisory edges, 4 levels. Missing knowledge items: 6.

Notes: The Hukoomi 'family applications' page covers family VISIT visas and its Steps section contains unrelated (Mawared) content - flagged. Family residence eligibility (salary thresholds, documents) is NOT published in the accessible sources: reported as unknown, never inferred.

## s05_used_car_transfer: I bought a second-hand car and need to transfer ownership.

Arabic: اشتريت سيارة مستعملة وأبي أنقل ملكيتها

Discovery recall@10 from the raw message: EN 1.0 | AR 0.0; with LLM-style intents (vehicle ownership transfer): recall@5 1.0

| service | agency | verification | Metrash | fees | documents | eligibility | page |
|---|---|---|---|---|---|---|---|
| Request Vehicle Ownership Transfer | Ministry of Interior | reviewed | explicitly_supported | conflicting | unknown | unknown | https://hukoomi.gov.qa/en/services/request-vehicle-ownership-transfer |

Journey: 5 nodes, 4 edges, 3 reviewed blocking edges, 1 advisory edges, 2 levels. Missing knowledge items: 2.

Notes: Conditional prerequisites: mortgagee approval (mortgaged vehicles), insurance in buyer's name + original registration (offline route). EN/AR fee conflict (QR100 vs QR200) is surfaced, not resolved.

## s06_small_business: I want to open a small business in Qatar.

Arabic: أبي أفتح مشروع تجاري صغير في قطر

Discovery recall@10 from the raw message: EN 0.0 | AR 0.25; with LLM-style intents (establish limited liability company; new commercial license; issue establishment card; register establishment at Ministry of Labour): recall@5 1.0

| service | agency | verification | Metrash | fees | documents | eligibility | page |
|---|---|---|---|---|---|---|---|
| Apply to Establish Limited Liability Company Owned by One Person | Ministry of Commerce and Industry | reviewed | not_stated | known | unknown | unknown | https://hukoomi.gov.qa/en/services/apply-to-establish-limited-liability-company-owned-by-one-person |
| Apply for New Commercial License | Ministry of Commerce and Industry | source_extracted | not_stated | known | unknown | unknown | https://hukoomi.gov.qa/en/services/apply-for-new-commercial-license |
| Request to Issue Establishment Card (Main - Branch) through Metrash | Ministry of Interior | reviewed | explicitly_supported | known | unknown | unknown | https://hukoomi.gov.qa/en/services/issuing-establishment-card-main-branch-through-metrash |
| Request Registration of Record Data for New Establishment | Ministry of Labour | reviewed | not_stated | not_applicable | unknown | unknown | https://hukoomi.gov.qa/en/services/request-registration-of-record-data-for-new-establishment |

Journey: 18 nodes, 17 edges, 7 reviewed blocking edges, 10 advisory edges, 6 levels. Missing knowledge items: 11.

Notes: Trade-name reservation is an evidenced prerequisite of LLC establishment. Order between CR, commercial licence, establishment card and MOL record is not stated explicitly in the sources (kept as parallel).

## s07_police_clearance: I need a police clearance certificate.

Arabic: أحتاج شهادة حسن سيرة وسلوك

Discovery recall@10 from the raw message: EN 1.0 | AR 1.0; with LLM-style intents (good conduct certificate): recall@5 1.0

| service | agency | verification | Metrash | fees | documents | eligibility | page |
|---|---|---|---|---|---|---|---|
| Apply for Good Conduct Certificate at Ministry of Interior | Ministry of Interior | reviewed | explicitly_supported | known | unknown | unknown | https://hukoomi.gov.qa/en/services/apply-for-good-conduct-certificate-at-ministry-of-interior |

Journey: 2 nodes, 1 edges, 1 reviewed blocking edges, 0 advisory edges, 2 levels. Missing knowledge items: 2.

Notes: Smart card required only for the online route (conditional).

## s08_address_outdated: I changed my residence and my registered address is outdated.

Arabic: غيرت سكني والعنوان المسجل عندي قديم

Discovery recall@10 from the raw message: EN 1.0 | AR 1.0; with LLM-style intents (update national address): recall@5 1.0

| service | agency | verification | Metrash | fees | documents | eligibility | page |
|---|---|---|---|---|---|---|---|
| Request to Add or Update National Address for Individuals | Ministry of Interior | reviewed | explicitly_supported | not_applicable | unknown | unknown | https://hukoomi.gov.qa/en/services/request-to-add-or-update-national-address-for-individuals |

Journey: 2 nodes, 1 edges, 0 reviewed blocking edges, 1 advisory edges, 2 levels. Missing knowledge items: 2.

Notes: 

## s09_lost_qid: I lost my QID.

Arabic: ضاعت بطاقتي الشخصية

Discovery recall@10 from the raw message: EN 1.0 | AR 0.0; with LLM-style intents (replace lost residence permit card): recall@5 1.0

| service | agency | verification | Metrash | fees | documents | eligibility | page |
|---|---|---|---|---|---|---|---|
| Replace Lost or Damaged Residence Permit (For Non-Qataris) | Ministry of Interior | reviewed | explicitly_supported | known | unknown | unknown | https://hukoomi.gov.qa/en/services/replace-lost-or-damaged-residence-permit-for-nonqataris |

Journey: 3 nodes, 2 edges, 2 reviewed blocking edges, 0 advisory edges, 2 levels. Missing knowledge items: 3.

Notes: Requires an 'Implicit' security notification for a lost card (conditional) and being inside Qatar. Citizens use a different service (Qatari Documents Service).

## s10_cr_renewal: I need to renew my commercial registration.

Arabic: أبي أجدد السجل التجاري

Discovery recall@10 from the raw message: EN 1.0 | AR 1.0; with LLM-style intents (renew commercial register): recall@5 1.0

| service | agency | verification | Metrash | fees | documents | eligibility | page |
|---|---|---|---|---|---|---|---|
| Apply for Commercial Register Renewal | Ministry of Commerce and Industry | reviewed | not_stated | known | unknown | unknown | https://hukoomi.gov.qa/en/services/apply-for-commercial-register-renewal |

Journey: 1 nodes, 0 edges, 0 reviewed blocking edges, 0 advisory edges, 1 levels. Missing knowledge items: 2.

Notes: 

