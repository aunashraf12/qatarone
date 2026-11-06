# Retrieval evaluation

Vector index: {'backend': 'hash', 'model': 'hash-char-ngram-tfidf', 'dim': 2048, 'count': 2304}

| config | subset | n | hit@1 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| bm25_no_expansion | all | 41 | 0.415 | 0.78 | 0.829 | 0.575 |
| bm25_no_expansion | en | 28 | 0.393 | 0.821 | 0.857 | 0.58 |
| bm25_no_expansion | ar | 13 | 0.462 | 0.692 | 0.769 | 0.566 |
| bm25_no_expansion | ambiguous | 2 | 0 | 0.5 | 0.5 | 0.25 |
| bm25_no_expansion | colloquial | 11 | 0.273 | 0.545 | 0.636 | 0.407 |
| bm25_no_expansion | direct | 25 | 0.56 | 0.96 | 0.96 | 0.72 |
| bm25_no_expansion | multi_intent | 3 | 0 | 0.333 | 0.667 | 0.204 |
| bm25_no_expansion | multi_intent_mean_coverage@10 | | | | 0.5 | |
| bm25_with_expansion | all | 41 | 0.512 | 0.854 | 0.927 | 0.658 |
| bm25_with_expansion | en | 28 | 0.5 | 0.893 | 0.893 | 0.667 |
| bm25_with_expansion | ar | 13 | 0.538 | 0.769 | 1 | 0.639 |
| bm25_with_expansion | ambiguous | 2 | 0 | 0.5 | 0.5 | 0.25 |
| bm25_with_expansion | colloquial | 11 | 0.455 | 0.727 | 0.909 | 0.586 |
| bm25_with_expansion | direct | 25 | 0.64 | 1 | 1 | 0.777 |
| bm25_with_expansion | multi_intent | 3 | 0 | 0.333 | 0.667 | 0.204 |
| bm25_with_expansion | multi_intent_mean_coverage@10 | | | | 0.5 | |
| hybrid_alpha0.8_with_expansion | all | 41 | 0.537 | 0.854 | 0.927 | 0.671 |
| hybrid_alpha0.8_with_expansion | en | 28 | 0.536 | 0.893 | 0.893 | 0.68 |
| hybrid_alpha0.8_with_expansion | ar | 13 | 0.538 | 0.769 | 1 | 0.652 |
| hybrid_alpha0.8_with_expansion | ambiguous | 2 | 0 | 0.5 | 0.5 | 0.25 |
| hybrid_alpha0.8_with_expansion | colloquial | 11 | 0.455 | 0.727 | 0.909 | 0.586 |
| hybrid_alpha0.8_with_expansion | direct | 25 | 0.68 | 1 | 1 | 0.798 |
| hybrid_alpha0.8_with_expansion | multi_intent | 3 | 0 | 0.333 | 0.667 | 0.204 |
| hybrid_alpha0.8_with_expansion | multi_intent_mean_coverage@10 | | | | 0.5 | |

## Per-query (main config)

| id | lang | type | query | first relevant rank | top-1 |
|---|---|---|---|---|---|
| q01 | en | direct | renew my residence permit | 2 | svc.residence-permit-renewal-tracking (1.0439) |
| q02 | en | colloquial | I lost my QID | 1 | svc.replace-lost-or-damaged-residence-permit-for-nonqataris (1.0115) |
| q03 | en | colloquial | how do I pay my traffic fines | 1 | svc.view-and-pay-traffic-violations (1.0755) |
| q04 | en | direct | renew driving license | 1 | svc.request-to-renew-driving-license (1.0467) |
| q05 | en | colloquial | I bought a second-hand car and need to transfer ownership | 2 | svc.request-to-transfer-ownership-of-vehicles-significant-plate-number (0.9465) |
| q06 | en | colloquial | renew my istimara | 3 | svc.craft-renewal (0.8337) |
| q07 | en | direct | I need a police clearance certificate | 3 | svc.request-vehicle-clearance-certificate (0.9183) |
| q08 | en | colloquial | I changed my residence and my registered address is outdated | 1 | svc.my-address-service (1.0515) |
| q09 | en | colloquial | I want to sponsor my wife and children to live in Qatar | miss | svc.issue-newborn-visa-inside-the-country-via-metrash2 (0.8577) |
| q10 | en | direct | renew my commercial registration | 1 | svc.apply-for-commercial-register-renewal (0.9984) |
| q11 | en | ambiguous | I want to open a small business in Qatar | miss | svc.license-request-to-operate-small-printing-house (0.9213) |
| q12 | en | direct | register my apartment lease contract | 1 | svc.request-registration-of-real-estate-lease-contracts (0.8866) |
| q13 | en | colloquial | activate electricity and water account for new flat | 1 | svc.activate-your-kahramaa-account (1.016) |
| q14 | en | direct | check if I have a travel ban | 2 | svc.request-for-a-travel-ba (1.0392) |
| q15 | en | direct | labour recruitment approval for new workers | 5 | svc.submit-recruitment-requests-approvals-for-temporary-work-visas (0.9996) |
| q16 | en | direct | change my employer | 3 | svc.inquire-about-employer-change-application (1.0302) |
| q17 | en | direct | authenticate a power of attorney | 1 | svc.authenticate-private-power-of-attorney-for-property (1.0133) |
| q18 | en | direct | book a driving test appointment | 1 | svc.request-to-book-driving-test-appointment (1.0504) |
| q19 | en | direct | apply for a new driving licence | 1 | svc.apply-for-new-driving-license (1.0199) |
| q20 | en | direct | permanent residency in Qatar | 1 | svc.inquire-about-the-eligibility-for-permanent-residency (1.041) |
| q21 | en | direct | extend my visit visa | 3 | svc.request-to-extend-exempted-visa (1.0463) |
| q22 | en | direct | cancel residence permit of my employee | 1 | svc.request-to-cancel-residence-permit (1.0422) |
| q23 | en | direct | visa for my newborn baby | 1 | svc.issue-newborn-visa-inside-the-country-via-metrash2 (1.053) |
| q24 | en | direct | attest my employment contract | 1 | svc.attestation-of-work-contracts-inside-qatar (0.9982) |
| q25 | en | ambiguous | exit permit | 2 | svc.request-to-cancel-vehicle-exit-permit (0.9463) |
| q26 | en | direct | replace lost driving license | 1 | svc.request-to-reissue-lost-or-damaged-driving-license (1.0382) |
| q27 | ar | direct | تجديد الإقامة | 2 | svc.residence-permit-renewal-tracking (1.0701) |
| q28 | ar | colloquial | ضاعت بطاقتي الشخصية | 1 | svc.qatari-documents-service-for-citizens-passport-qid-card (1.0126) |
| q29 | ar | direct | دفع المخالفات المرورية | 1 | svc.view-and-pay-traffic-violations (1.0755) |
| q30 | ar | direct | تجديد رخصة القيادة | 1 | svc.request-to-renew-driving-license (1.0467) |
| q31 | ar | colloquial | اشتريت سيارة مستعملة وأبي أنقل الملكية | 6 | svc.request-vehicle-registration-and-licensing (0.8861) |
| q32 | ar | direct | شهادة حسن السيرة والسلوك | 1 | svc.query-for-good-conduct-certificate (1.0386) |
| q33 | ar | direct | تجديد السجل التجاري | 1 | svc.apply-for-commercial-register-renewal (1.057) |
| q34 | ar | direct | تحديث العنوان الوطني | 4 | svc.request-to-add-or-update-national-address-for-establishments (1.0371) |
| q35 | ar | direct | تسجيل عقد إيجار | 1 | svc.authenticate-a-property-rental-contract (1.0008) |
| q36 | ar | colloquial | أبي أجيب زوجتي وعيالي قطر | 3 | svc.issue-newborn-visa-inside-the-country-via-metrash2 (0.8424) |
| q37 | ar | colloquial | أبي أجدد استمارة السيارة | 9 | svc.apply-to-document-car-rental-contract (0.879) |
| q38 | ar | direct | الاستعلام عن منع السفر | 1 | svc.inquire-about-travel-ban (1.0628) |
| q39 | en | multi_intent | I moved to Qatar for a new job, need my QID, want to bring my wife, and register a car | miss | svc.register-moving-to-new-premises (0.8464) |
| q40 | en | multi_intent | My QID expires soon and I want to renew my driving license | 2 | svc.request-to-renew-health-card (0.9653) |
| q41 | ar | multi_intent | إقامتي بتنتهي وأبي أجدد رخصة القيادة | 9 | svc.residence-permit-application-tracking (1.035) |
