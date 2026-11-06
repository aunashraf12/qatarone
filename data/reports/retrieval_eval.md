# Retrieval evaluation

Vector index: None

| config | subset | n | hit@1 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|---|---|
| bm25_no_expansion | all | 47 | 0.404 | 0.787 | 0.809 | 0.574 |
| bm25_no_expansion | en | 28 | 0.393 | 0.821 | 0.857 | 0.58 |
| bm25_no_expansion | ar | 19 | 0.421 | 0.737 | 0.737 | 0.566 |
| bm25_no_expansion | ambiguous | 2 | 0 | 0.5 | 0.5 | 0.25 |
| bm25_no_expansion | colloquial | 11 | 0.273 | 0.545 | 0.636 | 0.407 |
| bm25_no_expansion | colloquial_heldout | 6 | 0.333 | 0.667 | 0.667 | 0.5 |
| bm25_no_expansion | direct | 25 | 0.56 | 0.96 | 0.96 | 0.72 |
| bm25_no_expansion | multi_intent | 3 | 0 | 0.667 | 0.667 | 0.333 |
| bm25_no_expansion | multi_intent_mean_coverage@10 | | | | 0.667 | |
| bm25_with_expansion | all | 47 | 0.553 | 0.894 | 0.915 | 0.7 |
| bm25_with_expansion | en | 28 | 0.5 | 0.893 | 0.893 | 0.667 |
| bm25_with_expansion | ar | 19 | 0.632 | 0.895 | 0.947 | 0.75 |
| bm25_with_expansion | ambiguous | 2 | 0 | 0.5 | 0.5 | 0.25 |
| bm25_with_expansion | colloquial | 11 | 0.545 | 0.818 | 0.909 | 0.667 |
| bm25_with_expansion | colloquial_heldout | 6 | 0.667 | 0.833 | 0.833 | 0.75 |
| bm25_with_expansion | direct | 25 | 0.64 | 1 | 1 | 0.783 |
| bm25_with_expansion | multi_intent | 3 | 0 | 0.667 | 0.667 | 0.333 |
| bm25_with_expansion | multi_intent_mean_coverage@10 | | | | 0.667 | |
| deployed_bm25_with_expansion_no_vector_index | all | 47 | 0.553 | 0.894 | 0.915 | 0.7 |
| deployed_bm25_with_expansion_no_vector_index | en | 28 | 0.5 | 0.893 | 0.893 | 0.667 |
| deployed_bm25_with_expansion_no_vector_index | ar | 19 | 0.632 | 0.895 | 0.947 | 0.75 |
| deployed_bm25_with_expansion_no_vector_index | ambiguous | 2 | 0 | 0.5 | 0.5 | 0.25 |
| deployed_bm25_with_expansion_no_vector_index | colloquial | 11 | 0.545 | 0.818 | 0.909 | 0.667 |
| deployed_bm25_with_expansion_no_vector_index | colloquial_heldout | 6 | 0.667 | 0.833 | 0.833 | 0.75 |
| deployed_bm25_with_expansion_no_vector_index | direct | 25 | 0.64 | 1 | 1 | 0.783 |
| deployed_bm25_with_expansion_no_vector_index | multi_intent | 3 | 0 | 0.667 | 0.667 | 0.333 |
| deployed_bm25_with_expansion_no_vector_index | multi_intent_mean_coverage@10 | | | | 0.667 | |

## Per-query (main config)

| id | lang | type | query | first relevant rank | top-1 |
|---|---|---|---|---|---|
| q01 | en | direct | renew my residence permit | 1 | svc.renew-residence-permit-for-expatriates (1.0537) |
| q02 | en | colloquial | I lost my QID | 1 | svc.replace-lost-or-damaged-residence-permit-for-nonqataris (1.0382) |
| q03 | en | colloquial | how do I pay my traffic fines | 1 | svc.view-and-pay-traffic-violations (1.0755) |
| q04 | en | direct | renew driving license | 1 | svc.request-to-renew-driving-license (1.0467) |
| q05 | en | colloquial | I bought a second-hand car and need to transfer ownership | 2 | svc.request-to-transfer-ownership-of-vehicles-significant-plate-number (1.0382) |
| q06 | en | colloquial | renew my istimara | 3 | svc.craft-renewal (1.0) |
| q07 | en | direct | I need a police clearance certificate | 1 | svc.query-for-good-conduct-certificate (1.0386) |
| q08 | en | colloquial | I changed my residence and my registered address is outdated | 1 | svc.my-address-service (1.0515) |
| q09 | en | colloquial | I want to sponsor my wife and children to live in Qatar | miss | svc.issue-newborn-visa-inside-the-country-via-metrash2 (1.053) |
| q10 | en | direct | renew my commercial registration | 2 | svc.renew-establishment-id-application (1.0399) |
| q11 | en | ambiguous | I want to open a small business in Qatar | miss | svc.request-to-open-commercial-representative-office (1.0276) |
| q12 | en | direct | register my apartment lease contract | 2 | svc.transfer-lease-of-chalets-from-one-person-to-another (0.9939) |
| q13 | en | colloquial | activate electricity and water account for new flat | 1 | svc.activate-your-kahramaa-account (1.0306) |
| q14 | en | direct | check if I have a travel ban | 2 | svc.request-for-a-travel-ba (1.0392) |
| q15 | en | direct | labour recruitment approval for new workers | 4 | svc.submit-recruitment-requests-approvals-for-temporary-work-visas (1.0365) |
| q16 | en | direct | change my employer | 3 | svc.inquire-about-employer-change-application (1.0477) |
| q17 | en | direct | authenticate a power of attorney | 1 | svc.authenticate-private-power-of-attorney-for-property (1.0254) |
| q18 | en | direct | book a driving test appointment | 1 | svc.request-to-book-driving-test-appointment (1.0504) |
| q19 | en | direct | apply for a new driving licence | 2 | svc.request-to-register-new-trainee-in-driving-school (1.0229) |
| q20 | en | direct | permanent residency in Qatar | 1 | svc.inquire-about-the-eligibility-for-permanent-residency (1.041) |
| q21 | en | direct | extend my visit visa | 4 | svc.request-to-extend-exempted-visa (1.0463) |
| q22 | en | direct | cancel residence permit of my employee | 1 | svc.request-to-cancel-residence-permit (1.0422) |
| q23 | en | direct | visa for my newborn baby | 1 | svc.issue-newborn-visa-inside-the-country-via-metrash2 (1.053) |
| q24 | en | direct | attest my employment contract | 1 | svc.attestation-of-work-contracts-inside-qatar (1.0494) |
| q25 | en | ambiguous | exit permit | 2 | svc.request-to-cancel-vehicle-exit-permit (1.0181) |
| q26 | en | direct | replace lost driving license | 1 | svc.request-to-reissue-lost-or-damaged-driving-license (1.0382) |
| q27 | ar | direct | تجديد الإقامة | 2 | svc.residence-permit-renewal-tracking (1.0701) |
| q28 | ar | colloquial | ضاعت بطاقتي الشخصية | 1 | svc.replace-lost-or-damaged-residence-permit-for-nonqataris (1.0382) |
| q29 | ar | direct | دفع المخالفات المرورية | 1 | svc.view-and-pay-traffic-violations (1.0755) |
| q30 | ar | direct | تجديد رخصة القيادة | 1 | svc.request-to-renew-driving-license (1.0467) |
| q31 | ar | colloquial | اشتريت سيارة مستعملة وأبي أنقل الملكية | 6 | svc.request-to-transfer-ownership-of-vehicles-significant-plate-number (1.0092) |
| q32 | ar | direct | شهادة حسن السيرة والسلوك | 1 | svc.apply-for-good-conduct-certificate-at-ministry-of-interior (1.0455) |
| q33 | ar | direct | تجديد السجل التجاري | 1 | svc.apply-for-commercial-register-renewal (1.057) |
| q34 | ar | direct | تحديث العنوان الوطني | 4 | svc.request-to-add-or-update-national-address-for-establishments (1.0371) |
| q35 | ar | direct | تسجيل عقد إيجار | 1 | svc.authenticate-a-property-rental-contract (1.0424) |
| q36 | ar | colloquial | أبي أجيب زوجتي وعيالي قطر | 3 | svc.issue-newborn-visa-inside-the-country-via-metrash2 (1.053) |
| q37 | ar | colloquial | أبي أجدد استمارة السيارة | 1 | svc.request-to-renew-vehicle-registration (1.0517) |
| q38 | ar | direct | الاستعلام عن منع السفر | 1 | svc.inquire-about-travel-ban (1.0628) |
| q39 | en | multi_intent | I moved to Qatar for a new job, need my QID, want to bring my wife, and register a car | miss | svc.request-new-labour-fast-track (1.0336) |
| q40 | en | multi_intent | My QID expires soon and I want to renew my driving license | 2 | svc.request-to-renew-health-card (1.069) |
| q41 | ar | multi_intent | إقامتي بتنتهي وأبي أجدد رخصة القيادة | 2 | svc.qatar-post-request-tracking (1.063) |
| h01 | ar | colloquial_heldout | بطاقتي الشخصية انسرقت | 1 | svc.qatari-documents-service-for-citizens-passport-qid-card (1.0479) |
| h02 | ar | colloquial_heldout | كم رسوم تجديد استمارة الموتر | 1 | svc.request-to-renew-vehicle-registration (1.0517) |
| h03 | ar | colloquial_heldout | أبي أدفع مخالفات المرور | 1 | svc.inquire-about-traffic-violations (1.0748) |
| h04 | ar | colloquial_heldout | أبي أغير عنواني الوطني | 2 | svc.request-to-install-my-address-sign (1.034) |
| h05 | ar | colloquial_heldout | ابي اطلع شهادة حسن سيرة | 1 | svc.apply-for-good-conduct-certificate-at-ministry-of-interior (1.0478) |
| h06 | ar | colloquial_heldout | أبي أبيع سيارتي | miss | svc.redeem-abandoned-vehicles (1.0) |
