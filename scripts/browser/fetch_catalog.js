// Download the official e-services directory through the documented Opendatasoft Explore API v2.1.
// Use when the build machine cannot reach www.data.gov.qa directly (e.g. egress-restricted CI):
//   1. open https://www.data.gov.qa/ in a normal browser,
//   2. paste this into the developer console (or run it via browser automation),
//   3. move the downloaded qatar_eservices_catalog_raw.json to data/raw/ and run
//      python scripts/ingest_official_catalog.py
// The output format is identical to `python scripts/ingest_official_catalog.py --fetch`.
(async () => {
  const base = '/api/explore/v2.1/catalog/datasets/government-e-services-directory-with-usage-statistics';
  const meta = await fetch(base).then(r => r.json());
  const recs = await fetch(base + '/exports/json').then(r => r.json());
  const bundle = {
    retrieved_at: new Date().toISOString(),
    retrieval_method: 'Opendatasoft Explore API v2.1 exports/json via user-directed browser session',
    source_url: 'https://www.data.gov.qa' + base + '/exports/json',
    dataset_metadata: meta, record_count: recs.length, records: recs,
  };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(bundle)], { type: 'application/json' }));
  a.download = 'qatar_eservices_catalog_raw.json';
  document.body.appendChild(a); a.click();
  return { records: recs.length, modified: meta.metas?.default?.modified, license: meta.metas?.default?.license };
})();
