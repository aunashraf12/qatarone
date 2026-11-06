// Polite, resumable Hukoomi service-page crawler that runs inside a normal browser tab on
// https://hukoomi.gov.qa/ (same-origin fetches only; no login, no forms, no hidden APIs).
// It produces the same JSONL records as `python scripts/discover_sources.py --crawl`
// (see knowledge_base/hukoomi.py, which is the Python port of QX.extract below).
//
// Why a browser crawler? The build environment used for the hackathon had no outbound access to
// *.gov.qa, so pages were collected from a user-directed browser session instead. Behaviour:
//   * discovery from the official sitemap (https://hukoomi.gov.qa/en/df/sitemap.xml) - robots.txt
//     allows /en/services/* and /ar/services/*;
//   * 4 workers, 350 ms pause per worker, 25 s timeout, 1 retry, credentials omitted;
//   * results stored in IndexedDB (resumable after a reload: re-run and finished keys are skipped);
//   * SHA-256 of every HTML response kept for change detection;
//   * QX.exportAll('name') downloads name.jsonl + hukoomi_sitemap_services.json.
// Usage: paste into the console on hukoomi.gov.qa, then `await QX.start()`; poll `QX.stats`.
window.QX = window.QX || {};

QX.h2t = function (html) {
  if (typeof html !== 'string') return '';
  if (!/[<&]/.test(html)) return html.trim();
  const d = new DOMParser().parseFromString('<div>' + html + '</div>', 'text/html');
  d.querySelectorAll('script,style').forEach(e => e.remove());
  d.querySelectorAll('li').forEach(li => li.prepend('\n- '));
  d.querySelectorAll('p,br,div,h1,h2,h3,h4,h5,tr').forEach(e => e.append('\n'));
  return d.body.textContent.replace(/[ \t ]+/g, ' ').replace(/\n\s*\n+/g, '\n').trim();
};
QX.links = function (html) {
  if (typeof html !== 'string' || !html.includes('href')) return [];
  const d = new DOMParser().parseFromString('<div>' + html + '</div>', 'text/html');
  return [...d.querySelectorAll('a[href]')].map(a => ({ text: a.textContent.trim(), href: a.getAttribute('href') }));
};
QX.SKIP = new Set(['DisplayMode', 'TextAlignment', 'GroupImage', 'CacheClearingBehavior', 'Caching', 'ShowMore']);
QX.collect = function (v, out, key) {
  if (v == null) return;
  if (typeof v === 'string') {
    const s = v; if (s.length < 2) return;
    if (/^[\[{]/.test(s.trim())) { try { QX.collect(JSON.parse(s), out, key); return; } catch (e) { /* not JSON */ } }
    if (/^(https?:|\/|~\/|\{[0-9A-F-]+\})/.test(s) && !s.includes(' ')) return;
    const t = QX.h2t(s); if (t.length > 1) out.texts.push({ key, text: t });
    QX.links(s).forEach(l => out.links.push(l)); return;
  }
  if (typeof v !== 'object') return;
  if (Array.isArray(v)) { v.forEach(x => QX.collect(x, out, key)); return; }
  if ('href' in v && typeof v.href === 'string' && v.href) out.links.push({ text: v.text || '', href: v.href });
  if ('value' in v && Object.keys(v).length <= 2) { QX.collect(v.value, out, key); return; }
  for (const [k, x] of Object.entries(v)) {
    if (['src', 'alt', 'width', 'height', 'id', 'anchor', 'class', 'querystring', 'linktype', 'IconInformation', 'IconIn', 'uniqueID', 'MetaKey', 'TypeKey'].includes(k)) continue;
    QX.collect(x, out, k);
  }
};
QX.extract = function (html, url) {
  const doc = new DOMParser().parseFromString(html, 'text/html');
  const el = doc.getElementById('__NEXT_DATA__'); if (!el) return { url, error: 'no_next_data' };
  const nd = JSON.parse(el.textContent); const route = nd.props?.pageProps?.layoutData?.sitecore?.route;
  if (!route) return { url, error: 'no_route', title: doc.title };
  const sections = []; let related = [];
  function comps(c, secTitle) {
    if (!c || typeof c !== 'object') return;
    const name = c.componentName;
    if (name === 'SingleColumnPlaceHolder' || name === 'DoubleColumnPlaceHolder') {
      const title = c.fields?.Title?.value || secTitle;
      if (c.placeholders) for (const arr of Object.values(c.placeholders)) (arr || []).forEach(x => comps(x, title));
      return;
    }
    if (['SectionList', 'PrintSave', 'LookingForSomethingElse', 'Video', 'FeedbackComponent'].includes(name)) return;
    if (name === 'RelatedServices') {
      try { related = JSON.parse(c.fields.servicesList).map(s => ({ id: s.serviceId, dataId: s.serviceDataId, title: s.serviceTitle, url: s.serviceUrl || s.url || s.serviceLink || null })); } catch (e) { /* ignore */ }
      return;
    }
    const out = { texts: [], links: [] };
    for (const [k, v] of Object.entries(c.fields || {})) { if (QX.SKIP.has(k)) continue; QX.collect(v, out, k); }
    if (c.placeholders) for (const arr of Object.values(c.placeholders)) (arr || []).forEach(x => comps(x, secTitle));
    if (out.texts.length || out.links.length) sections.push({ section: secTitle || '', component: name, texts: out.texts, links: out.links });
  }
  (route.placeholders?.MainPlaceHolder || []).forEach(c => comps(c, ''));
  const f = route.fields || {};
  return {
    url, final_url: url, lang: route.itemLanguage, item_id: route.itemId, name: route.name, service_name: route.serviceName,
    service_id: route.serviceID, service_item_id: route.serviceItemID, service_type_id: route.serviceTypeId,
    ministry_name: route.ministryName, ministry_id: route.ministryID, categories: route.categories, category_name: route.categoryName,
    subcategories: route.subcategories, life_moments: route.lifeMoment, tags: route.tags, fees_data: route.feesData,
    not_eligible: route.noteligible, meta_description: f.MetaDescription?.value, meta_keywords: f.MetaKeyWord?.value,
    is_payment: f.IsPayment?.value, is_popular: f.IsPopular?.value, version: f.Version?.value, sections, related_services: related,
  };
};

QX.openDb = () => new Promise((res, rej) => {
  const r = indexedDB.open('qatarone_crawl', 1);
  r.onupgradeneeded = () => r.result.createObjectStore('pages', { keyPath: 'key' });
  r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
});
QX.put = rec => new Promise((res, rej) => { const tx = QX.db.transaction('pages', 'readwrite'); tx.objectStore('pages').put(rec); tx.oncomplete = res; tx.onerror = () => rej(tx.error); });
QX.allKeys = () => new Promise(res => { const r = QX.db.transaction('pages').objectStore('pages').getAllKeys(); r.onsuccess = () => res(r.result); });

QX.start = async function ({ workers = 4, pauseMs = 350, extraSlugs = [] } = {}) {
  QX.db = await QX.openDb();
  const sm = await fetch('/en/df/sitemap.xml').then(r => r.text());
  const entries = [...sm.matchAll(/<url>([\s\S]*?)<\/url>/g)].map(m => ({ loc: (m[1].match(/<loc>([^<]+)/) || [])[1], lastmod: (m[1].match(/<lastmod>([^<]+)/) || [])[1] || null }));
  QX.sitemap = entries.filter(e => e.loc && /^https:\/\/hukoomi\.gov\.qa\/en\/services\/[^/]+$/.test(e.loc));
  QX.lastmod = Object.fromEntries(QX.sitemap.map(e => [e.loc.split('/en/services/')[1], e.lastmod]));
  const slugs = [...new Set([...QX.sitemap.map(e => e.loc.split('/en/services/')[1]), ...extraSlugs])];
  const done = new Set(await QX.allKeys());
  QX.queue = [];
  for (const s of slugs) for (const lang of ['en', 'ar']) { const k = lang + ':' + s; if (!done.has(k)) QX.queue.push({ key: k, lang, slug: s }); }
  QX.stats = { total: slugs.length * 2, done: done.size, ok: 0, fail: 0, started: new Date().toISOString(), failures: [] };
  QX.running = true;
  async function worker() {
    while (QX.running && QX.queue.length) {
      const it = QX.queue.shift(); const url = `/${it.lang}/services/${it.slug}`; let rec;
      for (let attempt = 0; attempt < 2; attempt++) {
        try {
          const ctl = new AbortController(); const to = setTimeout(() => ctl.abort(), 25000);
          const r = await fetch(url, { signal: ctl.signal, credentials: 'omit' }); clearTimeout(to);
          const h = await r.text();
          const sha = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(h)))).map(b => b.toString(16).padStart(2, '0')).join('');
          rec = { key: it.key, lang: it.lang, slug: it.slug, http_status: r.status, retrieved_at: new Date().toISOString(), html_sha256: sha,
                  sitemap_lastmod: QX.lastmod[it.slug] || null, ...(r.ok ? QX.extract(h, r.url) : { url: r.url, error: 'http_' + r.status }) };
          break;
        } catch (e) {
          rec = { key: it.key, lang: it.lang, slug: it.slug, url: 'https://hukoomi.gov.qa' + url, error: String(e), retrieved_at: new Date().toISOString() };
          await new Promise(r => setTimeout(r, 2000));
        }
      }
      await QX.put(rec); QX.stats.done++;
      if (rec.error) { QX.stats.fail++; QX.stats.failures.push(it.key); } else QX.stats.ok++;
      await new Promise(r => setTimeout(r, pauseMs));
    }
  }
  QX.workers = Array.from({ length: workers }, worker);
  return { queued: QX.queue.length, alreadyDone: done.size };
};

QX.exportAll = async function (name) {
  const all = await new Promise(res => { const r = QX.db.transaction('pages').objectStore('pages').getAll(); r.onsuccess = () => res(r.result); });
  const lines = all.map(p => JSON.stringify({ ...p, retrieval_method: 'hukoomi __NEXT_DATA__ parse via browser crawler (scripts/browser/hukoomi_crawler.js)' })).join('\n') + '\n';
  const dl = (blob, fn) => { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = fn; document.body.appendChild(a); a.click(); };
  dl(new Blob([lines], { type: 'application/x-ndjson' }), name + '.jsonl');
  await new Promise(r => setTimeout(r, 1500));
  dl(new Blob([JSON.stringify({ sitemap_url: 'https://hukoomi.gov.qa/en/df/sitemap.xml', retrieved_at: QX.stats.started, entries: QX.sitemap })], { type: 'application/json' }), 'hukoomi_sitemap_services.json');
  return { pages: all.length };
};
