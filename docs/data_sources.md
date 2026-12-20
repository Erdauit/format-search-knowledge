# Data sources

Each source feeds exactly one side: **evaluation** (test and validation) or **training**. A source that feeds evaluation never feeds training.

Before collecting from a source, check its robots.txt and terms of use and record the date and result here. A source whose rules forbid automated collection is collected by hand or not at all.

## Decision (2026-12-16)

KazSAnDRA, the largest public Kazakh review corpus, was collected from four domains: an Android app store, an online library, digital mapping services and online marketplaces (source: its repository README). We use it for **training**. Its domains therefore cannot feed evaluation: no app-store, map-service or marketplace reviews go into the test or validation sets.

This fits the task anyway. A review is written to other buyers and rarely contains a request; a complaint is written to the seller or support and usually asks for something (refund, replacement, status). Evaluation data therefore comes from **messages addressed to a company**.

**Update (2026-12-16).** Public Telegram chats in Kazakhstan turned out to hold almost no delivery complaints: the largest ones are flea markets, taxis and rentals (TGStat rating of Kazakhstani chats). 2GIS reviews of post offices are about queues and staff, not goods. The main public source is now **Threads**: Kazakhstani users post complaints there addressed to a company's handle (`@qazpost` and others), in Russian, Kazakh and mixed, often with a request. Threads is not among KazSAnDRA's domains, so KazSAnDRA stays in training.

**Screening (2026-12-16).** Search results hold many posts that are not complaints. Before labeling, an LLM pass read each of the 702 undecided posts in labeling.xlsx and sorted them: 525 were not a complaint about a damaged, wrong or late order (jokes, delivery-time questions, ads, money sent by mistake). A second model pass checked each rejection against its text; the human annotator did not. The rejected posts got `keep=no`, a reason in `notes`, and a hidden row. Anything doubtful stayed a candidate. Labeling decides which candidates are kept. Pages added later are screened as they arrive, in one model pass. The per-post decisions are in `data/raw/triage_2026-12-16.json`.

## robots.txt checks (2026-12-16)

| Site | Result | Consequence |
|---|---|---|
| play.google.com | `Disallow: /_` and `Disallow: /store/getreviews`, the endpoints review scrapers use | no automated collection |
| itunes.apple.com | `Disallow: /*/rss/*` (the review RSS feed) | no automated collection |
| apps.apple.com | `Disallow: /api/*`, `Disallow: /v1/*` | no automated collection |
| kaspi.kz | product pages allowed, `Crawl-delay: 10` | allowed by robots; not used, because the domain overlaps KazSAnDRA |
| 2gis.kz | firm pages allowed; the reviews API host has no robots.txt | not used, because the domain overlaps KazSAnDRA |
| otzovik.com | review pages allowed | not used: Russian site, few Kazakhstani complaints |
| wildberries.kz | blocks automated requests (HTTP 498) | not used |
| threads.com, threads.net | `User-agent: *` → `Disallow: /`, with a notice that automated collection is prohibited without written permission | collected by hand only: a person searches, reads and copies; scripts only split the copied text |
| t.me, my.telegram.org | blocked on this machine's network (the web server 149.154.167.99 is unreachable; the API servers are reachable) | collection goes through Telegram Desktop's export or the Telegram API |

## Sources

| Source | Languages | Side | Access | Rules checked | Status |
|---|---|---|---|---|---|
| Messages to sellers or support, forwarded by their authors (WhatsApp, Kaspi seller chat, Instagram Direct, marketplace support) | kk, mixed, ru | evaluation | by hand, text plus screenshot, with the author's consent | consent kept locally | main source |
| Threads posts addressed to a company (`source_type` `post`) | ru, kk, mixed | evaluation | by hand only (Meta's terms forbid automated collection): Threads search, text copied into the inbox | Meta terms: no automated collection | main public source |
| Public Telegram chats and channel comments of Kazakhstani shops and delivery services | kk, ru, mixed | evaluation | Telegram Desktop's own export of chats we joined (JSON), or the Telegram API (Telethon); keyword filter, manual selection | Telegram terms: to check | planned |
| Public comments to companies (Instagram, Facebook, Threads posts of Kazpost, delivery services, marketplaces) | kk, ru | evaluation | by hand only (Meta's terms forbid automated collection) | — | planned |
| KazSAnDRA (Yeshpanov & Varol, 2024): marketplace reviews with 1–3 stars, kept only if in scope, labels and replies by a model ([brief](kazsandra_labeling.md), `scripts/kazsandra.py`) | kk | training (silver labels), never evaluation | download from the IS2AI GitHub repository into `data/external/` (git-ignored); the repository keeps the labels and the kept texts | CC BY 4.0 | downloaded 2026-12-18, 2,258 reviews screened |
| Synthetic complaints | kk, ru, mixed | training | generated by Claude from designed label slots ([prompt](synthetic_generation.md), `scripts/synthetic.py`), marked `synthetic=true` | generator's terms | 720 slots, prompt synth-v1 |
| Bonus-project texts | to describe | training | raw text only, relabeled from scratch | own work | to describe |
| FLORES-200 (NLLB Team, 2022), `kaz_Cyrl` and `rus_Cyrl`, `dev` and `devtest` | kk, ru | analysis only (H6a, H7), never training or evaluation | download from dl.fbaipublicfiles.com into `data/external/` (git-ignored); archive sha256 `b8b0b767…11f6` | CC BY-SA 4.0 | downloaded 2026-12-16 |

## Rules against leakage

- Test and validation complaints never appear in a generator's prompt, not even as a style example. Synthetic data is generated in a session that has never read `data/raw`, `data/test` or `data/val`. The generator prompt and the label slots were written by a session that had read the raw complaints; they contain no complaint text, and the label distribution is designed (equal languages and problem types), not taken from the real data. The generators themselves are fresh sessions that read only the prompt, the labeling guide and their slots.
- Few-shot exemplars come from the training pool only.
- Exact and near duplicates are removed within each pool. A check confirms that no training text is a near duplicate of a test or validation text; the threshold is recorded in the leakage-check output.
- Complaints by one author, or about one order, stay in one split (`author_group`).
