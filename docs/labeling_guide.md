# Labeling guide

A label is set only from what the complaint says explicitly. The labeler's guesses do not count. When several values fit, the fixed priority below decides.

These rules are frozen together with the test set. A rule may be clarified before that; every change is listed in the change log at the end.

## Scope

**Collected:** complaints about goods that
- arrived **damaged**, including goods that do not work on arrival;
- arrived **wrong**: another item, wrong size, colour or model, or an incomplete set;
- arrived **late**, including goods that never arrived.

**Not collected:**
- complaints only about service (a rude courier, slow support);
- complaints about product quality with no delivery problem ("broke after a month");
- complaints about an app or website itself;
- positive reviews;
- posts whose problem is visible only in an attached photo or video ("пришло вот это 🤡"): the model reads text only;
- purchases made in a shop, with no delivery;
- food complaints only about taste or cooking (burnt, undercooked, not tasty, a small portion);
- posts by someone the order or parcel does not belong to: staff of a shop, pickup point or courier service writing about their work, or someone who received another person's parcel.

**Whose complaint.** The author is the buyer, the recipient or the sender of the goods. A seller who sent a parcel through a delivery service is a sender; a seller who got a wrong item back is a recipient.

## Posts and chats

- **What the text is.** The author's own words only. When the author continues in a thread or in several messages in a row, their posts up to the first reply by someone else are joined, separated by a line break. Replies by others and by the company are not part of the text.
- **Company handles** (`@qazpost`) stay in the text; personal @nicknames become `[NAME]`.
- **One author, several posts about different orders**: separate complaints, but the same `author_group`.

## Fields

### `language`: `kk`, `ru`, `mixed`

- Decided by language, not by alphabet: Kazakh written in Latin letters is `kk`.
- `mixed` when the second language contributes a whole phrase or at least two content words.
- Established loanwords do not count: телефон, курьер, интернет, ноутбук. The list is kept below and only grows.
- Russian words with a common Kazakh equivalent do count: заказ (тапсырыс), доставка, продавец, поддержка, уже, вообще, короче.
- One counting word, even repeated, leaves the text `kk`.

Loanwords that do not make a text `mixed`: телефон, курьер, интернет, ноутбук, район.

### `main_language`: `kk`, `ru` (only when `language = mixed`)

The language of most content words. On a tie, the language of the first sentence. The reply to a mixed complaint should be in this language.

### `problem_type`: `damaged`, `wrong_item`, `late`

- Priority when several apply: `damaged` > `wrong_item` > `late`. The state of the goods matters more than the delay.
- Goods that do not work on arrival are `damaged`, whatever the cause.
- Food that is spoiled, crushed, spilled, melted or thawed on arrival is `damaged`.
- Only the packaging is damaged and the goods are intact: not `damaged`.
- Incomplete set, wrong size, colour or model: `wrong_item`.
- Never delivered: `late`.

### `customer_request`

| Value | When |
|---|---|
| `refund` | money back for goods already received |
| `replacement` | exchange for the right or an intact item |
| `compensation` | partial refund, discount, bonuses |
| `status_update` | asks where the order is or when it will arrive |
| `cancel_order` | cancel before delivery |
| `none` | no explicit request: indignation, rhetorical questions |
| `other` | an explicit request that fits none of the above |

Only an explicitly stated request counts. If there are several, the first one in the text wins.

- A request the author reports having made, or reports was refused, counts: "оформила возврат", "потребовала деньги", "отказали в обмене".
- Only requests to the seller, shop or delivery service count. Questions and calls to other readers ("у кого так же?", "что делать?", "требуйте деньги назад") are `none`.

### `product`

| Value | Includes |
|---|---|
| `electronics` | phones, laptops, TVs, headphones, chargers |
| `home_appliances` | kettles, blenders, vacuum cleaners, washing machines |
| `clothing` | clothes |
| `shoes` | shoes, sneakers, boots |
| `cosmetics` | cosmetics, perfume, skin care |
| `food` | groceries, drinks |
| `home_furniture` | furniture and non-electric household goods: dishes, textiles, decor |
| `kids_toys` | toys and children's goods |
| `books_stationery` | books, notebooks, stationery |
| `sports` | sports goods |
| `auto` | car parts and accessories |
| `other` | goods that are named but belong to none of the categories |
| `unknown` | the goods are not named: "посылка", "заказ", "тапсырыс" |

A category is set only if the goods themselves, or a part that points to one category, are named. A seller of one category names it too: an order from KFC or Яндекс Еда is `food`, from a flower shop `other`. Marketplaces and post services (Kaspi, Wildberries, Ozon, Казпочта, CDEK) name no category: `unknown`.

### `ambiguous`: `true`, `false`

`true` when the labeler hesitated between two values. The reason goes into `notes`. The flag does not change the label; it lets the report show accuracy on clear and ambiguous complaints separately.

## Ambiguous cases

These examples are illustrative. The Kazakh phrases still need a check by a native speaker. In the final version they will be replaced by real examples from the training pool, never from the test or validation sets.

| Complaint | product | problem_type | customer_request | language | Why |
|---|---|---|---|---|---|
| Тапсырысым бір аптадан бері келмей жатыр. Қашан жеткізесіздер? | unknown | late | status_update | kk | goods not named; "when" asks for status |
| Заказ келді, бірақ телефонның экраны сынған. Верните деньги, пожалуйста | electronics | damaged | refund | mixed (main: kk) | a whole Russian phrase plus "заказ" |
| Заказывала кроссовки 38 размера, прислали 40. Поменяйте. | shoes | wrong_item | replacement | ru | wrong size is a wrong item |
| Обещали во вторник, привезли в пятницу, коробка мятая, но блендер целый. | home_appliances | late | none | ru | only the packaging is damaged; no explicit request |
| Курьер әкелген пакет су болып қалыпты, ішіндегі кітаптар бүлінген. | books_stationery | damaged | none | kk | "курьер" is a loanword and does not make the text mixed |
| Короче, заказ әлі жоқ, вообще ештеңе жазбайсыздар | unknown | late | none | mixed (main: kk) | three colloquial Russian insertions; no request |

## Text handling

- The text is kept verbatim: typos, Latin script, abbreviations and emoji stay.
- The only edit is anonymization:

| Replaced | With |
|---|---|
| Names of people, including private sellers and couriers | `[NAME]` |
| Phone numbers | `[PHONE]` |
| Addresses | `[ADDRESS]` |
| Order and tracking numbers | `[ORDER_ID]` |
| Bank card numbers | `[CARD]` |
| Links | `[URL]` |
| Email addresses | `[EMAIL]` |
| Personal @nicknames (company handles stay) | `[NAME]` |

- `scripts/prepare.py` replaces phone, order, tracking and card numbers, links, emails and personal @nicknames by regex; handles of known companies (list `BRANDS` in `fsk/data.py`) stay. Names and addresses written as words are replaced by hand, in the labeling sheet.
- Screenshots with faces or nicknames never enter the repository.
- The `notes` column is published with the data: no personal details there either.

## Double annotation and agreement

Every candidate is labeled by two annotators independently; a third may join. `scripts/annotation.py make` gives each a file of their own with the text and empty label columns only: no language hint, no screening decision, nobody else's labels. The rules are on the file's second sheet, a Russian summary of this guide ([labeling_rules_ru.md](labeling_rules_ru.md)); where they differ, this guide wins. Annotators do not use chatbots and do not discuss labels until they have finished.

- **Calibration.** The first 20 complaints are the same in every file. After them the annotators compare labels and talk; a rule that needed clarifying is added here and to the change log. Calibration complaints go to the validation set (`split.py` reads their keys from `raw/annotation/calibration.txt`) and are left out of the agreement figures.
- **Agreement.** For all other complaints, `scripts/annotation.py agree` reports, per field and per pair of annotators, the share of equal labels and Cohen's κ. `keep` is compared on every complaint both labeled, the other fields on complaints both kept, `main_language` on complaints both marked `mixed`. This goes into the report. It shows where the task itself is ambiguous and sets a ceiling on achievable accuracy.
- **Adjudication.** Complaints with any difference go to `raw/annotation/adjudication.xlsx`, which shows the values given without saying who gave which. The first annotator settles them; the settled label is the gold label. `ambiguous` is `true` when an annotator marked it or the annotators differed on any label; the adjudicator may change it.
- **Model annotator.** One more set of labels comes from Claude (Anthropic, `claude-opus-5-5`), in `raw/annotation/annotator_claude.xlsx`. It was made by fresh model sessions that read only this guide, the Russian summary, the label lists and the texts, not the screening notes. Its agreement with each person is reported apart from the agreement between the people, and the headline κ is the one between people. A complaint on which it differs from the people goes to adjudication like any other difference, so the model can open a dispute but never settles one. Every gold label is a person's decision, and a complaint needs two people's labels to get one. The model's own doubts do not make a complaint `ambiguous`; only the people's doubts and disagreements do. The people do not open the model's file before they have finished their own. Gold labels a model helped to check may share some of the evaluated models' blind spots, and the report says so.
- `scripts/annotation.py apply` writes agreed and settled labels into `raw/labeling.xlsx`.
- No test or validation complaint ever becomes a training or few-shot example.

## Change log

| Date | Change | Reason |
|---|---|---|
| 2026-12-12 | First version, from the project plan; added `main_language` and `ambiguous`, category table for `product` | needed for the reply-language rule and the clear/ambiguous split |
| 2026-12-16 | Added `[CARD]`, `[URL]`, `[EMAIL]`; @nicknames become `[NAME]` | found by the regex masking in `scripts/prepare.py` |
| 2026-12-16 | Rules for posts and chats; photo-only complaints excluded; company handles kept | Threads became the main public source |
| 2026-12-16 | Every candidate labeled by two annotators, with a calibration round and blind adjudication, instead of relabeling 30 complaints; Russian summary for annotators | labels from more than one person; κ on the whole set instead of 30 complaints |
| 2026-12-16 | A model annotator (Claude) labels every candidate too; it can open a dispute, a person settles it | a third label before a third person is found |
| 2026-12-16 | Clarified: reported requests count, requests to other readers do not; whose complaint is in scope; shop purchases and taste-only food complaints out; spoiled food is `damaged`; one-category sellers name the product; which Russian words make a text `mixed` | gaps found by the model annotator before the people's calibration round |
