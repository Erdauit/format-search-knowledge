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
- positive reviews.

## Fields

### `language`: `kk`, `ru`, `mixed`

- Decided by language, not by alphabet: Kazakh written in Latin letters is `kk`.
- `mixed` when the second language contributes a whole phrase or at least two content words.
- Established loanwords do not count: телефон, курьер, интернет, ноутбук. The list is kept below and only grows.
- Colloquial insertions do count: заказ, вообще, короче.

Loanwords that do not make a text `mixed`: телефон, курьер, интернет, ноутбук.

### `main_language`: `kk`, `ru` (only when `language = mixed`)

The language of most content words. On a tie, the language of the first sentence. The reply to a mixed complaint should be in this language.

### `problem_type`: `damaged`, `wrong_item`, `late`

- Priority when several apply: `damaged` > `wrong_item` > `late`. The state of the goods matters more than the delay.
- Goods that do not work on arrival are `damaged`, whatever the cause.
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

A category is set only if the goods themselves, or a part that points to one category, are named.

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

- Screenshots with faces or nicknames never enter the repository.

## Agreement check

30 complaints are relabeled blind, at least two days after the first pass or by a second person who only reads this guide. Agreement per field (Cohen's κ) goes into the report. It shows where the task itself is ambiguous and sets a ceiling on achievable accuracy.

## Change log

| Date | Change | Reason |
|---|---|---|
| 2026-12-12 | First version, from the project plan; added `main_language` and `ambiguous`, category table for `product` | needed for the reply-language rule and the clear/ambiguous split |
