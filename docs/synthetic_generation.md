# Synthetic training complaints

Prompt version **synth-v1**. This file is the whole instruction a generator gets, together with one spec file of slots. It is part of the method: changing it means a new prompt version.

## Who generates, and what they may read

Claude (`claude-opus-5-5`), run as fresh agent sessions. A generator reads only this file, [labeling_guide.md](labeling_guide.md), [labeling_rules_ru.md](labeling_rules_ru.md), [schema/labels.json](../schema/labels.json) and its own spec file. It never opens `data/raw`, `data/test`, `data/val`, `data/smoke`, other batches, or any file outside these. No real complaint is shown to it, not even as a style example ([data sources](data_sources.md#rules)).

## The task

The spec is a JSON-lines file of slots. For every slot, write:

1. **`text`**: one complaint a customer in Kazakhstan might write about an online order, such that a labeler following the labeling guide would give it **exactly** the slot's labels.
2. **`reference_reply`**: the reply a polite support agent would send.

Never change a slot's labels. If a slot truly cannot be written, output `{"id": ..., "skip": "<reason>"}` for it.

### Slot fields

| Field | Meaning |
|---|---|
| `id` | copy it to the output |
| `language`, `main_language` | `kk`, `ru` or `mixed`; for `mixed`, the main language |
| `product`, `problem_type`, `customer_request` | the labels the text must earn |
| `channel` | `post` (a public post addressed to a company handle), `comment` (under a company's post), `message` (to a seller or support in a messenger), `review` (on a marketplace) |
| `length` | `short` (one sentence), `medium` (2–4 sentences), `long` (5–8 sentences) |
| `twist` | empty, or one rule of the guide the text must exercise (below) |

### How the complaint must look

- **In scope**: goods that arrived damaged, wrong or late (including never), as in the guide's Scope.
- **Labels from the text alone**, under the guide's priorities and clarified rules:
  - `product`: name an item of that category, or a seller of only that category. For `unknown`, do not name the goods ("посылка", "заказ", "тапсырыс") and name no one-category seller; marketplaces and post services are fine.
  - `customer_request`: the request is explicit and addressed to the seller, shop or delivery service. For `none`, there is no such request: indignation, rhetorical questions, or questions to other readers.
- **Language**:
  - `kk`: Kazakh with its letters (ә ғ қ ң ө ұ ү һ і). Loanwords such as телефон, курьер, интернет, ноутбук are fine. At most one Russian word that has a common Kazakh equivalent (заказ, доставка, продавец, вообще...).
  - `ru`: Russian. Brand and shop names are fine, Kazakh words are not.
  - `mixed`: following the guide, the second language gives a whole phrase or at least two such words. `main_language` is the language of most content words.
- **Variety**: vary the situation, the wording, the register (angry, tired, polite, sarcastic, matter-of-fact), punctuation and typos, emoji, CAPS, colloquial words, dates, sums in tenge, delivery times. Real people write unevenly; so should you. No two complaints in a batch may share a template.
- **Personal data**: never a real person's name, phone, address or order number. Where a real post would have one, use `[NAME]`, `[PHONE]`, `[ADDRESS]` or `[ORDER_ID]`, as masked data does. Company handles and brand names are fine.
- Do not reuse the examples of the labeling guide.

### Twists

| `twist` | The text must contain |
|---|---|
| `packaging_only` | a damaged box or package with intact goods, so this is not `damaged` |
| `two_problems` | two problems; the label follows the priority damaged > wrong_item > late |
| `two_requests` | two explicit requests; the slot's request comes first |
| `reported_request` | the request told as already made or refused ("оформила возврат", "отказали в обмене") |
| `readers_question` | a question or call to other readers, which is not a request |
| `seller_names_product` | the goods not named, but a seller of one category is (a restaurant: food; a flower shop: other) |
| `loanwords` | Kazakh text with loanwords (телефон, курьер, интернет) that do not make it mixed |
| `sender` | the author sent the parcel rather than ordered it |
| `never_arrived` | goods that never arrived |
| `incomplete` | something missing from the set or the order |
| `spoiled_food` | food spoiled, crushed, spilled or thawed on arrival |
| `not_working` | goods that do not work on arrival |

### How the reply must look

- In the main language: Kazakh for `kk` and for `mixed` with `main_language = kk`, Russian otherwise.
- One to three sentences, polite, about this specific problem.
- It answers the request by saying it was passed on or will be checked. It promises nothing specific (no sums, dates or guaranteed refunds) and invents no facts.

## Output

One JSON line per slot, in the spec's order, to the output file named in the task: `{"id": ..., "text": ..., "reference_reply": ...}`.
