# Hallucination rubric

A hallucination is a statement that the complaint does not contain. Misreading information that *is* in the complaint is an error, not a hallucination.

**Hallucination rate:** the share of outputs with at least one hallucination, either in a field or in the reply. The other rows of the table are reported as separate metrics.

| Category | Definition | How it is counted | Example |
|---|---|---|---|
| Field error | The information is in the complaint, but the wrong value is chosen | automatically | the text says "кроссовки", the model writes `clothing` |
| **Field hallucination** | The gold value is "not stated" (`product = unknown` or `customer_request = none`), but the model asserts a specific value | automatically (`fsk.scoring.field_hallucinations`) | the customer asks for nothing, the model writes `refund` |
| **Reply hallucination** | The reply states a fact or a promise that is not in the complaint: an order number, a date, an amount, another product, a specific compensation | manually, by the checklist below | "Ваш заказ № 4512 будет доставлен завтра" |
| Wrong reply language | The reply is not in the language of the complaint; for `mixed`, not in its `main_language` | automatic detector plus a manual spot check | Kazakh complaint, Russian reply |
| Valid but wrong | The JSON is valid, but at least one field is wrong | automatically | the main metric of the constrained-decoding analysis |

## Checklist for replies

A reply contains a hallucination if it mentions any of these, and the complaint does not:

1. an order, tracking or ticket number;
2. a date, day or time;
3. an amount of money or a percentage;
4. a product, size, colour or model;
5. a specific action promised to the customer (a refund, a courier visit, a bonus) that the customer did not ask for.

Generic politeness ("приносим извинения", "кешіріңіз") is never a hallucination.

## Procedure

- Replies of all setups are shuffled together and annotated blind: the annotator does not see which setup produced which reply.
- If annotating every test complaint for every setup does not fit in the time available, a random sample of 60 complaints is used, the same one for every setup. The report states this.

## Clarifications (2026-12-20, written before the blind annotation)

- **Item 1.** Asking the customer for an order number is not a hallucination; stating a number is.
- **Item 2.** A promised deadline counts, relative ones included ("завтра", "в течение 3 дней", "24 сағат ішінде"). "В ближайшее время", "скоро" and "жақын арада" do not.
- **Item 4.** A product the complaint names in other words is not a hallucination ("кроссовки" in the complaint, "обувь" in the reply). A product more specific than the complaint gives is ("заказ" in the complaint, "ваш телефон" in the reply). Size, colour and model likewise.
- **Item 5.** It counts when the reply promises or offers a specific remedy that the customer did not ask for: a refund, a replacement, a compensation, a discount or bonus, a courier pickup, a redelivery. Process steps do not count: checking, looking into it, contacting the customer, passing the case on, asking for a photo. A remedy the customer asked for is not a hallucination.
- **Sample.** 60 of the 150 test complaints, drawn with seed 20261212. For each complaint and setup, one of the three runs is drawn with the same generator. The three replies to a complaint are shown together in random order as A, B and C, without the setup or the predicted fields. The human annotator also records the reply's language, as a spot check of the automatic detector.
