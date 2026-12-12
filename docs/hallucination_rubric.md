# Hallucination rubric

A hallucination is a statement that the complaint does not contain. Misreading information that *is* in the complaint is an error, not a hallucination.

**Hallucination rate:** the share of outputs with at least one hallucination, either in a field or in the reply. The other rows of the table are reported as separate metrics.

| Category | Definition | How it is counted | Example |
|---|---|---|---|
| Field error | The information is in the complaint, but the wrong value is chosen | automatically | the text says "кроссовки", the model writes `clothing` |
| **Field hallucination** | The gold value is "not stated" (`product = unknown` or `customer_request = none`), but the model asserts a specific value | automatically (`shagym.scoring.field_hallucinations`) | the customer asks for nothing, the model writes `refund` |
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
