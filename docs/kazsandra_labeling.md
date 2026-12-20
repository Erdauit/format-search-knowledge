# Labeling KazSAnDRA marketplace reviews for training (prompt kz-v1)

This is the brief for the model sessions that label real Kazakh marketplace reviews from KazSAnDRA (Yeshpanov & Varol, 2024; CC BY 4.0). The labels are silver: they are used for training only, never for evaluation. [`scripts/kazsandra.py`](../scripts/kazsandra.py) makes the chunks and collects the results.

## What a labeler reads

Only these files, and nothing else in the repository:
- this brief;
- [labeling_guide.md](labeling_guide.md) and [labeling_rules_ru.md](labeling_rules_ru.md): the scope and the label rules;
- [schema/labels.json](../schema/labels.json): the allowed values;
- the section "How the reply must look" in [synthetic_generation.md](synthetic_generation.md);
- its own chunk, `data/external/kazsandra/chunks/chunk_N.jsonl`: one review per line, `{"id", "stars", "text"}`.

## The reviews

Each review was written by a buyer on a Kazakhstani marketplace's product page and rated 1 to 3 stars. The goods were delivered. Most of them complain about product quality, which is out of scope. Reviews are mostly Kazakh, sometimes in Latin letters, sometimes with Russian words or Russian letters in place of Kazakh ones.

## The decision for each review

1. **keep.** `yes` only if the review is in scope under the guide: the goods arrived damaged (including not working on arrival), arrived wrong (another item, wrong size, colour or model, or an incomplete set), or arrived late or never. Everything else is `no`, in particular:
   - quality complaints with no delivery problem: weak, slow, small, smells, uncomfortable, "not worth the money", "did not like it";
   - goods that broke or stopped working after some use ("broke after a week", "worked for a month"). Goods that did not work from the first use are in scope as `damaged`;
   - goods that are not as described or as in the photo in quality only (thin fabric, poor material) are out; a different model, size or colour from the one ordered is `wrong_item`;
   - a delivery remark in an otherwise positive or neutral review ("Жеткізу уақытылы болды") is not a problem.
2. **Labels**, only if kept, by the guide's rules: `language`, `main_language` (only for `mixed`), `product`, `problem_type`, `customer_request`, and `ambiguous` (true if a careful second labeler could reasonably choose another value for some field). Label only what the text says: if the goods are not named, `product` is `unknown`, even though the review sat on a product page. Kazakh in Latin letters, or with Russian letters in place of Kazakh ones, is still `kk`.
3. **reference_reply**, only if kept: the reply rules of synthetic_generation.md, in the main language.

Read every review yourself. Do not decide with keyword rules or code.

## Output

To `data/train/kazsandra/labels_N.jsonl`, one JSON line per review of the chunk, in the chunk's order:
- out of scope: `{"id": ..., "keep": "no", "why": "<a few words>"}`;
- in scope: `{"id": ..., "keep": "yes", "language": ..., "main_language": ..., "product": ..., "problem_type": ..., "customer_request": ..., "ambiguous": true|false, "reference_reply": ...}`, with `main_language` `""` unless `language` is `mixed`.

Before finishing, check with a short script that every chunk id appears once, in order, and every label is an allowed value.
