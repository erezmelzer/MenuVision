# MenuVision

An academic prototype for personalized dish recommendations from Wolt restaurant menus, developed during a Data Science course at Reichman University (June 2026).

[Hugging Face demo](https://huggingface.co/spaces/erezmelzer/MenuVision) · [Dataset](https://huggingface.co/datasets/erezmelzer/MenuVision)

## Overview

MenuVision combines multilingual semantic search, rule-based filtering and LLM-assisted reference validation and conservative source-based explanations. It supports English and Hebrew preference inputs and up to four diners.

## Demo screenshots

These screenshots show the original academic prototype, not verified restaurant information. Generated descriptions and dietary labels can be incorrect; they must not be used to assess allergens, ingredient safety or religious compliance.

### Single diner

![Single diner preference input](assets/single-input.png)

![Ranked recommendations for one diner](assets/single-results.png)

### Multiple diners

The example below shows two diners with different preferences and the resulting separate recommendation lists.

![Two diners with different preferences](assets/group-input.png)

![Separate recommendations for two diners](assets/group-results.png)

## Pipeline

1. Retrieve menu items through a Wolt search endpoint.
2. Translate, classify and generate short dish descriptions using Groq.
3. Encode menu names and inferred descriptions, retrieve five reference candidates from 10,037 dishes, and validate candidates using exact-name shortcuts, explicit conflict checks and at most three structured-JSON LLM reranking batches per new menu; abstain when no candidate is suitable.
4. Rank candidates based on user preferences. For groups, select individual, averaged or weighted preference vectors based on similarity and detected conflicts.
5. Generate cautious personalized explanations from original menu names only and clearly distinguish unverified reference context. Explicit dessert requests restrict results to inferred desserts.

## Model selection

The Part 3 notebook compares three pretrained embedding models. The selected model is `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768 dimensions). The recorded average similarity is 0.6647 and embedding generation took 57.2 seconds in the original experiment. These are experiment-specific results, not independently validated recommendation accuracy or production latency.

## Repository structure

- `app.py`: Hugging Face Space runtime.
- `grounding.py`: numbered response validation, reference conflict checks, course filtering and conservative explanations.
- `llm_runtime.py`: validated Groq completions and configurable model support.
- `utils.py`: independent menu and text helpers.
- `data_alignment.py`: validates dish IDs and aligns reference rows to embedding order.
- `recommendation_logic.py`: dietary conflict detection and group mode selection.
- `tests/`: offline unit tests.
- `requirements-dev.txt`: lightweight test dependencies.
- `embedding_metadata.json`: selected model and recorded experiment metadata.
- `requirements.txt`: original Space dependencies (not a locked local environment).
- `notebooks/`: model comparison, explanation generation and application development. Saved cell outputs have been cleared and embedded API keys replaced with interactive prompts.

## Unit tests

[![Unit tests](https://github.com/erezmelzer/MenuVision/actions/workflows/tests.yml/badge.svg)](https://github.com/erezmelzer/MenuVision/actions/workflows/tests.yml)

Run from the repository root with Python 3.11:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover JSON decision validation, protein filtering, spice conflicts, plant-based hints, numbered response validation, reference conflicts, abstention, dessert gating, LLM response validation, embedding ID alignment, URL parsing, city fallback, Hebrew detection, dessert queries, price filtering, dietary conflicts and group mode selection. They run without API keys, datasets or model downloads. GitHub Actions runs the tests and a Python syntax check on pushes and pull requests. These checks do not validate recommendation quality, external APIs or the full application.

## Running the project

The original application targets Hugging Face Spaces with Gradio (original Space configuration: 6.19.0) and the `spaces` ZeroGPU integration. It requires `GROQ_API_KEY` as an environment secret, optional `GROQ_MODEL` (default `openai/gpt-oss-20b`), optional `HF_TOKEN` if the dataset is private, and `dish_embeddings.parquet` in the application directory. The embeddings are not included in this repository; obtain them from the original Space only if authorized. The reference dataset is loaded separately from Hugging Face. A standalone local installation has not been verified.

## Retrieval diagnostics

Set the Space variable `MENUVISION_DEBUG_MATCHES=1` and restart the Space to clear its menu cache. On a fresh menu request, runtime logs emit one `MATCH_DEBUG` JSON record per dish with the original and translated names, generated search query, selected reference (or null) and five highest-scoring reference candidates. This is an opt-in debugging aid; it does not change ranking or validate ingredients. Disable the variable after collecting diagnostics.

## Limitations

- Academic prototype; not affiliated with Wolt. Access to the external menu endpoint and data is subject to availability and applicable permissions.
- Reference dish matches and LLM-generated descriptions are not verified restaurant ingredients. Dietary tags, allergens, kosher/halal status and ingredient exclusions must not be relied upon for safety or religious compliance. Confirm directly with the restaurant.
- Dietary suggestions include possible plant-based dishes inferred from menu names, not verified recipes. Spice estimates use menu pepper markers or reference hints; unknown spice can appear as an unverified option. No allergen or religious compliance claims. Group modes and inferred classifications require live validation.
- Semantic similarity is not a calibrated confidence probability or an accuracy measure.
- Runtime validates unique matching dish IDs and aligns reference rows to embedding order. This does not establish that embedding contents match their IDs or that semantic matches are correct.
- No claim of production readiness or independent end-to-end validation is made.
