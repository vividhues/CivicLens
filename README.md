# CivicLens

CivicLens is a local feedback-review dashboard. It turns public comments into evidence views so teams can understand tone, themes, concerns, and comments that deserve closer reading.

It is decision support, not an automatic decision-maker.

## What CivicLens does

- Loads CSV, TSV, Excel, JSON, JSONL, TXT, Markdown, and PDF feedback.
- Detects useful columns such as text, dates, authors, groups, and labels.
- Runs sentiment and emotion analysis.
- Finds themes and changes over time.
- Separates detailed feedback from short reactions.
- Groups very similar comments for review.
- Maps comments to policy clauses when a policy document is supplied.
- Extracts claims, reasons, and common stances.
- Surfaces rare or overlooked themes.
- Creates evidence-based reports and exports.

## How it works

1. **Load**:  Upload feedback or load the sample data.
2. **Profile**:  Check detected columns and available analyses.
3. **Analyse**:  Build structured results from submitted comments.
4. **Explore**:  Read sentiment, themes, clauses, arguments, and review signals.
5. **Report**:  Turn the results into a readable brief.

Analysis runs locally. Reporting is separate and can use the offline template, Groq, or Ollama.

## Project layout

- `app.py`:  Streamlit application shell
- `analysis/`:  Local analysis pipeline
- `ui/pages/`:  Dashboard pages
- `llm/`:  Evidence bundles and reports
- `utils/`:  Loading, state, caching, themes, and exports
- `data/`:  Sample feedback and policy files
- `tests/`:  Automated tests
- `requirements.txt`:  Python dependencies

## Requirements

- Python 3.10 or newer
- Internet access for installation
- Optional Groq API key
- Optional Ollama installation

## Installation

### Windows PowerShell

```powershell
git clone <repository-url>
cd CivicLens
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS or Linux

```bash
git clone <repository-url>
cd CivicLens
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Optional report providers

### Groq

Copy `.env.example` to `.env` and add your key:

```bash
cp .env.example .env
```

```text
GROQ_API_KEY=gsk_your_key_here
```

The key can also be entered in Settings or supplied through Streamlit secrets.

### Ollama

```bash
ollama serve
ollama pull llama3.2
```

Ollama reports run locally and do not need an API key.

## Start the dashboard

```bash
streamlit run app.py
```

Open the address shown by Streamlit, normally `http://localhost:8501`.

## Steps to use the project

### 1. Start on Home

- Select **Load synthetic demo dataset** to try the application.
- Select **Upload your own** to use your feedback.

### 2. Add data

Open **Analysis → Data & profile**.

- Upload one or more feedback files.
- Preview the data.
- Confirm the text column.
- Correct column mappings if needed.

### 3. Add context

Optional context improves the review:

- Add a policy document for clause mapping.
- Add an earlier consultation for historical comparison.

### 4. Run the analysis

Open the **Run** tab and start the analysis. Progress appears while the pipeline works.

### 5. Read the results

Use the Analysis menu to open sentiment, topics, constructiveness, similarity signals, policy clauses, arguments, and blind spots.

Use **Review integrity** for overall tone, unusual comment groups, and detailed criticism.

### 6. Create a report

Open **Report** to choose a report type, add an optional question, generate a report, and download the result.

Choose **Export** from the Analysis menu to download the analysed data, the evidence bundle, or a PDF report.

## Supported columns

CivicLens tries to detect:

- Comment or feedback text
- Sentiment or label
- Date or timestamp
- Author or respondent
- Group, location, category, or channel
- Policy clause or section

Column names do not need to match exactly. The profile page lets you correct the mapping.

Analyses are currently **English-only**: the lexicons, classifiers, and default transformer checkpoints are English. Comments in other scripts are kept, but the run records a warning that their scores may be unreliable.

## Sample data provenance

**The bundled sample data is synthetic.** Every file in `data/sample/` was generated for demonstration and interface testing. It contains no real consultation responses, personal data, or official records. Author IDs, dates, regions, channels, ratings, sentiment labels, policy-clause labels, and constructiveness seed labels are fabricated. Do not treat the sample results or labels as evidence, a validated gold standard, or a research dataset.

| File | Rows | Purpose |
|---|---:|---|
| `civic_feedback.csv` | 391 | Synthetic consultation comments with dates, regions, sentiment labels, and policy-clause labels. |
| `civic_policy.txt` | 3,475 chars | Synthetic policy document used to demonstrate clause extraction and mapping. |
| `historical_feedback.csv` | 80 | Synthetic earlier-round comments for the historical comparison view. |
| `constructiveness_seed.csv` | 82 | Synthetic seed examples used for the constructiveness classifier's internal calibration. |

`civic_feedback.csv` is generated by `scripts/generate_sample_data.py`. Each comment is written for one policy clause, so its clause label is correct by construction; rerun the script to rebuild the file deterministically.

## Clause matching

When a dataset supplies a `policy_clause` column, that column is authoritative and the policy document is used only to describe each clause. When both are present, the Policy page also reports how often the selected matcher agrees with the supplied IDs, so you can measure accuracy on your own data before relying on matching. Store clause IDs as text: numeric Excel/JSON cells have already lost IDs such as `3.10`, and the Data checks panel warns when that happens. Without a clause column, CivicLens matches comments to the extracted policy clauses and labels every match as a suggestion for human review.

- **TF-IDF / BM25** compare shared words and work fully offline.
- **Semantic embeddings + TF-IDF** (Settings → Models → Similarity representation) blends sentence embeddings with TF-IDF to catch paraphrases, and falls back to TF-IDF when `sentence-transformers` is unavailable.

Neither method is a legal interpretation: a comment can relate to more than one clause. The synthetic demo is internally consistent by construction, so its match rate overstates performance on real consultation language; evaluate on your own labelled comments before relying on it.

## Plugging in real consultation data

Upload CSV, TSV, Excel, JSON, JSONL, TXT, Markdown, or PDF feedback from **Analysis → Data & profile**. Only a text column is required; the profiler detects the rest and lets you correct the mapping.

| Field | Required | Notes |
|---|---|---|
| `comment` / `text` | Yes | The feedback text. Other names such as `feedback`, `response`, or `submission` are auto-detected. |
| `date` | No | Enables temporal trends. Any parseable date format works. |
| `author_id` | No | Used for duplicate/coordination review signals. Avoid names or other direct identifiers. |
| `region`, `group`, `category`, `channel` | No | Used for grouped sentiment views and breakdowns. |
| `sentiment_label` | No | `negative`, `neutral`, or `positive`. Enables supervised TF-IDF/BM25 sentiment. |
| `policy_clause` | No | The clause or section each comment concerns. When present, it is used as the authoritative clause mapping; a supplied policy document is used only to describe those clauses. |
| `constructiveness_label` | No | Optional supervised constructiveness labels. |

When a sentiment-label column is present, TF-IDF and BM25 train on it and the app reports **k-fold cross-validated** accuracy and macro-F1 (out-of-sample), not agreement on the rows used to fit the model. The bundled transformer backends are pretrained and are not trained on your data. For a meaningful evaluation, use labels produced independently by human annotators; the sample labels are synthetic.

## Tests

```bash
python -m pytest -q
```

For a faster local run:

```bash
python -m pytest -q --ignore=tests/test_app_control.py --ignore=tests/test_app_smoke.py
```

## Interpretation notes

- Sentiment describes comment wording, not automatic policy support or opposition.
- Similar comments are review signals, not proof of spam or coordination.
- Rare concerns may deserve attention, but rarity does not prove importance.
- Trends show changes in submitted feedback, not their cause.
- Results describe people who submitted feedback only.
- Check generated reports against the dashboard and source comments.

## Session controls

The footer provides:

- **The workspace**:  opens the workflow guide.
- **Reset**:  clears the current session.
- **Exit**:  stops the local Streamlit server.

Download reports or exports before resetting or exiting.