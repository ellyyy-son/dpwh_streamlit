# DPWH Case Files

A risk and anomaly dashboard for DPWH infrastructure projects, built with Next.js. It replaces the earlier Streamlit app.

| Section | Route | What it does |
| --- | --- | --- |
| The Bureau | `/` | Nationwide overview, the most unusual projects, regions at a glance |
| Background Check | `/check` | Score a hypothetical project with the Isolation Forest model |
| Case Files | `/projects`, `/projects/[id]` | Filter and search projects; the full record of a single contract with a map |
| Precinct Reports | `/regions` | Per-region breakdowns, high-risk and flagged projects, CSV export |
| Contractor Dossiers | `/contractors` | Every project tied to a contractor (joint ventures included) |

## Running it

```bash
npm install
npm run dev        # http://localhost:3000
```

Production: `npm run build && npm start`. Node 22.18+ is required. The app deploys to Vercel as is.

## How it works

- **No Python at runtime.** The data and model are preprocessed into files the server loads once.
- **`data/projects.json.gz`** is the 206k-row results dataset, dictionary-encoded and gzipped (~17 MB).
  The old `final_results_exploded.csv` is no longer needed because each project keeps its list of contractors.
  To rebuild it after the results change:
  ```bash
  npm run build:data              # reads dataset/final_results.csv
  HF_TOKEN=hf_xxx npm run build:data   # or downloads from Hugging Face if the CSV isn't there
  ```
- **`model/isolation_forest.json`** holds the fitted parameters of `isolation_forest_bundle.pkl` (scaler, one-hot
  categories and all 300 trees). `lib/iforest.ts` re-implements sklearn's preprocessing and
  `decision_function` / `predict` in TypeScript. If the model is retrained:
  ```bash
  python scripts/export_model.py --fixtures   # needs joblib, scikit-learn, pandas
  npm run check:model                         # compares the TS port with sklearn on 500 rows
  ```
  The current port matches sklearn to within 1e-9 and gives the same label on every fixture row.
- Maps use Leaflet with OpenStreetMap tiles.
- The app icon lives in `app/icon.svg`. After editing it, run `node scripts/build-icons.mjs` to regenerate
  `app/favicon.ico` and `app/apple-icon.png`.

## Reading the scores

- **Risk score (0–100)**: the predicted probability that a project goes unfinished, times 100. Under 30 is low, 30–59 medium, 60+ high.
- **Anomaly score**: higher means more unusual. A score above 0 means the Isolation Forest flags the project (about 5% of projects).

A flag is a lead, not a verdict. These are statistical signals that point to projects worth a closer look. They are not findings of wrongdoing.

## Link previews

Sharing a link shows a preview card (Open Graph / X cards):

- `app/opengraph-image.tsx` renders the site card (headline plus the dot map).
- `app/projects/[id]/opengraph-image.tsx` renders a card per case file (title, region, risk score, flag).
- Fonts for these images live in `assets/fonts/` (OFL-licensed Archivo Narrow and Public Sans).
- Absolute URLs use `https://dpwh.ellyson.dev`. Set `NEXT_PUBLIC_SITE_URL` to change it.

To check a deployed preview, paste the URL into the [Facebook Sharing Debugger](https://developers.facebook.com/tools/debug/)
(it also refreshes Messenger's cached preview) or [opengraph.xyz](https://www.opengraph.xyz/).
