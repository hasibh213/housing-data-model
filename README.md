# housing-data-model

An infrastructure-driven mispricing detector for London housing inside the M25.

The thesis: transport improvements raise nearby house prices on a predictable lag,
and some areas are not yet priced in because the improvement is a long-term play.
The worked example is Crossrail 2's planned southwest branch to Epsom and Ewell.

This is not another house-price visualizer. The historical map category is crowded.
The wedge is forward: measure how many years before a transport project opens the
price premium actually appears in transaction data, then apply that lag to announced
future projects to find areas the market has not caught up with.

Full design and milestone plan:
`~/.gstack/projects/housing-data-model/hasib-unknown-design-20260521-022948.md`

## Status

Milestones 1–4 built.

- Assignment (Abbey Wood lag eyeball test): the transport premium is real and
  appeared as a step in 2014, about 8 years before the Elizabeth Line opened.
- Milestone 1 — Epsom corridor: a matched-control difference-in-differences
  mispricing model and interactive map. `src/build_m1.py`, `web/index.html`.
- Milestone 2 — the lag model: the lag generalises (4–8 years before opening)
  but clean natural experiments are scarce. `src/build_m2.py`, `analysis/`.
- Milestone 3 — M25-wide: a forward potential-uplift map over the whole M25,
  scored by announced infrastructure. `src/build_m3.py`, `web/m3.html`.
- Milestone 4 — the time machine: an animated 2000–2024 scrubber showing areas
  pull ahead as infrastructure events fire. `src/build_m4.py`, `web/m4.html`.
- Next: deploy the maps to a public URL — see [DEPLOY.md](DEPLOY.md).

## Data setup

The dataset is HM Land Registry Price Paid Data, free under the Open Government
Licence v3.0. It is not committed (5+ GB). To fetch it:

```sh
mkdir -p data
curl -L --fail -o data/pp-complete.csv \
  https://price-paid-data.publicdata.landregistry.gov.uk/pp-complete.csv
```

The file is a headerless CSV, ~31M rows back to 1995. Column order:
transaction id, price, date, postcode, property type, old/new, duration,
PAON, SAON, street, locality, town, district, county, PPD category, record status.

## Project layout

```
data/            HM Land Registry Price Paid Data (gitignored)
assignment/      The Abbey Wood lag eyeball test
analysis/        Milestone 2 lag-model output (chart + json)
src/             Data pipelines — build_m1 / build_m2 / build_m3
web/             Interactive maps — index.html (corridor), m3.html (M25-wide)
```

## Environment

```sh
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running the pipelines

```sh
venv/bin/python src/build_m1.py      # Epsom corridor
venv/bin/python src/build_m2.py      # lag model (also writes analysis/)
venv/bin/python src/build_m3.py      # M25-wide map
venv/bin/python src/build_m4.py      # time machine
venv/bin/python src/bundle.py        # inline the data into the web/ pages
```

The `web/` pages are self-contained — open `web/index.html`, `web/m3.html` or
`web/m4.html` straight from disk, no server needed. The maps need WebGL; without
it each page degrades to a clean data table.
