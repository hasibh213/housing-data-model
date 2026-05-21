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

Milestone 1: Epsom corridor — in progress.

- Assignment (Abbey Wood lag eyeball test): done. The transport premium is real,
  and appeared as a step in 2014, about 8 years before the Elizabeth Line opened.
- Mispricing model and interactive map: built. A matched-control
  difference-in-differences over the 7 corridor outcodes — see src/build_m1.py and web/.
- Next: deploy the map to a public URL.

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
assignment/      The Abbey Wood lag eyeball test (Milestone 1 prerequisite)
src/             Data pipeline — build_m1.py emits web/data.json
web/             The Milestone 1 interactive map (index.html + data.json)
```

## Environment

```sh
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running Milestone 1

```sh
venv/bin/python src/build_m1.py      # rebuild web/data.json from Price Paid Data
cd web && python3 -m http.server     # then open http://localhost:8000
```

The map needs WebGL. Without it the page degrades to a clean data table.
