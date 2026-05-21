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

Milestone 1: Epsom corridor. Currently on the Assignment, a one-hour eyeball test
that checks whether the lag thesis has a measurable pulse before any engine is built.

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
```

## Environment

```sh
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
