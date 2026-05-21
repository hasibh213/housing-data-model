# Deploying

The `web/` folder is a self-contained static site — three HTML pages with their
data inlined, no build step. Any static host works, and the pages also open
straight from disk.

## Vercel

```sh
npm i -g vercel        # once
cd web
vercel                 # follow the prompts; vercel --prod to promote
```

## Netlify

```sh
npm i -g netlify-cli
cd web
netlify deploy --dir . --prod
```

## GitHub Pages

Push the repo to GitHub, then in Settings → Pages serve from the `web/` folder
on the default branch.

## Pages

- `index.html` — the Epsom corridor mispricing map (Milestone 1)
- `m3.html` — the M25-wide potential-uplift map (Milestone 3)
- `m4.html` — the time-machine scrubber (Milestone 4)

Each map needs WebGL. On a browser without it, every page degrades to a clean
data table automatically.

## Refreshing the data

The data is inlined into the pages by `src/bundle.py`. To rebuild from the
latest HM Land Registry Price Paid Data, re-run the `src/build_m*.py` pipelines
then `src/bundle.py` (see the README), and redeploy.
