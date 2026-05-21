# Deploying

The `web/` folder is a self-contained static site — four HTML pages and their
`*.json` data files, no build step. Any static host works.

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

The `*.json` files in `web/` are generated. To rebuild from the latest HM Land
Registry Price Paid Data, re-run the pipelines (see the README) and redeploy.
