# housing-data-model

Infrastructure-driven mispricing detector for London housing inside the M25 —
tests whether announced transport (Crossrail 2, etc.) is priced into nearby
house prices. v1 shipped four milestones (three interactive maps); v2 rebuilds
it as a spatially-aware valuation model.

Design docs live in `~/.gstack/projects/housing-data-model/` — the current
approved design is the v2 doc (`hasib-main-design-*.md`). Build steps and data
setup are in README.md. The dataset (`data/pp-complete.csv`, ~5.4 GB HM Land
Registry Price Paid Data) is gitignored.

## North star: accuracy and truth over speed

When making decisions on this project, orient around producing a model that
shows what is **true** with **high confidence** — not what we hope to see.

Concrete consequences:

- When faced with a choice between shipping faster and producing a more robust,
  thorough, honest model, **always pick the latter**. Even if it means an extra
  3 days.
- "Lite" / approximation paths (e.g. haversine-as-journey-time) are acceptable
  only as **complements** to the more accurate path, never as substitutes if
  the accurate path is reachable.
- Use canonical data sources directly when available (e.g. TfL's own Journey
  Planner API beats reconstructing it via GTFS export + r5py — every conversion
  layer is a risk of distortion).
- When the placebo / temporal-backtest gates fail, that is honest signal, not
  a problem to engineer around. Surface the finding, then decide whether to
  extend confounds *or* honestly downgrade tool positioning. Do not silently
  push past the gate by adding features that absorb the test rather than
  explain the data.
- "Negative result" findings (e.g. V2-3's temporal mean-reversion failing the
  buy-signal gate) are first-class outputs of this project, not setbacks.

## Skill routing

When the user's request matches an available skill, invoke it via the Skill tool. When in doubt, invoke the skill.

Key routing rules:
- Product ideas/brainstorming → invoke /office-hours
- Strategy/scope → invoke /plan-ceo-review
- Architecture → invoke /plan-eng-review
- Design system/plan review → invoke /design-consultation or /plan-design-review
- Full review pipeline → invoke /autoplan
- Bugs/errors → invoke /investigate
- QA/testing site behavior → invoke /qa or /qa-only
- Code review/diff check → invoke /review
- Visual polish → invoke /design-review
- Ship/deploy/PR → invoke /ship or /land-and-deploy
- Save progress → invoke /context-save
- Resume context → invoke /context-restore
