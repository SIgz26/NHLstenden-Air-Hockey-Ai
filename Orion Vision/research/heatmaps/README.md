# Heat map-evaluatie: hoe het werkt

## Wat het is

Een heat map laat zien **waar de mallet zich het meest ophoudt** tijdens een reeks episodes.
Na elke training kun je zo per model vergelijken: bewaakt het model zijn eigen zone,
volgt het de puck actief, of zit het te hangen in een hoek?

Het resultaat is een PNG in `research/heatmaps/` met twee panelen:

- **Links:** de mallet-positie over alle episodes, binned in een 9×9-grid (heldere kleur = veel stappen daar).
- **Rechts:** statistieken per model (goals for/against, corner-stall-stappen in %, piek-vak en hoe je de kaart kunt lezen).

## Hoe het in elkaar zit (`tools/heat_map_eval.py`)

1. Laad het model en de env (`AirHockeyGymEnv`) met een vast `--seed`.
2. Speel `--episodes` episodes voorwaarts met `deterministic=True` (geen toeval tijdens evaluatie).
3. Registreer per stap de mallet-positie en zet die in een 2D-grid (`grid[iy, ix]`, default 9×9).
4. Normaliseer de hoeveelheden (`grid / max(grid)`) en teek met matplotlib (`imshow`, kleurschema `inferno`).
5. Teken ook de goalgebieden als rechthoeken: **groen** = tegenstander-doel (rechts), **rood** = eigen doel (links).
6. Tel ondertussen statistieken: goals for/against en de **corner-stall-stappen** — stappen waarbij de mallet vlak tegen de muur staat (< 0.05 m van de backwall of sidewall), stil is (snelheid < 0.05 m/s) én de afstand tot de puck niet afneemt.
7. Sla het PNG op in `research/heatmaps/` (naam = `<label>.png`).

## Coördinaten (belangrijk)

De env gebruikt `_robot_position[0]` als **lengteas** en `_robot_position[1]` als **breedteas**:

- `[0]` (lengte, ± half_length): `scored_right` als `_puck_position[0] >= half_length` (links = eigen doel, rechts = tegenstander-doel).
- `[1]` (breedte, ± half_width): goal-opening is `abs(pos[1]) <= goal_opening_half`.

`imshow` tekent het array met de eerste as als **verticaal** (breedte) en de tweede as als **horizontaal** (lengte). Dat klopt met de extent `[x_lim (lengte), y_lim (breedte)]`.

> Bug die eerst aanwezig was: de script teek `rate.T`, waardoor de assen gedraaid leken (90°).
> Dat was in de tekencode, niet in de data — na de fix staat lengte horizontaal en breedte verticaal.

## Hoe je het moet lezen

- **Heldere/warme kleuren** in het midden of rechtsonder → de mallet zoekt actief de puck (meer beweging naar het centrum/tegenstanderkant).
- **Helder rood in de linkerhoeken** → de mallet zakt weg in de hoeken/eigen zone (corner-stall).
- **Statistiek "corner-stall stappen"** → aandeel stappen dat in een hoek/achterzijde wordt wacht-gedaan zonder de puck naderen. ~2–3% is laag; veel meer duidt op corner-gedrag.
- **Goals for/against** en de heat map samen bekijken: een model kan weinig corner-stall én veel goals voor hebben.

## Hoe uitvoeren

```bash
cd "Orion Vision"
$env:PYTHONPATH = "."
python tools/heat_map_eval.py \
    --model "models/best_airhockey_model.zip" \
    --label "soup_best" \
    --opponent complex \
    --episodes 25 \
    --max-steps 600 \
    --seed 1000
```

De kaart wordt dan opgeslagen naar `research/heatmaps/soup_best.png`.

## Caveats

- **Defense-modellen** zijn getraind op een speciaal defense-env (`StaticPuckDefenseEnv` / `MovingPuckDefenseEnv`), niet op de match-env. De heat map van zo'n model op de match-env is **indicatief**, niet de doelevaluatie.
- Een vast seed (`--seed 1000`) bepaalt welke episodes meedoen — gebruik dezelfde instellingen voor de vergelijking.
- Heat map toont alleen waar de mallet **was**; de actie-verdeling (bij welke puck-situaties) kun je pas zien met extra logging — dat is nu niet in de kaart opgenomen.
