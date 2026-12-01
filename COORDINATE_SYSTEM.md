# Orion Vision — Coördinaten- en assenstelsel

## PLC- en NUC-coördinaten

De PLC is leidend. Posities zijn millimeters (`GVL_Machine.pose.rX/rY`) en
doelsnelheden zijn millimeters per seconde (`rTargetVx/rTargetVy`). De
coördinaten worden bekeken vanaf achter het eigen robotdoel.

| As | Positieve richting | Fysieke aanslagen | Veilige PLC-speellimieten |
| --- | --- | --- | --- |
| X (breedte) | Naar rechts | `-462.5` tot `+462.5` mm | `-442.5` tot `+442.5` mm |
| Y (lengte) | Naar voren, richting tegenstander | `-20.0` tot `+810.0` mm | `0.0` tot `+790.0` mm |

`X = 0` is het midden van de breedte. `Y = -20 mm` is de fysieke achterwand;
de positieve Y-as wijst naar voren. Na homing is het doel `X = 0, Y = 395 mm`.
De NUC gebruikt voor edge-guarding nog 2 mm extra marge binnen de veilige
PLC-speellimieten: X `[-440.5, +440.5]` mm en Y `[2.0, 788.0]` mm. De
NUC-edge-deceleratie is `8000 mm/s²` (`8.0 m/s²`); de PLC bewaakt met
`6000 mm/s²` (`6.0 m/s²`).

## Snelheden

- `rTargetVx`: rechts maximaal `+1500 mm/s`; links maximaal `-1500 mm/s`.
- `rTargetVy`: naar voren maximaal `+1800 mm/s`; naar achteren maximaal
  `-1500 mm/s`.
- De gecombineerde H-bot-limiet is `|Vx| + |Vy| <= 2400 mm/s`.
- De maximale malletacceleratie is `7.0 m/s²`.

## Tafel, robot en AI-assen

De volledige tafel is `1940 mm` lang bij `1020 mm` breed. AI-toestanden zijn in SI-eenheden en gebruiken `[lengte, breedte]`. Positieve
AI-lengte wijst naar de tegenstander en is dus gelijkgericht aan PLC `+Y`;
positieve breedte wijst naar rechts en is gelijkgericht aan PLC `+X`. Het
fysieke achterwandpunt `PLC Y = -20 mm` correspondeert met de achterste
tafellijn op AI-lengte `-0.970 m`. De PLC-robotpositie wordt daarom omgerekend
met `AI_lengte = (PLC_Y - 395) / 1000` meter en `AI_breedte = PLC_X / 1000`
meter. Het veilige PLC-bereik komt overeen met AI-lengte `[-0.395, +0.395] m`;
het NUC-bereik met `[-0.393, +0.393] m`.

De NUC-robotwerkruimte is daardoor AI-lengte `[-0.393, +0.393] m` en breedte
`[-0.4405, +0.4405] m`. De PLC krijgt snelheden rechtstreeks in zijn asrichting:
`Vx = breedtesnelheid` en `Vy = lengtesnelheid`.

De tafel- en objectafmetingen staan centraal in
`Orion Vision/core/coordinate_contract.py`:

- Tafel: `1.940 m × 1.020 m`.
- Mallet: diameter `95.0 mm`, straal `47.5 mm`.
- Puck: diameter `73.0 mm`, straal `36.5 mm`.
- Contactafstand hart-op-hart: `84.0 mm`.

## Gedeelde 12D observatie

`physical_state_to_observation` wordt door de trainingomgeving en de
gekalibreerde live SAC/PPO-adapter gebruikt. De normalisatie is gebaseerd op de
volledige fysieke tafel, niet op alleen het robotwerkgebied:

1. `[0:2]` puckpositie `[lengte, breedte]` gedeeld door de halve tafelafmetingen
   (`0.970 m`, `0.510 m`).
2. `[2:4]` pucksnelheid gedeeld door `5.0 m/s`.
3. `[4:6]` tegenstanderpositie gedeeld door de halve tafelafmetingen; zonder
   marker staat de tegenstander op `(0.36 * veldlengte, 0)`.
4. `[6:8]` robotpositie gedeeld door de halve tafelafmetingen. PLC-pose wordt
   eerst omgerekend naar dezelfde gecentreerde fysieke tafelpositie.
5. `[8:10]` puckpositie minus robotpositie gedeeld door de volledige
   tafelafmetingen (`1.940 m`, `1.020 m`).
6. `[10:12]` puck- minus robotsnelheid gedeeld door `7.4 m/s` (pucklimiet plus
   de nieuwe H-bot-snelheidslimiet).

Alle waarden worden naar `[-1, 1]` begrensd. De PLC-robotvelocity wordt
omgezet met dezelfde richting als de positie: positief PLC `Vy` is positieve
AI-lengtesnelheid.

De OPC-UA-tags `GVL.rActualVx` en `GVL.rActualVy` bevatten momenteel volgens de
PLC-implementatie posewaarden (`ctrl.pose.rX/rY`), geen snelheden. De
homingdiagnoselogger schrijft deze daarom als ruwe tagwaarden weg en labelt ze
niet als gemeten snelheid.
Start de read-only logger vanuit `Orion Vision` met
`python -m tools.diagnose_homing`; hij schrijft iedere 100 ms een CSV-sample.

De 4-punts camerakalibratie gebruikt fysieke hoekvolgorde: eigen-doel links
(`X-`), eigen-doel rechts (`X+`), tegenstander rechts (`X+`), tegenstander
links (`X-`), gezien vanaf achter het eigen doel. Dit maakt de handmatige
homografie onafhankelijk van camera-rotatie of spiegeling. De automatische
kalibratie houdt voor de gemonteerde landscape-camera rekening met `+X`
richting beeld-onder. De volledige tafel loopt van `-0.970 m` tot `+0.970 m`
in cameraruimte. Oude opgeslagen kalibraties met de beeldhoekvolgorde moeten
opnieuw worden gemaakt. De fysieke coördinatenreferentie staat ook in
[`docs/coordinate_reference.md`](docs/coordinate_reference.md).
