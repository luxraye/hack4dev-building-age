# Informal visual audit: building-age model errors, Amsterdam

**Method.** 15 squares labelled `misclassified_high_conf` (true class 2 = 1945-84, predicted 1/3/4 with confidence > 0.99) and 10 randomly drawn correctly-classified class-2 squares, taken from `R/R_audit_class2_n25.csv`. At most 3 errors come from the oil-tank cluster near 52.406N 4.769E. Each 30 m square centre was looked at in Google Maps satellite (zoom 19) and, where a pano existed, Street View (nearest pano, which can sit a few tens of metres away). One analyst, one look per square, no measurement.
**This is an informal visual audit, not ground truth.** Judgements of apparent era and error reason are subjective; confidence is stated per row. Row id = data row number in the CSV (1-based, excluding header). Classes: 1 <1945, 2 1945-84, 3 1984-2004, 4 2004-24. "Mixed" = apparent mix of eras in view.

## A. Misclassified, high confidence (15)

| id | lat | lon | true | pred | mean yr | What I see | Apparent era | Mixed | Likely reason | Conf |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 52.406283 | 4.769067 | 2 | 4 | 1982 | Satellite: giant circular oil storage tanks, no housing. No Street View | n/a (industrial) | n | industrial/non-residential | high |
| 4 | 52.406553 | 4.769078 | 2 | 4 | 1982 | Same tank farm, tanks and pipe racks. No Street View checked | n/a (industrial) | n | industrial/non-residential | high |
| 34 | 52.406789 | 4.771292 | 2 | 4 | 1982 | Tank farm, tanks beside a container/vehicle yard | n/a (industrial) | n | industrial/non-residential | high |
| 2 | 52.322894 | 4.959439 | 2 | 4 | 1973 | School complex (primary school, childcare) with solar panels, modern row houses around; SV: ribbed-concrete block 1970s-80s style | 1945-84 school, renovated/adjacent newer | y | non-residential building + renovation/solar; surrounding new build | low |
| 7 | 52.328757 | 4.880886 | 2 | 4 | 1962 | Low flat-roofed municipal yard / depot buildings with solar roofs in a wooded park. No SV | unclear (utility) | n | industrial/non-residential | med |
| 9 | 52.335984 | 4.934476 | 2 | 3 | 1975 | Large flat-roof bakery/warehouse on business park; SV: white clad logistics hall | 1984-2004 cladding | n | industrial/non-residential, re-cladding | med |
| 12 | 52.354348 | 4.866113 | 2 | 1 | 1973 | Vondelpark edge: pre-war brick blocks and villas on Koningslaan plus a few newer infill buildings; SV: ornamented pre-war brick | pre-1945 with infill | y | mixed-age block; label looks wrong or driven by one 1970s building | med |
| 13 | 52.375679 | 4.864808 | 2 | 1 | 1966 | Large 1960s-style slab/hall buildings along a canal and main road (college, leisure venue); SV only interior | 1945-84 large non-residential | n | industrial/non-residential (large institutional block); model unclear | low |
| 14 | 52.41196 | 4.856193 | 2 | 4 | 1949 | Oil tanks at Petroleumhavenweg. No SV | n/a (industrial) | n | industrial/non-residential | high |
| 15 | 52.382303 | 4.820565 | 2 | 1 | 1955 | Parallel 4-storey brick gallery-flat slabs with green strips (Nieuwenhuijsenstraat); SV plain 1950s brick with balconies | 1945-84 | n | model wrong, looks clearly 1945-84 | high |
| 17 | 52.323029 | 4.867876 | 2 | 1 | 1963 | 1960s school (CSB) hidden under trees; SV interior of school | 1945-84 school | n | non-residential; model wrong | med |
| 21 | 52.39428 | 4.813562 | 2 | 3 | 1967 | Very large industrial hall roof (port/Westpoort) | n/a (industrial) | n | industrial/non-residential | high |
| 22 | 52.371275 | 4.835977 | 2 | 3 | 1959 | Large sawtooth-roof workshop hall (tram depot); SV nearby: modern offices and old brick | 1945-84 industrial | y | industrial/non-residential | high |
| 29 | 52.393048 | 4.840849 | 2 | 1 | 1974 | Large glass-domed round office building with solar; SV overgrown road | modern/unclear | n | industrial/non-residential; label looks wrong (atrium building) | low |
| 38 | 52.370803 | 4.883113 | 2 | 1 | 1949 | Prinsengracht: dense 17th-19th c. canal houses, gabled, ornamented brick | pre-1945 (much older) | n | label looks wrong (1949 is not plausible); model right | high |

## B. Correctly classified class 2 (10)

| id | lat | lon | true | pred | mean yr | What I see | Apparent era | Mixed | Note | Conf |
|---|---|---|---|---|---|---|---|---|---|---|
| 51 | 52.324504 | 4.943661 | 2 | 2 | 1984 | Long brick gallery-flat block around courtyard, Odijkstraat; SV plain brick | 1945-84 (late) | n | typical late-slab | high |
| 53 | 52.361091 | 4.778717 | 2 | 2 | 1976 | Wooded park edge with small parking area, hardly any buildings; no SV | unclear | n | non-residential; correct by luck | low |
| 54 | 52.322994 | 4.870076 | 2 | 2 | 1960 | Terraced brick row houses with garages along canal; SV 1960s low-rise | 1945-84 | n | typical | high |
| 56 | 52.383193 | 4.797679 | 2 | 2 | 1955 | Dense 1950s brick row houses, pitched red roofs, shared green; SV same | 1945-84 | n | typical | high |
| 58 | 52.294217 | 4.98061 | 2 | 2 | 1981 | Brick apartment blocks in green space, Schalkwijkpad; SV mostly trees | 1945-84 (late) | n | typical | med |
| 60 | 52.405123 | 4.912801 | 2 | 2 | 1969 | Long gallery-flat slabs with courtyards, Tjalkstraat | 1945-84 | n | textbook | high |
| 62 | 52.413007 | 4.788304 | 2 | 2 | 1969 | Low-rise cream-brick offices at terminal, parking; SV 1970s offices | 1945-84 non-residential | n | correct on industrial site | med |
| 66 | 52.371059 | 4.917499 | 2 | 2 | 1970 | Stepped gallery-flat block with green roofs next to older houses by canal; SV concrete galleries | 1945-84 | y | 1970s block in historic setting | med |
| 70 | 52.380718 | 4.853119 | 2 | 2 | 1950 | Post-war brick rows (Hertspieghelweg) plus garages/workshop yard | 1945-84 | y | partly commercial yard | med |
| 73 | 52.389045 | 4.955754 | 2 | 2 | 1964 | Post-war brick rows and garage courts, a few newer villas | 1945-84 | y | typical residential | med |

## Reason counts

| Category | Errors (15) | Correct (10) |
|---|---|---|
| Industrial / non-residential (incl. schools, offices, depots) | 11 (ids 1,4,34,7,9,13,14,17,21,22,29) | 3 (53,62,partly 70) |
| Mixed-age block | 1 (12) | 0 (3 mixed but still right) |
| Renovation / adjacent new build + school | 1 (2) | 0 |
| Label looks wrong | 1 (38) | 0 |
| Model wrong on clear 1945-84 housing | 1 (15) | 0 (7 typical 1945-84 housing) |

Counts are approximate and several rows have more than one plausible reason; each row is assigned its primary one.
