# Llama v5: svar per kategori

Sparad modell efter omladdning, 1 827 exempel i återanvänd utvecklingsvalidering. Ej ett oberoende sluttest. Modellen använder en logg, till skillnad från appens referensmodell. Facit anger injicerad ändring och är inte automatiskt bevis för ett verkligt fel.

**Totalt:** 1827 exempel. **Rätt:** 691 av 1827 (37.8 %).

Procenten i varje tabell räknas av alla exempel med just det facit. Diagonalen är antalet rätt; modellen kan även avstå eller ge ett otolkat svar.

## Träffsäkerhet per kategori

| Facit | Rätt / antal | Andel rätt |
| --- | ---: | ---: |
| Ingen injicerad ändring | 151 / 637 | 23.7 % |
| Hyperparameter | 0 / 224 | 0.0 % |
| Lager | 51 / 193 | 26.4 % |
| Lossfunktion | 205 / 306 | 67.0 % |
| Aktivering | 0 / 24 | 0.0 % |
| Optimering | 73 / 180 | 40.6 % |
| Viktinitialisering | 179 / 225 | 79.6 % |
| Regularisering | 32 / 38 | 84.2 % |

## Facit: Ingen injicerad ändring

637 exempel; 151 rätt (23.7 %).

| Modellens svar | Antal | Andel inom kategorin |
| --- | ---: | ---: |
| Ingen injicerad ändring | 151 | 23.7 % |
| Hyperparameter | 0 | 0.0 % |
| Lager | 147 | 23.1 % |
| Lossfunktion | 116 | 18.2 % |
| Aktivering | 0 | 0.0 % |
| Optimering | 144 | 22.6 % |
| Viktinitialisering | 3 | 0.5 % |
| Regularisering | 76 | 11.9 % |

## Facit: Hyperparameter

224 exempel; 0 rätt (0.0 %).

| Modellens svar | Antal | Andel inom kategorin |
| --- | ---: | ---: |
| Ingen injicerad ändring | 5 | 2.2 % |
| Hyperparameter | 0 | 0.0 % |
| Lager | 41 | 18.3 % |
| Lossfunktion | 76 | 33.9 % |
| Aktivering | 0 | 0.0 % |
| Optimering | 102 | 45.5 % |
| Viktinitialisering | 0 | 0.0 % |
| Regularisering | 0 | 0.0 % |

## Facit: Lager

193 exempel; 51 rätt (26.4 %).

| Modellens svar | Antal | Andel inom kategorin |
| --- | ---: | ---: |
| Ingen injicerad ändring | 30 | 15.5 % |
| Hyperparameter | 0 | 0.0 % |
| Lager | 51 | 26.4 % |
| Lossfunktion | 38 | 19.7 % |
| Aktivering | 4 | 2.1 % |
| Optimering | 51 | 26.4 % |
| Viktinitialisering | 2 | 1.0 % |
| Regularisering | 17 | 8.8 % |

## Facit: Lossfunktion

306 exempel; 205 rätt (67.0 %).

| Modellens svar | Antal | Andel inom kategorin |
| --- | ---: | ---: |
| Ingen injicerad ändring | 42 | 13.7 % |
| Hyperparameter | 0 | 0.0 % |
| Lager | 16 | 5.2 % |
| Lossfunktion | 205 | 67.0 % |
| Aktivering | 0 | 0.0 % |
| Optimering | 26 | 8.5 % |
| Viktinitialisering | 6 | 2.0 % |
| Regularisering | 11 | 3.6 % |

## Facit: Aktivering

24 exempel; 0 rätt (0.0 %).

| Modellens svar | Antal | Andel inom kategorin |
| --- | ---: | ---: |
| Ingen injicerad ändring | 0 | 0.0 % |
| Hyperparameter | 0 | 0.0 % |
| Lager | 9 | 37.5 % |
| Lossfunktion | 4 | 16.7 % |
| Aktivering | 0 | 0.0 % |
| Optimering | 8 | 33.3 % |
| Viktinitialisering | 2 | 8.3 % |
| Regularisering | 1 | 4.2 % |

## Facit: Optimering

180 exempel; 73 rätt (40.6 %).

| Modellens svar | Antal | Andel inom kategorin |
| --- | ---: | ---: |
| Ingen injicerad ändring | 21 | 11.7 % |
| Hyperparameter | 0 | 0.0 % |
| Lager | 20 | 11.1 % |
| Lossfunktion | 12 | 6.7 % |
| Aktivering | 0 | 0.0 % |
| Optimering | 73 | 40.6 % |
| Viktinitialisering | 3 | 1.7 % |
| Regularisering | 51 | 28.3 % |

## Facit: Viktinitialisering

225 exempel; 179 rätt (79.6 %).

| Modellens svar | Antal | Andel inom kategorin |
| --- | ---: | ---: |
| Ingen injicerad ändring | 3 | 1.3 % |
| Hyperparameter | 0 | 0.0 % |
| Lager | 6 | 2.7 % |
| Lossfunktion | 0 | 0.0 % |
| Aktivering | 0 | 0.0 % |
| Optimering | 6 | 2.7 % |
| Viktinitialisering | 179 | 79.6 % |
| Regularisering | 31 | 13.8 % |

## Facit: Regularisering

38 exempel; 32 rätt (84.2 %).

| Modellens svar | Antal | Andel inom kategorin |
| --- | ---: | ---: |
| Ingen injicerad ändring | 1 | 2.6 % |
| Hyperparameter | 0 | 0.0 % |
| Lager | 1 | 2.6 % |
| Lossfunktion | 0 | 0.0 % |
| Aktivering | 0 | 0.0 % |
| Optimering | 0 | 0.0 % |
| Viktinitialisering | 4 | 10.5 % |
| Regularisering | 32 | 84.2 % |
