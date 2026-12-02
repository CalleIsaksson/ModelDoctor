# Förberedelser inför nästa träning

Status: förberett, ingen ny träning startad. Sluttestets CSV har inte öppnats av granskningen.

Kontrollerat 11,841 tränings- och valideringsexempel mot publicerat källmanifest, inputhashar och datasetets checksumma.
Inga nya data har lagts till, inga etiketter har ändrats och uppdelningen är bevarad.
Kontrollen verifierar publicerade annotationsuppgifter, inte att mutationen är en synlig eller entydig rotorsak.

| Kategori | Träningsloggar | Träningsprogram | Valideringsloggar | V2 recall |
| --- | ---: | ---: | ---: | ---: |
| no_injected_fault | 3010 | 38 | 637 | 35.64% |
| hyperparameter_fault | 1951 | 20 | 224 | 33.48% |
| layer_fault | 937 | 39 | 193 | 0.52% |
| loss_fault | 1642 | 9 | 306 | 42.81% |
| activation_fault | 146 | 1 | 24 | 0.00% |
| optimization_fault | 880 | 10 | 180 | 55.00% |
| weight_fault | 1271 | 35 | 225 | 57.78% |
| regularization_fault | 177 | 8 | 38 | 55.26% |

## Skillnader i observerade signaler

Tabellen räknar loggar där signalens observerade maxvärde är större än noll. Det är inte ett separat facit.

| Signal | Träning | Validering |
| --- | ---: | ---: |
| dying_relu | 3083/10014 | 85/1827 |
| gradient_explode | 1121/10014 | 33/1827 |
| gradient_vanish | 6897/10014 | 1292/1827 |
| saturated_activation | 0/10014 | 0/1827 |

Signalerna har olika fördelning mellan källprogrammen i träning och validering.
De förekommer även i körningar utan injicerade fel. Detta motiverar en separat inputablation;
det bevisar inte vad som orsakade modellens misstag.

Aktiveringsfel representeras av endast ett träningsprogram. Lagerfel har bredare programtäckning
men nuvarande input beskriver bara arkitekturfamilj, inte den fullständiga lagerkonfigurationen.

En granskningskö med 24 felklassificerade fall och exempel på baslinjer från samma program finns i review_queue.csv.
Dessa baslinjer är jämförelsefall, inte verifierade matchade kontrollförsök. Manuell granskning återstår.
Råarkivet finns inte lokalt; denna genomgång granskar förberedda input och publicerade annotationsuppgifter.

## Utvärdering och stopp

V2:s punktresultat förbättrades, men valideringen innehåller endast åtta oberoende källprogram.
Den befintliga utforskande osäkerhetsberäkningen för macro F1-skillnaden mot CPU omfattar både negativa och positiva värden.
Ingen säker generell fördel är fastställd. Sluttestet sparas till ett senare slutligt benchmark.

Stoppschemat har rättats: närliggande stegkontroller undviks före/efter epokgränser,
och två täta kontroller kan inte förbruka två stoppchanser. Bästa checkpoint kan fortfarande sparas vid varje förbättring.
Checkpointval efter macro F1 finns som separat valbar inställning. Det genererar svar vid varje kontroll och kostar extra tid.

## Rekommenderad ordning

1. Kör ett kontrollerat försök med samma data och hyperparametrar som V2, enbart med rättat stoppschema.
2. Jämför därefter separat checkpointval med macro F1. Ändra inte samtidigt inlärningstakt eller sampling.
3. Granska inputsignalerna och förbered en separat ablation av flaggor med stora källskillnader.
4. Prioritera nya oberoende aktiveringsprogram och granskade lagerfel/baslinjepar innan ett större träningsprojekt.

Kommandon och mål för separata experiment finns i experiment_plan.json. Ingen av dem har körts.

Se även [observationer i konkreta fall](CASE_NOTES.md) och
[prestandamätningen utan träning](PERFORMANCE.md). Verifiering sammanfattas i verification.json.
