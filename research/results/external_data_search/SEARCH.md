# Sökning efter kompletterande träningsloggar

Sökning och lokal kontroll genomförd 2026-10-31. Ingen modellträning har körts.
Åtta offentliga forskningsarkiv granskades. 74 utvalda dokument och datafiler
hämtades, sammanlagt cirka 1,1 MB. Varje hämtad fil verifierades mot Git-objektet
i en låst källversion. Hämtad kod och pickle-filer har inte körts eller laddats.

## Konkret fynd: DynFault

Källa: [Evaluation-Strategy-Gap-Study](https://github.com/SigmaJahan/Evaluation-Strategy-Gap-Study),
låst revision `7a63a2aaf4f4aef375f2db35928d5553813e60e9`.
[Författarens studie](https://arxiv.org/abs/2606.26492) beskriver programhållna
utvärderingar av denna samling träningsloggar.

Det publicerade filindexet innehåller 90 aktiveringsloggar från två källprogram:

| Källprogram | Aktiveringsloggar | Förhållande till vårt dataset |
| --- | ---: | --- |
| 64151679 | 45 | Redan ett träningsprogram, men utan aktiveringsexempel i vår nuvarande träning |
| 50481178 | 45 | Ligger i vår frysta valideringsgrupp och får inte flyttas till träning |

De 45 loggarna från 64151679 är hämtade och normaliserade. Samtliga har
strikt ökande epoker och matchar publicerad kategori och programidentitet.
De omfattar 8–20 epoker och ger ingen träff på befintliga fullständiga inputhashar
eller samplade kärnkurvor. Arkitekturfamiljen FNN kontrollerades mot befintlig
källmetadata för samma StackOverflow-program.

De skulle öka aktiveringstäckningen från **146 till 191 träningsloggar** och
från **ett till två träningsprogram för denna kategori**, om de senare antas.
De tillför inte ett nytt program till den totala programlistan, och detta är
fortfarande en begränsad bredd för aktiveringsfel.

### Varför de ligger separat

Källans äldre loggschema saknar åtta av våra mätfält:
`adjusted_lr`, `gradient_max`, `gradient_median`, `gradient_min`, `mean_activation`,
`mean_grad`, `std_activation` och `std_grad`. Dessa bevaras som saknade värden,
inte nollor. HVP- och vektorkolumner från källan används inte som ersättning.

Alla nya prioriterade kandidater har samma kategori och saknade fält. En direkt
inblandning kan därför skapa en genväg där modellen känner igen källa eller
saknad telemetri i stället för felet. Nästa datatest behöver en gemensam
signalrepresentation och jämförelsefall från andra kategorier/baslinjer.

Någon uttrycklig datalicens eller återanvändningsvillkor hittades inte i det
låsta arkivets filindex eller README. Vi tilldelar därför inte filerna en egen
licens och beskriver dem inte som färdiga för produktens träning.

Kandidaterna ligger i `data/external_candidates/prepared/modeldoctor_candidates.csv`,
med separat `provenance.json`. De är inte inblandade i det aktiva datasetet.

## Övriga granskade källor

| Källa | Vad som hittades | Bedömning för nuvarande uppgift |
| --- | --- | --- |
| [Deep4ge](https://github.com/SigmaJahan/deep4ge) | Samma revision som vi redan använder | Ingen ny data |
| [DeepFD](https://github.com/ArabelaTso/DeepFD) | Exempelloggar för två program; Apache-2.0 i arkivet | Det nya programmet 59282996 har publicerat epokfel, inte aktiveringsfel. Loggen har bara loss/metric-kurvor. Det andra programmet är reserverat i vårt sluttest och har flera fel samtidigt. |
| [DEFault](https://github.com/SigmaJahan/DEFault-DNN-Debugging) | PixelCNN-logg med tio epoker och fullständigare telemetri | Fallstudien anger flera samtidiga kategorier: loss, hyperparametrar och lager. Kan inte tilldelas en enda av våra klasser utan ändrat facit/uppgift. |
| [AUTOTRAINER](https://github.com/shiningrain/AUTOTRAINER) | Resultattabeller och extern arkivlänk | Tabellerna är sammanfattningar av problem/reparationer, inte en kompatibel uppsättning per-epok-loggar med vårt mutationsfacit. |
| [DeepDiagnosis](https://github.com/DeepDiagnosis/ICSE2022) | Exempelloggar och symptom-/reparationsresultat | Symptom som vanishing gradient är inte samma sak som verifierad aktiveringsmutation. Inga färdiga extra aktiveringsmål accepterades. |
| [DeepLocalize](https://github.com/Wardat-ISU/DeepLocalize) | Kodbenchmark och vissa projektspecifika resultat/loggar | Ingen kompatibel samling med entydigt mutationsfacit verifierades vid denna granskning. |
| [Bug-Localization-Challenges-DL](https://github.com/SigmaJahan/Bug-Localization-Challenges-DL) | Felrapporter, lokaliseringsresultat och analyser | Annan uppgift än att klassificera våra träningskurvor; inte direkt träningsinput |

Sökningen omfattade även publicerade arbeten om Deep4Deep. Ingen ytterligare
nedladdningsbar, kompatibel loggsamling verifierades där under genomgången.

## Kontroller och fortsatt arbete

- Ingen ny träning startad. Inga externa program körda.
- Aktiva train/validation/test-CSV:er är byte-för-byte oförändrade.
- Frysta program-ID:n används för att avvisa överlapp mellan källor.
- Fingeravtryck från befintliga uppdelningar användes enbart för dubblettkontroll;
  sluttestets etiketter analyserades inte och sluttestet poängsattes inte.
- Fyra riktade importtester passerar: saknad telemetri, ogiltiga epoker,
  reserverade program och dubblettkontroll oberoende av label/telemetri.

Det finns alltså ett konkret tillskott att arbeta vidare med, men ingen ny
aktiverad träningsdata ännu. Prioritera klarlagda återanvändningsvillkor och ett
kontrollerat gemensamt signalschema för DynFault. För större täckning behövs
ytterligare oberoende aktiveringsprogram, gärna även CNN/RNN, med baslinjer och
verifierbara felinjektioner. Dessa körningar har inte genererats här.

Maskinläsbara kontroller finns i `candidate_report.json`. Källversioner och
nedladdningshashar finns under `data/external_candidates`.
