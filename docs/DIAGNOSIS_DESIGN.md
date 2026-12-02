# Underlag för nästa version av ModelDoctor

## Problem och nuläge

Nuvarande data berättar främst **vilken ändring som injicerats**, inte säkert
vilken grundorsak som gjorde att träningen misslyckades. Flera olika ändringar
kan ge liknande mätningar, och en ändring är inte automatiskt ett fel. Vi har
inte visat att enskilda valideringsexempel är omöjliga att klassificera, men
nuvarande indata saknar information som kan behövas för att skilja orsaker åt.

Ett konkret exempel finns i projektets syntetiska träningsfamilj: på uppgiften
`cnn_bars` med seed 101 har både baslinjen och körningen med aktiveringsändringen
`activation_batch_softmax` 100 % i slutlig valideringsaccuracy. De kan fortfarande
ha andra skillnader i loss och internsignaler. Samma slutsiffra ensam räcker alltså
inte för att skilja de två körningarna; exemplet bevisar inte att de är identiska.

Appen har redan tre delar: observerade mönster och manuella kontrollförslag,
konfigurationsskillnader mellan två sparade körningar, samt en separat inlärd
klassificerare som kan avstå. Den inlärda referensmodellen använder i dag inte
konfigurationsskillnaderna som modellindata. Dess publicerade 58,3 % är rå
åttaklassaccuracy på återanvänd utvecklingsvalidering, inte andelen korrekta
diagnoser som appen ger användaren. Referensen måste anges av användaren.

Tidigare försök att lägga till tillgänglig referenskod gav sämre grupperad
korsvalidering än kontrollen; det visar att mer indata behöver prövas, inte bara
antas förbättra modellen. Den tidigare Llama-modellen har dessutom ett olöst
problem där en del svar skilde sig efter omladdning.

## Föreslagen uppdelning

1. **Observera:** visa vad loggen faktiskt innehåller, hur det mäts och vad som
   saknas. Ett observerat mönster är inte ett bekräftat fel.
2. **Föreslå:** använd observerade mätningar och, när de finns, dokumenterad
   konfiguration för att föreslå områden att kontrollera. Ange att förslagen kan
   ha flera orsaker och skilj på regelbaserad observation och inlärt förslag.
3. **Kontrollera:** rekommendera ett konkret test som kan skilja hypoteser åt,
   exempelvis kontroll av viktändring efter ett optimizer-steg. Ett sådant test
   kan stärka eller försvaga en hypotes; det är inte automatiskt en verifierad fix.
4. **Avstå:** när underlag, mätdefinitioner eller tillförlitlig referens saknas,
   ska systemet kunna säga vad som saknas. Att avstå är inte ett korrekt
   kategorisvar och räknas alltid med i täckning och resultat för alla exempel.

## Information att samla innan nästa träning

Utöver mätkurvor behövs, där det är möjligt, vilken uppgift som löses,
ramverk och version, valideringssplit och mätdefinitioner, loss och outputformat,
modellstruktur och aktiveringar, optimizer och effektiv learning rate,
batchstorlek, viktinitialisering samt hur gradienter och viktuppdateringar mäts.
Saknade fält märks som saknade. Referens och jämförd körning måste ha jämförbar
uppgift och data; uppgifter om referensen är användarens påstående, inte något
appen kan bevisa. Ändringar i konfigurationen visas som ändringar, inte fel.

Nya exempel behöver bekräftade inställningar och körningsmätningar från olika
program, även giltiga ändringar som inte är fel, och kontroller där flera
orsaker är möjliga. En kontrollerad mutation kan vara ett korrekt facit för
**vilken inställning som ändrades**, men inte ensam ett facit för **grundorsak**.
Facit, källidentifierare och ändringsnamn får inte smugglas in som modellfeatures.

Att låta modellen se en konfigurationsdiff i ett dataset där varje klass alltid
är en exakt motsvarande enskild ändring kan göra uppgiften trivial utan att
förbättra diagnostik av verkliga problem. Därför måste ett sådant experiment
redovisa hur ofta ändringen i sig avslöjar kategorietiketten och även testas på
andra typer av exempel, inklusive avsiktliga ändringar och flera ändringar.

Detta är en konkret risk hos vår befintliga träningsdata: en regel som jämför
de av generatorn kända bas- och försöksinställningarna och sedan använder
generatorns fasta fält-till-kategori-mappning matchar **198 av 198** etiketter i
de två egna syntetiska träningsfamiljerna (162 procedurkörningar och 36 UCI-körningar).
Regeln är inte inlärd och undersöker inte om någonting faktiskt gick fel. Den
visar endast att facit för injicerad ändring är direkt läsbart ur just dessa
konfigurationspar. Se [granskningen](../results/short_approach/config_shortcut_audit_v1.json).

## Mätplan innan någon modell byts ut

- Jämför samma mål, exempel och programindelning för kurvor, kurvor med
  internsignaler och samma information med konfiguration. Data och referensval
  måste vara jämförbara; kontrollera även fall där konfiguration saknas.
- Mät rå kategoriaccuracy och makro-F1, per-kategori-resultat, svarsfrekvens,
  andel rätt bland avgivna svar och antal rätt av alla fall. Redovisa också
  felaktiga förslag och antal olika program per resultat. Att avstå oftare kan
  höja precisionen utan att modellen blivit bättre på alla fall.
- Välj modell och eventuella trösklar inom programindelad träning/validering.
  Reservera nya program och dataproducenter som ett senare sluttest innan deras
  utfall öppnas. Äldre validering och tidigare granskade test är inte nya
  oberoende sluttest. Dela aldrig närbesläktade körningar från samma program
  över träning och utvärdering som om de vore oberoende.
- Jämför mot enkla baslinjer, testa saknade/felaktiga fält och nya mätmetoder,
  och kontrollera att sparad modell ger samma resultat efter omladdning.
  Modellpoäng är inte automatiskt kalibrerade sannolikheter.
- Träna först när de tillkommande fälten och faciten går att använda på ett
  trovärdigt sätt. En modell ersätter appmodellen först efter kontrollerna och
  utan att selektiv precision presenteras som total accuracy.

Denna plan är en design- och mätplan, inte ett löfte om en viss accuracy eller
bevis på att ett nytt modellupplägg fungerar.

## Utforskande kontroll: vikt eller regularisering

På den återanvända appvalideringen var 31 av 35 felaktiga avgivna förslag
regulariseringsexempel som kallades viktfel. De 31 exemplen kom från tre
program. Även den tidigare programindelade träningskontrollen visade 53 sådana
förväxlingar från fem program. Dessa observationer är deskriptiva; de visar
inte vilken specifik signal som orsakar förväxlingen.

Ett nytt kort PyTorch-försök tränade därför en separat vikt/regulariserings-
specialist med hela program utanför varje träningsdel. Den fick endast stoppa
tidigare viktförslag, inte skapa en ny regulariseringsdiagnos. Den tidigare
tröskelpolicyn i detta försök var vald separat inom varje fold och är inte
exakt appens sparade policy. På de 9 920 återanvända träningsexemplen gav
den tidigare policyn 1 470 förslag: 1 282 rätt och 188 fel. En utforskad variant
(15 epoker, tröskel 0,5) gav 1 378 förslag: 1 271 rätt och 107 fel. De
regulariseringsexempel som kallades viktfel minskade från 53 till 26; de 27
stoppade kom från tre program. Totalt stoppades även 11 korrekta förslag, alla
från ett program. 44 av de 92 stoppade förslagen kom från ett annat program.

Försöket kan öka precisionen genom att **avstå oftare**; antalet rätta förslag
minskade och detta är inte högre accuracy på alla fall. Nio kombinationer av
epoker och trösklar granskades på samma data, och vi kände till tidigare
resultat när idén togs fram. Resultatet är därför utforskande, inte ett
självständigt bevis eller skäl att ändra appen. En ny och förutbestämd utvärdering
på andra program behövs. Maskinläsbara siffror och varje out-of-fold-poäng finns i
[`regularization_weight_gate_v2`](../results/short_approach/regularization_weight_gate_v2/report.json).
