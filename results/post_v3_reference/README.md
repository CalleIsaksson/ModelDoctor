# Efterarbete köat efter andra träningen

Användaren bad 2026-11-01 att förbättringarna görs före nästa körning om det är
motiverat, annars efter den andra. Beslutet är att slutföra det förberedda
kontrollerade försöket med 162 tillagda referensexempel först. Inga input- eller
träningsändringar görs under den pågående jämförelsen.

`post_training_improvements.py` körs som en separat dold bakgrundsprocess.
`process.json` visar att den väntar på att `deep4ge_v3_reference` ska vara klar
och att dess processlås ska vara släppt. Misslyckad eller avbruten träning
stoppar efterarbetet. Tillfälligt skydd mot automatiskt viloläge hålls aktivt
under väntan och efterarbetet och släpps när processen avslutas.

Efterarbetet:

1. Granskar den färdiga jämförelsen, fel per kategori/källprogram och täckning
   från oberoende källfamiljer. Syntetiska referensvarianter räknas fortsatt
   som en gemensam familj.
2. Jämför V2 och kontrollen för reproducerbarhet. Båda valde steg 1000 men
   tidiga tränings-/valideringsförluster skiljer sig; skillnaden i slutresultat
   tillskrivs därför inte automatiskt stoppschemat.
3. Kör två fasta CPU-referenser med identiska Random Forest-inställningar
   (200 träd, djup 12, 2 CPU-arbetare, seed 42). Enda skillnaden är att
   dying_relu och gradient_explode tas bort i ena varianten. Förbehandling
   anpassas enbart på respektive träningsfold. Fem foldar håller hela
   källfamiljer åtskilda. Validering rapporteras separat och styr inte valet.
4. Förbereder en separat dataversion för ett framtida inputförsök. Alla övriga
   mätningar, etiketter och källgrupper bevaras. Även testets input genomgår
   exakt samma mekaniska transform, men inga testprediktioner eller analyser
   av testutfall görs. Konflikter och läckage efter transform blockerar
   kandidaten; inga rader raderas för att kringgå kontrollen.
5. Skriver två separata försöksalternativ: checkpointval efter macro F1, eller
   input utan de två flaggorna. Ingen tredje ModelDoctor-träning startas.
   Inputprofilen behöver även kopplas till framtida adaptermetadata och
   råloggsinferens före produktanvändning.
6. Dokumenterar vilka nya oberoende program och uppmätta konfigurationsfält
   som behöver samlas in. Saknad lagerinformation fabriceras inte.

Resultaten hamnar i `RESULTAT.md`, `error_review.json`,
`reproducibility_review.json`, `cpu_input_screen.json`,
`next_experiments.json` och `collection_requirements.json`.
En förberedd inputvariant är ett experiment, ingen verifierad kvalitetsförbättring.

Sju riktade tester passerade före köläggning, inklusive verkliga fillås,
konfliktkontroll och ett komplett litet CPU-prov av rapport-/dataflödet.
Den installerade scikit-learn-versionen är 1.9.1, samma som den historiska
CPU-referensens. Biblioteket ligger isolerat i `.analysis-deps`.

En automatisk godkännandegranskning avvisade en föreslagen rekursiv ändring av
bibliotekets filrättigheter; inga rättigheter ändrades. Testerna kördes därefter
godkänt med användarens vanliga konto, som redan har läsrättighet. Samma
körningskontext används för bakgrundsanalysen.

För att återstarta efter att efterarbetsprocessen har avslutats:

```powershell
& 'C:\Users\carl\.vscode\Projects\ModelDoctor\.venv\Scripts\python.exe' -u post_training_improvements.py
```

Om den begränsade projektprocessen inte kan läsa `.analysis-deps`, använd en
vanlig PowerShell-session under det befintliga användarkontot; ändra inte
filrättigheter för detta. Färdiga kandidatdata och rapporter skrivs inte över.
