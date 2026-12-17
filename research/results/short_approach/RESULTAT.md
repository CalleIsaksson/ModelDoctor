# Kortare träning och referensbaserad analys

## Resultat

Den nya modellen är CatBoost med numeriska mätvärden och skillnader mot en
användarvald, känd referenskörning från samma program och dataset. Den behöver
därför mer information än de tidigare modellerna som bara såg en körning.
Välj en referens utan det undersökta felet; appen kan inte verifiera det åt dig.

På 1 827 valideringsexempel från åtta program som inte ingick i träningen:

| Mått | Resultat |
| --- | ---: |
| Accuracy för alla åtta kategorier | 58,29 % |
| Makro-F1 för alla åtta kategorier | 0,366 |
| Säkrare förslag: andel exempel som får ett svar | 431 av 1 827, 23,6 % |
| Säkrare förslag: korrekta av dem som får ett svar | 396 av 431, 91,9 % |

De två sista raderna beskriver inte total accuracy. Appen visar bara förslag
för loss- och viktfel när deras tröskel uppnås, och säger annars att den är
osäker. Den förklarar aldrig en körning felfri. Av förslagen matchade 185 av
185 loss-kategorin och 211 av 246 vikt-kategorin. Loss-resultaten kommer från
bara två valideringsprogram. Alla 24 aktiveringsfel missades i klassificeringen.

Trösklarna valdes med gruppindelad korsvalidering på träningsprogrammen, men
vilka kategorier som tillåts valdes *efter* att samma utvecklingsvalidering
granskats. Därför är 91,9 % ett utvecklingsresultat, inte en oberoende skattning
av framtida precision. Åtta program är dessutom ett begränsat underlag.
Detta stycke avser utvecklingsvalidering. Det separata sluttestet utvärderades
senare med modellen och policyn låsta i förväg, enligt avsnittet nedan.

## Låst sluttest

Appens befintliga modell, trösklar, mätkrav och kodhashar frystes innan
sluttestet lästes. Av 2 139 exempel från nio program hade 1 709 exempel från
sju program både en känd separat referens och tillräckliga mätningar. Övriga
430 exempel saknade mätningar som appen kräver. På de 1 709 tillgängliga fallen
var accuracy för alla åtta kategorier **50,9 %** och makro-F1 **0,360**. Alla
142 aktiveringsfall i detta urval missades av åttaklassmodellen.

Appens selektiva policy gav förslag i 263 fall; 261 stämde med den publicerade
kategorin. Det är **99,2 % precision bland förslagen**, med 15,4 % täckning av
de 1 709 tillgängliga fallen och **12,3 % av samtliga 2 139 testfall**. Förslagen
kom från fem program och avsåg bara loss eller vikter; lossförslagen kom från
endast ett program. Detta är separata program från samma benchmark med känd
referens, inte en prövning på nya verkliga användare eller verifierade
grundorsaker. Utvärderingen får inte användas för modellval och därefter
beskrivas som ett fortsatt oberoende sluttest.

Modell- och policyhashar samt resultat per program finns i
[`frozen_manifest.json`](../independent_holdout_v1/frozen_manifest.json) och
[`report.json`](../independent_holdout_v1/report.json).

Tidigare Llama V2 fick 37,44 % accuracy och 0,337 makro-F1 på samma
valideringsmängd utan referenskörning. Den skillnaden blandar modellval och
extra indata. I en separat jämförelse med samma träningsrader och gruppindelning
fick en modell utan referens 36,56 % på validering och motsvarande modell med
referens 58,95 %. Dessa två använder samma utvärderingsexempel men olika indata.

En separat tvåklassmodell testade endast om ett injicerat fel fanns: 68,75 %
accuracy mot 65,13 % för att alltid gissa fel. Den kan inte jämföras direkt
med åttaklassresultatet och används inte i appen.

## Fortsatt utveckling

### Nya datakällor och låst test

Ytterligare uppmätta körningar har samlats in med tre separata datasetdelar:
36 för träning på handskrivna siffror, 36 för utveckling på vindata och 72 för
ett låst test på iris- och bröstcancerdata. Ingångsdatan är verklig, men
modellprogrammen och de injicerade inställningsändringarna är skapade för detta
experiment. Facit anger vilken ändring som gjordes, inte att ett verkligt fel
har observerats. Samma generator, feltyper och mätmetod används i alla delar.

Efter att modellerna låsts fick den befintliga modellen 62 av 72 rätt och en
försöksmodell tränad med de nya sifferkörningarna fick 64 av 72 rätt. Båda
identifierade alla 16 kontrollerade aktiveringsändringar. Det är lovande på
just detta lilla, närbesläktade test, men motbevisar inte att modellerna missade
aktiveringsfallen i Deep4ge. Den nya datan förbättrade inte aktiveringsrecall
på Deep4ges gruppindelade träningsprogram. Försöksmodellen är inte aktiverad i appen.
[Nya testets rapport](../uci_frozen_holdout_v1/SUMMARY.md) beskriver villkoren.

En separat liten PyTorch-modell tränades också på RTX-kortet i korta omgångar.
Dess bästa gruppindelade makro-F1 på tidigare träningsprogram var 0,2915 jämfört
med 0,4384 för den befintliga trädmodellen. På den återanvända Deep4ge-
valideringen nådde PyTorch-modellen 46,8 % accuracy och 0,390 makro-F1. Den gav
alltså ett blandat men sammantaget inte tillräckligt stabilt stöd för att byta
appmodell. Se [`torch_paired/report.json`](torch_paired/report.json).

En ytterligare undersökning läste konfigurationsfakta ur den kända referensens
programkod med Pythons syntaxanalys, utan att köra koden. Samtliga 60 källfiler
i det officiella arkivet matchade Git-hasharna i den låsta version som användes
för datan. Inga program-ID:n, filnamn eller etiketter användes som indata.
Jämfört med en kontroll utan kod som extra indata gav kodvarianten 0,4138 mot
0,4384 i makro-F1 på gruppindelad träningskorsvalidering och 0,3748 mot 0,3660
på tidigare använd validering. Båda missade samtliga aktiveringsfall på
valideringen. Uppgifterna beskriver syntaktiska anrop och bokstavliga värden i
referensprogrammet, inte nödvändigtvis det körda modellgrafen eller den ändrade
körningens konfiguration. Modellen har därför inte bytts ut.
Se [`reference_code/report.json`](reference_code/report.json).

Appen kan nu separat visa igenkända inställningar som faktiskt skiljer sig i
användarens båda sparade konfigurationer, exempelvis `output_activation`.
Detta är en regelbaserad jämförelse, inte en modellprediktion eller bevis för
att ändringen orsakat ett fel. Saknade värden behandlas inte som ändringar.

En nästlad utvärdering tränade modeller och valde trösklar inom varje
träningsdel och mätte sedan på program som hölls helt utanför den delen. Den
undersökte samma loss- och viktkategorier som appen, men varje del hade sina
egna trösklar. Av 9 920 exempel från 38 program gavs förslag för 1 470
(14,8 %); 1 282 av förslagen stämde (87,2 %). För loss stämde 211 av 214
förslag från sex program, och för vikt stämde 1 071 av 1 256 förslag från 32
program. Ett 95-procentigt bootstrapintervall över program för precisionen bland
förslagen var 78,8–95,4 %. Både modellupplägg och kategorier hade dock valts i
tidigare arbete med samma data. Det är därför inte ett nytt oberoende sluttest
och är inte en direkt mätning av exakt den sparade appmodellen. Se
[`nested_triage/report.json`](nested_triage/report.json).

En modell som tränades med tre olika referensval fick 0,4525 i makro-F1 på
gruppindelad korsvalidering av träningsprogrammen, jämfört med 0,4384 för den
tidigare modellen. På den återanvända valideringen var accuracy 56,98 % jämfört
med 58,29 %. Vid byte mellan tre tillgängliga referensval ändrades 18,0 % av
den nya modellens råa kategorisvar och 17,7 % av den tidigare modellens svar.
Att medelvärdesbilda modellens svar från tre referenser gav 57,25 % accuracy;
det kräver dessutom tre tillförlitliga referenser.

Relativa skillnader gav 59,28 % accuracy och 0,3766 makro-F1 på samma
validering. På grupperad träningskorsvalidering var makro-F1 0,4361 jämfört
med tidigare 0,4384. Den nuvarande modellens svarspolicy gav fler korrekta
förslag, 396 jämfört med 384 för den relativa varianten. Dessa är blandade
resultat, inte ett tillräckligt underlag för att byta modell i appen.

Separata specialister för fem svåra felkategorier testades också. För
hyperparameterfel gav den förvalda tröskeln ett valideringsförslag, som var
fel. För optimeringsfel stämde 12 av 12 förslag, men de kom från endast ett
valideringsprogram. Övriga specialister uppfyllde inte kraven på precision över
flera träningsprogram. Ingen specialist används i appen. Se
[`specialists/report.json`](specialists/report.json) och
[`relative_features/report.json`](relative_features/report.json).

Ytterligare 45 uppmätta syntetiska förlopp skapades på tre egna små uppgifter.
Nio innehöll en ändring som använder softmax över fel dimension. Nio separata
referenskörningar användes också; övriga aktiveringsändringar kan vara giltiga
modellval och uteslöts från träningsexperimentet. Alla nya förlopp räknas som
en korrelerad syntetisk familj, inte som oberoende verkliga fel. Att lägga till
dem en, fem eller 20 gånger gav fortfarande noll aktiveringsrecall på de
ursprungliga träningsprogram som hölls utanför respektive träningsomgång.
Urvalsregeln behöll därför originalvarianten. Se
[`activation_augmentation/report.json`](activation_augmentation/report.json).

## Tid, data och verifiering

Sökningen som valde den aktuella modellen tog cirka 106 sekunder på denna
dator. Slutträningen efter modellval tog cirka 4 sekunder. Tiderna mäter olika
delar och kan variera med hårdvara och belastning. Träning och korsvalidering
använde ursprungliga program som separata grupper. Av 10 014 träningsexempel
saknade 94 en lämplig referens och uteslöts; den valda modellen använde även
162 uppmätta syntetiska referensexempel från en enda procedurgenererad familj,
enbart på träningssidan. De ger inte fler oberoende riktiga program.

Den sparade modellen laddades om på CPU och gav samma 431 förslag och 396
korrekta som i resultatet ovan över samtliga valideringsexempel. Resultatfil,
policy och omladdningskontroll finns i `paired_improvements/` och modellens
lokala katalog `models/modeldoctor_paired_v2/`. Modellfiler ignoreras av Git.

## Användning och upprepning

Installera `requirements-analysis.txt` och `catboost==1.2.10`, starta
`python web_server.py` och öppna http://127.0.0.1:8000. I Körningar, välj två
avslutade körningar med samma projekt, dataset, arkitektur och mätvärde.
Markera A som en känd referens och analysera B. Båda behöver uppmätta loss-kurvor
och samtliga 22 interna träningssignaler utöver learning rate, var och en mätt
minst en gång. Appen kan inte verifiera att dina signaler mäts på samma sätt som
i träningsdatan. Två godtyckliga körningar räcker inte för att
styrka att A är en lämplig referens för samma program.

För att göra en ny sökning utan att skriva över befintliga resultat, använd nya
kataloger och bygg sedan policyn från den nya rapporten:

```powershell
python -m research.experiments.paired_improvement_experiments --output-dir research/results/short_approach/new_run --model-dir models/modeldoctor_paired_new
python -m research.experiments.build_paired_policy --report research/results/short_approach/new_run/report.json --model-dir models/modeldoctor_paired_new
python web_server.py --paired-model-dir models/modeldoctor_paired_new
```

Träningsskriptet kräver de förberedda Deep4ge-filerna och de uppmätta
referensfilerna i projektet. GPU användes för sökningen; appens inferens kör på
CPU. Mer oberoende, väldokumenterad data och andra signaler om modellens
konfiguration behövs särskilt för aktiverings-, lager- och hyperparameterfel.
