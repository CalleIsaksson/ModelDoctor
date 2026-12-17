# Datapreparation och träningsjämförelse

Dataversionen `data/deep4ge_expanded_v1` innehåller 10 320 träningsexempel,
varav 108 nya uppmätta syntetiska körningar på tre öppna UCI-datakällor.
Ytterligare 36 syntetiska körningar på Seeds användes för utveckling. Originalets
validering och tidigare sluttest kopierades oförändrade. Mätdefinitionerna är
inte garanterat likadana som Deep4ge och alla nya körningar delar programkod och
instrumentering. Etiketterna anger en känd inställningsändring, inte verifierade
verkliga incidenter. Detaljer och licenser finns i
[`data/uci_expanded_faults_v1/README.md`](../../../../data/uci_expanded_faults_v1/README.md).

I tre grupperade träningsvikningar användes 9 920 äldre träningsexempel från
38 ursprungsprogram för utvärdering. De genererade familjerna låg bara på
träningssidan. Kontrollmodellen nådde **57,3 % accuracy och 0,4384 makro-F1**;
den bästa varianten med nya exempel nådde **56,6 % och 0,4264**. Samtliga
varianter missade alla 146 aktiveringsexempel i dessa vikningar. Nya data
passerade inte den förhandskodade gränsen för förbättring. Ett separat försök
med lägre vikt för nya data passerade inte heller gränsen.

Två modeller tränades sedan på samtliga träningsprogram och kontrollerades mot
utvecklingsdata. På återanvänd Deep4ge-validering fick kontrollen 58,3 % accuracy
och 0,366 makro-F1; modellen med mer data fick 58,9 % och 0,365. Båda missade
alla 24 aktiveringsexempel där; modellen med mer data missade även alla 224
hyperparameterexempel. På den lilla Seeds-utvecklingsfamiljen fick kontrollen
31/36 rätt och modellen med mer data 33/36, men den delar generator med delar
av träningen. De sparade vikterna gav identiska sannolikheter efter ny omladdning.
Varken modellen eller en ny policy lades in i appen.

Därefter frystes båda modellernas och testkodens checksummor innan den reserverade
UCI Sonar-datakällan öppnades. På 36 kontrollerat genererade körningar fick
kontrollen 33/36 och modellen med mer data 34/36 rätt. Båda hade 7/8 rätt på
aktiveringsändringar. Det är ett litet, datasetåtskilt test med samma generator
och mutationsmetoder som utvecklingsmaterialet, inte ett oberoende test på
verkliga incidenter eller en garanti för generell accuracy. Sonarresultatet har
nu öppnats och kan inte återanvändas som ett nytt orört test för senare val.

- [Jämförelse per kategori på återanvänd Deep4ge-validering](new_data_DEEP4GE_SVAR_PER_KATEGORI.md)
- [Jämförelse per kategori på Seeds-utveckling](new_data_SEEDS_SVAR_PER_KATEGORI.md)
- [Kontrollerade Sonar-svar per kategori](../../sonar_controlled_holdout_v1/new_data_SVAR_PER_KATEGORI.md)
- [Modell- och källkodsfrysning före Sonar](../../sonar_controlled_holdout_v1/frozen_manifest.json)
- [Full träningsrapport](report.json)

Den bästa användningen av materialet just nu är vidare kontrollerat utvecklings-
och datainsamlingsarbete, inte att hävda att modellen fått tillförlitlig hög
accuracy på nya verkliga program.
