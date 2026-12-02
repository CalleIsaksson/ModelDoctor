# Ny data klar för ett kontrollerat träningsförsök

Den annoterade frågan om saknade mätfält och oklara återanvändningsvillkor har
hanterats genom en alternativ källa: egna procedurgenererade referensuppgifter
med uppmätta träningsförlopp. DynFault-materialets villkor har inte förklarats
klara eller ersatts med en påhittad licens. De 45 externa kandidaterna är
fortfarande separata och används inte i den nya dataversionen.

## Vad som skapats

162 CPU-körningar genomfördes på sex nya referensuppgifter:

| Familj | Uppgifter | Slumpfrön | Behandlingar per uppgift/frö |
| --- | --- | ---: | ---: |
| FNN | XOR, ringklassificering | 3 | 9 |
| CNN | Stående/liggande linjer, hörnmönster | 3 | 9 |
| RNN | Sekvenstrend med GRU, pulsordning med LSTM | 3 | 9 |

Varje uppgift och frö har en oförändrad baslinje och åtta behandlingar som
tillsammans täcker alla sju felkategorier: två aktiveringsmutationer samt en
mutation vardera av inlärningstakt, lagerbredd, förlustfunktion,
optimerarsteg, viktinitialisering och dropout. Varje behandling ändrar exakt
ett konfigurationsfält. Ursprung och ändring finns i collection_manifest.json.

Det ger 36 nya activation_fault-exempel, 18 baslinjer och 18 exempel för var
och en av de övriga sex kategorierna. Alla 23 dynamiska inputsignaler och fyra
kurvor mättes under körningarna, inklusive de åtta fält som saknas i DynFault.
Ingen saknad mätning har ersatts med en gissning eller en labelbaserad nolla.

Träningsuppgifternas baslinjer nådde minst 82,0 % på sina egna valideringsdata.
Detta mått gäller de små referensnäten, **inte ModelDoctor**.

## Ny dataversion

`data/deep4ge_reference_v1` är en separat, laddningsbar version för nästa försök:

| Mått | Tidigare | Ny version |
| --- | ---: | ---: |
| Träningsloggar | 10 014 | 10 176 |
| Aktiveringsloggar i träning | 146 | 182 |
| Valideringsloggar | 1 827 | 1 827 |
| Sluttestloggar | 2 139 | 2 139 |

Validering och sluttest är kopierade byte för byte. Ursprungliga data är
oförändrade. Hela den nya referensfamiljen hålls i en gemensam source_group,
så att närliggande syntetiska uppgifter inte kan spridas över framtida
uppdelningar och framställas som oberoende verkliga källprogram.

## Ursprung och användning

Referensprogrammen är nyskrivna i denna arbetsyta. Indata består av
procedurgenererade tensorer med dokumenterade slumpfrön. Inga DynFault-data,
externa modellimplementationer eller nedladdade dataset används för att skapa
de nya exemplen. PyTorch används som installerat beräkningsbibliotek.

Det ursprungliga Deep4ge-materialet behåller sin CC BY 4.0-attribution.
Ursprungsdokumentation och källversioner finns i den nya dataversionens source/.
Ingen allmän licensändring för hela projektet har gjorts.

## Kontroller

- 5 riktade tester passerar: injektionsfacit, deterministisk data, batchaxelfel,
  mätbar komplett telemetri och kontroll av samtliga 162 råloggar.
- Varje raw-CSV matchar sin SHA-256 och generatorns källkod matchar insamlingens hash.
- Inga konflikter eller dubbla modellinput accepterades vid inblandningen.
- `train.py --data-dir data/deep4ge_reference_v1 --check-data` passerar.
- Alla 162 nya input klarar den riktiga Llama-tokenizern, svarsmaskningen och
  generationsbudgeten. Största behov: 1 630 av 4 096 token.
- ModelDoctors adapterfiler har inte tränats eller skrivits över.

## Begränsningar och nästa försök

Detta är ett litet kontrollerat syntetiskt benchmark med verkliga mätningar,
inte nya kundincidenter eller en garanti för bättre generalisering. Etiketten
anger vilken konfiguration som ändrats; en sådan mutation behöver inte sänka
accuracy. I flera referenskörningar gjorde den inte det. Facitet har inte
ändrats i efterhand utifrån resultatet.

PyTorch-probens insamlingssätt är dokumenterat och kan skilja sig från
Deep4ges TensorFlow-insamling. Alla kategorier och baslinjer finns därför för
varje ny uppgift, och materialets samlade källfamilj redovisas separat.

För att mäta effekten föreslås två separata körningar med samma modell,
träningsparametrar och rättade stoppschema: en kontroll med originaldata och
en körning med den nya dataversionen. Endast dataversionen skiljer dem åt.
Kommandon finns i experiment_plan.json. Ingen av dessa ModelDoctor-körningar
har startats; nästa start inväntar användarens besked.
