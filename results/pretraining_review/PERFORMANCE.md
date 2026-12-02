# Prestandamätning utan träning

Fryst V2-adapter på NVIDIA GeForce RTX 4060 Ti; 16 exempel från träningsuppdelningen.
Inga gradienter, parameteruppdateringar eller sluttestdata. Sparad adapter är oförändrad.

| Mätning | Resultat |
| --- | ---: |
| CPU-kollatering per batch | 0.431 ms |
| CUDA-forward inklusive överföring per batch | 409.6 ms |
| Engångstokenisering av 16 exempel | 0.084 s |
| Högsta tensorallokering under forward | 1782 MiB |

Forward-mätningen inkluderar inte bakåtpass eller optimerarsteg. Minnesanvändningen vid träning blir högre.
Detta visar inte att en större träningsbatch får plats.

CPU-kollateringen är under en procent av den uppmätta forward-latensen i denna kontroll.
Att lägga till Windows-arbetarprocesser är därför inte första prioritet för just den här minneslagrade datan.
Behåll en GPU-träning åt gången. Profilera bakåtpass och valideringskostnad först när nästa träning är godkänd.
