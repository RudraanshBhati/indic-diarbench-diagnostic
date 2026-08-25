# §7 Qualitative error cases
Each case is selected by a filter fixed in `scripts/case_studies.py` before any candidate was inspected; from the matches, the one closest to the **median segment duration** is taken, so the case is typical of its class rather than its most extreme member. Candidate counts are given so the reader can see how common each mechanism is.
Drawn from 98,537 reference segments (1,164 clips, system=baseline).

---

## Case 1. A clean segment (E1) — for contrast
*Establishes what success looks like: right speaker, right words. 9.7% of classified segments.*

**3,734 segments match** (3.79% of the corpus). Median-duration match shown.

- clip `punjabi_058` · recording `punjabi_ff_003` · Punjabi · Far field
- segment 132 of 413, 7.69 s, 23 reference words
- overlap on this segment: 0% (none); clip overlap 0.2%
- speakers: 8 in reference, 10 hypothesised
- clip scores: DER 11.7 (miss 4.1 / FA 4.8 / conf 2.7), cpWER 33.9, WDER 3.6
- this segment: seg_wer 0.22, speaker correct (expected `SPEAKER_03`, got `SPEAKER_03`), class **E1**

| | time / text | ref spk | hyp spk | attribution | class |
|---|---|---|---|---|---|
|    |  955.11– 967.40 | Speaker1 | SPEAKER_09 | ok | E1 |
| | ref | ਦੇਖੋ ਜੀ ਇਹ ਤਾਂ ਅਸੀਂ ਇਹ ਤਾਂ ਅਸੀਂ ਕਹਿ ਸਕਦੇ ਹਾਂ ਵੀ ਜਿਵੇਂ ਅਸੀਂ ਦੇਖਦੇ ਹਾਂ ਵੀ ਸ਼ਰਾਧਾਂ 'ਚ ਸਾ ਅਸੀਂ ਮੰਨਦੇ ਹਾਂ ਬਈ ਸਾਡੇ ਪੂਰਵਜ ਸਾਡੇ ਨਾਲ ਆਉਂਦੇ ਹੈ ਅਤੇ ਖਾਂਦੇ ਪੀਂਦੇ ਹੈ ਉਹਨਾਂ ਲਈ ਅਸੀਂ ਖਾਣਾ ਖੂਣਾ ਕੱਢਦੇ ਹਾਂ | | | |
| | hyp | ਦੇਖੋ ਦੇਖਣ ਜੀ ਇਹ ਤਾਂ ਅਸੀਂ ਇਹ ਤਾਂ ਅਸੀਂ ਕਹਿ ਸਕਦੇ ਹਾਂ ਵੀ ਜਿਵੇਂ ਅਸੀਂ ਦੇਖਦੇ ਹਾਂ ਵੀਈ ਸ਼ਰਾਦਾਂ 'ਚ ਸਾ ਅਸੀਂ ਮੰਨਦੇ ਹਾਂ ਬਈ ਸਾਡੇ ਪੂਰਵਜ ਸਾਡੇ ਨਾਲ ਆਉਂਦੇ ਹੈ ਅਤੇ ਖਾਂਦੇ ਪੀਂਦੇ ਹੈ ਉਹਨਾਂ ਲਈ ਅਸੀਂ ਖਾਣਾ ਖੁਣਾ ਕੱਢਦੇ ਹੈਾਂ | | | |
|    |  967.41– 987.36 | Speaker1 | SPEAKER_09 | ok | E1 |
| | ref | ਤਾਂ ਅਸੀਂ ਕਹਿ ਸਕਦੇ ਹਾਂ ਬਈ ਉਹਨਾਂ ਦੀ ਰੂਹਾਂ ਜਾਂ ਸਾਡਾ ਜਿਹੜਾ ਮਨ ਹੈ ਪੀੜੀਆਂਂ ਤੋਂ ਜਿਹੜੇ ਕਰਦੇ ਹੈ ਰਸਮਾਂ ਰੀਤੀਆਂ ਜਿਹੜੇ ਮੰਨਦੇ ਹੈ ਉਹ ਕਹਿ ਸਕਦੇ ਹਾਂ ਬਈ ਅਸੀਂ ਉਹ ਕੁਛ ਸੋਚ ਸਮਝ ਕੇ ਕਰਿਆ ਹੋਣਾ ਉਹਨਾਂ ਨੇ ਜਾਂ ਜਿਹੜੇ ਕੁਛ ਮਨਾਉਂਦੇ ਹੈ ਉਹ ਵੀ ਸੋਚ ਸਮਝ ਕੇ ਮਨਾਉਂਦੇ ਹੋਣੇ ਪਰ ਜੋ ਚੀਜ਼ ਅਸੀਂ ਦੇਖੀ ਨਹੀਂ ਹਾਂ ਅੱਜ ਤੱਕ ਉਹਦੇ ਭਰੋਸਾ ਕਰਨਾ ਥੋੜ੍ਹਾ ਔਖਾ ਹੈ ਪਰ | | | |
| | hyp | ਤਾਂ ਅਸੀਂ ਕਹਿ ਸਕਦੇ ਹਾਂ ਬਈ ਉਹਨਾਂ ਦੀ ਰੂਹਾਂ ਜਾਂ ਸਾਡਾ ਜਿਹੜਾ ਮਨ ਹੈ ਪੀੜੀਆਂ ਤੋਂ ਜਿਹੜੇ ਕਰਦੇ ਆਏ ਹ ਰਸਮਾਂ ਰੀਤੀਆਂ ਜਿਹੜੇ ਮੰਨਦੇ ਆਏ ਹੈ ਉਹ ਕਹਿ ਸਕਦੇ ਹਾਂ ਬਈ ਅਸੀਂ ਉਹ ਕੁਛ ਸੋਚ ਸਮਝ ਕੇ ਕਰਿਆ ਹੋਣਾ ਉਹਨਾਂ ਨੇ ਜਾਂ ਜਿਹੜੇ ਕੁਛ ਮਨਾਉਂਦੇ ਹੈ ਉਹ ਵੀ ਸੋਚ ਸਮਝ ਕੇ ਮਨਾਉਂਦੇ ਹੋਣੇ ਪਰ ਜੋ ਚੀਜ਼ ਅਸੀਂ ਦੇਖੀ ਨਹੀਂ ਅਜੇ ਤੱਕ ਉਹਦੇ ਭਰੋਸਾ ਕਰਨਾ ਥੋੜ੍ਹਾ ਔਖਾ ਹੈ ਪਰ | | | |
|    |  990.97–1007.46 | Speaker0 | SPEAKER_05 | ok | E1 |
| | ref | ਸਹੀ ਗੱਲ ਹੈ ਇਹ ਜ਼ਿਆਦਾ ਗੱਲਾਂ ਸਾਡੇ ਪੁਰਾਣੇ ਬਜ਼ੁਰਗ ਦੱਸਦੇ ਹੁੰਦੇ ਸੀਗੇ ਸਾਰੀ ਗੱਲਾਂ ਉਹਨਾਂ ਨੂੰ ਇਸ ਬਾਰੇ ਬੜੀ ਨੌਲੇਜ(knowledge) ਆਉਂਦੀ ਸੀਗੀ ਪਰ ਅੱਜ-ਕੱਲ੍ਹ ਜਿਹੜੀ ਨਵੀਂ ਪੀੜ੍ਹੀ ਆਈ ਹੋਈ ਹੈ ਇਹ ਗੱਲਾਂ 'ਚ ਮੰਨਦੀ ਨਹੀਂ ਹੈ ਯਕੀਨ ਨਹੀਂ ਕਰਦੀ ਹੈ ਅਤੇ ਅਸੀਂ ਦੇਖਦੇ ਵੀ ਹਾਂ ਕਿ ਉਹਨਾਂ ਨਾਲ ਕਈ ਚੀਜ਼ਾਂ ਵਾਪਰਦੀਆਂ ਦੀਆਂ ਹੈ ਉਹਨਾਂ ਨੂੰ ਤਾਂ ਹੀ ਸਮਝ ਆਉਂਦੀ ਹੈ | | | |
| | hyp | ਸਹੀ ਗੱਲ ਹੈ ਇਹ ਜ਼ਿਆਦਾ ਗੱਲਾਂ ਸਾਡੇ ਪੁਰਾਣੇ ਬਜ਼ੁਰਗ ਦੱਸਦੇ ਹੁੰਦੇ ਸੀਗੇ ਸਾਰੀ ਗੱਲਾਂ ਉਹਨਾਂ ਨੂੰ ਇਸ ਬਾਰੇ ਬੜੀ ਨੌਲੇਜ ਹੁੰਦੀ ਸੀ ਪਰ ਅੱਜ ਕੱਲ੍ਹ ਜਿਹੜੀ ਨਵੀਂ ਪੀੜ੍ਹੀ ਆਈ ਹੋਈ ਹੈ ਇਹ ਗੱਲਾਂ ' ' ਮੰਨਦੀ ਨਹੀਂ ਹੈ ਯਕੀਨ ਨਹੀਂ ਕਰਦੀ ਹੈ ਅਤੇ ਅਸੀਂ ਦੇਖਦੇ ਵੀ ਹਾਂ ਕਿ ਉਹਨਾਂ ਨਾਲ ਕਈ ਚੀਜ਼ਾਂ ਵਾਪਰਦੀਆਂ ਵੀ ਹੈ ਉਹਨਾਂ ਨੂੰ ਤਾਂ ਹੀ ਸਮਝ ਆਉਂਦੀ ਹੈ | | | |
| **>>** | 1008.08–1015.77 | Speaker 4 | SPEAKER_03 | ok | E1 |
| | ref | ਮੈਂ ਤਾਂ ਕਈ ਵਾਰ ਨਾ ਜਿਨ ਵਾਲਾ ਕੇਸਿਸ(cases) ਵੀ ਦੇਖਿਆ ਹੈ ਜਿਨ ਨਾ ਜਿੱਦਾਂ[clears throat] ਇੱਕ ਲੇਡੀ(Lady) ਨਾ ਜਿੱਦਾਂ ਜਾ ਰਹੀ ਸੀਗੀ | | | |
| | hyp | ਮੈਂ ਤਾਂ ਕਈ ਵਾਰ ਨਾ ਜਿੰਨ ਵਾਲਾ ਕੇਸਿਸ ਵੀ ਦੇਖਿਆ ਆ ਜਿੰਨ ਨਾ ਜਿੱਦਾਂ ਇੱਕ ਲੇਡੀ ਨਾ ਜਿੱਦਾਂ ਜਾ ਰਹੀ ਸੀਗੀ | | | |
|    | 1019.48–1029.24 | Speaker 4 | SPEAKER_03 | ok | E2 |
| | ref | ਇਤਰ ਲਗਾ ਕੇ ਜਾ ਰਹੀ ਸੀ ਤਾਂ ਉਹਨੂੰ ਕੀ ਹੋਇਆ ਕਿ ਮਤਲਬ ਜਿਨ ਨੇ ਕਬਜ਼ਾ ਕਰ ਲਿਆ ਉਹਨੂੰ ਉਸ ਟਾਈਮ(time) ਤਾਂ ਕੁਛ ਨਹੀਂ ਪਤਾ ਲੱਗਿਆ ਜਦੋਂ ਘਰਦਿਆਂ ਨਾਲ ਕੋਲ ਗਈ ਨਾ ਉਹ ਉਹ ਜੋ ਵੀ ਬੋਲਦੀ ਸੀ ਸੱਚ ਹੋ ਜਾਂਦਾ ਸੀਗਾ। | | | |
| | hyp | ਉਹਨੂੰ ਕੀ ਹੋਇਆ ਕਿ ਉਹਨਾਂ ਨੇ ਜਿਹਨ ਨੇੈਂ ਕਬਜ਼ਾ ਕਰ ਲਿਆ ਉਹਨੂੰ ਉਸ ਟਾਈਮ ਤੋਂ ਕੁਛ ਨਹੀਂ ਪਤਾ ਲੱਗਿਆ ਜਦੋਂ ਘਰਦਿਆਂ ਨਾਲ ਕੋਲ ਗਈ ਨਾ ਉਹ ਉਹ ਜੋ ਵੀ ਬੋਲਦੇ ਸੱਚ ਹੋ ਜਾਂਦਾ ਸੀਗਾ ਇਕੱਤੀ ਵਾਰ | | | |
|    | 1029.29–1045.84 | Speaker 4 | SPEAKER_03 | ok | E1 |
| | ref | ਇੱਕ ਅੱਧੀ ਵਾਰ ਤਾਂ ਕਿਸੇ ਨੇ ਨਹੀਂ ਕੁਛ ਵੀ ਇਗਨੋਰ(ignore) ਕੀਤਾ ਬਟ(but) ਕੁਝ ਜ਼ਿਆਦਾ ਇੰਸੀਡੈਂਟ(incident) ਹੋਣ ਲੱਗ ਗਿਆ ਤਾਂ ਉਹਨੂੰ ਦਿਖਾਇਆ ਤਾਂ ਉਹਨਾਂ ਨੇ ਕਿਹਾ ਕਿ ਇਹ ਤਾਂ ਜਿਨ ਦਾ ਪੂਰਾ ਸਾਇਆ ਹੋਇਆ ਪਿਆ ਇਹਨੂੰ ਕੀ ਕਹਿੰਦੇ ਕੁਛ ਤਾਵੀਜ਼ ਵਗੈਰਾ ਪਾ ਕੇ ਕੰਟਰੋਲ(control) ਕਰਨਾ ਪਏਗਾ ਨਹੀਂ ਤਾਂ ਇਹਨੂੰ ਮਾਰ ਦੇਗਾ ਇਹਨੂੰ ਆਪਣੇ ਨਾਲ ਹੀ ਲੈ ਜਾਇਗਾ | | | |
| | hyp | ਤਾਂ ਕਿਸੇ ਨੇ ਨਹੀਂ ਕੁਛ ਵੀ ਇਗਨੋਰ ਕੀਤਾ ਬਟ ਕੁਝ ਜ਼ਿਆਦਾ ਇੰਸੀਡੈਂਟ ਹੋਣ ਲੱਗ ਗਿਆ ਤਾਂ ਉਹਨੂੰ ਦਿਖਾਇਆ ਤਾਂ ਉਹਨਾਂ ਨੇ ਕਿਹਾ ਕਿ ਇਹਥ ਦਿਨ ਤਾਂ ਪੂਰਾ ਸਾਇਆ ਹੋਇਆ ਪਿਆ ਇਹਨੂੰ ਕੀ ਕਹਿੰਦੇ ਦਸਤਾਵੀਜ਼ ਵਗੈਰਾ ਪਾ ਕੇ ਕੰਟਰੋਲ ਕਰਨਾ ਪਏਗਾ ਨਹੀਂ ਤਾਂ ਇਹਨੂੰ ਮਾਰ ਦੇਵੇਗਾ ਇਹਨੂੰ ਆਪਣੇ ਨਾਲ ਹੀ ਲੈ ਦੇਵੇਗਾ | | | |
|    | 1046.12–1062.67 | Speaker 4 | SPEAKER_03 | ok | E1 |
| | ref | ਤਾਂ ਇਹ ਚੀਜ਼ਾਂ ਨੂੰ ਮੈਂ ਦੇਖੀਆਂ ਵੀ ਆਪ ਦੇ ਵੀ ਆਲੇ ਦੁਆਲੇ ਬਥੇਰੀਆਂ ਦੇਖੀਆਂ ਤਾਂ ਯਕੀਨ ਹੁੰਦਾ ਕਿ ਹਾਂਜੀ ਵੀ ਹਰ ਜਿਨ ਵੀ ਹੈ ਜਿੱਦਾਂ ਹਰ ਹਰ ਮਸਜਿਦ ਵੀ ਨਾ ਹਰ ਇੱਕ ਚੀਜ਼ ਹਰ ਇੱਕ ਨਾਮ ਦੇ ਦਿੰਦੇ ਕਿਸੇ ਵੀ ਚੀਜ਼ ਦਾ ਨਾਮ ਦੇ ਦਿੰਦੇ ਕੋਈ ਜਿਨ ਕਹਿ ਦਿੰਦਾ ਕੋਈ ਆਤਮਾ ਕਹਿ ਦਿੰਦਾ ਕੋਈ ਪ੍ਰੇਤ ਕਹਿ ਦਿੰਦਾ ਹੈ ਤਾਂ ਇਹ ਹੈਗੀਆਂ ਨੇ | | | |
| | hyp | ਤਾਂ ਇਹ ਚੀਜ਼ਾਂ ਨਾ ਮੈਂ ਦੇਖੀਆਂ ਵੀ ਆਪਦੇ ਵੀ ਆਲੇ ਦੁਆਲੇ ਬਥੇਰੀਆਂ ਦੇਖੀਆਂ ਤਾਂ ਇਹ ਯਕੀਨ ਹੁੰਦਾ ਕਿ ਹਾਂਜੀ ਵੀ ਹਾਂ ਜਿਨੂੰ ਵੀ ਇਹ ਜੀਦਾ ਹਰ ਹਰ ਵਜ਼ਜਾ ' ਨਾ ਹਰ ਇੱਕ ਚੀਜ਼ ਹਰ ਇੱਕ ਨਾਮ ਦੇ ਦਿੰਦੇ ਕਿਸੇ ਵੀ ਚੀਜ਼ ਦਾ ਨਾਮ ਦੇ ਦਿੰਦੇ ਕੋਈ ਜੀਨੂੰ ਕਹਿ ਦਿੰਦਾ ਕੋਈ ਆਤਮਾ ਕਹਿ ਦਿੰਦਾ ਕੋਈ ਪ੍ਰੇਤ ਕਹਿ ਦਿੰਦਾ ਆ ਤਾਂ ਇਹ ਮੈਗੀੀਆਂ ਨੇ | | | |

<sub>Reproduce: `uv run python scripts/export_clip.py --sample-id punjabi_058 --system baseline`</sub>

---

## Case 2. Pure attribution error (E3) — the textbook propagation case
*The failure everyone imagines: the words are recognised correctly and land on the wrong speaker. Only 2.1% of segments — the quantitative finding is that this clean case is *rare*.*

**151 segments match** (0.15% of the corpus). Median-duration match shown.

- clip `gujarati_080` · recording `gujarati_nf_011` · Gujarati · Near field
- segment 95 of 134, 2.83 s, 9 reference words
- overlap on this segment: 0% (none); clip overlap 3.8%
- speakers: 2 in reference, 2 hypothesised
- clip scores: DER 39.4 (miss 9.3 / FA 1.7 / conf 28.4), cpWER 78.8, WDER 34.6
- this segment: seg_wer 0.11, speaker WRONG (expected `SPEAKER_01`, got `SPEAKER_00`), class **E3**

| | time / text | ref spk | hyp spk | attribution | class |
|---|---|---|---|---|---|
|    |  424.34– 427.45 | Speaker 1 | SPEAKER_00 | ok | E1 |
| | ref | [Unintelligible] બરાબર છે તમારી ત્યાં ખેતી હશે ને? | | | |
| | hyp | બરાબર છે તમારી ત્યાં ખેતી હશે ને | | | |
|    |  428.23– 430.48 | Speaker 0 | SPEAKER_00 | WRONG | E3 |
| | ref | હા ખેતી છે.  અમે ખેતી કરીએ છીએ. | | | |
| | hyp | હા ખેતી છે અમે ખેતી કરીએ છીએ | | | |
|    |  431.63– 437.82 | Speaker 1 | SPEAKER_00 | ok | E1 |
| | ref | તો તમારી ત્યાંની શાકભાજીનો તો સ્વાદ અલગ જ હોય સાચી વાત છે કેમ કે એમાં કોઈ કેમિકલ(chemical)ના નાખેલા હોય. | | | |
| | hyp | તો તમારી ત્યાંની શાકભાજી ન તો સ્વાદ અલગ જ હોય સાચી વાત છે કેમ કેમ કે એમાં કે એમાં કોઈ કેમિકલ ના નાખેલા હોય | | | |
| **>>** |  438.46– 441.29 | Speaker 0 | SPEAKER_00 | WRONG | E3 |
| | ref | હા કેમિકલ(chemical)નો થોડો પણ વપરાશ થતો નથી. | | | |
| | hyp | હા કેમિકલ નો થોડો પણ વપરાશ થતો નથી | | | |
|    |  442.16– 446.44 | Speaker 0 | SPEAKER_00 | WRONG | E3 |
| | ref | ડાયરેક્ટ(direct) અમે જે [Unintelligible] બધાને મતલબ કે એનું જ શાક બનાવીએ. | | | |
| | hyp | ડાયરેક્ટ અમે જે બધાને મતલબ કે એનું જ કક બનાવીએ | | | |
|    |  442.19– 442.94 | Speaker 1 | SPEAKER_00 | ok | E2 |
| | ref | હા હા . | | | |
| | hyp | ડાયરેક્ટ | | | |
|    |  447.65– 452.22 | Speaker 1 | SPEAKER_00 | ok | E2 |
| | ref | બરાબર છે બાકી બીજું શું ચાલે છે તમારા જીવનમાં? | | | |
| | hyp | બરાબર છે બાકી બાકી બીજું બીજું શું ચાાલ તમારા જીવનમાં | | | |

<sub>Reproduce: `uv run python scripts/export_clip.py --sample-id gujarati_080 --system baseline`</sub>

---

## Case 3. Compound failure under heavy overlap (E4) — the dominant mode
*42.9% of segments. Both halves fail together because the same condition breaks both. Speaker-correctness in this stratum is 28%, against 99.8% with perfect diarization.*

**5,562 segments match** (5.64% of the corpus). Median-duration match shown.

- clip `hindi_051` · recording `hindi_ff_001` · Hindi · Far field
- segment 271 of 877, 2.39 s, 5 reference words
- overlap on this segment: 100% (heavy); clip overlap 25.0%
- speakers: 9 in reference, 11 hypothesised
- clip scores: DER 46.8 (miss 20.6 / FA 9.2 / conf 17.0), cpWER 51.0, WDER 15.3
- this segment: seg_wer 2.00, speaker WRONG (expected `SPEAKER_05`, got `SPEAKER_06`), class **E4**

| | time / text | ref spk | hyp spk | attribution | class |
|---|---|---|---|---|---|
|    | 1167.07–1167.66 | Speaker 5 | SPEAKER_03 | WRONG | - |
| | ref | [Laughter] | | | |
| | hyp | हां | | | |
|    | 1170.73–1177.36 | Speaker 5 | SPEAKER_03 | WRONG | E4 |
| | ref | क्योंकि वो गरमा-गर्मी बानी रहनी चाहिए। क्योंकि अगर वो गरमा-गर्मी नहीं रहेगी तो लोग क्या है कि उनके फेवऱ (favor) में बात नहीं कर पाएँगे। | | | |
| | hyp | गर्म ही रहता है वो क्या होता है ना उसमें थोड़ा ऊपर न बच्चे का काम होता है क्य अगर वो गर्म गर्मी नहीं रहेगी तो लोग क्या | | | |
|    | 1173.31–1173.60 | Speaker 2 | SPEAKER_03 | WRONG | - |
| | ref | [Laughter] | | | |
| | hyp | न | | | |
| **>>** | 1175.36–1177.76 | Speaker 3 | SPEAKER_06 | WRONG | E4 |
| | ref | और अभी आधुनिक तौर पर। | | | |
| | hyp | अगर वो गर्म गर्मी नहीं रहेगी तो लोग क्या रहेिर | | | |
|    | 1176.81–1183.65 | Speaker 6 | SPEAKER_08 | ok | E2 |
| | ref | पर मेरा-मेरा अभी भी पॉइंट (point) वही है कि इस राजनीति की गरमा-गर्मी में आम आदमी ही क्यों हमेशा पिसता है? | | | |
| | hyp | तो लोग क्या रहेिर अ बा मेरा अभी भी पॉइंट वही है की राजनीति की गर्मा गर्मी में | | | |
|    | 1183.18–1191.88 | Speaker 3 | SPEAKER_05 | ok | E2 |
| | ref | अभी एक (1) और चलन रहा है, अगर कोई हिंदू (Hindu), मुस्लिम (Muslim) पर्सनल (personal) मुद्दे पर लड़ा जाता है उसको धर्म के नाम पे क्यों बना देती है राजनीति? ये सबसे बड़ा मुद्दा है। | | | |
| | hyp | गर्मी में आम आदमी ही क्यों हमेशा एक और चैलें आया है अगर कोई हिन्ंदू मुस्लिम पर्सनल मुद्दे पर लड़ा जाता है तो उसको धर्म के नाम पर क्यों बना | | | |
|    | 1192.10–1200.40 | Speaker 0 | SPEAKER_03 | ok | E2 |
| | ref | राजनीति यू-पी-एस-सी (UPSC) के लीक (leak) वाली चीजों को कवर (cover) नहीं करती। हमारे रिपोर्टर (reporter) कभी कवर (cover) नहीं करते। लेकिन हमारे रिपोर्टर (reporter) ये कवर (cover) करते है की कहाँ पर क्या है? | | | |
| | hyp | देती है राजनीति य सबसे बड़ा मुद्दा है राजनीति यूपीएससीी के लीक वाले चीजों को कवर नहीं करती हमारे रिपोर्टर कभी कवर नहीं करते लेकिन हमारे रिपोर्टर | | | |

<sub>Reproduce: `uv run python scripts/export_clip.py --sample-id hindi_051 --system baseline`</sub>

---

## Case 4. A speaker the system never found
*The baseline hypothesises 3.24 speakers where the reference has 3.90, and under-detects on 41.4% of clips. When a speaker is missed, their words are attributed to whoever the system did find.*

**2,014 segments match** (2.04% of the corpus). Median-duration match shown.

- clip `kashmiri_003` · recording `kashmiri_nf_001` · Kashmiri · Near field
- segment 32 of 93, 3.04 s, 8 reference words
- overlap on this segment: 99% (heavy); clip overlap 21.9%
- speakers: 6 in reference, 4 hypothesised
- clip scores: DER 32.6 (miss 17.2 / FA 2.3 / conf 13.2), cpWER 75.6, WDER 19.9
- this segment: seg_wer 0.88, speaker WRONG (expected `nan`, got `SPEAKER_00`), class **E4**

| | time / text | ref spk | hyp spk | attribution | class |
|---|---|---|---|---|---|
|    |   67.04–  67.39 | SPEAKER_01 | SPEAKER_00 | WRONG | E4 |
| | ref | جاپان | | | |
| | hyp | چھِ | | | |
|    |   71.33–  77.98 | SPEAKER_06 | SPEAKER_01 | ok | E2 |
| | ref | یہِ چھ یُس جاپانس چھُ تِمن چھِ روٗزمٕژ واریاہ ڈِفرنٹ ہسٹری | | | |
| | hyp | وۄنۍ چھِ یُس جاپانَس چھِ تِمن چھِ روٗزمٕژ واریاہ ٹنالی | | | |
|    |   75.97–  77.92 | SPEAKER_01 | SPEAKER_01 | WRONG | E4 |
| | ref | بس ہہَ  ٹٮ۪کنالجی منٛز تہِ چھِ تِم واریاہ برٛونٛٹھ | | | |
| | hyp | ٹنالی | | | |
| **>>** |   76.71–  79.74 | SPEAKER_03 | SPEAKER_00 | WRONG | E4 |
| | ref | ٹٮ۪کنالجِکلی تہ چھِ ٹٮ۪کنالجِکلی تہِ چھِ واریاہ اٮ۪ڈوانسٕڈ | | | |
| | hyp | ٹی۪کنالجٔلی تہِ واریاہ واریاہ واریاہ ساوُنٛڈ | | | |
|    |   77.83–  79.07 | SPEAKER_05 | SPEAKER_00 | WRONG | E4 |
| | ref | واریاہ واریاہ | | | |
| | hyp | ٹی۪کنالجٔلی تہِ واریاہ | | | |
|    |   79.11–  80.77 | SPEAKER_01 | SPEAKER_02 | ok | E2 |
| | ref | وارِیاہ ساوُنٛد چھِ تِم آ | | | |
| | hyp | واریاہ واریاہ ساوُنٛڈ ت | | | |
|    |   83.43–  88.99 | SPEAKER_04 | SPEAKER_03 | ok | E2 |
| | ref | سٲنِس یَتھ منٛز یا کٔشیٖر یا اِنڈیاہَس منٛز کانٛہہ جایہَ اگر آسہِ تَتھ ہٮ۪کوٕ أسۍ یِتھٕے پٲٹھۍ کانٛہہ ناو دِتھ | | | |
| | hyp | پٲٹھۍ پَنٕن یَتھنٛز کٔشیٖر یا اِنڈیایاہَسنٛزانٛہہ جاے اگر آسہِ تَتھ ہٮ۪کو أسۍ یِتھٕے پٲٹھۍ کانٛہہ ناو دِتھ | | | |

<sub>Reproduce: `uv run python scripts/export_clip.py --sample-id kashmiri_003 --system baseline`</sub>

---

## Case 5. A lost backchannel — where the errors actually live
*34.8% of reference utterances are under one second. E4 runs 72% on one-word segments against 12% on ten-word ones, and duration-weighted reporting makes this stratum nearly invisible.*

**12,951 segments match** (13.14% of the corpus). Median-duration match shown.

- clip `tamil_059` · recording `tamil_nf_007` · Tamil · Near field
- segment 156 of 167, 0.45 s, 1 reference words
- overlap on this segment: 100% (heavy); clip overlap 9.8%
- speakers: 2 in reference, 2 hypothesised
- clip scores: DER 11.9 (miss 6.8 / FA 2.2 / conf 2.9), cpWER 70.5, WDER 10.2
- this segment: seg_wer 1.00, speaker WRONG (expected `SPEAKER_01`, got `SPEAKER_00`), class **E4**

| | time / text | ref spk | hyp spk | attribution | class |
|---|---|---|---|---|---|
|    |  569.18– 573.36 | Speaker0 | SPEAKER_01 | ok | E2 |
| | ref | அத அத [stutters] நீங்க எங்கயா [Unintelligible] இப்ப நைட்(night) டிரைவ்(drive) போறவங்க [Unintelligible] | | | |
| | hyp | கேள்விப்பப்பட்டிருக்கீா இப்ப நைட் டவ் போறவங்க தொன்ன பிரியாணி பிரா நாங்க நிறைய நிறைய | | | |
|    |  569.85– 570.44 | Speaker1 | SPEAKER_01 | WRONG | E4 |
| | ref | ஆ, | | | |
| | hyp | கேள்விப்பப்பட்டிருக்கீா | | | |
|    |  571.81– 584.08 | Speaker1 | SPEAKER_00 | ok | E2 |
| | ref | தொன்ன பிரியாணி(biryani) நாங்க நெறைய பக்கம் சாப்பிட்டங்காட்டி எங்களுக்கு அந்த டேஸ்ட்(taste)ஏ தெரில, ப்ராப்பர்(proper)ஆ ஒரு நல்ல கடைல போயீ சாப்பிட்டுருந்தா கொஞ்சம் அந்த டேஸ்ட்(taste) தெரிஞ்சிருக்குமாருக்கும். இப்ப எங்க ஸ்ட்ரீட்(street)லயே பாத்திங்கன்னா, ஒரு நாலஞ்சு(4,5) கடைல தொன்ன பிரியாணி(biryani) தான். | | | |
| | hyp | தொன்ன பிரியாணி பிரா நாங்க நிறைய நிறைய பக்கம் சாப்பிட்டாங்காட்டி எங்களுக்கு அந்த டேஸ்ட்டே தெரியல ப்ராப்பரா ஒரு நல்ல கடையில போய் சாப்பிட்டு இருந்தா கொஞ்சம் அந்த டேஸ்ட் தெரிஞ்சிருக்குமா இருக்கும்ஹ இப்ப எங்க ஸ்ட்ரீட்லயே பாத்தீங்கன்னா ஒரு நாலஞ்சு கடையில த தொன்னை பிரியாணி தான் | | | |
| **>>** |  577.49– 577.94 | Speaker0 | SPEAKER_00 | WRONG | E4 |
| | ref | அப்டில, | | | |
| | hyp | போய் | | | |
|    |  581.37– 581.78 | Speaker0 | SPEAKER_00 | WRONG | E4 |
| | ref | ம்ம். | | | |
| | hyp | ஸ்ட்ரீட்லயே | | | |
|    |  585.08– 590.72 | Speaker1 | SPEAKER_00 | ok | E2 |
| | ref | சோ(so), எங்ளுக்கு அந்த டேஸ்ட்(taste) பெருசா தெரில. கொஞ்சம் நார்மல்(normal)ஆ ரொம்ப காரமா இருந்துச்சி, அது மட்டும் கொஞ்சம் பீல்(feel) பண்ண முடிஞ்சுது. | | | |
| | hyp | சோ எங்களுக்கு அந்த டேஸ்ட் பெருசா தெரியல கொஞ்சம் நார்மலா ரொம்ப காரமா இருந்துச்சு அது மட்டும் கொஞ்சம் ஃபீல் பண்ண முடிஞ்சது | | | |
|    |  585.73– 586.62 | Speaker0 | SPEAKER_00 | WRONG | - |
| | ref | [Unintelligible] | | | |
| | hyp | டேஸ்ட் பெருசா | | | |

<sub>Reproduce: `uv run python scripts/export_clip.py --sample-id tamil_059 --system baseline`</sub>

---

## Case 6. Words migrating across a turn boundary
*The mechanism behind the WDER measurement floor: hypothesis words land inside the neighbouring speaker's segment. It is why oracle diarization still scores WDER 5.44 rather than 0.*

**13,172 segments match** (13.37% of the corpus). Median-duration match shown.

- clip `maithili_008` · recording `maithili_nf_001` · Maithili · Near field
- segment 51 of 78, 5.40 s, 16 reference words
- overlap on this segment: 15% (partial); clip overlap 16.8%
- speakers: 6 in reference, 3 hypothesised
- clip scores: DER 35.4 (miss 15.3 / FA 2.9 / conf 17.3), cpWER 68.5, WDER 22.6
- this segment: seg_wer 0.69, speaker correct (expected `SPEAKER_00`, got `SPEAKER_00`), class **E2**

| | time / text | ref spk | hyp spk | attribution | class |
|---|---|---|---|---|---|
|    |  125.73– 127.85 | SPEAKER_01 | SPEAKER_01 | ok | E2 |
| | ref | आओर एना तऽ सब राज्यके छै नऽ किछु न किछु | | | |
| | hyp | आओर एना तऽ सब राज्य के छै ने किछु ने किछ | | | |
|    |  127.81– 130.04 | SPEAKER_04 | SPEAKER_01 | WRONG | E4 |
| | ref | किछ ने किछ नाम तऽ सब राज्यके छै | | | |
| | hyp | किछ त हँ एी | | | |
|    |  128.32– 129.09 | SPEAKER_05 | SPEAKER_01 | WRONG | E4 |
| | ref | हँ | | | |
| | hyp | त | | | |
| **>>** |  130.31– 135.71 | SPEAKER_02 | SPEAKER_00 | ok | E2 |
| | ref | हँ सबकेँ अपना मेन (main) मेन (main) शहरमे अहाँकेँ सबकेँ नाम हेतै जेना <noise>जय उदयपुर (Udaypur) | | | |
| | hyp | अहाँ सबके अपना मेन मेन शहर मे अहाँके सबके नाम हेते जेना केना झारखण्ड | | | |
|    |  134.88– 138.17 | SPEAKER_05 | SPEAKER_02 | WRONG | E4 |
| | ref | जेना झारखंडमे लैंड (land) ऑफ (of) फॉरेस्ट (forest) झारखंडकेँ कहल जाइए। | | | |
| | hyp | केना झारखण्ड में लैंड ऑफ फोरेस्ट झारखण्ड के कहल जाय | | | |
|    |  138.56– 139.01 | SPEAKER_02 | SPEAKER_00 | ok | E2 |
| | ref | हूँ | | | |
| | hyp | ह | | | |
|    |  141.06– 143.04 | SPEAKER_02 | SPEAKER_00 | ok | E2 |
| | ref | और कोनो बिहारमे <noise> एहन स्पेसिफिक (specific) नाम ? | | | |
| | hyp | ओर कोनो बिहार मे है ह नाम | | | |

<sub>Reproduce: `uv run python scripts/export_clip.py --sample-id maithili_008 --system baseline`</sub>

---

## Case 7. A heavily code-mixed segment
*Code-mixing is in the corpus title and its curation pipeline but was never quantified. Corpus CMI is 12.2; these are the segments where English and the native script interleave.*

**1,872 segments match** (1.90% of the corpus). Median-duration match shown.

- clip `tamil_072` · recording `tamil_ff_010` · Tamil · Far field
- segment 24 of 155, 5.27 s, 21 reference words
- overlap on this segment: 17% (partial); clip overlap 13.0%
- speakers: 2 in reference, 2 hypothesised
- clip scores: DER 45.9 (miss 7.8 / FA 9.0 / conf 29.2), cpWER 94.4, WDER 42.5
- this segment: seg_wer 0.71, speaker WRONG (expected `SPEAKER_01`, got `SPEAKER_00`), class **E4**

| | time / text | ref spk | hyp spk | attribution | class |
|---|---|---|---|---|---|
|    |   32.84–  36.71 | Speaker0 | SPEAKER_00 | ok | E2 |
| | ref | அ [Vocalization] அது வந்து மதியம் ஸ்னாக்ஸ்(snacks) வேணும் ப்ரோ(bro) சைடிஷ்(side dish)கு வேற ஒண்ணுமே இல்ல. | | | |
| | hyp | ப பா்த்த ார | | | |
|    |   36.46–  37.57 | Speaker1 | SPEAKER_00 | WRONG | E4 |
| | ref | எது பத்து(10) பாக்கெட்(packet) ஆஹ்?. | | | |
| | hyp | *(empty)* | | | |
|    |   37.61–  39.46 | Speaker0 | SPEAKER_00 | ok | E2 |
| | ref | பத்து(10) பேக்கெட்(packet)லா இல்ல ப்ரோ(bro) டூ(2) த்ரீ(3) பேக்கெட்ஸ்(packets). | | | |
| | hyp | *(empty)* | | | |
| **>>** |   39.98–  45.25 | Speaker1 | SPEAKER_00 | WRONG | E4 |
| | ref | ஓகே(okay) ஓகே(okay) ப்ரோ(bro) மெய்யழகன்(Meiyazhagan)ஆ  உங்க வந்து ஆஃபீஸ்(office)ல எல்லாரு உங்கள பாக்குறாங்க அத பத்தி என்ன நெனைக்குறிங்க? | | | |
| | hyp | ஓகே ஓகே ப்ரோ மெயில்ன வெயிலகனா உங்க வந்த ஆபீஸ்ல எல்லாரும் உங்க பாக்குறாங்க அதை பத்தி என்ன நினைக்கிறீங்க யாரு | | | |
|    |   41.22–  41.81 | Speaker0 | SPEAKER_00 | ok | - |
| | ref | [Unintelligible] | | | |
| | hyp | மெயில்ன வெயிலகனா உங்க | | | |
|    |   44.93–  46.14 | Speaker0 | SPEAKER_00 | ok | E2 |
| | ref | யாரு ப்ரோ(bro) பாத்தாங்க? | | | |
| | hyp | யாரு யாரரு பர | | | |
|    |   46.32–  47.49 | Speaker1 | SPEAKER_00 | WRONG | E4 |
| | ref | ஆஹ் ஆஹ் யாருலாம் பாத்த. | | | |
| | hyp | பாாங்கய ஆஹ் ஆ் ஆ எனக்கு | | | |

<sub>Reproduce: `uv run python scripts/export_clip.py --sample-id tamil_072 --system baseline`</sub>

---

## Case 8. No overlap, no excuse — attribution failing on clean speech
*Speaker-correctness is 75% even with *no* overlapping speech, so overlap is not the only cause. These are clustering errors: two voices judged to be one person, or one judged to be two.*

**555 segments match** (0.56% of the corpus). Median-duration match shown.

- clip `punjabi_044` · recording `punjabi_itw_012` · Punjabi · In the wild
- segment 87 of 110, 3.58 s, 14 reference words
- overlap on this segment: 0% (none); clip overlap 0.0%
- speakers: 4 in reference, 4 hypothesised
- clip scores: DER 11.2 (miss 1.6 / FA 0.9 / conf 8.7), cpWER 34.3, WDER 8.5
- this segment: seg_wer 0.14, speaker WRONG (expected `SPEAKER_03`, got `SPEAKER_02`), class **E3**

| | time / text | ref spk | hyp spk | attribution | class |
|---|---|---|---|---|---|
|    |  627.11– 636.71 | Speaker D | SPEAKER_02 | ok | E1 |
| | ref | ਪੁੱਤ ਜੇ ਬੈਂਕ(Bank) 'ਚ ਰਖਾਉਣਾ ਸੀ ਤਾਂ ਬਾਕੀ ਰੱਖ ਲੈਂਦੇ ਹੱਥਾਂ ਦੀਆਂ ਮੁੰਦੀਆਂ ਅਤੇ ਚੂੜੀਆਂ ਤਾਂ ਪਾ ਕੇ ਰੱਖਦੀ ਤੂੰ ਇਸ ਤਰ੍ਹਾਂ ਕੋਈ ਵੇਖੇਗਾ ਤਾਂ ਕੀ ਆਖੇਗਾ? ਕਿ ਇਹਨੂੰ ਕੁਝ ਪਾਇਆ ਹੀ ਨਹੀਂ ਕਿਸੇ ਨੇ | | | |
| | hyp | ਪੁੱਤ ਜੇ ਬੈਂਕ ' ਰਖਾਉਣਾ ਸੀ ਤਾਂ ਬਾਕੀ ਰੱਖ ਲੈਂਦੇ ਹੱਥਾਂ ਦੀਆਂ ਮੁੰਦੀਆਂ ਤੇ ਚੂੜੀਆਂ ਤੇ ਪਾ ਕੇ ਰੱਖਦੀ ਤੂੰ ਇਸ ਤਰ੍ਹਾਂ ਕੋਈ ਵੇਖੇਗਾ ਤੇ ਕੀ ਆਖੇਗਾ ਕਿ ਇਹਨੂੰ ਕੁੱਝ ਪਾਇਆ ਹੀ ਨਹੀਂ ਕਿਸੇ | | | |
|    |  636.97– 641.51 | Speaker A | SPEAKER_02 | WRONG | E4 |
| | ref | ਮੰਮੀ(Mummy) ਮੰਮੀ(Mummy) ਕਹਿੰਦੇ ਸੀ ਕਿ ਸੋਨਾ ਆਪਾਂ ਲੋਕਰ(Locker) 'ਚ ਰੱਖਣਾ ਵਾ ਅਤੇ ਮੈਂ ਲਾਹ ਕੇ ਦੇ ਦਿੱਤਾ ਉਹਨਾਂ ਨੂੰ | | | |
| | hyp | ਮੰਮੀ ਮੰਮੀ ਕਹਿੰਦੇ ਸੀ ਕਿ ਸੋਨਾ ਆਪਾਂ ਲੋਕਰ ' ਰੱਖਣਾ ਵਾ ਤੇ ਮੈਂ ਲਾ ਕੇ ਦੇ ਤਾ ਉਹਨਾਂ ਨੂੰ | | | |
|    |  641.85– 653.45 | Speaker D | SPEAKER_02 | ok | E1 |
| | ref | ਪੁੱਤ ਮੈਂ ਤੈਨੂੰ ਤਾਂ ਹੀ ਕਹਿੰਦੀ ਆਂ ਤੂੰ ਬੜੀ ਭੋਲੀ ਆਂ ਤੂੰ ਇਹਨਾਂ ਨੂੰ ਕਹਿ ਨਹੀਂ ਸਕਦੀ ਪੀ ਇਹ ਮੇਰੇ ਮਾਂ ਪਿਓ ਨੇ ਪਾਇਆ ਵਾ ਇਹ ਮੈਂ ਪਾਉਣਾ ਵਾ ਮੇਰੀ ਗੱਲ ਦਾ ਗੁੱਸਾ ਨਾ ਕਰੀਂ ਕਿਤੇ ਤੇਰੀ ਸੱਸ ਨੇ ਤੇਰੇ ਕੋਲੋਂ ਸੋਨਾ ਲੈ ਕੇ ਵੇਚ ਤਾਂ ਨਹੀਂ ਦਿੱਤਾ | | | |
| | hyp | ਮੈਂ ਤੈਨੂੰ ਤਾਂ ਹੀ ਕਹਿੰਦੀ ਹਾਂ ਤੂੰ ਬੜੀ ਭੋਲੀ ਆ ਤੂੰ ਇਹਨਾਂ ਨੂੰ ਕਹਿ ਨਹੀਂੀ ਸਕਦੀ ਵੀ ਇਹ ਮੇਰੇ ਮਾਂ ਪਿਓ ਨੇ ਪਾਇਆ ਵਾ ਇਹ ਮੈਂ ਪਾਉਣਾ ਵਾ ਮੇਰੀ ਗੱਲ ਦਾ ਗੁੱਸਾ ਨਾ ਕਰੀ ਕਿਤੇ ਤੇਰੀ ਸੱਸ ਨੇ ਤੇਰੇ ਕੋਲ ਸੋਨਾ ਲੈ ਕੇ ਵੇਚਦੇ ਨਹੀਂ ਦਿੱਤਾ | | | |
| **>>** |  655.09– 658.67 | Speaker A | SPEAKER_02 | WRONG | E3 |
| | ref | ਮੰਮੀ(Mummy) ਕਿੱਦਾਂ ਦੀਆਂ ਗੱਲਾਂ ਕਰਨ ਡਏ ਜੇ ਤੁਸੀਂ ਇਹ ਮੇਰਾ ਸੋਨਾ ਕਾਹਤੋਂ ਵੇਚਣਗੇ? | | | |
| | hyp | ਮੰਮੀ ਕਿੱਦਾਂ ਦੀਆਂ ਗੱਲਾਂ ਕਰਨ ਡ ਜੇ ਤੁਸੀਂ ਇਹ ਮੇਰਾ ਸੋਨਾ ਕਾਹਤੋਂ ਵੇਚਣਗੇ | | | |
|    |  658.95– 669.33 | Speaker D | SPEAKER_02 | ok | E1 |
| | ref | ਪੁੱਤ ਅੱਜ ਕੱਲ੍ਹ ਭਾਂਤ ਭਾਂਤ ਦੀ ਦੁਨੀਆ ਫਿਰਦੀ ਆ ਗੱਲ ਸੁਣ ਲੈ ਮੇਰੀ ਕੰਨ ਖੋਲ੍ਹ ਕੇ ਤੂੰ ਆਪਣੀ ਸੱਸ ਨੂੰ ਕਹਿ ਬੈਂਕ(Bank) ਚੋਂ ਕਢਾ ਕੇ ਦੇਵੇ ਤੈਨੂੰ ਸੋਨਾ ਅਤੇ ਪਾ ਕੇ ਰੱਖ ਲਾਹੀਂ ਨਾ ਉਹਨੂੰ | | | |
| | hyp | ਪੁੱਤ ਅੱਜ ਕੱਲ੍ਹ ਭਾਂਤ ਭਾਂਤ ਦੀ ਦੁਨੀਆਂ ਫਿਰਦੀ ਆ ਗੱਲ ਸੁਣ ਲ ਮੇਰੀ ਕੰਡ ਖੋਲ ਕੇ ਤੂੰ ਆਪਣੀ ਸੱਸ ਨੂੰ ਕਹਿ ਬੈਂਕ ਚੋਂ ਕਢਾ ਕੇ ਦਵੇ ਤੈਨੂੰ ਸੋਣਾ ਤੇ ਪਾ ਕੇ ਰੱਖ ਲਾਈਨਾਂ ਉਹਨੂੰ | | | |
|    |  669.91– 676.91 | Speaker A | SPEAKER_03 | ok | E1 |
| | ref | ਮੰਮੀ(Mummy) ਹੁਣ ਮੈਂ ਖੜ੍ਹੇ ਪੈਰ ਕਿੱਦਾਂ ਕਹਿ ਦਿਆਂ ਉਹਨਾਂ ਨੂੰ ਕਿ ਮੇਰਾ ਸੋਨਾ ਲਿਆ ਕੇ ਦਿਓ ਲੋਕਰ(Locker) 'ਚ ਰੱਖਣ ਵਾਸਤੇ ਤਾਂ ਉਹਨਾਂ ਨੇ ਮੇਰੇ ਕੋਲੋਂ ਲਵਾਇਆ ਸੀ | | | |
| | hyp | ਮੰਮੀ ਹੁਣ ਮੈਂ ਖੜ੍ਹੇ ਪੈਰ ਕਿੱਦਾਂ ਕਹਿ ਦ ਉਹਨਾਂ ਨੂੰ ਕਿ ਮੇਰਾ ਸੋਨਾ ਲਿਆ ਕੇ ਦਉ ਲੋਕੌਕਰ 'ਚ ਰੱਖਣ ਵਾਸਤੇ ਤਾਂ ਉਹਨਾਂ ਨੇ ਮੇਰੇ ਕੋਲ ਲਵਾਇਆ ਸੀ | | | |
|    |  677.27– 685.35 | Speaker D | SPEAKER_02 | ok | E1 |
| | ref | ਪੁੱਤ ਤੂੰ ਇੱਕ(1) ਵਾਰ ਗੱਲ ਕਰਕੇ ਵੇਖ ਜੇ ਨਾ ਕਢਵਾ ਕੇ ਦੇਣਗੇ ਫਿਰ ਮੈਂ ਗੱਲ ਕਰਾਂਗੀ ਇਹਨਾਂ ਨਾਲ ਇਹ ਕੌਣ ਹੁੰਦੇ ਆ ਮੇਰੀ ਧੀ ਦੀਆਂ ਟੂੰਬਾਂ ਲਵਾਉਣ ਵਾਲੇ | | | |
| | hyp | ਪੁੱਤ ਤੇ ਇੱਕ ਵਾਰੀ ਗੱਲ ਕਰਕੇ ਵੇਖ ਜੇ ਨਾ ਕਢਾ ਕੇ ਦੇਣਗੇ ਫੇਿਰ ਮੈਂ ਗੱਲ ਕਰਾਂਗੀ ਇਹਨਾਂ ਨਾਲ ਇਹ ਕੌਣ ਹੁੰਦੇ ਆ ਮੇਰੀ ਧੀ ਦੀਆਂ ਟੂੰਬਾਂ ਲਵਾਉਣ ਵਾਲੇ | | | |

<sub>Reproduce: `uv run python scripts/export_clip.py --sample-id punjabi_044 --system baseline`</sub>
