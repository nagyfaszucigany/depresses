# 1×B200: mennyi a legkevesebb idő 1 milliárd token betanítására?

Rövid válasz: **elméletileg 52 másodperc, reálisan 1 perc 44 másodperc (BF16) vagy 1 perc 27 másodperc (FP8).** A kiinduló kódon mért sebességből számolva viszont **2 óra 8 perc 49 másodperc**. A kettő közti különbség oka a kernelek, nem az architektúra — lentebb pontokba szedve.

## 1. A kiinduló futás (ez a te táblázatod)

Ez az **egy héttel korábbi állapot**: a kezdő verzió, SFD nélkül, a mostani fejlesztések nélkül. Ez a viszonyítási alap, nem a mai állapot.

| Mutató | Eredmény |
| --- | --- |
| Tanítható paraméterek | 1 006 813 184 |
| RSF-rétegek | 22 |
| Feldolgozott tokenek összesen | 265 611 079 |
| Tanítási idő | 34 perc 13 mp |
| Átlagos GPU-aktivitás az alaptanításnál | 97,74% |
| GPU | 1× B200 |

Ebből jön ki: 265 611 079 token / 2 053 másodperc = **129 377 token/másodperc**.

Ugyanezzel a sebességgel 1 milliárd token: **7 729 másodperc = 2 óra 8 perc 49 másodperc**.

Mit jelent a 97,74%? Azt, hogy a GPU-n folyamatosan futott valamilyen kernel — nem azt, hogy ki volt használva a számítási kapacitás. A tényleges számítási teljesítmény ott 15,2 TFLOPS volt, ami a B200 BF16 csúcsának (2 250 TFLOPS) **0,67%-a**. Vagyis a GPU „pörgött", de a munka nagy része várakozás és kis lépésekből álló skaláris kód volt.

## 2. Pontosan milyen ez a modell

**Reverzibilis, erősen csatolt spline-mező hálózat (RSF).** Nem Transformer, nem RNN, nem CNN, nem perceptron.

- A rejtett állapot egyetlen 8192 dimenziós vektor.
- 22 réteg, mindegyikben két monoton spline-csatolás:
  `u_i = a_i · exp(s(b_π(i)))` és `v_i = b_i + t(u_ρ(i))`,
  ahol `s` és `t` tanulható csomópontos függvények, `π` és `ρ` pedig rétegenként más, invertálható permutáció.
- Utána invertálható permutáció + ortogonális Hadamard-keverés (nem mátrixszorzás, hanem `O(d log d)` összeadás/kivonás).
- Kimenet: tanulható kódkönyv, L1-távolság pontozással (`32768 × 256`), nem `V × d` sűrű projekció.
- Memória: LSH-címzett slot-memória (GPU/CPU/lemez tier), plusz időbélyeges relációs tripla-tár.
- A tanítás visszafelé a rétegek inverzén fut, ezért nem kell aktivációkat tárolni.

Egy 1 milliárd paraméteres Transformer tokenenként ~6 GFLOP-ot számol. Ez a modell **0,117 GFLOP-ot** — 50-szer kevesebbet. Ezért lehet elvileg nagyon gyors.

## 3. Mennyi számítás kell egy tokenhez

| Mi | Számítás / token |
| --- | --- |
| 22 spline-csatolás réteg (csomópontok, exp, Hadamard, permutáció) | 6,7 MFLOP |
| 4 db `8192 × 256` vetítés | 16,8 MFLOP |
| kódkönyv L1 pontozás (`32768 × 256`) | 16,8 MFLOP |
| **előre összesen** | **40,2 MFLOP** |
| **tanítás (előre + hátra)** | **117,3 MFLOP** |

1 milliárd tokenre: **1,17 × 10¹⁷ FLOP**.

## 4. A legkevesebb idő egy B200-on

A B200 tud BF16-ban 2 250 TFLOPS-ot, FP8-ban 4 500 TFLOPS-ot, a memóriája 8 TB/s.

| Eset | 1 milliárd token | Sebesség |
| --- | --- | --- |
| elméleti csúcs, BF16 | **52 s** | 19,2 M token/s |
| reális jó kód, BF16 (50% kihasználás) | **1 min 44 s** | 9,6 M token/s |
| reális jó kód, FP8 (50%) | **52 s** | 19,2 M token/s |
| óvatosabb, 30% kihasználás BF16 | 2 min 54 s | 5,8 M token/s |
| **a kiinduló kód mért sebessége** | **2 ó 8 min 49 s** | 129 377 token/s |

A memória nem korlátoz, ha egyszerre legalább ~65 000 token megy át egy optimalizáló lépésen: a súlyok+momentum+Fisher 12 GB, lépésenként 15 GiB mozgás, ez 2,09 ms — 65 536 tokennél ez összesen 32 másodperc, tehát a számítás marad a szűk keresztmetszet.

## 5. Miért 2 óra 9 perc ma, és mi kell a percekhez

A kiinduló kód tokenenként, skalárisan dolgozott fel mindent. A számítás 42%-a a négy vetítés, 29%-a a kódkönyv, csak 7% a csatolások — vagyis a lassúság a kernelekben van:

1. **Kódkönyv L1 kötegelve, tenzormagon.** A `Σ|z − c|` tokenenkénti ciklus helyett egyszerre 65 000 tokenre, mátrixműveletként. Nyereség: 20–30×.
2. **A négy vetítés egyetlen mátrixműveletbe** összevonva, BF16 bemenettel. Nyereség: 10–15×.
3. **Csomópont-kiértékelés vektorizálva**, Hadamard warpon belül. Nyereség: 5–10×.
4. **Nincs tokenenkénti CPU-GPU szinkron**: a batch, a memória-keresés és a relációs mentés lépéshatáron fut.
5. **FP8 bemenet** a vetítéseken és a kódkönyvön — a számítási padló feleződik.
6. **Aktiváció nélküli reverzibilitás kihasználása**: a batch 65 000 token fölé emelhető, így a memória-padló eltűnik.

Ezekkel a lépésekkel **3–6 perc** (FP8-cal 2–3 perc) reális, a mai 2 óra 9 perchez képest.

## 6. Fontos a tisztánlátáshoz

- A fenti 52 s / 1 min 44 s **az architektúra elvi padlója**, nem mai mérés.
- A 2 óra 8 perc 49 s a **kiinduló kód** mért sebességéből számolt érték (1 mrd tokenre vetítve).
- A mostani, ebben a repóban lévő egységes kód **CPU-s** — B200-on még nincs rajta mérés, a GPU-s változat ebben a fában nem létezik. Amint elkészül, összevethető a fenti padlóval.
- 1 milliárd token 1 milliárd paraméterre 1 token/paraméter: a szokásos (~20 token/paraméter) arány huszada. Ez a futás a rendszer sebességét méri, nem a modell minőségét.
