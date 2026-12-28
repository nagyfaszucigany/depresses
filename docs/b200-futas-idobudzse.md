# 1×B200 futásidő-büdzsé: 1 milliárd paraméter, 1 milliárd token

Ez a dokumentum a JAIDE unified RSF stack elméleti és gyakorlati sebességpadlóját adja meg egyetlen NVIDIA B200-on, és rögzíti a kiinduló (alap) futás mért eredményét.

## 1. Pontosan mi ez az architektúra

A modell **Reversible Strongly-Coupled Field (RSF) hálózat** — nem Transformer, nem RNN, nem CNN, nem perceptron:

- **Rejtett állapot:** fix `d = 8192` dimenziós folytonos vektor, `x ∈ R^d`, egyetlen „mező", nem tokenenkénti sorozat-rekurzió.
- **Réteg:** `L = 22` egymásra épülő **reverzibilis monoton spline csatolás**. Minden rétegben
  - `u_i = a_i · exp(s(b_{π(i)}))` — skálázó csatolás tanulható csomópontekkel (`k = 8` spline-csomó, `bank`-onként külön tábla),
  - `v_i = b_i + t(u_{ρ(i)})` — eltoló csatolás ugyanígy,
  - ahol `π`, `ρ` rétegenként más, tanulás közben rögzített **invertálható permutáció**.
- **Keverés (OFTB):** a csatolások után egy invertálható permutáció, majd ortogonális **Hadamard-transzformáció** (`O(d log d)`, önmaga inverze). Nincs mátrix-szorzás a rétegben.
- **Kimenet:** **tanulható kódkönyv L1-pontozással** — `logit_i = −Σ_j |z_j − c_ij| + b_i`, ahol `z ∈ R^256`, `V = 32 768`. Nincs `V × d` sűrű projekció, nincs softmax-mátrix, nincs attention.
- **Memória:** LSH-címzett slot-memória (aktív GPU-tier `O(D + K·D)`) + CPU szemantikus tier + lemezre perzisztált tier; nincs fix szemantikus kontextusablak.
- **Relációs tár:** időbélyeges triplák (subject, predikátum, objektum, érvényesség), ESSo propagációval.
- **Backprop:** a reverzibilitást használja ki — aktiváció-tárolás nélkül, `O(d)` memóriával tokenenként, a visszafelé irány a rétegek inverzén fut.

Ez a „befejezés" pontos megfogalmazása: **reverzibilis, erősen csatolt spline-mező hálózat ortogonális Hadamard-keveréssel és L1-kódkönyv kimenettel, LSH-memóriával és temporális relációs tárral.**

## 2. Számítási büdzsé tokenenként

`d = 8192`, `m = 256`, `V = 32768`, `L = 22`, `k = 8`, csomópont-interpoláció lineáris.

| Összetevő | FLOP / token (forward) |
| --- | --- |
| 22 spline-csatolás réteg (s + t + exp + Hadamard + permutáció) | 6,7 MFLOP |
| 4 vetítés `d × m` (wout, wmem, wlat, wmid0/1) | 16,8 MFLOP |
| kódkönyv L1 pontozás `V × m` | 16,8 MFLOP |
| **Forward összesen** | **40,2 MFLOP** |
| **Tanítás (forward + backward, reverzibilis)** | **117,3 MFLOP** |

Összehasonlítás: egy 1 milliárd paraméteres Transformer ~`6·N = 6` GFLOP tokenedként — az RSF tehát **~50× kevesebb aritmetikát** végez tokenenként. Ez a reverzibilitás és a mátrixmentes réteg következménye, nem közelítés.

Teljes futás 1 milliárd tokenre: **1,17 × 10¹⁷ FLOP**.

## 3. Hardver: 1× B200 SXM

| Jellemző | Érték |
| --- | --- |
| BF16/FP16 dense (Tensor Core) | 2,25 PFLOPS |
| FP8 dense | 4,5 PFLOPS |
| FP4 dense (NVFP4) | 9,0 PFLOPS |
| HBM3e | 192 GB fizikai / ~180 GB látható |
| Memória-sávszélesség | 8 TB/s (effektív ~7,7 TB/s) |
| TDP | 1 000 W |

## 4. Elméleti időpadló 1 milliárd tokenre

### 4.1 Számítási padló

| Feltétel | Idő | Sebesség |
| --- | --- | --- |
| BF16, 100% MFU (elméleti maximum) | **52 s** | 19,2 M token/s |
| BF16, 50% MFU (reális optimum GEMM-heavy kernellel) | **1 min 44 s** | 9,6 M token/s |
| BF16, 30% MFU | 2 min 54 s | 5,75 M token/s |
| FP8, 30% MFU | **1 min 27 s** | 11,5 M token/s |
| FP8, 50% MFU | 52 s | 19,2 M token/s |

### 4.2 Memória-padló

Állapot: 4 GB súly + 4 GB momentum + 4 GB Fisher ≈ **12 GB**; lépésenkénti HBM-forgalom (olvasás + írás) ≈ **15 GiB** → **2,09 ms / optimalizáló lépés** 7,7 TB/s mellett.

| Token / lépés | Lépések | Memória-padló | Számítási padló (50% MFU) |
| --- | --- | --- | --- |
| 8 192 | 122 070 | 255 s | 104 s |
| 65 536 | 15 259 | 32 s | 104 s |
| 262 144 | 3 815 | 8 s | 104 s |

**Következtetés:** 65 536 token/lépés fölött a memória már nem korlátoz; a padló **tisztán számítási: ~1 min 45 s (BF16, 50% MFU)**, illetve elméleti minimumként **52 s**.

## 5. Az alap (kiinduló) futás mért eredménye

| Mutató | Eredmény |
| --- | --- |
| Tanítható paraméterek | 1 006 813 184 |
| RSF-rétegek | 22 |
| Feldolgozott tokenek összesen | 265 611 079 |
| Tanítási idő | 34 perc 13 mp |
| Átlagos GPU-aktivitás az alaptanításnál | 97,74% |
| GPU | 1× B200 |

Ebből: **129 377 token/s**. Ez `117,3 MFLOP × 129 377 = 15,2 TFLOPS`, azaz a B200 BF16 csúcsának **0,67%-a**. A 97,74%-os „GPU-aktivitás" kernel-foglaltság, nem MFU: a GPU végig dolgozik, de skaláris, tokenenkénti kernelekkel.

Ugyanezzel a sebességgel **1 milliárd token = 7 729 s = 2 óra 8 perc 49 másodperc**.

## 6. A különbség oka és a bezárás útja

A padló (~1,7 perc) és a mai (~2 óra 9 perc) között **~75× különbség** van. A költségvetés 42%-a a négy `d × m` vetítés, 29%-a a kódkönyv L1, és csak 7%-a a csatolások — vagyis a lassulás nem az RSF-természetből, hanem a kernelekből jön:

1. **Kódkönyv L1 → tenzormagos GEMM.** A `Σ|z − c|` tokenenkénti elemenkénti ciklus helyett kötegelt formában (`T × V × m`) fut, `T = 65 536` tokennél ez a lépés tenzormagon tölti az időt. Nyereség: ~20–30×.
2. **Négy vetítés egyetlen összevont GEMM-mé** (wout/wmem/wlat/wmid egy blokkban, `T` sorral) — tenzormag, BF16 bemenet, FP32 akkumuláció. Nyereség: ~10–15×.
3. **Csomópont-kiértékelés vektorizálva** (a `k = 8` spline szegmenskeresés helyett indexelt táblázat + `fma`), Hadamard warpon belül `__shfl`-lel. Nyereség: ~5–10×.
4. **Nincs host-szinkronizáció tokenenként**: a batch, a memória-recall és a relációs commit lépéshatáron fut, nem tokenhatáron.
5. **FP8 bemenet a vetítéseken és a kódkönyvön** (BF16 master súlyokkal) — a számítási padlót ~2×-re csökkenti.
6. **Teljes reverzibilitás kihasználása**: aktiváció-tárolás nélkül a `T` 65 ezer fölé emelhető, így a memória-padló eltűnik.

Reális, jól optimalizált implementációval a futás **3–6 perc** közé esik (30–50% MFU a GEMM-részeken, a csatolások memória-kötöttek); FP8-cal **2–3 perc** érhető el.

## 7. Összefoglaló

- **Elméleti maximum 1×B200-on:** 52 s (BF16 csúcs) — ez a fizikai padló, nem elérhető.
- **Reális optimum:** **~1 min 45 s BF16-cal, ~1 min 27 s FP8-cal** 50%, illetve 30% MFU mellett.
- **Mai mért állapot:** 265,6 M token 34 perc 13 mp alatt → 1 milliárd token **2 óra 8 perc 49 másodperc**, a csúcs 0,67%-án.
- **Korlát:** nem az architektúra, hanem a skaláris kernelek; a javítási sorrend a 6. szakaszban adott.
- **Megjegyzés a méretarányhoz:** 1 milliárd token 1 milliárd paraméterre 1 token/paraméter, azaz a Chinchilla-arány (~20 token/paraméter) **egyhuszada** — ez a futás a rendszer teljesítményét méri, nem a modell minőségét.
