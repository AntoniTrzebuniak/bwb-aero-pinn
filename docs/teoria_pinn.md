# Sieci neuronowe informowane fizyką (PINN) w symulacji opływu skrzydła — opis teoretyczny implementacji

Dokument opisuje teorię stojącą za kodem w repozytorium `wing_pinn` (NVIDIA Modulus‑Sym 1.8, PyTorch 2.5): model fizyczny, sposób jego zakodowania w sieci neuronowej, funkcję straty, procedurę treningu oraz wzory użyte do wyznaczania wszystkich raportowanych współczynników aerodynamicznych. Odwołania do plików wskazują, gdzie dany element jest zaimplementowany.

---

## 1. Sformułowanie zadania

### 1.1. Obiekt i układ współrzędnych

Obiektem referencyjnym (etap wstępny przed docelowym BWB) jest proste skrzydło wyciągnięte z profilu AG25 o rozpiętości $b = 1{,}2\ \text{m}$ i cięciwie $c = 0{,}2515\ \text{m}$ (`geometry/ag25 - 120cm.stl`). Plik STL jest w milimetrach, w układzie CAD (X – cięciwa, Y – grubość, Z – rozpiętość). Moduł `src/geometry.py` przekształca siatkę do **układu solvera**:

| oś | znaczenie | konwencja |
|---|---|---|
| $x$ | strumieniowa (wzdłuż cięciwy) | krawędź natarcia w $x=0$ |
| $y$ | rozpiętość | skrzydło wycentrowane, płaszczyzna symetrii $y=0$ |
| $z$ | pionowa | środek grubości profilu w $z=0$ |

Przekształcenie: $\mathbf{x}_{\text{solver}} = s\mathbf{M}\mathbf{x}_{\text{CAD}} + \mathbf{t}$, gdzie $s = 10^{-3}$ (mm → m), $\mathbf{M}$ – macierz permutacji osi (`axis_map: [x, z, y]`), $\mathbf{t}$ – translacja. Powierzchnia referencyjna (rzut na płaszczyznę $xy$) liczona jest bezpośrednio z siatki:

$$
S_{\text{ref}} = \tfrac{1}{2}\sum_{i\in\text{trójkąty}} A_i\,|n_{z,i}|
$$

(każdy element rzutu liczy się raz dla powierzchni górnej i raz dla dolnej, stąd $\tfrac12$). Dla AG25: $S_{\text{ref}} = 0{,}3019\ \text{m}^2$.

Ponieważ geometria i napływ są symetryczne względem $y=0$, rozwiązywana jest **połówka** domeny ($y \ge 0$) z warunkiem symetrii (`half_model: true`).

### 1.2. Wirtualny tunel aerodynamiczny

Domena obliczeniowa $\Omega$ to prostopadłościan (`Box`) pomniejszony o bryłę skrzydła (operacja CSG `tunnel - wing` na funkcjach odległości ze znakiem, SDF):

$$
\Omega = \{\mathbf{x}\in \text{Box} : \ \phi_{\text{wing}}(\mathbf{x}) < 0\}
$$

Rozmiary wyrażone w cięciwach (`custom.tunnel`): 3 c przed krawędzią natarcia, 6 c za krawędzią spływu, 2 c poza końcówką, $\pm 3$ c w pionie.

---

## 2. Model fizyczny

### 2.1. Równania Naviera–Stokesa

Powietrze traktowane jest jako płyn newtonowski, nieściśliwy, przepływ stacjonarny i laminarny (brak modelu turbulencji). W układzie SI:

$$
\nabla\cdot\mathbf{u} = 0
$$

$$
\rho\,(\mathbf{u}\cdot\nabla)\mathbf{u} = -\nabla p + \mu\,\nabla^2\mathbf{u},\qquad \mu = \rho\,\nu
$$

z $\rho = 1{,}225\ \text{kg/m}^3$, $\nu = 1{,}48\cdot10^{-5}\ \text{m}^2/\text{s}$. Modulus‑Sym (`NavierStokes(dim=3, time=False)`) zapisuje składowe pędu w postaci zachowawczej z pełnym tensorem naprężeń lepkich, np. dla kierunku $x$:

$$
r_{m_x} = \rho\left(u\,\partial_x u + v\,\partial_y u + w\,\partial_z u + u\,\nabla\!\cdot\!\mathbf{u}\right) + \partial_x p
+ \partial_x\!\left(\tfrac{2}{3}\mu\,\nabla\!\cdot\!\mathbf{u}\right)
- \partial_x(\mu\,\partial_x u) - \partial_y(\mu\,\partial_y u) - \partial_z(\mu\,\partial_z u) - \partial_x(\mu\,\nabla\!\cdot\!\mathbf{u})
$$

(człony z $\nabla\cdot\mathbf{u}$ znikają dla rozwiązania dokładnego; dla sieci są dodatkową karą za naruszenie ciągłości). Analogicznie $r_{m_y}$, $r_{m_z}$ oraz $r_c = \nabla\cdot\mathbf{u}$. Sieć jest trenowana tak, aby wszystkie cztery **residua** $r_c, r_{m_x}, r_{m_y}, r_{m_z}$ były zerowe w całej objętości $\Omega$.

### 2.2. Napływ

$$
V_\infty = 15\ \text{m/s},\qquad
\mathbf{u}_\infty = V_\infty\,(\cos\alpha,\ 0,\ \sin\alpha)
$$

Kąt natarcia $\alpha$ realizowany jest przez pochylenie wektora napływu (skrzydło pozostaje nieobrócone). Liczba Reynoldsa względem cięciwy:

$$
Re_c = \frac{V_\infty c}{\nu} = \frac{15\cdot 0{,}2515}{1{,}48\cdot10^{-5}} \approx 2{,}55\cdot 10^{5}
$$

### 2.3. Bezwymiarowanie (`src/physics.py`, klasa `FlowScales`)

Sieć nigdy nie operuje na wielkościach SI. Wszystkie równania są rozwiązywane w zmiennych bezwymiarowych:

$$
\mathbf{x}^* = \frac{\mathbf{x}}{c},\qquad
\mathbf{u}^* = \frac{\mathbf{u}}{V_\infty},\qquad
p^* = \frac{p}{\rho V_\infty^2},\qquad
\nu^* = \frac{\nu}{V_\infty c} = \frac{1}{Re_c},\qquad \rho^* = 1
$$

Dzięki temu równania pędu przyjmują postać $(\mathbf{u}^*\cdot\nabla^*)\mathbf{u}^* = -\nabla^* p^* + \tfrac{1}{Re}\nabla^{*2}\mathbf{u}^*$, a wszystkie wejścia i wyjścia sieci są rzędu jedności (warunek konieczny dobrej kondycji treningu). Konwersja z powrotem do SI:

| wielkość           | wzór                                                            |
| ------------------ | --------------------------------------------------------------- |
| prędkość           | $\mathbf{u} = V_\infty\mathbf{u}^*$                             |
| ciśnienie          | $p = \rho V_\infty^2p^*$                                        |
| gradient prędkości | $ \nabla \mathbf{u} = \dfrac{V_\infty}{c}\nabla^*\mathbf{u}^* $ |
| długość            | $\mathbf{x} = c\mathbf{x}^*$                                    |

Dla AG25 jednostka ciśnienia wynosi $\rho V_\infty^2 = 275{,}6\ \text{Pa}$, a $\nu^* = 3{,}92\cdot 10^{-6}$.

### 2.4. Warunki brzegowe

| granica | warunek | zapis w kodzie (`train.py`) |
|---|---|---|
| wlot $x = x_{\min}$ | Dirichlet: $\mathbf{u}^* = (\cos\alpha, 0, \sin\alpha)$ | `{"u": u_in, "v": 0, "w": w_in}` |
| wylot $x = x_{\max}$ | ciśnienie odniesienia $p^* = 0$ | `{"p": 0}` |
| poszycie skrzydła | przyleganie (no‑slip): $\mathbf{u} = \mathbf{0}$ | `{"u": 0, "v": 0, "w": 0}` |
| ściany tunelu ($z_{\min}, z_{\max}, y_{\max}$) | poślizg: $\mathbf{u}\cdot\mathbf{n} = 0$ | `{"normal_dot_vel": 0}` (opcjonalnie `freestream`) |
| płaszczyzna symetrii $y = 0$ | $v = 0,\ \partial_y u = 0,\ \partial_y w = 0$ | `{"v": 0, "u__y": 0, "w__y": 0}` |

Ściany są rozróżniane po położeniu **i** normalnej zewnętrznej (`src/geometry.py::_face_criteria`), co eliminuje niejednoznaczność na krawędziach pudełka. Wylot z $p^*=0$ ustala poziom ciśnienia – stąd $p_\infty \equiv 0$ we wzorze na $C_p$ (zgodnie z konwencją „gauge pressure” w Ansys Fluent).

---

## 3. Sieć neuronowa informowana fizyką

### 3.1. Idea PINN

Zamiast dyskretyzować domenę siatką (MES/MOS), poszukuje się funkcji ciągłej

$$
\mathcal{N}_\theta:\ (x^*, y^*, z^*) \longmapsto (u^*, v^*, w^*, p^*)
$$

reprezentowanej przez sieć neuronową o parametrach $\theta$. Pochodne przestrzenne potrzebne do równań ($\partial_x u$, $\partial_{xx} u$, …) nie są aproksymowane różnicami skończonymi, lecz liczone **dokładnie** przez automatyczne różniczkowanie (autograd) wyjść sieci względem jej wejść. Parametry $\theta$ dobiera się tak, aby zminimalizować sumę kwadratów residuów równań w losowo próbkowanych punktach kolokacji objętości oraz niespełnienia warunków brzegowych w punktach na granicach. Rozwiązanie nie wymaga siatki objętościowej, a wynik można odczytać w dowolnym punkcie.

### 3.2. Wejście i wyjście sieci (`src/model.py`)

**Wejście (3 neurony):** bezwymiarowe współrzędne punktu $(x^*, y^*, z^*)$. Przed pierwszą warstwą są one dodatkowo afinicznie przeskalowane do przedziału $[-1, 1]$ na podstawie wymiarów tunelu (`Key("x", scale=(środek, półszerokość))`):

$$
\hat{x} = \frac{x^* - x^*_{\text{c}}}{\tfrac12 (x^*_{\max} - x^*_{\min})}
$$

To skalowanie nie jest częścią checkpointu, dlatego `evaluate.py` odtwarza je z `config_snapshot.yaml` danego biegu.

**Wyjście (4 neurony):** bezwymiarowe składowe prędkości i ciśnienie $(u^*, v^*, w^*, p^*)$. Z tych czterech pól i ich pochodnych (autograd) budowane są wszystkie pozostałe wielkości: residua równań, $C_p$, naprężenia ścinające, siły.

### 3.3. Architektura

Sieć w pełni połączona (MLP) `FullyConnectedArch` (`custom.network.arch: fully_connected`):

- 6 warstw ukrytych po 256 neuronów (332 548 parametrów),
- aktywacja SiLU: $\sigma(x) = x/(1+e^{-x})$ – gładka ($C^\infty$), więc drugie pochodne potrzebne w członie lepkim są dobrze określone (ReLU miałoby zerową drugą pochodną),
- normalizacja wag (*weight normalization*): $\mathbf{W} = g\mathbf{v}/\mathbf{v}$ – stabilizuje trening,
- warstwa wyjściowa liniowa.

Pochodne liczone są w trybie `graph.func_arch: true` (functorch / `torch.func`), co dla sieci MLP zmniejsza zużycie pamięci o ~40 % (zmierzono: 4,63 GB → 2,66 GB) przy pełnych batchach.

Opcjonalnie `custom.network.arch: fourier` buduje `FourierNetArch`: zanim wejdą do MLP, znormalizowane współrzędne $\hat{x}\in[-1,1]$ (względem tunelu) są rozwijane w cechy Fouriera $\{\sin(2\pi k\hat{x}),\cos(2\pi k\hat{x})\}$ dla częstotliwości $k$ z `fourier_frequencies` (tryb `axis` – osobno dla $x,y,z$, bez iloczynów mieszanych). Celem jest złagodzenie *spectral bias* zwykłego MLP, które najpierw uczy się gładkich, wielkoskalowych składowych i słabo reprezentuje struktury rzędu cięciwy (spiętrzenie na LE, cienka warstwa przyścienna, ślad). Ustawienie zmienia tylko bazę funkcji sieci, nie PDE ani warunki brzegowe.

### 3.4. Półmodel i odbicie lustrzane

Sieć jest trenowana tylko dla $y \ge 0$. Przy ewaluacji pełnego skrzydła punkty o $y<0$ są odbijane: $(x, y, z)\to(x, -y, z)$, a wielkości nieparzyste względem odbicia zmieniają znak:

$$
v \to -v,\qquad \partial_y u,\ \partial_y w,\ \partial_x v,\ \partial_z v \to -(\cdot)
$$

pozostałe ($u, w, p, \partial_y v, \dots$) są parzyste.

---

## 4. Funkcja straty

### 4.1. Postać ogólna

Każde ograniczenie (równanie lub warunek brzegowy) jest całką z kwadratu residuum po swojej dziedzinie, aproksymowaną metodą Monte Carlo na $N$ losowych punktach (`PointwiseLossNorm`, $\ell_2$):

$$
\mathcal{L}_k = \int_{D_k} \lambda_k(\mathbf{x})\,\big|r_k(\mathbf{x};\theta)\big|^2\,\mathrm{d}D
\;\approx\;
\sum_{i=1}^{N_k} \lambda_k(\mathbf{x}_i)\,\big|r_k(\mathbf{x}_i;\theta)\big|^2\,\Delta D_i,
\qquad \Delta D_i = \frac{|D_k|}{N_k}
$$

gdzie $|D_k|$ to objętość lub pole dziedziny (stąd składowe mają sens fizyczny całki, a nie średniej). Całkowita strata to suma (`loss: sum`):

$$
\mathcal{L}(\theta) = \underbrace{\sum_{e\in\{c,\,m_x,\,m_y,\,m_z\}} \mathcal{L}_e^{\Omega} + \mathcal{L}_e^{\Omega_{\text{near}}}}_{\text{równania (PDE)}}
+ \underbrace{\mathcal{L}_{\text{inlet}} + \mathcal{L}_{\text{outlet}} + \mathcal{L}_{\text{wing}} + \mathcal{L}_{\text{walls}} + \mathcal{L}_{\text{sym}}}_{\text{warunki brzegowe}}
$$

### 4.2. Składowe i wagi $\lambda$ (`custom.loss_weights`)

| składowa              | residuum $r$                            | dziedzina                                                                         | $\lambda$ (domyślnie)        |
| --------------------- | --------------------------------------- | --------------------------------------------------------------------------------- | ---------------------------- |
| ciągłość, pęd $x,y,z$ | $r_c, r_{m_x}, r_{m_y}, r_{m_z}$        | $\Omega$ (2048 pkt/krok) i pudełko bliskie $\Omega_{\text{near}}$ (4096 pkt/krok) | $1{,}0\cdot\phi(\mathbf{x})$ |
| wlot                  | $u^*-\cos\alpha,\ v^*,\ w^*-\sin\alpha$ | ściana $x_{\min}$ (1024)                                                          | 2,0                          |
| wylot                 | $p^*$                                   | ściana $x_{\max}$ (1024)                                                          | 1,0                          |
| skrzydło              | $u^*, v^*, w^*$                         | powierzchnia STL (1024)                                                           | 5,0                          |
| ściany                | $\mathbf{u}^*\cdot\mathbf{n}$           | $z_{\min}, z_{\max}, y_{\max}$ (1024)                                             | 1,0                          |
| symetria              | $v^*, \partial_y u^*, \partial_y w^*$   | $y=0$ (1024)                                                                      | 1,0                          |

**Ważenie SDF** (`sdf_weighting: true`): dla residuów równań $\lambda = \phi(\mathbf{x})$, gdzie $\phi$ to odległość punktu od najbliższej ściany (SDF płynu). Residua tuż przy ścianie – gdzie gradienty są największe, a równania i warunek brzegowy „konkurują” – są tłumione, co jest standardowym zabiegiem stabilizującym w Modulus.

**Zagęszczenie bliskiego pola** (`sampling.near_field`): dodatkowe ograniczenie PDE próbkuje tylko pudełko wokół skrzydła (0,15 c przed, 0,5 c za, $\pm 0{,}15$ c w pionie), żeby warstwa przyścienna i ślad dostały odpowiednio dużo punktów kolokacji.

### 4.3. Próbkowanie

Punkty objętościowe losowane są jednostajnie w pudełku i odrzucane, gdy SDF wskazuje wnętrze skrzydła; punkty powierzchniowe losowane są na trójkątach STL proporcjonalnie do ich pola (`Tessellation`). Dla każdego ograniczenia pre‑próbkuje się `batch_per_epoch × batch_size` punktów, a każdy krok optymalizacji używa innego podzbioru (*mini‑batch*), co działa jak regularyzacja i mieści się w 6 GB VRAM.

---

## 5. Procedura treningu

- **Optymalizator:** Adam, $\eta_0 = 10^{-3}$, $\beta = (0{,}9,\ 0{,}999)$.
- **Harmonogram:** wykładniczy, $\eta(n) = \eta_0\cdot 0{,}95^{n/2000}$.
- **Obcinanie gradientu:** $\nabla_\theta \mathcal{L}_2 \le 1{,}0$.
- **Precyzja:** fp32. Mechanizm AMP (fp16/bf16) jest zaimplementowany w konfiguracji, ale domyślnie wyłączony: na tym stosie bibliotek drugie pochodne liczone w połowicznej precyzji były błędne (błąd względny $u_{xx}$ rzędu $10^{6}$ na ~2 % punktów) i trening dywergował.
- **Kontynuacja po liczbie Reynoldsa** (`custom.curriculum`, `SequentialSolver`): przy dużym $Re$ człon lepki jest o 5 rzędów mniejszy od konwekcyjnego, a problem jest źle uwarunkowany. Dlatego trening prowadzi się etapami ze sztucznie zwiększoną lepkością:

$$
\nu^*_k = m_k\,\nu^*,\qquad m = (50,\ 5,\ 1)\quad\Rightarrow\quad Re_{\text{eff}} = 5{,}1\cdot10^3 \to 5{,}1\cdot10^4 \to 2{,}55\cdot10^5
$$

Wagi sieci przechodzą między etapami, więc każdy kolejny etap startuje z gładkiego rozwiązania o niższym $Re$ (metoda kontynuacji / homotopii).

- **Monitorowanie zbieżności:** co 2000 kroków liczone są $C_{L,p}$, $C_{D,p}$, $C_{p,\min}$ na próbce powierzchni oraz średnie $|r|$ w bliskim polu (`train/monitors/*.csv`), a co 200 kroków – strata całkowita i jej składowe (TensorBoard → `loss_history.png`).

---

## 6. Wyznaczanie współczynników aerodynamicznych (`evaluate.py`)

### 6.1. Współczynnik ciśnienia

$$
C_p = \frac{p - p_\infty}{\tfrac12 \rho V_\infty^2},\qquad p_\infty = 0
$$

W zmiennych bezwymiarowych $C_p = 2p^*$. Liczony w wierzchołkach oryginalnej siatki STL (3790 punktów → `wing_surface.vtp/.csv`) oraz na przekrojach $y = \eta b/2$ (`cp_sections.csv`), gdzie krzywa przekroju powstaje z przecięcia siatki płaszczyzną, a przynależność do powierzchni górnej/dolnej wynika ze znaku $n_z$ trójkąta.

### 6.2. Naprężenie styczne na ścianie i współczynnik tarcia

Tensor naprężeń płynu newtonowskiego: $\boldsymbol{\sigma} = -p\mathbf{I} + \mu\left(\nabla\mathbf{u} + \nabla\mathbf{u}^{\mathsf T}\right)$. Wektor naprężenia na ścianie o normalnej zewnętrznej $\mathbf{n}$ (skierowanej z ciała do płynu):

$$
\mathbf{t} = \boldsymbol{\sigma}\,\mathbf{n} = -p\,\mathbf{n} + \underbrace{\mu\left(\nabla\mathbf{u} + \nabla\mathbf{u}^{\mathsf T}\right)\mathbf{n}}_{\mathbf{t}_\mu}
$$

Naprężenie ścinające to składowa styczna części lepkiej:

$$
\boldsymbol{\tau}_w = \mathbf{t}_\mu - (\mathbf{t}_\mu\cdot\mathbf{n})\,\mathbf{n},
\qquad
C_f = \frac{|\boldsymbol{\tau}_w|}{\tfrac12\rho V_\infty^2}
$$

Gradient $\nabla\mathbf{u}$ (9 składowych $\partial u_i/\partial x_j$) pochodzi bezpośrednio z autogradu sieci – PINN daje go „za darmo”, bez różniczkowania numerycznego po siatce (`FlowEvaluator.predict_si(gradients=True)`).

### 6.3. Siły i współczynniki globalne

Siła działająca na ciało jest całką naprężenia po powierzchni, liczoną w środkach ciężkości trójkątów STL:

$$
\mathbf{F} = \oint_S \mathbf{t}\,\mathrm{d}S
\;\approx\;
\underbrace{-\sum_i p_i\,\mathbf{n}_i\,A_i}_{\mathbf{F}_p}
\;+\;
\underbrace{\sum_i \boldsymbol{\tau}_{w,i}\,A_i}_{\mathbf{F}_\mu}
$$

Rozkład na siłę nośną i opór w układzie wiatrowym (obrót o $\alpha$ wokół osi $y$):

$$
L = -F_x\sin\alpha + F_z\cos\alpha,\qquad
D = \phantom{-}F_x\cos\alpha + F_z\sin\alpha,\qquad
Y = F_y
$$

$$
C_L = \frac{L}{\tfrac12\rho V_\infty^2 S_{\text{ref}}},\qquad
C_D = \frac{D}{\tfrac12\rho V_\infty^2 S_{\text{ref}}},\qquad
C_Y = \frac{Y}{\tfrac12\rho V_\infty^2 S_{\text{ref}}}
$$

W `forces.json` zapisywane są osobno udziały ciśnieniowe ($C_{L,p}, C_{D,p}$) i lepkie ($C_{L,\mu}, C_{D,\mu}$) oraz siły w niutonach. Całkowanie odbywa się po **całym** skrzydle (punkty $y<0$ przez odbicie lustrzane, p. 3.4), więc $S_{\text{ref}}$ jest pełną powierzchnią.

W monitorach treningowych (`train.py::_force_metrics`) ten sam wzór jest liczony w jednostkach bezwymiarowych na losowej próbce połówki skrzydła:

$$
C_{L,p} = \frac{\rho V_\infty^2\,c^2}{\tfrac12\rho V_\infty^2\,\tfrac12 S_{\text{ref}}}\left(-F^*_x\sin\alpha + F^*_z\cos\alpha\right),
\qquad F^*_j = -\sum_i p^*_i\,n_{j,i}\,A^*_i
$$

### 6.4. Kontrole poprawności zapisywane w `metadata.json`

- `max_wall_velocity_m_s` – maksymalne $|\mathbf{u}|$ na poszyciu (miara spełnienia no‑slip, idealnie 0),
- `inlet_velocity_rmse_m_s` – RMS odchyłki prędkości na wlocie od $\mathbf{u}_\infty$,
- `inlet_mean_Cp` – średnie $C_p$ na wlocie (powinno być bliskie 0; różne od zera oznacza, że poziom ciśnienia „dryfuje” między wlotem a wylotem),
- średnie $|r_c|, |r_{m_x}|, \dots$ w bliskim polu (bezwymiarowe; `residual_history.png`).

---

## 7. Podsumowanie przepływu danych

```
STL (mm, CAD)  ──geometry.py──►  siatka w układzie solvera [m]  ──/c──►  geometria bezwymiarowa
                                                                             │
          Tessellation (SDF, próbkowanie powierzchni)   Box tunelu   CSG  ◄──┘
                                                                             │
   punkty kolokacji (x*,y*,z*) ──► MLP 6×256 SiLU ──► (u*,v*,w*,p*) ──autograd──► ∇u*, ∇²u*
                                                                             │
                 residua NS + warunki brzegowe ──► L(θ) = Σ λ |r|² ΔD ──► Adam
                                                                             │
   checkpoint ──evaluate.py──► p, u (SI) ──► Cp, τ_w, Cf, F_p, F_μ ──► C_L, C_D, C_Y, wykresy
```

---

## 8. Założenia i ograniczenia modelu (do dyskusji w sprawozdaniu)

1. **Przepływ laminarny.** Równania nie zawierają modelu turbulencji; przy $Re_c \approx 2{,}5\cdot10^5$ rzeczywisty opływ ma pęcherz laminarny i przejście laminarno‑turbulentne, których sieć nie odwzoruje. Porównanie z Fluent powinno więc dotyczyć przede wszystkim rozkładu $C_p$ (zdominowanego przez efekty nielepkie), w mniejszym stopniu $C_D$.
2. **Ściany tunelu z poślizgiem** w odległości 3 c zaburzają napływ pochylony o $\alpha$ (na ścianach górnej/dolnej $w$ musi spaść do zera). Wariant `wall_bc: freestream` narzuca tam pełny wektor $\mathbf{u}_\infty$.
3. **Skalowanie sieci.** Jedna sieć 6×256 opisuje całą domenę; cienka warstwa przyścienna ($\delta/c \sim Re^{-1/2} \approx 2\cdot10^{-3}$) jest poniżej jej naturalnej rozdzielczości. Typowym objawem jest „martwa” strefa zerowej prędkości wokół skrzydła i zaniżone $|C_p|$ – sieć spełnia no‑slip, rozszerzając obszar $\mathbf{u}\approx 0$ zamiast tworzyć ostry gradient. Środki zaradcze: kontynuacja po $Re$ (p. 5), zmniejszenie wagi `wing`, gęstsze bliskie pole, dłuższy trening.
4. **$S_{\text{ref}}$ i $c$** są wyznaczane automatycznie z siatki, więc dla BWB cięciwa referencyjna będzie równa rozciągłości bryły w $x$ (cięciwa nasadowa); dla porównań należy ją ewentualnie zadać jawnie przez `nondim.length_ref`.

---

## 9. Parametry użyte w obliczeniach (wartości z `conf/config.yaml`)

| parametr | symbol | wartość |
|---|---|---|
| gęstość | $\rho$ | 1,225 kg/m³ |
| lepkość kinematyczna | $\nu$ | 1,48·10⁻⁵ m²/s |
| prędkość napływu | $V_\infty$ | 15,0 m/s |
| kąt natarcia | $\alpha$ | wg `custom.fluid.alpha_deg` (2°–4°) |
| cięciwa / rozpiętość | $c$, $b$ | 0,2515 m / 1,2 m |
| powierzchnia referencyjna | $S_{\text{ref}}$ | 0,3019 m² |
| liczba Reynoldsa | $Re_c$ | 2,55·10⁵ |
| ciśnienie dynamiczne | $q_\infty = \tfrac12\rho V_\infty^2$ | 137,8 Pa |
| sieć | — | MLP 6×256, SiLU, weight‑norm |
| punkty kolokacji / krok | — | 2048 + 4096 objętość, 5×1024 brzegi |
| optymalizator | — | Adam, lr 10⁻³, decay 0,95 / 2000 kroków |
| etapy kontynuacji | $m_k$ | 50, 5, 1 (po `training.max_steps` każdy) |

Dokładne wartości dla konkretnego biegu znajdują się zawsze w `outputs/<stl>_run_<nr>/config_snapshot.yaml` oraz `evaluate/<eval>/data/metadata.json`.
