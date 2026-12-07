# Triangula · media measurement for a global brand

**Live dashboard:** https://diegosantm.github.io/triangula-media-measurement/

> 🇧🇷 Português abaixo · 🇺🇸 English further down. The dashboard itself has a PT / EN switch.

---

## 🇧🇷 O que é

Painel de mensuração de mídia para uma marca global fictícia, a **Vantra Audio** (fones e caixas de som), vendendo no Brasil com **TikTok Shop no centro do mix**, junto com Meta, YouTube, Google Search & PMax e Spotify Ads.

A pergunta de negócio: **quanto da receita a mídia realmente gerou, e quanto as plataformas estão levando de crédito?** Para responder, o painel coloca lado a lado três réguas:

| Régua | O que diz | Problema |
|---|---|---|
| **Atribuição da plataforma** | ROAS que cada plataforma reporta | Cada uma dá crédito a si mesma (GMV Max conta venda orgânica da loja; Search captura demanda de marca que já existia) |
| **Teste de incrementalidade** | iROAS medido com holdout ou geo test | Caro, pontual, não cobre todos os canais |
| **MMM (marketing mix modeling)** | Contribuição incremental de cada canal, com curva de saturação | Correlacional; sem calibração, erra feio |

E fecha o ciclo com **previsto x realizado** do plano de mídia de 2026 e **brand lift** das campanhas de alcance.

### Por que dados sintéticos com "verdade plantada"

Os dados foram gerados com um efeito verdadeiro conhecido para cada canal (adstock + saturação). Isso permite algo impossível com dado real: **corrigir cada método contra o gabarito**.

| Canal | ROI real | Plataforma | MMM sem calibração | MMM calibrado |
|---|---|---|---|---|
| TikTok Shop · GMV Max | 2,60 | 3,63 | 2,32 | **2,68** |
| TikTok Shop · Creators & LIVE | 2,20 | 2,99 | 3,23 | 3,62 ⚠ (sem teste) |
| TikTok · Marca | 1,70 | 0,42 | 1,44 | **1,39** |
| Meta | 2,00 | 3,42 | 3,34 | **1,88** |
| YouTube | 1,50 | 0,68 | 1,65 | **1,48** |
| Google Search & PMax | 1,10 | 4,41 | **8,57** | **1,20** |
| Spotify Ads | 1,40 | 0,21 | 0,00 | **1,22** |

Leituras principais:

- **Search**: sem calibração, o MMM confunde a demanda que o Search captura com efeito da mídia (8,6x). O teste geográfico derruba para 1,2x (real: 1,1x).
- **Creators**: sem teste, o MMM calibrado continua errado (3,6x vs 2,2x real), com intervalo apertado. **A calibração só corrige o que foi testado.** Por isso o painel recomenda testar antes de mexer.
- **Spotify e YouTube**: a plataforma subestima (0,2x e 0,7x) porque o efeito não vem por clique. Brand lift confirma: Spotify tem o menor custo por pessoa impactada em conhecimento de marca.
- **Realocação** (mesma verba, só canais testados se movem): +R$ 408 mil em 13 semanas (90%: +R$ 15 mil a +R$ 723 mil). Contra a verdade plantada, o ganho real seria +R$ 325 mil: direção certa, modelo um pouco otimista.
- **Previsto x realizado 2026**: receita 4,7% acima do plano. +R$ 1,8 mi veio de investir diferente do plano; +R$ 5,6 mi de mercado (a loja no TikTok Shop cresceu acima da premissa).

### Abas

1. **Visão geral**: receita semanal decomposta (base + canais), ROAS de plataforma x ROI incremental, KPIs.
2. **Previsto x realizado**: ponte do previsto ao realizado (efeito de verba x mercado e performance), pacing por canal, backtest fora da amostra (MAPE 3,5%).
3. **MMM**: fatia de verba x fatia de efeito, ROI com intervalo de 90% (sem e com calibração), curvas de resposta, adstock.
4. **Incrementalidade**: 5 testes (holdout de usuários e geo com mercados pareados), fator de incrementalidade, como os testes mudaram o modelo.
5. **Brand lift**: 14 estudos controle x expostos, teste z, custo por pessoa impactada.
6. **Decisão**: quadro de triangulação com veredito por regra declarada e realocação proposta.
7. **Método e validação**: regras, gabarito, 11 casos-teste e 62 conferências Python × JavaScript.

Tudo filtrável por período e canal, com drill-down até a linha (semana × canal), busca e exportação CSV.

### Como foi feito

```
pipeline/generate.py   base sintética: 104 semanas, 7 canais, eventos, plano de mídia, testes, brand lift
pipeline/model.py      MMM (adstock geométrico + Hill), sem e com calibração, bootstrap em blocos,
                       curvas de resposta, realocação, backtest e previsões do plano
pipeline/build.py      monta o payload, calcula o lado Python do crosscheck e injeta no HTML
src/template.html      dashboard (JS puro + Chart.js), bilíngue
docs/index.html        arquivo final, único, abre offline (GitHub Pages serve daqui)
tests/                 testes de interface com Playwright (cliques, drill-down, screenshots)
```

```bash
pip install numpy scipy
npm install                      # Chart.js, embutido no HTML final
python pipeline/generate.py && python pipeline/model.py && python pipeline/build.py
```

O pipeline é determinístico (sementes fixas): o carimbo do build sai igual a cada execução e o navegador confere o hash ao abrir.

### Limites

- Dados 100% fictícios; a Vantra Audio não existe.
- ROI aqui é receita, não margem.
- O MMM é propositalmente simples e transparente (mínimos quadrados não lineares com priors fracos). Em produção, o caminho seria Meridian (Google) ou Robyn (Meta) com dados por região e testes recorrentes.

---

## 🇺🇸 What it is

A media measurement dashboard for a fictitious global brand, **Vantra Audio** (headphones and speakers), selling in Brazil with **TikTok Shop at the center of the mix**, alongside Meta, YouTube, Google Search & PMax and Spotify Ads.

The business question: **how much revenue did media really drive, and how much credit are platforms taking?** The dashboard puts three rulers side by side (platform attribution, incrementality tests, MMM) and closes the loop with **plan vs actual** for the 2026 media plan and **brand lift** for reach campaigns.

Because the data is synthetic with a **planted ground truth**, every method can be graded against the real answer. Key findings:

- Uncalibrated MMM gives Search an 8.6x ROI (it mistakes captured demand for media effect). A geo test brings it to 1.2x (truth: 1.1x).
- Calibration only fixes what was tested: Creators, untested, stays at 3.6x vs 2.2x true, with a tight interval.
- Platforms under-report Spotify and YouTube (no clicks); brand lift shows Spotify with the lowest cost per lifted person on awareness.
- Same-budget reallocation across tested channels: +R$408K over 13 weeks (90%: +R$15K to +R$723K); true gain +R$325K.
- 2026 revenue came in 4.7% above plan: +R$1.8M from off-plan spend, +R$5.6M from market (TikTok Shop store outgrew the plan assumption).

Stack: Python (NumPy, SciPy) for data and modeling, vanilla JS + Chart.js for a single-file, offline, bilingual dashboard with row-level drill-down, CSV export, 11 rule test cases and a 62-item Python × JavaScript crosscheck. Run instructions above.

---

Portfolio project by Diego · [github.com/diegosantm](https://github.com/diegosantm) · MIT License
