# Beyond Inflated F1-Scores — framework experimental (v3.0.1)

Separa experimentalmente três causas de F1 inflado em IDS para tráfego
criptografado — **vazamento de protocolo**, **shortcut learning** e
**otimismo de avaliação** — sem propor detector novo. Alvo: *Computers &
Security* (Elsevier).

> Código, comentários e saídas em inglês; este guia em português.

## 0. O que mudou na v3.0.1 (sobre a v3.0)

O experimento (`https_ids_leakage_experiment.py`) **não mudou**: resultados
da v3.0 continuam válidos. Mudaram o adaptador, a grade e as tabelas.

| Item | v3.0 | v3.0.1 |
|---|---|---|
| Presets `doh` e `hikari` | só documentação | conferidos no inventário de colunas dos arquivos reais (`inspect`) |
| HIKARI, redução | `--cap-per-family 50000` (mudaria π₀) | `--sample-fraction 0.25` (mesma fração de cada categoria; **preserva π₀**) |
| Hold-out de cenário | `pqc_shift`, `tqhc2_loto_A…D` | + `doh_loro_{adguard,cloudflare,google,quad9}` e `hikari_loco_{bruteforce,probing,miner}` |
| Estratos de uma só classe | recusados | `--holdout-complement` acrescenta os últimos blocos da outra classe |
| Cópia idêntica de um arquivo | lida duas vezes | lida uma vez (tamanho + SHA-256) |
| Tabela sem timestamp | sessão = par de hosts | opção `--group-rows N` (par de hosts × N fluxos consecutivos) |
| Diagnósticos | — | DoH: linhas por resolvedor × classe × arquivo, clientes e período por classe; HIKARI: pares de hosts por categoria |
| `run_all.py` | uma falha aborta tudo | continua, lista as falhas no fim (status 1) |
| Mistura de dados | não detectada | resultados existentes são comparados, por SHA-256, com `prepared/`; divergência interrompe **só** aquele benchmark |
| `make_paper_tables.py` | — | recusa benchmark cujas famílias não viram os mesmos arquivos (`--allow-mixed-data` força) |

Para os argumentos da grade da v3.0 (`pqc`, `tqhc2`, `bccc_*`, `doh`,
`pqc_shift`, `tqhc2_loto_*`), os arquivos preparados pela v3.0.1 são
**idênticos byte a byte** aos da v3.0. Regressão feita nos arquivos reais
de PQC e TQH-C2, nas amostras reais de 2% do BCCC e em mocks de DoH e
HIKARI no layout real; no seu servidor, o `run_all.py` repete a
verificação por SHA-256 em cada benchmark já calculado. Só o padrão do
`hikari` mudou.

**Aplicar sobre a v3.0 em uso:** descompacte `patch_v3.0.1.zip` *dentro*
da pasta `beyond_inflated_f1_v3.0` (`unzip -o`). Ele sobrescreve 5 scripts
(`prepare_datasets.py`, `run_all.py`, `make_paper_tables.py`,
`make_mock_datasets.py`, `verify_adapters.py`) e este README; não toca em
`https_ids_leakage_experiment.py`, `paper/`, `results/` nem `prepared/`.
O texto novo do artigo (Seção 4.6, Tabela 5) está no zip completo e no
`paper_overleaf.zip`.

## 1. O que mudou na v3.0

| Item | v2.3 | v3.0 |
|---|---|---|
| Classificadores | MLP | `--model {logreg, rf, xgb, mlp, cnn}` (nenhum é ajustado) |
| Pipelines | 7 | 8: novo **ID-ONLY** (só identificadores, protocolo do controle) |
| Diagnósticos | TPR, TNR, AUROC | + ECE, Brier e **regra corrigida pelo prior** (sem usar validação/teste) |
| Datasets | BCCC, TQH-C2, PQC | + presets `doh` e `hikari` (**ainda não conferidos nos arquivos reais**) |
| Hold-out de cenário | `--holdout-strata NOME` | aceita curingas (`'net_*'`); `run_all.py --shift-tests` |
| Adaptadores BCCC/TQH-C2 | layout presumido | reescritos a partir dos arquivos reais |
| Resultados | `results/<nome>/` | `results/<nome>/<modelo>/` |
| Holm | por experimento | no artigo: por benchmark, **entre as 5 famílias** |
| Artigo | IEEEtran | `elsarticle`, autor–ano, highlights, declarações |

Os resultados do MLP para os 7 pipelines antigos são **idênticos bit a bit**
aos da v2.3 (teste de regressão).

## 2. Instalação

```bash
unzip beyond_inflated_f1_v3.0.1.zip && cd beyond_inflated_f1_v3.0.1
pip install -r requirements.txt        # inclui xgboost
python verify_experiment.py            # 12 grupos; ~1 min em CPU
python verify_adapters.py              # 7 grupos, em dados MOCK
```

Todos os comandos abaixo são executados **dentro** dessa pasta.

## 3. Passo a passo

### 3.1 Conferir DoHBrw e HIKARI nas tabelas completas (≈ 1 min cada)

O `inspect` confirmou colunas e rótulos. O que depende das tabelas
completas é impresso pelo `prepare`. Os quatro comandos escrevem em
`/tmp/check`, não em `prepared/`:

```bash
D=~/Doutorado/datasets
DOH=$D/CIRA-CIC-DoHBrw-2020/CSVs/Total_CSVs
HIK=$D/HIKARI-2021/ALLFLOWMETER_HIKARI2021.csv
python prepare_datasets.py doh --name doh_a --out-dir /tmp/check --input $DOH \
  --cap-per-family 50000 2>&1 | tee check_doh.txt
python prepare_datasets.py doh --name doh_b --out-dir /tmp/check --input $DOH \
  --cap-per-family 50000 --stratify-cols resolver 2>&1 | tee check_doh_resolver.txt
python prepare_datasets.py hikari --name hik_a --out-dir /tmp/check --input $HIK \
  --sample-fraction 0.25 2>&1 | tee check_hikari.txt
python prepare_datasets.py hikari --name hik_b --out-dir /tmp/check --input $HIK \
  --sample-fraction 0.25 --group-rows 100 2>&1 | tee check_hikari_rows100.txt
```

O que ler:

- **DoH** — `NOTE: Capture period` e `NOTE: Client addresses`: dizem se a
  data e o endereço do cliente reproduzem o rótulo. Tabela `Strata` do
  segundo comando: cada resolvedor precisa ter as duas classes para o
  `doh_loro_*`; um endereço público fora da lista conhecida aparece como
  estrato próprio (pode ser retido com `--holdout-strata '104.16.*'`).
- **HIKARI** — `NOTE: Host pairs by traffic family` e o `WARNING` de
  concentração de sessões. **Regra fixada antes de qualquer resultado:**
  se, com a sessão padrão (par de hosts), aparecer um `WARNING` sobre
  sessões (`only N benchmark sessions contain one of the classes` ou
  `... are concentrated in few sessions`), use
  `--prepare-args hikari="--sample-fraction 0.25 --group-rows 100"`; se
  não aparecer, mantenha o padrão. Qualquer `WARNING: behaviour columns
  that almost reproduce the label` também precisa ser lido antes de rodar.

### 3.2 Três famílias sem GPU

```bash
D=~/Doutorado/datasets
python run_all.py --shift-tests --skip-existing --models logreg xgb rf \
  --runs 30 --design full --threads 24 \
  --input pqc="$D/CIC-PQC_OAV" \
          tqhc2="$D/TQH-C2 v1.2.0" \
          bccc_udp="$D/BCCC-UDP-QUIC-IDS-2025/CSVs/udp_multiclass.csv" \
          bccc_quic="$D/BCCC-UDP-QUIC-IDS-2025/CSVs/quic_multiclass.csv" \
          doh="$D/CIRA-CIC-DoHBrw-2020/CSVs/Total_CSVs" \
          hikari="$D/HIKARI-2021/ALLFLOWMETER_HIKARI2021.csv"
```

`tqhc2=` deve apontar para a pasta que contém os Parquet de *features*
(as duas subpastas, v110 e D). `--shift-tests` acrescenta `pqc_shift`,
`tqhc2_loto_A…D`, `doh_loro_*` e `hikari_loco_*`; cada um herda as opções
do benchmark de origem (redução, sessão). Para mudar uma opção:
`--prepare-args hikari="--sample-fraction 0.25 --group-rows 100"` (os
`hikari_loco_*` herdam). Inclua `hikari=` só depois do passo 3.1. Os
avisos (`WARNING`) do adaptador são repetidos no fim da grade.

**Resultados nunca são misturados.** Antes de rodar um benchmark, o
`run_all.py` compara o SHA-256 dos arquivos em `prepared/` com o que cada
`summary.json` existente registrou. Se diferirem (outras opções de
preparo, outra versão do adaptador), nada é executado nem apagado para
aquele benchmark, e a mensagem diz o que fazer: mover `results/<nome>`
para outra pasta e repetir o comando.

### 3.3 Redes neurais (GPU)

```bash
python run_all.py --shift-tests --skip-existing --device cuda --models mlp cnn \
  --input ...   # os mesmos --input
```

`--skip-existing` permite interromper e retomar: cada par
(benchmark, modelo) já concluído é pulado.

### 3.4 Tabelas, figuras e PDF

```bash
python make_paper_tables.py --results results --out paper/tables
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
pdflatex supplement
```

ou `python run_all.py ... --compile`. No Overleaf: envie a pasta `paper/`
inteira (`paper_overleaf.zip`).

### 3.5 Um experimento isolado

```bash
python prepare_datasets.py pqc --input "$D/CIC-PQC_OAV" --out-dir prepared
python https_ids_leakage_experiment.py --csv prepared/pqc_benchmark.csv \
  --external-csv prepared/pqc_external.csv --schema prepared/pqc_schema.json \
  --design full --runs 30 --model xgb --output-dir results/pqc/xgb
```

## 4. Desenho

Oito pipelines, cinco chaves; mesmo classificador, orçamento e sementes.

| Pipeline | Comportamento | Identificadores | Estatísticas | SMOTE | Split |
|---|---|---|---|---|---|
| B (controle) | sim | – | treino | treino | sessão |
| B+PREP | sim | – | **todas** | treino | sessão |
| B+SMOTE | sim | – | treino | **todas** | sessão |
| B+ROWSPLIT | sim | – | treino | treino | **linha** |
| A | sim | – | **todas** | **todas** | **linha** |
| B+ID | sim | **sim** | treino | treino | sessão |
| A+ID | sim | **sim** | **todas** | **todas** | **linha** |
| ID-ONLY | **mascarado** | **sim** | treino | treino | sessão |

Escopos: `rep` (o que o pipeline publicaria), `int`, `real` e `ext`, os três
últimos padronizados em π₀. Otimismo: `rep − ext = prior + synth + resíduo`.
Diagnósticos: TPR, TNR, AUROC, ECE, Brier e os mesmos após
`logit + logit(π₀) − logit(π_treino)` (sufixo `pc`).

Uso da validação: `mlp`, `cnn` e `xgb` param cedo pela perda de validação;
`logreg` e `rf` **não usam** a validação.

## 5. Datasets: papéis atribuídos e o que foi verificado

| Preset | Verificado em | Unidade de captura | Sessão | Candidatos a atalho | Hold-out de cenário |
|---|---|---|---|---|---|
| `pqc` | arquivos reais | bloco de `run_idx` por cenário | grupo de vetores idênticos | 24 flags de contexto | `pqc_shift`: `net_*`, `threat_data_exfil`, `raf_*`, `normal_mlkem1024_*` |
| `tqhc2` | arquivos reais (v1.2.3) | célula (`capture_id`) | célula | `ts`, IPs, portas, JA4/JA4S/JA4H, `history` | `tqhc2_loto_X`: um testbed inteiro fora |
| `bccc` | **amostra de 2%** | bloco temporal por família | par de hosts × 30 s | tempo, IPs, portas, `FirstInitialTs`, `FirstShortTs`, `ServerPortIs443` | não existe: o ataque é um único evento |
| `doh` | **inventário de colunas** (`inspect`) | bloco temporal por classe (nenhum dia tem as duas) | par de hosts × 5 min | IPs, portas, `TimeStamp` | `doh_loro_X`: um resolvedor inteiro fora |
| `hikari` | **inventário de colunas** (`inspect`) | bloco na ordem do arquivo, por categoria | par de hosts (ou `--group-rows N`) | IPs, portas | `hikari_loco_X`: um tipo de ataque inteiro fora + últimos blocos benignos |

O adaptador imprime, além dos papéis: concentração de sessões por classe,
concentração do ataque em pares de hosts e no tempo, e quantas linhas
externas têm um gêmeo exato no benchmark. **Leia as linhas `NOTE:`.**

Redução de tamanho: `--cap-per-family N` corta só as famílias grandes e
**muda a razão de classes** (BCCC e DoH, em que o ataque é a maioria);
`--sample-fraction F` mantém a mesma fração de cada família e **preserva
a razão** (HIKARI, em que o ataque é a minoria).

## 6. Custo computacional (ordem de grandeza)

Base: medições das prévias (2 núcleos de CPU, N = 30, 8 pipelines) e o seu
log do PQC (MLP, 7 pipelines, N = 30: 38 min na A2). Redes e floresta são
extrapolações.

| Família | PQC (32 mil linhas) | TQH-C2 / BCCC (≈ 100–140 mil linhas) |
|---|---|---|
| logreg | 1 min (medido) | 8–10 min (medido) |
| xgb | 7 min (medido) | de 5 min (tarefa saturada) a 3–4 h em 2 núcleos |
| rf (300 árvores) | 10–20 min | 1–2 h (depende dos núcleos) |
| mlp | ≈ 45 min (GPU) | 2–4 h (GPU) |
| cnn | 1,5–3 h (GPU) | 6–10 h (GPU) |

O XGBoost para cedo pela perda de validação; com validação contaminada
(pipelines A, B+SMOTE, B+ROWSPLIT) ele costuma ir até o limite de 1000
rodadas, e em `tqhc2_loto_D` cada ajuste levou cerca de 1 min em 2 núcleos
(240 ajustes por experimento). Use `--threads` com os núcleos do servidor.

São até 19 configurações (sintético, pqc, pqc_shift, tqhc2, 4 × loto,
bccc_udp, bccc_quic, doh, 4 × loro, hikari, 3 × loco) × 5 famílias. Rode
primeiro `logreg xgb rf`: mostra onde as redes valem o custo. Para
reduzir: `--only` com os nomes desejados, `--experiment-args "--max-rows
60000"` (subamostra sessões inteiras) ou menos variantes de cenário.

## 7. Saídas

`results/<nome>/<modelo>/`: `runs.csv` (uma linha por execução e pipeline),
`summary.json` (configuração, sementes, hashes, versões, análise),
`report.txt`. `paper/tables/`: tabelas por execução, tabelas cruzadas
(`cross_*.tex`, `datasets.tex`, `audit_all.tex`), macros (`numbers_*.tex`),
figuras e `supplement_runs.tex`.

O Holm do `report.txt` é por experimento; o das tabelas do artigo é por
benchmark, entre as famílias (`--holm-scope run` reproduz o primeiro).

### Prévias incluídas

`results_preview/` traz as execuções com que o rascunho foi montado
(N = 30; CPU, exceto o MLP sintético, que é a sua execução em GPU da v2.2):
controle sintético (logreg, xgb, mlp), `pqc` e `pqc_shift` (logreg, xgb),
`tqhc2` (logreg) e `tqhc2_loto_D` (logreg). `paper/tables/` foi gerado a
partir delas. São prévias: as suas execuções vão para `results/`, e
`make_paper_tables.py --results results` substitui as tabelas. Não misture
as duas pastas no artigo final.

## 8. Artigo

`paper/main.tex` (elsarticle). `\pending{…}` (vermelho): resultado que ainda
não existe; `\todo{…}` (azul): texto a confirmar. Todos os números vêm de
`paper/tables/`; não digite resultados à mão.

Antes de submeter, leia no guia da revista: o escopo (há uma moratória para
submissões com IA/ML como componente significativo), o limite dos
*highlights* e a exigência de declarar o uso de IA generativa.

## 9. Limites conhecidos

- Nenhum dataset oferece um ambiente de captura independente: o conjunto
  externo é sempre parte da mesma liberação. Hold-out de cenário é
  deslocamento *dentro* dela.
- BCCC: 99,7% dos ataques da amostra são uma única inundação entre um par
  de hosts em dez minutos. O benchmark não mede detecção de ataque novo.
- A correção analítica do prior vale para posteriors calibrados; para a
  floresta ela pode piorar a calibração (o ECE `pc` mostra).
- O XGBoost roda em CPU para qualquer `--device` (determinismo).
- DoHBrw (camada 2): as duas classes vêm de arquivos, datas e clientes
  distintos. Um modelo com acesso a `TimeStamp` ou aos endereços separa as
  classes em qualquer partição, inclusive no conjunto externo; nenhum
  hold-out dentro da liberação expõe esse atalho. O `ID-ONLY` mede quanto
  do escore o desenho da captura explica sozinho.
- HIKARI: sem timestamp e sem identificador de sessão; unidade de captura
  e sessão são aproximações pela ordem das linhas e pelo par de hosts.
- `doh` e `hikari` foram conferidos no inventário de colunas, não nas
  tabelas completas: as contagens saem do passo 3.1.
