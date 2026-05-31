# GDSun Synergy — Documentação do Projeto

Documento de referência: o que o app faz, como o código funciona por dentro, e
**apêndices práticos** sobre como usar o app e como hospedá-lo no Streamlit
(qualquer pessoa, mesmo sem ser técnica, consegue seguir).

> Sumário rápido
> 1. [Para que serve](#1-para-que-serve)
> 2. [Formato dos dados de entrada](#2-formato-dos-dados-de-entrada)
> 3. [Mapa dos arquivos do projeto](#3-mapa-dos-arquivos-do-projeto)
> 4. [Como funciona a clusterização](#4-como-funciona-a-clusterização)
> 5. [Como funcionam os mapas de sinergia](#5-como-funcionam-os-mapas-de-sinergia)
> 6. [Arquivos de saída (outputs)](#6-arquivos-de-saída-outputs)
> 7. [Parâmetros explicados](#7-parâmetros-explicados)
> - [Apêndice A — Como usar o app (passo a passo)](#apêndice-a--como-usar-o-app-passo-a-passo)
> - [Apêndice B — Como hospedar no Streamlit Community Cloud](#apêndice-b--como-hospedar-no-streamlit-community-cloud)
> - [Apêndice C — Problemas comuns](#apêndice-c--problemas-comuns)

---

## 1. Para que serve

O **GDSun Synergy** ajuda a enxergar **oportunidades de sinergia geográfica** entre o
portfólio de usinas de geração distribuída (GD) da empresa e possíveis aquisições.

A ideia central: usinas que ficam **perto umas das outras** podem compartilhar estrutura,
operação e manutenção (e, no caso de uma aquisição, há sinergia quando uma usina alvo está
coladinha numa usina que já é nossa). O app:

1. Agrupa as usinas em **clusters** por proximidade geográfica, respeitando limites de
   potência e de quantidade por cluster.
2. Destaca os **clusters mistos** — aqueles que juntam mais de um grupo (ex.: *GDSun* +
   *Outros/alvo*), que são as oportunidades de sinergia mais interessantes.
3. Gera **mapas interativos** (HTML) e **imagens** (PNG) mostrando os clusters e os
   "blocos de sinergia" por região.
4. Exporta tudo em planilhas e num **ZIP** para análise/compartilhamento.

---

## 2. Formato dos dados de entrada

Você sobe **um arquivo `.csv` ou `.xlsx`** com uma linha por usina. As colunas são
reconhecidas de forma flexível (o app entende sinônimos e maiúsculas/minúsculas):

| Campo | Nomes aceitos (exemplos) | Obrigatório? |
|---|---|---|
| Identificação da usina | `usina_id`, `ufv`, `id`, `nome`, `name` | Não* |
| Latitude | `lat`, `latitude`, `y` | **Sim** |
| Longitude | `lon`, `longitude`, `lng`, `long`, `x` | **Sim** |
| Potência | `pot_kwp`, `kwp` (em kWp) **ou** `mwp`, `mw` (em MWp) | **Sim** |
| Grupo | `grupo`, `group`, `owner`, `empresa` | Não (vira "NA") |

\* Se não houver coluna de identificação, o app gera IDs automáticos (`UFV_1`, `UFV_2`...).

**Detalhes importantes que o app trata sozinho:**

- **Unidade da potência:** se a coluna for em **MWp**, o app converte para **kWp (×1000)**
  automaticamente e avisa na tela. Coluna em kWp fica como está. *(1 MWp = 1.000 kWp.)*
- **Decimal com vírgula** (`-7,876`) é aceito e convertido.
- **CSV com separador `,`, `;` ou tab** é detectado automaticamente.
- **Linhas de título/linhas em branco acima do cabeçalho** (comum em Excel) não quebram
  mais a leitura — o app procura sozinho a linha do cabeçalho.
- Linhas sem lat/lon/potência válidas são descartadas (e o app informa quantas).

Se a detecção automática errar, há um painel de **mapeamento manual de colunas** na
pré-visualização (ver Apêndice A).

---

## 3. Mapa dos arquivos do projeto

```
gdsun_synergy_app/
├── app.py                    # Interface Streamlit (o que o usuário vê e clica)
├── requirements.txt          # Bibliotecas necessárias
├── assets/
│   └── br_states.geojson     # Contorno dos estados do Brasil (usado nos mapas)
├── src/
│   ├── core/
│   │   ├── clustering.py      # Lógica de clusterização (o "cérebro")
│   │   └── map_factory.py     # Geração dos mapas (HTML/PNG) e blocos de sinergia
│   ├── io/                    # (arquivos vazios, não usados atualmente)
│   └── utils/                 # (arquivos vazios, não usados atualmente)
├── outputs/                   # Onde cada execução salva seus resultados
└── scripts_originals/         # Scripts originais que deram origem ao app (referência)
```

Em uma frase: **`app.py`** é a casca (UI e orquestração), **`clustering.py`** decide os
grupos, e **`map_factory.py`** desenha os mapas.

---

## 4. Como funciona a clusterização

Tudo vive em `src/core/clustering.py`. O fluxo, na ordem:

**Passo 1 — Normalização (`normalize_columns`).** Padroniza nomes de colunas, mapeia
sinônimos, converte MWp→kWp se preciso, trata vírgula decimal e descarta linhas inválidas.

**Passo 2 — Validação (`validate_portfolio`).** Confere que existem `lat`, `lon`,
`pot_kwp` válidos e que não há potência negativa.

**Passo 3 — Grafo por raio (`build_radius_graph`).** Cada usina vira um nó. Duas usinas são
**ligadas por uma aresta** se a distância entre elas for **≤ `radius_km`**. As distâncias
usam a fórmula de **Haversine** (distância sobre a esfera terrestre), calculadas de forma
eficiente com uma `BallTree`. O peso de cada aresta é a distância em km.

**Passo 4 — Componentes conexos.** Cada "ilha" de usinas conectadas é um candidato a
cluster. Se um candidato já respeita os limites (`cap_kwp` de potência e `max_nodes` de
quantidade), vira cluster direto.

**Passo 5 — Corte por capacidade (`cut_mst_by_capacity`).** Se um candidato passa do limite
de potência ou de número de usinas, o app monta a **árvore geradora mínima** (MST) daquele
grupo e vai **cortando as arestas mais longas** até cada pedaço caber nos limites. Em
resumo: mantém junto quem está perto, separa quem está longe, sempre respeitando o teto.

**Passo 6 — Usinas "excedentes".** Uma usina cuja potência **sozinha** já passa de
`cap_kwp` é marcada como excedente e fica em um cluster só dela.

**Passo 7 — Merge guloso (`merge_clusters_greedily`).** Por fim, o app tenta **juntar
clusters vizinhos** (ligados por uma aresta) sempre que a junção ainda respeitar os limites,
priorizando as uniões mais "baratas" (usinas mais próximas). Isso evita clusters
desnecessariamente fragmentados.

**Passo 8 — Resumo e cores.**
- `summary_df`: por cluster, calcula nº de usinas, potência total, centróide (lat/lon médios)
  e o **% de mix GDSun**.
- Cores (`assign_colors_to_clusters`): cluster **misto** (mais de um grupo) recebe cor
  **vibrante**; cluster **puro** (um grupo só) recebe cor **pastel**. Assim, no mapa, as
  oportunidades de sinergia "saltam aos olhos".

**Passo 9 — Relatório de distâncias (`compute_pairwise_distances`).** Para cada cluster com
2+ usinas, calcula a distância (km) entre **todos os pares** de usinas. É o
`clusters_report.csv`.

---

## 5. Como funcionam os mapas de sinergia

Vive em `src/core/map_factory.py`. Conceitos:

- **Cluster misto:** cluster que contém mais de um grupo (ex.: GDSun + alvo). É o coração da
  análise de sinergia.
- **Bloco de sinergia:** o app olha em **quais estados (UFs)** os clusters mistos caem. Se
  um cluster misto cruza dois estados, esses estados ficam "ligados". Juntando todas essas
  ligações, formam-se **blocos = conjuntos de estados conectados por sinergia**. Cada bloco
  ganha seu próprio mapa.

O que é gerado:

- **`overview`** — mapa do Brasil inteiro com todos os clusters.
- **`blocks/`** — um mapa por bloco de sinergia, com zoom na região.
- Cada mapa sai em **HTML** (interativo, abre no navegador) e/ou **PNG** (imagem estática),
  conforme as opções marcadas. O contorno dos estados vem do `assets/br_states.geojson`.

---

## 6. Arquivos de saída (outputs)

Cada execução cria uma pasta `outputs/run_AAAAMMDD_HHMMSS/` com:

| Arquivo | O que contém |
|---|---|
| `assignment.csv` | Uma linha por usina, com o `cluster_id` atribuído (e estado, potência etc.). |
| `summary.csv` | Resumo por cluster: nº de usinas, potência total, centróide, % mix GDSun. |
| `colors.csv` | Cor (hex) de cada `cluster_id`. |
| `clusters_report.csv` | **Distâncias (km) entre as UFVs dentro de cada cluster** (pares). |
| `overview.html` / `overview.png` | Mapa geral. |
| `blocks/*.html` / `blocks/*.png` | Mapas por bloco de sinergia. |

O botão **"Exportar ZIP"** na tela empacota todos esses arquivos de uma vez.

---

## 7. Parâmetros explicados

Ajustáveis na barra lateral do app:

| Parâmetro | O que faz | Padrão |
|---|---|---|
| `radius_km` | Distância máxima (km) para duas usinas serem consideradas vizinhas. Maior = clusters maiores/mais espalhados. | 100 |
| `cap_kwp` | Teto de potência total (kWp) por cluster. | 12.000 |
| `max_nodes` | Máximo de usinas por cluster. | 3 |
| `aggregate_colocated` | Se ligado, junta antes usinas praticamente no mesmo ponto. | desligado |
| `colocated_tol_km` | Distância (km) para considerar duas usinas "no mesmo ponto". | 0,1 |
| `make_png` / `make_html` | Quais formatos de mapa gerar. | ambos |
| `dpi` | Resolução das imagens PNG. | 200 |
| `zoom_padding` | Folga ao dar zoom nos mapas. | 0,10 |

> Dica de uso: comece com os padrões. Se os clusters estiverem grandes demais, reduza
> `radius_km` ou `max_nodes`. Lembre que `cap_kwp` está em **kWp** — se seus dados são em
> MWp, o app já converte, mas o teto continua sendo lido em kWp (12.000 kWp = 12 MWp).

---

## Apêndice A — Como usar o app (passo a passo)

Para qualquer pessoa, sem precisar entender o código.

1. **Abra o app** (o link do Streamlit, se estiver hospedado; ou rodando localmente — ver
   Apêndice B).
2. Na **barra lateral à esquerda**, em *Entrada*, clique em **"Browse files"** e selecione
   sua planilha (`.csv` ou `.xlsx`) com as usinas.
3. Vai aparecer o painel **"🔍 Pré-visualização e mapeamento de colunas"**. Confira as
   primeiras linhas. Se o app reconheceu tudo certo, não precisa mexer. Se alguma coluna
   ficou errada, use os seletores para indicar **qual coluna é** ID, Latitude, Longitude,
   Potência e Grupo — e marque a **unidade da potência (kWp ou MWp)**.
4. Ajuste os parâmetros de clusterização se quiser (ou deixe os padrões).
5. Clique em **"▶️ Rodar Análise"**.
6. Veja os resultados na tela: indicadores no topo, tabelas de *Summary* e *Assignment*, a
   tabela de **distâncias entre UFVs (clusters_report)**, e os mapas.
7. Clique em **"📦 Exportar ZIP"** para baixar todas as planilhas e mapas.

> Se aparecer um aviso de **conversão MWp→kWp**, é só o app avisando que entendeu sua
> potência em MWp e converteu — comportamento esperado.

---

## Apêndice B — Como hospedar no Streamlit Community Cloud

O Streamlit Community Cloud é **gratuito** e deixa o app no ar num link público, sem
depender do seu PC ligado. Passo a passo:

**Pré-requisitos:** uma conta no **GitHub** e uma conta no **Streamlit Community Cloud**
(`share.streamlit.io`, dá pra entrar com o próprio GitHub).

**1) Prepare a pasta do projeto.** Ela precisa conter, no mínimo:
- `app.py`
- a pasta `src/` (com `core/clustering.py` e `core/map_factory.py`)
- a pasta `assets/` (com `br_states.geojson`)
- `requirements.txt`

**Não suba** a pasta `.venv/` nem `outputs/` (são pesadas e desnecessárias). Crie um
arquivo `.gitignore` na raiz com este conteúdo:

```
.venv/
outputs/
__pycache__/
*.pyc
```

**2) Crie um repositório no GitHub** e envie os arquivos. Pelo site do GitHub: *New
repository* → arraste os arquivos (ou use o GitHub Desktop, mais amigável que o terminal).
Pode deixar o repositório **privado** se os dados/código forem sensíveis.

**3) Faça o deploy no Streamlit.**
- Acesse `share.streamlit.io` e entre com o GitHub.
- Clique em **"New app"** (ou "Create app").
- Escolha o **repositório**, a **branch** (geralmente `main`) e o **arquivo principal**:
  `app.py`.
- Clique em **"Deploy"**.

**4) Aguarde o build.** O Streamlit instala as bibliotecas do `requirements.txt` (pode levar
alguns minutos na primeira vez) e te dá uma **URL pública** do tipo
`https://seu-app.streamlit.app`. Pronto — é esse link que você compartilha.

**5) Atualizações são automáticas.** Sempre que você (ou ela) enviar mudanças no código pro
GitHub, o app **re-deploya sozinho**. Não precisa refazer nada no Streamlit.

**Pontos de atenção:**
- **Visibilidade:** por padrão o app fica público (qualquer um com o link acessa). Dá para
  restringir os espectadores nas configurações do app no Streamlit — importante se os dados
  forem confidenciais da empresa.
- **Armazenamento temporário:** no Cloud, os arquivos que o app grava em `outputs/` **não
  ficam guardados para sempre** (o ambiente reinicia de tempos em tempos). Isso **não é
  problema**, porque o usuário baixa os resultados na hora pelo botão de ZIP.
- **Bibliotecas de mapa:** `geopandas`, `shapely` e companhia às vezes exigem dependências
  de sistema. Se o build falhar nessa parte, crie um arquivo `packages.txt` na raiz com:
  ```
  libgdal-dev
  ```
  e refaça o deploy. (Na maioria dos casos não é necessário.)
- **Versões:** se quiser garantir que o app não quebre no futuro por atualização de alguma
  biblioteca, dá pra "travar" as versões no `requirements.txt` (ex.: `streamlit==1.40.0`).
  Opcional.

---

## Apêndice C — Problemas comuns

| Sintoma | Causa provável | O que fazer |
|---|---|---|
| `argument of type 'float' is not iterable` | Versão antiga do código com planilha que tinha linha de título acima do cabeçalho. | Já corrigido na versão nova. Garanta que está usando o `app.py` atualizado. |
| `Colunas obrigatórias faltando: pot_kwp` | A coluna de potência não foi reconhecida. | Use o painel de **mapeamento manual** e aponte a coluna certa + a unidade. |
| Clusters com potências estranhas (muito pequenas) | Dados em MWp lidos como kWp. | Marque a **unidade = MWp** no mapeamento (a versão nova converte automaticamente). |
| Mapa não aparece | GeoJSON ausente/errado ou HTML não gerado. | Confirme que `assets/br_states.geojson` existe e que "Gerar HTML" está marcado. |
| App "caiu"/link parou | Se for local: o terminal foi fechado. | Rode `streamlit run app.py` de novo. No Cloud, isso não acontece. |

---

*Fim do documento.*
