# Pacientes de Intensiva 2019–2021 — ARFF + ontologia para o BIURI

| Ficheiro | O que é |
|---|---|
| `pacientes_intensiva_2019_2021.arff` | 1143 linhas × 90 features + alvo `Murio` (`NO` 932 / `Si` 211). Declara `% biuri:target = Murio`. |
| `pacientes_intensiva_2019_2021.owl` | TBox de domínio (55 classes, 90 propriedades de dados) + 42 indivíduos de **vocabulário controlado** (serviços de origem e equipamentos). **Zero registos de pacientes.** |
| `build_pacientes_intensiva.py` | Regenera os dois a partir do CSV original: `python build_pacientes_intensiva.py CSV [PASTA]`. Determinístico. |

O CSV original **não** está no repositório (tem nomes de pacientes e texto clínico livre).

## Como usar
1. Carregar dados → `pacientes_intensiva_2019_2021.arff` (o alvo `Murio` é lido da diretiva; não é preciso mexer em nada).
2. Carregar ontologia → `pacientes_intensiva_2019_2021.owl`.

## Decisões de preparação (todas por regra, sem olhar para o desfecho)
* **Alvo = `Murio`** (mortalidade na UCI). Escolha minha: se quiser outro alvo, mude a diretiva `% biuri:target` no ARFF.
* **Removidas** (o contrato do BIURI bloqueia-as ou são fuga de informação): `Pos.`, `Nombre del paciente`, `H. Clinica` (identificadores);
  `Detalles adicionales` (HTML/texto livre); `Prediccion de muerte` e `Delta Cloro` (constantes); `Cama` (logística);
  `Fecha de Egreso` (só existe após o desfecho: permitiria deduzir estadia/desfecho); `Tiempo de ventilacion utilizado` (redundante com o tempo exato);
  `Hallasgos Anatomico Patologicos` (1 valor não vazio em 1143).
* **Datas:** `Fecha de Ingreso` → `anio_ingreso` e `mes_ingreso` (numéricas).
* **Campos compostos (« -- A -- B ») → indicadores 0/1:** modalidades de ventilação (`vent_*`), infeções e germes intra/extra-hospitalares (`inf_*`, `germen_*`),
  tratamentos com ≥ 25 ocorrências (`trat_*`) e sistema do diagnóstico (1.º nível do caminho, ≥ 10 ocorrências, `dx_*`). Categorias com poucas ocorrências
  (< 3 nos germes/infeções/modalidades) não geram coluna. Grafias dos agentes normalizadas (p.ex. `Acynetobacter`→`Acinetobacter`); valores originais não reinterpretados.
* `Sexo`, `Raza`, `Fue un traslado`, `Lugar de origen`, `Equipo de ventilacion utilizado` ficam nominais; `Edad`, `Apache`, `Tiempo exacto de ventilacion` numéricos.

## A ontologia
* Hierarquia de domínio: infeções (intra/extra-hospitalares, disjuntas), agentes (Gram-negativos / Gram-positivos / fungos, cada um por origem), terapêutica por classe
  (antibióticos, suporte hemodinâmico, anticoagulação, analgesia/sedação, …), modalidades de ventilação (invasiva / espontânea / não invasiva), diagnóstico por sistema.
* Cada coluna tem uma propriedade de dados cujo `rdfs:label` é o nome exato da coluna e cujo domínio é a classe semântica a que pertence; é daí que o BIURI
  deriva agregados hierárquicos. `Lugar de origen` e `Equipo de ventilacion` têm indivíduos de vocabulário controlado tipados por grupo
  (serviço cirúrgico / médico / cuidados críticos / hospital externo / domicílio…).
* Construída a partir da descrição das colunas e de conhecimento clínico geral; o desfecho, as partições e resultados não foram consultados.
  Conhecimento clínico atribuído a classes (p.ex. gravidade ou grupo de fármacos) **deve ser revisto por um clínico** antes de usar em conclusões.

## Verificado (execução real, ver relatório)
Leitura com `core/arff_io.read_arff`; esquema + contrato do dataset (0 bloqueios críticos); HermiT consistente; auditoria da ABox `SAFE`;
matching do quality gate 90/90 aceites; `OntologyProcessor.fit` (treino 70 %) gera 20 features derivadas (18 agregados hierárquicos + 2 grupos categóricos).
**Não verificado:** treino do MLP, extração TREPAN e fluxo da GUI com estes ficheiros.
