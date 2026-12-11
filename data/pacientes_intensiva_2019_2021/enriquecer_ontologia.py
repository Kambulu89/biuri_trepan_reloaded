#!/usr/bin/env python3
"""Gera a ontologia enriquecida (v2) a partir da v1, de forma determinística.

Uso: python enriquecer_ontologia.py [v1.owl] [v2.owl]
Por omissão lê ``pacientes_intensiva_2019_2021.owl`` e escreve ``pacientes_intensiva_2019_2021_enriquecida.owl`` na pasta deste script.

Só usa o nome/descrição das colunas e classificações clínicas publicadas (ver PROTOCOLO_ENRIQUECIMENTO.md). Não lê o ARFF nem o desfecho.
A v1 não é modificada.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
XSD = "http://www.w3.org/2001/XMLSchema#"

BINARY_PREFIXES = ("vent_", "inf_", "germen_", "trat_", "dx_")

# Limites de domínio (unidades da coluna). (tipo, mínimo, máximo); None = sem limite.
BOUNDS = {
    "Edad": ("integer", 0, 120),
    "Apache": ("integer", 0, 71),                      # APACHE II: 0–71
    "mes_ingreso": ("integer", 1, 12),
    "anio_ingreso": ("integer", 2019, 2021),           # período do estudo (nome do dataset)
    "Tiempo exacto de ventilacion": ("decimal", 0, None),
}

# Agrupamentos clínicos: (id, rótulo, definição, fonte, colunas)
GERMS_INTRA = ["germen_intra_acinetobacter", "germen_intra_pseudomonas_aeruginosa", "germen_intra_staphylococcus_aureus_mrsa",
               "germen_intra_klebsiella", "germen_intra_staphylococcus_aureus_mssa", "germen_intra_enterobacter_cloacae"]
INVASIVE_VENT = ["vent_vc", "vent_vcrp", "vent_pc", "vent_avm", "vent_autoflow", "vent_ps_asv"]
DX_SURGICAL = ["dx_status_postoperatorio", "dx_politrauma"]
DX_ALL = ["dx_sistema_cardiovascular", "dx_status_postoperatorio", "dx_sistema_respiratorio", "dx_sepsis", "dx_politrauma",
          "dx_materna_grave", "dx_sistema_nervioso_central", "dx_sistema_endocrino_metabolico",
          "dx_equilibrio_acidobase_e_hidroelectrolitico", "dx_higado_pancreas", "dx_sistema_renal", "dx_sistema_digestivo",
          "dx_intoxicaciones_exogenas"]

GROUPS = [
    ("agrupamento_patogeno_eskape", "Agrupamento: patógeno ESKAPE",
     "Agentes do grupo ESKAPE (Enterococcus, S. aureus, Klebsiella, Acinetobacter, Pseudomonas, Enterobacter), associados a multirresistência e infeção grave.",
     "Rice LB. J Infect Dis 2008;197:1079-81.",
     GERMS_INTRA + ["germen_extra_staphylococcus_aureus_mrsa", "germen_extra_pseudomonas_aeruginosa", "germen_extra_staphylococcus_aureus_mssa"]),
    ("agrupamento_gram_negativo", "Agrupamento: bactéria Gram-negativa (qualquer origem)",
     "Bactérias Gram-negativas isoladas, intra ou extra-hospitalares.", "Classificação de Gram.",
     ["germen_intra_acinetobacter", "germen_intra_pseudomonas_aeruginosa", "germen_intra_klebsiella", "germen_intra_enterobacter_cloacae",
      "germen_extra_escherichia_coli", "germen_extra_pseudomonas_aeruginosa"]),
    ("agrupamento_gram_positivo", "Agrupamento: bactéria Gram-positiva (qualquer origem)",
     "Bactérias Gram-positivas isoladas, intra ou extra-hospitalares.", "Classificação de Gram.",
     ["germen_intra_staphylococcus_aureus_mrsa", "germen_intra_staphylococcus_aureus_mssa", "germen_extra_staphylococcus_aureus_mrsa",
      "germen_extra_staphylococcus_aureus_mssa", "germen_extra_streptococcus_pneumoniae"]),
    ("agrupamento_mrsa", "Agrupamento: S. aureus resistente à meticilina",
     "Staphylococcus aureus resistente à meticilina (MRSA), intra ou extra-hospitalar.", "Definição de MRSA.",
     ["germen_intra_staphylococcus_aureus_mrsa", "germen_extra_staphylococcus_aureus_mrsa"]),
    ("agrupamento_infecao_respiratoria", "Agrupamento: infeção respiratória (qualquer origem)",
     "Infeção do trato respiratório, adquirida no hospital ou na comunidade.", "Classificação por local de infeção.",
     ["inf_intra_respiratoria", "inf_extra_respiratoria"]),
    ("agrupamento_infecao_intraabdominal", "Agrupamento: infeção intra-abdominal (qualquer origem)",
     "Infeção intra-abdominal, adquirida no hospital ou na comunidade.", "Classificação por local de infeção.",
     ["inf_intra_intraabdominal", "inf_extra_intraabdominal"]),
    ("agrupamento_infecao_partes_moles", "Agrupamento: infeção de partes moles (qualquer origem)",
     "Infeção da pele e partes moles, adquirida no hospital ou na comunidade.", "Classificação por local de infeção.",
     ["inf_intra_partes_blandas", "inf_extra_partes_blandas"]),
    ("agrupamento_infecao_corrente_sanguinea", "Agrupamento: infeção da corrente sanguínea (qualquer origem)",
     "Infeção hematológica (bacteriemia), adquirida no hospital ou na comunidade.", "Classificação por local de infeção.",
     ["inf_intra_hematologica", "inf_extra_hematologica"]),
    ("agrupamento_antibiotico_access", "Agrupamento: antibiótico AWaRe Access",
     "Antibióticos da categoria Access da classificação AWaRe da OMS (primeira linha, menor potencial de resistência).",
     "OMS, AWaRe antibiotic book / classificação AWaRe 2023. Atribuição a rever por farmacêutico.",
     ["trat_metronidazol", "trat_trifamox", "trat_gentamicina", "trat_amikacina"]),
    ("agrupamento_antibiotico_watch", "Agrupamento: antibiótico AWaRe Watch",
     "Antibióticos da categoria Watch da classificação AWaRe da OMS (maior potencial de resistência, uso vigiado).",
     "OMS, classificação AWaRe 2023. Atribuição a rever por farmacêutico.",
     ["trat_ceftriaxona", "trat_azitromicina", "trat_meropenen", "trat_cefepime", "trat_piperacilina_tazobactan", "trat_vancomicina"]),
    ("agrupamento_suporte_do_choque", "Agrupamento: suporte do choque",
     "Vasopressor, inotrópico e hidrocortisona em dose de stress, usados no choque (incluindo o choque séptico).",
     "Surviving Sepsis Campaign 2021 (Evans et al., Crit Care Med 2021).",
     ["trat_norepinefrina", "trat_dobutamina", "trat_hidrocortisona"]),
    ("agrupamento_suporte_vital_avancado", "Agrupamento: suporte vital avançado",
     "Suporte de órgão respiratório (modos de ventilação invasiva) e cardiovascular (vasopressor/inotrópico), como na componente de suporte do SOFA.",
     "Vincent et al., Intensive Care Med 1996 (SOFA).",
     INVASIVE_VENT + ["trat_norepinefrina", "trat_dobutamina"]),
    ("agrupamento_admissao_cirurgica_ou_trauma", "Agrupamento: admissão cirúrgica ou por trauma",
     "Diagnóstico de admissão pós-operatório ou politraumatismo (categoria de admissão operatória/traumática).",
     "Knaus et al., Crit Care Med 1985 (APACHE II, categorias de admissão).", DX_SURGICAL),
    ("agrupamento_admissao_medica", "Agrupamento: admissão médica (não operatória)",
     "Diagnóstico de admissão por doença médica de um sistema de órgãos, sépsis, gravidez grave ou intoxicação.",
     "Knaus et al., Crit Care Med 1985 (APACHE II, categorias de admissão).",
     [c for c in DX_ALL if c not in DX_SURGICAL]),
]

# Definições clínicas das classes da v1 (explicabilidade). Só texto; não muda a estrutura.
CLASS_COMMENTS = {
    "PerfilDoPaciente": "Características demográficas do doente (idade, sexo, raça).",
    "ContextoDeAdmissao": "Circunstâncias da admissão na UCI: período, estação, transferência e serviço de origem.",
    "GravidadeClinica": "Gravidade fisiológica à admissão. O APACHE II (0–71) soma pontos de 12 variáveis fisiológicas, da idade e de doença crónica; valores mais altos indicam maior risco de morte hospitalar (Knaus et al., 1985).",
    "SuporteVentilatorio": "Assistência à ventilação: equipamento, tempo e modalidades usadas.",
    "VentilacaoInvasiva": "Modos de ventilação mecânica com via aérea artificial em que o ventilador controla volume ou pressão.",
    "VentilacaoEspontanea": "Modos em que o doente inicia a respiração e o ventilador apoia (pressão de suporte, CPAP).",
    "VentilacaoNaoInvasiva": "Ventilação por máscara, sem via aérea artificial.",
    "Infecao": "Infeção diagnosticada durante o internamento.",
    "InfecaoIntrahospitalar": "Infeção adquirida no hospital (nosocomial), surgida após a admissão.",
    "InfecaoExtrahospitalar": "Infeção adquirida na comunidade, presente ou em incubação à admissão.",
    "AgenteInfeccioso": "Microrganismo isolado em cultura.",
    "BacteriaGramNegativa": "Bactéria com parede de Gram-negativo; inclui vários agentes multirresistentes.",
    "BacteriaGramPositiva": "Bactéria com parede de Gram-positivo (p. ex. Staphylococcus, Streptococcus).",
    "Terapeutica": "Tratamento administrado na UCI.",
    "Antibiotico": "Antibacteriano sistémico.",
    "SuporteHemodinamico": "Fármacos vasoativos: vasopressores e inotrópicos para manter a perfusão.",
    "AnalgesiaSedacao": "Analgesia e sedação, frequentes em doentes ventilados.",
    "Anticoagulacao": "Anticoagulação profilática ou terapêutica.",
    "Neuroprotecao": "Tratamento de hipertensão intracraniana (manitol) ou de convulsões (fenitoína).",
    "Corticoide": "Corticosteroide sistémico (hidrocortisona).",
    "Hemoderivado": "Transfusão de componentes do sangue (concentrado de eritrócitos, plasma).",
    "DiagnosticoPorSistema": "Diagnóstico de admissão, pelo sistema de órgãos ou categoria clínica.",
    "ServicoDeOrigem": "Serviço ou instituição de onde o doente foi admitido na UCI.",
    "EquipamentoVentilatorio": "Ventilador usado ou ausência de ventilação.",
}

GROUP_PARENT = "agrupamento_clinico"


def _comment(text: str) -> str:
    return f'  <rdfs:comment xml:lang="pt">{escape(text)}</rdfs:comment>\n'


def _range_xml(kind: str, low, high) -> str:
    facets = ""
    if low is not None:
        facets += f'<rdf:Description><xsd:minInclusive rdf:datatype="{XSD}{kind}">{low}</xsd:minInclusive></rdf:Description>'
    if high is not None:
        facets += f'<rdf:Description><xsd:maxInclusive rdf:datatype="{XSD}{kind}">{high}</xsd:maxInclusive></rdf:Description>'
    return (f'  <rdfs:range><rdfs:Datatype><owl:onDatatype rdf:resource="{XSD}{kind}"/>'
            f'<owl:withRestrictions rdf:parseType="Collection">{facets}</owl:withRestrictions></rdfs:Datatype></rdfs:range>\n')


def enrich(text: str) -> str:
    text = text.replace("\r\n", "\n")
    column_groups = {}
    for gid, _label, _definition, _source, columns in GROUPS:
        for column in columns:
            column_groups.setdefault(column, []).append(gid)

    blocks = list(re.finditer(r'<owl:DatatypeProperty rdf:about="#(\w+)">(.*?)</owl:DatatypeProperty>', text, re.S))
    labels_seen = set()
    out, cursor = [], 0
    for match in blocks:
        body = match.group(2)
        label = re.search(r"<rdfs:label>(.*?)</rdfs:label>", body).group(1)
        labels_seen.add(label)
        new_body = body
        if label.startswith(BINARY_PREFIXES):
            bounds = ("integer", 0, 1)
        else:
            bounds = BOUNDS.get(label)
        if bounds is not None:
            old_range = re.search(r'  <rdfs:range rdf:resource="[^"]+"/>\n', new_body)
            if old_range is None:
                raise ValueError(f"propriedade {label!r} sem rdfs:range simples")
            new_body = new_body.replace(old_range.group(0), _range_xml(*bounds))
        for gid in column_groups.get(label, []):
            new_body += f'  <rdfs:subPropertyOf rdf:resource="#{gid}"/>\n'
        out.append(text[cursor:match.start(2)] + new_body)
        cursor = match.end(2)
    out.append(text[cursor:])
    text = "".join(out)

    missing = sorted({c for c in column_groups} - labels_seen)
    if missing:
        raise ValueError(f"colunas dos agrupamentos sem propriedade na v1: {missing}")

    for cls, definition in CLASS_COMMENTS.items():
        pattern = f'<owl:Class rdf:about="#{cls}">\n'
        if text.count(pattern) != 1:
            raise ValueError(f"classe {cls} não encontrada uma única vez")
        text = text.replace(pattern, pattern + _comment(definition), 1)

    group_xml = [f'<owl:DatatypeProperty rdf:about="#{GROUP_PARENT}">\n  <rdfs:label>Agrupamento clínico transversal</rdfs:label>\n'
                 + _comment("Super-propriedade raiz dos agrupamentos clínicos da v2; cada coluna pertence ao seu domínio da v1 e, "
                            "quando aplicável, a agrupamentos transversais definidos por classificações publicadas.")
                 + "</owl:DatatypeProperty>\n"]
    for gid, label, definition, source, columns in GROUPS:
        group_xml.append(f'<owl:DatatypeProperty rdf:about="#{gid}">\n  <rdfs:subPropertyOf rdf:resource="#{GROUP_PARENT}"/>\n'
                         f"  <rdfs:label>{escape(label)}</rdfs:label>\n" + _comment(f"{definition} Fonte: {source}")
                         + _comment("Colunas: " + ", ".join(columns) + ".") + "</owl:DatatypeProperty>\n")
    close = text.index("</owl:Ontology>\n")
    header_extra = (
        "  <owl:versionInfo>v2-enriquecida</owl:versionInfo>\n"
        + _comment("v2: agrupamentos clínicos transversais (rdfs:subPropertyOf), domínios numéricos (xsd:integer e facetas min/maxInclusive) "
                   "e definições clínicas. Gerada por enriquecer_ontologia.py; protocolo em PROTOCOLO_ENRIQUECIMENTO.md. "
                   "Desenhada sem consultar o desfecho, as partições ou resultados. Atribuições clínicas a rever por um clínico.")
    )
    header_end = close + len("</owl:Ontology>\n")
    return text[:close] + header_extra + text[close:header_end] + "\n" + "".join(group_xml) + text[header_end:]


def main(argv):
    src = Path(argv[1]) if len(argv) > 1 else HERE / "pacientes_intensiva_2019_2021.owl"
    dst = Path(argv[2]) if len(argv) > 2 else HERE / "pacientes_intensiva_2019_2021_enriquecida.owl"
    dst.write_text(enrich(src.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"escrito {dst}")


if __name__ == "__main__":
    main(sys.argv)
