#!/usr/bin/env python
"""CSV «Pacientes de Intensiva 2019–2021» → ARFF válido para o BIURI + TBox OWL (ontologia de domínio, sem indivíduos-registo).

Uso:  python build_pacientes_intensiva.py CSV_ORIGINAL [PASTA_SAIDA]

Reprodutível e determinístico (só depende do CSV). O CSV original traz nomes de pacientes e histórias clínicas: NÃO se versiona; o ARFF gerado
não contém identificadores diretos nem texto livre. Todas as decisões de preparação estão listadas em ``DECISOES`` e escritas no ``README.md`` gerado.
"""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import pandas as pd

TARGET = "Murio"
RELATION = "pacientes_intensiva_2019_2021"
BASE = "http://example.org/biuri/pacientes-intensiva"

# --------------------------------------------------------------------------------------------- decisões de preparação (documentadas)
DROP_IDENTIFIERS = ["Pos.", "Nombre del paciente", "H. Clinica"]                          # identificadores (e dados pessoais)
DROP_FREE_TEXT = ["Detalles adicionales"]                                                 # HTML/texto livre
DROP_CONSTANT = ["Prediccion de muerte", "Delta Cloro"]                                   # constantes («Ninguna» / 0)
DROP_OTHER = {
    "Cama": "número de cama: sem significado clínico (identificador logístico)",
    "Fecha de Egreso": "só existe depois do desfecho (permite deduzir a estadia e o desfecho): fuga de informação",
    "Tiempo de ventilacion utilizado": "discretização redundante de «Tiempo exacto de ventilacion» (que se mantém)",
    "Hallasgos Anatomico Patologicos": "achados anatomo-patológicos (só pós-morte): 1 valor não vazio em 1143 linhas",
    "Categoria/Diagnostico/Especificacion": "texto composto: substituído por indicadores por sistema (dx_*)",
    "Tratamientos": "texto composto: substituído por indicadores por tratamento frequente (trat_*)",
    "Modalidades de ventilacion utilizadas": "texto composto: substituído por indicadores por modalidade (vent_*)",
    "Infecciones Intrahospitalarias": "texto composto: substituído por indicadores (inf_intra_*)",
    "Germenes Intrahospitalarios": "texto composto: substituído por indicadores (germen_intra_*)",
    "Infecciones Extrahospitalarias": "texto composto: substituído por indicadores (inf_extra_*)",
    "Germenes Extrahospitalarios": "texto composto: substituído por indicadores (germen_extra_*)",
}
MIN_COUNT = {"vent": 3, "inf_intra": 3, "inf_extra": 3, "germen_intra": 3, "germen_extra": 3, "trat": 25, "dx": 10}   # ocorrências mínimas para criar o indicador

GERM_CANON = {   # normalização ortográfica dos nomes dos agentes (não altera o significado)
    "Acynetobacter": ("acinetobacter", "Acinetobacter", "Gram-negativo"),
    "Pseudomona Areuginosa": ("pseudomonas_aeruginosa", "Pseudomonas aeruginosa", "Gram-negativo"),
    "Klebsiella": ("klebsiella", "Klebsiella", "Gram-negativo"),
    "Enterobacter cloacae": ("enterobacter_cloacae", "Enterobacter cloacae", "Gram-negativo"),
    "Echierichia Coli": ("escherichia_coli", "Escherichia coli", "Gram-negativo"),
    "Moraxella Catharralis": ("moraxella_catarrhalis", "Moraxella catarrhalis", "Gram-negativo"),
    "Citrobacter": ("citrobacter", "Citrobacter", "Gram-negativo"),
    "Proteus": ("proteus", "Proteus", "Gram-negativo"),
    "Staphilocco Aureus Meicllin Resitente": ("staphylococcus_aureus_mrsa", "Staphylococcus aureus MRSA", "Gram-positivo"),
    "Staphilococo Aureus Meticillin Sensible": ("staphylococcus_aureus_mssa", "Staphylococcus aureus MSSA", "Gram-positivo"),
    "Streptococo Pneumoniae": ("streptococcus_pneumoniae", "Streptococcus pneumoniae", "Gram-positivo"),
    "Candida": ("candida", "Candida", "Fungo"),
}
INFECTION_SITE = {   # sítio da infeção → (slug, rótulo)
    "Respiratoria": "respiratoria", "Intraabdominal": "intraabdominal", "Urinaria": "urinaria", "Partes Blandas": "partes_blandas",
    "Hematologica": "hematologica", "Liquido pleural": "liquido_pleural", "Liquido cefaloraquideo": "liquido_cefaloraquideo",
}
VENT_MODE_GROUP = {"VC": "Invasiva", "VCRP": "Invasiva", "PC": "Invasiva", "Autoflow": "Invasiva", "AVM": "Invasiva", "PS/ASV": "Espontanea",
                   "CPAP": "Espontanea", "BIPAP": "NaoInvasiva", "VNI": "NaoInvasiva"}
TREATMENT_CLASS = {   # tratamento → classe farmacológica / de suporte (conhecimento de domínio; não usa rótulos nem resultados)
    "Hidratacion": "Hidratacao", "Hidratacion segun diuresis": "Hidratacao",
    "Anticoagulacion profilactica": "Anticoagulacao", "Anticoagulacion a dosis terapeutica": "Anticoagulacao",
    "Analgesia": "AnalgesiaSedacao", "Analgesia peridural": "AnalgesiaSedacao", "Midazolan": "AnalgesiaSedacao",
    "Esquema de sedacion y analgesia con morfina y midazolam": "AnalgesiaSedacao",
    "Ceftriaxona": "Antibiotico", "Meropenen": "Antibiotico", "Azitromicina": "Antibiotico", "Metronidazol": "Antibiotico", "Antibioprofilaxis": "Antibiotico",
    "Trifamox": "Antibiotico", "Cefepime": "Antibiotico", "Vancomicina": "Antibiotico", "Piperacilina tazobactan": "Antibiotico", "Gentamicina": "Antibiotico",
    "Amikacina": "Antibiotico", "Colistina": "Antibiotico", "Claforan": "Antibiotico", "Oseltamivir": "Antiviral",
    "Norepinefrina": "SuporteHemodinamico", "Dobutamina": "SuporteHemodinamico",
    "Hidrocortisona": "Corticoide", "Fenitoina": "Neuroprotecao", "Manitol": "Neuroprotecao", "Nimodipino": "Neuroprotecao",
    "Vitamina C": "Vitamina", "Vitamina B1": "Vitamina", "Vitamina B6": "Vitamina",
    "Insulina simple en infusion": "ControloMetabolico", "Furosemida": "Diuretico", "Omeprazol": "ProtecaoGastrica",
    "Aminofilina": "Broncodilatador", "Aerosol de salbutamol": "Broncodilatador",
    "Cellcept": "Imunossupressor", "Neoral": "Imunossupressor", "Globulos": "Hemoderivado", "Plasma": "Hemoderivado",
    "Aspiracion por Overholt": "ProcedimentoRespiratorio",
}
DX_SYSTEM_CANON = {"Sistema Digestivo": "Sistema digestivo"}                                  # grafias duplicadas do mesmo sistema
ORIGIN_GROUP = {   # lugar de origem → tipo de serviço
    "Cirugia A": "ServicoCirurgico", "Cirugia B": "ServicoCirurgico", "Cirugia C": "ServicoCirurgico", "Ortopedia": "ServicoCirurgico",
    "Neurocirugia": "ServicoCirurgico", "Urologia": "ServicoCirurgico", "Maxilo Facial": "ServicoCirurgico", "Transplante": "ServicoCirurgico",
    "Angiologia": "ServicoCirurgico", "Salon de operaciones": "ServicoCirurgico",
    "Medicina B": "ServicoMedico", "Medicina C": "ServicoMedico", "MEDICINA D": "ServicoMedico", "Cardiologia": "ServicoMedico", "Neumologia": "ServicoMedico",
    "Neurologia": "ServicoMedico", "Hematologia": "ServicoMedico", "Geriatria": "ServicoMedico", "Rehabilitacion": "ServicoMedico",
    "UCIE": "CuidadoCritico", "Intermedia": "CuidadoCritico", "Observacion": "CuidadoCritico", "Sala de Extrajero (AMI)": "CuidadoCritico",
    "Materno": "ServicoMaterno", "Domicilio": "Domicilio",
    "Hopspital de Remedio": "HospitalExterno", "Hospital Celestino Hernandez": "HospitalExterno", "Hospital Militar": "HospitalExterno",
    "Hospital Sancti Spiritus": "HospitalExterno", "Hospital de Placetas": "HospitalExterno", "Hospital de Sagua": "HospitalExterno",
}
DECISOES: list[str] = []


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def _tokens(cell: str) -> list[str]:
    return [t for t in (_norm(x) for x in str(cell).split("--")) if t]


def _slug(s: str) -> str:
    s = _norm(s).lower()
    for a, b in (("á", "a"), ("é", "e"), ("í", "i"), ("ó", "o"), ("ú", "u"), ("ñ", "n")):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


# --------------------------------------------------------------------------------------------- CSV → tabela
def build_table(csv_path: str):
    raw = pd.read_csv(csv_path, sep=";", dtype=str, keep_default_na=False, encoding="utf-8")
    raw.columns = [c.strip() for c in raw.columns]
    n = len(raw)
    out = pd.DataFrame(index=raw.index)
    meta = {"multi": collections.OrderedDict()}          # coluna → (grupo, classe, rótulo legível)

    out["Edad"] = raw["Edad"].astype(int)
    out["Sexo"] = raw["Sexo"].map(_norm)
    out["Raza"] = raw["Raza"].map(_norm)
    d = pd.to_datetime(raw["Fecha de Ingreso"], format="%d/%m/%Y")
    out["anio_ingreso"] = d.dt.year.astype(int)
    out["mes_ingreso"] = d.dt.month.astype(int)
    out["Fue un traslado"] = raw["Fue un traslado"].map(_norm)
    out["Lugar de origen"] = raw["Lugar de origen"].map(_norm)
    out["Apache"] = raw["Apache"].astype(int)
    out["Equipo de ventilacion utilizado"] = raw["Equipo de ventilacion utilizado"].map(_norm)
    out["Tiempo exacto de ventilacion"] = raw["Tiempo exacto de ventilacion"].astype(int)

    def multihot(col, prefix, name_of, cls_of, min_count):
        cnt = collections.Counter(t for cell in raw[col] for t in set(_tokens(cell)))
        kept = [t for t, c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_count and name_of(t) is not None]
        dropped = sorted(t for t in cnt if t not in kept)
        for t in kept:
            colname = f"{prefix}_{name_of(t)[0]}"
            out[colname] = raw[col].map(lambda cell, t=t: int(t in set(_tokens(cell))))
            meta["multi"][colname] = (prefix, cls_of(t), name_of(t)[1])
        DECISOES.append(f"`{col}` → {len(kept)} indicadores 0/1 `{prefix}_*` (mín. {min_count} ocorrências); {len(dropped)} categorias raras não geram coluna.")

    multihot("Modalidades de ventilacion utilizadas", "vent", lambda t: (_slug(t), f"Modalidade {t}") if t in VENT_MODE_GROUP else None,
             lambda t: VENT_MODE_GROUP[t], MIN_COUNT["vent"])
    for src, pref in (("Infecciones Intrahospitalarias", "inf_intra"), ("Infecciones Extrahospitalarias", "inf_extra")):
        multihot(src, pref, lambda t: (INFECTION_SITE[t], f"Infeção {t.lower()}") if t in INFECTION_SITE else None, lambda t: "-", MIN_COUNT[pref])
    for src, pref in (("Germenes Intrahospitalarios", "germen_intra"), ("Germenes Extrahospitalarios", "germen_extra")):
        multihot(src, pref, lambda t: (GERM_CANON[t][0], GERM_CANON[t][1]) if t in GERM_CANON else None, lambda t: GERM_CANON[t][2], MIN_COUNT[pref])
    multihot("Tratamientos", "trat", lambda t: (_slug(t), t) if t in TREATMENT_CLASS else None, lambda t: TREATMENT_CLASS[t], MIN_COUNT["trat"])
    # diagnóstico: 1.º nível («Sistema/Grupo/Diagnóstico»)
    sys_cells = raw["Categoria/Diagnostico/Especificacion"].map(lambda cell: sorted({DX_SYSTEM_CANON.get(_norm(t.split("/")[0]), _norm(t.split("/")[0])) for t in _tokens(cell)}))
    cnt = collections.Counter(s for ss in sys_cells for s in ss)
    kept = [s for s, c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])) if c >= MIN_COUNT["dx"]]
    for s in kept:
        out[f"dx_{_slug(s)}"] = sys_cells.map(lambda ss, s=s: int(s in ss))
        meta["multi"][f"dx_{_slug(s)}"] = ("dx", "-", s)
    DECISOES.append(f"`Categoria/Diagnostico/Especificacion` → {len(kept)} indicadores 0/1 `dx_*` (sistema = 1.º nível do caminho; mín. {MIN_COUNT['dx']}).")
    out[TARGET] = raw[TARGET].map(_norm)
    assert out.notna().all().all() and n == len(out)
    return out, meta


# --------------------------------------------------------------------------------------------- ARFF
def _q(s: str) -> str:
    return "'" + str(s).replace("\\", "\\\\").replace("'", "\\'") + "'"


def write_arff(df: pd.DataFrame, path: Path):
    lines = [f"% BIURI — {RELATION}", "% Gerado por build_pacientes_intensiva.py a partir do CSV original (sem identificadores nem texto livre).",
             f"% biuri:target = {TARGET}", f"@RELATION {_q(RELATION)}", ""]
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            lines.append(f"@ATTRIBUTE {_q(c)} NUMERIC")
        else:
            vals = sorted(s.unique()) if c != TARGET else ["NO", "Si"]
            lines.append(f"@ATTRIBUTE {_q(c)} {{{','.join(_q(v) for v in vals)}}}")
    lines += ["", "@DATA"]
    for row in df.itertuples(index=False):
        lines.append(",".join(str(v) if isinstance(v, (int, float)) or hasattr(v, "dtype") and v.dtype.kind in "if" else _q(v) for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------------- OWL (TBox + vocabulário controlado, sem registos)
CLASSES = {   # classe → superclasse (hierarquia de domínio)
    "ConceitoClinico": None,
    "PerfilDoPaciente": "ConceitoClinico", "ContextoDeAdmissao": "ConceitoClinico", "PeriodoDeAdmissao": "ContextoDeAdmissao", "EstacaoDeAdmissao": "ContextoDeAdmissao", "GravidadeClinica": "ConceitoClinico",
    "SuporteVentilatorio": "ConceitoClinico", "ModalidadeDeVentilacao": "SuporteVentilatorio",
    "VentilacaoInvasiva": "ModalidadeDeVentilacao", "VentilacaoEspontanea": "ModalidadeDeVentilacao", "VentilacaoNaoInvasiva": "ModalidadeDeVentilacao",
    "Infecao": "ConceitoClinico", "InfecaoIntrahospitalar": "Infecao", "InfecaoExtrahospitalar": "Infecao",
    "AgenteInfeccioso": "ConceitoClinico", "BacteriaGramNegativa": "AgenteInfeccioso", "BacteriaGramPositiva": "AgenteInfeccioso", "Fungo": "AgenteInfeccioso",
    "AgenteIntrahospitalar": "AgenteInfeccioso", "AgenteExtrahospitalar": "AgenteInfeccioso",
    "GramNegativoIntrahospitalar": "AgenteIntrahospitalar", "GramPositivoIntrahospitalar": "AgenteIntrahospitalar", "FungoIntrahospitalar": "AgenteIntrahospitalar",
    "GramNegativoExtrahospitalar": "AgenteExtrahospitalar", "GramPositivoExtrahospitalar": "AgenteExtrahospitalar", "FungoExtrahospitalar": "AgenteExtrahospitalar",
    "Terapeutica": "ConceitoClinico", "TerapiaAntiinfeciosa": "Terapeutica", "Antibiotico": "TerapiaAntiinfeciosa", "Antiviral": "TerapiaAntiinfeciosa",
    "SuporteHemodinamico": "Terapeutica", "AnalgesiaSedacao": "Terapeutica", "Anticoagulacao": "Terapeutica", "Hidratacao": "Terapeutica", "Corticoide": "Terapeutica",
    "Neuroprotecao": "Terapeutica", "Vitamina": "Terapeutica", "ControloMetabolico": "Terapeutica", "Diuretico": "Terapeutica", "ProtecaoGastrica": "Terapeutica",
    "Broncodilatador": "Terapeutica", "Imunossupressor": "Terapeutica", "Hemoderivado": "Terapeutica", "ProcedimentoRespiratorio": "Terapeutica",
    "DiagnosticoPorSistema": "ConceitoClinico",
    "ServicoDeOrigem": "ConceitoClinico", "ServicoCirurgico": "ServicoDeOrigem", "ServicoMedico": "ServicoDeOrigem", "CuidadoCritico": "ServicoDeOrigem",
    "ServicoMaterno": "ServicoDeOrigem", "Domicilio": "ServicoDeOrigem", "HospitalExterno": "ServicoDeOrigem",
    "EquipamentoVentilatorio": "ConceitoClinico", "VentiladorMecanico": "EquipamentoVentilatorio", "SemVentilacao": "EquipamentoVentilatorio",
}
DISJOINT = [("InfecaoIntrahospitalar", "InfecaoExtrahospitalar"), ("BacteriaGramNegativa", "BacteriaGramPositiva"), ("ServicoCirurgico", "ServicoMedico"),
            ("VentiladorMecanico", "SemVentilacao")]
LABELS_PT = {"PerfilDoPaciente": "Perfil do paciente", "ContextoDeAdmissao": "Contexto de admissão", "GravidadeClinica": "Gravidade clínica"}


def _domain_of(col: str, group, cls) -> str:
    if group == "vent":
        return {"Invasiva": "VentilacaoInvasiva", "Espontanea": "VentilacaoEspontanea", "NaoInvasiva": "VentilacaoNaoInvasiva"}[cls]
    if group == "inf_intra":
        return "InfecaoIntrahospitalar"
    if group == "inf_extra":
        return "InfecaoExtrahospitalar"
    if group in ("germen_intra", "germen_extra"):
        side = "Intrahospitalar" if group == "germen_intra" else "Extrahospitalar"
        return {"Gram-negativo": "GramNegativo", "Gram-positivo": "GramPositivo", "Fungo": "Fungo"}[cls] + side
    if group == "trat":
        return cls
    if group == "dx":
        return "DiagnosticoPorSistema"
    raise KeyError(col)


def write_owl(df: pd.DataFrame, meta, path: Path):
    ns = BASE + "#"
    out = ['<?xml version="1.0"?>', '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:xsd="http://www.w3.org/2001/XMLSchema#"',
           '         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#" xmlns:owl="http://www.w3.org/2002/07/owl#"',
           f'         xml:base="{BASE}" xmlns="{ns}">', "",
           f'<owl:Ontology rdf:about="{BASE}">',
           "  <rdfs:comment>TBox de domínio (cuidados intensivos) com vocabulário controlado de categorias; contém zero registos de pacientes.</rdfs:comment>",
           "  <rdfs:comment>Estrutura definida a partir da descrição das colunas e de conhecimento clínico geral; rótulos (desfecho), partições e resultados não foram consultados.</rdfs:comment>",
           "</owl:Ontology>", ""]
    for c, sup in CLASSES.items():
        out.append(f'<owl:Class rdf:about="#{c}">')
        if sup:
            out.append(f'  <rdfs:subClassOf rdf:resource="#{sup}"/>')
        out.append(f"  <rdfs:label>{escape(LABELS_PT.get(c, c))}</rdfs:label>\n</owl:Class>")
    for a, b in DISJOINT:
        out.append(f'<owl:Class rdf:about="#{a}"><owl:disjointWith rdf:resource="#{b}"/></owl:Class>')
    out.append("")
    numeric_prop_domain = {"Edad": "PerfilDoPaciente", "Sexo": "PerfilDoPaciente", "Raza": "PerfilDoPaciente",
                           "anio_ingreso": "PeriodoDeAdmissao", "mes_ingreso": "EstacaoDeAdmissao", "Fue un traslado": "ContextoDeAdmissao",
                           "Lugar de origen": "ServicoDeOrigem", "Apache": "GravidadeClinica",
                           "Equipo de ventilacion utilizado": "EquipamentoVentilatorio", "Tiempo exacto de ventilacion": "SuporteVentilatorio"}
    n_prop = 0
    for col in df.columns:
        if col == TARGET:
            continue
        if col in meta["multi"]:
            group, cls, human = meta["multi"][col]
            domain, comment = _domain_of(col, group, cls), f"Indicador 0/1: {human}."
        else:
            domain, comment = numeric_prop_domain[col], f"Coluna «{col}» do dataset."
        rng = "decimal" if pd.api.types.is_numeric_dtype(df[col]) else "string"
        out.append(f'<owl:DatatypeProperty rdf:about="#has_{_slug(col)}">\n  <rdfs:domain rdf:resource="#{domain}"/>\n'
                   f'  <rdfs:range rdf:resource="http://www.w3.org/2001/XMLSchema#{rng}"/>\n  <rdfs:label>{escape(col)}</rdfs:label>\n'
                   f"  <rdfs:comment>{escape(comment)}</rdfs:comment>\n</owl:DatatypeProperty>")
        n_prop += 1
    out.append("")
    # vocabulário controlado: categorias (nunca registos) tipadas pelo grupo semântico
    def individual(prefix, value, cls):
        out.append(f'<owl:NamedIndividual rdf:about="#{prefix}_{_slug(value)}">\n  <rdf:type rdf:resource="#{cls}"/>\n  <rdfs:label>{escape(value)}</rdfs:label>\n</owl:NamedIndividual>')
    for value in sorted(df["Lugar de origen"].unique()):
        individual("origen", value, ORIGIN_GROUP[value])
    for value in sorted(df["Equipo de ventilacion utilizado"].unique()):
        individual("equipo", value, "SemVentilacao" if value == "No ventilado" else "VentiladorMecanico")
    out.append("</rdf:RDF>")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return n_prop


def main(csv_path: str, out_dir: str | None = None):
    out_dir = Path(out_dir or Path(__file__).parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, meta = build_table(csv_path)
    arff, owl = out_dir / f"{RELATION}.arff", out_dir / f"{RELATION}.owl"
    write_arff(df, arff)
    n_prop = write_owl(df, meta, owl)
    print(f"ARFF: {arff}  ({len(df)} linhas × {df.shape[1] - 1} features + alvo '{TARGET}')")
    print(f"OWL : {owl}  ({len(CLASSES)} classes, {n_prop} propriedades, vocabulário controlado)")
    return df, meta


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(*sys.argv[1:3])
