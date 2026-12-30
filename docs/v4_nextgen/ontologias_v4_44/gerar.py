"""Gera as 12 OWL da 4.4 (família S) a partir de ``conceitos.csv`` e ``atributos.csv``. Só escreve o que está nas folhas; não lê dados.

    python docs/v4_nextgen/ontologias_v4_44/gerar.py
"""
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
XSD = "http://www.w3.org/2001/XMLSchema#"
RANGES = {"numeric": "decimal", "binary": "string", "nominal": "string", "ordinal": "string"}


def words(name):
    return "".join(" " + c.lower() if c.isupper() else c for c in name).strip()


def text(tag, value):
    return f'  <{tag} rdf:datatype="{XSD}string">{escape(value)}</{tag}>'


def build(dataset, concepts, attributes, kinds):
    base = f"http://example.org/trepan-confirm/{dataset}"
    out = ['<?xml version="1.0"?>', '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"', '         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"',
           '         xmlns:owl="http://www.w3.org/2002/07/owl#"', '         xmlns:skos="http://www.w3.org/2004/02/skos/core#"', '         xmlns:dcterms="http://purl.org/dc/terms/"',
           f'         xml:base="{base}"', f'         xmlns="{base}#">', "", f'<owl:Ontology rdf:about="{base}">',
           text("rdfs:comment", "TBox de domínio escrita só a partir da documentação publicada. Sem instâncias, valores do alvo, limiares ou resultados de modelos."),
           "</owl:Ontology>", "", '<owl:AnnotationProperty rdf:about="http://purl.org/dc/terms/source"/>', '<owl:AnnotationProperty rdf:about="http://www.w3.org/2004/02/skos/core#altLabel"/>', ""]
    known = {c["conceito"] for c in concepts}
    for root in sorted({c["conceito_pai"] for c in concepts} - known):
        out += [f'<owl:Class rdf:about="#{root}">', text("rdfs:label", words(root)), "</owl:Class>", ""]
    for c in concepts:
        out += [f'<owl:Class rdf:about="#{c["conceito"]}">', f'  <rdfs:subClassOf rdf:resource="#{c["conceito_pai"]}"/>', text("rdfs:label", words(c["conceito"])),
                text("rdfs:comment", c["evidencia"]), text("dcterms:source", c["fonte"]), "</owl:Class>", ""]
    for a in attributes:
        out += [f'<owl:DatatypeProperty rdf:about={quoteattr("#has_" + a["atributo"])}>', f'  <rdfs:domain rdf:resource="#{a["conceito"]}"/>',
                f'  <rdfs:range rdf:resource="{XSD}{RANGES[kinds[a["atributo"]]]}"/>', text("rdfs:label", a["atributo"])]
        if a["nome_publicado"] != a["atributo"]:
            out.append(text("skos:altLabel", a["nome_publicado"]))
        out += [text("rdfs:comment", a["definicao_publicada"]), text("dcterms:source", a["fonte"]), "</owl:DatatypeProperty>", ""]
    return "\n".join(out + ["</rdf:RDF>", ""])


def main():
    read = lambda name: list(csv.DictReader((HERE / name).open(encoding="utf-8")))
    concepts, attributes = read("conceitos.csv"), read("atributos.csv")
    for d in dict.fromkeys(a["dataset"] for a in attributes):
        meta = json.loads((ROOT / "data" / "confirm" / d / "dictionary.json").read_text(encoding="utf-8"))
        body = build(d, [c for c in concepts if c["dataset"] == d], [a for a in attributes if a["dataset"] == d], {f["name"]: f["kind"] for f in meta["features"]})
        (ROOT / "validation" / "benchmark" / "ontologies" / f"{d}.owl").write_text(body, encoding="utf-8", newline="\n")
        print(d)


if __name__ == "__main__":
    main()
