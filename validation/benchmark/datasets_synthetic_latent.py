"""Dataset SINTÉTICO de estrutura latente conhecida (Manifest v2, bloco sintético 4001–4010): 9 features numéricas (4 escalas de uma latente G1 ligada ao alvo, 3 medidas de uma
latente G2 independente do alvo, 2 sem grupo), 300 linhas por semente; a ontologia correta (``ontologies/v2/synthetic_latent.owl``) declara os dois grupos verdadeiros.
O gerador depende da semente (cada semente = dados NOVOS), ao contrário dos datasets reais (onde a semente só baralha/parte). Só para controlo; nunca entra nos «≥ 6 datasets reais»."""
import numpy as np

NAMES = [f"x{i}" for i in range(9)]


def generate(seed: int, N: int = 300, noise: float = 1.2):
    r = np.random.RandomState(int(seed))
    z, w = r.randn(N), r.randn(N)
    m = lambda lat: lat + noise * r.randn(N)
    X = np.column_stack([np.clip(np.round(r.normal(58, 18, N)), 16, 95), 10 + 4 * m(z), 6 + 2.5 * m(z), 3 + 1.5 * m(z), 70 - 12 * m(z),
                         (r.rand(N) < 1 / (1 + np.exp(-(0.8 * z - 0.3)))).astype(float), 1.0 + 0.4 * m(w), 40 + 15 * m(w), 1500 - 300 * m(w)])
    y = (r.rand(N) < 1 / (1 + np.exp(-2.2 * (z - 0.55)))).astype(int)
    return X, y, list(NAMES), "outcome", ["negative", "positive"]


GROUPS = [None, "G1", "G1", "G1", "G1", None, "G2", "G2", "G2"]


def build_owl_text() -> str:
    xs = "http://www.w3.org/2001/XMLSchema#"
    props = []
    for name, g in zip(NAMES, GROUPS):
        dom = {"G1": "SeverityScale", "G2": "RenalFunction", None: "GeneralMeasurement"}[g]
        props.append(f'<owl:DatatypeProperty rdf:about="#has_{name}">\n  <rdfs:domain rdf:resource="#{dom}"/>\n  <rdfs:range rdf:resource="{xs}decimal"/>\n'
                     f'  <rdfs:label rdf:datatype="{xs}string">{name}</rdfs:label>\n</owl:DatatypeProperty>\n')
    classes = "".join(f'<owl:Class rdf:about="#{c}"><rdfs:subClassOf rdf:resource="http://www.w3.org/2002/07/owl#Thing"/>'
                      f'<rdfs:label rdf:datatype="{xs}string">{c}</rdfs:label></owl:Class>\n' for c in ("SeverityScale", "RenalFunction", "GeneralMeasurement"))
    return f'''<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:xsd="{xs}"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#"
         xml:base="http://example.org/trepan-benchmark/synthetic_latent"
         xmlns="http://example.org/trepan-benchmark/synthetic_latent#">

<owl:Ontology rdf:about="http://example.org/trepan-benchmark/synthetic_latent">
  <rdfs:comment rdf:datatype="{xs}string">TBox do gerador sintético de estrutura latente conhecida (zero instâncias; só a estrutura de grupos do gerador).</rdfs:comment>
</owl:Ontology>

{classes}
{"".join(props)}
</rdf:RDF>
'''


if __name__ == "__main__":
    import sys
    open(sys.argv[1], "w", encoding="utf-8").write(build_owl_text())
