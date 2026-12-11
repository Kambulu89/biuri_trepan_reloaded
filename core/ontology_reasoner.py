"""Execução explícita de reasoner OWL DL e relatório lógico verificável.

O Owlready2 delega HermiT/Pellet a um processo Java.  Em Windows é comum o
Java estar instalado mas não constar do ``PATH``; por isso este módulo resolve
e configura o executável antes de chamar o reasoner.  A ausência do runtime é
reportada de forma estruturada e nunca é confundida com consistência lógica.
"""
from __future__ import annotations

import glob
import importlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Sequence


@dataclass
class ReasonerReport:
    executed: bool
    consistent: bool | None
    engine: str
    unsatisfiable_classes: List[str] = field(default_factory=list)
    inconsistent_classes: List[str] = field(default_factory=list)
    inferred_object_properties: bool = False
    error: str | None = None
    error_type: str | None = None
    java_executable: str | None = None
    user_message: str | None = None
    # Observabilidade (V9.3): distingue raciocínio explícito de inferido.
    reasoner_used: bool = False
    reasoning_mode: str = "explicit_axioms_only"
    fallback: str | None = None
    duration_seconds: float | None = None
    inferred_axioms_count: int = 0
    inferred_subclass_relations: List[List[str]] = field(default_factory=list)
    inferred_equivalences: List[List[str]] = field(default_factory=list)
    inferred_individual_types: List[List[str]] = field(default_factory=list)
    # Tipos de dados fora do mapa OWL 2 (p.ex. xsd:date) que o HermiT recusa: o raciocínio corre numa cópia onde passam a xsd:string (a ontologia original não é alterada)
    datatype_workaround: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_UNSUPPORTED_DT_RE = re.compile(r"The datatype '([^']+)' is not part of the OWL 2 datatype map")
_MAX_DATATYPE_RETRIES = 8


def _unsupported_datatypes(exc: BaseException) -> List[str]:
    """IRIs que o HermiT recusa por não pertencerem ao mapa de tipos de dados OWL 2 (vazio se o erro for outro)."""
    return _UNSUPPORTED_DT_RE.findall(str(exc))


def _clone_with_datatypes_as_string(ontology, datatype_iris: Sequence[str]):
    """Cópia da ontologia (World isolado) com os tipos ``datatype_iris`` substituídos por ``xsd:string`` (a forma lexical dos valores mantém-se).

    Só para o raciocínio: tipos como ``xsd:date`` não existem no mapa OWL 2, mas valores e ``rdfs:range`` com eles são válidos para a análise de
    consistência de classes/indivíduos. A ontologia original NÃO é modificada.
    """
    import owlready2

    xsd_string = "http://www.w3.org/2001/XMLSchema#string"
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "orig.owl")
        ontology.save(file=src, format="rdfxml")
        text = Path(src).read_text(encoding="utf-8")
        for iri in datatype_iris:
            text = text.replace(f'"{iri}"', f'"{xsd_string}"')
        dst = os.path.join(tmp, "reasoning_copy.owl")
        Path(dst).write_text(text, encoding="utf-8")
        world = owlready2.World()
        # Caminho simples (como em core/owl_runtime.py): no Windows, o owlready2 converte um URI file:///C:/... em "/C:/...", inválido.
        clone = world.get_ontology(str(Path(dst).resolve())).load()
        clone._biuri_world_keepalive = world
    return clone


def _hierarchy_snapshot(ontology) -> Dict[str, set]:
    """Axiomas de classes/indivíduos visíveis antes/depois do reasoner."""
    snapshot: Dict[str, set] = {"subclass": set(), "equivalent": set(), "types": set()}
    try:
        classes = list(ontology.classes())
    except Exception:
        classes = []
    class_set = set(classes)
    for cls in classes:
        name = getattr(cls, "name", str(cls))
        for parent in getattr(cls, "is_a", []) or []:
            if parent in class_set:
                snapshot["subclass"].add((name, getattr(parent, "name", str(parent))))
        for other in getattr(cls, "equivalent_to", []) or []:
            if other in class_set:
                snapshot["equivalent"].add(tuple(sorted((name, getattr(other, "name", str(other))))))
    try:
        individuals = list(ontology.individuals())
    except Exception:
        individuals = []
    for individual in individuals:
        for typ in getattr(individual, "is_a", []) or []:
            if typ in class_set:
                snapshot["types"].add((getattr(individual, "name", str(individual)), getattr(typ, "name", str(typ))))
    return snapshot


def _inferred_since(before: Dict[str, set], after: Dict[str, set], limit: int = 200) -> Dict[str, Any]:
    new = {key: sorted(after[key] - before[key]) for key in before}
    return {
        "inferred_axioms_count": sum(len(values) for values in new.values()),
        "inferred_subclass_relations": [list(pair) for pair in new["subclass"][:limit]],
        "inferred_equivalences": [list(pair) for pair in new["equivalent"][:limit]],
        "inferred_individual_types": [list(pair) for pair in new["types"][:limit]],
    }


def _class_names(values) -> List[str]:
    names = []
    for value in values or []:
        name = getattr(value, "name", None) or str(value)
        if name not in ("Nothing", "owl.Nothing"):
            names.append(name)
    return sorted(set(names))


def _valid_java_candidate(value: str | os.PathLike[str] | None) -> str | None:
    """Devolve um caminho absoluto apenas quando o candidato é um ficheiro."""
    if not value:
        return None
    try:
        candidate = Path(os.path.expandvars(os.path.expanduser(str(value))))
        if candidate.is_file():
            return str(candidate.resolve())
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def find_java_executable(
    *,
    environ: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    platform_name: str | None = None,
    owlready_java_exe: str | None = None,
    extra_candidates: Sequence[str | os.PathLike[str]] = (),
) -> str | None:
    """Localiza Java de forma portável, incluindo instalações comuns Windows.

    A ordem é deliberada: configuração explícita, ``JAVA_HOME``/``JRE_HOME``,
    configuração atual do Owlready2, ``PATH`` e, por fim, diretórios usuais.
    A função é separada para permitir testes sem depender de Java instalado.
    """
    env = os.environ if environ is None else environ
    platform_id = os.name if platform_name is None else platform_name
    executable_name = "java.exe" if platform_id == "nt" else "java"

    candidates: list[str | os.PathLike[str]] = []
    for key in ("OWLREADY2_JAVA_EXE", "JAVA_EXE"):
        if env.get(key):
            candidates.append(env[key])
    for key in ("JAVA_HOME", "JRE_HOME"):
        if env.get(key):
            candidates.append(Path(env[key]) / "bin" / executable_name)
    candidates.extend(extra_candidates)

    if owlready_java_exe:
        owlready_path = _valid_java_candidate(owlready_java_exe)
        if owlready_path:
            return owlready_path
        try:
            resolved = which(str(owlready_java_exe))
        except (OSError, TypeError, ValueError):
            resolved = None
        if resolved:
            candidates.append(resolved)

    for command in (executable_name, "java"):
        try:
            resolved = which(command)
        except (OSError, TypeError, ValueError):
            resolved = None
        if resolved:
            candidates.append(resolved)

    if platform_id == "nt":
        install_roots = []
        for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            if env.get(key):
                install_roots.append(Path(env[key]))
        patterns = (
            ("Java", "*", "bin", "java.exe"),
            ("Eclipse Adoptium", "*", "bin", "java.exe"),
            ("Microsoft", "jdk-*", "bin", "java.exe"),
            ("Amazon Corretto", "*", "bin", "java.exe"),
            ("BellSoft", "*", "bin", "java.exe"),
        )
        for root in install_roots:
            for parts in patterns:
                candidates.extend(
                    sorted(glob.glob(str(root.joinpath(*parts))), reverse=True)
                )

    seen: set[str] = set()
    for candidate in candidates:
        normalized = os.path.normcase(os.path.abspath(str(candidate)))
        if normalized in seen:
            continue
        seen.add(normalized)
        valid = _valid_java_candidate(candidate)
        if valid:
            return valid
    return None


def _configure_owlready_java(owlready2_module) -> str | None:
    """Configura tanto o namespace público como o módulo interno reasoning."""
    reasoning_module = getattr(owlready2_module, "reasoning", None)
    if reasoning_module is None:
        try:
            reasoning_module = importlib.import_module(
                f"{owlready2_module.__name__}.reasoning"
            )
        except (ImportError, AttributeError):
            reasoning_module = None
    current = getattr(reasoning_module, "JAVA_EXE", None)
    if current is None:
        current = getattr(owlready2_module, "JAVA_EXE", None)
    java_executable = find_java_executable(owlready_java_exe=current)
    if java_executable:
        setattr(owlready2_module, "JAVA_EXE", java_executable)
        if reasoning_module is not None:
            setattr(reasoning_module, "JAVA_EXE", java_executable)
    return java_executable


def java_required_message() -> str:
    """Mensagem acionável para a GUI sem expor o traceback do subprocesso."""
    return (
        "Java não foi encontrado. Instale um JRE/JDK de 64 bits (recomendado: "
        "Java 17), defina JAVA_HOME ou OWLREADY2_JAVA_EXE e reinicie o BIURI. "
        "A ontologia não foi ativada porque a consistência OWL DL não pôde ser "
        "demonstrada; o ARFF pode continuar a ser usado sem enriquecimento OWL."
    )


def explain_inconsistency(ontology, max_items: int = 5) -> List[str]:
    """Causas prováveis (verificáveis) de uma ontologia INCONSISTENTE para OWL 2 DL, genéricas e sem depender do dataset.

    1. Literais com marca de língua (``xml:lang``) em propriedades de dados cujo ``rdfs:range`` é ``xsd:string``: em OWL 2 um literal
       com língua é ``rdf:langString`` e NÃO pertence a ``xsd:string`` → o reasoner declara a ontologia inconsistente.
    2. ``owl:imports`` de ontologias que não foram carregadas (podem faltar axiomas/ligação à Internet).
    """
    findings: List[str] = []
    try:
        from owlready2 import locstr
        counts: Dict[str, int] = {}
        for prop in list(ontology.data_properties()):
            if str not in (getattr(prop, "range", None) or []):
                continue
            n = sum(1 for _s, v in prop.get_relations() if isinstance(v, locstr))
            if n:
                counts[getattr(prop, "name", str(prop))] = n
        for name, n in sorted(counts.items(), key=lambda kv: -kv[1])[:max_items]:
            findings.append(f"{n} literal(ais) com xml:lang em «{name}» (range xsd:string)")
        if len(counts) > max_items:
            findings.append(f"... e mais {len(counts) - max_items} propriedade(s) na mesma situação")
    except Exception:
        pass
    try:
        imported = [str(getattr(o, "base_iri", o)) for o in (getattr(ontology, "imported_ontologies", []) or [])]
        if imported:
            findings.append("importa outras ontologias: " + ", ".join(imported[:3]))
    except Exception:
        pass
    return findings


def inconsistency_message(ontology) -> str:
    causes = explain_inconsistency(ontology)
    msg = ("A ontologia é LOGICAMENTE INCONSISTENTE para o reasoner OWL DL (não é falta de memória nem de Java) e por isso não foi ativada.")
    if causes:
        msg += "\n\nCausas prováveis:\n- " + "\n- ".join(causes)
        if any("xml:lang" in c for c in causes):
            msg += ("\n\nCorreção: em OWL 2 um literal com língua (xml:lang) não é xsd:string. Remova o xml:lang desses valores "
                    "(ex.: scripts/owl_fix_langstring.py gera uma cópia corrigida) ou declare o range como rdf:langString.")
    return msg


def run_owl_reasoner(
    ontology,
    *,
    engine: str = "hermit",
    infer_property_values: bool = True,
    debug: int = 0,
) -> Dict[str, Any]:
    """Executa HermiT/Pellet fornecido pelo Owlready2.

    Falhas de Java ou do reasoner não são convertidas em sucesso estrutural: o
    relatório fica ``executed=False`` e o quality gate deve rejeitar a OWL.
    """
    if ontology is None:
        return ReasonerReport(
            False,
            None,
            engine,
            error="Ontologia ausente.",
            error_type="ontology_missing",
        ).to_dict()
    requested = str(engine or "hermit").strip().lower()
    if requested not in {"hermit", "pellet"}:
        return ReasonerReport(
            executed=False,
            consistent=None,
            engine=requested,
            error="ValueError: Reasoner deve ser 'hermit' ou 'pellet'.",
            error_type="invalid_engine",
            user_message="Selecione o reasoner HermiT ou Pellet.",
        ).to_dict()
    try:
        import owlready2

        java_executable = _configure_owlready_java(owlready2)
        if not java_executable:
            message = java_required_message()
            return ReasonerReport(
                executed=False,
                consistent=None,
                engine=requested,
                inferred_object_properties=False,
                error="FileNotFoundError: executável Java não localizado.",
                error_type="java_not_found",
                java_executable=None,
                user_message=message,
                fallback="explicit_axioms_only",
            ).to_dict()

        from owlready2 import Nothing, sync_reasoner, sync_reasoner_pellet

        def _call(target):
            if requested == "pellet":
                sync_reasoner_pellet(
                    [target],
                    infer_property_values=infer_property_values,
                    infer_data_property_values=False,
                    debug=debug,
                )
            elif requested == "hermit":
                sync_reasoner(
                    [target],
                    infer_property_values=infer_property_values,
                    debug=debug,
                )

        target, workaround = ontology, []
        before = _hierarchy_snapshot(target)
        started = time.perf_counter()
        for _attempt in range(_MAX_DATATYPE_RETRIES + 1):
            try:
                _call(target)
                break
            except Exception as exc:
                bad = [i for i in _unsupported_datatypes(exc) if i not in workaround]
                if not bad or _attempt >= _MAX_DATATYPE_RETRIES:
                    raise
                workaround += bad
                target = _clone_with_datatypes_as_string(ontology, workaround)
                before = _hierarchy_snapshot(target)
        ontology_checked = target
        duration = time.perf_counter() - started
        inferred = _inferred_since(before, _hierarchy_snapshot(ontology_checked))
        inconsistent = []
        try:
            inconsistent = list(ontology_checked.world.inconsistent_classes())
        except Exception:
            try:
                inconsistent = list(ontology_checked.inconsistent_classes())
            except Exception:
                inconsistent = []
        unsatisfiable = []
        try:
            for cls in ontology_checked.classes():
                if cls is Nothing:
                    continue
                if Nothing in getattr(cls, "equivalent_to", []):
                    unsatisfiable.append(cls)
                elif Nothing in getattr(cls, "ancestors", lambda: set())():
                    unsatisfiable.append(cls)
        except Exception:
            pass
        inconsistent_names = _class_names(inconsistent)
        unsat_names = _class_names(unsatisfiable)
        consistent = not inconsistent_names and not unsat_names
        return ReasonerReport(
            executed=True,
            consistent=consistent,
            engine=requested,
            unsatisfiable_classes=unsat_names,
            inconsistent_classes=inconsistent_names,
            inferred_object_properties=bool(infer_property_values),
            java_executable=java_executable,
            reasoner_used=True,
            reasoning_mode="inferred",
            datatype_workaround=list(workaround),
            duration_seconds=float(duration),
            **inferred,
        ).to_dict()
    except Exception as exc:
        is_missing_java = isinstance(exc, FileNotFoundError)
        is_inconsistent = type(exc).__name__ == "OwlReadyInconsistentOntologyError"
        return ReasonerReport(
            executed=False,
            consistent=None,
            engine=requested,
            inferred_object_properties=False,
            error=f"{type(exc).__name__}: {exc}",
            error_type="java_not_found" if is_missing_java else "reasoner_failed",
            java_executable=locals().get("java_executable"),
            fallback="explicit_axioms_only",
            user_message=java_required_message() if is_missing_java else (
                inconsistency_message(ontology) if is_inconsistent else
                "O reasoner OWL DL falhou. A ontologia não foi ativada; "
                "verifique a sintaxe OWL, a memória disponível e a instalação Java."
            ),
        ).to_dict()
