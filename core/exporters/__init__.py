"""Exportação dos modelos treinados (só leitura): descrição em JSON, ficheiro Python autónomo e consulta SQL.

A descrição (``model_spec``) é a única fonte: o Python e o SQL são gerados a partir dela, e ``export_model`` confirma, antes de gravar, que
dão as mesmas previsões que o modelo treinado.
"""
from core.exporters.model_export import FORMATS, ExportMismatch, build_document, export_model, exportable_arms
from core.exporters.python_code import python_source
from core.exporters.spec import model_spec
from core.exporters.sql_code import sql_source

__all__ = ["FORMATS", "ExportMismatch", "build_document", "export_model", "exportable_arms", "model_spec", "python_source", "sql_source"]
