"""Guardar e abrir sessões ``.biuri`` (``core/session_file.py``). Abrir repõe os dados e o resultado sem treinar."""
from __future__ import annotations

import os
from typing import Any, Dict

from PyQt6.QtWidgets import QFileDialog, QMessageBox

from core.session_file import load_session, save_session
from gui.i18n import T, translate_text
from gui.session_results import results_kind
from gui.strings import tr


class _NoDialog:
    def close(self) -> None:
        pass


class SessionMixin:
    def _session_state(self) -> Dict[str, Any]:
        return {"mode": self._get_execution_mode().value, "original_data": tuple(self.original_data), "meta": dict(self.arff_meta or {}),
                "features": list(self._get_original_feature_names()), "dropped_rows": list(getattr(self, "dropped_missing_target_rows", None) or []),
                "ontology_file": os.path.basename(str(getattr(self, "loaded_ontology_path", None) or ""))}

    def save_session_action(self) -> None:
        if not self._require_current_models(T("guardar a sessão")) or self._warn_if_busy(T("guardar a sessão")):
            return
        if getattr(self, "as_trepan_outcome", None) is None and results_kind(self):
            QMessageBox.information(self, tr("session.save_title"), tr("action.disabled.outcome_modes_only"))
            return
        if getattr(self, "as_trepan_outcome", None) is None:
            QMessageBox.information(self, tr("session.save_title"), tr("export.no_tree"))
            return
        name = os.path.splitext(str((self.arff_meta or {}).get("file_name") or "sessao"))[0]
        path, _ = QFileDialog.getSaveFileName(self, tr("session.save_title"), f"{name}.biuri", tr("session.filter"))
        if not path:
            return
        if not path.lower().endswith(".biuri"):
            path += ".biuri"
        try:
            save_session(path, self.as_trepan_outcome, self._session_state())
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, tr("session.save_title"), translate_text(exc))
            return
        self._set_status(tr("session.saved", path=path))

    def open_session_action(self) -> None:
        if self._warn_if_busy(T("abrir uma sessão")):
            return
        path, _ = QFileDialog.getOpenFileName(self, tr("session.open_title"), "", tr("session.filter"))
        if not path:
            return
        try:
            outcome, state = load_session(path)
            self._check_session_state(state)
        except Exception as exc:  # noqa: BLE001 - o que está aberto não muda se o ficheiro não servir
            QMessageBox.critical(self, tr("session.open_title"), translate_text(exc))
            return
        self._restore_session(path, outcome, state)

    def _check_session_state(self, state: Dict[str, Any]) -> None:
        X, y = state["original_data"]
        if self.execution_mode_combo.findData(state["mode"]) < 0 or X.ndim != 2 or X.shape != (len(y), len(state["features"])) or \
                not isinstance(state["meta"], dict):
            raise ValueError(T("Os dados da sessão não são coerentes."))

    def _restore_session(self, path: str, outcome, state: Dict[str, Any]) -> None:
        self.execution_mode_combo.setCurrentIndex(self.execution_mode_combo.findData(state["mode"]))
        self._discard_trained_artifacts()
        self._clear_loaded_ontology()
        self.clarity_trail.reset()
        self.original_data = self.current_data = tuple(state["original_data"])
        self.arff_meta, self.feature_names_original = dict(state["meta"]), list(state["features"])
        self.dropped_missing_target_rows = list(state["dropped_rows"])
        self.X_encoded_aug = self.y_encoded_aug = None
        schema = self.arff_meta.get("dataset_schema")
        if schema:
            from core.dataset_schema import DatasetSchema
            self.dataset_schema = DatasetSchema.from_dict(schema)
        trainer = self.trepan.mlp_trainer
        trainer.set_metadata(self.arff_meta.get("file_name"), self.feature_names_original, self.arff_meta.get("target"),
                             list(self.arff_meta.get("classes") or []), len(self.original_data[1]))
        if getattr(trainer, "arff_meta", None) is not None:
            trainer.arff_meta.update({k: v for k, v in self.arff_meta.items() if k not in trainer.arff_meta})
        self._select_session_options(outcome)
        self._update_metrics_visualizer_data()
        self._on_dataset_loaded(path)
        self._unlock_clarity("datos")
        self._training_started_for_current_state()
        self._on_as_trepan_finished({"outcome": outcome}, _NoDialog())
        name = state.get("ontology_file")
        self._set_status(tr("session.opened", path=path) + (" " + tr("session.reload_owl", name=name) if name else ""))

    def _select_session_options(self, outcome) -> None:
        """As opções mostradas passam a ser as do resultado aberto."""
        at = self.oracle_builder_combo.findData(outcome.oracle)
        if at >= 0:
            self.oracle_builder_combo.setCurrentIndex(at)
        options = getattr(outcome, "options", None)
        if options is not None:
            for flag, box in self.v4_checkboxes.items():
                box.setChecked(bool(getattr(options, flag)))
            self.semantic_enrichment_checkbox.setChecked(bool(options.semantic_enrichment))


__all__ = ["SessionMixin"]
