from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
    QTableWidget, QTableWidgetItem, QScrollArea, QFrame,
    QDialog, QDialogButtonBox, QGroupBox, QSplitter, QApplication, QFileDialog, QMessageBox
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont, QPalette, QColor, QPainter, QPen, QBrush
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from core.metrics_view_model import claim_banner

from gui.i18n import T


def _pct(value):
    """Percentagem para apresentação; None (métrica não calculada) aparece como N/D."""
    return "N/D" if value is None else f"{float(value):.1f}%"


def display_model_name(name):
    """Rótulo mostrado ao utilizador (apenas visual): «C4.5-Nativo» aparece como «C4.5». As chaves internas dos dados não mudam."""
    return str(name).replace('C4.5-Nativo', 'C4.5').replace(' (v4)', '\n(v4)')


def chart_model_name(name):
    """Rótulo no gráfico de comparação: as variantes do Reloaded partilham uma só barra, «Trepan-Reloaded»."""
    return 'Trepan-Reloaded' if str(name).startswith('Trepan-Reloaded') else display_model_name(name)


class MetricsVisualizer(QWidget):
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.models_data = {}
        self.comparison_results = {}
        
        self.setup_ui()

    def setup_ui(self):
        
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)
        
        title = QLabel(T("📊 Painel de métricas comparativas"))
        title.setFont(QFont("Arial", 20, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color: #2c5aa0; margin: 10px;")
        layout.addWidget(title)
        
        action_layout = QHBoxLayout()
        
        compare_btn = QPushButton(T("📈 Comparar Modelos"))
        compare_btn.setStyleSheet("background-color: #2ecc71; color: white; font-weight: bold; padding: 10px;")
        compare_btn.clicked.connect(self._show_comparison_chart)
        
        dashboard_btn = QPushButton(T("📋 Painel resumido"))
        dashboard_btn.setStyleSheet("background-color: #9b59b6; color: white; font-weight: bold; padding: 10px;")
        dashboard_btn.clicked.connect(self._show_dashboard_summary)
        
        data_viz_btn = QPushButton(T("📊 Visualizar dados"))
        data_viz_btn.setStyleSheet("background-color: #e67e22; color: white; font-weight: bold; padding: 10px;")
        data_viz_btn.clicked.connect(self._show_data_distribution)
        
        action_layout.addWidget(compare_btn)
        action_layout.addWidget(dashboard_btn)
        action_layout.addWidget(data_viz_btn)
        
        layout.addLayout(action_layout)
        
        self.content_area = QScrollArea()
        self.content_area.setWidgetResizable(True)
        self.content_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        self.content_widget = QWidget()
        self.content_layout = QVBoxLayout()
        self.content_layout.setSpacing(15)
        
        self.content_widget.setLayout(self.content_layout)
        self.content_area.setWidget(self.content_widget)
        
        layout.addWidget(self.content_area)
        
        self.setLayout(layout)
        
    def clear_model_data(self):
        self.models_data = {}

    def add_model_data(self, model_name, precision, fidelity, accuracy=None, sample_size=None,
                       balanced_accuracy=None, macro_f1=None, oracle=None,
                       feature_space=None, canonical=True,
                       fidelity_to_active_oracle=None,
                       fidelity_to_mlp_original=None, fidelity_kind='oracle'):
        # fidelity_kind: 'oracle' | 'agreement' (C4.5 vs MLP, diagnóstico) | None (sem Oracle)
        self.models_data[model_name] = {
            'fidelity_kind': fidelity_kind,
            'precision': precision,
            'fidelity': fidelity,
            'accuracy': accuracy,
            'sample_size': sample_size,
            'balanced_accuracy': balanced_accuracy,
            'macro_f1': macro_f1,
            'oracle': oracle,
            'feature_space': feature_space,
            'canonical': bool(canonical),
            'fidelity_to_active_oracle': fidelity_to_active_oracle,
            'fidelity_to_mlp_original': fidelity_to_mlp_original,
        }

    def set_comparison_results(self, results):
        self.comparison_results = results or {}
        
    def _fit_dialog_to_screen(self, dialog, preferred_width=900, preferred_height=680):
        """Ajusta e centra o diálogo na área útil do ecrã (exclui a barra de tarefas)."""
        margin = 24
        screen = QApplication.primaryScreen()
        if screen:
            available = screen.availableGeometry()
            width = min(preferred_width, available.width() - margin)
            height = min(preferred_height, available.height() - margin)
            dialog.setMinimumSize(min(width, 480), min(height, 360)); dialog.resize(width, height)
            x = available.x() + max(0, (available.width() - width) // 2)
            y = available.y() + max(0, (available.height() - height) // 2)
            dialog.move(x, y)
            return width, height
        dialog.setMinimumSize(480, 360); dialog.resize(preferred_width, preferred_height)
        return preferred_width, preferred_height

    def _c45_gate_summary_text(self):
        """Resumo do objetivo C4.5 sem ocultar/alterar qualquer métrica."""
        gate = (self.comparison_results or {}).get('c45_baseline_gate') or {}
        if gate.get('available'):
            parts = []
            for key, label in (
                ('trepan_original', 'TREPAN Original'),
                ('trepan_reloaded', 'TREPAN Reloaded'),
            ):
                item = gate.get(key) or {}
                if not item:
                    continue
                delta = (item.get('deltas') or {}).get('precision_macro')
                status = T('ATINGIU O BASELINE') if item.get('accepted') else T('ABAIXO DO BASELINE')
                delta_txt = '' if delta is None else T(" ({0:+.1f} pp em Precision)", float(delta) * 100)
                parts.append(f"{label}: {status}{delta_txt}")
            if parts:
                return (
                    T("Gate C4.5 (baseline supervisionado; não é oráculo): ")
                    + "  |  ".join(parts)
                    + T(". Os valores são reportados sem ajuste artificial.")
                )

        # Fallback visual quando a estrutura de auditoria não estiver disponível.
        def find_value(fragment):
            norm = lambda value: str(value).lower().replace(' ', '').replace('-', '').replace('/', '')
            for name, data in self.models_data.items():
                if norm(fragment) in norm(name):
                    return float(data.get('precision', 0.0))
            return None

        c45 = find_value('C4.5-Nativo')
        if c45 is None:
            return T('Gate C4.5 indisponível nesta execução.')
        parts = []
        for label in ('Trepan-Original', 'Trepan-Reloaded'):
            value = find_value(label)
            if value is None:
                continue
            delta = value - c45
            status = T('ATINGIU O BASELINE') if delta >= -1e-9 else T('ABAIXO DO BASELINE')
            parts.append(T("{0}: {1} ({2:+.1f} pp em Precision)", label, status, delta))
        return (
            T("Gate C4.5 (baseline supervisionado; não é oráculo): ")
            + ('  |  '.join(parts) if parts else T('sem TREPAN comparável'))
            + T('. Os valores são reportados sem ajuste artificial.')
        )

    def _show_comparison_chart(self):
        if not self.models_data:
            self._show_no_data_message()
            return
        
        dialog = QDialog(self)
        dialog.setWindowTitle(T("Comparación de Modelos"))
        dialog.setModal(True)
        dialog_width, dialog_height = self._fit_dialog_to_screen(dialog)
        
        layout = QVBoxLayout()
        
        title = QLabel(T("📈 Comparación de Modelos"))
        title.setFont(QFont("Arial", 18, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        chart_width = max(400, dialog_width - 30)
        chart_height = max(300, dialog_height - 120)
        figsize = (chart_width / 100, chart_height / 100)
        chart_widget = self._create_bar_chart(figsize=figsize)
        layout.addWidget(chart_widget)
        
        download_btn = QPushButton(T("💾 Descarregar imagem"))
        download_btn.setToolTip(T("Guardar este gráfico de comparação como imagem (PNG, JPG, SVG ou PDF)"))
        download_btn.clicked.connect(lambda: self._download_chart_image(chart_widget, dialog))
        layout.addWidget(download_btn)

        close_btn = QPushButton(T("Fechar"))
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn)
        
        dialog.setLayout(layout)
        dialog.exec()

    def _download_chart_image(self, chart_widget, parent=None):
        """Guarda EXATAMENTE a figura mostrada (só exporta; não recalcula nem altera métricas)."""
        figure = getattr(chart_widget, 'figure', None)
        if figure is None:
            QMessageBox.warning(parent or self, T("Descarregar imagem"), T("Não há gráfico para guardar."))
            return None
        path, selected = QFileDialog.getSaveFileName(
            parent or self, T("Guardar imagem da comparação de modelos"), "comparacao_modelos.png",
            T("PNG (*.png);;JPEG (*.jpg *.jpeg);;SVG (*.svg);;PDF (*.pdf)"))
        if not path:
            return None
        import os
        if not os.path.splitext(path)[1]:
            path += {'JPEG': '.jpg', 'SVG': '.svg', 'PDF': '.pdf'}.get((selected or '').split(' ')[0], '.png')
        try:
            figure.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
        except Exception as exc:
            QMessageBox.warning(parent or self, T("Descarregar imagem"), T("Não foi possível guardar a imagem:\n{0}", exc))
            return None
        QMessageBox.information(parent or self, T("Descarregar imagem"), T("Imagem guardada em:\n{0}", path))
        return path
        
    def _create_bar_chart(self, figsize=(9, 6)):
        print("[DIAG] Gráfico de barras — dados em self.models_data:")
        for name, data in self.models_data.items():
            print(
                f"  {name}: Precision={data['precision']:.1f}%, "
                f"Exatidão(auditoria)={float(data.get('accuracy') or 0):.1f}%, "
                f"Fidelity={T('n/a (sem Oracle)') if data.get('fidelity_kind', 'oracle') is None else format(data['fidelity'], '.1f') + '%'}"
            )

        # O MLP Ontológico não entra neste gráfico (pedido do projeto): a comparação mostra o MLP Original (oráculo de
        # referência), o C4.5 e os dois TREPAN. Os dados do MLP Ontológico continuam em models_data e nos cartões.
        precision_order = [
            'MLP Original',
            'C4.5-Nativo',
            'Trepan-Original',
            'Trepan-Reloaded',
            'O_soft+LL',        # só no modo AS-TREPAN v3.4.2 (experimental)
            'AS-TREPAN',
        ]
        precision_colors = {
            'MLP Original': '#000000',
            'Trepan-Original': '#808080',
            'C4.5-Nativo': '#FFFFFF',
            'Trepan-Reloaded': '#FFFF00',
            'O_soft+LL': '#9DC3E6',
            'AS-TREPAN': '#F4A261',
        }
        
        precision_models = []
        precision_values = []
        precision_colors_list = []
        
        for model_name in precision_order:
            matching_keys = [key for key in self.models_data.keys() 
                           if model_name.lower().replace(' ', '').replace('-', '').replace('/', '') in 
                              key.lower().replace(' ', '').replace('-', '').replace('/', '')]
            if matching_keys:
                # Uma só barra para o Reloaded (pedido do projeto), por regra fixa e nunca pelo melhor valor: se a opção
                # ontológica correu, é «… + OWL» (o nome mais longo); senão, é a base. O resumo textual mostra as duas.
                key = max(matching_keys, key=len)
                precision_models.append(key)
                # Pedido do projeto: a comparação principal apresenta Precision,
                # nunca Accuracy disfarçada de Precisão.
                precision_values.append(self.models_data[key]['precision'])
                for ordered_name in ([key] if key in precision_colors else precision_order):
                    if ordered_name.lower().replace(' ', '').replace('-', '').replace('/', '') in key.lower().replace(' ', '').replace('-', '').replace('/', ''):
                        precision_colors_list.append(precision_colors.get(ordered_name, '#808080'))
                        break
                else:
                    precision_colors_list.append('#808080')
        
        fidelity_models = []
        fidelity_values = []
        fidelity_colors = []
        
        fidelity_order = ['Trepan-Original', 'Trepan-Reloaded', 'O_soft+LL', 'AS-TREPAN']
        fidelity_color_map = {
            'Trepan-Original': '#808080',
            'Trepan-Reloaded': '#FFFF00',
            'O_soft+LL': '#9DC3E6',
            'AS-TREPAN': '#F4A261',
        }
        
        for model_name in fidelity_order:
            matching_keys = [key for key in self.models_data.keys() 
                           if model_name.lower().replace(' ', '').replace('-', '').replace('/', '') in 
                              key.lower().replace(' ', '').replace('-', '').replace('/', '')]
            if matching_keys:
                key = max(matching_keys, key=len)      # a mesma variante do painel de cima
                fidelity_models.append(key)
                # Comparação visual controlada: ambos os TREPAN usam a mesma
                # referência (MLP Original). A fidelidade ao oráculo ativo fica
                # visível no cartão do modelo, mas não é misturada neste gráfico.
                controlled = self.models_data[key].get('fidelity_to_mlp_original')
                fidelity_values.append(
                    self.models_data[key]['fidelity'] if controlled is None else controlled
                )
                for ordered_name in ([key] if key in fidelity_color_map else fidelity_order):
                    if ordered_name.lower().replace(' ', '').replace('-', '').replace('/', '') in key.lower().replace(' ', '').replace('-', '').replace('/', ''):
                        fidelity_colors.append(fidelity_color_map.get(ordered_name, '#808080'))
                        break
                else:
                    fidelity_colors.append('#808080')
        
        fig = Figure(figsize=figsize)
        
        bar_width = 0.8
        
        ax1 = fig.add_subplot(2, 1, 1)
        if precision_models:
            x_pos1 = np.arange(len(precision_models))
            bars1 = ax1.bar(x_pos1, precision_values, width=bar_width, color=precision_colors_list, 
                           edgecolor='black', linewidth=1.5)
            ax1.set_title('Precision', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Precision (%)')
            ax1.set_ylim(0, 110)
            ax1.set_facecolor('#F5F5F5')
            ax1.set_xticks(x_pos1)
            ax1.set_xticklabels([chart_model_name(n) for n in precision_models], rotation=0, ha='center')
            
            # C4.5 é mostrado como baseline real, nunca como oráculo. A linha
            # permite ver imediatamente se os TREPAN atingiram o objetivo sem
            # alterar as percentagens observadas.
            c45_value = None
            for model_name, value in zip(precision_models, precision_values):
                if 'c4.5' in model_name.lower():
                    c45_value = float(value)
                    break
            if c45_value is not None:
                ax1.axhline(c45_value, linestyle='--', linewidth=1.2, color='black', alpha=0.65)

            for model_name, bar, value in zip(precision_models, bars1, precision_values):
                height = bar.get_height()
                label = f'{value:.1f}%'
                ax1.text(
                    bar.get_x() + bar.get_width()/2., height + 1, label,
                    ha='center', va='bottom', fontweight='bold', color='black', fontsize=9
                )
        
        # Só dois painéis (pedido do projeto): Balanced Accuracy e Macro-F1 ficam no resumo textual e nos cartões.
        ax2 = fig.add_subplot(2, 1, 2)
        if fidelity_models:
            # Mantém os TREPAN alinhados com as respetivas posições no gráfico
            # superior, deixando explícito que MLP e C4.5 não têm barras de
            # fidelidade neste painel.
            if precision_models:
                normalize = lambda name: name.lower().replace(' ', '').replace('-', '').replace('/', '')
                precision_positions = {
                    normalize(name): index for index, name in enumerate(precision_models)
                }
                x_pos2 = [
                    precision_positions.get(normalize(name), index)
                    for index, name in enumerate(fidelity_models)
                ]
            else:
                x_pos2 = list(np.arange(len(fidelity_models)))
            fidelity_values_ordered = fidelity_values
            fidelity_colors_ordered = fidelity_colors
            fidelity_labels = fidelity_models
            
            bars2 = ax2.bar(x_pos2, fidelity_values_ordered, width=bar_width, color=fidelity_colors_ordered, 
                           edgecolor='black', linewidth=1.5)
            ax2.set_title(T('Fidelidad'), fontsize=14, fontweight='bold')
            ax2.set_ylabel(T('Fidelidad (%)'))
            ax2.set_ylim(0, 110)
            ax2.set_facecolor('#F5F5F5')
            
            if precision_models:
                ax2.set_xlim(ax1.get_xlim())
            
            ax2.set_xticks(x_pos2)
            ax2.set_xticklabels([chart_model_name(m) for m in fidelity_labels], rotation=0, ha='center')
            
            for bar, value in zip(bars2, fidelity_values_ordered):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{value:.1f}%', ha='center', va='bottom', fontweight='bold', color='black')
        
        fig.tight_layout()
        
        canvas = FigureCanvas(fig)
        return canvas
        
    def _get_quality_color(self, value):
        if value >= 90:
            return '#2ecc71'
        elif value >= 75:
            return '#f39c12'
        else:
            return '#e74c3c'
        
    def _show_dashboard_summary(self):
        if not self.models_data:
            self._show_no_data_message()
            return
        
        dialog = QDialog(self)
        dialog.setWindowTitle(T("Painel resumido"))
        dialog.setModal(True)
        dialog.setMinimumSize(640, 480); dialog.resize(900, 700)
        
        main_layout = QVBoxLayout()
        
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        content_widget = QWidget()
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)
        
        title = QLabel(T("📋 Painel resumido – resultados principais"))
        title.setFont(QFont("Arial", 20, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color: #2c5aa0; margin: 10px;")
        layout.addWidget(title)
        
        claim = claim_banner(self.comparison_results)
        summary_text = T("\nRESUMO DA EXECUÇÃO\n\nOs modelos são apresentados sem ranking global automático.\n"
                         "A comparação principal apresenta Precision contra os rótulos reais. Accuracy/Exatidão permanece disponível apenas "
                         "como métrica adicional de auditoria.\nAs fidelidades só são comparadas diretamente quando usam a mesma referência "
                         "de oráculo.\n\n{0}\n        ",
                         claim['text'])
        
        summary_label = QLabel(summary_text)
        summary_label.setFont(QFont("Arial", 12))
        summary_label.setWordWrap(True)
        summary_label.setStyleSheet("background-color: #ecf0f1; padding: 15px; border-radius: 5px; margin: 10px;")
        layout.addWidget(summary_label)
        
        details_title = QLabel(T("📊 Detalhes por modelo"))
        details_title.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        details_title.setStyleSheet("color: #8e44ad; margin: 10px;")
        layout.addWidget(details_title)
        
        for model_name, data in self.models_data.items():
            model_card = self._create_model_card(model_name, data)
            layout.addWidget(model_card)
        
        key_points = self._generate_key_points()
        points_title = QLabel(T("🔑 Pontos-chave para a decisão"))
        points_title.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        points_title.setStyleSheet("color: #e67e22; margin: 10px;")
        layout.addWidget(points_title)
        
        points_label = QLabel(key_points)
        points_label.setFont(QFont("Arial", 12))
        points_label.setWordWrap(True)
        points_label.setStyleSheet("background-color: #fef9e7; padding: 15px; border-radius: 5px; margin: 10px;")
        layout.addWidget(points_label)
        
        content_widget.setLayout(layout)
        scroll_area.setWidget(content_widget)
        
        main_layout.addWidget(scroll_area)
        
        close_btn = QPushButton(T("Fechar painel"))
        close_btn.setStyleSheet("background-color: #e74c3c; color: white; font-weight: bold; padding: 10px;")
        close_btn.clicked.connect(dialog.accept)
        main_layout.addWidget(close_btn)
        
        dialog.setLayout(main_layout)
        dialog.exec()
        
    def _create_model_card(self, model_name, data):
        
        card_frame = QFrame()
        card_frame.setFrameStyle(QFrame.Shape.Box)
        card_frame.setLineWidth(2)
        
        accuracy = data.get('accuracy') if data.get('accuracy') is not None else data['precision']
        balanced = data.get('balanced_accuracy')          # None = não calculada (mostrada como N/D, nunca substituída pela accuracy)
        macro_f1 = data.get('macro_f1')
        available = [v for v in (accuracy, balanced, macro_f1) if v is not None]
        if data.get('fidelity') is not None and data.get('fidelity') > 0:
            available.append(data['fidelity'])
        avg_score = float(np.mean(available))
        bg_color = self._get_quality_color(avg_score)
        
        card_frame.setStyleSheet(f"""
            QFrame {{
                background-color: {bg_color};
                border-radius: 10px;
                margin: 5px;
                padding: 10px;
            }}
        """)
        
        layout = QVBoxLayout()
        
        name_label = QLabel(f"🤖 {display_model_name(model_name)}")
        name_label.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        name_label.setStyleSheet("color: white;")
        layout.addWidget(name_label)
        
        metrics_layout = QHBoxLayout()
        
        precision_label = QLabel(
            T("Precision: {0:.1f}%  |  Recall/BA: {1}  |  Macro-F1: {2}  |  Exatidão(auditoria): {3:.1f}%",
              data['precision'], _pct(balanced), _pct(macro_f1), accuracy)
        )
        precision_label.setFont(QFont("Arial", 12))
        precision_label.setStyleSheet("color: white;")
        
        if data.get('fidelity_to_active_oracle') is not None:
            fidelity_text = (
                T("Fidelidade ao oráculo ativo: {0:.1f}%", data['fidelity_to_active_oracle'])
            )
            if data.get('fidelity_to_mlp_original') is not None:
                fidelity_text += (
                    T("  |  Fidelidade de controlo ao MLP Original: {0:.1f}%", data['fidelity_to_mlp_original'])
                )
        else:
            from gui.result_presenter import fidelity_label_text
            kind = data.get('fidelity_kind', 'oracle')
            fidelity_text = fidelity_label_text(kind, data['fidelity'] if kind else None)
        fidelity_label = QLabel(
            T("{0}  |  Oracle: {1}  |  Espaço: {2}", fidelity_text, data.get('oracle') or 'n/a', data.get('feature_space') or 'n/a')
        )
        fidelity_label.setFont(QFont("Arial", 12))
        fidelity_label.setStyleSheet("color: white;")
        
        metrics_layout.addWidget(precision_label)
        metrics_layout.addWidget(fidelity_label)
        
        layout.addLayout(metrics_layout)
        
        quality_indicator = self._create_quality_indicator(avg_score)
        layout.addWidget(quality_indicator)
        
        card_frame.setLayout(layout)
        return card_frame
        
    def _create_quality_indicator(self, score):
        indicator_layout = QHBoxLayout()
        
        if score >= 90:
            quality_text = T("🌟 Excelente")
            color = "#27ae60"
        elif score >= 75:
            quality_text = T("👍 Bom")
            color = "#f39c12"
        else:
            quality_text = T("⚠️ A melhorar")
            color = "#e74c3c"
        
        quality_label = QLabel(quality_text)
        quality_label.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        quality_label.setStyleSheet(f"color: {color};")
        indicator_layout.addWidget(quality_label)
        
        stars = "⭐" * min(5, int(score / 20))
        stars_label = QLabel(stars)
        stars_label.setFont(QFont("Arial", 14))
        indicator_layout.addWidget(stars_label)
        
        widget = QWidget()
        widget.setLayout(indicator_layout)
        return widget
        
    def _find_best_model(self):
        best_score = 0
        best_model = None
        
        for name, data in self.models_data.items():
            values = [
                data.get('accuracy'), data.get('balanced_accuracy'),
                data.get('macro_f1'),
            ]
            if data.get('fidelity', 0) > 0:
                values.append(data.get('fidelity'))
            values = [float(value) for value in values if value is not None]
            score = float(np.mean(values)) if values else 0.0
            
            if score > best_score:
                best_score = score
                best_model = {
                    'name': name,
                    'precision': data['precision'],
                    'fidelity': data['fidelity'],
                    'score': score,
                    'accuracy': data.get('accuracy') or 0,
                }
        
        return best_model
        
    def _generate_key_points(self):
        points = []
        
        precisions = [float(data['precision']) for data in self.models_data.values()]
        fidelities = [
            data.get('fidelity_to_mlp_original')
            for name, data in self.models_data.items()
            if 'trepan' in name.lower() and data.get('fidelity_to_mlp_original') is not None
        ]
        
        avg_precision = np.mean(precisions)
        avg_fidelity = np.mean(fidelities) if fidelities else float('nan')
        
        points.append(T("📈 Precision média geral: {0:.1f}%", avg_precision))
        points.append(T("🎯 Fidelidade média de controlo ao MLP Original (TREPAN): {0:.1f}%", avg_fidelity) if fidelities else T("🎯 Fidelidade de controlo indisponível"))
        points.append("📏 " + self._c45_gate_summary_text())
        
        if avg_precision < 80:
            points.append(T("⚠️ A Precision geral pode ser melhorada"))
        
        if fidelities and avg_fidelity < 75:
            points.append(T("⚠️ A fidelidade geral pode melhorar"))
        
        points.append(T("\n💡 Recomendações:"))
        
        if 'Trepan-Reloaded' in self.models_data:
            trepan_data = self.models_data['Trepan-Reloaded']
            if trepan_data['fidelity'] > 85:
                points.append(T("✅ O Trepan-Reloaded tem excelente fidelidade"))
        
        if 'MLP' in self.models_data:
            mlp_data = self.models_data['MLP']
            if mlp_data['precision'] > 90:
                points.append(T("ℹ️ O MLP apresentou alta Precision nesta partição"))
        
        points.append(T("🔄 Considere combinar modelos para obter um resultado melhor"))
        
        return "\n".join(points)
        
    def _show_data_distribution(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(T("Distribuição dos dados"))
        dialog.setModal(True)
        dialog.setMinimumSize(560, 420); dialog.resize(800, 600)
        
        layout = QVBoxLayout()
        
        title = QLabel(T("📊 Distribuição dos dados"))
        title.setFont(QFont("Arial", 18, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        
        if hasattr(self, 'data') and hasattr(self, 'meta') and self.data is not None and self.meta is not None:
            data_text = self._generate_real_data_distribution_text()
        else:
            data_text = T("""
⚠️ Dados não disponíveis

Para ver a distribuição dos dados:
1. Carregue primeiro os seus dados
2. Treine um modelo ou execute uma análise

Os dados aparecem aqui automaticamente depois do carregamento.
            """)
        
        data_label = QLabel(data_text)
        data_label.setFont(QFont("Arial", 12))
        data_label.setWordWrap(True)
        data_label.setStyleSheet("background-color: #f8f9fa; padding: 15px; border-radius: 5px; margin: 10px;")
        layout.addWidget(data_label)
        
        close_btn = QPushButton(T("Fechar"))
        close_btn.setStyleSheet("background-color: #e74c3c; color: white; font-weight: bold; padding: 10px;")
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn)
        
        dialog.setLayout(layout)
        dialog.exec()
    
    def _generate_real_data_distribution_text(self):
        
        import pandas as pd
        
        try:
            if isinstance(self.data, pd.DataFrame):
                df = self.data
            else:
                df = pd.DataFrame(self.data)
                if 'features' in self.meta and len(self.meta['features']) == df.shape[1]:
                    df.columns = self.meta['features']
            
            total_samples = len(df)
            num_features = len(df.columns)
            
            class_info = ""
            if 'target' in self.meta and self.meta['target'] in df.columns:
                target_col = self.meta['target']
                class_dist = df[target_col].value_counts()
                class_names = [str(c) for c in class_dist.index]
                class_info = T("• Classes: {0} ({1})", len(class_names), ', '.join(class_names))
                
                dist_by_class = T("\n📊 Distribuição por classe:\n")
                for cls, count in class_dist.items():
                    percentage = (count / total_samples) * 100
                    dist_by_class += T("• {0}: {1} amostras ({2:.1f}%)\n", cls, count, percentage)
            else:
                dist_by_class = ""
            
            feature_names = []
            if 'features' in self.meta:
                feature_names = self.meta['features']
            elif 'attributes' in self.meta:
                feature_names = [attr['name'] for attr in self.meta['attributes'] 
                               if attr.get('name') != self.meta.get('target')]
            else:
                feature_names = [col for col in df.columns 
                               if col != self.meta.get('target', '')]
            
            features_text = T("\n📈 Distribuição das características:\n")
            numeric_features = []
            
            for feature_name in feature_names:
                if feature_name in df.columns:
                    feature_data = df[feature_name]
                    
                    if pd.api.types.is_numeric_dtype(feature_data):
                        numeric_features.append(feature_name)
                        mean_val = feature_data.mean()
                        std_val = feature_data.std()
                        min_val = feature_data.min()
                        max_val = feature_data.max()
                        features_text += T("• {0}: Média={1:.2f}, Desvio={2:.2f}, Intervalo=[{3:.2f}, {4:.2f}]\n", feature_name, mean_val, std_val, min_val, max_val)
                    else:
                        unique_count = feature_data.nunique()
                        features_text += T("• {0}: {1} valores únicos (categórico)\n", feature_name, unique_count)
            
            insights = []
            if len(df) > 0:
                insights.append(T("Total de {0} amostras", total_samples))
                if dist_by_class:
                    if 'target' in self.meta and self.meta['target'] in df.columns:
                        target_col = self.meta['target']
                        class_counts = df[target_col].value_counts()
                        max_count = class_counts.max()
                        min_count = class_counts.min()
                        if min_count > 0:
                            imbalance_ratio = max_count / min_count
                            if imbalance_ratio < 2:
                                insights.append(T("Os dados estão bem equilibrados entre as classes"))
                            elif imbalance_ratio < 5:
                                insights.append(T("Os dados têm um desequilíbrio moderado"))
                            else:
                                insights.append(T("Os dados têm um desequilíbrio significativo"))
                
                missing_count = df.isnull().sum().sum()
                if missing_count == 0:
                    insights.append(T("Não há valores ausentes significativos"))
                else:
                    insights.append(T("Existem {0} valores ausentes no conjunto de dados", missing_count))
                
                if numeric_features:
                    stds = [df[feat].std() for feat in numeric_features if feat in df.columns]
                    if stds:
                        max_var_feature_idx = np.argmax(stds)
                        if max_var_feature_idx < len(numeric_features):
                            insights.append(T("{0} tem maior variabilidade", numeric_features[max_var_feature_idx]))
                        insights.append(T("As características são numericamente estáveis"))
            
            insights_text = T("\n💡 Observações:\n")
            for insight in insights:
                insights_text += f"• {insight}\n"
            
            data_text = T("\n📊 Análise da distribuição dos dados\n\n📈 Características principais:\n"
                          "• Total de amostras: {0}\n• Número de características: {1}\n"
                          "{2}\n\n{3}{4}\n{5}\n            ",
                          total_samples, num_features, class_info, dist_by_class, features_text, insights_text)
            
            return data_text.strip()
            
        except Exception as e:
            return T("\n⚠️ Erro ao gerar a distribuição dos dados\n\nDetalhes do erro: {0}\n\n"
                     "Verifique se os dados estão no formato correto.\n            ",
                     str(e))
        
    def set_data_info(self, data, meta):
        self.data = data
        self.meta = meta
        
    def _show_no_data_message(self):    
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.warning(self, T("⚠️ Sem dados"), 
                           T("Ainda não foi analisado nenhum modelo.\n\n"
                           "Execute primeiro a análise para ver as métricas."))
