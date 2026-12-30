from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
    QTextEdit, QLineEdit, QScrollArea, QFrame, QTabWidget,
    QDialog, QDialogButtonBox, QListWidget, QListWidgetItem,
    QGroupBox, QSplitter, QMessageBox
)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer
from PyQt6.QtGui import QFont, QPalette, QColor
import numpy as np
from datetime import datetime
import sys
from pathlib import Path

# Importar o explicador de linguagem natural
sys.path.append(str(Path(__file__).parent.parent))
from gui.natural_explainer_pt import QUESTIONS, PortugueseExplainer


class ExplanationWidget(QWidget):
    
    def __init__(self, tree_model=None, feature_names=None, class_names=None, 
                 training_data=None, training_labels=None, parent=None):
        super().__init__(parent)
        
        # Inicializa o explicador
        self.feature_names = feature_names or []
        self.class_names = class_names or []
        self.tree_model = tree_model
        self.training_data = training_data
        self.training_labels = training_labels
        
        self.current_sample = None
        self.current_explanations = None
        self.question_history = []
        
        # Inicializa o explicador se temos os dados necessários
        self.explainer = None
        if self.feature_names and self.class_names and self.tree_model:
            self.explainer = PortugueseExplainer(self.feature_names, self.class_names)
            if self.tree_model and self.training_data is not None:
                self.explainer.set_tree_model(self.tree_model, self.training_data, self.training_labels)
        
        self.setup_ui()
        
    def setup_ui(self):
        
        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)
        
        # Título
        title = QLabel("🧠 Explicações em linguagem natural")
        title.setFont(QFont("Arial", 20, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("color: #2c5aa0; margin: 10px;")
        layout.addWidget(title)
        
        # Seção de controles principais
        controls_layout = QHBoxLayout()
        
        # Botão para gerar resumos
        self.summaries_btn = QPushButton("📋 Gerar resumos")
        self.summaries_btn.clicked.connect(self._generate_summaries)
        
        # Botão para exemplos
        self.examples_btn = QPushButton("💡 Ver exemplos")
        self.examples_btn.clicked.connect(self._show_examples)
        
        # Botão para perguntas
        self.qa_btn = QPushButton("❓ Perguntas")
        self.qa_btn.clicked.connect(self._show_qa_interface)
        
        controls_layout.addWidget(self.summaries_btn)
        controls_layout.addWidget(self.examples_btn)
        controls_layout.addWidget(self.qa_btn)
        
        layout.addLayout(controls_layout)
        
        # Área de entrada de amostra
        sample_layout = QHBoxLayout()
        
        sample_label = QLabel("Amostra:")
        sample_label.setMinimumWidth(80)
        
        self.sample_input = QLineEdit()
        # Atualiza placeholder baseado nos nomes dos atributos
        if self.feature_names:
            placeholder = f"Introduza valores separados por vírgula para: {', '.join(self.feature_names[:3])}{'...' if len(self.feature_names) > 3 else ''}"
        else:
            placeholder = "Introduza valores separados por vírgula (ex.: 25, 50000, 1)"
        self.sample_input.setPlaceholderText(placeholder)
        
        self.analyze_btn = QPushButton("🔍 Analisar")
        self.analyze_btn.clicked.connect(self._analyze_sample)
        
        sample_layout.addWidget(sample_label)
        sample_layout.addWidget(self.sample_input)
        sample_layout.addWidget(self.analyze_btn)
        
        layout.addLayout(sample_layout)
        
        # Área de conteúdo principal com tabs
        self.content_tabs = QTabWidget()
        
        # Tab de resumos
        self.summaries_tab = QWidget()
        self.setup_summaries_tab()
        self.content_tabs.addTab(self.summaries_tab, "📋 Resumos")
        
        # Tab de exemplos
        self.examples_tab = QWidget()
        self.setup_examples_tab()
        self.content_tabs.addTab(self.examples_tab, "💡 Exemplos")
        
        # Tab de análise
        self.analysis_tab = QWidget()
        self.setup_analysis_tab()
        self.content_tabs.addTab(self.analysis_tab, "🔍 Análisis")
        
        layout.addWidget(self.content_tabs)
        
        self.setLayout(layout)
        
        # Mensagem inicial
        self._show_welcome_message()
        
    def setup_summaries_tab(self):
        
        layout = QVBoxLayout()
        
        self.summaries_text = QTextEdit()
        self.summaries_text.setReadOnly(True)
        self.summaries_text.setFont(QFont("Arial", 12))
        
        layout.addWidget(self.summaries_text)
        self.summaries_tab.setLayout(layout)
        
    def setup_examples_tab(self):
        
        layout = QVBoxLayout()
        
        self.examples_text = QTextEdit()
        self.examples_text.setReadOnly(True)
        self.examples_text.setFont(QFont("Arial", 12))
        
        layout.addWidget(self.examples_text)
        self.examples_tab.setLayout(layout)
        
    def setup_analysis_tab(self):
        
        layout = QVBoxLayout()
        
        self.analysis_text = QTextEdit()
        self.analysis_text.setReadOnly(True)
        self.analysis_text.setFont(QFont("Arial", 12))
        
        layout.addWidget(self.analysis_text)
        self.analysis_tab.setLayout(layout)
        
    def _show_welcome_message(self):
        
        welcome_text = """
🧠 Explicações em linguagem natural

Este sistema gera explicações compreensíveis de como funciona a sua árvore de decisão:

📋 Resumos automáticos: as regras mais importantes em linguagem natural
💡 Exemplos concretos: casos reais que seguem cada regra
❓ Perguntas e respostas: sistema interativo para dúvidas

Para começar:
1. Clique em "Gerar resumos" para ver as regras principais
2. Introduza uma amostra e clique em "Analisar" para explicações específicas
3. Use "Perguntas" para interagir com o sistema
        """
        
        self.summaries_text.setPlainText(welcome_text)
        
    def _generate_summaries(self):
        
        if not self.tree_model:
            self._show_error("Nenhuma árvore disponível.")
            return
        
        if not self.explainer:
            if self.feature_names and self.class_names:
                self.explainer = PortugueseExplainer(self.feature_names, self.class_names)
                if self.training_data is not None:
                    self.explainer.set_tree_model(self.tree_model, self.training_data, self.training_labels)
        
        if not self.explainer:
            self._show_error("Não foi possível iniciar o sistema de explicações.")
            return
        
        try:
            summaries = self.explainer.generate_rule_summaries(max_rules=10)
            
            if not summaries:
                summaries_text = """
⚠️ Nenhuma regra encontrada na árvore de decisão.

Verifique se o modelo foi bem treinado.
                """
                self.summaries_text.setPlainText(summaries_text)
                self.content_tabs.setCurrentIndex(0)
                return
            
            summaries_text = "📋 Resumos das regras mais importantes\n\n"
            
            for summary in summaries:
                rule_num = summary['rule_id']
                prediction = summary['prediction']
                text = summary['text']
                confidence = summary['confidence']
                samples = summary['samples']
                importance = summary['importance_score']
                
                summaries_text += f"**Regra {rule_num}: Classificação {prediction}**\n"
                summaries_text += f"{text}\n"
                summaries_text += f"Confiança: {confidence:.0%} | Amostras: {samples} | Importância: {importance:.2f}\n\n"
                
                if summary['examples']:
                    summaries_text += "💡 Exemplos:\n"
                    for example in summary['examples'][:3]:
                        features_str = ", ".join([f"{name}={example['features'].get(name, 'N/A'):.2f}" 
                                                 for name in self.feature_names 
                                                 if name in example['features']])
                        status = "✅" if example['match'] else "❌"
                        summaries_text += f"• {features_str} → {example['actual_label']} {status}\n"
                    summaries_text += "\n"
            
            self.summaries_text.setPlainText(summaries_text)
            self.content_tabs.setCurrentIndex(0)
            
        except Exception as e:
            self._show_error(f"Erro ao gerar resumos: {str(e)}")
        
    def _show_examples(self):
        
        if not self.tree_model:
            self._show_error("Nenhuma árvore disponível.")
            return
        
        if not self.explainer:
            if self.feature_names and self.class_names:
                self.explainer = PortugueseExplainer(self.feature_names, self.class_names)
                if self.training_data is not None:
                    self.explainer.set_tree_model(self.tree_model, self.training_data, self.training_labels)
        
        if not self.explainer:
            self._show_error("Não foi possível iniciar o sistema de explicações.")
            return
        
        try:
            examples = self.explainer.generate_concrete_examples(max_examples=10)
            
            if not examples:
                examples_text = """
⚠️ Nenhum exemplo encontrado.

Verifique se há dados de treino disponíveis.
                """
                self.examples_text.setPlainText(examples_text)
                self.content_tabs.setCurrentIndex(1)
                return
            
            examples_text = "💡 Exemplos concretos das regras\n\n"
            
            for i, example in enumerate(examples, 1):
                example_id = example.get('sample_id', i)
                features = example.get('features', {})
                actual_label = example.get('actual_label', 'Desconhecido')
                predicted_label = example.get('predicted_label', 'Desconhecido')
                match = example.get('match', False)
                similarity = example.get('similarity', 0.0)
                
                features_str = ", ".join([f"{name}={value:.2f}" 
                                         for name, value in features.items() 
                                         if name in self.feature_names])
                
                status = "✅" if match else "❌"
                
                examples_text += f"Exemplo {i} (ID: {example_id:03d})\n"
                examples_text += f"Características: {features_str}\n"
                examples_text += f"Classe real: {actual_label} | Predicha: {predicted_label} {status}\n"
                if similarity > 0:
                    examples_text += f"Similitud: {similarity:.2f}\n"
                examples_text += "\n"
            
            self.examples_text.setPlainText(examples_text)
            self.content_tabs.setCurrentIndex(1)
            
        except Exception as e:
            self._show_error(f"Erro ao gerar exemplos: {str(e)}")
        
    def _show_qa_interface(self):
        
        dialog = QDialog(self)
        dialog.setWindowTitle("Perguntas e respostas")
        dialog.setModal(True)
        dialog.setMinimumSize(560, 420); dialog.resize(800, 600)
        
        layout = QVBoxLayout()
        
        # Título
        title = QLabel("❓ Perguntas e respostas")
        title.setFont(QFont("Arial", 18, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        
        # Preguntas sugeridas
        suggested_group = QGroupBox("Perguntas sugeridas:")
        suggested_layout = QVBoxLayout()
        
        questions = QUESTIONS
        
        for question in questions:
            btn = QPushButton(f"• {question}")
            btn.clicked.connect(lambda checked, q=question: self._ask_question(q, dialog))
            suggested_layout.addWidget(btn)
        
        suggested_group.setLayout(suggested_layout)
        layout.addWidget(suggested_group)
        
        # Área de entrada personalizada
        custom_layout = QHBoxLayout()
        
        self.custom_question_input = QLineEdit()
        self.custom_question_input.setPlaceholderText("Escreva aqui a sua pergunta...")
        
        ask_btn = QPushButton("Preguntar")
        ask_btn.clicked.connect(lambda: self._ask_custom_question(dialog))
        
        history_btn = QPushButton("Historial")
        history_btn.clicked.connect(lambda: self._show_question_history(dialog))
        
        custom_layout.addWidget(self.custom_question_input)
        custom_layout.addWidget(ask_btn)
        custom_layout.addWidget(history_btn)
        
        layout.addLayout(custom_layout)
        
        # Área de resposta
        self.qa_answer_text = QTextEdit()
        self.qa_answer_text.setReadOnly(True)
        self.qa_answer_text.setFont(QFont("Arial", 12))
        self.qa_answer_text.setPlainText("Faça uma pergunta para ver aqui a resposta.")
        
        layout.addWidget(self.qa_answer_text)
        
        # Botão fechar
        close_btn = QPushButton("Fechar")
        close_btn.clicked.connect(dialog.accept)
        layout.addWidget(close_btn)
        
        dialog.setLayout(layout)
        dialog.exec()
        
    def _ask_question(self, question, dialog):
        
        self.custom_question_input.setText(question)
        self._ask_custom_question(dialog)
        
    def _ask_custom_question(self, dialog):
        
        question = self.custom_question_input.text().strip()
        if not question:
            return
        
        try:
            self.question_history.append({
                'question': question,
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'sample': self.current_sample is not None
            })
            
            answer = self._simulate_answer(question)
            
            response_text = f"❓ Pergunta: {question}\n\n"
            response_text += f"💬 Resposta:\n{answer}\n\n"
            response_text += f"🕒 Timestamp: {datetime.now().strftime('%H:%M:%S')}"
            
            self.qa_answer_text.setPlainText(response_text)
            
        except Exception as e:
            self.qa_answer_text.setPlainText(f"❌ Erro ao processar a pergunta: {str(e)}\n\n💡 Tente reformular a pergunta.")
    
    def _simulate_answer(self, question):
        
        if not self.explainer:
            if self.feature_names and self.class_names:
                self.explainer = PortugueseExplainer(self.feature_names, self.class_names)
                if self.training_data is not None and self.tree_model:
                    self.explainer.set_tree_model(self.tree_model, self.training_data, self.training_labels)
        
        if not self.explainer:
            return "Não foi possível iniciar o sistema de explicações. Verifique se o modelo foi treinado."
        
        try:
            answer_dict = self.explainer.answer_question(question, self.current_sample)
            return answer_dict.get('answer', 'Não foi possível gerar uma resposta para esta pergunta.')
        except Exception as e:
            return f"Erro ao processar a pergunta: {str(e)}"
    
    def _show_question_history(self, dialog):
        
        if not self.question_history:
            self.qa_answer_text.setPlainText("Ainda não há perguntas.\n\nFaça a sua primeira pergunta para começar.")
            return
        
        history_text = "Histórico de perguntas:\n\n"
        for i, item in enumerate(self.question_history[-10:], 1):
            sample_indicator = "[COM AMOSTRA]" if item['sample'] else "[GENERAL]"
            history_text += f"{i}. {sample_indicator} [{item['timestamp']}] {item['question']}\n"
        
        history_text += f"\nTotal de perguntas: {len(self.question_history)}"
        history_text += f"\nClique numa pergunta sugerida para a repetir"
        
        self.qa_answer_text.setPlainText(history_text)
        
    def _analyze_sample(self):
        
        sample_text = self.sample_input.text().strip()
        if not sample_text:
            self._show_error("Introduza uma amostra para analisar.")
            return
        
        if not self.explainer:
            if self.feature_names and self.class_names:
                self.explainer = PortugueseExplainer(self.feature_names, self.class_names)
                if self.training_data is not None and self.tree_model:
                    self.explainer.set_tree_model(self.tree_model, self.training_data, self.training_labels)
        
        if not self.explainer:
            self._show_error("Não foi possível iniciar o sistema de explicações.")
            return
        
        try:
            values = [float(x.strip()) for x in sample_text.split(',')]
            
            if len(values) != len(self.feature_names):
                self._show_error(f"Eram esperados {len(self.feature_names)} valores, recebidos {len(values)}!\n\nAtributos esperados: {', '.join(self.feature_names)}")
                return
            
            sample = np.array(values)
            self.current_sample = sample
            
            explanation = self.explainer.generate_path_explanation(sample)
            
            analysis_text = f"🔍 Análise da amostra\n\n"
            analysis_text += f"🎯 Previsão: {explanation['prediction']}\n"
            analysis_text += f"📊 Confiança: {explanation['confidence']:.0%}\n\n"
            
            if explanation.get('path_steps'):
                analysis_text += "🛤️ Caminho da decisão:\n"
                # Os path_steps já contêm os nomes dos atributos no formato gerado pelo explicador
                # Extrai os nomes dos atributos dos passos (formato: "Passo N: nome_atributo (valor) condição")
                path_features = []
                for step_text in explanation['path_steps']:
                    # Procura por nomes de atributos no texto do passo
                    for feature_name in self.feature_names:
                        if feature_name in step_text:
                            if feature_name not in path_features:  # Evita duplicatas
                                path_features.append(feature_name)
                            break
                
                if path_features:
                    analysis_text += f"A amostra seguiu o caminho: {' → '.join(path_features)} → {explanation['prediction']}\n\n"
                else:
                    # Se não encontrou nomes, mostra o resumo do caminho se disponível
                    if explanation.get('summary'):
                        analysis_text += f"{explanation['summary']}\n\n"
            
            # Passos detalhados
            if explanation.get('path_steps'):
                analysis_text += "📋 Passos detalhados:\n"
                for i, step_text in enumerate(explanation['path_steps'], 1):
                    analysis_text += f"{i}. {step_text}\n"
                analysis_text += "\n"
            
            # Resumo do caminho
            if explanation.get('summary'):
                analysis_text += f"📝 Resumo:\n{explanation['summary']}\n\n"
            
            # Advertencia de extrapolação se necessário
            if explanation.get('extrapolation', {}).get('is_extrapolation'):
                analysis_text += f"⚠️ {explanation['extrapolation']['message']}\n\n"
            
            # Exemplos similares
            if explanation.get('examples'):
                analysis_text += "💡 Exemplos semelhantes:\n"
                for i, example in enumerate(explanation['examples'][:3], 1):
                    features_str = ", ".join([f"{name}={example['features'].get(name, 0):.2f}" 
                                            for name in self.feature_names 
                                            if name in example['features']])
                    similarity = example.get('similarity', 0.0)
                    analysis_text += f"{i}. {features_str} → {example.get('actual_label', 'Desconhecido')} (semelhança: {similarity:.2f}) ✅\n"
            
            self.analysis_text.setPlainText(analysis_text)
            self.content_tabs.setCurrentIndex(2)  # Muda para tab de análise
            
        except ValueError as e:
            self._show_error(f"Formato inválido da amostra: {str(e)}")
        except Exception as e:
            self._show_error(f"Erro ao analisar a amostra: {str(e)}")
    
    def _show_error(self, message):
        
        QMessageBox.warning(self, "Erro", f"❌ {message}")
    
    def update_model(self, tree_model, feature_names, class_names, training_data=None, training_labels=None):
        
        self.tree_model = tree_model
        self.feature_names = feature_names
        self.class_names = class_names
        self.training_data = training_data
        self.training_labels = training_labels
        
        # Reinicializa o explicador com os novos dados
        if self.feature_names and self.class_names and self.tree_model:
            self.explainer = PortugueseExplainer(self.feature_names, self.class_names)
            if self.training_data is not None:
                self.explainer.set_tree_model(self.tree_model, self.training_data, self.training_labels)
        else:
            self.explainer = None
        
        # Atualiza placeholder do campo de entrada
        if hasattr(self, 'sample_input') and self.feature_names:
            placeholder = f"Introduza valores separados por vírgula para: {', '.join(self.feature_names[:3])}{'...' if len(self.feature_names) > 3 else ''}"
            self.sample_input.setPlaceholderText(placeholder)
        
        # Limpa conteúdo anterior
        self.summaries_text.clear()
        self.examples_text.clear()
        self.analysis_text.clear()
        self._show_welcome_message()
