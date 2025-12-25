#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE GERAÇÃO DE RELATÓRIO PDF (VIA LATEX)
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Gera um relatório técnico científico compilando resultados em LaTeX.
           Requer pdflatex instalado.
================================================================================
"""

import os
import subprocess
from datetime import datetime

class GeradorRelatorio:
    def __init__(self, output_dir: str = "relatorios"):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            
    def gerar_latex(self, resultados: dict, graficos_paths: list) -> str:
        """Cria o conteúdo do arquivo .tex."""
        
        tex = r"""
\documentclass[a4paper,12pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[portuguese]{babel}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{hyperref}
\usepackage{geometry}
\geometry{a4paper, margin=2.5cm}

\title{Relatório de Simulação: Derretimento das Calotas Polares e AMOC}
\author{Luiz Tiago Wilcke}
\date{\today}

\begin{document}

\maketitle

\section{Introdução}
Este relatório apresenta os resultados numéricos da simulação do modelo acoplado oceano-atmosfera-gelo para o Atlântico Norte. O modelo utiliza equações primitivas de Navier-Stokes, termodinâmica avançada (TEOS-10/EOS-80) e dinâmica de gelo viscoso-plástica.

\section{Parâmetros da Simulação}
\begin{itemize}
    \item Resolução Horizontal: 50 km
    \item Cenário Climático: SSP5-8.5
    \item Duração: 100 anos
\end{itemize}

\section{Resultados Numéricos}
Os principais indicadores climáticos ao final da simulação são:

\begin{table}[h!]
\centering
\begin{tabular}{|l|c|}
\hline
\textbf{Parâmetro} & \textbf{Valor Final} \\ \hline
Volume de Gelo Ártico & """ + f"{resultados.get('vol_gelo', 0):.2e} km3" + r""" \\ \hline
Temperatura Sup. Média & """ + f"{resultados.get('temp_sup', 0):.2f} C" + r""" \\ \hline
Transporte AMOC & """ + f"{resultados.get('amoc', 0):.1f} Sv" + r""" \\ \hline
Nível do Mar (Contrib.) & """ + f"{resultados.get('slr', 0):.3f} m" + r""" \\ \hline
\end{tabular}
\caption{Resumo dos resultados finais.}
\end{table}

\section{Análise Gráfica}
Abaixo apresentamos a evolução temporal das variáveis de estado e mapas finais.

"""
        # Adicionar gráficos
        for g_path in graficos_paths:
            # Caminho relativo ou absoluto
            # Latex não gosta de espaços em paths às vezes, mas vamos tentar
            # Assumindo imgs na pasta 'graficos' que é irmã de 'relatorios'?
            # Para simplificar, vou assumir full path ou relative se copiado
            # Vamos usar o basename e assumir que o usuario vai compilar onde as figuras estao acessiveis
            # Ou path absoluto
            nome_fig = os.path.basename(g_path)
            # Latex precisa de paths limpos
            
            tex += r"""
\begin{figure}[h!]
    \centering
    \includegraphics[width=0.8\textwidth]{""" + g_path + r"""}
    \caption{Visualização gerada automaticamente pelo modelo.}
\end{figure}
"""

        tex += r"""
\section{Conclusão}
A simulação indica tendências significativas de degelo e enfraquecimento da AMOC sob o cenário forçado.
\end{document}
"""
        return tex

    def compilar_pdf(self, nome_arquivo: str, tex_content: str):
        """Salva .tex e tenta compilar com pdflatex."""
        tex_path = os.path.join(self.output_dir, f"{nome_arquivo}.tex")
        
        with open(tex_path, 'w', encoding='utf-8') as f:
            f.write(tex_content)
        
        print(f"Arquivo LaTeX gerado: {tex_path}")
        
        # Tentar compilar (silenciosamente)
        try:
            # -interaction=nonstopmode para não travar em erro
            cmd = ["pdflatex", "-interaction=nonstopmode", "-output-directory", self.output_dir, tex_path]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"PDF gerado com sucesso em: {os.path.join(self.output_dir, nome_arquivo + '.pdf')}")
        except Exception as e:
            print(f"Aviso: Não foi possível compilar o PDF automaticamente (pdflatex não encontrado ou erro). O arquivo .tex está disponível.")
            # print(e)

if __name__ == "__main__":
    gerador = GeradorRelatorio()
    tex = gerador.gerar_latex({"vol_gelo": 15000}, [])
    gerador.compilar_pdf("relatorio_teste", tex)
