#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE VISUALIZAÇÃO E GRÁFICOS
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Gera gráficos detalhados dos resultados da simulação, incluindo
           mapas de calor, séries temporais e perfis verticais.
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

class VisualizadorResultados:
    """Gerador de gráficos para o modelo."""
    
    def __init__(self, diretorio_saida: str = "graficos"):
        self.dir_saida = diretorio_saida
        if not os.path.exists(self.dir_saida):
            os.makedirs(self.dir_saida)
            
        # Configurar estilo
        plt.style.use('bmh') # Estilo bonito
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.titlesize'] = 12
        plt.rcParams['figure.figsize'] = (10, 6)
        
    def plotar_mapa_calor(self, 
                          dados: np.ndarray, 
                          titulo: str, 
                          nome_arquivo: str,
                          unidade: str = "",
                          cmap: str = "viridis"):
        """Plota um mapa 2D (heatmap)."""
        plt.figure()
        plt.imshow(dados, origin='lower', cmap=cmap, aspect='auto')
        plt.colorbar(label=unidade)
        plt.title(titulo)
        plt.xlabel("Distância X (km)")
        plt.ylabel("Distância Y (km)")
        
        caminho = os.path.join(self.dir_saida, f"{nome_arquivo}.png")
        plt.savefig(caminho, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Gráfico salvo: {caminho}")

    def plotar_serie_temporal(self, 
                              tempo_anos: np.ndarray, 
                              dados: dict, 
                              titulo: str, 
                              nome_arquivo: str,
                              ylabel: str):
        """Plota múltiplas séries temporais."""
        plt.figure()
        
        for rotulo, serie in dados.items():
            plt.plot(tempo_anos, serie, label=rotulo, linewidth=2)
            
        plt.title(titulo)
        plt.xlabel("Tempo (Anos)")
        plt.ylabel(ylabel)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        caminho = os.path.join(self.dir_saida, f"{nome_arquivo}.png")
        plt.savefig(caminho, dpi=300, bbox_inches='tight')
        plt.close()

    def plotar_perfil_vertical(self, 
                               dados: np.ndarray, 
                               profundidades: np.ndarray, 
                               titulo: str, 
                               nome_arquivo: str,
                               xlabel: str):
        """Plota perfil vertical médio."""
        plt.figure(figsize=(6, 8))
        plt.plot(dados, profundidades, 'b-', linewidth=2)
        plt.gca().invert_yaxis()
        plt.title(titulo)
        plt.xlabel(xlabel)
        plt.ylabel("Profundidade (m)")
        plt.grid(True)
        
        caminho = os.path.join(self.dir_saida, f"{nome_arquivo}.png")
        plt.savefig(caminho, dpi=300, bbox_inches='tight')
        plt.close()

    def gerar_painel_climatico(self, temp_series, ice_vol_series, amoc_series, anos):
        """Gera um painel com 3 subplots principais."""
        fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
        
        # Temp
        axes[0].plot(anos, temp_series, 'r')
        axes[0].set_title("Anomalia de Temperatura Global")
        axes[0].set_ylabel("°C")
        axes[0].grid(True)
        
        # Ice
        axes[1].plot(anos, ice_vol_series, 'b')
        axes[1].set_title("Volume de Gelo do Ártico")
        axes[1].set_ylabel("10^3 km³")
        axes[1].grid(True)
        
        # AMOC
        axes[2].plot(anos, amoc_series, 'g')
        axes[2].set_title("Força da AMOC")
        axes[2].set_ylabel("Sv")
        axes[2].set_xlabel("Ano")
        axes[2].grid(True)
        
        plt.tight_layout()
        caminho = os.path.join(self.dir_saida, "painel_climatico_resumo.png")
        plt.savefig(caminho, dpi=300)
        plt.close()

if __name__ == "__main__":
    viz = VisualizadorResultados()
    # Teste
    viz.plotar_mapa_calor(np.random.rand(50, 50), "Mapa Teste", "teste_mapa")
    viz.plotar_serie_temporal(np.arange(100), {"Série 1": np.random.rand(100)}, "Série Teste", "teste_serie", "Valor")
