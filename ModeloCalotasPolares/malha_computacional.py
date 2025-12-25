#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
MÓDULO DE MALHA COMPUTACIONAL
================================================================================
Autor: Luiz Tiago Wilcke
Descrição: Define a grade computacional (geralmente Arakawa C-grid), 
           coordenadas geográficas, batimetria e mascaramento.
================================================================================
"""

import numpy as np
from constantes_fisicas import ParametrosNumericos, ParametrosAtlanticoNorte

class MalhaGrade:
    """Grade computacional estruturada."""
    
    def __init__(self):
        self.nx = ParametrosNumericos.NX
        self.ny = ParametrosNumericos.NY
        self.nz = ParametrosNumericos.NZ
        
        self.dx = ParametrosNumericos.DX
        self.dy = ParametrosNumericos.DX
        
        # Coordenadas (cartesianas locais centradas no polo/Atlântico)
        x = np.linspace(0, self.nx * self.dx, self.nx)
        y = np.linspace(0, self.ny * self.dy, self.ny)
        self.X, self.Y = np.meshgrid(x, y)
        
        # Coordenadas geográficas aproximadas (projecao estereográfica polar)
        # Simplificação: Latitude linear para efeito beta
        lat0 = ParametrosAtlanticoNorte.LATITUDE_MEDIA - 10.0
        self.Lat = lat0 + (self.Y / (111000.0)) # 1 grau ~ 111 km
        self.Lon = ParametrosAtlanticoNorte.LONGITUDE_MEDIA + (self.X / (111000.0 * np.cos(np.radians(self.Lat))))
        
        # Batimetria (Profundidade)
        self.H = np.ones((self.ny, self.nx)) * ParametrosAtlanticoNorte.PROFUNDIDADE_MEDIA
        # Adicionar talude continental simplificado
        for j in range(self.ny):
            if j < 10: # Sul
                self.H[j, :] = np.linspace(200, 3000, self.nx)
                
        # Máscara terra/mar (1=mar, 0=terra)
        self.mask = np.ones((self.ny, self.nx))
        # Criar "Groenlândia" no canto
        dist = np.sqrt((self.X - 1e6)**2 + (self.Y - 2e6)**2)
        self.mask[dist < 500e3] = 0.0 # Terra
        
        # Grade Vertical (Z)
        self.z_levels = -np.linspace(0, 3000, self.nz)
        self.dz = np.diff(self.z_levels) # Espaçamento variável poderia ser

    def verificar_cfl_grade(self, u_max: float, dt: float) -> bool:
        """Verifica CFL na grade atual."""
        return ParametrosNumericos.verificar_cfl(u_max, self.dx, dt)

if __name__ == "__main__":
    grade = MalhaGrade()
    print(f"Grade criada: {grade.nx}x{grade.ny}x{grade.nz}")
    print(f"Latitude média: {np.mean(grade.Lat):.2f}°N")
    print(f"Pontos de terra (Groenlândia): {np.sum(grade.mask == 0)}")
