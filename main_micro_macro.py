# -*- coding: utf-8 -*-
import numpy as np
import traffico_macro as tm

'''Arz'''
u0 = lambda x: 0.05
v0 = lambda x: 0.05 * (x < 0) + 0.5 * (x >= 0)
a, b = -250, 150
N = 16000
T = 100
Nt = 50000 #numero massimo di iterazioni, modificabile
gamma = 1 # cioè p(u) == u^gamma == u
iniz = 0 #non serve
C = 0.45 # come in arz_traffico, modificabile
flusso = 'Rusanov' #modificabile con Lax-Friederichs
bordo = 'free_flow' #modificabile con periodiche

'''FWL'''
Nc = 800 #numero di macchine
X0 = np.linspace(a, b, Nc) #posizioni iniziali uniformi
V0 = lambda x: 0.05 * (x < 0) + 0.5 * (x >= 0) #velocità iniziali
beta = 1 / 40
dt = 0.01
ordine = 1 # 1==eulero, 2==heun
l = 0.025 #lunghezza dei veicoli
u, X = tm.arz_ftl(a, b, T, N, Nt, u0, v0, C, gamma, flusso, bordo, Nc, X0, V0(X0), beta, dt, ordine, l)