# -*- coding: utf-8 -*-
import numpy as np
import traffico_macro as tm

iniz = input('''Scegli il dato iniziale:
0) A scelta
1) u0 = 0.9 se x<0 e 0.1 se x>=0, v0 = 0.3 se x<0 e 1 se x>=0       (cond: free flow)
2) u0 = 0.2 se x<0 e 0.9 se x>=0, v0 = 0.8 se x<0 e 0.05 se x>=0    (cond: free flow)
''')
if iniz == '0':
    u0_str = input('Inserisci la densità iniziale in x (es: 0.2*(x<0)+0.3*(x>=0):\n')
    u0 = lambda x: np.array(eval(u0_str))
    v0_str = input('Inserisci la velocità iniziale in x (es: 0.2*(x<0)+0.3*(x>=0):\n')
    v0 = lambda x: np.array(eval(v0_str))
elif iniz == '1':
    u0 = lambda x: np.array(0.9 * (x < 0) + 0.1 * (x >= 0))
    v0 = lambda x: np.array(0.3 * (x < 0) + 1 * (x >= 0)) #diversa da Greenshield closure
elif iniz == '2':
    u0 = lambda x: np.array(0.2 * (x < 0) + 0.9 * (x >= 0))
    v0 = lambda x: np.array(0.8 * (x < 0) + 0.05 * (x >= 0)) #diversa da Greenshield closure
else:
    ValueError('Dato non trovato!')

try: a = float(input('Scegli l\'estremo sinistro della strada (consigliato: -1): '))
except: a = -1.
try: b = float(input('Scegli l\'estremo destro della strada (consigliato: 1): '))
except: b = 1.

try: T = float(input('Scegli il tempo finale (consigliati: 0.5 per (1)   e   1.5 per altrimenti: '))
except: T = 0.5 if iniz == '1' else 1.5
try: N = int(input('Scegli il numero di intervalli in cui dividere la strada (consigliato: ~1000): '))
except: N = 1000
try: Nt = int(input('Scegli il numero massimo di iterazioni del metodo (consigliato: grande ~50 000): '))
except: Nt = 50000

try: C = float(input('Scegli la costante C per la condizione FCL tra 0 e 1 (consigliato: 0.45): '))
except: C = 0.45
try: gamma = float(input('Scegli la costante gamma positiva per la velocità (consigliato: 1): '))
except: gamma = 1
    
flusso = input('''Scegli il tipo di flusso: 
1) Lax-Friederichs (o LF)
2) Rusanov (o R)
''')

bordo = input('''Scegli la condizione al bordo:
1) free_flow (o ff)
2) periodiche (o p)
''')

u, movie = tm.arz(iniz, a, b, T, N, Nt, u0, v0, C, gamma, flusso, bordo)